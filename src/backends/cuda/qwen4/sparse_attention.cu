#include "sparse_attention.h"

#include <algorithm>
#include <cub/device/device_radix_sort.cuh>
#include <stdexcept>

namespace qv::cuda {
namespace {

__device__ float rotate_component(const float* x, int i, int dim, int pos, float theta) {
    if (i >= dim) {
        return x[i];
    }
    const int half = dim / 2;
    const int pair = i % half;
    const float angle = pos * powf(theta, -2.0f * pair / dim);
    float sine, cosine;
    sincosf(angle, &sine, &cosine);
    return x[i] * cosine + (i < half ? -x[i + half] : x[i - half]) * sine;
}

__global__ void normalize_projected(const float* x, const float* scale, int stride,
                                    int width, Qwen4SparseConfig c, int pos,
                                    float* output, __half* cache) {
    __shared__ float normalized[256];
    __shared__ float reduction[32];
    const int i = threadIdx.x;
    const float* input = x + size_t(blockIdx.x) * stride;
    const float value = i < width ? input[i] : 0.0f;
    const float sum = block_sum(value * value, reduction);
    if (i < width) {
        normalized[i] = value * rsqrtf(sum / width + c.eps) * scale[i];
    }
    __syncthreads();
    if (i < width) {
        const float result = rotate_component(normalized, i, c.rope_dim, pos, c.rope_theta);
        const size_t offset = size_t(blockIdx.x) * width + i;
        if (cache) {
            cache[offset] = __float2half(result);
        } else {
            output[offset] = result;
        }
    }
}

__global__ void append_values(const float* v, __half* cache, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        cache[i] = __float2half(v[i]);
    }
}

__global__ void normalize_projected_seq(const float* x, const float* scale,
                                        int num_heads, int head_stride, int width,
                                        Qwen4SparseConfig c, int pos0, int rope_offset,
                                        float* output, __half* cache, int cache_offset) {
    __shared__ float normalized[256];
    __shared__ float reduction[32];
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int i = threadIdx.x;
    const size_t token_stride = size_t(num_heads) * head_stride;
    const float* input = x + size_t(t) * token_stride + size_t(h) * head_stride;
    const float value = i < width ? input[i] : 0.0f;
    const float sum = block_sum(value * value, reduction);
    if (i < width) {
        normalized[i] = value * rsqrtf(sum / width + c.eps) * scale[i];
    }
    __syncthreads();
    if (i < width) {
        const float result = rotate_component(normalized, i, c.rope_dim, pos0 + t + rope_offset, c.rope_theta);
        if (cache) {
            const size_t dst = (size_t(cache_offset + t) * num_heads + h) * width + i;
            cache[dst] = __float2half(result);
        } else {
            const size_t dst = (size_t(t) * num_heads + h) * width + i;
            output[dst] = result;
        }
    }
}

__global__ void append_values_seq(const float* v, __half* cache, int width, int pos0) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i < width) {
        cache[size_t(pos0 + t) * width + i] = __float2half(v[size_t(t) * width + i]);
    }
}

__global__ void append_index_key_seq(const float* index_qk, int index_qk_stride, int index_k_offset,
                                     const float* scale, float* accumulator, float* compressed,
                                     Qwen4SparseConfig c, int pos0, int T, int rope_offset) {
    __shared__ float normalized[256];
    __shared__ float reduction[32];
    const int i = threadIdx.x;
    float acc = (i < c.index_dim) ? accumulator[i] : 0.0f;
    for (int t = 0; t < T; ++t) {
        const int pos = pos0 + t;
        const int slot = pos % c.group;
        const float* key = index_qk + size_t(t) * index_qk_stride + index_k_offset;
        float mean = 0.0f;
        if (i < c.index_dim) {
            acc = key[i] + (slot != 0 ? acc : 0.0f);
            mean = acc / c.group;
        }
        if (slot != c.group - 1) {
            continue;
        }
        const float sum = block_sum(mean * mean, reduction);
        if (i < c.index_dim) {
            normalized[i] = mean * rsqrtf(sum / c.index_dim + c.eps) * scale[i];
        }
        __syncthreads();
        if (i < c.index_dim) {
            compressed[size_t(pos / c.group) * c.index_dim + i] =
                rotate_component(normalized, i, c.rope_dim, pos - slot + rope_offset, c.rope_theta);
        }
        __syncthreads();
    }
    if (i < c.index_dim) {
        accumulator[i] = acc;
    }
}

__global__ void append_index_key(const float* key, const float* scale, float* accumulator,
                                 float* compressed, Qwen4SparseConfig c, int pos, int rope_offset) {
    __shared__ float normalized[256];
    __shared__ float reduction[32];
    const int i = threadIdx.x;
    const int slot = pos % c.group;
    float mean = 0.0f;
    if (i < c.index_dim) {
        const float value = key[i] + (slot != 0 ? accumulator[i] : 0.0f);
        accumulator[i] = value;
        mean = value / c.group;
    }
    if (slot != c.group - 1) {
        return;
    }
    const float sum = block_sum(mean * mean, reduction);
    if (i < c.index_dim) {
        normalized[i] = mean * rsqrtf(sum / c.index_dim + c.eps) * scale[i];
    }
    __syncthreads();
    if (i < c.index_dim) {
        compressed[size_t(pos / c.group) * c.index_dim + i] =
            rotate_component(normalized, i, c.rope_dim, pos - slot + rope_offset, c.rope_theta);
    }
}

constexpr int index_warps = 4;
constexpr int index_threads = index_warps * 32;

__global__ void score_groups(const float* query, const float* keys, uint64_t* ranks,
                             Qwen4SparseConfig c, int groups) {
    const int group = blockIdx.x * index_warps + threadIdx.x / 32;
    if (group >= groups) return;
    const int lane = threadIdx.x % 32;
    const float* key = keys + size_t(group) * c.index_dim;

    // One warp handles a group, with no block barriers between index heads.
    float combined = 0.0f;
    if (c.index_dim == 128) {
        const float k0 = key[lane], k1 = key[lane + 32];
        const float k2 = key[lane + 64], k3 = key[lane + 96];
        for (int h = 0; h < c.index_heads; ++h) {
            const float* q = query + h * 128 + lane;
            const float dot = k0 * q[0] + k1 * q[32] + k2 * q[64] + k3 * q[96];
            combined += fmaxf(warp_sum(dot), 0.0f);
        }
    } else {
        for (int h = 0; h < c.index_heads; ++h) {
            float dot = 0.0f;
            for (int i = lane; i < c.index_dim; i += 32) {
                dot += query[h * c.index_dim + i] * key[i];
            }
            combined += fmaxf(warp_sum(dot), 0.0f);
        }
    }
    if (lane == 0) {
        const float score = combined * rsqrtf(float(c.index_dim));
        // Scores are nonnegative. Descending ranks break ties by ascending group.
        ranks[group] = (uint64_t(__float_as_uint(score)) << 32) | (UINT32_MAX - uint32_t(group));
    }
}

__global__ void expand_selected(const uint64_t* ranks, int* selected, int full_count,
                                int count, int group_size, int groups) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if (i < full_count) {
        const int group = int(UINT32_MAX - uint32_t(ranks[i / group_size]));
        selected[i] = group * group_size + i % group_size;
    } else {
        selected[i] = groups * group_size + i - full_count;
    }
}

// Copy each selected host row once. All query heads then reuse the
// GPU-resident row, including heads that share the same K/V projection.
__global__ void gather_kv(const __half* keys, const __half* values, const int* ids,
                          __half* gathered_k, __half* gathered_v, int width) {
    const size_t source = size_t(ids ? ids[blockIdx.x] : blockIdx.x) * width;
    const size_t target = size_t(blockIdx.x) * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        gathered_k[target + i] = keys[source + i];
        gathered_v[target + i] = values[source + i];
    }
}

__global__ void score_tokens(const float* q, const __half* keys, const int* ids,
                             float* scores, Qwen4SparseConfig c, int count) {
    __shared__ float reduction[32];
    const int token = ids ? ids[blockIdx.x] : blockIdx.x;
    const int head = blockIdx.y;
    const int kv = head / (c.heads / c.kv_heads);
    const int i = threadIdx.x;
    const __half* key = keys + (size_t(token) * c.kv_heads + kv) * c.head_dim;
    const float dot = block_sum(i < c.head_dim ? q[head * c.head_dim + i] * __half2float(key[i]) : 0.0f,
                                reduction);
    if (i == 0) {
        scores[head * count + blockIdx.x] = dot * rsqrtf(float(c.head_dim));
    }
}

template <bool TO_HALF>
__global__ void combine_tokens_impl(float* scores, const __half* values, const int* ids,
                                    const float* projected_q, void* mixed_raw, Qwen4SparseConfig c, int count) {
    __shared__ float reduction[32];
    __shared__ float factors[2];
    const int head = blockIdx.x;
    float* row = scores + size_t(head) * count;
    if (threadIdx.x == 0) {
        float maximum = row[0];
        for (int i = 1; i < count; ++i) {
            maximum = fmaxf(maximum, row[i]);
        }
        factors[0] = maximum;
    }
    __syncthreads();
    float partial = 0.0f;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const float e = expf(row[i] - factors[0]);
        row[i] = e;
        partial += e;
    }
    const float sum = block_sum(partial, reduction);
    if (threadIdx.x == 0) {
        factors[1] = 1.0f / sum;
    }
    __syncthreads();
    const int d = threadIdx.x;
    if (d < c.head_dim) {
        const int kv = head / (c.heads / c.kv_heads);
        float result = 0.0f;
        for (int i = 0; i < count; ++i) {
            const int token = ids ? ids[i] : i;
            result += row[i] * __half2float(values[(size_t(token) * c.kv_heads + kv) * c.head_dim + d]);
        }
        const float gate = projected_q[(2 * head + 1) * c.head_dim + d];
        const float val = result * factors[1] / (1.0f + expf(-gate));
        const size_t dst = size_t(head) * c.head_dim + d;
        if constexpr (TO_HALF) {
            reinterpret_cast<__half*>(mixed_raw)[dst] = __float2half_rn(fminf(fmaxf(val, -65504.0f), 65504.0f));
        } else {
            reinterpret_cast<float*>(mixed_raw)[dst] = val;
        }
    }
}

void combine_tokens_f(float* scores, const __half* values, const int* ids,
                      const float* projected_q, float* mixed, Qwen4SparseConfig c, int count, cudaStream_t stream) {
    combine_tokens_impl<false><<<c.heads, 256, 0, stream>>>(scores, values, ids, projected_q, mixed, c, count);
}

void combine_tokens_h(float* scores, const __half* values, const int* ids,
                      const float* projected_q, __half* mixed_h, Qwen4SparseConfig c, int count, cudaStream_t stream) {
    combine_tokens_impl<true><<<c.heads, 256, 0, stream>>>(scores, values, ids, projected_q, mixed_h, c, count);
}

} // namespace

size_t qwen4_sparse_sort_workspace_size(int groups) {
    size_t bytes = 0;
    const uint64_t* input = nullptr;
    uint64_t* output = nullptr;
    QV_CUDA_CHECK(cub::DeviceRadixSort::SortKeysDescending(nullptr, bytes, input, output, groups));
    return bytes;
}

void qwen4_sparse_attention(const Qwen4SparseConfig& c, const Qwen4SparseWeights& w,
                            const Qwen4SparseState& state, const Qwen4SparseScratch& tmp,
                            const float* input, float* output, int pos,
                            cudaStream_t stream,
                            bool cache_only, int rope_offset) {
    constexpr int threads = 256;
    if (pos < 0 || pos >= state.capacity || c.kv_heads <= 0 || c.heads <= 0 || c.heads % c.kv_heads ||
        c.head_dim <= 0 || c.head_dim > threads || c.index_dim <= 0 || c.index_dim > threads ||
        c.index_heads <= 0 || c.group <= 0 || c.budget < c.group || c.rope_dim < 0 ||
        c.rope_dim % 2 || c.rope_dim > std::min(c.index_dim, c.head_dim)) {
        throw std::invalid_argument("invalid Qwen4 sparse attention dimensions or position");
    }
    const int kv_width = c.kv_heads * c.head_dim;
    xsum32(input, tmp.sums, w.q.K, stream);
    if (!cache_only) gemv_q(w.q, input, tmp.sums, tmp.q, nullptr, stream);
    gemv_q(w.k, input, tmp.sums, tmp.k, nullptr, stream);
    gemv_q(w.v, input, tmp.sums, tmp.v, nullptr, stream);
    gemv_q(w.index_qk, input, tmp.sums, tmp.index_qk, nullptr, stream);

    if (!cache_only) {
        normalize_projected<<<c.heads, threads, 0, stream>>>(
            tmp.q, w.q_scale, 2 * c.head_dim, c.head_dim, c, pos + rope_offset, tmp.q_norm, nullptr);
    }
    normalize_projected<<<c.kv_heads, threads, 0, stream>>>(
        tmp.k, w.k_scale, c.head_dim, c.head_dim, c, pos + rope_offset, nullptr, state.k + size_t(pos) * kv_width);
    append_values<<<(kv_width + threads - 1) / threads, threads, 0, stream>>>(
        tmp.v, state.v + size_t(pos) * kv_width, kv_width);
    append_index_key<<<1, threads, 0, stream>>>(
        tmp.index_qk + c.index_heads * c.index_dim, w.index_k_scale, state.index_sum, state.index_keys, c, pos, rope_offset);
    if (cache_only) return;

    const int groups = (pos + 1) / c.group;
    const int keep = c.budget / c.group;
    const int* ids = nullptr;
    int count = pos + 1;
    if (groups > keep) {
        count = keep * c.group + (pos + 1) % c.group;
        normalize_projected<<<c.index_heads, threads, 0, stream>>>(
            tmp.index_qk, w.index_q_scale, c.index_dim, c.index_dim, c, pos + rope_offset, tmp.index_q_norm, nullptr);
        score_groups<<<(groups + index_warps - 1) / index_warps, index_threads, 0, stream>>>(
            tmp.index_q_norm, state.index_keys, tmp.group_ranks, c, groups);
        size_t workspace_bytes = tmp.sort_workspace_bytes;
        QV_CUDA_CHECK(cub::DeviceRadixSort::SortKeysDescending(
            tmp.sort_workspace, workspace_bytes, tmp.group_ranks, tmp.sorted_group_ranks,
            groups, 0, 64, stream));
        expand_selected<<<(count + threads - 1) / threads, threads, 0, stream>>>(
            tmp.sorted_group_ranks, tmp.selected, keep * c.group, count, c.group, groups);
        ids = tmp.selected;
    }

    const __half* keys = state.k;
    const __half* values = state.v;
    if (tmp.gathered_k) {
        gather_kv<<<count, threads, 0, stream>>>(keys, values, ids, tmp.gathered_k, tmp.gathered_v, kv_width);
        keys = tmp.gathered_k;
        values = tmp.gathered_v;
        ids = nullptr;
    }
    score_tokens<<<dim3(count, c.heads), threads, 0, stream>>>(tmp.q_norm, keys, ids, tmp.logits, c, count);
    combine_tokens_f(tmp.logits, values, ids, tmp.q, tmp.mixed, c, count, stream);
    xsum32(tmp.mixed, tmp.sums, w.out.K, stream);
    gemv_q(w.out, tmp.mixed, tmp.sums, output, nullptr, stream);
}

void qwen4_sparse_attention_seq(LinearPrefill& lp, const Qwen4SparseConfig& c, const Qwen4SparseWeights& w,
                                const Qwen4SparseState& state, const Qwen4SparseScratch& single_tmp,
                                const Qwen4SparseSeqScratch& tmp, const __half* input_h, float* output,
                                int pos0, int T, cudaStream_t stream,
                                bool cache_only, int rope_offset) {
    if (T <= 0) return;
    constexpr int threads = 256;
    if (pos0 < 0 || pos0 + T > state.capacity || c.kv_heads <= 0 || c.heads <= 0 || c.heads % c.kv_heads ||
        c.head_dim <= 0 || c.head_dim > threads || c.index_dim <= 0 || c.index_dim > threads ||
        c.index_heads <= 0 || c.group <= 0 || c.budget < c.group || c.rope_dim < 0 ||
        c.rope_dim % 2 || c.rope_dim > std::min(c.index_dim, c.head_dim)) {
        throw std::invalid_argument("invalid Qwen4 sparse attention seq dimensions or position");
    }

    const int kv_width = c.kv_heads * c.head_dim;
    const int a = c.heads * c.head_dim;
    const int index_qk_stride = (c.index_heads + 1) * c.index_dim;

    if (!cache_only) linear_seq(lp, w.q, input_h, T, tmp.q, stream);
    linear_seq(lp, w.k, input_h, T, tmp.k, stream);
    linear_seq(lp, w.v, input_h, T, tmp.v, stream);
    linear_seq(lp, w.index_qk, input_h, T, tmp.index_qk, stream);

    if (!cache_only) {
        normalize_projected_seq<<<dim3(c.heads, T), threads, 0, stream>>>(
            tmp.q, w.q_scale, c.heads, 2 * c.head_dim, c.head_dim, c, pos0, rope_offset, tmp.q_norm, nullptr, 0);
    }
    normalize_projected_seq<<<dim3(c.kv_heads, T), threads, 0, stream>>>(
        tmp.k, w.k_scale, c.kv_heads, c.head_dim, c.head_dim, c, pos0, rope_offset, nullptr, state.k, pos0);
    append_values_seq<<<dim3((kv_width + threads - 1) / threads, T), threads, 0, stream>>>(
        tmp.v, state.v, kv_width, pos0);
    append_index_key_seq<<<1, threads, 0, stream>>>(
        tmp.index_qk, index_qk_stride, c.index_heads * c.index_dim,
        w.index_k_scale, state.index_sum, state.index_keys, c, pos0, T, rope_offset);
    if (cache_only) return;

    const int keep = c.budget / c.group;
    const bool shared_gather = single_tmp.gathered_k != nullptr && ((pos0 + T) / c.group <= keep);
    if (shared_gather) {
        gather_kv<<<pos0 + T, threads, 0, stream>>>(state.k, state.v, nullptr, single_tmp.gathered_k, single_tmp.gathered_v, kv_width);
    }

    for (int t = 0; t < T; ++t) {
        const int pos = pos0 + t;
        const int groups = (pos + 1) / c.group;
        const int* ids = nullptr;
        int count = pos + 1;
        if (groups > keep) {
            count = keep * c.group + (pos + 1) % c.group;
            normalize_projected<<<c.index_heads, threads, 0, stream>>>(
                tmp.index_qk + size_t(t) * index_qk_stride, w.index_q_scale,
                c.index_dim, c.index_dim, c, pos + rope_offset, single_tmp.index_q_norm, nullptr);
            score_groups<<<(groups + index_warps - 1) / index_warps, index_threads, 0, stream>>>(
                single_tmp.index_q_norm, state.index_keys, single_tmp.group_ranks, c, groups);
            size_t workspace_bytes = single_tmp.sort_workspace_bytes;
            QV_CUDA_CHECK(cub::DeviceRadixSort::SortKeysDescending(
                single_tmp.sort_workspace, workspace_bytes, single_tmp.group_ranks, single_tmp.sorted_group_ranks,
                groups, 0, 64, stream));
            expand_selected<<<(count + threads - 1) / threads, threads, 0, stream>>>(
                single_tmp.sorted_group_ranks, single_tmp.selected, keep * c.group, count, c.group, groups);
            ids = single_tmp.selected;
        }
        const __half* keys = state.k;
        const __half* values = state.v;
        if (shared_gather) {
            keys = single_tmp.gathered_k;
            values = single_tmp.gathered_v;
            ids = nullptr;
        } else if (single_tmp.gathered_k) {
            gather_kv<<<count, threads, 0, stream>>>(keys, values, ids, single_tmp.gathered_k, single_tmp.gathered_v, kv_width);
            keys = single_tmp.gathered_k;
            values = single_tmp.gathered_v;
            ids = nullptr;
        }
        score_tokens<<<dim3(count, c.heads), threads, 0, stream>>>(
            tmp.q_norm + size_t(t) * a, keys, ids, single_tmp.logits, c, count);
        combine_tokens_h(single_tmp.logits, values, ids, tmp.q + size_t(t) * 2 * a,
                         tmp.mixed_h + size_t(t) * a, c, count, stream);
    }

    linear_seq(lp, w.out, tmp.mixed_h, T, output, stream);
}

} // namespace qv::cuda
