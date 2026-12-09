#include "moe.h"
#include "../kernels/elementwise.h"
#include "../kernels/elementwise_seq.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace qv::cuda {
namespace {

__device__ __forceinline__ float clamp_h(float x) {
    return fminf(fmaxf(x, -65504.0f), 65504.0f);
}

__global__ void scale_rows_init(float* output, const float* input, const float* scales, int hidden) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i < hidden) {
        const size_t idx = size_t(t) * hidden + i;
        output[idx] = input[idx] * scales[t];
    }
}

__global__ void gather_rows_f16(const __half* input_h, const int* tok_ids, int hidden, __half* out_h) {
    const int row = blockIdx.x;
    const int t = tok_ids[row];
    const __half* src = input_h + size_t(t) * hidden;
    __half* dst = out_h + size_t(row) * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        dst[i] = src[i];
    }
}

__global__ void silu_mul_split_f16(const float* gate_up, __half* act_h, int m, int inter) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = size_t(m) * inter;
    if (idx >= total) return;
    const size_t row = idx / inter;
    const size_t col = idx % inter;
    const float* row_p = gate_up + row * size_t(2 * inter);
    const float g = row_p[col];
    const float u = row_p[inter + col];
    act_h[idx] = __float2half_rn(clamp_h(silu(g) * u));
}

__global__ void scatter_add_rows(float* output, const float* down, const int* tok_ids, const float* tok_wts, int hidden) {
    const int row = blockIdx.x;
    const int t = tok_ids[row];
    const float w = tok_wts[row];
    const float* src = down + size_t(row) * hidden;
    float* dst = output + size_t(t) * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        dst[i] += src[i] * w;
    }
}

__global__ void moe_logits(const float* router, const float* shared, const float* input,
                           float* logits, int hidden, int experts) {
    __shared__ float reduction[32];
    const int row = blockIdx.x;
    const float* weights = row == experts ? shared : router + size_t(row) * hidden;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        sum += weights[i] * input[i];
    }
    const float dot = block_sum(sum, reduction);
    if (threadIdx.x == 0) {
        logits[row] = dot;
    }
}

__global__ void moe_logits_pair(const float* router, const float* shared, const float* input,
                                float* logits, int hidden, int experts) {
    __shared__ float reduction[32];
    const int row = blockIdx.x;
    const int t = blockIdx.y;
    const float* weights = row == experts ? shared : router + size_t(row) * hidden;
    const float* x = input + size_t(t) * hidden;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        sum += weights[i] * x[i];
    }
    const float dot = block_sum(sum, reduction);
    if (threadIdx.x == 0) {
        logits[size_t(t) * (experts + 1) + row] = dot;
    }
}

__global__ void scaled_add(float* output, const float* input, float scale, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        output[i] += input[i] * scale;
    }
}

GemvCfg expert_gemv_cfg(const QMat& w) {
    static const char* override_cfg = std::getenv("QV_GEMV_CFG");
    if (override_cfg || w.K > 2048) return gemv_default_cfg(w);
    // Each warp covers 1024 input elements. Extra warps in the default
    // kernel contribute only zero for these expert matrix widths.
    return {4, w.K <= 1024 ? 1 : 2};
}

QMat expert_at(QMat first, int index) {
    const size_t row = size_t(index) * first.N;
    const size_t groups = row * (first.K >> first.gshift);
    first.q += row * (first.K / 32) * first.bits;
    if (first.sm8) {
        first.sm8 += groups;
        first.rs += row;
    } else {
        first.sm += groups;
    }
    return first;
}

} // namespace

void qwen4_select_experts(std::span<const float> logits,
                          std::span<Qwen4ExpertRoute> route, bool normalize_topk) {
    if (route.empty() || route.size() > logits.size()) {
        throw std::invalid_argument("invalid Qwen4 expert count");
    }
    std::fill(route.begin(), route.end(), Qwen4ExpertRoute{-1, 0.0f});
    for (size_t i = 0; i < logits.size(); ++i) {
        const float logit = logits[i];
        if (!std::isfinite(logit)) {
            throw std::invalid_argument("non-finite Qwen4 router logit");
        }
        const auto place = std::find_if(route.begin(), route.end(), [logit](const auto& entry) {
            return entry.expert == -1 || logit > entry.weight;
        });
        if (place != route.end()) {
            std::move_backward(place, route.end() - 1, route.end());
            *place = {int(i), logit};
        }
    }

    const float maximum = route.front().weight;
    float sum = 0.0f;
    for (auto& entry : route) {
        entry.weight = std::exp(entry.weight - maximum);
        sum += entry.weight;
    }
    if (!normalize_topk) {
        sum = 0.0f;
        for (const float logit : logits) {
            sum += std::exp(logit - maximum);
        }
    }
    for (auto& entry : route) {
        entry.weight /= sum;
    }
}

void qwen4_moe(const Qwen4MoeWeights& w, const Qwen4MoeScratch& tmp,
               const float* input, float* output, std::span<float> host_logits,
               std::span<Qwen4ExpertRoute> routes, bool normalize_topk, cudaStream_t stream) {
    if (host_logits.size() < 2) {
        throw std::invalid_argument("Qwen4 router scratch is too small");
    }
    constexpr int threads = 256;
    const int hidden = w.expert_gate_up.K;
    const int experts = int(host_logits.size()) - 1;
    const int blocks = (hidden + threads - 1) / threads;
    moe_logits<<<experts + 1, threads, 0, stream>>>(w.router, w.shared_gate, input, tmp.logits, hidden, experts);
    QV_CUDA_CHECK(cudaMemcpyAsync(host_logits.data(), tmp.logits, host_logits.size_bytes(), cudaMemcpyDeviceToHost, stream));
    QV_CUDA_CHECK(cudaStreamSynchronize(stream));
    qwen4_select_experts(host_logits.first(experts), routes, normalize_topk);

    xsum32(input, tmp.input_sums, hidden, stream);
    QV_CUDA_CHECK(cudaMemsetAsync(output, 0, size_t(hidden) * sizeof(float), stream));
    const auto gate_cfg = expert_gemv_cfg(w.expert_gate_up);
    const auto down_cfg = expert_gemv_cfg(w.expert_down);
    for (const auto& route : routes) {
        const QMat gate_up = expert_at(w.expert_gate_up, route.expert);
        const QMat down = expert_at(w.expert_down, route.expert);
        gemv_q(gate_up, input, tmp.input_sums, tmp.gate_up, nullptr, stream, gate_cfg);
        silu_mul(tmp.gate_up, tmp.gate_up + down.K, tmp.activated, tmp.act_sums, down.K, stream);
        gemv_q(down, tmp.activated, tmp.act_sums, tmp.down, nullptr, stream, down_cfg);
        scaled_add<<<blocks, threads, 0, stream>>>(output, tmp.down, route.weight, hidden);
    }

    const int shared_width = w.shared_down_proj.K;
    gemv_q(w.shared_gate_proj, input, tmp.input_sums, tmp.gate_up, nullptr, stream,
           expert_gemv_cfg(w.shared_gate_proj));
    gemv_q(w.shared_up_proj, input, tmp.input_sums, tmp.gate_up + shared_width, nullptr, stream,
           expert_gemv_cfg(w.shared_up_proj));
    silu_mul(tmp.gate_up, tmp.gate_up + shared_width, tmp.activated, tmp.act_sums, shared_width, stream);
    gemv_q(w.shared_down_proj, tmp.activated, tmp.act_sums, tmp.down, nullptr, stream,
           expert_gemv_cfg(w.shared_down_proj));
    const float scale = 1.0f / (1.0f + std::exp(-host_logits.back()));
    scaled_add<<<blocks, threads, 0, stream>>>(output, tmp.down, scale, hidden);
}

void qwen4_moe_pair(const Qwen4MoeWeights& w, const Qwen4MoeScratch& tmp,
                    const float* input, float* output, std::span<float> host_logits_pair,
                    std::span<Qwen4ExpertRoute> routes0, std::span<Qwen4ExpertRoute> routes1,
                    bool normalize_topk, cudaStream_t stream) {
    if (host_logits_pair.size() < 4 || (host_logits_pair.size() & 1u) != 0) {
        throw std::invalid_argument("Qwen4 router pair scratch size is invalid");
    }
    constexpr int threads = 256;
    const int hidden = w.expert_gate_up.K;
    const int inter = w.expert_down.K;
    const int shared_width = w.shared_down_proj.K;
    const int ew = std::max(inter, shared_width);
    const int experts = int(host_logits_pair.size() / 2) - 1;
    const int blocks = (hidden + threads - 1) / threads;

    moe_logits_pair<<<dim3(experts + 1, 2), threads, 0, stream>>>(
        w.router, w.shared_gate, input, tmp.logits, hidden, experts);
    QV_CUDA_CHECK(cudaMemcpyAsync(host_logits_pair.data(), tmp.logits, host_logits_pair.size_bytes(),
                                  cudaMemcpyDeviceToHost, stream));
    QV_CUDA_CHECK(cudaStreamSynchronize(stream));
    qwen4_select_experts(host_logits_pair.subspan(0, experts), routes0, normalize_topk);
    qwen4_select_experts(host_logits_pair.subspan(experts + 1, experts), routes1, normalize_topk);

    xsum32(input, tmp.input_sums, 2 * hidden, stream);
    QV_CUDA_CHECK(cudaMemsetAsync(output, 0, size_t(2) * hidden * sizeof(float), stream));

    const float* x0 = input;
    const float* x1 = input + hidden;
    const float* s0 = tmp.input_sums;
    const float* s1 = tmp.input_sums + hidden / 32;
    float* gu0 = tmp.gate_up;
    float* gu1 = tmp.gate_up + 2 * ew;
    float* act0 = tmp.activated;
    float* act1 = tmp.activated + ew;
    float* as0 = tmp.act_sums;
    float* as1 = tmp.act_sums + ew / 32;
    float* dn0 = tmp.down;
    float* dn1 = tmp.down + hidden;
    float* y0 = output;
    float* y1 = output + hidden;

    const auto gate_cfg = expert_gemv_cfg(w.expert_gate_up);
    const auto down_cfg = expert_gemv_cfg(w.expert_down);
    auto run_single = [&](int expert, float weight, const float* x, const float* xs, float* y) {
        const QMat gate_up = expert_at(w.expert_gate_up, expert);
        const QMat down = expert_at(w.expert_down, expert);
        gemv_q(gate_up, x, xs, gu0, nullptr, stream, gate_cfg);
        silu_mul(gu0, gu0 + inter, act0, as0, inter, stream);
        gemv_q(down, act0, as0, dn0, nullptr, stream, down_cfg);
        scaled_add<<<blocks, threads, 0, stream>>>(y, dn0, weight, hidden);
    };

    std::vector<bool> matched1(routes1.size(), false);
    for (const auto& r0 : routes0) {
        int match_idx = -1;
        for (size_t j = 0; j < routes1.size(); ++j) {
            if (!matched1[j] && routes1[j].expert == r0.expert) {
                match_idx = int(j);
                matched1[j] = true;
                break;
            }
        }
        if (match_idx >= 0) {
            const float w1 = routes1[size_t(match_idx)].weight;
            const QMat gate_up = expert_at(w.expert_gate_up, r0.expert);
            const QMat down = expert_at(w.expert_down, r0.expert);
            gemv_q_pair(gate_up, x0, s0, gu0, x1, s1, gu1, stream);
            silu_mul(gu0, gu0 + inter, act0, as0, inter, stream);
            silu_mul(gu1, gu1 + inter, act1, as1, inter, stream);
            gemv_q_pair(down, act0, as0, dn0, act1, as1, dn1, stream);
            scaled_add<<<blocks, threads, 0, stream>>>(y0, dn0, r0.weight, hidden);
            scaled_add<<<blocks, threads, 0, stream>>>(y1, dn1, w1, hidden);
        } else {
            run_single(r0.expert, r0.weight, x0, s0, y0);
        }
    }
    for (size_t j = 0; j < routes1.size(); ++j) {
        if (!matched1[j]) {
            run_single(routes1[j].expert, routes1[j].weight, x1, s1, y1);
        }
    }

    gemv_q_pair(w.shared_gate_proj, x0, s0, gu0, x1, s1, gu1, stream);
    gemv_q_pair(w.shared_up_proj, x0, s0, gu0 + shared_width, x1, s1, gu1 + shared_width, stream);
    silu_mul(gu0, gu0 + shared_width, act0, as0, shared_width, stream);
    silu_mul(gu1, gu1 + shared_width, act1, as1, shared_width, stream);
    gemv_q_pair(w.shared_down_proj, act0, as0, dn0, act1, as1, dn1, stream);
    const float sc0 = 1.0f / (1.0f + std::exp(-host_logits_pair[experts]));
    const float sc1 = 1.0f / (1.0f + std::exp(-host_logits_pair[2 * experts + 1]));
    scaled_add<<<blocks, threads, 0, stream>>>(y0, dn0, sc0, hidden);
    scaled_add<<<blocks, threads, 0, stream>>>(y1, dn1, sc1, hidden);
}

void qwen4_moe_seq(LinearPrefill& lp, const Qwen4MoeWeights& w,
                   const Qwen4MoeSeqScratch& tmp,
                   const float* input_f32, const __half* input_h, float* output,
                   int T, int experts, int topk, bool normalize_topk, cudaStream_t stream) {
    if (T <= 0) return;
    if (experts <= 0 || topk <= 0 || topk > experts) {
        throw std::invalid_argument("invalid Qwen4 MoE seq configuration");
    }
    constexpr int threads = 256;
    const int hidden = w.expert_gate_up.K;
    const int inter = w.expert_down.K;
    const int shared_width = w.shared_down_proj.K;
    const int stride = experts + 1;

    const float one = 1.0f, zero = 0.0f;
    if (cublasSgemm(lp.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    experts, T, hidden,
                    &one, w.router, hidden,
                    input_f32, hidden,
                    &zero, tmp.logits, stride) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cuBLAS router sgemm failed in qwen4_moe_seq");
    }
    if (cublasSgemm(lp.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    1, T, hidden,
                    &one, w.shared_gate, hidden,
                    input_f32, hidden,
                    &zero, tmp.logits + experts, stride) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cuBLAS shared_gate sgemm failed in qwen4_moe_seq");
    }
    QV_CUDA_CHECK(cudaMemcpyAsync(tmp.host_logits, tmp.logits, size_t(T) * stride * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
    QV_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<int> counts(experts, 0), offsets(experts + 1, 0), cursor(experts, 0);
    std::vector<Qwen4ExpertRoute> all_routes(size_t(T) * topk);
    for (int t = 0; t < T; ++t) {
        const float* row = tmp.host_logits + size_t(t) * stride;
        auto route_span = std::span<Qwen4ExpertRoute>(all_routes.data() + size_t(t) * topk, topk);
        qwen4_select_experts(std::span<const float>(row, experts), route_span, normalize_topk);
        for (int k = 0; k < topk; ++k) {
            ++counts[route_span[k].expert];
        }
        tmp.host_shared_wts[t] = 1.0f / (1.0f + std::exp(-row[experts]));
    }
    for (int e = 0; e < experts; ++e) {
        offsets[e + 1] = offsets[e] + counts[e];
        cursor[e] = offsets[e];
    }
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < topk; ++k) {
            const auto& rt = all_routes[size_t(t) * topk + k];
            const int p = cursor[rt.expert]++;
            tmp.host_tok_ids[p] = t;
            tmp.host_tok_wts[p] = rt.weight;
        }
    }

    const size_t total_routes = size_t(T) * topk;
    QV_CUDA_CHECK(cudaMemcpyAsync(tmp.tok_ids, tmp.host_tok_ids, total_routes * sizeof(int),
                                  cudaMemcpyHostToDevice, stream));
    QV_CUDA_CHECK(cudaMemcpyAsync(tmp.tok_wts, tmp.host_tok_wts, total_routes * sizeof(float),
                                  cudaMemcpyHostToDevice, stream));
    QV_CUDA_CHECK(cudaMemcpyAsync(tmp.shared_wts, tmp.host_shared_wts, size_t(T) * sizeof(float),
                                  cudaMemcpyHostToDevice, stream));

    linear_seq(lp, w.shared_gate_proj, input_h, T, tmp.gate_up, stream);
    linear_seq(lp, w.shared_up_proj, input_h, T, tmp.gate_up + size_t(T) * shared_width, stream);
    silu_mul_f16(tmp.gate_up, tmp.gate_up + size_t(T) * shared_width, tmp.act_h, size_t(T) * shared_width, stream);
    linear_seq(lp, w.shared_down_proj, tmp.act_h, T, tmp.down, stream);
    scale_rows_init<<<dim3((hidden + threads - 1) / threads, T), threads, 0, stream>>>(
        output, tmp.down, tmp.shared_wts, hidden);

    for (int e = 0; e < experts; ++e) {
        const int off = offsets[e];
        const int m = offsets[e + 1] - off;
        if (m == 0) continue;
        gather_rows_f16<<<m, threads, 0, stream>>>(input_h, tmp.tok_ids + off, hidden, tmp.x_e);
        linear_seq(lp, expert_at(w.expert_gate_up, e), tmp.x_e, m, tmp.gate_up, stream);
        const size_t act_total = size_t(m) * inter;
        silu_mul_split_f16<<<(unsigned)((act_total + threads - 1) / threads), threads, 0, stream>>>(
            tmp.gate_up, tmp.act_h, m, inter);
        linear_seq(lp, expert_at(w.expert_down, e), tmp.act_h, m, tmp.down, stream);
        scatter_add_rows<<<m, threads, 0, stream>>>(output, tmp.down, tmp.tok_ids + off, tmp.tok_wts + off, hidden);
    }
}

} // namespace qv::cuda
