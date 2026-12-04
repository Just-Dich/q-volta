#pragma once

#include "../kernels/gemv.h"
#include <span>

namespace qv::cuda {

struct Qwen4SparseConfig {
    int heads, kv_heads, head_dim;
    int index_heads, index_dim, group, budget;
    int rope_dim;
    float rope_theta, eps;
};

struct Qwen4SparseWeights {
    QMat q, k, v, index_qk, out;
    const float* q_scale;  // RMSNorm scale, already 1 + checkpoint weight
    const float* k_scale;
    const float* index_q_scale;
    const float* index_k_scale;
};

struct Qwen4SparseState {
    __half* k;            // [capacity, kv_heads, head_dim]
    __half* v;            // [capacity, kv_heads, head_dim]
    float* index_keys;    // [capacity / group, index_dim]
    float* index_sum;     // [index_dim], overwritten at each group start
    int capacity;
};

struct Qwen4SparseScratch {
    float *q, *k, *v, *index_qk;  // projection outputs
    float* q_norm;              // heads * head_dim
    float* index_q_norm;        // index_heads * index_dim
    float* group_scores;        // capacity / group
    int* selected;              // budget + group - 1
    float* logits;              // heads * (budget + group - 1)
    float* mixed;               // heads * head_dim
    float* sums;                // max(q.K, out.K) / 32
    __half* gathered_k = nullptr;  // [budget + group - 1, kv_heads * head_dim]
    __half* gathered_v = nullptr;
};

// Workspace vectors on the host are needed only beyond the sparse budget.
// The cache is written at pos. Callers provide contiguous positions per sequence.
void qwen4_sparse_attention(const Qwen4SparseConfig& c, const Qwen4SparseWeights& w,
                            const Qwen4SparseState& state, const Qwen4SparseScratch& tmp,
                            const float* input, float* output, int pos,
                            std::span<float> host_scores, std::span<int> host_order,
                            std::span<int> host_selected, cudaStream_t stream,
                            bool cache_only = false, int rope_offset = 0);

} // namespace qv::cuda
