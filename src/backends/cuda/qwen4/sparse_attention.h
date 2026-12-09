#pragma once

#include "../kernels/gemv.h"
#include "../kernels/linear_prefill.h"
#include <cstdint>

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
    int* selected;              // budget + group - 1
    float* logits;              // heads * (budget + group - 1)
    float* mixed;               // heads * head_dim
    float* sums;                // max(q.K, out.K) / 32
    __half* gathered_k = nullptr;  // [budget + group - 1, kv_heads * head_dim]
    __half* gathered_v = nullptr;
    uint64_t* group_ranks = nullptr;
    uint64_t* sorted_group_ranks = nullptr;
    void* sort_workspace = nullptr;
    size_t sort_workspace_bytes = 0;
};

struct Qwen4SparseSeqScratch {
    float* q;        // T * 2 * heads * head_dim
    float* k;        // T * kv_heads * head_dim
    float* v;        // T * kv_heads * head_dim
    float* index_qk; // T * (index_heads + 1) * index_dim
    float* q_norm;   // T * heads * head_dim
    __half* mixed_h; // T * heads * head_dim
};

size_t qwen4_sparse_sort_workspace_size(int groups);

// The cache is written at pos. Callers provide contiguous positions per sequence.
void qwen4_sparse_attention(const Qwen4SparseConfig& c, const Qwen4SparseWeights& w,
                            const Qwen4SparseState& state, const Qwen4SparseScratch& tmp,
                            const float* input, float* output, int pos,
                            cudaStream_t stream,
                            bool cache_only = false, int rope_offset = 0);

void qwen4_sparse_attention_seq(LinearPrefill& lp, const Qwen4SparseConfig& c, const Qwen4SparseWeights& w,
                                const Qwen4SparseState& state, const Qwen4SparseScratch& single_tmp,
                                const Qwen4SparseSeqScratch& tmp, const __half* input_h, float* output,
                                int pos0, int T, cudaStream_t stream,
                                bool cache_only = false, int rope_offset = 0);

} // namespace qv::cuda
