#pragma once

#include "../kernels/gemv.h"
#include "../kernels/linear_prefill.h"
#include <span>

namespace qv::cuda {

struct Qwen4MoeWeights {
    const float* router;      // [experts, hidden]
    const float* shared_gate; // [1, hidden]
    QMat expert_gate_up;      // first expert of a tightly packed stack; gate precedes up
    QMat expert_down;         // first expert of a tightly packed stack
    QMat shared_gate_proj;
    QMat shared_up_proj;
    QMat shared_down_proj;
};

struct Qwen4MoeScratch {
    float* logits;     // experts + 1
    float* gate_up;    // 2 * max(expert_width, shared_width)
    float* activated;  // max(expert_width, shared_width)
    float* down;       // hidden
    float* input_sums; // hidden / 32
    float* act_sums;   // max(expert_width, shared_width) / 32
};

struct Qwen4MoeSeqScratch {
    float* logits = nullptr;        // T * (experts + 1)
    __half* x_e = nullptr;          // T * hidden
    float* gate_up = nullptr;       // T * 2 * max(inter, shared_width)
    __half* act_h = nullptr;        // T * max(inter, shared_width)
    float* down = nullptr;          // T * hidden
    int* tok_ids = nullptr;         // T * topk
    float* tok_wts = nullptr;       // T * topk
    float* shared_wts = nullptr;    // T
    float* host_logits = nullptr;   // pinned T * (experts + 1)
    int* host_tok_ids = nullptr;    // pinned T * topk
    float* host_tok_wts = nullptr;  // pinned T * topk
    float* host_shared_wts = nullptr; // pinned T
};

struct Qwen4ExpertRoute {
    int expert;
    float weight;
};

// Route is returned in descending score order, with smaller IDs breaking ties.
void qwen4_select_experts(std::span<const float> logits,
                          std::span<Qwen4ExpertRoute> route, bool normalize_topk);

// One token. Workspaces are private to the calling sequence. The router is
// copied to the host before dispatching individual quantized expert GEMVs.
void qwen4_moe(const Qwen4MoeWeights& w, const Qwen4MoeScratch& tmp,
               const float* input, float* output, std::span<float> host_logits,
               std::span<Qwen4ExpertRoute> routes, bool normalize_topk, cudaStream_t stream);

// Paired T=2 variant: overlaps common experts and shared expert in a single weight pass.
void qwen4_moe_pair(const Qwen4MoeWeights& w, const Qwen4MoeScratch& tmp,
                    const float* input, float* output, std::span<float> host_logits_pair,
                    std::span<Qwen4ExpertRoute> routes0, std::span<Qwen4ExpertRoute> routes1,
                    bool normalize_topk, cudaStream_t stream);

void qwen4_moe_seq(LinearPrefill& lp, const Qwen4MoeWeights& w,
                   const Qwen4MoeSeqScratch& tmp,
                   const float* input_f32, const __half* input_h, float* output,
                   int T, int experts, int topk, bool normalize_topk, cudaStream_t stream);

} // namespace qv::cuda
