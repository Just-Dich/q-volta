#pragma once

#include "../kernels/gemv.h"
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

} // namespace qv::cuda
