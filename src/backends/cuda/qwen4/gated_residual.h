#pragma once

#include "../kernels/gemv.h"

namespace qv::cuda {

struct Qwen4GatedResidualWeights {
    const float* norm_scale; // precomputed 1 + checkpoint weight
    QMat down;
    QMat up;
    const float* inject; // row-major [streams, streams * hidden], or nullptr for final mixer
};

struct Qwen4GatedResidualScratch {
    float* normalized; // streams * hidden
    float* lowrank;    // down.N
    float* mix_logits; // streams * hidden
    float* sums;       // streams * hidden / 32
};

// Output and scratch must be distinct from input. If weights.inject is set,
// injection must point to a device buffer with one float per stream.
void qwen4_mix_residual(const Qwen4GatedResidualWeights& weights,
                        const Qwen4GatedResidualScratch& scratch,
                        const float* input, float* mixed, float* injection,
                        int streams, int hidden, float eps, cudaStream_t stream);

// Add a sublayer's output to each residual stream using its injection gate.
void qwen4_inject_residual(float* residual, const float* output, const float* injection,
                           int streams, int hidden, cudaStream_t stream);

} // namespace qv::cuda
