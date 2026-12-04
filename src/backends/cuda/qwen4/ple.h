#pragma once

#include "../kernels/gemv.h"
#include "qv/qwen4_ngram.h"

namespace qv::cuda {

struct Qwen4PleWeights {
    QMat key, value;
    const float* key_scale;   // RMSNorm scale, already 1 + checkpoint weight
    const float* query_scale;
    const float* conv_scale;
    const float* conv_kernel; // [streams * hidden, taps], oldest tap first
    int taps, dilation;
};

struct Qwen4PleScratch {
    uint32_t* row_codes; // one packed row, up to row_width bytes
    __half2* row_meta;    // one row, up to row_width / 64 entries
    const int* zero;      // device scalar with value zero, for one-row embedding lookup
    float* embedding;    // key.K
    float* sums;         // key.K / 32
    float* key;          // streams * hidden
    float* key_norm;     // streams * hidden
    float* query;        // streams * hidden
    float* value;        // hidden
    float* gated;        // streams * hidden
    float* normalized;   // streams * hidden
};

// Adds a token's PLE contribution to residual in place. Use consecutive positions
// starting at zero. History has (taps - 1) * dilation token rows per sequence.
void qwen4_ple(const Qwen4PleWeights& w, const Qwen4PleScratch& tmp,
               const Qwen4NgramTable& table, std::span<const int64_t> rows,
               float* residual, float* history, int streams, int hidden,
               int pos, float eps, cudaStream_t stream);

} // namespace qv::cuda
