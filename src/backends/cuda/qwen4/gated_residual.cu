#include "gated_residual.h"
#include "../kernels/elementwise.h"

namespace qv::cuda {
namespace {

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__global__ void scale_silu(float* values, int n, int streams) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float x = values[i] / streams;
        values[i] = x * sigmoid(x);
    }
}

__global__ void mix_streams(const float* normalized, const float* logits, float* mixed,
                             int streams, int hidden) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) {
        float sum = 0.0f;
        for (int j = 0; j < streams; ++j) {
            const int index = j * hidden + i;
            sum += sigmoid(logits[index]) * normalized[index];
        }
        mixed[i] = sum / streams;
    }
}

__global__ void injection_gates(const float* weights, const float* normalized, float* gates,
                                int streams, int features) {
    __shared__ float reduction[32];
    const float* row = weights + size_t(blockIdx.x) * features;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < features; i += blockDim.x) {
        sum += row[i] * normalized[i];
    }
    const float dot = block_sum(sum, reduction);
    if (threadIdx.x == 0) {
        gates[blockIdx.x] = 2.0f * sigmoid(dot / streams);
    }
}

__global__ void inject_output(float* residual, const float* output, const float* injection,
                              int features, int hidden) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < features) {
        residual[i] += output[i % hidden] * injection[i / hidden];
    }
}

} // namespace

void qwen4_mix_residual(const Qwen4GatedResidualWeights& w, const Qwen4GatedResidualScratch& tmp,
                        const float* input, float* mixed, float* injection,
                        int streams, int hidden, float eps, cudaStream_t stream) {
    constexpr int threads = 256;
    const int features = streams * hidden;
    for (int i = 0; i < streams; ++i) {
        const int offset = i * hidden;
        rmsnorm(input + offset, w.norm_scale + offset, tmp.normalized + offset,
                tmp.sums + offset / 32, hidden, eps, stream);
    }
    gemv_q(w.down, tmp.normalized, tmp.sums, tmp.lowrank, nullptr, stream);
    scale_silu<<<(w.down.N + threads - 1) / threads, threads, 0, stream>>>(tmp.lowrank, w.down.N, streams);
    xsum32(tmp.lowrank, tmp.sums, w.down.N, stream);
    gemv_q(w.up, tmp.lowrank, tmp.sums, tmp.mix_logits, nullptr, stream);
    mix_streams<<<(hidden + threads - 1) / threads, threads, 0, stream>>>(
        tmp.normalized, tmp.mix_logits, mixed, streams, hidden);
    if (w.inject) {
        injection_gates<<<streams, threads, 0, stream>>>(w.inject, tmp.normalized, injection, streams, features);
    }
}

void qwen4_inject_residual(float* residual, const float* output, const float* injection,
                           int streams, int hidden, cudaStream_t stream) {
    constexpr int threads = 256;
    const int features = streams * hidden;
    inject_output<<<(features + threads - 1) / threads, threads, 0, stream>>>(
        residual, output, injection, features, hidden);
}

} // namespace qv::cuda
