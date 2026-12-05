#include "moe.h"
#include "../kernels/elementwise.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace qv::cuda {
namespace {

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

} // namespace qv::cuda
