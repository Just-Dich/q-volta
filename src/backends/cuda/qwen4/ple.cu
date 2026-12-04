#include "ple.h"
#include "../kernels/elementwise.h"

#include <stdexcept>

namespace qv::cuda {
namespace {

__global__ void gate_values(const float* key, const float* query, const float* value,
                            float* gated, int hidden) {
    __shared__ float reduction[32];
    const int offset = blockIdx.x * hidden;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        sum += key[offset + i] * query[offset + i];
    }
    const float dot = block_sum(sum, reduction) * rsqrtf(float(hidden));
    const float transformed = dot == 0.0f ? 0.0f : copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
    const float gate = 1.0f / (1.0f + expf(-transformed));
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        gated[offset + i] = gate * value[i];
    }
}

__global__ void apply_conv(float* residual, const float* gated, const float* normalized,
                           float* history, const float* kernel, int features,
                           int taps, int dilation, int pos) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= features) {
        return;
    }
    const int length = (taps - 1) * dilation;
    const float* weights = kernel + size_t(i) * taps;
    float sum = 0.0f;
    for (int tap = 0; tap < taps - 1; ++tap) {
        const int position = pos - (taps - 1 - tap) * dilation;
        if (position >= 0) {
            sum += weights[tap] * history[size_t(position % length) * features + i];
        }
    }
    sum += weights[taps - 1] * normalized[i];
    residual[i] += gated[i] + sum / (1.0f + expf(-sum));
    if (length > 0) {
        history[size_t(pos % length) * features + i] = normalized[i];
    }
}

} // namespace

void qwen4_ple(const Qwen4PleWeights& w, const Qwen4PleScratch& tmp,
               const Qwen4NgramTable& table, std::span<const int64_t> rows,
               float* residual, float* history, int streams, int hidden,
               int pos, float eps, cudaStream_t stream) {
    constexpr int threads = 256;
    const int width = table.row_width();
    if (pos < 0 || w.taps <= 0 || w.dilation <= 0 || rows.size() * width != size_t(w.key.K) ||
        w.key.K != w.value.K || w.key.N != streams * hidden || w.value.N != hidden) {
        throw std::invalid_argument("invalid Qwen4 PLE dimensions or position");
    }
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto row = table.row(rows[i]);
        QV_CUDA_CHECK(cudaMemcpyAsync(tmp.row_codes, row.codes.data(), row.codes.size(),
                                      cudaMemcpyHostToDevice, stream));
        QV_CUDA_CHECK(cudaMemcpyAsync(tmp.row_meta, row.scale_min.data(), row.scale_min.size(),
                                      cudaMemcpyHostToDevice, stream));
        const QMat matrix{tmp.row_codes, tmp.row_meta, 1, width, row.bits, row.group == 128 ? 7 : 6};
        embed(matrix, tmp.zero, tmp.embedding + i * width, stream);
    }
    xsum32(tmp.embedding, tmp.sums, w.key.K, stream);
    gemv_q(w.key, tmp.embedding, tmp.sums, tmp.key, nullptr, stream);
    gemv_q(w.value, tmp.embedding, tmp.sums, tmp.value, nullptr, stream);

    for (int j = 0; j < streams; ++j) {
        const int offset = j * hidden;
        rmsnorm(tmp.key + offset, w.key_scale + offset, tmp.key_norm + offset, nullptr, hidden, eps, stream);
        rmsnorm(residual + offset, w.query_scale + offset, tmp.query + offset, nullptr, hidden, eps, stream);
    }
    gate_values<<<streams, threads, 0, stream>>>(tmp.key_norm, tmp.query, tmp.value, tmp.gated, hidden);
    for (int j = 0; j < streams; ++j) {
        const int offset = j * hidden;
        rmsnorm(tmp.gated + offset, w.conv_scale + offset, tmp.normalized + offset, nullptr, hidden, eps, stream);
    }
    const int features = streams * hidden;
    apply_conv<<<(features + threads - 1) / threads, threads, 0, stream>>>(
        residual, tmp.gated, tmp.normalized, history, w.conv_kernel, features, w.taps, w.dilation, pos);
}

} // namespace qv::cuda
