#include "linear_attention.h"
#include "../recurrent/gdn.h"

#include <stdexcept>

namespace qv::cuda {

void qwen4_linear_attention(const Qwen4LinearAttentionWeights& w,
                            const Qwen4LinearAttentionScratch& tmp,
                            const float* input, float* output, float* conv_state, float* recurrent_state,
                            int key_heads, int value_heads, float eps, cudaStream_t stream) {
    constexpr int head_dim = 128;
    const int value_width = value_heads * head_dim;
    if (key_heads <= 0 || value_heads <= 0 || value_heads % key_heads != 0 ||
        w.qkv.N != (2 * key_heads + value_heads) * head_dim ||
        w.z.N != value_width || w.out.K != value_width ||
        w.alpha.N != value_heads || w.beta.N != value_heads ||
        w.z.K != w.qkv.K || w.alpha.K != w.qkv.K || w.beta.K != w.qkv.K) {
        throw std::invalid_argument("invalid Qwen4 linear attention dimensions");
    }

    xsum32(input, tmp.sums, w.qkv.K, stream);
    gemv_q(w.qkv, input, tmp.sums, tmp.qkv, nullptr, stream);
    gemv_q(w.z, input, tmp.sums, tmp.z, nullptr, stream);
    gemv_f16_dual(w.alpha, w.beta, input, tmp.alpha, tmp.beta, stream);
    conv_step(tmp.qkv, w.conv, conv_state, tmp.convolved, w.qkv.N, stream);

    GdnStepArgs args{tmp.convolved, tmp.alpha, tmp.beta, w.a_neg, w.dt_bias, tmp.z, w.norm,
                     recurrent_state, tmp.mixed, key_heads, value_heads, head_dim, head_dim, eps, {}};
    args.sigmoid_gate = true;
    gdn_step(args, stream);
    xsum32(tmp.mixed, tmp.sums, value_width, stream);
    gemv_q(w.out, tmp.mixed, tmp.sums, output, nullptr, stream);
}

} // namespace qv::cuda
