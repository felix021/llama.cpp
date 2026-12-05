#pragma once

#include "common.cuh"

struct ggml_cuda_situ_scales {
    float gate_scale_in, gate_bias_in, gate_scale_out, gate_bias_out;
    float up_scale_in,   up_bias_in,   up_scale_out,   up_bias_out;
};

static __device__ __forceinline__ float ggml_cuda_situ(float gate, float up, const ggml_cuda_situ_scales & s) {
    const float a = __fmaf_rn(s.gate_scale_out, tanhf(__fmaf_rn(s.gate_scale_in, gate, s.gate_bias_in)), s.gate_bias_out);
    const float b = __fmaf_rn(s.up_scale_out, tanhf(__fmaf_rn(s.up_scale_in, up, s.up_bias_in)), s.up_bias_out);
    const float sig = 1.0f / (1.0f + expf(-gate));
    return __fmul_rn(__fmul_rn(sig, a), b);
}

// Fused SiTU gate, the chain over the two halves g, u of a gate_up product (views into the same tensor)
//   a = sa1*tanh(sa0*g + ba0) + ba1, b = sb1*tanh(sb0*u + bb0) + bb1     (SCALE, TANH, SCALE)
//   y = (sigmoid(g)*a)*b                                                  (SIGMOID, MUL, MUL)
// in one kernel with the rounding of the separate ops. g and u: rows of n elements, row stride s (elements).
// scales: {sa0, ba0, sa1, ba1, sb0, bb0, sb1, bb1}
void ggml_cuda_op_situ_fused(ggml_backend_cuda_context & ctx, const ggml_tensor * g, const ggml_tensor * u,
        const ggml_cuda_situ_scales & scales, ggml_tensor * dst);

void ggml_cuda_mmq_situ(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * g, const ggml_tensor * u, const ggml_cuda_situ_scales & scales);

void quantize_mmq_situ_cuda(const float * g, const float * u, const ggml_cuda_situ_scales & scales,
        const int32_t * ids, void * vy, ggml_type type_src0,
        int64_t n_cols, int64_t stride, int64_t n_cols_padded, int64_t n_rows, cudaStream_t stream);
