#include "situ.cuh"

static __global__ void situ_f32(const float * __restrict__ g, const float * __restrict__ u, float * __restrict__ dst,
        const int64_t k, const int64_t n, const int64_t s, const ggml_cuda_situ_scales scales) {
    ggml_cuda_pdl_lc();
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    const int64_t j = (i / n)*s + (i % n);

    ggml_cuda_pdl_sync();
    // SCALE is an FMA (scale*x + bias), TANH tanhf, SIGMOID 1/(1 + exp(-x)), as in their own kernels
    dst[i] = ggml_cuda_situ(g[j], u[j], scales);
}

void ggml_cuda_op_situ_fused(ggml_backend_cuda_context & ctx, const ggml_tensor * g, const ggml_tensor * u,
        const ggml_cuda_situ_scales & scales, ggml_tensor * dst) {
    const int64_t n = g->ne[0];
    const int64_t k = ggml_nelements(dst);
    const int64_t s = g->nb[1] / sizeof(float);

    const int block_size = 256;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(
        dim3((k + block_size - 1)/block_size, 1, 1), dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(situ_f32, launch_params, (const float *) g->data, (const float *) u->data, (float *) dst->data,
        k, n, s, scales);
}
