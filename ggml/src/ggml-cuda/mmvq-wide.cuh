#pragma once

// Exact wide verification on Blackwell with eight routes per token.
static constexpr int wide_expert_count = 128;
static constexpr int wide_expert_top_k = 8;
static constexpr int wide_expert_group = 3;
static constexpr int wide_expert_rows  = 2304;
static constexpr int wide_expert_max_routes = GGML_EXACT_BATCH_MAX*wide_expert_top_k;

// Pack consecutive groups for each expert while retaining every route's original output index.
static __global__ void mmvq_pack_expert_groups(int ids_stride, const int * ids, int n_routes, int * map, int * group_count) {
    __shared__ int route_experts[wide_expert_max_routes];
    __shared__ int groups[wide_expert_count];
    const int expert = threadIdx.x;
    ggml_cuda_pdl_sync();
    for (int route = expert; route < n_routes; route += wide_expert_count) {
        route_experts[route] = ids[(route/wide_expert_top_k)*ids_stride + route%wide_expert_top_k];
    }
    __syncthreads();
    int count = 0;
    for (int route = 0; route < n_routes; ++route) {
        count += route_experts[route] == expert;
    }
    groups[expert] = (count + wide_expert_group - 1)/wide_expert_group;
    __syncthreads();
    int offset = 0;
    for (int before = 0; before < expert; ++before) {
        offset += groups[before];
    }
    if (expert == wide_expert_count - 1) {
        *group_count = offset + groups[expert];
    }
    ggml_cuda_pdl_lc();
    if (!count) {
        return;
    }
    int * output = map + offset*wide_expert_group;
    int filled = 0;
    for (int route = 0; route < n_routes; ++route) {
        if (route_experts[route] == expert) {
            output[filled++] = route;
        }
    }
    for (; filled < groups[expert]*wide_expert_group; ++filled) {
        output[filled] = -1;
    }
}

template<ggml_type type, int columns>
static __device__ __forceinline__ void mmvq_dot_expert_group(const void * weight,
        const block_q8_1 * const (&inputs)[columns], int block, int offset, float (&result)[columns]) {
    if constexpr (type == GGML_TYPE_IQ4_NL) {
        vec_dot_iq4_nl_q8_1_cols(weight, inputs, block, offset, result);
    } else if constexpr (type == GGML_TYPE_IQ3_S) {
        vec_dot_iq3_s_q8_1_cols(weight, inputs, block, offset, result);
    } else {
        static_assert(type == GGML_TYPE_IQ3_XXS);
        vec_dot_iq3_xxs_q8_1_cols(weight, inputs, block, offset, result);
    }
}

static __global__ void mmvq_iq4_expert_group(const void * weight, const block_q8_1 * input, const int * ids,
        const int * map, const int * group_count, int ids_stride, int n_input_channels, int input_stride, float * output) {
    constexpr int rows = 4;
    constexpr int qk = QK4_NL;
    constexpr int qi = QI4_NL;
    constexpr int blocks = 1152/qk;
    const int row = blockIdx.x*rows;
    const int lane = threadIdx.x%32;
    const int warp = threadIdx.x/32;
    ggml_cuda_pdl_sync();
    constexpr int columns = wide_expert_group;
    constexpr int vdr = 2;
    if (blockIdx.y >= *group_count) {
        return;
    }
    int routes[columns];
#pragma unroll
    for (int j = 0; j < columns; ++j) {
        routes[j] = map[blockIdx.y*columns + j];
    }
    const int first = routes[0];
    const int expert = ids[(first/wide_expert_top_k)*ids_stride + first%wide_expert_top_k];
    const int base = (expert*wide_expert_rows + row)*blocks;
    const block_q8_1 * activations[columns];
#pragma unroll
    for (int j = 0; j < columns; ++j) {
        const int route = routes[j] >= 0 ? routes[j] : first;
        const int pos = (route/wide_expert_top_k)*n_input_channels + route%n_input_channels;
        activations[j] = input + pos*input_stride;
    }
    float sum[rows][columns] = {};
    for (int block = threadIdx.x/(qi/vdr); block < blocks; block += 128/(qi/vdr)) {
        const int offset = vdr*(threadIdx.x%(qi/vdr));
        const block_q8_1 * ys[columns];
#pragma unroll
        for (int j = 0; j < columns; ++j) {
            ys[j] = activations[j] + block*(qk/QK8_1);
        }
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            const int wt = base + i*blocks + block;
            float dot[columns];
            mmvq_dot_expert_group<GGML_TYPE_IQ4_NL>(weight, ys, wt, offset, dot);
#pragma unroll
            for (int j = 0; j < columns; ++j) {
                sum[i][j] += dot[j];
            }
        }
    }
    ggml_cuda_pdl_lc();
    __shared__ float partial[3][rows][columns][32];
    if (warp != 0) {
#pragma unroll
        for (int i = 0; i < rows; ++i) {
#pragma unroll
            for (int j = 0; j < columns; ++j) {
                partial[warp-1][i][j][lane] = sum[i][j];
            }
        }
    }
    __syncthreads();
    if (warp != 0) {
        return;
    }
#pragma unroll
    for (int i = 0; i < rows; ++i) {
#pragma unroll
        for (int j = 0; j < columns; ++j) {
#pragma unroll
            for (int w = 0; w < 3; ++w) {
                sum[i][j] += partial[w][i][j][lane];
            }
            const float result = warp_reduce_sum(sum[i][j]);
            if (lane == i && routes[j] >= 0) {
                output[routes[j]*wide_expert_rows + row + i] = result;
            }
        }
    }
}

template<ggml_type type, int columns>
static __device__ __forceinline__ void mmvq_iq3_group_dot(const void * weight, const block_q8_1 * input,
        const int * ids, const int * routes, int ids_stride, int n_input_channels, int input_stride, float * output) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int qi = ggml_cuda_type_traits<type>::qi;
    constexpr int blocks = 2304/qk;
    constexpr int virtual_warps = (blocks*(qi/2) + 31)/32;
    static_assert(virtual_warps <= 4);
    const int lane = threadIdx.x%32;
    const int row = blockIdx.x*4 + threadIdx.x/32;
    constexpr int vdr = 2;
    const int first = routes[0];
    const int expert = ids[(first/wide_expert_top_k)*ids_stride + first%wide_expert_top_k];
    const int base = (expert*wide_expert_rows + row)*blocks;
    const block_q8_1 * activations[columns];
#pragma unroll
    for (int j = 0; j < columns; ++j) {
        const int route = routes[j];
        const int pos = (route/wide_expert_top_k)*n_input_channels + route%n_input_channels;
        activations[j] = input + pos*input_stride;
    }
    float sum[columns] = {};
#pragma unroll
    for (int part = 0; part < virtual_warps; ++part) {
        const int logical_lane = 32*part + lane;
        const int block = logical_lane/(qi/vdr);
        if (block < blocks) {
            const int offset = vdr*(logical_lane%(qi/vdr));
            const block_q8_1 * ys[columns];
#pragma unroll
            for (int j = 0; j < columns; ++j) {
                ys[j] = activations[j] + block*(qk/QK8_1);
            }
            float dot[columns];
            mmvq_dot_expert_group<type>(weight, ys, base + block, offset, dot);
#pragma unroll
            for (int j = 0; j < columns; ++j) {
                // Match the original intra-warp accumulation, then add the virtual warp.
                sum[j] = __fadd_rn(sum[j], __fadd_rn(0.0f, dot[j]));
            }
        }
    }
    ggml_cuda_pdl_lc();
#pragma unroll
    for (int j = 0; j < columns; ++j) {
        const float result = warp_reduce_sum(sum[j]);
        if (lane == 0) {
            output[routes[j]*wide_expert_rows + row] = result;
        }
    }
}

template<ggml_type type>
static __global__ void mmvq_iq3_expert_group(const void * weight, const block_q8_1 * input, const int * ids,
        const int * map, const int * group_count, int ids_stride, int n_input_channels, int input_stride, float * output) {
    ggml_cuda_pdl_sync();
    if (blockIdx.y >= *group_count) {
        return;
    }
    const int * routes = map + blockIdx.y*wide_expert_group;
    if (routes[2] >= 0) {
        mmvq_iq3_group_dot<type, 3>(weight, input, ids, routes, ids_stride, n_input_channels, input_stride, output);
    } else if (routes[1] >= 0) {
        mmvq_iq3_group_dot<type, 2>(weight, input, ids, routes, ids_stride, n_input_channels, input_stride, output);
    } else {
        mmvq_iq3_group_dot<type, 1>(weight, input, ids, routes, ids_stride, n_input_channels, input_stride, output);
    }
}

static void mmvq_launch_wide_experts(ggml_backend_cuda_context & ctx, ggml_type type, const void * weight,
        const block_q8_1 * input, const int32_t * ids, int ids_stride, int tokens,
        int n_input_channels, int input_stride, float * output) {
    const int routes = tokens*wide_expert_top_k;
    const int max_groups = wide_expert_count + (routes - wide_expert_count)/wide_expert_group;
    ggml_cuda_pool_alloc<int32_t> map(ctx.pool(), max_groups*wide_expert_group + 1);
    int32_t * group_count = map.get() + max_groups*wide_expert_group;
    auto stream = ctx.stream();
    const ggml_cuda_kernel_launch_params prep(dim3(1), dim3(wide_expert_count), 0, stream);
    ggml_cuda_kernel_launch(mmvq_pack_expert_groups, prep, ids_stride, ids, routes, map.get(), group_count);
    const ggml_cuda_kernel_launch_params lp(dim3(wide_expert_rows/4, max_groups), dim3(128), 0, stream);
    switch (type) {
        case GGML_TYPE_IQ4_NL:
            ggml_cuda_kernel_launch(mmvq_iq4_expert_group, lp, weight, input, ids,
                    map.get(), group_count, ids_stride, n_input_channels, input_stride, output);
            break;
        case GGML_TYPE_IQ3_XXS:
            ggml_cuda_kernel_launch(mmvq_iq3_expert_group<GGML_TYPE_IQ3_XXS>, lp, weight, input, ids,
                    map.get(), group_count, ids_stride, n_input_channels, input_stride, output);
            break;
        case GGML_TYPE_IQ3_S:
            ggml_cuda_kernel_launch(mmvq_iq3_expert_group<GGML_TYPE_IQ3_S>, lp, weight, input, ids,
                    map.get(), group_count, ids_stride, n_input_channels, input_stride, output);
            break;
        default: GGML_ABORT("unsupported wide expert weight type");
    }
}
