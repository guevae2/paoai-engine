#include "concat.cuh"

#include <stdint.h>

static constexpr int concat_transposed_tile_y(int cc) {
    return GGML_CUDA_CC_IS_RDNA3_5(cc) ? 16 : 8;
}

static_assert(concat_transposed_tile_y(GGML_CUDA_CC_RDNA3_5) == 16);
static_assert(concat_transposed_tile_y(GGML_CUDA_CC_RDNA3) == 8);

// contiguous kernels
template <typename T, int dim>
static __global__ void __launch_bounds__(CUDA_CONCAT_BLOCK_SIZE) concat_cont(const T * x,
                                                                             const T * y,
                                                                             T *       dst,
                                                                             int64_t   ne00,
                                                                             int64_t   ne01,
                                                                             int64_t   ne02,
                                                                             int64_t   ne0,
                                                                             int64_t   ne1,
                                                                             int64_t   ne2) {
    static_assert(dim >= 0 && dim <= 2, "dim must be in [0, 2]");

    const int64_t n = ne0 * ne1 * ne2;

    ggml_cuda_pdl_sync();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) blockDim.x * gridDim.x) {
        if constexpr (dim == 0) {
            const int64_t row = i / ne0;
            const int64_t i0  = i - row * ne0;

            if (i0 < ne00) {
                dst[i] = x[row * ne00 + i0];
            } else {
                dst[i] = y[row * (ne0 - ne00) + (i0 - ne00)];
            }
        } else if constexpr (dim == 1) {
            const int64_t dst_plane  = ne0 * ne1;
            const int64_t src0_plane = ne0 * ne01;
            const int64_t src1_plane = dst_plane - src0_plane;
            const int64_t i2         = i / dst_plane;
            const int64_t i01        = i - i2 * dst_plane;

            if (i01 < src0_plane) {
                dst[i] = x[i2 * src0_plane + i01];
            } else {
                dst[i] = y[i2 * src1_plane + (i01 - src0_plane)];
            }
        } else {
            const int64_t src0_size = ne0 * ne1 * ne02;

            if (i < src0_size) {
                dst[i] = x[i];
            } else {
                dst[i] = y[i - src0_size];
            }
        }
    }
}

template <typename T>
static void concat_cont_cuda(const T * x,
                             const T * y,
                             T *       dst,
                             int64_t   ne00,
                             int64_t   ne01,
                             int64_t   ne02,
                             int64_t   ne0,
                             int64_t   ne1,
                             int64_t   ne2,
                             int       dim,
                             cudaStream_t stream) {
    const int64_t n          = ne0 * ne1 * ne2;
    const int     num_blocks = (n + CUDA_CONCAT_BLOCK_SIZE - 1) / CUDA_CONCAT_BLOCK_SIZE;

    if (dim == 0) {
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, CUDA_CONCAT_BLOCK_SIZE, 0, stream);
        ggml_cuda_kernel_launch(concat_cont<T, 0>, launch_params, x, y, dst, ne00, ne01, ne02, ne0, ne1, ne2);
        return;
    }
    if (dim == 1) {
        concat_cont<T, 1><<<num_blocks, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(x, y, dst, ne00, ne01, ne02, ne0, ne1, ne2);
        return;
    }
    concat_cont<T, 2><<<num_blocks, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(x, y, dst, ne00, ne01, ne02, ne0, ne1, ne2);
}

template <typename T>
static __global__ void concat_transposed_src1_dim0(
        const char * src0, const char * src1, char * dst,
        int64_t ne00, int64_t ne10, int64_t ne11,
        uint64_t nb00, uint64_t nb01, uint64_t nb02,
        uint64_t nb10, uint64_t nb11, uint64_t nb12,
        uint64_t nb0, uint64_t nb1, uint64_t nb2) {
    constexpr int tile = 32;
    __shared__ T values[tile][tile + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int64_t channel0 = blockIdx.x * tile;
    const int64_t token0 = blockIdx.y * tile;
    const int64_t i2 = blockIdx.z;

    ggml_cuda_pdl_sync();

    for (int j = 0; j < tile; j += blockDim.y) {
        const int64_t token = token0 + ty + j;
        const int64_t channel = channel0 + tx;
        if (token < ne10 && channel < ne11) {
            values[ty + j][tx] = *reinterpret_cast<const T *>(src1 + i2 * nb12 + channel * nb11 + token * nb10);
        }
    }
    __syncthreads();

    for (int j = 0; j < tile; j += blockDim.y) {
        const int64_t token = token0 + tx;
        const int64_t channel = channel0 + ty + j;
        if (token < ne10 && channel < ne11) {
            *reinterpret_cast<T *>(dst + i2 * nb2 + channel * nb1 + (ne00 + token) * nb0) = values[tx][ty + j];
        }
    }

    if (blockIdx.y == 0) {
        for (int j = 0; j < tile; j += blockDim.y) {
            const int64_t channel = channel0 + ty + j;
            if (channel < ne11) {
                for (int64_t state = tx; state < ne00; state += tile) {
                    *reinterpret_cast<T *>(dst + i2 * nb2 + channel * nb1 + state * nb0) =
                        *reinterpret_cast<const T *>(src0 + i2 * nb02 + channel * nb01 + state * nb00);
                }
            }
        }
    }
}

#ifdef GGML_PAO_NPU
#include "paoai-npu.h"
// PaoAI (PH1 C2, spec-ph1.md r1): concat_transposed_src1_dim0<uint32_t> with src1 read as bf16 from the NPU's C part (element
// strides e10 / e11 / e12 of C, which has the layout of the f32 dst the unpack writes), widened at load (bits << 16: the bytes
// today's unpack writes); a NaN/Inf bf16 sets bit in flag. Every other line is concat_transposed_src1_dim0's.
static __global__ void pao_concat_t16_dim0(
        const char * src0, const uint16_t * c16, char * dst,
        int64_t ne00, int64_t ne10, int64_t ne11,
        uint64_t nb00, uint64_t nb01, uint64_t nb02,
        int64_t e10, int64_t e11, int64_t e12,
        uint64_t nb0, uint64_t nb1, uint64_t nb2, unsigned * flag, const unsigned bit) {
    constexpr int tile = 32;
    __shared__ uint32_t values[tile][tile + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int64_t channel0 = blockIdx.x * tile;
    const int64_t token0 = blockIdx.y * tile;
    const int64_t i2 = blockIdx.z;
    bool bad = false;

    ggml_cuda_pdl_sync();

    for (int j = 0; j < tile; j += blockDim.y) {
        const int64_t token = token0 + ty + j;
        const int64_t channel = channel0 + tx;
        if (token < ne10 && channel < ne11) {
            const uint16_t u = c16[i2 * e12 + channel * e11 + token * e10];
            bad |= (u & 0x7f80) == 0x7f80;
            values[ty + j][tx] = (uint32_t) u << 16;
        }
    }
    __syncthreads();

    for (int j = 0; j < tile; j += blockDim.y) {
        const int64_t token = token0 + tx;
        const int64_t channel = channel0 + ty + j;
        if (token < ne10 && channel < ne11) {
            *reinterpret_cast<uint32_t *>(dst + i2 * nb2 + channel * nb1 + (ne00 + token) * nb0) = values[tx][ty + j];
        }
    }

    if (blockIdx.y == 0) {
        for (int j = 0; j < tile; j += blockDim.y) {
            const int64_t channel = channel0 + ty + j;
            if (channel < ne11) {
                for (int64_t state = tx; state < ne00; state += tile) {
                    *reinterpret_cast<uint32_t *>(dst + i2 * nb2 + channel * nb1 + state * nb0) =
                        *reinterpret_cast<const uint32_t *>(src0 + i2 * nb02 + channel * nb01 + state * nb00);
                }
            }
        }
    }
    if (bad) {
        atomicOr_system(flag, bit);
    }
}

// The transposed layout test of concat_cuda<uint32_t> (the path this concat takes today), for an F32 concat at dim 0
static bool pao_concat_t_layout(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    using T = uint32_t;
    return ((const int32_t *) dst->op_params)[0] == 0 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
            dst->type == GGML_TYPE_F32 && src1->ne[0] >= 32 && src0->ne[3] == 1 && src1->ne[3] == 1 && dst->ne[3] == 1 &&
            src0->nb[0] == sizeof(T) && src0->nb[1] == src0->ne[0] * sizeof(T) &&
            src1->nb[1] == sizeof(T) && src1->nb[0] == src1->ne[1] * sizeof(T) &&
            dst->nb[0] == sizeof(T) && dst->nb[1] == dst->ne[0] * sizeof(T) &&
            src0->ne[1] == src1->ne[1] && src0->ne[2] == src1->ne[2];
}

bool ggml_cuda_pao_concat_t_ok(const ggml_tensor * dst) {
    return dst->op == GGML_OP_CONCAT && dst->src[0] && dst->src[1] && pao_concat_t_layout(dst->src[0], dst->src[1], dst);
}

// At the top of ggml_cuda_op_concat: src1 is a view of a deferred NPU dst = launch the bf16 kernel, free the C part, true.
// A deferred src1 this launch cannot read as laid out = today's unpack first, then false (the concat below runs as today).
static bool pao_npu_defer_concat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    if (!pao_npu_defer_mode() || !src1) {
        return false;
    }
    const ggml_tensor * root = src1->view_src ? src1->view_src : src1;
    PaoNpuDefer e;
    if (!pao_npu_defer_get(root->data, &e) || e.tag != (const void *) root) {
        return false;
    }
    const int64_t off = (const char *) src1->data - (const char *) root->data;
    const int64_t n = (int64_t) e.valid * e.N;
    const bool ok = e.cls == 1 && e.stream == (const void *) ctx.stream() && pao_concat_t_layout(src0, src1, dst) && off >= 0 &&
            off % 4 == 0 && root->type == GGML_TYPE_F32 && ggml_is_contiguous(root) && ggml_nelements(root) == n &&
            ggml_nelements(src1) == n &&   // PH1R-07: src1 covers the whole dst (the NaN/Inf flag sees every element, as the unpack)
            off / 4 + (src1->ne[0] - 1) * (int64_t) (src1->nb[0] / 4) + (src1->ne[1] - 1) * (int64_t) (src1->nb[1] / 4) +
            (src1->ne[2] - 1) * (int64_t) (src1->nb[2] / 4) < n;
    if (!ok) {
        pao_npu_defer_materialize(root->data);
        return false;
    }
    constexpr int tile = 32;
    const int tile_y = concat_transposed_tile_y(ggml_cuda_info().devices[ggml_cuda_get_device()].cc);
    const dim3 block_dims(tile, tile_y, 1);
    const dim3 block_nums((src1->ne[1] + tile - 1) / tile, (src1->ne[0] + tile - 1) / tile, src1->ne[2]);
    pao_concat_t16_dim0<<<block_nums, block_dims, 0, ctx.stream()>>>(
        (const char *) src0->data, e.c16 + off / 4, (char *) dst->data,
        src0->ne[0], src1->ne[0], src1->ne[1],
        src0->nb[0], src0->nb[1], src0->nb[2],
        (int64_t) (src1->nb[0] / 4), (int64_t) (src1->nb[1] / 4), (int64_t) (src1->nb[2] / 4),
        dst->nb[0], dst->nb[1], dst->nb[2], e.flag, e.bit);
    CUDA_CHECK(cudaGetLastError());
    pao_npu_defer_done(root->data);
    return true;
}
#endif

// non-contiguous kernel (slow)
template <typename T, int dim>
static __global__ void __launch_bounds__(CUDA_CONCAT_BLOCK_SIZE)
    concat_non_cont(
        const char * src0,
        const char * src1,
              char * dst,
           int64_t   ne00,
           int64_t   ne01,
           int64_t   ne02,
           int64_t   ne03,
          uint64_t   nb00,
          uint64_t   nb01,
          uint64_t   nb02,
          uint64_t   nb03,
           int64_t /*ne10*/,
           int64_t /*ne11*/,
           int64_t /*ne12*/,
           int64_t /*ne13*/,
          uint64_t   nb10,
          uint64_t   nb11,
          uint64_t   nb12,
          uint64_t   nb13,
           int64_t   ne0,
           int64_t /*ne1*/,
           int64_t /*ne2*/,
           int64_t /*ne3*/,
          uint64_t   nb0,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3) {
    static_assert(dim >= 0 && dim <= 3, "dim must be in [0, 3]");

    const int64_t i3 = blockIdx.z;
    const int64_t i2 = blockIdx.y;
    const int64_t i1 = blockIdx.x;

    const T * x;

    for (int64_t i0 = threadIdx.x; i0 < ne0; i0 += blockDim.x) {
        if (i0 < ne00 && i1 < ne01 && i2 < ne02 && i3 < ne03) {
            x = (const T *)(src0 + i3*nb03 + i2*nb02 + i1*nb01 + i0*nb00);
        } else {
            if constexpr (dim == 0) {
                x = (const T *)(src1 + i3*nb13 + i2*nb12 + i1*nb11 + (i0 - ne00)*nb10);
            } else if constexpr (dim == 1) {
                x = (const T *)(src1 + i3*nb13 + i2*nb12 + (i1 - ne01)*nb11 + i0*nb10);
            } else if constexpr (dim == 2) {
                x = (const T *)(src1 + i3*nb13 + (i2 - ne02)*nb12 + i1*nb11 + i0*nb10);
            } else if constexpr (dim == 3) {
                x = (const T *)(src1 + (i3 - ne03)*nb13 + i2*nb12 + i1*nb11 + i0*nb10);
            }
        }

        T * y = (T *)(dst + i3*nb3 + i2*nb2 + i1*nb1 + i0*nb0);

        *y = *x;
    }
}

template <typename T>
static void concat_cuda(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, int dim, cudaStream_t stream) {
    if (dim == 0 && src1->ne[0] >= 32 && src0->ne[3] == 1 && src1->ne[3] == 1 && dst->ne[3] == 1 &&
            src0->nb[0] == sizeof(T) && src0->nb[1] == src0->ne[0] * sizeof(T) &&
            src1->nb[1] == sizeof(T) && src1->nb[0] == src1->ne[1] * sizeof(T) &&
            dst->nb[0] == sizeof(T) && dst->nb[1] == dst->ne[0] * sizeof(T) &&
            src0->ne[1] == src1->ne[1] && src0->ne[2] == src1->ne[2]) {
        constexpr int tile = 32;
        const int tile_y = concat_transposed_tile_y(ggml_cuda_info().devices[ggml_cuda_get_device()].cc);
        const dim3 block_dims(tile, tile_y, 1);
        const dim3 block_nums((src1->ne[1] + tile - 1) / tile, (src1->ne[0] + tile - 1) / tile, src1->ne[2]);
        concat_transposed_src1_dim0<T><<<block_nums, block_dims, 0, stream>>>(
            (const char *) src0->data, (const char *) src1->data, (char *) dst->data,
            src0->ne[0], src1->ne[0], src1->ne[1],
            src0->nb[0], src0->nb[1], src0->nb[2],
            src1->nb[0], src1->nb[1], src1->nb[2],
            dst->nb[0], dst->nb[1], dst->nb[2]);
        return;
    }

    if (dim != 3 && ggml_is_contiguous_to_3(src0) && ggml_is_contiguous_to_3(src1)) {
        const T * src0_d = (const T *) src0->data;
        const T * src1_d = (const T *) src1->data;
        T *       dst_d  = (T *) dst->data;

        for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
            concat_cont_cuda(
                    src0_d + i3*(src0->nb[3] / sizeof(T)),
                    src1_d + i3*(src1->nb[3] / sizeof(T)),
                    dst_d  + i3*( dst->nb[3] / sizeof(T)),
                    ggml_row_size(src0->type, src0->ne[0])/sizeof(T), src0->ne[1], src0->ne[2],
                    ggml_row_size(dst->type, dst->ne[0])/sizeof(T),  dst->ne[1],  dst->ne[2], dim, stream);
        }
    } else if (dim == 3 && ggml_is_contiguous(src0) && ggml_is_contiguous(src1)) {
        const size_t size0 = ggml_nbytes(src0);
        const size_t size1 = ggml_nbytes(src1);

        CUDA_CHECK(cudaMemcpyAsync((char *) dst->data,         src0->data, size0, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync((char *) dst->data + size0, src1->data, size1, cudaMemcpyDeviceToDevice, stream));
    } else {
        GGML_ASSERT(!ggml_is_quantized(src0->type));

        dim3 grid_dim(dst->ne[1], dst->ne[2], dst->ne[3]);
        auto launch_kernel = [&](auto dim) {
            concat_non_cont<T, dim><<<grid_dim, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(
                (const char *) src0->data, (const char *) src1->data, (char *) dst->data,
                src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
                dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
                dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
        };
        switch (dim) {
            case 0:
                launch_kernel(std::integral_constant<int, 0>{});
                break;
            case 1:
                launch_kernel(std::integral_constant<int, 1>{});
                break;
            case 2:
                launch_kernel(std::integral_constant<int, 2>{});
                break;
            case 3:
                launch_kernel(std::integral_constant<int, 3>{});
                break;
            default:
                GGML_ABORT("Invalid dim: %d", dim);
                break;
        }
    }
}

void ggml_cuda_op_concat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    cudaStream_t stream = ctx.stream();

    const int32_t dim = ((int32_t *) dst->op_params)[0];

#ifdef GGML_PAO_NPU
    if (pao_npu_defer_concat(ctx, dst)) {   // PaoAI (PH1 C2): src1 straight from the NPU's C part
        return;
    }
#endif

    GGML_ASSERT(src0->type == src1->type);
    GGML_ASSERT(dst->type  == src0->type);

    if (ggml_is_quantized(src0->type)) {
        if (dim == 3) {
            GGML_ASSERT(ggml_is_contiguous(src0));
            GGML_ASSERT(ggml_is_contiguous(src1));
        } else {
            GGML_ASSERT(ggml_is_contiguous_to_3(src0));
            GGML_ASSERT(ggml_is_contiguous_to_3(src1));
        }
        GGML_ASSERT(src0->ne[0] % ggml_blck_size(src0->type) == 0);
        GGML_ASSERT(src1->ne[0] % ggml_blck_size(src1->type) == 0);

        // if first 3 dimensions are contiguous and ne[0] is multiple of the block size we can concat both tensors as byte tensors
        concat_cuda<uint8_t>(src0, src1, dst, dim, stream);
    } else {
        GGML_ASSERT(ggml_blck_size(src0->type) == 1);

        switch (ggml_type_size(src0->type)) {
            case 1:
                concat_cuda<uint8_t>(src0, src1, dst, dim, stream);
                break;
            case 2:
                concat_cuda<uint16_t>(src0, src1, dst, dim, stream);
                break;
            case 4:
                concat_cuda<uint32_t>(src0, src1, dst, dim, stream);
                break;
            case 8:
                concat_cuda<uint64_t>(src0, src1, dst, dim, stream);
                break;
            default:
                GGML_ABORT("Unsupported type size: %zu", ggml_type_size(src0->type));
                break;
        }
    }
}
