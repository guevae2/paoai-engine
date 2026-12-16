#include "mmq-nvfp4-wmma.cuh"
#include "convert.cuh"
#include "mmid.cuh"
#include "mma.cuh"

#include <cstdlib>
#include <cstdint>
#include <cstring>

namespace {

static constexpr int NVFP4_WMMA_I_TILE     = 128;
static constexpr int NVFP4_WMMA_K_TILE     = 64;
static constexpr int NVFP4_WMMA_NTHREADS   = 256;
// 72 bf16 = 36 uint32_t per row (144 bytes, 16-byte aligned)
static constexpr int NVFP4_WMMA_STRIDE_U32 = (NVFP4_WMMA_K_TILE + 8) / 2;

static __device__ __forceinline__ float nvfp4_nibble_to_f32(const uint32_t q) {
    const uint32_t m = q & 7u;
    const uint32_t mag = (m <= 1u) ? (m ? 0x3F800000u : 0u) : (0x3F800000u + (m << 22));
    return __uint_as_float(((q & 8u) << 28) | mag);
}

static __device__ __forceinline__ uint16_t nvfp4_f32_to_bf16_finite(const float x) {
    const uint32_t u = __float_as_uint(x);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static __device__ __forceinline__ uint16_t nvfp4_f32_to_bf16_rne(const float x) {
    const uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static __device__ __forceinline__ uint32_t pack_bf16_finite(const float a, const float b) {
    return uint32_t(nvfp4_f32_to_bf16_finite(a)) | (uint32_t(nvfp4_f32_to_bf16_finite(b)) << 16);
}

static __device__ __forceinline__ uint32_t pack_bf16_rne(const float a, const float b) {
    return uint32_t(nvfp4_f32_to_bf16_rne(a)) | (uint32_t(nvfp4_f32_to_bf16_rne(b)) << 16);
}

static __device__ __forceinline__ void load_a_raw(
        const char * __restrict__ a_row_ptr, const int kb, const int a_half,
        uint16_t & d_pair, uint32_t (&qs32)[4]) {
    if (a_row_ptr != nullptr) {
        const block_nvfp4 * blk = reinterpret_cast<const block_nvfp4 *>(a_row_ptr) + kb;
        d_pair = uint16_t(blk->d[a_half * 2 + 0]) | (uint16_t(blk->d[a_half * 2 + 1]) << 8);
        const uint32_t * p = reinterpret_cast<const uint32_t *>(blk->qs + a_half * 16);
        qs32[0] = p[0];
        qs32[1] = p[1];
        qs32[2] = p[2];
        qs32[3] = p[3];
    } else {
        d_pair = 0u;
        qs32[0] = 0u; qs32[1] = 0u; qs32[2] = 0u; qs32[3] = 0u;
    }
}

static __device__ __forceinline__ void unpack_store_a(
        uint32_t * __restrict__ a_lds, const bool active,
        const uint16_t d_pair, const uint32_t (&qs32)[4]) {
    if (active) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const float d = ggml_cuda_ue4m3_to_fp32(uint8_t((d_pair >> (s * 8)) & 0xFFu));
            const uint32_t w0 = qs32[2 * s + 0];
            const uint32_t w1 = qs32[2 * s + 1];

            const uint32_t lo0 = pack_bf16_finite(d * nvfp4_nibble_to_f32(w0 >>  0), d * nvfp4_nibble_to_f32(w0 >>  8));
            const uint32_t lo1 = pack_bf16_finite(d * nvfp4_nibble_to_f32(w0 >> 16), d * nvfp4_nibble_to_f32(w0 >> 24));
            const uint32_t lo2 = pack_bf16_finite(d * nvfp4_nibble_to_f32(w1 >>  0), d * nvfp4_nibble_to_f32(w1 >>  8));
            const uint32_t lo3 = pack_bf16_finite(d * nvfp4_nibble_to_f32(w1 >> 16), d * nvfp4_nibble_to_f32(w1 >> 24));

            const uint32_t hi0 = pack_bf16_finite(d * nvfp4_nibble_to_f32(w0 >>  4), d * nvfp4_nibble_to_f32(w0 >> 12));
            const uint32_t hi1 = pack_bf16_finite(d * nvfp4_nibble_to_f32(w0 >> 20), d * nvfp4_nibble_to_f32(w0 >> 28));
            const uint32_t hi2 = pack_bf16_finite(d * nvfp4_nibble_to_f32(w1 >>  4), d * nvfp4_nibble_to_f32(w1 >> 12));
            const uint32_t hi3 = pack_bf16_finite(d * nvfp4_nibble_to_f32(w1 >> 20), d * nvfp4_nibble_to_f32(w1 >> 28));

            *reinterpret_cast<uint4 *>(a_lds + s * 8 + 0) = make_uint4(lo0, lo1, lo2, lo3);
            *reinterpret_cast<uint4 *>(a_lds + s * 8 + 4) = make_uint4(hi0, hi1, hi2, hi3);
        }
    } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4 *>(a_lds +  0) = z;
        *reinterpret_cast<uint4 *>(a_lds +  4) = z;
        *reinterpret_cast<uint4 *>(a_lds +  8) = z;
        *reinterpret_cast<uint4 *>(a_lds + 12) = z;
    }
}

template <typename src1_t, bool ALIGNED16, int K_PER_T>
static __device__ __forceinline__ void load_b_raw(
        const src1_t * __restrict__ b_col_ptr, const int kb, const int k_off,
        uint32_t (&b_reg)[K_PER_T / 2]) {
    if (b_col_ptr == nullptr) {
#pragma unroll
        for (int i = 0; i < K_PER_T / 2; ++i) b_reg[i] = 0u;
        return;
    }
    const src1_t * src_k = b_col_ptr + (int64_t)kb * NVFP4_WMMA_K_TILE + k_off;
    if constexpr (std::is_same_v<src1_t, nv_bfloat16>) {
        if constexpr (ALIGNED16 && K_PER_T >= 8) {
#pragma unroll
            for (int ks = 0; ks < K_PER_T; ks += 8) {
                const uint4 v = *reinterpret_cast<const uint4 *>(src_k + ks);
                b_reg[ks/2 + 0] = v.x;
                b_reg[ks/2 + 1] = v.y;
                b_reg[ks/2 + 2] = v.z;
                b_reg[ks/2 + 3] = v.w;
            }
        } else {
#pragma unroll
            for (int ks = 0; ks < K_PER_T; ks += 2) {
                const uint16_t * p16 = reinterpret_cast<const uint16_t *>(src_k + ks);
                b_reg[ks / 2] = uint32_t(p16[0]) | (uint32_t(p16[1]) << 16);
            }
        }
    } else {
        if constexpr (ALIGNED16) {
#pragma unroll
            for (int ks = 0; ks < K_PER_T; ks += 4) {
                const float4 v0 = *reinterpret_cast<const float4 *>(src_k + ks);
                b_reg[ks/2 + 0] = pack_bf16_rne(v0.x, v0.y);
                b_reg[ks/2 + 1] = pack_bf16_rne(v0.z, v0.w);
            }
        } else {
#pragma unroll
            for (int ks = 0; ks < K_PER_T; ks += 4) {
                b_reg[ks/2 + 0] = pack_bf16_rne(src_k[ks + 0], src_k[ks + 1]);
                b_reg[ks/2 + 1] = pack_bf16_rne(src_k[ks + 2], src_k[ks + 3]);
            }
        }
    }
}

template <int K_PER_T>
static __device__ __forceinline__ void store_b_lds(
        uint32_t * __restrict__ b_lds, const uint32_t (&b_reg)[K_PER_T / 2]) {
    if constexpr (K_PER_T >= 8) {
#pragma unroll
        for (int ks = 0; ks < K_PER_T / 2; ks += 4) {
            *reinterpret_cast<uint4 *>(b_lds + ks) = make_uint4(b_reg[ks], b_reg[ks + 1], b_reg[ks + 2], b_reg[ks + 3]);
        }
    } else {
#pragma unroll
        for (int ks = 0; ks < K_PER_T / 2; ++ks) {
            b_lds[ks] = b_reg[ks];
        }
    }
}


static __global__ void nvfp4_wmma_prep_tiles_kernel(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1,
        int32_t * __restrict__ ids_dst,
        ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts,
        const int n_tokens,
        const int n_expert_used,
        const int nchannels_y,
        const int tile_width,
        const int si1,
        const int sis1,
        const int ntj) {
    // Runs on 1 block of 256 threads for n_experts <= 256
    __shared__ int32_t s_counts[256];
    __shared__ int32_t s_col_off[256];
    __shared__ int32_t s_chunk_off[256];
    __shared__ int32_t s_write_pos[256];

    const int tid = threadIdx.x;
    if (tid < n_experts) {
        s_counts[tid] = 0;
    }
    __syncthreads();

    const int ne_total = n_tokens * n_expert_used;
    for (int idx = tid; idx < ne_total; idx += 256) {
        const int it  = idx / n_expert_used;
        const int iex = idx - it * n_expert_used;
        const int ex  = ids[it * si1 + iex];
        atomicAdd(&s_counts[ex], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int col_acc   = 0;
        int chunk_acc = 0;
        for (int e = 0; e < n_experts; ++e) {
            const int c = s_counts[e];
            s_col_off[e]   = col_acc;
            s_write_pos[e] = col_acc;
            s_chunk_off[e] = chunk_acc;
            col_acc   += c;
            chunk_acc += (c + tile_width - 1) / tile_width;
        }
        s_chunk_off[n_experts < 256 ? n_experts : 255] = chunk_acc; // note: total_chunks stored below if < 256
    }
    __syncthreads();

    // Scatter ids_src1 and ids_dst sorted by expert without seam splits
    for (int idx = tid; idx < ne_total; idx += 256) {
        const int it  = idx / n_expert_used;
        const int iex = idx - it * n_expert_used;
        const int ex  = ids[it * si1 + iex];
        const int pos = atomicAdd(&s_write_pos[ex], 1);
        ids_dst[pos]  = idx;
        ids_src1[pos] = it * sis1 + (iex % nchannels_y);
    }

    // Populate tile_spec chunks per expert & zero remaining tail slots
    if (tid < n_experts) {
        const int c      = s_counts[tid];
        const int c_off  = s_col_off[tid];
        const int t_off  = s_chunk_off[tid];
        const int n_chk  = (c + tile_width - 1) / tile_width;
        for (int k = 0; k < n_chk; ++k) {
            const int lo = c_off + k * tile_width;
            const int hi = min(lo + tile_width, c_off + c);
            tile_spec[t_off + k] = {tid, lo, hi, 0};
        }
    }
    const int last_e = n_experts - 1;
    const int total_chunks = s_chunk_off[last_e] + (s_counts[last_e] + tile_width - 1) / tile_width;
    for (int t = total_chunks + tid; t < ntj; t += 256) {
        tile_spec[t] = {0, 0, 0, 0};
    }
}

template <int J_TILE, typename src1_t, bool B_ALIGNED16>
__launch_bounds__(NVFP4_WMMA_NTHREADS, J_TILE <= 64 ? 2 : 1)
static __global__ void mul_mat_nvfp4_bf16_wmma_moe(
        const char * __restrict__ src0_base,
        const src1_t * __restrict__ src1_base,
        const int32_t * __restrict__ ids_src1,
        const int32_t * __restrict__ ids_dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const float * __restrict__ x_scale,
        float * __restrict__ dst_base,
        const int64_t ne00,
        const int64_t ne01,
        const int64_t nb01,
        const int64_t nb02,
        const int64_t s11,
        const int64_t s_dst) {
#if defined(AMD_WMMA_256B_AVAILABLE)
    using namespace ggml_cuda_mma;
    typedef tile<16,  8, nv_bfloat162, DATA_LAYOUT_I_MAJOR_MIRRORED> tile_A;
    typedef tile<16,  8, nv_bfloat162, DATA_LAYOUT_I_MAJOR_MIRRORED> tile_B;
    typedef tile<16, 16, float,        DATA_LAYOUT_J_MAJOR>          tile_C;

    const int it = blockIdx.x;
    const int jt = blockIdx.y;

    const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
    const int col_low  = tsj.col_low;
    const int col_high = tsj.col_high;
    const int n_valid  = col_high - col_low;
    if (n_valid <= 0) {
        return;
    }

    const int expert = tsj.expert;
    const int i0     = it * NVFP4_WMMA_I_TILE;
    if (i0 >= ne01) {
        return;
    }

    __shared__ uint32_t s_A[NVFP4_WMMA_I_TILE * NVFP4_WMMA_STRIDE_U32];
    __shared__ uint32_t s_B[J_TILE            * NVFP4_WMMA_STRIDE_U32];
    __shared__ int32_t  s_src1_row[J_TILE];

    const int warp_id = threadIdx.y;
    const int lane    = threadIdx.x;
    const int tid     = warp_id * WARP_SIZE + lane;

    if (tid < J_TILE) {
        s_src1_row[tid] = (tid < n_valid) ? ids_src1[col_low + tid] : -1;
    }
    __syncthreads();

    constexpr int M_SUB = 2;
    constexpr int N_SUB = J_TILE / 32;
    const int warp_i = warp_id >> 1;
    const int warp_j = warp_id & 1;
    const int m0     = warp_i * 32;
    const int n0     = warp_j * (N_SUB * 16);

    tile_C C[M_SUB][N_SUB];

    const char * src0_expert = src0_base + (int64_t)expert * nb02;
    const int    n_kblocks   = int(ne00 / QK_NVFP4);

    const int a_row    = tid >> 1;
    const int a_half   = tid & 1;
    const int64_t g_a_row = (int64_t)i0 + a_row;
    const char * a_row_ptr = (g_a_row < ne01) ? (src0_expert + g_a_row * nb01) : nullptr;
    const bool a_active    = (a_row_ptr != nullptr);
    uint32_t * a_lds       = s_A + a_row * NVFP4_WMMA_STRIDE_U32 + a_half * 16;

    constexpr int N_COL_T = NVFP4_WMMA_NTHREADS / J_TILE;
    constexpr int K_PER_T = NVFP4_WMMA_K_TILE / N_COL_T;
    const int b_col    = tid / N_COL_T;
    const int b_k_off  = (tid % N_COL_T) * K_PER_T;
    const int32_t b_row_idx = s_src1_row[b_col];
    const src1_t * b_col_ptr = (b_row_idx >= 0) ? (src1_base + (int64_t)b_row_idx * s11) : nullptr;
    uint32_t * b_lds         = s_B + b_col * NVFP4_WMMA_STRIDE_U32 + (b_k_off >> 1);

    uint16_t a_d_cur = 0u;
    uint32_t a_qs_cur[4];
    uint32_t b_cur[K_PER_T / 2];

    load_a_raw(a_row_ptr, 0, a_half, a_d_cur, a_qs_cur);
    load_b_raw<src1_t, B_ALIGNED16, K_PER_T>(b_col_ptr, 0, b_k_off, b_cur);

    const nv_bfloat162 * A_lds_ptr = reinterpret_cast<const nv_bfloat162 *>(s_A) + (m0 * NVFP4_WMMA_STRIDE_U32);
    const nv_bfloat162 * B_lds_ptr = reinterpret_cast<const nv_bfloat162 *>(s_B) + (n0 * NVFP4_WMMA_STRIDE_U32);

    for (int kb = 0; kb < n_kblocks; ++kb) {
        unpack_store_a(a_lds, a_active, a_d_cur, a_qs_cur);
        store_b_lds<K_PER_T>(b_lds, b_cur);
        __syncthreads();

        // Issue kb+1 global loads BEFORE WMMAs so memory latency overlaps tensor math
        if (kb + 1 < n_kblocks) {
            load_a_raw(a_row_ptr, kb + 1, a_half, a_d_cur, a_qs_cur);
            load_b_raw<src1_t, B_ALIGNED16, K_PER_T>(b_col_ptr, kb + 1, b_k_off, b_cur);
        }

#pragma unroll 1
        for (int kk = 0; kk < NVFP4_WMMA_K_TILE; kk += 16) {
            const int kk_u32 = kk >> 1;
            tile_A A[M_SUB];
#pragma unroll
            for (int m = 0; m < M_SUB; ++m) {
                load_ldmatrix(A[m], A_lds_ptr + (m * 16) * NVFP4_WMMA_STRIDE_U32 + kk_u32, NVFP4_WMMA_STRIDE_U32);
            }
#pragma unroll
            for (int n = 0; n < N_SUB; ++n) {
                tile_B B;
                load_ldmatrix(B, B_lds_ptr + (n * 16) * NVFP4_WMMA_STRIDE_U32 + kk_u32, NVFP4_WMMA_STRIDE_U32);
#pragma unroll
                for (int m = 0; m < M_SUB; ++m) {
                    mma(C[m][n], A[m], B);
                }
            }
        }

        __syncthreads();
    }

    if (tid < J_TILE) {
        s_src1_row[tid] = (tid < n_valid) ? ids_dst[col_low + tid] : -1;
    }
    __syncthreads();

    const float scale = x_scale ? x_scale[expert] : 1.0f;

#pragma unroll
    for (int n = 0; n < N_SUB; ++n) {
        const int j_local = n0 + n * 16 + tile_C::get_j(0);
        if (j_local >= n_valid) {
            continue;
        }
        float * dst_col = dst_base + (int64_t)s_src1_row[j_local] * s_dst;
#pragma unroll
        for (int m = 0; m < M_SUB; ++m) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                const int i = i0 + m0 + m * 16 + tile_C::get_i(l);
                if (i < ne01) {
                    dst_col[i] = C[m][n].x[l] * scale;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(src0_base, src1_base, ids_src1, ids_dst, tile_spec, x_scale, dst_base, ne00, ne01, nb01, nb02, s11, s_dst);
    NO_DEVICE_CODE;
#endif // AMD_WMMA_256B_AVAILABLE
}

template <int J_TILE, typename src1_t>
static void dispatch_nvfp4_wmma_moe(
        cudaStream_t stream,
        const char * src0_data,
        const src1_t * src1_data,
        const int32_t * ids_src1,
        const int32_t * ids_dst,
        const ggml_cuda_mm_id_tile_spec * tile_spec,
        const float * x_scale,
        float * dst_data,
        const int64_t ne00,
        const int64_t ne01,
        const int64_t nb01,
        const int64_t nb02,
        const int64_t s11,
        const int64_t s_dst,
        const int ntj,
        const bool b_aligned) {
    const int nti = int((ne01 + NVFP4_WMMA_I_TILE - 1) / NVFP4_WMMA_I_TILE);
    const dim3 grid(nti, ntj, 1);
    const dim3 block(WARP_SIZE, NVFP4_WMMA_NTHREADS / WARP_SIZE, 1);

    if (b_aligned) {
        mul_mat_nvfp4_bf16_wmma_moe<J_TILE, src1_t, true><<<grid, block, 0, stream>>>(
            src0_data, src1_data, ids_src1, ids_dst, tile_spec, x_scale, dst_data,
            ne00, ne01, nb01, nb02, s11, s_dst);
    } else {
        mul_mat_nvfp4_bf16_wmma_moe<J_TILE, src1_t, false><<<grid, block, 0, stream>>>(
            src0_data, src1_data, ids_src1, ids_dst, tile_spec, x_scale, dst_data,
            ne00, ne01, nb01, nb02, s11, s_dst);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int J_TILE>
static void launch_nvfp4_wmma_moe(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    cudaStream_t stream = ctx.stream();

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows   = ne12 * n_expert_used;

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + J_TILE - 1);

    const int ntj = int((ne_get_rows + J_TILE - 1) / J_TILE + ne02);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    const int si1  = int(ids->nb[1] / ggml_type_size(ids->type));
    const int sis1 = int(src1->nb[2] / src1->nb[1]);

    static const int no_seam = []() {
        const char * v = std::getenv("PAOAI_NVFP4_WMMA_NO_SEAM");
        return v ? std::atoi(v) : 1;
    }();
    if (no_seam > 0 && ne02 <= 256) {
        nvfp4_wmma_prep_tiles_kernel<<<1, 256, 0, stream>>>(
            (const int32_t *) ids->data,
            ids_src1.get(), ids_dst.get(), tile_spec.get(),
            int(ne02), int(ne12), int(n_expert_used), int(ne11), J_TILE,
            si1, sis1, ntj);
    } else {
        ggml_cuda_launch_mm_ids_helper(
            (const int32_t *) ids->data,
            ids_src1.get(), ids_dst.get(), tile_spec.get(),
            int(ne02), int(ne12), int(n_expert_used), int(ne11), J_TILE,
            si1, sis1, /*write_inverse =*/ false, stream);
    }
    CUDA_CHECK(cudaGetLastError());

    const float * x_scale = (fusion && fusion->x_scale) ? (const float *) fusion->x_scale->data : nullptr;
    const int64_t s_dst   = dst->nb[1] / sizeof(float);

    static const int preconv_bf16 = []() {
        const char * v = std::getenv("PAOAI_NVFP4_WMMA_BF16_SRC1");
        return v ? std::atoi(v) : 1;
    }();

    if (src1->type == GGML_TYPE_BF16) {
        const int64_t s11 = src1->nb[1] / sizeof(nv_bfloat16);
        const bool b_aligned = ((reinterpret_cast<uintptr_t>(src1->data) | src1->nb[1]) & 15u) == 0u;
        dispatch_nvfp4_wmma_moe<J_TILE, nv_bfloat16>(
            stream, (const char *) src0->data, (const nv_bfloat16 *) src1->data,
            ids_src1.get(), ids_dst.get(), tile_spec.get(),
            x_scale, (float *) dst->data,
            ne00, ne01, src0->nb[1], src0->nb[2], s11, s_dst, ntj, b_aligned);
    } else if (preconv_bf16 > 0 && ggml_is_contiguous(src1)) {
        const int64_t n_elem = ggml_nelements(src1);
        ggml_cuda_pool_alloc<nv_bfloat16> src1_bf16(ctx.pool(), n_elem);
        to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
        to_bf16(src1->data, src1_bf16.get(), n_elem, stream);
        CUDA_CHECK(cudaGetLastError());

        const int64_t s11 = ne00;
        const bool b_aligned = ((reinterpret_cast<uintptr_t>(src1_bf16.get()) | (s11 * sizeof(nv_bfloat16))) & 15u) == 0u;
        dispatch_nvfp4_wmma_moe<J_TILE, nv_bfloat16>(
            stream, (const char *) src0->data, src1_bf16.get(),
            ids_src1.get(), ids_dst.get(), tile_spec.get(),
            x_scale, (float *) dst->data,
            ne00, ne01, src0->nb[1], src0->nb[2], s11, s_dst, ntj, b_aligned);
    } else {
        const int64_t s11 = src1->nb[1] / sizeof(float);
        const bool b_aligned = ((reinterpret_cast<uintptr_t>(src1->data) | src1->nb[1]) & 15u) == 0u;
        dispatch_nvfp4_wmma_moe<J_TILE, float>(
            stream, (const char *) src0->data, (const float *) src1->data,
            ids_src1.get(), ids_dst.get(), tile_spec.get(),
            x_scale, (float *) dst->data,
            ne00, ne01, src0->nb[1], src0->nb[2], s11, s_dst, ntj, b_aligned);
    }
}


// === V2: 128xJ_TILEx32 single-buf Q8_0 FP16-WMMA (for c01: 20.5 KiB LDS, 2 WGs/CU) ===
static constexpr int MOE_K32_I_TILE     = 128;
static constexpr int MOE_K32_K_TILE     = 32;
static constexpr int MOE_K32_NTHREADS   = 256;
static constexpr int MOE_K32_STRIDE_U32 = (MOE_K32_K_TILE + 8) / 2; // 20 u32 = 80 B

// === V3: Zero-LDS K_TILE=64 FP16-WMMA MoE (128x128x64 and 64x128x64 <= 32 KiB) ===
static constexpr int MOE_K64_K_TILE     = 64;
static constexpr int MOE_K64_NTHREADS   = 256;
static constexpr int MOE_K64_STRIDE_U32 = (MOE_K64_K_TILE + 8) / 2; // 36 u32 = 144 B

static __device__ __forceinline__ uint32_t nvfp4_pair_lo_f16(const uint32_t w16, const half2 dh) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t sel = ((w16 & 0x0007u) << 8) | ((w16 & 0x0700u) << 16);
    const uint32_t mag = __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, sel);
#else
    const uint32_t sel = (w16 & 0x0707u) << 4;
    const uint32_t mag = __byte_perm(0x42403C00u, 0x4A484644u, sel);
#endif
    const uint32_t sgn = ((w16 & 0x0008u) << 12) | ((w16 & 0x0800u) << 20);
    const uint32_t raw = mag | sgn;
    const half2 p = __hmul2(*reinterpret_cast<const half2 *>(&raw), dh);
    return *reinterpret_cast<const uint32_t *>(&p);
}

static __device__ __forceinline__ uint32_t nvfp4_pair_hi_f16(const uint32_t w16, const half2 dh) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t sel = ((w16 & 0x0070u) << 4) | ((w16 & 0x7000u) << 12);
    const uint32_t mag = __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, sel);
#else
    const uint32_t sel = w16 & 0x7070u;
    const uint32_t mag = __byte_perm(0x42403C00u, 0x4A484644u, sel);
#endif
    const uint32_t sgn = ((w16 & 0x0080u) << 8) | ((w16 & 0x8000u) << 16);
    const uint32_t raw = mag | sgn;
    const half2 p = __hmul2(*reinterpret_cast<const half2 *>(&raw), dh);
    return *reinterpret_cast<const uint32_t *>(&p);
}

static __device__ __forceinline__ void unpack_nvfp4_sub16_f16(
        uint32_t * __restrict__ a_lds, const uint8_t d_byte, const uint32_t w0, const uint32_t w1) {
    const half d_h = __float2half_rn(ggml_cuda_ue4m3_to_fp32(d_byte));
    const half2 dh = __halves2half2(d_h, d_h);

    const uint32_t lo0 = nvfp4_pair_lo_f16(w0,       dh);
    const uint32_t lo1 = nvfp4_pair_lo_f16(w0 >> 16, dh);
    const uint32_t lo2 = nvfp4_pair_lo_f16(w1,       dh);
    const uint32_t lo3 = nvfp4_pair_lo_f16(w1 >> 16, dh);

    const uint32_t hi0 = nvfp4_pair_hi_f16(w0,       dh);
    const uint32_t hi1 = nvfp4_pair_hi_f16(w0 >> 16, dh);
    const uint32_t hi2 = nvfp4_pair_hi_f16(w1,       dh);
    const uint32_t hi3 = nvfp4_pair_hi_f16(w1 >> 16, dh);

    *reinterpret_cast<uint4 *>(a_lds + 0) = make_uint4(lo0, lo1, lo2, lo3);
    *reinterpret_cast<uint4 *>(a_lds + 4) = make_uint4(hi0, hi1, hi2, hi3);
}

static __device__ __forceinline__ void unpack_q8_sub16_f16(
        uint32_t * __restrict__ a_lds, const uint16_t d_bits, const uint32_t (&q4)[4]) {
    const half dh_s = __ushort_as_half(d_bits);
    const half2 dh = __halves2half2(dh_s, dh_s);
    uint32_t hpairs[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w = q4[i];
        const int8_t b0 = (int8_t) (w >>  0);
        const int8_t b1 = (int8_t) (w >>  8);
        const int8_t b2 = (int8_t) (w >> 16);
        const int8_t b3 = (int8_t) (w >> 24);
        const half2 p0 = __hmul2(__float22half2_rn(make_float2((float) b0, (float) b1)), dh);
        const half2 p1 = __hmul2(__float22half2_rn(make_float2((float) b2, (float) b3)), dh);
        hpairs[2 * i + 0] = *reinterpret_cast<const uint32_t *>(&p0);
        hpairs[2 * i + 1] = *reinterpret_cast<const uint32_t *>(&p1);
    }
    *reinterpret_cast<uint4 *>(a_lds + 0) = make_uint4(hpairs[0], hpairs[1], hpairs[2], hpairs[3]);
    *reinterpret_cast<uint4 *>(a_lds + 4) = make_uint4(hpairs[4], hpairs[5], hpairs[6], hpairs[7]);
}

template <int K_TILE, bool ALIGNED16, int K_PER_T>
static __device__ __forceinline__ void load_b_f16_raw(
        const half * __restrict__ b_col_ptr, const int kt, const int b_k_off,
        uint32_t (&b_reg)[K_PER_T / 2]) {
    if (b_col_ptr != nullptr) {
        const half * src = b_col_ptr + kt * K_TILE + b_k_off;
        if constexpr (ALIGNED16) {
            const uint4 * p = reinterpret_cast<const uint4 *>(src);
            if constexpr (K_PER_T >= 8) {
#pragma unroll
                for (int ks = 0; ks < K_PER_T / 2; ks += 4) {
                    const uint4 v = p[ks >> 2];
                    b_reg[ks + 0] = v.x; b_reg[ks + 1] = v.y;
                    b_reg[ks + 2] = v.z; b_reg[ks + 3] = v.w;
                }
            } else {
                const uint2 v = *reinterpret_cast<const uint2 *>(src);
                b_reg[0] = v.x; b_reg[1] = v.y;
            }
        } else {
            const uint16_t * hp = reinterpret_cast<const uint16_t *>(src);
#pragma unroll
            for (int ks = 0; ks < K_PER_T / 2; ++ks) {
                b_reg[ks] = uint32_t(hp[2 * ks]) | (uint32_t(hp[2 * ks + 1]) << 16);
            }
        }
    } else {
#pragma unroll
        for (int ks = 0; ks < K_PER_T / 2; ++ks) {
            b_reg[ks] = 0u;
        }
    }
}

template <int K_PER_T>
static __device__ __forceinline__ void store_b_f16_lds(
        uint32_t * __restrict__ b_lds, const uint32_t (&b_reg)[K_PER_T / 2]) {
    if constexpr (K_PER_T >= 8) {
#pragma unroll
        for (int ks = 0; ks < K_PER_T / 2; ks += 4) {
            *reinterpret_cast<uint4 *>(b_lds + ks) = make_uint4(b_reg[ks], b_reg[ks + 1], b_reg[ks + 2], b_reg[ks + 3]);
        }
    } else {
        *reinterpret_cast<uint2 *>(b_lds) = make_uint2(b_reg[0], b_reg[1]);
    }
}

// === Kernel A: Q8_0 128xJ_TILEx32 single-buf (20.5 KiB LDS, 2 WGs/CU) ===
template <int J_TILE, bool B_ALIGNED16>
__launch_bounds__(MOE_K32_NTHREADS, 2)
static __global__ void mul_mat_q8_f16_wmma_k32(
        const char * __restrict__ src0_base,
        const half * __restrict__ src1_base,
        const int32_t * __restrict__ ids_src1,
        const int32_t * __restrict__ ids_dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        float * __restrict__ dst_base,
        const int64_t ne00,
        const int64_t ne01,
        const int64_t nb01,
        const int64_t nb02,
        const int64_t s11,
        const int64_t s_dst) {
#if defined(AMD_WMMA_256B_AVAILABLE)
    const int it = blockIdx.x;
    const int jt = blockIdx.y;

    const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
    const int col_low  = tsj.col_low;
    const int col_high = tsj.col_high;
    const int n_valid  = col_high - col_low;
    if (n_valid <= 0) {
        return;
    }

    const int expert = tsj.expert;
    const int i0     = it * MOE_K32_I_TILE;
    if (i0 >= ne01) {
        return;
    }

    __shared__ uint32_t s_A[MOE_K32_I_TILE * MOE_K32_STRIDE_U32];
    __shared__ uint32_t s_B[J_TILE         * MOE_K32_STRIDE_U32];
    __shared__ int32_t  s_src1_row[J_TILE];

    const int warp_id = threadIdx.y;
    const int lane    = threadIdx.x;
    const int tid     = warp_id * WARP_SIZE + lane;

    if (tid < J_TILE) {
        s_src1_row[tid] = (tid < n_valid) ? ids_src1[col_low + tid] : -1;
    }
    __syncthreads();

    constexpr int M_SUB = 2;
    constexpr int N_SUB = J_TILE / 32;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int m0     = warp_m * 32;
    const int n0     = warp_n * (N_SUB * 16);

    using floatx8_t = __attribute__((ext_vector_type(8))) float;
    using halfx16_t = __attribute__((ext_vector_type(16))) _Float16;

    floatx8_t acc[M_SUB][N_SUB];
#pragma unroll
    for (int m = 0; m < M_SUB; ++m) {
#pragma unroll
        for (int n = 0; n < N_SUB; ++n) {
            acc[m][n] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    const char * src0_expert = src0_base + (int64_t) expert * nb02;
    const int    n_ktiles    = int(ne00 / MOE_K32_K_TILE);

    const int a_row        = tid >> 1;
    const int a_sub        = tid & 1;
    const int64_t g_a_row  = (int64_t) i0 + a_row;
    const char * a_row_ptr = (g_a_row < ne01) ? (src0_expert + g_a_row * nb01) : nullptr;
    const bool a_active    = (a_row_ptr != nullptr);
    uint32_t * a_lds       = s_A + a_row * MOE_K32_STRIDE_U32 + a_sub * 8;

    constexpr int N_COL_T  = MOE_K32_NTHREADS / J_TILE;
    constexpr int K_PER_T  = MOE_K32_K_TILE / N_COL_T;
    const int b_col        = tid / N_COL_T;
    const int b_k_off      = (tid % N_COL_T) * K_PER_T;
    const int32_t b_r_idx  = s_src1_row[b_col];
    const half * b_col_ptr = (b_r_idx >= 0) ? (src1_base + (int64_t) b_r_idx * s11) : nullptr;
    uint32_t * b_lds       = s_B + b_col * MOE_K32_STRIDE_U32 + (b_k_off >> 1);

    uint16_t a_d_bits = 0u;
    uint32_t a_q4[4]  = {0u, 0u, 0u, 0u};
    uint32_t b_cur[K_PER_T / 2];

    if (a_row_ptr != nullptr) {
        const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(a_row_ptr);
        std::memcpy(&a_d_bits, &blk->d, 2);
        std::memcpy(a_q4, blk->qs + a_sub * 16, 16);
    }
    load_b_f16_raw<MOE_K32_K_TILE, B_ALIGNED16, K_PER_T>(b_col_ptr, 0, b_k_off, b_cur);

    const int lane_i = lane & 15;
    const uint32_t * A_stage = s_A + m0 * MOE_K32_STRIDE_U32;
    const uint32_t * B_stage = s_B + n0 * MOE_K32_STRIDE_U32;

    for (int kt = 0; kt < n_ktiles; ++kt) {
        if (a_active) {
            unpack_q8_sub16_f16(a_lds, a_d_bits, a_q4);
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4 *>(a_lds + 0) = z;
            *reinterpret_cast<uint4 *>(a_lds + 4) = z;
        }
        store_b_f16_lds<K_PER_T>(b_lds, b_cur);
        __syncthreads();

        if (kt + 1 < n_ktiles) {
            if (a_row_ptr != nullptr) {
                const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(a_row_ptr) + (kt + 1);
                std::memcpy(&a_d_bits, &blk->d, 2);
                std::memcpy(a_q4, blk->qs + a_sub * 16, 16);
            }
            load_b_f16_raw<MOE_K32_K_TILE, B_ALIGNED16, K_PER_T>(b_col_ptr, kt + 1, b_k_off, b_cur);
        }

#pragma unroll 1
        for (int kk = 0; kk < MOE_K32_K_TILE; kk += 16) {
            const int kk_u32 = kk >> 1;
            union { uint4 u4[2]; halfx16_t hf; } ua[M_SUB];
#pragma unroll
            for (int m = 0; m < M_SUB; ++m) {
                const uint32_t * pa = A_stage + (m * 16 + lane_i) * MOE_K32_STRIDE_U32 + kk_u32;
                ua[m].u4[0] = *reinterpret_cast<const uint4 *>(pa);
                ua[m].u4[1] = *reinterpret_cast<const uint4 *>(pa + 4);
            }
#pragma unroll
            for (int n = 0; n < N_SUB; ++n) {
                union { uint4 u4[2]; halfx16_t hf; } ub;
                const uint32_t * pb = B_stage + (n * 16 + lane_i) * MOE_K32_STRIDE_U32 + kk_u32;
                ub.u4[0] = *reinterpret_cast<const uint4 *>(pb);
                ub.u4[1] = *reinterpret_cast<const uint4 *>(pb + 4);
#pragma unroll
                for (int m = 0; m < M_SUB; ++m) {
                    acc[m][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ub.hf, ua[m].hf, acc[m][n]);
                }
            }
        }
        __syncthreads();
    }

    if (tid < J_TILE) {
        s_src1_row[tid] = (tid < n_valid) ? ids_dst[col_low + tid] : -1;
    }
    __syncthreads();

    const int m_lane = lane & 15;
    const int n_half = lane >> 4;
#pragma unroll
    for (int n = 0; n < N_SUB; ++n) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int j_local = n0 + n * 16 + 2 * l + n_half;
            if (j_local >= n_valid) {
                continue;
            }
            float * dst_col = dst_base + (int64_t) s_src1_row[j_local] * s_dst;
#pragma unroll
            for (int m = 0; m < M_SUB; ++m) {
                const int i = i0 + m0 + m * 16 + m_lane;
                if (i < ne01) {
                    dst_col[i] = acc[m][n][l];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(src0_base, src1_base, ids_src1, ids_dst, tile_spec, dst_base, ne00, ne01, nb01, nb02, s11, s_dst);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ float moe_situ_eval(
        const float g, const float u, const paoai_situ_params & sp) {
    const float act = sp.s1 * tanhf(sp.s0 * g + sp.b0) + sp.b1;
    const float sig = 1.0f / (1.0f + expf(-g));
    const float lin = sp.s3 * tanhf(sp.s2 * u + sp.b2) + sp.b3;
    return __fmul_rn(__fmul_rn(act, sig), lin);
}

// === Kernel B: Zero-LDS K_TILE=64 FP16-WMMA (128x128x64 or 64x128x64 <= 32 KiB) ===
// OUT_MODE: 0 = F32 scattered, 1 = F16 scattered, 2 = F32 weighted atomicAdd,
//           3 = fused gate_up + SiTU -> sorted F16 (row = col_low + j_local)
template <ggml_type TYPE_A, int I_TILE, int J_TILE, bool B_ALIGNED16, int OUT_MODE = 0>
__launch_bounds__(MOE_K64_NTHREADS, (I_TILE == 64 || J_TILE <= 64) ? 2 : 1)
static __global__ void mul_mat_moe_f16_wmma_k64(
        const char * __restrict__ src0_base,
        const half * __restrict__ src1_base,
        const int32_t * __restrict__ ids_src1,
        const int32_t * __restrict__ ids_dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const float * __restrict__ x_scale,
        void * __restrict__ dst_base,
        const float * __restrict__ router_w,
        const int n_expert_used,
        const int64_t ne00,
        const int64_t ne01,
        const int64_t nb01,
        const int64_t nb02,
        const int64_t s11,
        const int64_t s_dst,
        const paoai_situ_params situ_p = {}) {
#if defined(AMD_WMMA_256B_AVAILABLE)
    const int it = blockIdx.x;
    const int jt = blockIdx.y;

    const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
    const int col_low  = tsj.col_low;
    const int col_high = tsj.col_high;
    const int n_valid  = col_high - col_low;
    if (n_valid <= 0) {
        return;
    }

    const int expert       = tsj.expert;
    const int64_t n_ff_out = (OUT_MODE == 3) ? (ne01 >> 1) : ne01;
    const int i0           = (OUT_MODE == 3) ? (it * (I_TILE / 2)) : (it * I_TILE);
    if (i0 >= n_ff_out) {
        return;
    }

    __shared__ uint32_t s_A[I_TILE * MOE_K64_STRIDE_U32];
    __shared__ uint32_t s_B[J_TILE * MOE_K64_STRIDE_U32];
    __shared__ int32_t  s_src1_row[J_TILE];

    const int warp_id = threadIdx.y;
    const int lane    = threadIdx.x;
    const int tid     = warp_id * WARP_SIZE + lane;

    if (tid < J_TILE) {
        s_src1_row[tid] = (tid < n_valid) ? (ids_src1 ? ids_src1[col_low + tid] : (col_low + tid)) : -1;
    }
    __syncthreads();

    constexpr int M_SUB  = 2;
    constexpr int N_SUB  = (I_TILE == 128) ? (J_TILE / 32) : (J_TILE / 64);
    const int warp_m = (I_TILE == 128) ? (warp_id >> 1) : (warp_id >> 2);
    const int warp_n = (I_TILE == 128) ? (warp_id &  1) : (warp_id &  3);
    const int m0     = warp_m * 32;
    const int n0     = warp_n * (N_SUB * 16);

    using floatx8_t = __attribute__((ext_vector_type(8))) float;
    using halfx16_t = __attribute__((ext_vector_type(16))) _Float16;

    floatx8_t acc[M_SUB][N_SUB];
#pragma unroll
    for (int m = 0; m < M_SUB; ++m) {
#pragma unroll
        for (int n = 0; n < N_SUB; ++n) {
            acc[m][n] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    const char * src0_expert = src0_base + (int64_t) expert * nb02;
    const int    n_ktiles    = int(ne00 / MOE_K64_K_TILE);

    const int a_row        = (I_TILE == 128) ? (tid >> 1) : (tid >> 2);
    const int a_sub        = (I_TILE == 128) ? (tid &  1) : (tid &  3);
    int64_t g_a_row;
    bool a_active;
    if constexpr (OUT_MODE == 3) {
        const int64_t i_ff_load = int64_t(i0) + (a_row >> 5) * 16 + (a_row & 15);
        const int64_t is_up     = (a_row >> 4) & 1;
        a_active = (i_ff_load < n_ff_out);
        g_a_row  = a_active ? (i_ff_load + is_up * n_ff_out) : ne01;
    } else {
        g_a_row  = (int64_t) i0 + a_row;
        a_active = (g_a_row < ne01);
    }
    const char * a_row_ptr = a_active ? (src0_expert + g_a_row * nb01) : nullptr;
    uint32_t * a_lds       = s_A + a_row * MOE_K64_STRIDE_U32 + ((I_TILE == 128) ? (a_sub * 16) : (a_sub * 8));

    constexpr int N_COL_T  = MOE_K64_NTHREADS / J_TILE;
    constexpr int K_PER_T  = MOE_K64_K_TILE / N_COL_T;
    const int b_col        = tid / N_COL_T;
    const int b_k_off      = (tid % N_COL_T) * K_PER_T;
    const int32_t b_r_idx  = s_src1_row[b_col];
    const half * b_col_ptr = (b_r_idx >= 0) ? (src1_base + (int64_t) b_r_idx * s11) : nullptr;
    uint32_t * b_lds       = s_B + b_col * MOE_K64_STRIDE_U32 + (b_k_off >> 1);

    // Register buffers sized per I_TILE
    uint16_t nv_d16 = 0u;
    uint32_t nv_qs[(I_TILE == 128) ? 4 : 2] = {0u};
    uint16_t q8_d[(I_TILE == 128) ? 1 : 1]  = {0u};
    uint32_t q8_qs[(I_TILE == 128) ? 8 : 4] = {0u};
    uint32_t b_cur[K_PER_T / 2];

    auto load_a = [&](int kt) {
        if (!a_active) {
            return;
        }
        if constexpr (TYPE_A == GGML_TYPE_NVFP4) {
            const block_nvfp4 * blk = reinterpret_cast<const block_nvfp4 *>(a_row_ptr) + kt;
            if constexpr (I_TILE == 128) {
                nv_d16 = uint16_t(blk->d[a_sub * 2]) | (uint16_t(blk->d[a_sub * 2 + 1]) << 8);
                const uint32_t * p = reinterpret_cast<const uint32_t *>(blk->qs + a_sub * 16);
                nv_qs[0] = p[0]; nv_qs[1] = p[1]; nv_qs[2] = p[2]; nv_qs[3] = p[3];
            } else {
                nv_d16 = uint16_t(blk->d[a_sub]);
                const uint32_t * p = reinterpret_cast<const uint32_t *>(blk->qs + a_sub * 8);
                nv_qs[0] = p[0]; nv_qs[1] = p[1];
            }
        } else {
            if constexpr (I_TILE == 128) {
                const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(a_row_ptr) + kt * 2 + a_sub;
                std::memcpy(&q8_d[0], &blk->d, 2);
                std::memcpy(q8_qs, blk->qs, 32);
            } else {
                const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(a_row_ptr) + kt * 2 + (a_sub >> 1);
                std::memcpy(&q8_d[0], &blk->d, 2);
                std::memcpy(q8_qs, blk->qs + (a_sub & 1) * 16, 16);
            }
        }
    };

    auto store_a = [&]() {
        if (a_active) {
            if constexpr (TYPE_A == GGML_TYPE_NVFP4) {
                if constexpr (I_TILE == 128) {
                    unpack_nvfp4_sub16_f16(a_lds + 0, uint8_t(nv_d16 & 0xFFu), nv_qs[0], nv_qs[1]);
                    unpack_nvfp4_sub16_f16(a_lds + 8, uint8_t(nv_d16 >> 8),    nv_qs[2], nv_qs[3]);
                } else {
                    unpack_nvfp4_sub16_f16(a_lds, uint8_t(nv_d16), nv_qs[0], nv_qs[1]);
                }
            } else {
                if constexpr (I_TILE == 128) {
                    const uint32_t s0[4] = {q8_qs[0], q8_qs[1], q8_qs[2], q8_qs[3]};
                    const uint32_t s1[4] = {q8_qs[4], q8_qs[5], q8_qs[6], q8_qs[7]};
                    unpack_q8_sub16_f16(a_lds + 0, q8_d[0], s0);
                    unpack_q8_sub16_f16(a_lds + 8, q8_d[0], s1);
                } else {
                    const uint32_t s0[4] = {q8_qs[0], q8_qs[1], q8_qs[2], q8_qs[3]};
                    unpack_q8_sub16_f16(a_lds, q8_d[0], s0);
                }
            }
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4 *>(a_lds + 0) = z;
            *reinterpret_cast<uint4 *>(a_lds + 4) = z;
            if constexpr (I_TILE == 128) {
                *reinterpret_cast<uint4 *>(a_lds +  8) = z;
                *reinterpret_cast<uint4 *>(a_lds + 12) = z;
            }
        }
    };

    load_a(0);
    load_b_f16_raw<MOE_K64_K_TILE, B_ALIGNED16, K_PER_T>(b_col_ptr, 0, b_k_off, b_cur);

    const int lane_i = lane & 15;
    const uint32_t * A_stage = s_A + m0 * MOE_K64_STRIDE_U32;
    const uint32_t * B_stage = s_B + n0 * MOE_K64_STRIDE_U32;

    for (int kt = 0; kt < n_ktiles; ++kt) {
        store_a();
        store_b_f16_lds<K_PER_T>(b_lds, b_cur);
        __syncthreads();

        if (kt + 1 < n_ktiles) {
            load_a(kt + 1);
            load_b_f16_raw<MOE_K64_K_TILE, B_ALIGNED16, K_PER_T>(b_col_ptr, kt + 1, b_k_off, b_cur);
        }

#pragma unroll 1
        for (int kk = 0; kk < MOE_K64_K_TILE; kk += 16) {
            const int kk_u32 = kk >> 1;
            union { uint4 u4[2]; halfx16_t hf; } ua[M_SUB];
#pragma unroll
            for (int m = 0; m < M_SUB; ++m) {
                const uint32_t * pa = A_stage + (m * 16 + lane_i) * MOE_K64_STRIDE_U32 + kk_u32;
                ua[m].u4[0] = *reinterpret_cast<const uint4 *>(pa);
                ua[m].u4[1] = *reinterpret_cast<const uint4 *>(pa + 4);
            }
#pragma unroll
            for (int n = 0; n < N_SUB; ++n) {
                union { uint4 u4[2]; halfx16_t hf; } ub;
                const uint32_t * pb = B_stage + (n * 16 + lane_i) * MOE_K64_STRIDE_U32 + kk_u32;
                ub.u4[0] = *reinterpret_cast<const uint4 *>(pb);
                ub.u4[1] = *reinterpret_cast<const uint4 *>(pb + 4);
#pragma unroll
                for (int m = 0; m < M_SUB; ++m) {
                    acc[m][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ub.hf, ua[m].hf, acc[m][n]);
                }
            }
        }
        __syncthreads();
    }

    float * s_rw = reinterpret_cast<float *>(s_A);
    if constexpr (OUT_MODE != 3) {
        if (tid < J_TILE) {
            const int32_t idx = (tid < n_valid) ? ids_dst[col_low + tid] : -1;
            if constexpr (OUT_MODE == 2) {
                s_src1_row[tid] = (idx >= 0) ? (idx / n_expert_used) : -1;
                s_rw[tid]       = (idx >= 0) ? router_w[idx] : 0.0f;
            } else {
                s_src1_row[tid] = idx;
            }
        }
        __syncthreads();
    }

    const float scale  = x_scale ? x_scale[expert] : 1.0f;
    const int   m_lane = lane & 15;
    const int   n_half = lane >> 4;
#pragma unroll
    for (int n = 0; n < N_SUB; ++n) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int j_local = n0 + n * 16 + 2 * l + n_half;
            if (j_local >= n_valid) {
                continue;
            }
            if constexpr (OUT_MODE == 0) {
                float * dst_col = reinterpret_cast<float *>(dst_base) + (int64_t) s_src1_row[j_local] * s_dst;
#pragma unroll
                for (int m = 0; m < M_SUB; ++m) {
                    const int i = i0 + m0 + m * 16 + m_lane;
                    if (i < ne01) {
                        dst_col[i] = acc[m][n][l] * scale;
                    }
                }
            } else if constexpr (OUT_MODE == 1) {
                half * dst_col = reinterpret_cast<half *>(dst_base) + (int64_t) s_src1_row[j_local] * s_dst;
#pragma unroll
                for (int m = 0; m < M_SUB; ++m) {
                    const int i = i0 + m0 + m * 16 + m_lane;
                    if (i < ne01) {
                        dst_col[i] = __float2half(acc[m][n][l] * scale);
                    }
                }
            } else if constexpr (OUT_MODE == 3) {
                const int64_t i_ff = int64_t(i0) + warp_m * 16 + m_lane;
                if (i_ff < n_ff_out) {
                    half * dst_col = reinterpret_cast<half *>(dst_base) + int64_t(col_low + j_local) * s_dst;
                    const float g = acc[0][n][l] * scale;
                    const float u = acc[1][n][l] * scale;
                    dst_col[i_ff] = __float2half_rn(moe_situ_eval(g, u, situ_p));
                }
            } else {
                float * dst_col = reinterpret_cast<float *>(dst_base) + (int64_t) s_src1_row[j_local] * s_dst;
                const float w_tot = scale * s_rw[j_local];
#pragma unroll
                for (int m = 0; m < M_SUB; ++m) {
                    const int i = i0 + m0 + m * 16 + m_lane;
                    if (i < ne01) {
                        unsafeAtomicAdd(dst_col + i, acc[m][n][l] * w_tot);
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(src0_base, src1_base, ids_src1, ids_dst, tile_spec, x_scale, dst_base, router_w, n_expert_used, ne00, ne01, nb01, nb02, s11, s_dst, situ_p);
    NO_DEVICE_CODE;
#endif
}


// === V4 (L11.5): Zero-Stall High-Occupancy RDNA3.5 K_TILE=64 FP16-WMMA MoE ===
// XOR-swizzled stride=32 u32 (128 B/row -> exact 32,768 B LDS on 128x128 -> 2 WGs/CU),
// zero-WAR load_b prefetch, K-loop LDS-only barrier (0 buffer_gl0_inv), outer sched_barrier,
// wave-uniform dead-subtile WMMA skip + dead-col store_b skip, unrolled single-ua kk loop,
// and zero-scratch LDS-staged OUT_MODE=3 SiTU epilogue.
static __device__ __forceinline__ void moe_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__))
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

static __device__ __forceinline__ void unpack_nvfp4_sub16_f16_swiz(
        uint4 * __restrict__ s_A_u4, const int row, const int c0,
        const uint8_t d_byte, const uint32_t w0, const uint32_t w1) {
    const half d_h = __float2half_rn(ggml_cuda_ue4m3_to_fp32(d_byte));
    const half2 dh = __halves2half2(d_h, d_h);

    const uint32_t lo0 = nvfp4_pair_lo_f16(w0,       dh);
    const uint32_t lo1 = nvfp4_pair_lo_f16(w0 >> 16, dh);
    const uint32_t lo2 = nvfp4_pair_lo_f16(w1,       dh);
    const uint32_t lo3 = nvfp4_pair_lo_f16(w1 >> 16, dh);

    const uint32_t hi0 = nvfp4_pair_hi_f16(w0,       dh);
    const uint32_t hi1 = nvfp4_pair_hi_f16(w0 >> 16, dh);
    const uint32_t hi2 = nvfp4_pair_hi_f16(w1,       dh);
    const uint32_t hi3 = nvfp4_pair_hi_f16(w1 >> 16, dh);

    const int sw = row & 7;
    s_A_u4[row * 8 + ((c0 + 0) ^ sw)] = make_uint4(lo0, lo1, lo2, lo3);
    s_A_u4[row * 8 + ((c0 + 1) ^ sw)] = make_uint4(hi0, hi1, hi2, hi3);
}

static __device__ __forceinline__ void unpack_q8_sub16_f16_swiz(
        uint4 * __restrict__ s_A_u4, const int row, const int c0,
        const uint16_t d_bits, const uint32_t (&q4)[4]) {
    const half dh_s = __ushort_as_half(d_bits);
    const half2 dh = __halves2half2(dh_s, dh_s);
    uint32_t hpairs[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w = q4[i];
        const int8_t b0 = (int8_t) (w >>  0);
        const int8_t b1 = (int8_t) (w >>  8);
        const int8_t b2 = (int8_t) (w >> 16);
        const int8_t b3 = (int8_t) (w >> 24);
        const half2 p0 = __hmul2(__float22half2_rn(make_float2((float) b0, (float) b1)), dh);
        const half2 p1 = __hmul2(__float22half2_rn(make_float2((float) b2, (float) b3)), dh);
        hpairs[2 * i + 0] = *reinterpret_cast<const uint32_t *>(&p0);
        hpairs[2 * i + 1] = *reinterpret_cast<const uint32_t *>(&p1);
    }
    const int sw = row & 7;
    s_A_u4[row * 8 + ((c0 + 0) ^ sw)] = make_uint4(hpairs[0], hpairs[1], hpairs[2], hpairs[3]);
    s_A_u4[row * 8 + ((c0 + 1) ^ sw)] = make_uint4(hpairs[4], hpairs[5], hpairs[6], hpairs[7]);
}

template <int K_TILE, bool ALIGNED16, int K_PER_T>
static __device__ __forceinline__ void load_b_f16_raw_nowar(
        const half * __restrict__ b_col_ptr, const int kt, const int b_k_off,
        uint32_t (&b_reg)[K_PER_T / 2]) {
    if (b_col_ptr != nullptr) {
        const half * src = b_col_ptr + kt * K_TILE + b_k_off;
        if constexpr (ALIGNED16) {
            const uint4 * p = reinterpret_cast<const uint4 *>(src);
#pragma unroll
            for (int ks = 0; ks < K_PER_T / 2; ks += 4) {
                const uint4 v = p[ks >> 2];
                b_reg[ks + 0] = v.x; b_reg[ks + 1] = v.y;
                b_reg[ks + 2] = v.z; b_reg[ks + 3] = v.w;
            }
        } else {
            const uint16_t * hp = reinterpret_cast<const uint16_t *>(src);
#pragma unroll
            for (int ks = 0; ks < K_PER_T / 2; ++ks) {
                b_reg[ks] = uint32_t(hp[2 * ks]) | (uint32_t(hp[2 * ks + 1]) << 16);
            }
        }
    }
}

template <int K_PER_T>
static __device__ __forceinline__ void store_b_f16_lds_swiz(
        uint4 * __restrict__ s_B_u4, const int b_col, const int c0,
        const bool valid, const uint32_t (&b_reg)[K_PER_T / 2]) {
    static_assert(K_PER_T >= 8 && (K_PER_T % 8) == 0, "K_PER_T must be multiple of 8");
    const int sw = b_col & 7;
    if (valid) {
#pragma unroll
        for (int u = 0; u < K_PER_T / 8; ++u) {
            const int ks = u * 4;
            s_B_u4[b_col * 8 + ((c0 + u) ^ sw)] = make_uint4(b_reg[ks + 0], b_reg[ks + 1], b_reg[ks + 2], b_reg[ks + 3]);
        }
    } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int u = 0; u < K_PER_T / 8; ++u) {
            s_B_u4[b_col * 8 + ((c0 + u) ^ sw)] = z;
        }
    }
}

template <ggml_type TYPE_A, int I_TILE, int J_TILE, bool B_ALIGNED16, int OUT_MODE = 0>
__launch_bounds__(MOE_K64_NTHREADS, 2)
static __global__ void mul_mat_moe_f16_wmma_k64_v4(
        const char * __restrict__ src0_base,
        const half * __restrict__ src1_base,
        const int32_t * __restrict__ ids_src1,
        const int32_t * __restrict__ ids_dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const float * __restrict__ x_scale,
        void * __restrict__ dst_base,
        const float * __restrict__ router_w,
        const int n_expert_used,
        const int64_t ne00,
        const int64_t ne01,
        const int64_t nb01,
        const int64_t nb02,
        const int64_t s11,
        const int64_t s_dst,
        const paoai_situ_params situ_p = {}) {
#if defined(AMD_WMMA_256B_AVAILABLE)
    const int it = blockIdx.x;
    const int jt = blockIdx.y;

    const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
    const int col_low  = tsj.col_low;
    const int col_high = tsj.col_high;
    const int n_valid  = col_high - col_low;
    if (n_valid <= 0) {
        return;
    }

    const int expert       = tsj.expert;
    const int64_t n_ff_out = (OUT_MODE == 3) ? (ne01 >> 1) : ne01;
    const int i0           = (OUT_MODE == 3) ? (it * (I_TILE / 2)) : (it * I_TILE);
    if (i0 >= n_ff_out) {
        return;
    }

    // Exact 32,768 B LDS for 128x128 (16 KiB A + 16 KiB B, 0 prologue s_src1_row)
    __shared__ union {
        struct {
            uint4 A[I_TILE * 8];
            uint4 B[J_TILE * 8];
        } ab;
        float ep[MOE_K64_NTHREADS * 16];
    } smem;
    uint4 * s_A_u4 = smem.ab.A;
    uint4 * s_B_u4 = smem.ab.B;

    const int warp_id = threadIdx.y;
    const int lane    = threadIdx.x;
    const int tid     = warp_id * WARP_SIZE + lane;

    constexpr int M_SUB  = 2;
    constexpr int N_SUB  = (I_TILE == 128) ? (J_TILE / 32) : (J_TILE / 64);
    const int warp_m = (I_TILE == 128) ? (warp_id >> 1) : (warp_id >> 2);
    const int warp_n = (I_TILE == 128) ? (warp_id &  1) : (warp_id &  3);
    const int m0     = warp_m * 32;
    const int n0     = warp_n * (N_SUB * 16);
    const int n_rem  = n_valid - n0;

    using floatx8_t = __attribute__((ext_vector_type(8))) float;
    using halfx16_t = __attribute__((ext_vector_type(16))) _Float16;

    floatx8_t acc[M_SUB][N_SUB];
#pragma unroll
    for (int m = 0; m < M_SUB; ++m) {
#pragma unroll
        for (int n = 0; n < N_SUB; ++n) {
            acc[m][n] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    const char * src0_expert = src0_base + (int64_t) expert * nb02;
    const int    n_ktiles    = int(ne00 / MOE_K64_K_TILE);

    const int a_row = (I_TILE == 128) ? (tid >> 1) : (tid >> 2);
    const int a_sub = (I_TILE == 128) ? (tid &  1) : (tid &  3);
    const int a_c0  = (I_TILE == 128) ? (a_sub * 4) : (a_sub * 2);
    int64_t g_a_row;
    bool a_active;
    if constexpr (OUT_MODE == 3) {
        const int64_t i_ff_load = int64_t(i0) + (a_row >> 5) * 16 + (a_row & 15);
        const int64_t is_up     = (a_row >> 4) & 1;
        a_active = (i_ff_load < n_ff_out);
        g_a_row  = a_active ? (i_ff_load + is_up * n_ff_out) : ne01;
    } else {
        g_a_row  = (int64_t) i0 + a_row;
        a_active = (g_a_row < ne01);
    }
    const char * a_row_ptr = a_active ? (src0_expert + g_a_row * nb01) : nullptr;

    constexpr int N_COL_T  = MOE_K64_NTHREADS / J_TILE;
    constexpr int K_PER_T  = MOE_K64_K_TILE / N_COL_T;
    const int b_col        = tid / N_COL_T;
    const int b_k_off      = (tid % N_COL_T) * K_PER_T;
    const int b_c0         = b_k_off >> 3;
    const int b_col_lim    = (n_valid + 15) & ~15;
    const int32_t b_r_idx  = (b_col < n_valid) ? (ids_src1 ? ids_src1[col_low + b_col] : (col_low + b_col)) : -1;
    const half * b_col_ptr = (b_r_idx >= 0) ? (src1_base + (int64_t) b_r_idx * s11) : nullptr;

    uint16_t nv_d16 = 0u;
    uint32_t nv_qs[(I_TILE == 128) ? 4 : 2];
    uint16_t q8_d[1] = {0u};
    uint32_t q8_qs[(I_TILE == 128) ? 8 : 4];
    uint32_t b_cur[K_PER_T / 2];

    auto load_a = [&](int kt) {
        if (!a_active) {
            return;
        }
        if constexpr (TYPE_A == GGML_TYPE_NVFP4) {
            const block_nvfp4 * blk = reinterpret_cast<const block_nvfp4 *>(a_row_ptr) + kt;
            if constexpr (I_TILE == 128) {
                nv_d16 = uint16_t(blk->d[a_sub * 2]) | (uint16_t(blk->d[a_sub * 2 + 1]) << 8);
                const uint32_t * p = reinterpret_cast<const uint32_t *>(blk->qs + a_sub * 16);
                nv_qs[0] = p[0]; nv_qs[1] = p[1]; nv_qs[2] = p[2]; nv_qs[3] = p[3];
            } else {
                nv_d16 = uint16_t(blk->d[a_sub]);
                const uint32_t * p = reinterpret_cast<const uint32_t *>(blk->qs + a_sub * 8);
                nv_qs[0] = p[0]; nv_qs[1] = p[1];
            }
        } else {
            if constexpr (I_TILE == 128) {
                const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(a_row_ptr) + kt * 2 + a_sub;
                std::memcpy(&q8_d[0], &blk->d, 2);
                std::memcpy(q8_qs, blk->qs, 32);
            } else {
                const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(a_row_ptr) + kt * 2 + (a_sub >> 1);
                std::memcpy(&q8_d[0], &blk->d, 2);
                std::memcpy(q8_qs, blk->qs + (a_sub & 1) * 16, 16);
            }
        }
    };

    auto store_a = [&]() {
        if (a_active) {
            if constexpr (TYPE_A == GGML_TYPE_NVFP4) {
                if constexpr (I_TILE == 128) {
                    unpack_nvfp4_sub16_f16_swiz(s_A_u4, a_row, a_c0 + 0, uint8_t(nv_d16 & 0xFFu), nv_qs[0], nv_qs[1]);
                    unpack_nvfp4_sub16_f16_swiz(s_A_u4, a_row, a_c0 + 2, uint8_t(nv_d16 >> 8),    nv_qs[2], nv_qs[3]);
                } else {
                    unpack_nvfp4_sub16_f16_swiz(s_A_u4, a_row, a_c0 + 0, uint8_t(nv_d16), nv_qs[0], nv_qs[1]);
                }
            } else {
                if constexpr (I_TILE == 128) {
                    const uint32_t s0[4] = {q8_qs[0], q8_qs[1], q8_qs[2], q8_qs[3]};
                    const uint32_t s1[4] = {q8_qs[4], q8_qs[5], q8_qs[6], q8_qs[7]};
                    unpack_q8_sub16_f16_swiz(s_A_u4, a_row, a_c0 + 0, q8_d[0], s0);
                    unpack_q8_sub16_f16_swiz(s_A_u4, a_row, a_c0 + 2, q8_d[0], s1);
                } else {
                    const uint32_t s0[4] = {q8_qs[0], q8_qs[1], q8_qs[2], q8_qs[3]};
                    unpack_q8_sub16_f16_swiz(s_A_u4, a_row, a_c0 + 0, q8_d[0], s0);
                }
            }
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            const int sw = a_row & 7;
            s_A_u4[a_row * 8 + ((a_c0 + 0) ^ sw)] = z;
            s_A_u4[a_row * 8 + ((a_c0 + 1) ^ sw)] = z;
            if constexpr (I_TILE == 128) {
                s_A_u4[a_row * 8 + ((a_c0 + 2) ^ sw)] = z;
                s_A_u4[a_row * 8 + ((a_c0 + 3) ^ sw)] = z;
            }
        }
    };

    load_a(0);
    load_b_f16_raw_nowar<MOE_K64_K_TILE, B_ALIGNED16, K_PER_T>(b_col_ptr, 0, b_k_off, b_cur);

    const int lane_i = lane & 15;
    const int lane_sw = lane_i & 7;
    const uint4 * A_stage_u4 = s_A_u4 + (m0 + lane_i) * 8;
    const uint4 * B_stage_u4 = s_B_u4 + (n0 + lane_i) * 8;

    for (int kt = 0; kt < n_ktiles; ++kt) {
        store_a();
        if (b_col < b_col_lim) {
            store_b_f16_lds_swiz<K_PER_T>(s_B_u4, b_col, b_c0, b_col_ptr != nullptr, b_cur);
        }
        moe_lds_barrier();

        if (kt + 1 < n_ktiles) {
            load_a(kt + 1);
            load_b_f16_raw_nowar<MOE_K64_K_TILE, B_ALIGNED16, K_PER_T>(b_col_ptr, kt + 1, b_k_off, b_cur);
        }
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif

        if (n_rem > 0) {
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int c_kk = ks * 2;
                const int sw0 = (c_kk + 0) ^ lane_sw;
                const int sw1 = (c_kk + 1) ^ lane_sw;
                union { uint4 u4[2]; halfx16_t hf; } ua[M_SUB];
#pragma unroll
                for (int m = 0; m < M_SUB; ++m) {
                    ua[m].u4[0] = A_stage_u4[m * 128 + sw0];
                    ua[m].u4[1] = A_stage_u4[m * 128 + sw1];
                }
#pragma unroll
                for (int n = 0; n < N_SUB; ++n) {
                    if (n * 16 < n_rem) {
                        union { uint4 u4[2]; halfx16_t hf; } ub;
                        ub.u4[0] = B_stage_u4[n * 128 + sw0];
                        ub.u4[1] = B_stage_u4[n * 128 + sw1];
#pragma unroll
                        for (int m = 0; m < M_SUB; ++m) {
                            acc[m][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ub.hf, ua[m].hf, acc[m][n]);
                        }
                    }
                }
            }
        }
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        moe_lds_barrier();
    }

    int32_t * s_dst_row = reinterpret_cast<int32_t *>(s_A_u4);
    float   * s_rw      = reinterpret_cast<float *>(s_dst_row + J_TILE);
    if constexpr (OUT_MODE != 3) {
        if (tid < J_TILE) {
            const int32_t idx = (tid < n_valid) ? ids_dst[col_low + tid] : -1;
            if constexpr (OUT_MODE == 2) {
                s_dst_row[tid] = (idx >= 0) ? (idx / n_expert_used) : -1;
                s_rw[tid]      = (idx >= 0) ? router_w[idx] : 0.0f;
            } else {
                s_dst_row[tid] = idx;
            }
        }
        __syncthreads();
    }

    const float scale = x_scale ? x_scale[expert] : 1.0f;
    const int m_lane = lane & 15;
    const int n_half = lane >> 4;
    if constexpr (OUT_MODE == 3) {
        const int64_t i_ff = int64_t(i0) + warp_m * 16 + m_lane;
        if (i_ff < n_ff_out && n_rem > 0) {
#pragma unroll
            for (int n = 0; n < N_SUB; ++n) {
                if (n * 16 >= n_rem) {
                    break;
                }
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    smem.ep[(l + 0) * MOE_K64_NTHREADS + tid] = acc[0][n][l] * scale;
                    smem.ep[(l + 8) * MOE_K64_NTHREADS + tid] = acc[1][n][l] * scale;
                }
#pragma unroll 1
                for (int l = 0; l < 8; ++l) {
                    const int j_local = n0 + n * 16 + 2 * l + n_half;
                    if (j_local >= n_valid) {
                        continue;
                    }
                    half * dst_col = reinterpret_cast<half *>(dst_base) + int64_t(col_low + j_local) * s_dst;
                    const float g = smem.ep[(l + 0) * MOE_K64_NTHREADS + tid];
                    const float u = smem.ep[(l + 8) * MOE_K64_NTHREADS + tid];
                    dst_col[i_ff] = __float2half_rn(moe_situ_eval(g, u, situ_p));
                }
            }
        }
    } else {
#pragma unroll
        for (int n = 0; n < N_SUB; ++n) {
            if (n * 16 >= n_rem) {
                break;
            }
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int j_local = n0 + n * 16 + 2 * l + n_half;
                if (j_local >= n_valid) {
                    continue;
                }
                if constexpr (OUT_MODE == 0) {
                    float * dst_col = reinterpret_cast<float *>(dst_base) + (int64_t) s_dst_row[j_local] * s_dst;
#pragma unroll
                    for (int m = 0; m < M_SUB; ++m) {
                        const int i = i0 + m0 + m * 16 + m_lane;
                        if (i < ne01) {
                            dst_col[i] = acc[m][n][l] * scale;
                        }
                    }
                } else if constexpr (OUT_MODE == 1) {
                    half * dst_col = reinterpret_cast<half *>(dst_base) + (int64_t) s_dst_row[j_local] * s_dst;
#pragma unroll
                    for (int m = 0; m < M_SUB; ++m) {
                        const int i = i0 + m0 + m * 16 + m_lane;
                        if (i < ne01) {
                            dst_col[i] = __float2half(acc[m][n][l] * scale);
                        }
                    }
                } else {
                    float * dst_col = reinterpret_cast<float *>(dst_base) + (int64_t) s_dst_row[j_local] * s_dst;
                    const float w_tot = scale * s_rw[j_local];
#pragma unroll
                    for (int m = 0; m < M_SUB; ++m) {
                        const int i = i0 + m0 + m * 16 + m_lane;
                        if (i < ne01) {
                            unsafeAtomicAdd(dst_col + i, acc[m][n][l] * w_tot);
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(src0_base, src1_base, ids_src1, ids_dst, tile_spec, x_scale, dst_base, router_w, n_expert_used, ne00, ne01, nb01, nb02, s11, s_dst, situ_p);
    NO_DEVICE_CODE;
#endif
}


// === V5 (L11.13): BM=256 Interleaved Zero-Branch RDNA3.5 K_TILE=64 FP16-WMMA MoE ===
// Linear-padded stride = 72 halfs (9 uint4 = 144 B/row, 0 bank conflicts, 0 XOR swizzle),
// exact 55,296 B LDS for 128x256 (18 KiB W + 36 KiB X <= 64 KiB/CU -> 2 WGs/WGP),
// interleaved wq/cg wave mapping (all 8 waves active for n_valid >= 64),
// zero-branch wave-uniform step<NTL>() WMMA core with 2-deep weight LDS pipelining,
// v_perm_b32 Q8_0 (h_raw + (-1152.0)) * dh dequant, s_setprio(3) staging slip-in,
// and pure-register OUT_MODE=3 SiTU epilogue (zero LDS bounce).
static constexpr int MOE_V5_STRIDE_U4 = (MOE_K64_K_TILE + 8) / 8; // 9 uint4 = 72 halfs = 144 B

static int moe_v5_mode() {
    static const int mode = []() {
        const char * v = std::getenv("PAOAI_T218_MOE_V5");
        return v ? std::atoi(v) : 2;
    }();
    return mode;
}

static int moe_select_j_tile(const int j_override, const int64_t ncols_opt) {
    const int v5 = moe_v5_mode();
    if (j_override == 32 || j_override == 64 || j_override == 128 || (j_override == 256 && v5 > 0)) {
        return j_override;
    }
    if (v5 == 2 && ncols_opt >= 64) {
        return 256;
    }
    if (v5 == 3) {
        if (ncols_opt >= 64) return 256;
        if (ncols_opt >= 32) return 128;
    }
    if (v5 == 4 && ncols_opt >= 32) {
        return 256;
    }
    return ncols_opt <= 24 ? 32 : (ncols_opt <= 48 ? 64 : 128);
}

static __device__ __forceinline__ float ue4m3_branchless_v5(const uint32_t x) {
    const uint32_t e   = (x >> 3) & 15u;
    const uint32_t m   = x & 7u;
    const float    nrm = __uint_as_float(((e + 119u) << 23) | (m << 20));
    const float    sub = (float) m * (1.0f / 1024.0f);
    const float    r   = e ? nrm : sub;
    return (x == 0x00u || x == 0x7Fu) ? 0.0f : r;
}

static __device__ __forceinline__ void nib4_to_half_v5(
        const uint32_t n, uint32_t & a, uint32_t & b) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t m  = n & 0x07070707u;
    const uint32_t t  = (n << 4) & 0x80808080u;
    const uint32_t sA = __builtin_amdgcn_perm(m, 0x0C0C0C0Cu, 0x05000400u);
    const uint32_t sB = __builtin_amdgcn_perm(m, 0x0C0C0C0Cu, 0x07000600u);
    a = __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, sA) |
        __builtin_amdgcn_perm(t, 0u, 0x050C040Cu);
    b = __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, sB) |
        __builtin_amdgcn_perm(t, 0u, 0x070C060Cu);
#else
    const half2 dh1 = __halves2half2(__float2half(1.0f), __float2half(1.0f));
    a = nvfp4_pair_lo_f16(n, dh1);
    b = nvfp4_pair_lo_f16(n >> 16, dh1);
#endif
}

static __device__ __forceinline__ void unpack_nvfp4_sub16_f16_v5(
        uint4 * __restrict__ s_W_u4, const int row, const int c0,
        const uint32_t d_byte, const uint32_t w0, const uint32_t w1) {
    const half  d_h = __float2half_rn(ue4m3_branchless_v5(d_byte));
    const half2 dh  = __halves2half2(d_h, d_h);

    uint32_t a0, b0, a1, b1, a2, b2, a3, b3;
    nib4_to_half_v5(w0 & 0x0F0F0F0Fu,        a0, b0);
    nib4_to_half_v5(w1 & 0x0F0F0F0Fu,        a1, b1);
    nib4_to_half_v5((w0 >> 4) & 0x0F0F0F0Fu, a2, b2);
    nib4_to_half_v5((w1 >> 4) & 0x0F0F0F0Fu, a3, b3);

    auto mul_dh = [&](const uint32_t u) -> uint32_t {
        const half2 p = __hmul2(*reinterpret_cast<const half2 *>(&u), dh);
        return *reinterpret_cast<const uint32_t *>(&p);
    };

    s_W_u4[row * MOE_V5_STRIDE_U4 + c0 + 0] = make_uint4(mul_dh(a0), mul_dh(b0), mul_dh(a1), mul_dh(b1));
    s_W_u4[row * MOE_V5_STRIDE_U4 + c0 + 1] = make_uint4(mul_dh(a2), mul_dh(b2), mul_dh(a3), mul_dh(b3));
}

static __device__ __forceinline__ void unpack_q8_sub16_f16_v5(
        uint4 * __restrict__ s_W_u4, const int row, const int c0,
        const uint16_t d_bits, const uint32_t (&q4)[4]) {
    const half dh_s = __ushort_as_half(d_bits);
    const half2 dh = __halves2half2(dh_s, dh_s);
#if defined(__HIP_DEVICE_COMPILE__)
    const half neg1152_s = __ushort_as_half(0xE480u); // exact -1152.0h
    const half2 neg1152  = __halves2half2(neg1152_s, neg1152_s);
#endif
    uint32_t hpairs[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w = q4[i];
#if defined(__HIP_DEVICE_COMPILE__)
        const uint32_t u  = w ^ 0x80808080u;
        const uint32_t r0 = __builtin_amdgcn_perm(0x64646464u, u, 0x04010400u);
        const uint32_t r1 = __builtin_amdgcn_perm(0x64646464u, u, 0x04030402u);
        const half2 p0 = __hmul2(__hadd2(*reinterpret_cast<const half2 *>(&r0), neg1152), dh);
        const half2 p1 = __hmul2(__hadd2(*reinterpret_cast<const half2 *>(&r1), neg1152), dh);
#else
        const int8_t b0 = (int8_t) (w >>  0);
        const int8_t b1 = (int8_t) (w >>  8);
        const int8_t b2 = (int8_t) (w >> 16);
        const int8_t b3 = (int8_t) (w >> 24);
        const half2 p0 = __hmul2(__float22half2_rn(make_float2((float) b0, (float) b1)), dh);
        const half2 p1 = __hmul2(__float22half2_rn(make_float2((float) b2, (float) b3)), dh);
#endif
        hpairs[2 * i + 0] = *reinterpret_cast<const uint32_t *>(&p0);
        hpairs[2 * i + 1] = *reinterpret_cast<const uint32_t *>(&p1);
    }
    s_W_u4[row * MOE_V5_STRIDE_U4 + c0 + 0] = make_uint4(hpairs[0], hpairs[1], hpairs[2], hpairs[3]);
    s_W_u4[row * MOE_V5_STRIDE_U4 + c0 + 1] = make_uint4(hpairs[4], hpairs[5], hpairs[6], hpairs[7]);
}

static __device__ __forceinline__ float one_minus_exp_v5(const float x, const float e) {
    const float p = x * (1.0f + x * (-0.5f + x * (1.0f / 6.0f - x * (1.0f / 24.0f))));
    return fabsf(x) < 0.0625f ? p : (1.0f - e);
}

static __device__ __forceinline__ float fast_tanhf_v5(const float x) {
    const float t = 2.0f * fabsf(x);
    const float e = __expf(-t);
    return copysignf(one_minus_exp_v5(t, e) * __frcp_rn(1.0f + e), x);
}

static __device__ __forceinline__ float moe_situ_eval_fast_v5(
        const float g, const float u, const paoai_situ_params & sp) {
    const float act = sp.s1 * fast_tanhf_v5(sp.s0 * g + sp.b0) + sp.b1;
    const float sig = __frcp_rn(1.0f + __expf(-fmaxf(g, -80.0f)));
    const float lin = sp.s3 * fast_tanhf_v5(sp.s2 * u + sp.b2) + sp.b3;
    return __fmul_rn(__fmul_rn(act, sig), lin);
}

template <ggml_type TYPE_A, int J_TILE, bool B_ALIGNED16, int OUT_MODE = 0, bool CHECK_I = true>
__launch_bounds__(MOE_K64_NTHREADS)
static __global__ void mul_mat_moe_f16_wmma_k64_v5(
        const char * __restrict__ src0_base,
        const half * __restrict__ src1_base,
        const int32_t * __restrict__ ids_src1,
        const int32_t * __restrict__ ids_dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const float * __restrict__ x_scale,
        void * __restrict__ dst_base,
        const float * __restrict__ router_w,
        const int n_expert_used,
        const int64_t ne00,
        const int64_t ne01,
        const int64_t nb01,
        const int64_t nb02,
        const int64_t s11,
        const int64_t s_dst,
        const paoai_situ_params situ_p,
        const float scale_mul) {
#if defined(AMD_WMMA_256B_AVAILABLE)
    static_assert(J_TILE == 128 || J_TILE == 256, "V5 supports J_TILE == 128 or 256");
    constexpr int I_TILE  = 128;
    constexpr int T_TILES = J_TILE / 64; // 4 for J=256, 2 for J=128
    constexpr int N_COL_T = MOE_K64_NTHREADS / J_TILE; // 1 for J=256, 2 for J=128
    constexpr int K_PER_T = MOE_K64_K_TILE / N_COL_T;  // 64 for J=256, 32 for J=128
    constexpr int U4_PER_T = K_PER_T / 8;              // 8 for J=256, 4 for J=128

    const int it = blockIdx.x;
    const int jt = blockIdx.y;

    const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
    const int col_low  = tsj.col_low;
    const int col_high = tsj.col_high;
    const int n_valid  = col_high - col_low;
    if (n_valid <= 0) {
        return;
    }

    const int expert       = tsj.expert;
    const int64_t n_ff_out = (OUT_MODE == 3) ? (ne01 >> 1) : ne01;
    const int i0           = (OUT_MODE == 3) ? (it * (I_TILE / 2)) : (it * I_TILE);
    if (i0 >= n_ff_out) {
        return;
    }

    // Exact 55,296 B LDS for J=256 (18 KiB W + 36 KiB X <= 64 KiB/CU -> 2 WGs/WGP)
    // Exact 36,864 B LDS for J=128 (18 KiB W + 18 KiB X -> 3 WGs/WGP)
    __shared__ struct {
        uint4 W[I_TILE * MOE_V5_STRIDE_U4];
        uint4 X[J_TILE * MOE_V5_STRIDE_U4];
    } smem;
    uint4 * s_W_u4 = smem.W;
    uint4 * s_X_u4 = smem.X;

    const int warp_id = threadIdx.y;
    const int lane    = threadIdx.x;
    const int tid     = warp_id * WARP_SIZE + lane;

    // Interleaved wave mapping: 4 token quadrants (wq) x 2 channel halves (cg)
    const int wq  = warp_id >> 1; // 0..3
    const int cg  = warp_id &  1; // 0..1
    const int ln  = lane & 15;    // 0..15
    const int hi  = lane >> 4;    // 0..1
    int ntl = 0;
#pragma unroll
    for (int t = 0; t < T_TILES; ++t) {
        ntl += (wq * 16 + 64 * t < n_valid);
    }

    using floatx8_t = __attribute__((ext_vector_type(8))) float;
    using halfx16_t = __attribute__((ext_vector_type(16))) _Float16;

    floatx8_t facc[T_TILES][4];
#pragma unroll
    for (int t = 0; t < T_TILES; ++t) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            facc[t][c] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    const char * src0_expert = src0_base + (int64_t) expert * nb02;
    const int    n_ktiles    = int(ne00 / MOE_K64_K_TILE);

    const int a_row = tid >> 1; // 0..127
    const int a_sub = tid &  1; // 0..1
    const int a_c0  = a_sub * 4;
    int64_t g_a_row;
    bool a_active;
    if constexpr (OUT_MODE == 3) {
        const int64_t i_ff_load = int64_t(i0) + (a_row >> 5) * 16 + (a_row & 15);
        const int64_t is_up     = (a_row >> 4) & 1;
        a_active = !CHECK_I || (i_ff_load < n_ff_out);
        g_a_row  = a_active ? (i_ff_load + is_up * n_ff_out) : 0;
    } else {
        g_a_row  = (int64_t) i0 + a_row;
        a_active = !CHECK_I || (g_a_row < ne01);
        if constexpr (CHECK_I) {
            if (!a_active) g_a_row = 0;
        }
    }
    const char * a_row_ptr = src0_expert + g_a_row * nb01;

    // X staging: identical condition (b_col < n_valid) in gload & sstore;
    // unused tail rows are never staged (a WMMA output row depends only on its own A row).
    const int b_col    = (N_COL_T == 1) ? tid : (tid >> 1);
    const int b_k_off  = (N_COL_T == 1) ? 0   : ((tid & 1) * K_PER_T);
    const int b_c0     = (N_COL_T == 1) ? 0   : ((tid & 1) * 4);
    const bool b_valid = (b_col < n_valid);
    const int b_pos    = col_low + (b_valid ? b_col : 0);
    const int32_t b_r_idx = ids_src1 ? ids_src1[b_pos] : b_pos;
    const half * b_col_ptr = src1_base + (int64_t) b_r_idx * s11 + b_k_off;

    using u32x4_t = __attribute__((ext_vector_type(4))) uint32_t;
    uint32_t raw_d = 0u;
    u32x4_t  raw_q0 = {0u, 0u, 0u, 0u};
    u32x4_t  raw_q1 = {0u, 0u, 0u, 0u};
    u32x4_t  xa0 = {0u, 0u, 0u, 0u}, xa1 = {0u, 0u, 0u, 0u};
    u32x4_t  xa2 = {0u, 0u, 0u, 0u}, xa3 = {0u, 0u, 0u, 0u};
    u32x4_t  xa4 = {0u, 0u, 0u, 0u}, xa5 = {0u, 0u, 0u, 0u};
    u32x4_t  xa6 = {0u, 0u, 0u, 0u}, xa7 = {0u, 0u, 0u, 0u};

    auto gload = [&](const int kt) {
        if (!CHECK_I || a_active) {
            if constexpr (TYPE_A == GGML_TYPE_NVFP4) {
                const uint8_t * b = reinterpret_cast<const uint8_t *>(a_row_ptr) + (size_t) kt * 36;
                raw_d = *reinterpret_cast<const uint32_t *>(b);
                const uint32_t * qp = reinterpret_cast<const uint32_t *>(b + 4 + 16 * a_sub);
                raw_q0 = {qp[0], qp[1], qp[2], qp[3]};
            } else {
                const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(a_row_ptr) + kt * 2 + a_sub;
                uint16_t d16 = 0u;
                std::memcpy(&d16, &blk->d, 2);
                raw_d = d16;
                uint32_t tmp[8];
                std::memcpy(tmp, blk->qs, 32);
                raw_q0 = {tmp[0], tmp[1], tmp[2], tmp[3]};
                raw_q1 = {tmp[4], tmp[5], tmp[6], tmp[7]};
            }
        }
        if (b_valid) {
            const half * xp = b_col_ptr + (size_t) kt * MOE_K64_K_TILE;
            if constexpr (B_ALIGNED16) {
                const u32x4_t * vp = reinterpret_cast<const u32x4_t *>(xp);
                xa0 = vp[0]; xa1 = vp[1]; xa2 = vp[2]; xa3 = vp[3];
                if constexpr (U4_PER_T == 8) {
                    xa4 = vp[4]; xa5 = vp[5]; xa6 = vp[6]; xa7 = vp[7];
                }
            } else {
                const uint16_t * hp = reinterpret_cast<const uint16_t *>(xp);
                auto ld8 = [&](const int k8) -> u32x4_t {
                    return {
                        uint32_t(hp[k8 + 0]) | (uint32_t(hp[k8 + 1]) << 16),
                        uint32_t(hp[k8 + 2]) | (uint32_t(hp[k8 + 3]) << 16),
                        uint32_t(hp[k8 + 4]) | (uint32_t(hp[k8 + 5]) << 16),
                        uint32_t(hp[k8 + 6]) | (uint32_t(hp[k8 + 7]) << 16)
                    };
                };
                xa0 = ld8(0); xa1 = ld8(8); xa2 = ld8(16); xa3 = ld8(24);
                if constexpr (U4_PER_T == 8) {
                    xa4 = ld8(32); xa5 = ld8(40); xa6 = ld8(48); xa7 = ld8(56);
                }
            }
        }
    };

    auto sstore = [&]() {
        if (!CHECK_I || a_active) {
            if constexpr (TYPE_A == GGML_TYPE_NVFP4) {
                const uint32_t d_hi = raw_d >> (16 * a_sub);
                unpack_nvfp4_sub16_f16_v5(s_W_u4, a_row, a_c0 + 0, d_hi & 0xFFu,        raw_q0[0], raw_q0[1]);
                unpack_nvfp4_sub16_f16_v5(s_W_u4, a_row, a_c0 + 2, (d_hi >> 8) & 0xFFu, raw_q0[2], raw_q0[3]);
            } else {
                const uint32_t s0[4] = {raw_q0[0], raw_q0[1], raw_q0[2], raw_q0[3]};
                const uint32_t s1[4] = {raw_q1[0], raw_q1[1], raw_q1[2], raw_q1[3]};
                unpack_q8_sub16_f16_v5(s_W_u4, a_row, a_c0 + 0, uint16_t(raw_d), s0);
                unpack_q8_sub16_f16_v5(s_W_u4, a_row, a_c0 + 2, uint16_t(raw_d), s1);
            }
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            uint4 * dst = s_W_u4 + a_row * MOE_V5_STRIDE_U4 + a_c0;
            dst[0] = z; dst[1] = z; dst[2] = z; dst[3] = z;
        }
        if (b_valid) {
            u32x4_t * xd = reinterpret_cast<u32x4_t *>(s_X_u4 + b_col * MOE_V5_STRIDE_U4 + b_c0);
            xd[0] = xa0; xd[1] = xa1; xd[2] = xa2; xd[3] = xa3;
            if constexpr (U4_PER_T == 8) {
                xd[4] = xa4; xd[5] = xa5; xd[6] = xa6; xd[7] = xa7;
            }
        }
    };

    // Prologue stages kt=0 before entering the K-loop so gload(kt+1) starts cleanly with vmcnt==0!
    gload(0);
    sstore();
    moe_lds_barrier();

    const uint4 * W_stage_u4 = s_W_u4 + (cg * 64 + ln) * MOE_V5_STRIDE_U4;
    const uint4 * X_stage_u4 = s_X_u4 + (wq * 16 + ln) * MOE_V5_STRIDE_U4;

    auto step = [&]<int NTL>() {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int c_kk = ks * 2;
            union { uint4 u4[2]; halfx16_t hf; } ub[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                ub[c].u4[0] = W_stage_u4[c * (16 * MOE_V5_STRIDE_U4) + c_kk + 0];
                ub[c].u4[1] = W_stage_u4[c * (16 * MOE_V5_STRIDE_U4) + c_kk + 1];
            }
#pragma unroll
            for (int t = 0; t < NTL; ++t) {
                union { uint4 u4[2]; halfx16_t hf; } ua;
                ua.u4[0] = X_stage_u4[t * (64 * MOE_V5_STRIDE_U4) + c_kk + 0];
                ua.u4[1] = X_stage_u4[t * (64 * MOE_V5_STRIDE_U4) + c_kk + 1];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    facc[t][c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ua.hf, ub[c].hf, facc[t][c]);
                }
            }
        }
    };

    for (int kt = 0; kt < n_ktiles; ++kt) {
        if (kt + 1 < n_ktiles) {
            gload(kt + 1);
        }
        if constexpr (T_TILES == 4) {
            if (ntl == 4)      step.template operator()<4>();
            else if (ntl == 3) step.template operator()<3>();
            else if (ntl == 2) step.template operator()<2>();
            else if (ntl == 1) step.template operator()<1>();
        } else {
            if (ntl == 2)      step.template operator()<2>();
            else if (ntl == 1) step.template operator()<1>();
        }
        moe_lds_barrier();
        if (kt + 1 < n_ktiles) {
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_s_setprio(3);
#endif
            sstore();
            moe_lds_barrier();
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_s_setprio(0);
#endif
        }
    }

    const float scale = (x_scale ? x_scale[expert] : 1.0f) * scale_mul;

    if constexpr (OUT_MODE == 3) {
        // Rolled fast SiTU epilogue using dead smem (already post-barrier!) -> compact L0I footprint + 0 spill
        float * s_ep = reinterpret_cast<float *>(s_W_u4);
        const int64_t i_ff0 = int64_t(i0) + cg * 32 + ln;
        const int64_t i_ff1 = i_ff0 + 16;
        auto write_situ_tile = [&]<int T>() {
            const int tok_base = wq * 16 + T * 64;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                s_ep[(0  + l) * MOE_K64_NTHREADS + tid] = facc[T][0][l] * scale;
                s_ep[(8  + l) * MOE_K64_NTHREADS + tid] = facc[T][1][l] * scale;
                s_ep[(16 + l) * MOE_K64_NTHREADS + tid] = facc[T][2][l] * scale;
                s_ep[(24 + l) * MOE_K64_NTHREADS + tid] = facc[T][3][l] * scale;
            }
#pragma unroll 1
            for (int l = 0; l < 8; ++l) {
                const int j_local = tok_base + 2 * l + hi;
                if (j_local < n_valid) {
                    half * dst_col = reinterpret_cast<half *>(dst_base) + int64_t(col_low + j_local) * s_dst;
                    if (!CHECK_I || i_ff0 < n_ff_out) {
                        const float g0 = s_ep[(0 + l) * MOE_K64_NTHREADS + tid];
                        const float u0 = s_ep[(8 + l) * MOE_K64_NTHREADS + tid];
                        dst_col[i_ff0] = __float2half_rn(moe_situ_eval_fast_v5(g0, u0, situ_p));
                    }
                    if (!CHECK_I || i_ff1 < n_ff_out) {
                        const float g1 = s_ep[(16 + l) * MOE_K64_NTHREADS + tid];
                        const float u1 = s_ep[(24 + l) * MOE_K64_NTHREADS + tid];
                        dst_col[i_ff1] = __float2half_rn(moe_situ_eval_fast_v5(g1, u1, situ_p));
                    }
                }
            }
        };
        if (ntl >= 1) write_situ_tile.template operator()<0>();
        if (ntl >= 2) write_situ_tile.template operator()<1>();
        if constexpr (T_TILES == 4) {
            if (ntl >= 3) write_situ_tile.template operator()<2>();
            if (ntl >= 4) write_situ_tile.template operator()<3>();
        }
    } else {
        int32_t * s_dst_row = reinterpret_cast<int32_t *>(s_W_u4);
        float   * s_rw      = reinterpret_cast<float *>(s_dst_row + J_TILE);
        if (tid < J_TILE) {
            const int32_t idx = (tid < n_valid) ? ids_dst[col_low + tid] : -1;
            if constexpr (OUT_MODE == 2) {
                s_dst_row[tid] = (idx >= 0) ? (idx / n_expert_used) : -1;
                s_rw[tid]      = (idx >= 0) ? router_w[idx] : 0.0f;
            } else {
                s_dst_row[tid] = idx;
            }
        }
        moe_lds_barrier();

        auto write_out_tile = [&]<int T>() {
            const int tok_base = wq * 16 + T * 64;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int j_local = tok_base + 2 * l + hi;
                if (j_local < n_valid) {
                    if constexpr (OUT_MODE == 0) {
                        float * dst_col = reinterpret_cast<float *>(dst_base) + int64_t(s_dst_row[j_local]) * s_dst;
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const int i = i0 + cg * 64 + c * 16 + ln;
                            if (!CHECK_I || i < ne01) {
                                dst_col[i] = facc[T][c][l] * scale;
                            }
                        }
                    } else if constexpr (OUT_MODE == 1) {
                        half * dst_col = reinterpret_cast<half *>(dst_base) + int64_t(s_dst_row[j_local]) * s_dst;
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const int i = i0 + cg * 64 + c * 16 + ln;
                            if (!CHECK_I || i < ne01) {
                                dst_col[i] = __float2half(facc[T][c][l] * scale);
                            }
                        }
                    } else {
                        float * dst_col = reinterpret_cast<float *>(dst_base) + int64_t(s_dst_row[j_local]) * s_dst;
                        const float w_tot = scale * s_rw[j_local];
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const int i = i0 + cg * 64 + c * 16 + ln;
                            if (!CHECK_I || i < ne01) {
                                unsafeAtomicAdd(dst_col + i, facc[T][c][l] * w_tot);
                            }
                        }
                    }
                }
            }
        };
        if (ntl >= 1) write_out_tile.template operator()<0>();
        if (ntl >= 2) write_out_tile.template operator()<1>();
        if constexpr (T_TILES == 4) {
            if (ntl >= 3) write_out_tile.template operator()<2>();
            if (ntl >= 4) write_out_tile.template operator()<3>();
        }
    }
#else
    GGML_UNUSED_VARS(src0_base, src1_base, ids_src1, ids_dst, tile_spec, x_scale, dst_base, router_w, n_expert_used, ne00, ne01, nb01, nb02, s11, s_dst, situ_p, scale_mul);
    NO_DEVICE_CODE;
#endif
}

template <ggml_type TYPE_A, int I_TILE, int J_TILE, int OUT_MODE = 0>
static void dispatch_moe_k64(
        cudaStream_t stream,
        const char * src0_data,
        const half * src1_f16,
        const int32_t * ids_src1,
        const int32_t * ids_dst,
        const ggml_cuda_mm_id_tile_spec * tile_spec,
        const float * x_scale,
        void * dst_data,
        const float * router_w,
        const int n_expert_used,
        const int64_t ne00,
        const int64_t ne01,
        const int64_t nb01,
        const int64_t nb02,
        const int64_t s11,
        const int64_t s_dst,
        const int ntj,
        const bool b_aligned,
        const paoai_situ_params situ_p = {}) {
    const int nti = (OUT_MODE == 3)
        ? int(((ne01 >> 1) + (I_TILE / 2) - 1) / (I_TILE / 2))
        : int((ne01 + I_TILE - 1) / I_TILE);
    const dim3 grid(nti, ntj, 1);
    const dim3 block(WARP_SIZE, MOE_K64_NTHREADS / WARP_SIZE, 1);
    static const float v5_bug_mul = []() {
        const char * v = std::getenv("PAOAI_T218_MOE_V5_BUG");
        return (v && std::atoi(v) != 0) ? 0.5f : 1.0f;
    }();
    const bool check_i = (OUT_MODE == 3) ? (((ne01 >> 1) & 63) != 0) : ((ne01 & 127) != 0);
    if constexpr (I_TILE == 128 && J_TILE == 256) {
        if (b_aligned && !check_i) {
            mul_mat_moe_f16_wmma_k64_v5<TYPE_A, 256, true, OUT_MODE, false><<<grid, block, 0, stream>>>(
                src0_data, src1_f16, ids_src1, ids_dst, tile_spec, x_scale, dst_data, router_w, n_expert_used,
                ne00, ne01, nb01, nb02, s11, s_dst, situ_p, v5_bug_mul);
        } else if (b_aligned) {
            mul_mat_moe_f16_wmma_k64_v5<TYPE_A, 256, true, OUT_MODE, true><<<grid, block, 0, stream>>>(
                src0_data, src1_f16, ids_src1, ids_dst, tile_spec, x_scale, dst_data, router_w, n_expert_used,
                ne00, ne01, nb01, nb02, s11, s_dst, situ_p, v5_bug_mul);
        } else {
            mul_mat_moe_f16_wmma_k64_v5<TYPE_A, 256, false, OUT_MODE, true><<<grid, block, 0, stream>>>(
                src0_data, src1_f16, ids_src1, ids_dst, tile_spec, x_scale, dst_data, router_w, n_expert_used,
                ne00, ne01, nb01, nb02, s11, s_dst, situ_p, v5_bug_mul);
        }
        return;
    } else {
        if constexpr (I_TILE == 128 && J_TILE == 128) {
            if (moe_v5_mode() > 0) {
                if (b_aligned && !check_i) {
                    mul_mat_moe_f16_wmma_k64_v5<TYPE_A, 128, true, OUT_MODE, false><<<grid, block, 0, stream>>>(
                        src0_data, src1_f16, ids_src1, ids_dst, tile_spec, x_scale, dst_data, router_w, n_expert_used,
                        ne00, ne01, nb01, nb02, s11, s_dst, situ_p, v5_bug_mul);
                } else if (b_aligned) {
                    mul_mat_moe_f16_wmma_k64_v5<TYPE_A, 128, true, OUT_MODE, true><<<grid, block, 0, stream>>>(
                        src0_data, src1_f16, ids_src1, ids_dst, tile_spec, x_scale, dst_data, router_w, n_expert_used,
                        ne00, ne01, nb01, nb02, s11, s_dst, situ_p, v5_bug_mul);
                } else {
                    mul_mat_moe_f16_wmma_k64_v5<TYPE_A, 128, false, OUT_MODE, true><<<grid, block, 0, stream>>>(
                        src0_data, src1_f16, ids_src1, ids_dst, tile_spec, x_scale, dst_data, router_w, n_expert_used,
                        ne00, ne01, nb01, nb02, s11, s_dst, situ_p, v5_bug_mul);
                }
                return;
            }
        }
        static const int v4_mode = []() {
            const char * v = std::getenv("PAOAI_T218_MOE_V4");
            return v ? std::atoi(v) : 1;
        }();
        if (v4_mode > 0) {
            if (b_aligned) {
                mul_mat_moe_f16_wmma_k64_v4<TYPE_A, I_TILE, J_TILE, true, OUT_MODE><<<grid, block, 0, stream>>>(
                    src0_data, src1_f16, ids_src1, ids_dst, tile_spec, x_scale, dst_data, router_w, n_expert_used,
                    ne00, ne01, nb01, nb02, s11, s_dst, situ_p);
            } else {
                mul_mat_moe_f16_wmma_k64_v4<TYPE_A, I_TILE, J_TILE, false, OUT_MODE><<<grid, block, 0, stream>>>(
                    src0_data, src1_f16, ids_src1, ids_dst, tile_spec, x_scale, dst_data, router_w, n_expert_used,
                    ne00, ne01, nb01, nb02, s11, s_dst, situ_p);
            }
            return;
        }
        if (b_aligned) {
            mul_mat_moe_f16_wmma_k64<TYPE_A, I_TILE, J_TILE, true, OUT_MODE><<<grid, block, 0, stream>>>(
                src0_data, src1_f16, ids_src1, ids_dst, tile_spec, x_scale, dst_data, router_w, n_expert_used,
                ne00, ne01, nb01, nb02, s11, s_dst, situ_p);
        } else {
            mul_mat_moe_f16_wmma_k64<TYPE_A, I_TILE, J_TILE, false, OUT_MODE><<<grid, block, 0, stream>>>(
                src0_data, src1_f16, ids_src1, ids_dst, tile_spec, x_scale, dst_data, router_w, n_expert_used,
                ne00, ne01, nb01, nb02, s11, s_dst, situ_p);
        }
    }
}

template <ggml_type TYPE_A, int I_TILE, int J_TILE>
static void launch_moe_f16_v3(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion,
        const bool use_k32_q8,
        const half * src1_f16_pre = nullptr,
        half * dst_f16_out = nullptr,
        float * dst_reduced_out = nullptr,
        const float * router_w = nullptr) {
    cudaStream_t stream = ctx.stream();

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows   = ne12 * n_expert_used;

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + J_TILE - 1);

    const int ntj = int((ne_get_rows + J_TILE - 1) / J_TILE + ne02);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    const int si1  = int(ids->nb[1] / ggml_type_size(ids->type));
    const int sis1 = int(src1->nb[2] / src1->nb[1]);

    static const int no_seam = []() {
        const char * v = std::getenv("PAOAI_NVFP4_WMMA_NO_SEAM");
        return v ? std::atoi(v) : 1;
    }();
    if (no_seam > 0 && ne02 <= 256) {
        nvfp4_wmma_prep_tiles_kernel<<<1, 256, 0, stream>>>(
            (const int32_t *) ids->data,
            ids_src1.get(), ids_dst.get(), tile_spec.get(),
            int(ne02), int(ne12), int(n_expert_used), int(ne11), J_TILE,
            si1, sis1, ntj);
    } else {
        ggml_cuda_launch_mm_ids_helper(
            (const int32_t *) ids->data,
            ids_src1.get(), ids_dst.get(), tile_spec.get(),
            int(ne02), int(ne12), int(n_expert_used), int(ne11), J_TILE,
            si1, sis1, /*write_inverse =*/ false, stream);
    }
    CUDA_CHECK(cudaGetLastError());

    ggml_cuda_pool_alloc<half> src1_f16_pool(ctx.pool());
    const half * src1_f16_ptr = src1_f16_pre;
    if (src1_f16_ptr == nullptr) {
        const int64_t n_elem = ggml_nelements(src1);
        bool cache_hit = false;
        half * cached_ptr = ggml_is_contiguously_allocated(src1) ?
            ctx.f16_src1_cache_lookup_or_reserve(src1, n_elem, cache_hit) : nullptr;
        half * dst_f16_buf = cached_ptr ? cached_ptr : src1_f16_pool.alloc(n_elem);
        if (!cache_hit) {
            to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(GGML_TYPE_F32);
            GGML_ASSERT(to_fp16 != nullptr);
            to_fp16(src1->data, dst_f16_buf, n_elem, stream);
            CUDA_CHECK(cudaGetLastError());
        }
        src1_f16_ptr = dst_f16_buf;
    }

    const float * x_scale = (fusion && fusion->x_scale) ? (const float *) fusion->x_scale->data : nullptr;
    const int64_t s11   = ne00;
    const int64_t s_dst = dst->nb[1] / sizeof(float);
    const bool b_aligned = ((reinterpret_cast<uintptr_t>(src1_f16_ptr) | (s11 * sizeof(half))) & 15u) == 0u;

    if constexpr (TYPE_A == GGML_TYPE_Q8_0 && I_TILE == 128 && J_TILE <= 128) {
        if (use_k32_q8) {
            const int nti = int((ne01 + MOE_K32_I_TILE - 1) / MOE_K32_I_TILE);
            const dim3 grid(nti, ntj, 1);
            const dim3 block(WARP_SIZE, MOE_K32_NTHREADS / WARP_SIZE, 1);
            if (b_aligned) {
                mul_mat_q8_f16_wmma_k32<J_TILE, true><<<grid, block, 0, stream>>>(
                    (const char *) src0->data, src1_f16_ptr, ids_src1.get(), ids_dst.get(), tile_spec.get(),
                    (float *) dst->data, ne00, ne01, src0->nb[1], src0->nb[2], s11, s_dst);
            } else {
                mul_mat_q8_f16_wmma_k32<J_TILE, false><<<grid, block, 0, stream>>>(
                    (const char *) src0->data, src1_f16_ptr, ids_src1.get(), ids_dst.get(), tile_spec.get(),
                    (float *) dst->data, ne00, ne01, src0->nb[1], src0->nb[2], s11, s_dst);
            }
            return;
        }
    }

    if (dst_reduced_out != nullptr && router_w != nullptr) {
        dispatch_moe_k64<TYPE_A, I_TILE, J_TILE, 2>(
            stream, (const char *) src0->data, src1_f16_ptr,
            ids_src1.get(), ids_dst.get(), tile_spec.get(),
            x_scale, (void *) dst_reduced_out, router_w, int(n_expert_used),
            ne00, ne01, src0->nb[1], src0->nb[2], s11, ne01, ntj, b_aligned);
    } else if (dst_f16_out != nullptr) {
        dispatch_moe_k64<TYPE_A, I_TILE, J_TILE, 1>(
            stream, (const char *) src0->data, src1_f16_ptr,
            ids_src1.get(), ids_dst.get(), tile_spec.get(),
            x_scale, (void *) dst_f16_out, nullptr, int(n_expert_used),
            ne00, ne01, src0->nb[1], src0->nb[2], s11, ne01, ntj, b_aligned);
    } else {
        dispatch_moe_k64<TYPE_A, I_TILE, J_TILE, 0>(
            stream, (const char *) src0->data, src1_f16_ptr,
            ids_src1.get(), ids_dst.get(), tile_spec.get(),
            x_scale, (void *) dst->data, nullptr, int(n_expert_used),
            ne00, ne01, src0->nb[1], src0->nb[2], s11, s_dst, ntj, b_aligned);
    }
}

} // namespace

bool ggml_cuda_should_use_nvfp4_wmma_moe(
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        const ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion,
        int cc) {
    static const int enabled = []() {
        const char * v = std::getenv("PAOAI_NVFP4_WMMA");
        return v ? std::atoi(v) : 1;
    }();
    static const int min_m = []() {
        const char * v = std::getenv("PAOAI_NVFP4_WMMA_MIN_M");
        return v ? std::atoi(v) : 8;
    }();

    if (enabled <= 0 || !GGML_CUDA_CC_IS_RDNA3(cc)) {
        return false;
    }
    if (!ids || src0->type != GGML_TYPE_NVFP4 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) {
        return false;
    }
    if (src0->ne[3] != 1 || src1->ne[3] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (src0->ne[0] % QK_NVFP4 != 0) {
        return false;
    }
    if (src0->nb[0] != sizeof(block_nvfp4) ||
        src1->nb[0] != ggml_type_size(src1->type) ||
        dst->nb[0] != sizeof(float) ||
        ids->nb[0] != ggml_type_size(ids->type)) {
        return false;
    }
    if (src0->nb[1] % sizeof(block_nvfp4) != 0 || src1->nb[2] % src1->nb[1] != 0) {
        return false;
    }
    const int64_t n_expert_used = ids->ne[0];
    if (dst->nb[2] != n_expert_used * dst->nb[1]) {
        return false;
    }
    if (fusion && (fusion->gate || fusion->x_bias || fusion->gate_bias || fusion->gate_scale || fusion->shared_up || fusion->shared_gate || fusion->shared_dst)) {
        return false;
    }
    const int64_t ncols_opt = (src1->ne[2] * n_expert_used + src0->ne[2] - 1) / src0->ne[2];
    if (ncols_opt < min_m) {
        return false;
    }
    return true;
}

void ggml_cuda_mul_mat_nvfp4_wmma_moe(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion,
        const half * src1_f16_pre,
        half * dst_f16_out,
        float * dst_reduced_out,
        const float * router_w) {
    static const int j_override = []() {
        const char * v = std::getenv("PAOAI_NVFP4_WMMA_J");
        return v ? std::atoi(v) : 0;
    }();
    static const int v2_mode = []() {
        const char * v = std::getenv("PAOAI_T218_WMMA_V2");
        return v ? std::atoi(v) : 1;
    }();
    const int64_t n_expert_used = ids->ne[0];
    const int64_t ncols_opt = (src1->ne[2] * n_expert_used + src0->ne[2] - 1) / src0->ne[2];

    const int j_tile = moe_select_j_tile(j_override, ncols_opt);

    if ((v2_mode == 1 || v2_mode == 2 || src1_f16_pre != nullptr) && src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1)) {
        const bool i64 = (v2_mode == 2) && (j_tile >= 64);
        if (j_tile == 32) {
            launch_moe_f16_v3<GGML_TYPE_NVFP4, 128, 32>(ctx, src0, src1, ids, dst, fusion, false, src1_f16_pre, dst_f16_out, dst_reduced_out, router_w);
        } else if (j_tile == 256) {
            launch_moe_f16_v3<GGML_TYPE_NVFP4, 128, 256>(ctx, src0, src1, ids, dst, fusion, false, src1_f16_pre, dst_f16_out, dst_reduced_out, router_w);
        } else if (j_tile == 128) {
            if (i64) launch_moe_f16_v3<GGML_TYPE_NVFP4,  64, 128>(ctx, src0, src1, ids, dst, fusion, false, src1_f16_pre, dst_f16_out, dst_reduced_out, router_w);
            else     launch_moe_f16_v3<GGML_TYPE_NVFP4, 128, 128>(ctx, src0, src1, ids, dst, fusion, false, src1_f16_pre, dst_f16_out, dst_reduced_out, router_w);
        } else {
            if (i64) launch_moe_f16_v3<GGML_TYPE_NVFP4,  64,  64>(ctx, src0, src1, ids, dst, fusion, false, src1_f16_pre, dst_f16_out, dst_reduced_out, router_w);
            else     launch_moe_f16_v3<GGML_TYPE_NVFP4, 128,  64>(ctx, src0, src1, ids, dst, fusion, false, src1_f16_pre, dst_f16_out, dst_reduced_out, router_w);
        }
        return;
    }
    GGML_ASSERT(src1_f16_pre == nullptr);

    if (j_tile == 32) {
        launch_nvfp4_wmma_moe<32>(ctx, src0, src1, ids, dst, fusion);
    } else if (j_tile >= 128) {
        launch_nvfp4_wmma_moe<128>(ctx, src0, src1, ids, dst, fusion);
    } else {
        launch_nvfp4_wmma_moe<64>(ctx, src0, src1, ids, dst, fusion);
    }
}

bool ggml_cuda_should_use_q8_wmma_moe(
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        const ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion,
        int cc) {
    static const int q8_mode = []() {
        const char * v = std::getenv("PAOAI_T218_Q8_WMMA_MOE");
        return v ? std::atoi(v) : 3;
    }();
    static const int min_m = []() {
        const char * v = std::getenv("PAOAI_NVFP4_WMMA_MIN_M");
        return v ? std::atoi(v) : 8;
    }();

    if (q8_mode < 1 || q8_mode > 3 || !GGML_CUDA_CC_IS_RDNA3(cc)) {
        return false;
    }
    if (!ids || src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (ggml_prec_get_acc(dst) == GGML_PREC_F32 || !ggml_is_contiguous(src1)) {
        return false;
    }
    if (src0->ne[3] != 1 || src1->ne[3] != 1 || dst->ne[3] != 1) {
        return false;
    }
    const int k_align = (q8_mode >= 2) ? MOE_K64_K_TILE : MOE_K32_K_TILE;
    if (src0->ne[0] % k_align != 0) {
        return false;
    }
    if (src0->nb[0] != sizeof(block_q8_0) ||
        src1->nb[0] != sizeof(float) ||
        dst->nb[0] != sizeof(float) ||
        ids->nb[0] != ggml_type_size(ids->type)) {
        return false;
    }
    if (src0->nb[1] % sizeof(block_q8_0) != 0 || src1->nb[2] % src1->nb[1] != 0) {
        return false;
    }
    const int64_t n_expert_used = ids->ne[0];
    if (dst->nb[2] != n_expert_used * dst->nb[1]) {
        return false;
    }
    if (fusion && (fusion->x_scale || fusion->gate || fusion->x_bias || fusion->gate_bias || fusion->gate_scale || fusion->shared_up || fusion->shared_gate || fusion->shared_dst)) {
        return false;
    }
    const int64_t ncols_opt = (src1->ne[2] * n_expert_used + src0->ne[2] - 1) / src0->ne[2];
    if (ncols_opt < min_m) {
        return false;
    }
    return true;
}

void ggml_cuda_mul_mat_q8_wmma_moe(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion,
        const half * src1_f16_pre,
        half * dst_f16_out,
        float * dst_reduced_out,
        const float * router_w) {
    static const int j_override = []() {
        const char * v = std::getenv("PAOAI_NVFP4_WMMA_J");
        return v ? std::atoi(v) : 0;
    }();
    static const int q8_mode = []() {
        const char * v = std::getenv("PAOAI_T218_Q8_WMMA_MOE");
        return v ? std::atoi(v) : 3;
    }();
    const int64_t n_expert_used = ids->ne[0];
    const int64_t ncols_opt = (src1->ne[2] * n_expert_used + src0->ne[2] - 1) / src0->ne[2];

    const int j_tile = moe_select_j_tile(j_override, ncols_opt);

    if (q8_mode == 1) {
        if (j_tile == 32) {
            launch_moe_f16_v3<GGML_TYPE_Q8_0, 128, 32>(ctx, src0, src1, ids, dst, fusion, true, src1_f16_pre, dst_f16_out, dst_reduced_out, router_w);
        } else if (j_tile >= 128) {
            launch_moe_f16_v3<GGML_TYPE_Q8_0, 128, 128>(ctx, src0, src1, ids, dst, fusion, true, src1_f16_pre, dst_f16_out, dst_reduced_out, router_w);
        } else {
            launch_moe_f16_v3<GGML_TYPE_Q8_0, 128, 64>(ctx, src0, src1, ids, dst, fusion, true, src1_f16_pre, dst_f16_out, dst_reduced_out, router_w);
        }
    } else {
        const bool i64 = (q8_mode == 2) && (j_tile >= 64);
        if (j_tile == 32) {
            launch_moe_f16_v3<GGML_TYPE_Q8_0, 128, 32>(ctx, src0, src1, ids, dst, fusion, false, src1_f16_pre, dst_f16_out, dst_reduced_out, router_w);
        } else if (j_tile == 256) {
            launch_moe_f16_v3<GGML_TYPE_Q8_0, 128, 256>(ctx, src0, src1, ids, dst, fusion, false, src1_f16_pre, dst_f16_out, dst_reduced_out, router_w);
        } else if (j_tile == 128) {
            if (i64) launch_moe_f16_v3<GGML_TYPE_Q8_0,  64, 128>(ctx, src0, src1, ids, dst, fusion, false, src1_f16_pre, dst_f16_out, dst_reduced_out, router_w);
            else     launch_moe_f16_v3<GGML_TYPE_Q8_0, 128, 128>(ctx, src0, src1, ids, dst, fusion, false, src1_f16_pre, dst_f16_out, dst_reduced_out, router_w);
        } else {
            if (i64) launch_moe_f16_v3<GGML_TYPE_Q8_0,  64,  64>(ctx, src0, src1, ids, dst, fusion, false, src1_f16_pre, dst_f16_out, dst_reduced_out, router_w);
            else     launch_moe_f16_v3<GGML_TYPE_Q8_0, 128,  64>(ctx, src0, src1, ids, dst, fusion, false, src1_f16_pre, dst_f16_out, dst_reduced_out, router_w);
        }
    }
}

namespace {

template <int I_TILE, int J_TILE>
static void launch_moe_gateup_situ_down_ij(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gu_src0,
        const ggml_tensor * gu_src1,
        const ggml_tensor * ids,
        ggml_tensor * gu_dst,
        const ggml_cuda_mm_fusion_args_host * gu_fusion,
        const bool gu_is_nvfp4,
        const paoai_situ_params & situ_p,
        const ggml_tensor * dn_src0,
        const ggml_tensor * dn_src1_shape,
        ggml_tensor * dn_dst,
        const ggml_cuda_mm_fusion_args_host * dn_fusion,
        const bool dn_is_nvfp4,
        half * dn_f16_out,
        float * dn_reduced_out,
        const float * router_w) {
    GGML_UNUSED_VARS(gu_dst, dn_src1_shape);
    cudaStream_t stream = ctx.stream();

    const int64_t gu_ne00       = gu_src0->ne[0];
    const int64_t gu_ne01       = gu_src0->ne[1];
    const int64_t n_ff          = gu_ne01 >> 1;
    const int64_t ne02          = gu_src0->ne[2];
    const int64_t ne11          = gu_src1->ne[1];
    const int64_t ne12          = gu_src1->ne[2];
    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows   = ne12 * n_expert_used;

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + J_TILE - 1);

    const int ntj = int((ne_get_rows + J_TILE - 1) / J_TILE + ne02);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    const int si1  = int(ids->nb[1] / ggml_type_size(ids->type));
    const int sis1 = int(gu_src1->nb[2] / gu_src1->nb[1]);

    static const int no_seam = []() {
        const char * v = std::getenv("PAOAI_NVFP4_WMMA_NO_SEAM");
        return v ? std::atoi(v) : 1;
    }();
    if (no_seam > 0 && ne02 <= 256) {
        nvfp4_wmma_prep_tiles_kernel<<<1, 256, 0, stream>>>(
            (const int32_t *) ids->data,
            ids_src1.get(), ids_dst.get(), tile_spec.get(),
            int(ne02), int(ne12), int(n_expert_used), int(ne11), J_TILE,
            si1, sis1, ntj);
    } else {
        ggml_cuda_launch_mm_ids_helper(
            (const int32_t *) ids->data,
            ids_src1.get(), ids_dst.get(), tile_spec.get(),
            int(ne02), int(ne12), int(n_expert_used), int(ne11), J_TILE,
            si1, sis1, /*write_inverse =*/ false, stream);
    }
    CUDA_CHECK(cudaGetLastError());

    ggml_cuda_pool_alloc<half> src1_f16_pool(ctx.pool());
    const int64_t n_elem = ggml_nelements(gu_src1);
    bool cache_hit = false;
    half * cached_ptr = ggml_is_contiguously_allocated(gu_src1) ?
        ctx.f16_src1_cache_lookup_or_reserve(gu_src1, n_elem, cache_hit) : nullptr;
    half * gu_src1_f16 = cached_ptr ? cached_ptr : src1_f16_pool.alloc(n_elem);
    if (!cache_hit) {
        to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(GGML_TYPE_F32);
        GGML_ASSERT(to_fp16 != nullptr);
        to_fp16(gu_src1->data, gu_src1_f16, n_elem, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    // Disjoint sorted F16 intermediate: [n_ff, ne_get_rows] in expert-sorted order
    ggml_cuda_pool_alloc<half> sorted_f16(ctx.pool(), ne_get_rows * n_ff);

    const paoai_situ_params sp = situ_p;

    const float * gu_x_scale = (gu_fusion && gu_fusion->x_scale) ? (const float *) gu_fusion->x_scale->data : nullptr;
    const bool gu_b_aligned  = ((reinterpret_cast<uintptr_t>(gu_src1_f16) | (gu_ne00 * sizeof(half))) & 15u) == 0u;

    if (gu_is_nvfp4) {
        dispatch_moe_k64<GGML_TYPE_NVFP4, I_TILE, J_TILE, 3>(
            stream, (const char *) gu_src0->data, gu_src1_f16,
            ids_src1.get(), nullptr, tile_spec.get(),
            gu_x_scale, (void *) sorted_f16.get(), nullptr, int(n_expert_used),
            gu_ne00, gu_ne01, gu_src0->nb[1], gu_src0->nb[2], gu_ne00, n_ff, ntj, gu_b_aligned, sp);
    } else {
        dispatch_moe_k64<GGML_TYPE_Q8_0, I_TILE, J_TILE, 3>(
            stream, (const char *) gu_src0->data, gu_src1_f16,
            ids_src1.get(), nullptr, tile_spec.get(),
            nullptr, (void *) sorted_f16.get(), nullptr, int(n_expert_used),
            gu_ne00, gu_ne01, gu_src0->nb[1], gu_src0->nb[2], gu_ne00, n_ff, ntj, gu_b_aligned, sp);
    }
    CUDA_CHECK(cudaGetLastError());

    const float * dn_x_scale = (dn_fusion && dn_fusion->x_scale) ? (const float *) dn_fusion->x_scale->data : nullptr;
    const int64_t dn_ne00    = dn_src0->ne[0];
    const int64_t dn_ne01    = dn_src0->ne[1];
    const int64_t dn_s_dst   = dn_dst->nb[1] / sizeof(float);
    const bool dn_b_aligned  = ((reinterpret_cast<uintptr_t>(sorted_f16.get()) | (dn_ne00 * sizeof(half))) & 15u) == 0u;

    if (dn_reduced_out != nullptr && router_w != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(dn_reduced_out, 0, size_t(dn_ne01) * size_t(ne12) * sizeof(float), stream));
    }

    auto run_dn = [&]<ggml_type DN_TYPE>() {
        if (dn_reduced_out != nullptr && router_w != nullptr) {
            dispatch_moe_k64<DN_TYPE, I_TILE, J_TILE, 2>(
                stream, (const char *) dn_src0->data, sorted_f16.get(),
                nullptr, ids_dst.get(), tile_spec.get(),
                dn_x_scale, (void *) dn_reduced_out, router_w, int(n_expert_used),
                dn_ne00, dn_ne01, dn_src0->nb[1], dn_src0->nb[2], dn_ne00, dn_ne01, ntj, dn_b_aligned);
        } else if (dn_f16_out != nullptr) {
            dispatch_moe_k64<DN_TYPE, I_TILE, J_TILE, 1>(
                stream, (const char *) dn_src0->data, sorted_f16.get(),
                nullptr, ids_dst.get(), tile_spec.get(),
                dn_x_scale, (void *) dn_f16_out, nullptr, int(n_expert_used),
                dn_ne00, dn_ne01, dn_src0->nb[1], dn_src0->nb[2], dn_ne00, dn_ne01, ntj, dn_b_aligned);
        } else {
            dispatch_moe_k64<DN_TYPE, I_TILE, J_TILE, 0>(
                stream, (const char *) dn_src0->data, sorted_f16.get(),
                nullptr, ids_dst.get(), tile_spec.get(),
                dn_x_scale, (void *) dn_dst->data, nullptr, int(n_expert_used),
                dn_ne00, dn_ne01, dn_src0->nb[1], dn_src0->nb[2], dn_ne00, dn_s_dst, ntj, dn_b_aligned);
        }
    };

    if (dn_is_nvfp4) {
        run_dn.template operator()<GGML_TYPE_NVFP4>();
    } else {
        run_dn.template operator()<GGML_TYPE_Q8_0>();
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void ggml_cuda_mul_mat_wmma_moe_gateup_situ_down(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gu_src0,
        const ggml_tensor * gu_src1,
        const ggml_tensor * ids,
        ggml_tensor * gu_dst,
        const ggml_cuda_mm_fusion_args_host * gu_fusion,
        const bool gu_is_nvfp4,
        const paoai_situ_params & situ_p,
        const ggml_tensor * dn_src0,
        const ggml_tensor * dn_src1_shape,
        ggml_tensor * dn_dst,
        const ggml_cuda_mm_fusion_args_host * dn_fusion,
        const bool dn_is_nvfp4,
        half * dn_f16_out,
        float * dn_reduced_out,
        const float * router_w) {
    static const int j_override = []() {
        const char * v = std::getenv("PAOAI_NVFP4_WMMA_J");
        return v ? std::atoi(v) : 0;
    }();
    static const int v2_mode = []() {
        const char * v = std::getenv("PAOAI_T218_WMMA_V2");
        return v ? std::atoi(v) : 1;
    }();
    const int64_t n_expert_used = ids->ne[0];
    const int64_t ncols_opt = (gu_src1->ne[2] * n_expert_used + gu_src0->ne[2] - 1) / gu_src0->ne[2];

    const int j_tile = moe_select_j_tile(j_override, ncols_opt);
    const bool i64 = (v2_mode == 2) && (j_tile >= 64);

    if (j_tile == 32) {
        launch_moe_gateup_situ_down_ij<128, 32>(ctx, gu_src0, gu_src1, ids, gu_dst, gu_fusion, gu_is_nvfp4, situ_p, dn_src0, dn_src1_shape, dn_dst, dn_fusion, dn_is_nvfp4, dn_f16_out, dn_reduced_out, router_w);
    } else if (j_tile == 256) {
        launch_moe_gateup_situ_down_ij<128, 256>(ctx, gu_src0, gu_src1, ids, gu_dst, gu_fusion, gu_is_nvfp4, situ_p, dn_src0, dn_src1_shape, dn_dst, dn_fusion, dn_is_nvfp4, dn_f16_out, dn_reduced_out, router_w);
    } else if (j_tile == 128) {
        if (i64) launch_moe_gateup_situ_down_ij< 64, 128>(ctx, gu_src0, gu_src1, ids, gu_dst, gu_fusion, gu_is_nvfp4, situ_p, dn_src0, dn_src1_shape, dn_dst, dn_fusion, dn_is_nvfp4, dn_f16_out, dn_reduced_out, router_w);
        else     launch_moe_gateup_situ_down_ij<128, 128>(ctx, gu_src0, gu_src1, ids, gu_dst, gu_fusion, gu_is_nvfp4, situ_p, dn_src0, dn_src1_shape, dn_dst, dn_fusion, dn_is_nvfp4, dn_f16_out, dn_reduced_out, router_w);
    } else {
        if (i64) launch_moe_gateup_situ_down_ij< 64,  64>(ctx, gu_src0, gu_src1, ids, gu_dst, gu_fusion, gu_is_nvfp4, situ_p, dn_src0, dn_src1_shape, dn_dst, dn_fusion, dn_is_nvfp4, dn_f16_out, dn_reduced_out, router_w);
        else     launch_moe_gateup_situ_down_ij<128,  64>(ctx, gu_src0, gu_src1, ids, gu_dst, gu_fusion, gu_is_nvfp4, situ_p, dn_src0, dn_src1_shape, dn_dst, dn_fusion, dn_is_nvfp4, dn_f16_out, dn_reduced_out, router_w);
    }
}

// =================================================================================================
// Turn L11.14 (R5): Direct-Q8_0 Dense Prefill WMMA GEMM (PAOAI_T218_Q8_DENSE_WMMA)
// - 128x128x64 WG=256 (XOR-swizzled 32,768 B LDS -> exact 2 WGs/CU = 16 waves/CU, SCR=0 B, VGPR=148)
// - 64x64x64 WG=128   (3 WGs/CU on attn_rel M=384, SCR=0 B)
// - 32x32x64 WG=64    (64 CTAs on attn_sink M=24 & k/v_conv M=32, SCR=0 B)
// - 8-lane coalesced X loading, branchless clamped CHECK_IJ, zero-spill SRC1_F32 fallback
// - Pairs with unary_gated_f32_dual_f16_vec4_kernel<op, SKIP_F32> (eliminates dead 25.17 MB F32
//   write on wo input so 12.58 MB F16 stays 100% MALL-hot)
// =================================================================================================

namespace {

typedef float    f32x4_t   __attribute__((ext_vector_type(4)));
typedef uint32_t u32x4_t   __attribute__((ext_vector_type(4)));
typedef float    float8_t  __attribute__((ext_vector_type(8)));
typedef _Float16 halfx16_t __attribute__((ext_vector_type(16)));

static __device__ __forceinline__ u32x4_t f32x4_pair_to_u32x4_f16(const f32x4_t a, const f32x4_t b) {
    const half2 h0 = __float22half2_rn(make_float2(a[0], a[1]));
    const half2 h1 = __float22half2_rn(make_float2(a[2], a[3]));
    const half2 h2 = __float22half2_rn(make_float2(b[0], b[1]));
    const half2 h3 = __float22half2_rn(make_float2(b[2], b[3]));
    return {
        *reinterpret_cast<const uint32_t *>(&h0),
        *reinterpret_cast<const uint32_t *>(&h1),
        *reinterpret_cast<const uint32_t *>(&h2),
        *reinterpret_cast<const uint32_t *>(&h3)
    };
}

static __device__ __forceinline__ void unpack_q8_sub16_lin(
        uint4 * __restrict__ s_W_u4, const int row, const int c0,
        const uint16_t d_bits, const u32x4_t q4) {
    const half dh_s = __ushort_as_half(d_bits);
    const half2 dh = __halves2half2(dh_s, dh_s);
#if defined(__HIP_DEVICE_COMPILE__)
    const half neg1152_s = __ushort_as_half(0xE480u);
    const half2 neg1152  = __halves2half2(neg1152_s, neg1152_s);
#endif
    uint32_t hpairs[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w = q4[i];
#if defined(__HIP_DEVICE_COMPILE__)
        const uint32_t u  = w ^ 0x80808080u;
        const uint32_t r0 = __builtin_amdgcn_perm(0x64646464u, u, 0x04010400u);
        const uint32_t r1 = __builtin_amdgcn_perm(0x64646464u, u, 0x04030402u);
        const half2 p0 = __hmul2(__hadd2(*reinterpret_cast<const half2 *>(&r0), neg1152), dh);
        const half2 p1 = __hmul2(__hadd2(*reinterpret_cast<const half2 *>(&r1), neg1152), dh);
#else
        const int8_t b0 = (int8_t) (w >>  0);
        const int8_t b1 = (int8_t) (w >>  8);
        const int8_t b2 = (int8_t) (w >> 16);
        const int8_t b3 = (int8_t) (w >> 24);
        const half2 p0 = __hmul2(__float22half2_rn(make_float2((float) b0, (float) b1)), dh);
        const half2 p1 = __hmul2(__float22half2_rn(make_float2((float) b2, (float) b3)), dh);
#endif
        hpairs[2 * i + 0] = *reinterpret_cast<const uint32_t *>(&p0);
        hpairs[2 * i + 1] = *reinterpret_cast<const uint32_t *>(&p1);
    }
    s_W_u4[row * MOE_V5_STRIDE_U4 + c0 + 0] = make_uint4(hpairs[0], hpairs[1], hpairs[2], hpairs[3]);
    s_W_u4[row * MOE_V5_STRIDE_U4 + c0 + 1] = make_uint4(hpairs[4], hpairs[5], hpairs[6], hpairs[7]);
}

static __device__ __forceinline__ void unpack_q8_sub16_swz(
        uint4 * __restrict__ s_W_u4, const int row, const int c0,
        const uint16_t d_bits, const u32x4_t q4) {
    const half dh_s = __ushort_as_half(d_bits);
    const half2 dh = __halves2half2(dh_s, dh_s);
#if defined(__HIP_DEVICE_COMPILE__)
    const half neg1152_s = __ushort_as_half(0xE480u);
    const half2 neg1152  = __halves2half2(neg1152_s, neg1152_s);
#endif
    uint32_t hpairs[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w = q4[i];
#if defined(__HIP_DEVICE_COMPILE__)
        const uint32_t u  = w ^ 0x80808080u;
        const uint32_t r0 = __builtin_amdgcn_perm(0x64646464u, u, 0x04010400u);
        const uint32_t r1 = __builtin_amdgcn_perm(0x64646464u, u, 0x04030402u);
        const half2 p0 = __hmul2(__hadd2(*reinterpret_cast<const half2 *>(&r0), neg1152), dh);
        const half2 p1 = __hmul2(__hadd2(*reinterpret_cast<const half2 *>(&r1), neg1152), dh);
#else
        const int8_t b0 = (int8_t) (w >>  0);
        const int8_t b1 = (int8_t) (w >>  8);
        const int8_t b2 = (int8_t) (w >> 16);
        const int8_t b3 = (int8_t) (w >> 24);
        const half2 p0 = __hmul2(__float22half2_rn(make_float2((float) b0, (float) b1)), dh);
        const half2 p1 = __hmul2(__float22half2_rn(make_float2((float) b2, (float) b3)), dh);
#endif
        hpairs[2 * i + 0] = *reinterpret_cast<const uint32_t *>(&p0);
        hpairs[2 * i + 1] = *reinterpret_cast<const uint32_t *>(&p1);
    }
    const int swz = row & 7;
    s_W_u4[row * 8 + ((c0 + 0) ^ swz)] = make_uint4(hpairs[0], hpairs[1], hpairs[2], hpairs[3]);
    s_W_u4[row * 8 + ((c0 + 1) ^ swz)] = make_uint4(hpairs[4], hpairs[5], hpairs[6], hpairs[7]);
}

template <int I_TILE, int J_TILE, int NTHREADS, int MIN_BLOCKS, bool SRC1_F32, bool CHECK_IJ>
__launch_bounds__(NTHREADS, MIN_BLOCKS)
static __global__ void mul_mat_q8_dense_k64_small(
        const char * __restrict__ src0_base,
        const void * __restrict__ src1_base,
        float * __restrict__ dst_base,
        const int ne00,
        const int ne01,
        const int ne11,
        const size_t nb01,
        const int s11,
        const int s_dst,
        const int n_tiles_m,
        const int n_tiles_n,
        const int swizzle_m) {
#if defined(RDNA3) && defined(__HIP_DEVICE_COMPILE__)
    static_assert(I_TILE * 2 == NTHREADS, "W loader expects 1 Q8_0 block per thread");
    constexpr int NWAVES   = NTHREADS / 32;
    constexpr int M_WAVES  = 2;
    constexpr int N_WAVES  = NWAVES / M_WAVES;
    constexpr int C_TILES  = (I_TILE / M_WAVES) / 16;
    constexpr int T_TILES  = (J_TILE / N_WAVES) / 16;
    constexpr int T_STRIDE = N_WAVES * 16;
    constexpr int X_COLS_PER_PASS = NTHREADS / 8;
    constexpr int X_PASSES        = J_TILE / X_COLS_PER_PASS;
    static_assert(X_PASSES == 4, "small tiles use X_PASSES=4");

    int bm, bn;
    if (swizzle_m > 0) {
        const int bid = blockIdx.x;
        const int group_blocks = swizzle_m * n_tiles_n;
        const int gid = bid / group_blocks;
        const int m0  = gid * swizzle_m;
        const int gm  = min(swizzle_m, n_tiles_m - m0);
        const int rem = bid - gid * group_blocks;
        bm = m0 + (rem % gm);
        bn = rem / gm;
    } else {
        bm = blockIdx.x;
        bn = blockIdx.y;
    }

    const int i0 = bm * I_TILE;
    const int j0 = bn * J_TILE;
    const int tid  = threadIdx.x;
    const int w    = tid >> 5;
    const int lane = tid & 31;
    const int ln   = lane & 15;
    const int hi   = lane >> 4;
    const int cg   = w & 1;
    const int wq   = w >> 1;

    __shared__ uint4 s_W_u4[I_TILE * MOE_V5_STRIDE_U4];
    __shared__ uint4 s_X_u4[J_TILE * MOE_V5_STRIDE_U4];

    const int a_row = tid >> 1;
    const int a_sub = tid & 1;
    const int a_c0  = a_sub * 4;
    const int g_row = CHECK_IJ ? min(i0 + a_row, ne01 - 1) : (i0 + a_row);
    const char * a_row_ptr = src0_base + (size_t) g_row * nb01;

    const int x_u4   = tid & 7;
    const int x_col0 = tid >> 3;
    const size_t x_elem_stride_bytes = (size_t) s11 * (SRC1_F32 ? sizeof(float) : sizeof(half));
    const size_t x_col_stride_bytes  = (size_t) X_COLS_PER_PASS * x_elem_stride_bytes;
    const char * x_base_ptr = nullptr;
    if constexpr (!CHECK_IJ) {
        x_base_ptr = reinterpret_cast<const char *>(src1_base)
            + (size_t) (j0 + x_col0) * x_elem_stride_bytes
            + (size_t) x_u4 * (SRC1_F32 ? 32u : 16u);
    }

    float8_t facc[T_TILES][C_TILES];
#pragma unroll
    for (int t = 0; t < T_TILES; ++t) {
#pragma unroll
        for (int c = 0; c < C_TILES; ++c) {
            facc[t][c] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    uint32_t raw_d = 0u;
    u32x4_t raw_q0 = {0u, 0u, 0u, 0u}, raw_q1 = {0u, 0u, 0u, 0u};
    u32x4_t xa0 = {0u, 0u, 0u, 0u}, xa1 = {0u, 0u, 0u, 0u};
    u32x4_t xa2 = {0u, 0u, 0u, 0u}, xa3 = {0u, 0u, 0u, 0u};

    auto gload = [&](const int kt) {
        const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(a_row_ptr) + kt * 2 + a_sub;
        uint16_t d16 = 0u;
        std::memcpy(&d16, &blk->d, 2);
        raw_d = d16;
        uint32_t tmp[8];
        std::memcpy(tmp, blk->qs, 32);
        raw_q0 = {tmp[0], tmp[1], tmp[2], tmp[3]};
        raw_q1 = {tmp[4], tmp[5], tmp[6], tmp[7]};

        if constexpr (!SRC1_F32) {
            if constexpr (!CHECK_IJ) {
                const char * xp = x_base_ptr + (size_t) kt * 128u;
                xa0 = *reinterpret_cast<const u32x4_t *>(xp + 0 * x_col_stride_bytes);
                xa1 = *reinterpret_cast<const u32x4_t *>(xp + 1 * x_col_stride_bytes);
                xa2 = *reinterpret_cast<const u32x4_t *>(xp + 2 * x_col_stride_bytes);
                xa3 = *reinterpret_cast<const u32x4_t *>(xp + 3 * x_col_stride_bytes);
            } else {
                const half * xh = reinterpret_cast<const half *>(src1_base) + (size_t) kt * 64u + (size_t) x_u4 * 8u;
                auto ld_c = [&](const int p) -> u32x4_t {
                    const int c = min(j0 + x_col0 + p * X_COLS_PER_PASS, ne11 - 1);
                    return *reinterpret_cast<const u32x4_t *>(xh + (size_t) c * (size_t) s11);
                };
                xa0 = ld_c(0); xa1 = ld_c(1); xa2 = ld_c(2); xa3 = ld_c(3);
            }
        } else {
            auto ld_f = [&](const int p) -> u32x4_t {
                const f32x4_t * fp;
                if constexpr (!CHECK_IJ) {
                    fp = reinterpret_cast<const f32x4_t *>(x_base_ptr + (size_t) kt * 256u + p * x_col_stride_bytes);
                } else {
                    const int c = min(j0 + x_col0 + p * X_COLS_PER_PASS, ne11 - 1);
                    fp = reinterpret_cast<const f32x4_t *>(
                        reinterpret_cast<const float *>(src1_base) + (size_t) c * (size_t) s11 + (size_t) kt * 64u + (size_t) x_u4 * 8u);
                }
                return f32x4_pair_to_u32x4_f16(fp[0], fp[1]);
            };
            xa0 = ld_f(0); xa1 = ld_f(1); xa2 = ld_f(2); xa3 = ld_f(3);
        }
    };

    auto sstore = [&]() {
        unpack_q8_sub16_lin(s_W_u4, a_row, a_c0 + 0, uint16_t(raw_d), raw_q0);
        unpack_q8_sub16_lin(s_W_u4, a_row, a_c0 + 2, uint16_t(raw_d), raw_q1);
        u32x4_t * xd = reinterpret_cast<u32x4_t *>(s_X_u4 + x_col0 * MOE_V5_STRIDE_U4 + x_u4);
        constexpr int S_COL = X_COLS_PER_PASS * MOE_V5_STRIDE_U4;
        xd[0 * S_COL] = xa0; xd[1 * S_COL] = xa1; xd[2 * S_COL] = xa2; xd[3 * S_COL] = xa3;
    };

    const int n_ktiles = ne00 / 64;
    if (n_ktiles <= 0) return;

    gload(0);
    sstore();
    moe_lds_barrier();

    const uint4 * W_stage_u4 = s_W_u4 + (cg * (C_TILES * 16) + ln) * MOE_V5_STRIDE_U4;
    const uint4 * X_stage_u4 = s_X_u4 + (wq * 16 + ln) * MOE_V5_STRIDE_U4;

    auto step = [&]() {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int c_kk = ks * 2;
            union { uint4 u4[2]; halfx16_t hf; } ub[C_TILES];
#pragma unroll
            for (int c = 0; c < C_TILES; ++c) {
                ub[c].u4[0] = W_stage_u4[c * (16 * MOE_V5_STRIDE_U4) + c_kk + 0];
                ub[c].u4[1] = W_stage_u4[c * (16 * MOE_V5_STRIDE_U4) + c_kk + 1];
            }
#pragma unroll
            for (int t = 0; t < T_TILES; ++t) {
                union { uint4 u4[2]; halfx16_t hf; } ua;
                ua.u4[0] = X_stage_u4[t * (T_STRIDE * MOE_V5_STRIDE_U4) + c_kk + 0];
                ua.u4[1] = X_stage_u4[t * (T_STRIDE * MOE_V5_STRIDE_U4) + c_kk + 1];
#pragma unroll
                for (int c = 0; c < C_TILES; ++c) {
                    facc[t][c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ua.hf, ub[c].hf, facc[t][c]);
                }
            }
        }
    };

    for (int kt = 0; kt < n_ktiles; ++kt) {
        if (kt + 1 < n_ktiles) { gload(kt + 1); }
        step();
        moe_lds_barrier();
        if (kt + 1 < n_ktiles) {
            __builtin_amdgcn_s_setprio(3);
            sstore();
            moe_lds_barrier();
            __builtin_amdgcn_s_setprio(0);
        }
    }

    const int i_base = i0 + cg * (C_TILES * 16) + ln;
#pragma unroll
    for (int t = 0; t < T_TILES; ++t) {
        const int j_base = j0 + wq * 16 + t * T_STRIDE + hi;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int j = j_base + 2 * l;
            if (!CHECK_IJ || j < ne11) {
                float * dst_col = dst_base + (size_t) j * (size_t) s_dst;
#pragma unroll
                for (int c = 0; c < C_TILES; ++c) {
                    const int i = i_base + c * 16;
                    if (!CHECK_IJ || i < ne01) {
                        dst_col[i] = facc[t][c][l];
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(src0_base, src1_base, dst_base, ne00, ne01, ne11, nb01, s11, s_dst, n_tiles_m, n_tiles_n, swizzle_m);
    NO_DEVICE_CODE;
#endif
}

// Primary 128x128x64 WG=256 XOR-swizzled 32,768 B LDS -> EXACT 2 WGs/CU = 16 waves/CU, SCR=0 B, VGPR=148!
template <bool SRC1_F32, bool CHECK_IJ>
__launch_bounds__(256, 2)
static __global__ void mul_mat_q8_dense_k64_128x128_swz(
        const char * __restrict__ src0_base,
        const void * __restrict__ src1_base,
        float * __restrict__ dst_base,
        const int ne00,
        const int ne01,
        const int ne11,
        const size_t nb01,
        const int s11,
        const int s_dst,
        const int n_tiles_m,
        const int n_tiles_n,
        const int swizzle_m) {
#if defined(RDNA3) && defined(__HIP_DEVICE_COMPILE__)
    constexpr int I_TILE = 128;
    constexpr int J_TILE = 128;
    constexpr int C_TILES  = 2;
    constexpr int T_TILES  = 4;
    constexpr int T_STRIDE = 32;
    constexpr int X_COLS_PER_PASS = 32;

    int bm, bn;
    if (swizzle_m > 0) {
        const int bid = blockIdx.x;
        const int group_blocks = swizzle_m * n_tiles_n;
        const int gid = bid / group_blocks;
        const int m0  = gid * swizzle_m;
        const int gm  = min(swizzle_m, n_tiles_m - m0);
        const int rem = bid - gid * group_blocks;
        bm = m0 + (rem % gm);
        bn = rem / gm;
    } else {
        bm = blockIdx.x;
        bn = blockIdx.y;
    }

    const int i0 = bm * I_TILE;
    const int j0 = bn * J_TILE;
    const int tid  = threadIdx.x;
    const int w    = tid >> 5;
    const int lane = tid & 31;
    const int ln   = lane & 15;
    const int hi   = lane >> 4;
    const int cg   = w & 3;
    const int wq   = w >> 2;

    __shared__ uint4 s_W_u4[128 * 8];
    __shared__ uint4 s_X_u4[128 * 8];

    const int a_row = tid >> 1;
    const int a_sub = tid & 1;
    const int a_c0  = a_sub * 4;
    const int g_row = CHECK_IJ ? min(i0 + a_row, ne01 - 1) : (i0 + a_row);
    const char * a_row_ptr = src0_base + (size_t) g_row * nb01;

    const int x_u4   = tid & 7;
    const int x_col0 = tid >> 3;
    const int x_swz  = x_u4 ^ (x_col0 & 7);
    const size_t x_elem_stride_bytes = (size_t) s11 * (SRC1_F32 ? sizeof(float) : sizeof(half));
    const size_t x_col_stride_bytes  = (size_t) X_COLS_PER_PASS * x_elem_stride_bytes;
    const char * x_base_ptr = nullptr;
    if constexpr (!CHECK_IJ) {
        x_base_ptr = reinterpret_cast<const char *>(src1_base)
            + (size_t) (j0 + x_col0) * x_elem_stride_bytes
            + (size_t) x_u4 * (SRC1_F32 ? 32u : 16u);
    }

    float8_t facc[T_TILES][C_TILES];
#pragma unroll
    for (int t = 0; t < T_TILES; ++t) {
#pragma unroll
        for (int c = 0; c < C_TILES; ++c) {
            facc[t][c] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    uint32_t raw_d = 0u;
    u32x4_t raw_q0 = {0u, 0u, 0u, 0u}, raw_q1 = {0u, 0u, 0u, 0u};
    u32x4_t xa0 = {0u, 0u, 0u, 0u}, xa1 = {0u, 0u, 0u, 0u};
    u32x4_t xa2 = {0u, 0u, 0u, 0u}, xa3 = {0u, 0u, 0u, 0u};

    auto gload = [&](const int kt) {
        const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(a_row_ptr) + kt * 2 + a_sub;
        uint16_t d16 = 0u;
        std::memcpy(&d16, &blk->d, 2);
        raw_d = d16;
        uint32_t tmp[8];
        std::memcpy(tmp, blk->qs, 32);
        raw_q0 = {tmp[0], tmp[1], tmp[2], tmp[3]};
        raw_q1 = {tmp[4], tmp[5], tmp[6], tmp[7]};

        if constexpr (!SRC1_F32) {
            if constexpr (!CHECK_IJ) {
                const char * xp = x_base_ptr + (size_t) kt * 128u;
                xa0 = *reinterpret_cast<const u32x4_t *>(xp + 0 * x_col_stride_bytes);
                xa1 = *reinterpret_cast<const u32x4_t *>(xp + 1 * x_col_stride_bytes);
                xa2 = *reinterpret_cast<const u32x4_t *>(xp + 2 * x_col_stride_bytes);
                xa3 = *reinterpret_cast<const u32x4_t *>(xp + 3 * x_col_stride_bytes);
            } else {
                const half * xh = reinterpret_cast<const half *>(src1_base) + (size_t) kt * 64u + (size_t) x_u4 * 8u;
                auto ld_c = [&](const int p) -> u32x4_t {
                    const int c = min(j0 + x_col0 + p * X_COLS_PER_PASS, ne11 - 1);
                    return *reinterpret_cast<const u32x4_t *>(xh + (size_t) c * (size_t) s11);
                };
                xa0 = ld_c(0); xa1 = ld_c(1); xa2 = ld_c(2); xa3 = ld_c(3);
            }
        } else {
            auto ld_f = [&](const int p) -> u32x4_t {
                const f32x4_t * fp;
                if constexpr (!CHECK_IJ) {
                    fp = reinterpret_cast<const f32x4_t *>(x_base_ptr + (size_t) kt * 256u + p * x_col_stride_bytes);
                } else {
                    const int c = min(j0 + x_col0 + p * X_COLS_PER_PASS, ne11 - 1);
                    fp = reinterpret_cast<const f32x4_t *>(
                        reinterpret_cast<const float *>(src1_base) + (size_t) c * (size_t) s11 + (size_t) kt * 64u + (size_t) x_u4 * 8u);
                }
                return f32x4_pair_to_u32x4_f16(fp[0], fp[1]);
            };
            xa0 = ld_f(0); xa1 = ld_f(1); xa2 = ld_f(2); xa3 = ld_f(3);
        }
    };

    auto sstore = [&]() {
        unpack_q8_sub16_swz(s_W_u4, a_row, a_c0 + 0, uint16_t(raw_d), raw_q0);
        unpack_q8_sub16_swz(s_W_u4, a_row, a_c0 + 2, uint16_t(raw_d), raw_q1);
        u32x4_t * xd = reinterpret_cast<u32x4_t *>(s_X_u4 + x_col0 * 8 + x_swz);
        constexpr int S_COL = X_COLS_PER_PASS * 8;
        xd[0 * S_COL] = xa0; xd[1 * S_COL] = xa1; xd[2 * S_COL] = xa2; xd[3 * S_COL] = xa3;
    };

    const int n_ktiles = ne00 / 64;
    if (n_ktiles <= 0) return;

    gload(0);
    sstore();
    moe_lds_barrier();

    const int ln_swz = ln & 7;
    const uint4 * W_base_u4 = s_W_u4 + (cg * (C_TILES * 16) + ln) * 8;
    const uint4 * X_base_u4 = s_X_u4 + (wq * 16 + ln) * 8;

    auto step = [&]() {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int c0_swz = (ks * 2 + 0) ^ ln_swz;
            const int c1_swz = (ks * 2 + 1) ^ ln_swz;
            union { uint4 u4[2]; halfx16_t hf; } ub[C_TILES];
#pragma unroll
            for (int c = 0; c < C_TILES; ++c) {
                ub[c].u4[0] = W_base_u4[c * (16 * 8) + c0_swz];
                ub[c].u4[1] = W_base_u4[c * (16 * 8) + c1_swz];
            }
#pragma unroll
            for (int t = 0; t < T_TILES; ++t) {
                union { uint4 u4[2]; halfx16_t hf; } ua;
                ua.u4[0] = X_base_u4[t * (T_STRIDE * 8) + c0_swz];
                ua.u4[1] = X_base_u4[t * (T_STRIDE * 8) + c1_swz];
#pragma unroll
                for (int c = 0; c < C_TILES; ++c) {
                    facc[t][c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ua.hf, ub[c].hf, facc[t][c]);
                }
            }
        }
    };

    for (int kt = 0; kt < n_ktiles; ++kt) {
        if (kt + 1 < n_ktiles) { gload(kt + 1); }
        step();
        moe_lds_barrier();
        if (kt + 1 < n_ktiles) {
            __builtin_amdgcn_s_setprio(3);
            sstore();
            moe_lds_barrier();
            __builtin_amdgcn_s_setprio(0);
        }
    }

    const int i_base = i0 + cg * (C_TILES * 16) + ln;
#pragma unroll
    for (int t = 0; t < T_TILES; ++t) {
        const int j_base = j0 + wq * 16 + t * T_STRIDE + hi;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int j = j_base + 2 * l;
            if (!CHECK_IJ || j < ne11) {
                float * dst_col = dst_base + (size_t) j * (size_t) s_dst;
#pragma unroll
                for (int c = 0; c < C_TILES; ++c) {
                    const int i = i_base + c * 16;
                    if (!CHECK_IJ || i < ne01) {
                        dst_col[i] = facc[t][c][l];
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(src0_base, src1_base, dst_base, ne00, ne01, ne11, nb01, s11, s_dst, n_tiles_m, n_tiles_n, swizzle_m);
    NO_DEVICE_CODE;
#endif
}

template <int I_TILE, int J_TILE, int NTHREADS, int MIN_BLOCKS, bool SRC1_F32>
static void launch_q8_small(
        cudaStream_t stream, const char * src0_base, const void * src1_base, float * dst_base,
        const int ne00, const int ne01, const int ne11, const size_t nb01,
        const int s11, const int s_dst, const int swizzle_m) {
    const int n_tiles_m = (ne01 + I_TILE - 1) / I_TILE;
    const int n_tiles_n = (ne11 + J_TILE - 1) / J_TILE;
    const dim3 grid = (swizzle_m > 0) ? dim3(n_tiles_m * n_tiles_n, 1, 1) : dim3(n_tiles_m, n_tiles_n, 1);
    const dim3 block(NTHREADS, 1, 1);
    if ((ne01 % I_TILE == 0) && (ne11 % J_TILE == 0)) {
        mul_mat_q8_dense_k64_small<I_TILE, J_TILE, NTHREADS, MIN_BLOCKS, SRC1_F32, false><<<grid, block, 0, stream>>>(
            src0_base, src1_base, dst_base, ne00, ne01, ne11, nb01, s11, s_dst, n_tiles_m, n_tiles_n, swizzle_m);
    } else {
        mul_mat_q8_dense_k64_small<I_TILE, J_TILE, NTHREADS, MIN_BLOCKS, SRC1_F32, true><<<grid, block, 0, stream>>>(
            src0_base, src1_base, dst_base, ne00, ne01, ne11, nb01, s11, s_dst, n_tiles_m, n_tiles_n, swizzle_m);
    }
}

template <bool SRC1_F32>
static void launch_q8_128x128(
        cudaStream_t stream, const char * src0_base, const void * src1_base, float * dst_base,
        const int ne00, const int ne01, const int ne11, const size_t nb01,
        const int s11, const int s_dst, const int swizzle_m) {
    const int n_tiles_m = (ne01 + 127) / 128;
    const int n_tiles_n = (ne11 + 127) / 128;
    const dim3 grid = (swizzle_m > 0) ? dim3(n_tiles_m * n_tiles_n, 1, 1) : dim3(n_tiles_m, n_tiles_n, 1);
    const dim3 block(256, 1, 1);
    if ((ne01 % 128 == 0) && (ne11 % 128 == 0)) {
        mul_mat_q8_dense_k64_128x128_swz<SRC1_F32, false><<<grid, block, 0, stream>>>(
            src0_base, src1_base, dst_base, ne00, ne01, ne11, nb01, s11, s_dst, n_tiles_m, n_tiles_n, swizzle_m);
    } else {
        mul_mat_q8_dense_k64_128x128_swz<SRC1_F32, true><<<grid, block, 0, stream>>>(
            src0_base, src1_base, dst_base, ne00, ne01, ne11, nb01, s11, s_dst, n_tiles_m, n_tiles_n, swizzle_m);
    }
}



static inline int q8_dense_wmma_min_n() {
    static const int min_n = []() {
        const char * v = std::getenv("PAOAI_T218_Q8_DENSE_WMMA_MIN_N");
        return v ? std::atoi(v) : 512;
    }();
    return min_n;
}

} // namespace

int ggml_cuda_q8_dense_wmma_mode() {
#if defined(GGML_USE_HIP)
    static const int mode = []() {
        const char * v = std::getenv("PAOAI_T218_Q8_DENSE_WMMA");
        return v ? std::atoi(v) : 1; // default ON (L11.14 sealed; set =0 for rollback)
    }();
    return mode;
#else
    return 0;
#endif
}

bool ggml_cuda_q8_dense_wmma_will_handle(
        const ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    if (ggml_cuda_q8_dense_wmma_mode() <= 0) return false;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_RDNA4_M(cc)) return false;
    if (src0->type != GGML_TYPE_Q8_0 || dst->type != GGML_TYPE_F32) return false;
    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) return false;
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    if (src0->ne[0] < 64 || (src0->ne[0] % 64) != 0 || src1->ne[1] < q8_dense_wmma_min_n() || src0->ne[1] <= 0) return false;
    return true;
#else
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    return false;
#endif
}

bool ggml_cuda_mul_mat_q8_dense_wmma(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    const int mode = ggml_cuda_q8_dense_wmma_mode();
    if (mode <= 0) return false;
    if (!ggml_cuda_q8_dense_wmma_will_handle(ctx, src0, src1, dst)) return false;


    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne11 = src1->ne[1];

    const void * src1_ptr = src1->data;
    bool src1_is_f32 = (src1->type == GGML_TYPE_F32);
    if (src1_is_f32) {
        const half * cached = ctx.f16_src1_cache_find(src1, ne00 * ne11);
        if (cached != nullptr) {
            src1_ptr    = cached;
            src1_is_f32 = false;
        }
    }
    if (((uintptr_t) src1_ptr & 15u) != 0u) return false;

    const int s11   = int(src1->nb[1] / ggml_type_size(src1->type));
    const int s_dst = int(dst->nb[1] / sizeof(float));
    cudaStream_t stream = ctx.stream();

    // R5 winning swizzle: sw8 on mult-8 M (wq/gate/wk/wv), sw4 on non-mult-8 M (wo: 18 tiles -> 64-CTA 1-wave groups)
    const int n_tiles_m128 = (int(ne01) + 127) / 128;
    const int sw128 = (n_tiles_m128 % 8 == 0) ? 8 : 4;

    auto dispatch = [&]<bool F32_IN>() {
        if (ne01 <= 64) {
            launch_q8_small<32, 32, 64, 4, F32_IN>(
                stream, (const char *) src0->data, src1_ptr, (float *) dst->data,
                int(ne00), int(ne01), int(ne11), src0->nb[1], s11, s_dst, 8);
        } else if (ne01 < 1024) {
            launch_q8_small<64, 64, 128, 3, F32_IN>(
                stream, (const char *) src0->data, src1_ptr, (float *) dst->data,
                int(ne00), int(ne01), int(ne11), src0->nb[1], s11, s_dst, 6);
        } else {
            launch_q8_128x128<F32_IN>(
                stream, (const char *) src0->data, src1_ptr, (float *) dst->data,
                int(ne00), int(ne01), int(ne11), src0->nb[1], s11, s_dst, sw128);
        }
    };

    if (src1_is_f32) dispatch.template operator()<true>();
    else             dispatch.template operator()<false>();
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    return false;
#endif
}
