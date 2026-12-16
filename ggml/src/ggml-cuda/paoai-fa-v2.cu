// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// Stage P3-B: PAOAI_FA_V2=1 GQA-6 RDNA3.5 D256 Flash-Attention (Q8_0 & F16 KV).
// Implements general 1-pass mask classifier (paoai_fa_v2_mask_meta_kernel) and
// bank-conflict-free RDNA3.5 WMMA kernel (paoai_fa_v2_kernel<USE_Q8>).

#include "paoai-fa-v2.cuh"

#if defined(GGML_USE_HIP)

#include "mma.cuh"
#include "fattn-common.cuh"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace ggml_cuda_mma;

namespace paoai_fa_v2_ns {

static constexpr int  DKQ          = 256;
static constexpr int  DV           = 256;
static constexpr int  NC1          = 32;
static constexpr int  NC2          = 6;
static constexpr int  NCOLS        = NC1 * NC2; // 192
static constexpr int  NTHREADS     = 384;       // 12 warps
static constexpr int  OCC          = 6;
static constexpr int  NBATCH_FA    = 48;
static constexpr int  NBATCH_COMB  = 16;
static constexpr int  Q_CHUNK      = 48;
static constexpr int  WARP_SZ      = 32;
static constexpr int  NWARPS       = NTHREADS / WARP_SZ; // 12
static constexpr int  COLS_PER_WARP = 16;

static constexpr int  STRIDE_Q     = DKQ / 2 + 4;           // 132 half2
static constexpr int  STRIDE_K_BLK = 20;                    // 16 half2 + 4-half2 pad per 32-dim block
static constexpr int  STRIDE_K     = 8 * STRIDE_K_BLK + 4;  // 164 half2 (48*164 = 7872 half2 = 31488 B)
static constexpr int  STRIDE_VT    = NBATCH_FA + 4;         // 52 half2
static constexpr int  SLAB_STRIDE  = 16 * STRIDE_VT + 4;    // 836 half2 (8*836 = 6688 half2 = 26752 B)
static constexpr int  STRIDE_COMB  = NBATCH_COMB + 4;       // 20 half2

static constexpr size_t sh_k_h2()    { return (size_t) NBATCH_FA * STRIDE_K; }
static constexpr size_t sh_vt_h2()   { return (size_t) 8 * SLAB_STRIDE; }
static constexpr size_t sh_q_h2()    { return (size_t) Q_CHUNK * STRIDE_Q; }
static constexpr size_t sh_comb_h2() { return (size_t) NCOLS * STRIDE_COMB; }

static constexpr size_t shared_mem_bytes() {
    constexpr size_t kv = (sh_k_h2() > sh_vt_h2()) ? sh_k_h2() : sh_vt_h2();
    constexpr size_t qb = (kv > sh_q_h2()) ? kv : sh_q_h2();
    constexpr size_t mx = (qb > sh_comb_h2()) ? qb : sh_comb_h2();
    return mx * sizeof(half2);
}

static_assert(sh_k_h2() * sizeof(half2) == 31488, "tile_K must be 31488 B");
static_assert(sh_vt_h2() <= sh_k_h2(), "tile_V exceeds tile_K");
static_assert(sh_q_h2() <= sh_k_h2(), "Q prologue chunk exceeds tile_K");
static_assert(sh_comb_h2() <= sh_k_h2(), "Combine epilogue exceeds tile_K");
static_assert(shared_mem_bytes() <= 32768, "LDS must stay <= 32 KiB");

static constexpr float P3A_LOG2E = 1.44269504088896340736f;

using T_A_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>;
using T_B_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>;
using T_C_KQ  = tile<16, 16, float, DATA_LAYOUT_I_MAJOR>;
using T_A_VKQ = tile<32,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>;
using T_B_VKQ = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>;
using T_C_VKQ = tile<16, 16, half2, DATA_LAYOUT_I_MAJOR>;

static __device__ __forceinline__ int jc_to_j(const int jc) {
    return ((jc / 16) / NC2) * 16 + (jc % 16);
}

static __device__ __forceinline__ int jc_to_c(const int jc) {
    return (jc / 16) % NC2;
}

static __device__ __forceinline__ float p3a_exp2(const float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

union KqBTile {
    T_C_KQ  kq;
    T_B_VKQ b;
    __device__ KqBTile() {}
};

static __device__ __forceinline__ void p3a_kq_to_b_inplace(KqBTile & u) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    const bool hi = (threadIdx.x & 16) != 0;
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        const float mine  = u.kq.x[l];
        const float other = __shfl_xor_sync(0xFFFFFFFF, mine, 16, WARP_SZ);
        const half2 h2    = make_half2(hi ? other : mine, hi ? mine : other);
        __builtin_memcpy(&u.b.x[l], &h2, sizeof(half2));
    }
#else
    GGML_UNUSED(u);
#endif
}

// ============================================================================
// Global -> VGPR Staging & VGPR Staging -> LDS (F16 path: 100% 16B K/V loads)
// ============================================================================

static constexpr int F16_K_U4_PER_T = (NBATCH_FA * 32) / NTHREADS;       // 4
static constexpr int F16_V_PAIRS_T  = ((NBATCH_FA / 2) * 32) / NTHREADS; // 2
static_assert((NBATCH_FA * 32) % NTHREADS == 0, "F16 K items must divide NTHREADS");
static_assert(((NBATCH_FA / 2) * 32) % NTHREADS == 0, "F16 V pairs must divide NTHREADS");

struct alignas(16) F16Staging {
    uint4 x[(2 * F16_V_PAIRS_T > F16_K_U4_PER_T) ? (2 * F16_V_PAIRS_T) : F16_K_U4_PER_T];
};

static __device__ __forceinline__ void gmem_load_K_f16(
        const half2 * const __restrict__ K_h2,
        const int stride_K,
        const int k_VKQ_0,
        const int32_t ne11,
        const int tid,
        F16Staging & reg) {
#pragma unroll
    for (int it = 0; it < F16_K_U4_PER_T; ++it) {
        const int vec_idx = tid + it * NTHREADS;
        const int row_loc = vec_idx >> 5;
        const int col_h2  = (vec_idx & 31) << 2;
        const int row_glb = k_VKQ_0 + row_loc;
        if (row_glb < ne11) {
            reg.x[it] = *reinterpret_cast<const uint4 *>(K_h2 + (int64_t) row_glb * stride_K + col_h2);
        } else {
            reg.x[it] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

static __device__ __forceinline__ void lds_store_K_f16(
        const F16Staging & reg,
        half2 * const __restrict__ tile_K,
        const int tid) {
    uint32_t k0_h2 = (uint32_t) ((tid >> 5) * STRIDE_K + ((tid & 31) >> 2) * STRIDE_K_BLK + ((tid & 3) << 2));
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(k0_h2));
#endif
    constexpr int row_step = NTHREADS >> 5; // 12
#pragma unroll
    for (int it = 0; it < F16_K_U4_PER_T; ++it) {
        *reinterpret_cast<uint4 *>(tile_K + k0_h2 + it * row_step * STRIDE_K) = reg.x[it];
    }
}

static __device__ __forceinline__ void gmem_load_V_f16(
        const half2 * const __restrict__ V_h2,
        const int stride_V,
        const int k_VKQ_0,
        const int32_t ne11,
        const int tid,
        F16Staging & reg) {
#pragma unroll
    for (int p = 0; p < F16_V_PAIRS_T; ++p) {
        const int pair_idx = tid + p * NTHREADS;
        const int rp       = pair_idx >> 5;
        const int col_h2   = (pair_idx & 31) << 2;
        const int row0     = k_VKQ_0 + (rp << 1);
        if (row0 + 1 < ne11) {
            reg.x[2 * p + 0] = *reinterpret_cast<const uint4 *>(V_h2 + (int64_t) (row0 + 0) * stride_V + col_h2);
            reg.x[2 * p + 1] = *reinterpret_cast<const uint4 *>(V_h2 + (int64_t) (row0 + 1) * stride_V + col_h2);
        } else {
            reg.x[2 * p + 0] = (row0 < ne11)
                ? *reinterpret_cast<const uint4 *>(V_h2 + (int64_t) row0 * stride_V + col_h2)
                : make_uint4(0u, 0u, 0u, 0u);
            reg.x[2 * p + 1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

static __device__ __forceinline__ void lds_store_V_trans_f16(
        const F16Staging & reg,
        half2 * const __restrict__ tile_V,
        const int tid) {
    constexpr int n_rpairs = NBATCH_FA / 2; // 24
    constexpr int rp_step  = NTHREADS >> 5; // 12
    uint32_t v0_h2 = (uint32_t) (((tid & 31) >> 2) * SLAB_STRIDE + ((tid & 3) << 2) * STRIDE_VT + (tid >> 5));
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(v0_h2));
#endif
#pragma unroll
    for (int p = 0; p < F16_V_PAIRS_T; ++p) {
        const int rp_off = p * rp_step;
        const half2 * v0 = reinterpret_cast<const half2 *>(&reg.x[2 * p + 0]);
        const half2 * v1 = reinterpret_cast<const half2 *>(&reg.x[2 * p + 1]);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t dst_off = v0_h2 + (uint32_t) (s * STRIDE_VT + rp_off);
            tile_V[dst_off]            = __lows2half2(v0[s], v1[s]);
            tile_V[dst_off + n_rpairs] = __highs2half2(v0[s], v1[s]);
        }
    }
}

// ============================================================================
// Global -> VGPR Staging & Inline Dequant -> LDS (Q8_0 path: 1 blk/thread)
// ============================================================================

static constexpr int Q8_BLKS_PER_ROW = 8;
static constexpr int Q8_BLKS_T       = (NBATCH_FA * Q8_BLKS_PER_ROW) / NTHREADS; // 1
static_assert((NBATCH_FA * Q8_BLKS_PER_ROW) % NTHREADS == 0, "q8_0 tile blocks must divide NTHREADS");
static_assert(Q8_BLKS_T == 1, "Q8_BLKS_T must be 1 for 384 threads x 48 rows");

struct Q8Staging {
    uint32_t w[Q8_BLKS_T][9];
};

struct alignas(4) U32x4 {
    uint32_t v[4];
};

static __device__ __forceinline__ void gmem_load_KV_q8(
        const uint8_t * const __restrict__ base_q8,
        const int32_t nb_row,
        const int k_VKQ_0,
        const int32_t ne11,
        const int tid,
        Q8Staging & reg) {
#pragma unroll
    for (int bi = 0; bi < Q8_BLKS_T; ++bi) {
        const int b_gl    = tid + bi * NTHREADS;
        const int row_loc = b_gl >> 3;
        const int blk     = b_gl & 7;
        const int row_glb = k_VKQ_0 + row_loc;
        if (row_glb < ne11) {
            const int32_t byte_off = row_glb * nb_row + blk * 34 - ((blk & 1) << 1);
            const uint32_t * ap = reinterpret_cast<const uint32_t *>(base_q8 + byte_off);
            const U32x4 lo = *reinterpret_cast<const U32x4 *>(ap);
            const U32x4 hi = *reinterpret_cast<const U32x4 *>(ap + 4);
            reg.w[bi][0] = lo.v[0]; reg.w[bi][1] = lo.v[1]; reg.w[bi][2] = lo.v[2]; reg.w[bi][3] = lo.v[3];
            reg.w[bi][4] = hi.v[0]; reg.w[bi][5] = hi.v[1]; reg.w[bi][6] = hi.v[2]; reg.w[bi][7] = hi.v[3];
            reg.w[bi][8] = ap[8];
        } else {
#pragma unroll
            for (int i = 0; i < 9; ++i) reg.w[bi][i] = 0u;
        }
    }
}

static __device__ __forceinline__ half2 q8_extract_dh2(const uint32_t w0, const bool is_odd) {
    const uint16_t d_u16 = is_odd ? (uint16_t) (w0 >> 16) : (uint16_t) (w0 & 0xFFFFu);
    half d_h;
    __builtin_memcpy(&d_h, &d_u16, sizeof(d_h));
    return __half2half2(d_h);
}

static __device__ __forceinline__ void q8_unpack_step(
        const uint32_t * const w,
        const int i,
        const bool is_odd,
        const half2 dh2,
        half2 & out_lo,
        half2 & out_hi) {
    const uint32_t pk = is_odd ? w[i + 1] : ((w[i] >> 16) | (w[i + 1] << 16));
    const int8_t q0 = (int8_t) (pk & 0xFFu);
    const int8_t q1 = (int8_t) ((pk >> 8) & 0xFFu);
    const int8_t q2 = (int8_t) ((pk >> 16) & 0xFFu);
    const int8_t q3 = (int8_t) ((pk >> 24) & 0xFFu);
    out_lo = __hmul2(make_half2((float) q0, (float) q1), dh2);
    out_hi = __hmul2(make_half2((float) q2, (float) q3), dh2);
}

static __device__ __forceinline__ void lds_store_K_q8(
        const Q8Staging & reg,
        half2 * const __restrict__ tile_K,
        const int tid) {
    const bool is_odd = (tid & 1) != 0;
    uint32_t k0_h2 = (uint32_t) ((tid >> 3) * STRIDE_K + (tid & 7) * STRIDE_K_BLK);
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(k0_h2));
#endif
    const half2 dh2 = q8_extract_dh2(reg.w[0][0], is_odd);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        half2 tmp4[4];
        q8_unpack_step(reg.w[0], 2 * p + 0, is_odd, dh2, tmp4[0], tmp4[1]);
        q8_unpack_step(reg.w[0], 2 * p + 1, is_odd, dh2, tmp4[2], tmp4[3]);
        uint4 u;
        __builtin_memcpy(&u, tmp4, sizeof(u));
        *reinterpret_cast<uint4 *>(tile_K + k0_h2 + 4 * p) = u;
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
    }
}

static __device__ __forceinline__ void lds_store_V_trans_q8(
        const Q8Staging & reg,
        half2 * const __restrict__ tile_V,
        const int tid) {
    constexpr int n_rpairs = NBATCH_FA / 2; // 24
    const bool is_odd_blk = (tid & 1) != 0;
    const bool is_odd_row = ((tid >> 3) & 1) != 0;
    const int  blk        = tid & 7;
    const int  rp         = tid >> 4;
    uint32_t v0_h2 = (uint32_t) (blk * SLAB_STRIDE + rp + (is_odd_row ? n_rpairs : 0));
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(v0_h2));
#endif
    const half2 dh2 = q8_extract_dh2(reg.w[0][0], is_odd_blk);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        half2 p0, p1;
        q8_unpack_step(reg.w[0], i, is_odd_blk, dh2, p0, p1);
        uint32_t u0, u1;
        __builtin_memcpy(&u0, &p0, sizeof(u0));
        __builtin_memcpy(&u1, &p1, sizeof(u1));
        const uint32_t u0_peer = __shfl_xor_sync(0xFFFFFFFF, u0, 8, WARP_SZ);
        const uint32_t u1_peer = __shfl_xor_sync(0xFFFFFFFF, u1, 8, WARP_SZ);
        half2 p0_peer, p1_peer;
        __builtin_memcpy(&p0_peer, &u0_peer, sizeof(p0_peer));
        __builtin_memcpy(&p1_peer, &u1_peer, sizeof(p1_peer));
        const half2 out0 = is_odd_row ? __highs2half2(p0_peer, p0) : __lows2half2(p0, p0_peer);
        const half2 out1 = is_odd_row ? __highs2half2(p1_peer, p1) : __lows2half2(p1, p1_peer);
        tile_V[v0_h2 + (2 * i + 0) * STRIDE_VT] = out0;
        tile_V[v0_h2 + (2 * i + 1) * STRIDE_VT] = out1;
#if defined(__HIP_DEVICE_COMPILE__)
        if ((i & 1) == 1) __builtin_amdgcn_sched_barrier(0);
#endif
    }
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
#endif
}

} // namespace paoai_fa_v2_ns

// ============================================================================
// Kernel 1: Exact 1-Pass General Mask Tile Classifier
// ============================================================================

__launch_bounds__(192)
static __global__ void paoai_fa_v2_mask_meta_kernel(
        const half    * __restrict__ mask_h,
        uint8_t       * __restrict__ tile_state,
        const int32_t   ne01,
        const int32_t   ne11,
        const int32_t   stride_mask,
        const int32_t   iter_k) {
    const int jt         = blockIdx.x;
    const int q_row_base = jt * 32;
    const int tid        = threadIdx.x; // 0..191
    const int r          = tid / 6;     // 0..31
    const int c8         = tid % 6;     // 0..5
    const int warp_id    = tid >> 5;    // 0..5
    const int lane       = tid & 31;

    __shared__ uint32_t s_warp[6];
    const bool fast_aligned = (((uintptr_t) mask_h & 15u) == 0u) && ((stride_mask & 7) == 0);

    for (int dt = 0; dt < 8; ++dt) {
        const int kb0 = blockIdx.y * 8 + dt;
        if (kb0 >= iter_k) {
            break;
        }
        const int k_VKQ_0 = kb0 * 48;

        bool t_zero = true;
        bool t_ninf = true;

        if (fast_aligned && k_VKQ_0 + 48 <= ne11) {
            if (q_row_base + r < ne01) {
                const uint4 v = *reinterpret_cast<const uint4 *>(
                    mask_h + (int64_t) (q_row_base + r) * stride_mask + k_VKQ_0 + c8 * 8);
                t_zero = (((v.x | v.y | v.z | v.w) & 0x7FFF7FFFu) == 0u);
                t_ninf = (v.x == 0xFC00FC00u) && (v.y == 0xFC00FC00u) &&
                         (v.z == 0xFC00FC00u) && (v.w == 0xFC00FC00u);
            }
        } else {
            if (k_VKQ_0 + 48 > ne11) {
                t_zero = false;
            }
            if (q_row_base + r < ne01) {
                const uint16_t * const row_u16 = reinterpret_cast<const uint16_t *>(
                    mask_h + (int64_t) (q_row_base + r) * stride_mask);
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int k = k_VKQ_0 + c8 * 8 + m;
                    if (k < ne11) {
                        const uint16_t b = row_u16[k];
                        t_zero &= ((b & 0x7FFFu) == 0u);
                        t_ninf &= (b == 0xFC00u);
                    }
                }
            }
        }

        const uint32_t w_packed = ((uint32_t) (__all(t_zero) != 0)) | ((uint32_t) (__all(t_ninf) != 0) << 1);
        if (lane == 0) {
            s_warp[warp_id] = w_packed;
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t red = 3u;
#pragma unroll
            for (int w = 0; w < 6; ++w) {
                red &= s_warp[w];
            }
            const bool all_zero = (red & 1u) != 0u;
            const bool all_ninf = (red & 2u) != 0u;
            tile_state[(int64_t) jt * iter_k + kb0] = all_ninf ? 0u : (all_zero ? 1u : 2u);
        }
        // Trailing WAR barrier before warps 1..5 overwrite s_warp on dt + 1.
        __syncthreads();
    }
}

// ============================================================================
// Kernel 2: Bank-Conflict-Free GQA-6 RDNA3.5 D256 Flash-Attention Kernel
// ============================================================================

template <bool USE_Q8>
__launch_bounds__(paoai_fa_v2_ns::NTHREADS, paoai_fa_v2_ns::OCC)
static __global__ void paoai_fa_v2_kernel(
        const char    * __restrict__ Q_ptr,
        const char    * __restrict__ K_ptr,
        const char    * __restrict__ V_ptr,
        const char    * __restrict__ mask_ptr,
        const uint8_t * __restrict__ tile_state,
        float         * __restrict__ dst_ptr,
        const float   scale_in,
        const int32_t ne01,
        const int32_t ne02,
        const int32_t nb01,
        const int32_t nb02,
        const int32_t ne11,
        const int32_t ne12,
        const int32_t nb11,
        const int64_t nb12,
        const int32_t nb21,
        const int64_t nb22,
        const int32_t nb31) {
#if defined(__HIP_DEVICE_COMPILE__) && (!defined(AMD_WMMA_AVAILABLE) || !defined(RDNA3))
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, tile_state, dst_ptr,
        scale_in, ne01, ne02, nb01, nb02, ne11, ne12, nb11, nb12, nb21, nb22, nb31);
    NO_DEVICE_CODE;
#else
    using namespace paoai_fa_v2_ns;

    const int gqa_ratio  = ne02 / ne12;
    const int stride_Q1  = nb01 / (int) sizeof(float2);
    const int stride_Q2  = nb02 / (int) sizeof(float2);
    const int stride_K   = nb11 / (int) sizeof(half2);
    const int stride_V   = nb21 / (int) sizeof(half2);
    const int stride_mask = mask_ptr ? (nb31 / (int) sizeof(half)) : 0;

    const int iter_j     = (ne01 + NC1 - 1) / NC1;
    const int iter_k     = (ne11 + NBATCH_FA - 1) / NBATCH_FA;
    const int iter_z_gqa = (gqa_ratio + NC2 - 1) / NC2;
    const int tid_blk    = blockIdx.x;

    // REV_JT = 1: all z_KV heads start on longest tiles together.
    const int per_j  = iter_z_gqa * ne12;
    const int raw_jt = tid_blk / per_j;
    const int jt     = (iter_j - 1) - raw_jt;
    const int rem    = tid_blk - raw_jt * per_j;
    const int zt_gqa = rem % iter_z_gqa;
    const int z_KV   = rem / iter_z_gqa;
    const int zt_Q   = z_KV * gqa_ratio + zt_gqa * NC2;

    const int q_row_base = jt * NC1;
    const int tid        = threadIdx.y * WARP_SZ + threadIdx.x;
    const int hi         = (threadIdx.x >> 4) & 1;

    const uint8_t * const tile_state_jt = tile_state ? (tile_state + (int64_t) jt * iter_k) : nullptr;
    float2        * const dstk          = reinterpret_cast<float2 *>(dst_ptr) + (int64_t) zt_Q * (DV / 2);

    auto find_next_active = [&](int k_idx) -> int {
        if (tile_state_jt != nullptr) {
            while (k_idx < iter_k && tile_state_jt[k_idx] == 0u) {
                ++k_idx;
            }
        }
        return k_idx;
    };

    int kb0 = find_next_active(0);
    if (kb0 >= iter_k) {
        for (int idx = tid; idx < NC1 * NC2 * (DV / 2); idx += NTHREADS) {
            const int k   = idx % (DV / 2);
            const int tmp = idx / (DV / 2);
            const int c   = tmp % NC2;
            const int j   = tmp / NC2;
            if (q_row_base + j < ne01 && zt_gqa * NC2 + c < gqa_ratio) {
                dstk[((int64_t) (q_row_base + j) * ne02 + c) * (DV / 2) + k] = make_float2(0.0f, 0.0f);
            }
        }
        return;
    }

    const float2  * const Q_f2   = reinterpret_cast<const float2  *>(Q_ptr + (int64_t) nb02 * zt_Q);
    const half2   * const K_h2   = reinterpret_cast<const half2   *>(K_ptr + nb12 * z_KV);
    const half2   * const V_h2   = reinterpret_cast<const half2   *>(V_ptr + nb22 * z_KV);
    const uint8_t * const K_q8   = reinterpret_cast<const uint8_t *>(K_ptr + nb12 * z_KV);
    const uint8_t * const V_q8   = reinterpret_cast<const uint8_t *>(V_ptr + nb22 * z_KV);
    const half    * const mask_h = reinterpret_cast<const half    *>(mask_ptr);

    extern __shared__ half2 smem[];
    half2 * const tile_K = smem;
    half2 * const tile_V = smem;

    // Step 0: Transient chunked Q prologue -> Q_half[8] (64 VGPRs un-mirrored).
    T_B_KQ Q_half[8];
    const float q_scale  = scale_in * P3A_LOG2E;
    const half2 scale_h2 = make_half2(q_scale, q_scale);

#pragma unroll
    for (int c_base = 0; c_base < NCOLS; c_base += Q_CHUNK) {
        const int nrows = (Q_CHUNK <= NCOLS - c_base) ? Q_CHUNK : (NCOLS - c_base);
#pragma unroll
        for (int r0 = 0; r0 < Q_CHUNK; r0 += NWARPS) {
            const int r = r0 + threadIdx.y;
            if (r < nrows) {
                const int jc = c_base + r;
                const int j  = jc_to_j(jc);
                const int c  = jc_to_c(jc);
                const bool valid_q = (q_row_base + j < ne01) && (zt_gqa * NC2 + c < gqa_ratio);
#pragma unroll
                for (int k0 = 0; k0 < DKQ / 2; k0 += WARP_SZ) {
                    const int k = k0 + threadIdx.x;
                    if (valid_q) {
                        const float2 qv = Q_f2[(int64_t) (q_row_base + j) * stride_Q1 + (int64_t) c * stride_Q2 + k];
                        smem[r * STRIDE_Q + k] = scale_h2 * make_half2(qv.x, qv.y);
                    } else {
                        smem[r * STRIDE_Q + k] = make_half2(0.0f, 0.0f);
                    }
                }
            }
        }
        __syncthreads();

        const int w_col0 = threadIdx.y * COLS_PER_WARP;
        if (w_col0 >= c_base && w_col0 < c_base + nrows) {
            const int loc = w_col0 - c_base;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                load_ldmatrix(Q_half[s], smem + loc * STRIDE_Q + (2 * s + hi) * 8, STRIDE_Q);
            }
        }
        __syncthreads();
    }

    // Persistent accumulators: VKQ_C[8] = 64 VGPRs (half2 I_MAJOR).
    T_C_VKQ VKQ_C[(DV / 2) / T_C_VKQ::J];
    float KQ_rowsum = 0.0f;
    float KQ_max    = -FLT_MAX / 2.0f;

    [[maybe_unused]] F16Staging kv_f16_reg;
    [[maybe_unused]] Q8Staging  kv_q8_reg;

    // PREFETCH=1 prologue: load first active tile kb0 * NBATCH_FA (NOT 0).
    if constexpr (USE_Q8) {
        gmem_load_KV_q8(K_q8, nb11, kb0 * NBATCH_FA, ne11, tid, kv_q8_reg);
        lds_store_K_q8(kv_q8_reg, tile_K, tid);
    } else {
        gmem_load_K_f16(K_h2, stride_K, kb0 * NBATCH_FA, ne11, tid, kv_f16_reg);
        lds_store_K_f16(kv_f16_reg, tile_K, tid);
    }
    __syncthreads();

    constexpr int n_kq_tiles = NBATCH_FA / 16; // 3
    constexpr int n_rpairs   = NBATCH_FA / 2;  // 24

    while (kb0 < iter_k) {
        const int k_VKQ_0   = kb0 * NBATCH_FA;
        const uint8_t st    = tile_state_jt ? tile_state_jt[kb0] : (uint8_t) ((k_VKQ_0 + NBATCH_FA > ne11) ? 2 : 1);
        const bool need_mask = (st != 1u);

        if constexpr (USE_Q8) {
            gmem_load_KV_q8(V_q8, nb21, k_VKQ_0, ne11, tid, kv_q8_reg);
        } else {
            gmem_load_V_f16(V_h2, stride_V, k_VKQ_0, ne11, tid, kv_f16_reg);
        }

        // KQ matmul: K_j from bank-conflict-free tile_K x un-mirrored Q_half[8].
        KqBTile kb_u[n_kq_tiles];
#pragma unroll
        for (int ti = 0; ti < n_kq_tiles; ++ti) {
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                kb_u[ti].kq.x[l] = 0.0f;
            }
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint32_t * const qh = reinterpret_cast<const uint32_t *>(Q_half[s].x);
            uint32_t peer[8];
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                peer[l] = __shfl_xor_sync(0xFFFFFFFF, qh[l], 16, WARP_SZ);
            }
            {
                T_B_KQ Q_cur;
                uint32_t * const qc = reinterpret_cast<uint32_t *>(Q_cur.x);
#pragma unroll
                for (int l = 0; l < 8; ++l) qc[l] = hi ? peer[l] : qh[l];
                const int koff = s * STRIDE_K_BLK + 0;
#pragma unroll
                for (int ti = 0; ti < n_kq_tiles; ++ti) {
                    T_A_KQ K_A;
                    load_ldmatrix(K_A, tile_K + (ti * 16) * STRIDE_K + koff, STRIDE_K);
                    mma(kb_u[ti].kq, K_A, Q_cur);
                }
            }
            {
                T_B_KQ Q_cur;
                uint32_t * const qc = reinterpret_cast<uint32_t *>(Q_cur.x);
#pragma unroll
                for (int l = 0; l < 8; ++l) qc[l] = hi ? qh[l] : peer[l];
                const int koff = s * STRIDE_K_BLK + 8;
#pragma unroll
                for (int ti = 0; ti < n_kq_tiles; ++ti) {
                    T_A_KQ K_A;
                    load_ldmatrix(K_A, tile_K + (ti * 16) * STRIDE_K + koff, STRIDE_K);
                    mma(kb_u[ti].kq, K_A, Q_cur);
                }
            }
        }

        // General mask application on MIXED / partial tiles.
        if (need_mask) {
#pragma unroll
            for (int ti = 0; ti < n_kq_tiles; ++ti) {
                const int i0 = ti * 16;
#pragma unroll
                for (int l = 0; l < T_C_KQ::ne; ++l) {
                    const int k_pos = k_VKQ_0 + i0 + T_C_KQ::get_j(l);
                    const int jc    = threadIdx.y * COLS_PER_WARP + T_C_KQ::get_i(l);
                    const int q_row = q_row_base + jc_to_j(jc);
                    if (k_pos >= ne11 || q_row >= ne01) {
                        kb_u[ti].kq.x[l] = -INFINITY;
                    } else if (mask_h != nullptr) {
                        kb_u[ti].kq.x[l] += __half2float(mask_h[(int64_t) q_row * stride_mask + k_pos]) * P3A_LOG2E;
                    }
                }
            }
        }

        constexpr float max_offset = FATTN_KQ_MAX_OFFSET * P3A_LOG2E;
        constexpr float ftz_thresh = SOFTMAX_FTZ_THRESHOLD * P3A_LOG2E;

        float KQ_max_new = KQ_max;
#pragma unroll
        for (int ti = 0; ti < n_kq_tiles; ++ti) {
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                KQ_max_new = fmaxf(KQ_max_new, kb_u[ti].kq.x[l] + max_offset);
            }
        }
        KQ_max_new = fmaxf(KQ_max_new, __shfl_xor_sync(0xFFFFFFFF, KQ_max_new, 16, WARP_SZ));

        float KQ_rowsum_add = 0.0f;
#pragma unroll
        for (int ti = 0; ti < n_kq_tiles; ++ti) {
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                const float ev = p3a_exp2(kb_u[ti].kq.x[l] - KQ_max_new);
                kb_u[ti].kq.x[l] = ev;
                KQ_rowsum_add += ev;
            }
        }

        {
            const float KQ_max_diff = KQ_max - KQ_max_new;
            float KQ_max_scale = p3a_exp2(KQ_max_diff);
            KQ_max = KQ_max_new;
            uint32_t km_bits;
            __builtin_memcpy(&km_bits, &KQ_max_scale, sizeof(km_bits));
            km_bits *= (uint32_t) (KQ_max_diff >= ftz_thresh);
            __builtin_memcpy(&KQ_max_scale, &km_bits, sizeof(KQ_max_scale));
            KQ_rowsum = KQ_max_scale * KQ_rowsum + KQ_rowsum_add;

            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale, KQ_max_scale);
            const bool do_rescale = !__all(KQ_max_scale == 1.0f);
            if (do_rescale) {
#pragma unroll
                for (int i = 0; i < (DV / 2) / T_C_VKQ::J; ++i) {
#pragma unroll
                    for (int l = 0; l < T_C_VKQ::ne; ++l) {
                        VKQ_C[i].x[l] *= KQ_max_scale_h2;
                    }
                }
            }
        }

#pragma unroll
        for (int ti = 0; ti < n_kq_tiles; ++ti) {
            p3a_kq_to_b_inplace(kb_u[ti]);
        }

        __syncthreads(); // WAR barrier: all warps finished reading tile_K.
        if constexpr (USE_Q8) {
            lds_store_V_trans_q8(kv_q8_reg, tile_V, tid);
        } else {
            lds_store_V_trans_f16(kv_f16_reg, tile_V, tid);
        }
        __syncthreads(); // RAW barrier: all warps finished writing tile_V.

        const int next_kb0  = find_next_active(kb0 + 1);
        const bool has_next = (next_kb0 < iter_k);
        if (has_next) {
            if constexpr (USE_Q8) {
                gmem_load_KV_q8(K_q8, nb11, next_kb0 * NBATCH_FA, ne11, tid, kv_q8_reg);
            } else {
                gmem_load_K_f16(K_h2, stride_K, next_kb0 * NBATCH_FA, ne11, tid, kv_f16_reg);
            }
        }

        {
            uint32_t vcol0_h2 = (uint32_t) ((threadIdx.x & 15) * STRIDE_VT);
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(vcol0_h2));
#endif
#pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                const half2 * const v_col = tile_V + blk * SLAB_STRIDE + vcol0_h2;
#pragma unroll
                for (int ti = 0; ti < n_kq_tiles; ++ti) {
                    const int k0 = ti * 8;
                    T_A_VKQ A;
                    const half2 * const p_even = v_col + k0;
                    const half2 * const p_odd  = v_col + n_rpairs + k0;
                    ggml_cuda_memcpy_1<16>(A.x +  0, p_even + 0);
                    ggml_cuda_memcpy_1<16>(A.x +  4, p_even + 4);
                    ggml_cuda_memcpy_1<16>(A.x +  8, p_odd  + 0);
                    ggml_cuda_memcpy_1<16>(A.x + 12, p_odd  + 4);
                    mma(VKQ_C[blk], A, kb_u[ti].b);
                }
            }
        }

        if (has_next) {
            __syncthreads(); // WAR barrier: all warps finished reading tile_V.
            if constexpr (USE_Q8) {
                lds_store_K_q8(kv_q8_reg, tile_K, tid);
            } else {
                lds_store_K_f16(kv_f16_reg, tile_K, tid);
            }
            __syncthreads(); // RAW barrier: all warps finished writing tile_K.
        }
        kb0 = next_kb0;
    }

    // ========================================================================
    // Epilogue (NP == 1, NBATCH_COMB = 16 -> 15,360 B <= tile_KV)
    // ========================================================================
    KQ_rowsum += __shfl_xor_sync(0xFFFFFFFF, KQ_rowsum, 16, WARP_SZ);
    const float inv_rs = (KQ_rowsum > 0.0f) ? (1.0f / KQ_rowsum) : 0.0f;

    __syncthreads(); // Done with tile_K/tile_V in smem.
    if (threadIdx.x < 16) {
        const int jc_cwm = threadIdx.y * COLS_PER_WARP + T_C_KQ::get_i(0);
        reinterpret_cast<float2 *>(smem)[jc_cwm * (STRIDE_COMB / 2) + NBATCH_COMB / 2] =
            make_float2(KQ_max, inv_rs);
    }

#pragma unroll
    for (int k00 = 0; k00 < DV / 2; k00 += NBATCH_COMB) {
        const int j0 = threadIdx.y * COLS_PER_WARP;
        const int jc = j0 + T_C_VKQ::get_i(0);
#pragma unroll
        for (int l = 0; l < T_C_VKQ::ne; ++l) {
            const int k = T_C_VKQ::get_j(l);
            smem[jc * STRIDE_COMB + k] = VKQ_C[k00 / T_C_VKQ::J].x[l];
        }
        __syncthreads();

        const int k_out = threadIdx.x & 15;
#pragma unroll
        for (int jc0 = 0; jc0 < NCOLS; jc0 += NWARPS * 2) {
            const int jc_dst = jc0 + threadIdx.y * 2 + (threadIdx.x >> 4);
            const int j_dst  = jc_to_j(jc_dst);
            const int c_dst  = jc_to_c(jc_dst);
            if (q_row_base + j_dst < ne01 && zt_gqa * NC2 + c_dst < gqa_ratio) {
                const float row_inv_rs =
                    reinterpret_cast<const float2 *>(smem)[jc_dst * (STRIDE_COMB / 2) + NBATCH_COMB / 2].y;
                float2 val;
                if (row_inv_rs == 0.0f) {
                    val = make_float2(0.0f, 0.0f);
                } else {
                    val = __half22float2(smem[jc_dst * STRIDE_COMB + k_out]);
                    val.x *= row_inv_rs;
                    val.y *= row_inv_rs;
                }
                dstk[((int64_t) (q_row_base + j_dst) * ne02 + c_dst) * (DV / 2) + k00 + k_out] = val;
            }
        }
        if (k00 + NBATCH_COMB < DV / 2) {
            __syncthreads();
        }
    }
#endif
}

// ============================================================================
// Runtime Switch, Metadata-Only Support Predicate & Host Launcher
// ============================================================================

bool ggml_cuda_paoai_fa_v2_on() {
    static const bool v = []() {
        const char * e = std::getenv("PAOAI_FA_V2");
        bool on = false;
        if (!e || !e[0] || (e[0] == '0' && !e[1])) {
            on = false;
        } else if (e[0] == '1' && !e[1]) {
            on = true;
        } else {
            GGML_LOG_WARN("PaoAI FA_V2: PAOAI_FA_V2 must be unset, 0 or 1 (got \"%s\"); off\n", e);
            on = false;
        }
        std::fprintf(stderr, "PaoAI FA_V2: GQA-6 RDNA3.5 D256 flash-attention: %s\n", on ? "on" : "off");
        return on;
    }();
    return v;
}

bool ggml_cuda_paoai_fa_v2_supported(int device, const ggml_tensor * dst) {
#ifndef FLASH_ATTN_AVAILABLE
    GGML_UNUSED_VARS(device, dst);
    return false;
#else
    if (!dst || !ggml_cuda_paoai_fa_v2_on()) {
        return false;
    }
    const auto & dev_info = ggml_cuda_info();
    if (device < 0 || device >= dev_info.device_count) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_RDNA3_5(dev_info.devices[device].cc)) {
        return false;
    }

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (!Q || !K || !V || dst->src[4] != nullptr || dst->src[5] != nullptr ||
        dst->src[6] != nullptr || dst->src[7] != nullptr) {
        return false;
    }
    if (ggml_get_op_params_i32(dst, 4) != 0) {
        return false;
    }

    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    std::memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    std::memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const bool is_q8  = (K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0);
    const bool is_f16 = (K->type == GGML_TYPE_F16  && V->type == GGML_TYPE_F16);
    if (!is_q8 && !is_f16) {
        return false;
    }

    if (Q->ne[0] != 256 || K->ne[0] != 256 || V->ne[0] != 256 || dst->ne[0] != 256) {
        return false;
    }
    if (Q->ne[1] < 64 || Q->ne[1] > INT32_MAX) {
        return false;
    }
    if (K->ne[1] <= 0 || K->ne[1] > INT32_MAX || V->ne[1] != K->ne[1]) {
        return false;
    }
    if (K->ne[2] <= 0 || K->ne[2] > 65535 || V->ne[2] != K->ne[2] || Q->ne[2] != 6 * K->ne[2]) {
        return false;
    }
    if (Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (dst->ne[1] != Q->ne[2] || dst->ne[2] != Q->ne[1] || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (((Q->ne[1] + 31) / 32) * K->ne[2] > INT32_MAX) {
        return false;
    }

    if (Q->nb[0] != sizeof(float) ||
        Q->nb[1] < (size_t) Q->ne[0] * sizeof(float) ||
        Q->nb[1] % 8 != 0 || Q->nb[2] % 8 != 0 || Q->view_offs % 8 != 0 ||
        Q->nb[1] > (size_t) INT32_MAX || Q->nb[2] > (size_t) INT32_MAX) {
        return false;
    }

    if (is_q8) {
        if (K->nb[0] != sizeof(block_q8_0) || V->nb[0] != sizeof(block_q8_0)) {
            return false;
        }
        if (K->nb[1] < 272 || V->nb[1] < 272) {
            return false;
        }
        if (K->nb[1] % 4 != 0 || K->nb[2] % 4 != 0 ||
            V->nb[1] % 4 != 0 || V->nb[2] % 4 != 0 ||
            K->view_offs % 4 != 0 || V->view_offs % 4 != 0) {
            return false;
        }
        if (K->nb[1] > (size_t) INT32_MAX || V->nb[1] > (size_t) INT32_MAX) {
            return false;
        }
        if ((int64_t) K->ne[1] * (int64_t) K->nb[1] > INT32_MAX ||
            (int64_t) V->ne[1] * (int64_t) V->nb[1] > INT32_MAX) {
            return false;
        }
    } else {
        if (K->nb[0] != sizeof(half) || V->nb[0] != sizeof(half)) {
            return false;
        }
        if (K->nb[1] < 512 || V->nb[1] < 512) {
            return false;
        }
        if (K->nb[1] % 16 != 0 || K->nb[2] % 16 != 0 ||
            V->nb[1] % 16 != 0 || V->nb[2] % 16 != 0 ||
            K->view_offs % 16 != 0 || V->view_offs % 16 != 0) {
            return false;
        }
        if (K->nb[1] > (size_t) INT32_MAX || V->nb[1] > (size_t) INT32_MAX) {
            return false;
        }
        if ((int64_t) K->ne[1] * (int64_t) K->nb[1] > INT32_MAX ||
            (int64_t) V->ne[1] * (int64_t) V->nb[1] > INT32_MAX) {
            return false;
        }
    }

    if (mask != nullptr) {
        if (mask->type != GGML_TYPE_F16 ||
            mask->nb[0] != sizeof(half) ||
            mask->nb[1] % 2 != 0 ||
            mask->view_offs % 2 != 0 ||
            mask->nb[1] > (size_t) INT32_MAX) {
            return false;
        }
        if (mask->ne[0] < K->ne[1] || mask->ne[1] < Q->ne[1] ||
            mask->ne[2] != 1 || mask->ne[3] != 1) {
            return false;
        }
    }

    return true;
#endif
}

void ggml_cuda_flash_attn_ext_paoai_v2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#ifndef FLASH_ATTN_AVAILABLE
    GGML_UNUSED_VARS(ctx, dst);
    GGML_ABORT("PAOAI_FA_V2 called without FLASH_ATTN_AVAILABLE");
#else
    ggml_cuda_set_device(ctx.device);

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const bool use_q8 = (K->type == GGML_TYPE_Q8_0);

    GGML_ASSERT(uintptr_t(Q->data) % 8 == 0);
    GGML_ASSERT(uintptr_t(K->data) % (use_q8 ? 4 : 16) == 0);
    GGML_ASSERT(uintptr_t(V->data) % (use_q8 ? 4 : 16) == 0);
    GGML_ASSERT(uintptr_t(dst->data) % 8 == 0);
    if (mask != nullptr) {
        GGML_ASSERT(uintptr_t(mask->data) % 2 == 0);
    }

    float scale = 1.0f;
    std::memcpy(&scale, (const float *) dst->op_params, sizeof(float));

    const int32_t ne01 = (int32_t) Q->ne[1];
    const int32_t ne02 = (int32_t) Q->ne[2];
    const int32_t nb01 = (int32_t) Q->nb[1];
    const int32_t nb02 = (int32_t) Q->nb[2];
    const int32_t ne11 = (int32_t) K->ne[1];
    const int32_t ne12 = (int32_t) K->ne[2];
    const int32_t nb11 = (int32_t) K->nb[1];
    const int64_t nb12 = (int64_t) K->nb[2];
    const int32_t nb21 = (int32_t) V->nb[1];
    const int64_t nb22 = (int64_t) V->nb[2];
    const int32_t nb31 = mask ? (int32_t) mask->nb[1] : 0;

    const int iter_j = (ne01 + paoai_fa_v2_ns::NC1 - 1) / paoai_fa_v2_ns::NC1;
    const int iter_k = (ne11 + paoai_fa_v2_ns::NBATCH_FA - 1) / paoai_fa_v2_ns::NBATCH_FA;

    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<uint8_t> tile_state_buf;
    const uint8_t * tile_state_ptr = nullptr;
    if (mask != nullptr) {
        uint8_t * ts = tile_state_buf.alloc(ctx.pool(), (size_t) iter_j * (size_t) iter_k);
        const int32_t stride_mask = nb31 / (int32_t) sizeof(half);
        const dim3 meta_grid(iter_j, (iter_k + 7) / 8, 1);
        const dim3 meta_block(192, 1, 1);
        const ggml_cuda_kernel_launch_params meta_params(meta_grid, meta_block, 0, stream);
        ggml_cuda_kernel_launch(
            paoai_fa_v2_mask_meta_kernel, meta_params,
            reinterpret_cast<const half *>(mask->data), ts, ne01, ne11, stride_mask, iter_k);
        tile_state_ptr = ts;
    }

    constexpr size_t shmem = paoai_fa_v2_ns::shared_mem_bytes();
    const int gqa_ratio    = ne02 / ne12;
    const int ntiles_z_gqa = (gqa_ratio + paoai_fa_v2_ns::NC2 - 1) / paoai_fa_v2_ns::NC2;
    const int ntiles_dst   = iter_j * ntiles_z_gqa * ne12;
    const dim3 grid(ntiles_dst, 1, 1);
    const dim3 block(paoai_fa_v2_ns::WARP_SZ, paoai_fa_v2_ns::NWARPS, 1);
    const ggml_cuda_kernel_launch_params attn_params(grid, block, shmem, stream);

    GGML_ASSERT(ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES);
    if (use_q8) {
        static bool shmem_raised[GGML_CUDA_MAX_DEVICES] = { false };
        if (!shmem_raised[ctx.device]) {
            CUDA_CHECK(cudaFuncSetAttribute(
                reinterpret_cast<const void *>(paoai_fa_v2_kernel<true>),
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(shmem)));
            shmem_raised[ctx.device] = true;
        }
        ggml_cuda_kernel_launch(
            paoai_fa_v2_kernel<true>, attn_params,
            reinterpret_cast<const char *>(Q->data),
            reinterpret_cast<const char *>(K->data),
            reinterpret_cast<const char *>(V->data),
            mask ? reinterpret_cast<const char *>(mask->data) : nullptr,
            tile_state_ptr,
            reinterpret_cast<float *>(dst->data),
            scale, ne01, ne02, nb01, nb02, ne11, ne12, nb11, nb12, nb21, nb22, nb31);
    } else {
        static bool shmem_raised[GGML_CUDA_MAX_DEVICES] = { false };
        if (!shmem_raised[ctx.device]) {
            CUDA_CHECK(cudaFuncSetAttribute(
                reinterpret_cast<const void *>(paoai_fa_v2_kernel<false>),
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(shmem)));
            shmem_raised[ctx.device] = true;
        }
        ggml_cuda_kernel_launch(
            paoai_fa_v2_kernel<false>, attn_params,
            reinterpret_cast<const char *>(Q->data),
            reinterpret_cast<const char *>(K->data),
            reinterpret_cast<const char *>(V->data),
            mask ? reinterpret_cast<const char *>(mask->data) : nullptr,
            tile_state_ptr,
            reinterpret_cast<float *>(dst->data),
            scale, ne01, ne02, nb01, nb02, ne11, ne12, nb11, nb12, nb21, nb22, nb31);
    }
#endif
}

#endif // defined(GGML_USE_HIP)
