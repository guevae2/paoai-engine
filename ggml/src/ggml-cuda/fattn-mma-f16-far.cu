#include "common.cuh"
#include "mma.cuh"
#include "fattn-common.cuh"
#include "convert.cuh"

#include <cstdlib>
#include <cstring>

using namespace ggml_cuda_mma;

static constexpr float PAOAI_LOG2E              = 1.44269504088896340736f;
static constexpr float PAOAI_FATTN_MAX_OFF_LOG2 = 3.0f;
static constexpr float PAOAI_SOFTMAX_FTZ_LOG2   = -28.8539008f; // -20.0f * LOG2E

#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
using FA_T_A_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>;
using FA_T_B_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>;
using FA_T_C_KQ  = tile<16, 16, float, DATA_LAYOUT_I_MAJOR>;
using FA_T_A_VKQ = tile<32,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>;
using FA_T_A_V16 = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>;
using FA_T_B_VKQ = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>;
using FA_T_C_VKQ = tile<16, 16, float, DATA_LAYOUT_I_MAJOR>;
#endif


// ============================================================================
// L11.4: Software-Pipelined 2-Barrier Zero-Spill RDNA3.5 WMMA FlashAttention V2
//   - Explicit k_buf[2] / v_buf[2] register prefetching overlapped under WMMAs
//   - 2 barriers/tile (down from 3), 0 exposed global_load_b128 stalls
//   - Pre-transposed V into swizzle_vt_h2 tile_Vt (0 v_mov_b16, 0 ds_load_2addr)
//   - Packed half2 fast_get_half2_rdna3 + optional v_exp_f32 (FAST_EXP)
// Controlled by PAOAI_T218_FA_V2=0|1|2|3|4|5 (default 0 = V1 exact rollback)
// ============================================================================

static int paoai_t218_fa_v2_mode() {
    static const int v = []() {
        const char * e = std::getenv("PAOAI_T218_FA_V2");
        return (e && e[0]) ? std::atoi(e) : 2;
    }();
    return v;
}

// ============================================================================
// L11.6: Hybrid Prefill FlashAttention (PAOAI_T218_FA_Q8_PREFILL=1 default, 0=rollback)
//   - fa_barrier<true>() (s_waitcnt lgkmcnt(0); s_barrier, 0 buffer_gl0_inv) on far_v2 & swa_v2
//   - Direct-Q8_0 zero-spill swa_v2_q8 (eliminates SWA to_fp16 + 24B scratch spill)
// ============================================================================
static int paoai_t218_fa_q8_prefill_mode() {
    static const int v = []() {
        const char * e = std::getenv("PAOAI_T218_FA_Q8_PREFILL");
        return (e && e[0]) ? std::atoi(e) : 1;
    }();
    return v;
}

// ============================================================================
// L11.10: Direct-Q8_0 SWA Verify FlashAttention (PAOAI_T218_FA_Q8_SWA_VERIFY)
//   1 = on (default, n_splits=10 -> 80 CTAs = 2 full 40-CU waves), 0 = rollback to F16 dequant + kvmin
// ============================================================================
static int paoai_t218_fa_q8_swa_verify_mode() {
    static const int v = []() {
        const char * e = std::getenv("PAOAI_T218_FA_Q8_SWA_VERIFY");
        return (e && e[0]) ? std::atoi(e) : 1;
    }();
    return v;
}

// ============================================================================
// L11.16: Global Direct-Q8_0 Verify FlashAttention V2 (PAOAI_T218_FA_Q8_VERIFY_V2)
//   0 = L11.15 baseline WMMA global verify (rollback switch)
//   1 = Upgraded zero-spill WMMA global (batched Q8_0 loads + fa_barrier<true> gl0_inv=0,
//       wave-aligned n_splits = use_bm16 ? 40 : 32 at ne11 >= 8192) [default ON]
// ============================================================================
int ggml_cuda_t218_fa_q8_verify_v2_mode() {
    static const int v = []() {
        const char * e = std::getenv("PAOAI_T218_FA_Q8_VERIFY_V2");
        return (e && e[0]) ? std::atoi(e) : 1;
    }();
    return v;
}

// ============================================================================
// L11.12: Double-Buffered GQA=3 Q-in-Register Prefill FlashAttention
//   0 = rollback (L11.10: far_v2 + swa_v2_q8/swa_v2) [default during dev/ABBA]
//   1 = Global F16 DB GQA=3 (NTT=8 REV=true deep / NTT=4 shallow) + control SWA
//   2 = Mode 1 + SWA DB GQA=3 (NTT=4, Direct-Q8_0 & F16, vectorized float4 epilogue)
//   3 = Mode 2 + Global Direct-Q8_0 DB GQA=3 (NTT=8 REV=true, 0 Global dequant)
//   4 = Mode 1 with REV=false (ablation toggle for REV=true impact)
//   5 = Mode 2 with NTT=4 Global (ablation toggle for NTT=8 vs NTT=4)
//   PAOAI_T218_FA_DB_BUG=1 = planted negative control (caught by unit/parity tests)
// ============================================================================
static int paoai_t218_fa_db_gqa3_mode() {
    static const int v = []() {
        const char * e = std::getenv("PAOAI_T218_FA_DB_GQA3");
        return (e && e[0]) ? std::atoi(e) : 3;
    }();
    return v;
}

static int paoai_t218_fa_db_bug_mode() {
    static const int v = []() {
        const char * e = std::getenv("PAOAI_T218_FA_DB_BUG");
        return (e && e[0]) ? std::atoi(e) : 0;
    }();
    return v;
}

static int paoai_t218_fa_db_splits() {
    static const int v = []() {
        const char * e = std::getenv("PAOAI_T218_FA_DB_SPLITS");
        return (e && e[0]) ? std::atoi(e) : -1;
    }();
    return v;
}

static int compute_fa_db_splits(int ne01, int ne11, int ntiles_q, int ne12) {
    const int forced = paoai_t218_fa_db_splits();
    if (forced >= 0) {
        if (forced <= 1 || ne11 - ne01 < 16384 || ne01 < 64) return 1;
        return forced > 8 ? 8 : forced;
    }
    if (ne01 < 64 || ne11 - ne01 < 16384) return 1;
    const int base_blocks = ntiles_q * ne12;
    if (base_blocks <= 160 && (base_blocks % 20) != 0) {
        return 2; // R2 live-box-loop: sp=2 beats sp=5 at 64K (1395 vs 1387) & matches 128K (1097) with 2.5x less scratch
    }
    return 1;
}

template <bool LDS_BARR>
static __device__ __forceinline__ void fa_barrier() {
    if constexpr (LDS_BARR) {
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
        __syncthreads();
#endif
    } else {
        __syncthreads();
    }
}


#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
template <bool FAST_EXP>
static __device__ __forceinline__ float fa_exp2(float x) {
    if constexpr (FAST_EXP) {
#if defined(__HIP_DEVICE_COMPILE__)
        float r;
        asm("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
        return r;
#else
        return exp2f(x);
#endif
    } else {
        return exp2f(x);
    }
}

template <int BN>
static __device__ __forceinline__ uint32_t swizzle_vt_h2(const uint32_t d, const uint32_t col_h2) {
    constexpr uint32_t stride_vt = BN / 2;
    constexpr uint32_t mask = (stride_vt / 4) - 1; // 3 for BN=32
    const uint32_t grp = ((d >> 1) ^ (d >> 3)) & mask;
    return d * stride_vt + (col_h2 ^ (grp << 2));
}

static __device__ __forceinline__ FA_T_B_VKQ fast_get_half2_rdna3(const FA_T_C_KQ & tile_float) {
    FA_T_B_VKQ ret;
    const int lane_hi = threadIdx.x >> 4;
    int u[4], p[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const half2 h = make_half2(tile_float.x[2 * k + 0], tile_float.x[2 * k + 1]);
        u[k] = *reinterpret_cast<const int *>(&h);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        p[k] = ggml_cuda_shfl_xor(u[k], 16, 32);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int ev = lane_hi ? p[k] : u[k];
        const int od = lane_hi ? u[k] : p[k];
        const half2 h_ev = *reinterpret_cast<const half2 *>(&ev);
        const half2 h_od = *reinterpret_cast<const half2 *>(&od);
        ret.x[2 * k + 0] = __lows2half2(h_ev, h_od);
        ret.x[2 * k + 1] = __highs2half2(h_ev, h_od);
    }
    return ret;
}

template <int BN, int NWARPS, bool CHECK_BOUNDS>
static __device__ __forceinline__ void prefetch_K_v2(
        const half2 * __restrict__ K_tile_base,
        uint4                      k_buf[(BN * 16) / (NWARPS * 32)],
        const int32_t s11,
        const int     k_sup,
        const int     tid) {
    constexpr int nthreads = NWARPS * 32;
    constexpr int n_iters  = (BN * 16) / nthreads;
#pragma unroll
    for (int it = 0; it < n_iters; ++it) {
        const int idx  = tid + it * nthreads;
        const int row  = idx >> 4;
        const int d2   = (idx & 15) << 2;
        if constexpr (CHECK_BOUNDS) {
            k_buf[it] = (row < k_sup)
                ? *reinterpret_cast<const uint4 *>(K_tile_base + int64_t(row) * s11 + d2)
                : make_uint4(0u, 0u, 0u, 0u);
        } else {
            k_buf[it] = *reinterpret_cast<const uint4 *>(K_tile_base + int64_t(row) * s11 + d2);
        }
    }
}

template <int BN, int NWARPS>
static __device__ __forceinline__ void store_K_v2(
        const uint4   k_buf[(BN * 16) / (NWARPS * 32)],
        half2       * __restrict__ tile_K,
        const int     tid) {
    constexpr int nthreads = NWARPS * 32;
    constexpr int n_iters  = (BN * 16) / nthreads;
#pragma unroll
    for (int it = 0; it < n_iters; ++it) {
        const int idx  = tid + it * nthreads;
        const int row  = idx >> 4;
        const int d2   = (idx & 15) << 2;
        const uint32_t off = swizzle<64, half2>(uint32_t(row * 64 + d2), uint32_t(row));
        *reinterpret_cast<uint4 *>(tile_K + off) = k_buf[it];
    }
}

template <int BN, int NWARPS, bool CHECK_BOUNDS>
static __device__ __forceinline__ void prefetch_V_v2(
        const half2 * __restrict__ V_tile_base,
        uint4                      v_buf[BN / (NWARPS * 2)],
        const int32_t s21,
        const int     k_sup,
        const int     wid,
        const int     lane) {
    constexpr int n_iters = BN / (NWARPS * 2);
    const int half_id = lane >> 4;
    const int c       = lane & 15;
#pragma unroll
    for (int it = 0; it < n_iters; ++it) {
        const int r0 = wid * 2 + it * (NWARPS * 2);
        const int r  = r0 + half_id;
        if constexpr (CHECK_BOUNDS) {
            v_buf[it] = (r < k_sup)
                ? *reinterpret_cast<const uint4 *>(V_tile_base + int64_t(r) * s21 + c * 4)
                : make_uint4(0u, 0u, 0u, 0u);
        } else {
            v_buf[it] = *reinterpret_cast<const uint4 *>(V_tile_base + int64_t(r) * s21 + c * 4);
        }
    }
}

template <int BN, int NWARPS>
static __device__ __forceinline__ void transpose_store_V_v2(
        const uint4   v_buf[BN / (NWARPS * 2)],
        half2       * __restrict__ tile_Vt,
        const int     wid,
        const int     lane) {
    constexpr int n_iters = BN / (NWARPS * 2);
    const int half_id = lane >> 4;
    const int c       = lane & 15;
    const int d0      = c * 8 + half_id * 4;
#pragma unroll
    for (int it = 0; it < n_iters; ++it) {
        const int r0 = wid * 2 + it * (NWARPS * 2);
        const uint4 v_vec = v_buf[it];
        const int send0 = static_cast<int>(half_id ? v_vec.x : v_vec.z);
        const int send1 = static_cast<int>(half_id ? v_vec.y : v_vec.w);
        const int keep0 = static_cast<int>(half_id ? v_vec.z : v_vec.x);
        const int keep1 = static_cast<int>(half_id ? v_vec.w : v_vec.y);

        const int recv0 = ggml_cuda_shfl_xor(send0, 16, 32);
        const int recv1 = ggml_cuda_shfl_xor(send1, 16, 32);

        const int a0 = half_id ? recv0 : keep0;
        const int b0 = half_id ? keep0 : recv0;
        const int a1 = half_id ? recv1 : keep1;
        const int b1 = half_id ? keep1 : recv1;

        const half2 h_a0 = *reinterpret_cast<const half2 *>(&a0);
        const half2 h_b0 = *reinterpret_cast<const half2 *>(&b0);
        const half2 h_a1 = *reinterpret_cast<const half2 *>(&a1);
        const half2 h_b1 = *reinterpret_cast<const half2 *>(&b1);

        const uint32_t col_h2 = uint32_t(r0 >> 1);
        tile_Vt[swizzle_vt_h2<BN>(uint32_t(d0 + 0), col_h2)] = __lows2half2(h_a0, h_b0);
        tile_Vt[swizzle_vt_h2<BN>(uint32_t(d0 + 1), col_h2)] = __highs2half2(h_a0, h_b0);
        tile_Vt[swizzle_vt_h2<BN>(uint32_t(d0 + 2), col_h2)] = __lows2half2(h_a1, h_b1);
        tile_Vt[swizzle_vt_h2<BN>(uint32_t(d0 + 3), col_h2)] = __highs2half2(h_a1, h_b1);
    }
}

template <int BN>
static __device__ __forceinline__ void load_Vt_tile_b128(
        FA_T_A_V16 & A_v,
        const half2 * __restrict__ tile_Vt,
        const int i16,
        const int ib) {
    const uint32_t d = uint32_t(i16 * 16 + (threadIdx.x & 15));
    const uint32_t c = uint32_t(ib * 8);
    ggml_cuda_memcpy_1<16>(A_v.x + 0, tile_Vt + swizzle_vt_h2<BN>(d, c + 0));
    ggml_cuda_memcpy_1<16>(A_v.x + 4, tile_Vt + swizzle_vt_h2<BN>(d, c + 4));
}
#endif

template <int BM, int BN, int NWARPS, bool ALIAS_KV, int OCCUPANCY, bool Q_IN_LDS = true, bool FAST_EXP = true, bool LDS_BARR = false>
__launch_bounds__(NWARPS * 32, OCCUPANCY)
static __global__ void flash_attn_ext_f16_far_v2_kernel(
        const float2 * __restrict__ Q_ptr,
        const half2  * __restrict__ K_ptr,
        const half2  * __restrict__ V_ptr,
        const float  * __restrict__ sinks_ptr,
        float2       * __restrict__ dst_ptr,
        const float    scale,
        const int32_t  ne01,
        const int32_t  ne02,
        const int32_t  ne11,
        const int32_t  ne12,
        const int32_t  s01,
        const int32_t  s02,
        const int32_t  s11,
        const int32_t  s12,
        const int32_t  s21,
        const int32_t  s22,
        const fattn_bias_indexed bias,
        const uint32_t sinks_stride) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    constexpr int warp_size      = 32;
    constexpr int DKQ            = 128;
    constexpr int DV             = 128;
    constexpr int stride_tile_KV = DKQ / 2;
    constexpr int ntiles_bn      = BN / 16;

    const int gqa_ratio = ne02 / ne12;
    const int ntiles_q  = (ne01 + BM - 1) / BM;
    const int z_kv      = blockIdx.y;
    const int g         = blockIdx.x / ntiles_q;
    const int jt        = blockIdx.x % ntiles_q;
    const int h         = z_kv * gqa_ratio + g;

    const float2 * __restrict__ Q_h = Q_ptr + int64_t(h) * s02;
    const half2  * __restrict__ K_h = K_ptr + int64_t(z_kv) * s12;
    const half2  * __restrict__ V_h = V_ptr + int64_t(z_kv) * s22;

    extern __shared__ half2 smem[];
    half2 * tile_Q  = smem;
    half2 * tile_K  = Q_IN_LDS ? (smem + BM * stride_tile_KV) : smem;
    half2 * tile_Vt = ALIAS_KV ? tile_K : (tile_K + BN * stride_tile_KV);

    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int tid  = wid * warp_size + lane;

    const int j0_w     = wid * 16;
    const int my_j     = j0_w + (lane & 15);
    const int my_q     = jt * BM + my_j;
    const bool my_valid = (my_q < ne01);

    const float scale_log2 = scale * PAOAI_LOG2E;
    FA_T_B_KQ Q_reg[Q_IN_LDS ? 1 : 8];
    if constexpr (Q_IN_LDS) {
        for (int j0 = 0; j0 < BM; j0 += NWARPS) {
            const int j = j0 + wid;
            const int q = jt * BM + j;
            if (q < ne01) {
#pragma unroll
                for (int k0 = 0; k0 < DKQ / 2; k0 += warp_size) {
                    const int k = k0 + lane;
                    const float2 tmp = Q_h[int64_t(q) * s01 + k];
                    tile_Q[swizzle<stride_tile_KV, half2>(uint32_t(j * stride_tile_KV + k), uint32_t(j))] = make_half2(tmp.x * scale_log2, tmp.y * scale_log2);
                }
            } else {
#pragma unroll
                for (int k0 = 0; k0 < DKQ / 2; k0 += warp_size) {
                    const int k = k0 + lane;
                    tile_Q[swizzle<stride_tile_KV, half2>(uint32_t(j * stride_tile_KV + k), uint32_t(j))] = make_half2(0.0f, 0.0f);
                }
            }
        }
    } else {
        if (my_valid) {
            const float2 * __restrict__ Q_row = Q_h + int64_t(my_q) * s01;
#pragma unroll
            for (int k0 = 0; k0 < 8; ++k0) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const float2 tmp = Q_row[k0 * 8 + l];
                    Q_reg[k0].x[l] = make_half2(tmp.x * scale_log2, tmp.y * scale_log2);
                }
            }
        } else {
#pragma unroll
            for (int k0 = 0; k0 < 8; ++k0) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    Q_reg[k0].x[l] = make_half2(0.0f, 0.0f);
                }
            }
        }
    }

    __shared__ int32_t s_q_pos[BM];
    const int32_t k_contig = bias.bias_idxs[4 + int64_t(bias.n_streams) * bias.n_keys + 2 * bias.n_tokens_total];
    if (tid < BM) {
        const int q = jt * BM + tid;
        const int32_t * q_pos_ptr = bias.bias_idxs + 4 + bias.n_keys;
        s_q_pos[tid] = (q < ne01) ? q_pos_ptr[q] : -1;
    }
    fa_barrier<LDS_BARR>();

    const fattn_bias_indexed head_bias = bias.for_head(0, h);

    FA_T_C_VKQ VKQ_C[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int l = 0; l < FA_T_C_VKQ::ne; ++l) {
            VKQ_C[i].x[l] = 0.0f;
        }
    }
    float KQ_max      = -FLT_MAX / 2.0f;
    float KQ_rowsum   = 0.0f;
    float my_far_bias = 0.0f;

    int32_t tile_q_min = INT32_MAX;
    int32_t tile_q_max = -1;
#pragma unroll 1
    for (int jj = 0; jj < BM; ++jj) {
        const int32_t qp = s_q_pos[jj];
        if (qp >= 0) {
            tile_q_min = min(tile_q_min, qp);
            tile_q_max = max(tile_q_max, qp);
        }
    }
    const int32_t my_q_pos = my_valid ? s_q_pos[my_j] : -1;
    const size_t  elem_sz  = head_bias.is_f16 ? sizeof(half) : sizeof(float);
    const void  * my_bias_row = my_valid
        ? (const char *) head_bias.bias + int64_t(my_q) * head_bias.query_stride * elem_sz
        : nullptr;
    if (my_valid) {
        my_far_bias = head_bias.load_val(my_bias_row, head_bias.rel_extent);
    }

    const int k_valid_end = (tile_q_max >= 0) ? min(k_contig, tile_q_max + 1) : 0;
    const int k_far_raw   = (tile_q_min != INT32_MAX && tile_q_min > head_bias.rel_extent)
        ? min(k_valid_end, tile_q_min - head_bias.rel_extent) : 0;
    const int n_far_tiles = k_far_raw / BN;
    const int k_far_end   = n_far_tiles * BN;

    const half2 * K_cur = K_h;
    const half2 * V_cur = V_h;
    const int64_t k_step = int64_t(BN) * s11;
    const int64_t v_step = int64_t(BN) * s21;

    // =========================================================================
    // HOT LOOP 1: 2-Barrier Double-Prefetched Far Unmasked Zero-Bias Tiles
    // =========================================================================
    uint4 k_buf[(BN * 16) / (NWARPS * 32)];
    uint4 v_buf[BN / (NWARPS * 2)];
    if (n_far_tiles > 0) {
        prefetch_K_v2<BN, NWARPS, false>(K_cur, k_buf, s11, BN, tid);
        store_K_v2<BN, NWARPS>(k_buf, tile_K, tid);
        fa_barrier<LDS_BARR>();
    }

#pragma unroll 1
    for (int kb0 = 0; kb0 < n_far_tiles; ++kb0) {
        // 1. Issue BOTH V[kb0] global_load_b128s BEFORE the 16 QK^T WMMAs!
        prefetch_V_v2<BN, NWARPS, false>(V_cur, v_buf, s21, BN, wid, lane);
        __builtin_amdgcn_sched_barrier(0);

        // 2. 16x QK^T WMMAs reading tile_K (overlaps V[kb0] memory latency!)
        FA_T_C_KQ KQ_C[ntiles_bn];
#pragma unroll
        for (int ib = 0; ib < ntiles_bn; ++ib) {
#pragma unroll
            for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                KQ_C[ib].x[l] = 0.0f;
            }
        }
#pragma unroll
        for (int k0 = 0; k0 < 8; ++k0) {
            FA_T_B_KQ Q_k;
            if constexpr (Q_IN_LDS) {
                load_ldmatrix_swizzled<stride_tile_KV>(Q_k, tile_Q, j0_w * stride_tile_KV + k0 * 8);
            } else {
                Q_k = Q_reg[k0];
            }
#pragma unroll
            for (int ib = 0; ib < ntiles_bn; ++ib) {
                FA_T_A_KQ K_A;
                load_ldmatrix_swizzled<stride_tile_KV>(K_A, tile_K, (ib * 16) * stride_tile_KV + k0 * 8);
                mma(KQ_C[ib], K_A, Q_k);
            }
            if constexpr (!Q_IN_LDS) { __builtin_amdgcn_sched_barrier(0); }
        }

        // 3. Online softmax (continues hiding V[kb0] memory latency!)
        float KQ_max_new = KQ_max;
#pragma unroll
        for (int ib = 0; ib < ntiles_bn; ++ib) {
#pragma unroll
            for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                KQ_max_new = fmaxf(KQ_max_new, KQ_C[ib].x[l] + PAOAI_FATTN_MAX_OFF_LOG2);
            }
        }
        KQ_max_new = fmaxf(KQ_max_new, ggml_cuda_shfl_xor(KQ_max_new, 16, warp_size));

        float KQ_rowsum_add = 0.0f;
#pragma unroll
        for (int ib = 0; ib < ntiles_bn; ++ib) {
#pragma unroll
            for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                const float p = fa_exp2<FAST_EXP>(KQ_C[ib].x[l] - KQ_max_new);
                KQ_C[ib].x[l] = p;
                KQ_rowsum_add += p;
            }
        }

        if (KQ_max_new > KQ_max) {
            const float KQ_max_diff  = KQ_max - KQ_max_new;
            const float KQ_max_scale = (KQ_max_diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? fa_exp2<FAST_EXP>(KQ_max_diff) : 0.0f;
            KQ_max = KQ_max_new;
            KQ_rowsum = KQ_max_scale * KQ_rowsum + KQ_rowsum_add;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int l = 0; l < FA_T_C_VKQ::ne; ++l) {
                    VKQ_C[i].x[l] *= KQ_max_scale;
                }
            }
        } else {
            KQ_rowsum += KQ_rowsum_add;
        }

        // 4. Transpose & store V[kb0] into tile_Vt, then Barrier A!
        transpose_store_V_v2<BN, NWARPS>(v_buf, tile_Vt, wid, lane);
        fa_barrier<LDS_BARR>();

        // 5. Issue BOTH K[kb0+1] global_load_b128s BEFORE the 16 PV WMMAs!
        const bool has_next = (kb0 + 1 < n_far_tiles);
        if (has_next) {
            prefetch_K_v2<BN, NWARPS, false>(K_cur + k_step, k_buf, s11, BN, tid);
        }
        __builtin_amdgcn_sched_barrier(0);

        // 6. 16x PV WMMAs reading tile_Vt (overlaps K[kb0+1] memory latency!)
#pragma unroll
        for (int ib = 0; ib < ntiles_bn; ++ib) {
            const FA_T_B_VKQ B_ib = fast_get_half2_rdna3(KQ_C[ib]);
#pragma unroll
            for (int i16 = 0; i16 < DV / 16; ++i16) {
                FA_T_A_V16 A_v;
                load_Vt_tile_b128<BN>(A_v, tile_Vt, i16, ib);
                mma(VKQ_C[i16], A_v, B_ib);
                if constexpr (!Q_IN_LDS) { __builtin_amdgcn_sched_barrier(0); }
            }
        }

        // 7. Store K[kb0+1] into tile_K (tile_K already free since Barrier A!), then Barrier B!
        if (has_next) {
            store_K_v2<BN, NWARPS>(k_buf, tile_K, tid);
        }
        fa_barrier<LDS_BARR>();

        K_cur += k_step;
        V_cur += v_step;
    }

    // =========================================================================
    // LOOP 2: Near + Causal Boundary Tail (cold, #pragma unroll 1)
    // =========================================================================
#pragma unroll 1
    for (int k_VKQ_0 = k_far_end; k_VKQ_0 < k_valid_end; k_VKQ_0 += BN) {
        const int k_VKQ_sup = min(BN, k_valid_end - k_VKQ_0);

        prefetch_K_v2<BN, NWARPS, true>(K_h + int64_t(k_VKQ_0) * s11, k_buf, s11, k_VKQ_sup, tid);
        store_K_v2<BN, NWARPS>(k_buf, tile_K, tid);
        fa_barrier<LDS_BARR>();

        prefetch_V_v2<BN, NWARPS, true>(V_h + int64_t(k_VKQ_0) * s21, v_buf, s21, k_VKQ_sup, wid, lane);
        __builtin_amdgcn_sched_barrier(0);

        FA_T_C_KQ KQ_C[ntiles_bn];
#pragma unroll
        for (int ib = 0; ib < ntiles_bn; ++ib) {
#pragma unroll
            for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                KQ_C[ib].x[l] = 0.0f;
            }
        }
#pragma unroll
        for (int k0 = 0; k0 < 8; ++k0) {
            FA_T_B_KQ Q_k;
            if constexpr (Q_IN_LDS) {
                load_ldmatrix_swizzled<stride_tile_KV>(Q_k, tile_Q, j0_w * stride_tile_KV + k0 * 8);
            } else {
                Q_k = Q_reg[k0];
            }
#pragma unroll
            for (int ib = 0; ib < ntiles_bn; ++ib) {
                FA_T_A_KQ K_A;
                load_ldmatrix_swizzled<stride_tile_KV>(K_A, tile_K, (ib * 16) * stride_tile_KV + k0 * 8);
                mma(KQ_C[ib], K_A, Q_k);
            }
            if constexpr (!Q_IN_LDS) { __builtin_amdgcn_sched_barrier(0); }
        }

        float KQ_max_new = KQ_max;
#pragma unroll
        for (int ib = 0; ib < ntiles_bn; ++ib) {
#pragma unroll
            for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                const int i_local = ib * 16 + FA_T_C_KQ::get_j(l);
                const int kv_idx  = k_VKQ_0 + i_local;
                if (my_valid && i_local < k_VKQ_sup && kv_idx <= my_q_pos) {
                    const int dist = my_q_pos - kv_idx;
                    if (dist < head_bias.rel_extent) {
                        const float b = head_bias.load_val(my_bias_row, dist);
                        KQ_C[ib].x[l] += (b - my_far_bias) * PAOAI_LOG2E;
                    }
                    KQ_max_new = fmaxf(KQ_max_new, KQ_C[ib].x[l] + PAOAI_FATTN_MAX_OFF_LOG2);
                } else {
                    KQ_C[ib].x[l] = -INFINITY;
                }
            }
        }
        KQ_max_new = fmaxf(KQ_max_new, ggml_cuda_shfl_xor(KQ_max_new, 16, warp_size));

        float KQ_rowsum_add = 0.0f;
#pragma unroll
        for (int ib = 0; ib < ntiles_bn; ++ib) {
#pragma unroll
            for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                const float v = KQ_C[ib].x[l];
                const float p = (v > -FLT_MAX / 4.0f) ? fa_exp2<FAST_EXP>(v - KQ_max_new) : 0.0f;
                KQ_C[ib].x[l] = p;
                KQ_rowsum_add += p;
            }
        }

        if (KQ_max_new > KQ_max) {
            const float KQ_max_diff  = KQ_max - KQ_max_new;
            const float KQ_max_scale = (KQ_max_diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? fa_exp2<FAST_EXP>(KQ_max_diff) : 0.0f;
            KQ_max = KQ_max_new;
            KQ_rowsum = KQ_max_scale * KQ_rowsum + KQ_rowsum_add;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int l = 0; l < FA_T_C_VKQ::ne; ++l) {
                    VKQ_C[i].x[l] *= KQ_max_scale;
                }
            }
        } else {
            KQ_rowsum += KQ_rowsum_add;
        }

        transpose_store_V_v2<BN, NWARPS>(v_buf, tile_Vt, wid, lane);
        fa_barrier<LDS_BARR>();

#pragma unroll
        for (int ib = 0; ib < ntiles_bn; ++ib) {
            const FA_T_B_VKQ B_ib = fast_get_half2_rdna3(KQ_C[ib]);
#pragma unroll
            for (int i16 = 0; i16 < DV / 16; ++i16) {
                FA_T_A_V16 A_v;
                load_Vt_tile_b128<BN>(A_v, tile_Vt, i16, ib);
                mma(VKQ_C[i16], A_v, B_ib);
                if constexpr (!Q_IN_LDS) { __builtin_amdgcn_sched_barrier(0); }
            }
        }
        fa_barrier<LDS_BARR>();
    }

    KQ_rowsum += ggml_cuda_shfl_xor(KQ_rowsum, 16, warp_size);

    if (sinks_ptr && my_valid) {
        const float raw_sink     = sinks_ptr[h + int64_t(my_q) * sinks_stride];
        const float sink         = (raw_sink - my_far_bias) * PAOAI_LOG2E;
        const float KQ_max_new   = fmaxf(KQ_max, sink);
        const float KQ_max_diff  = KQ_max - KQ_max_new;
        const float KQ_max_scale = (KQ_max_diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? fa_exp2<FAST_EXP>(KQ_max_diff) : 0.0f;
        const float KQ_max_add   = fa_exp2<FAST_EXP>(sink - KQ_max_new);
        KQ_rowsum = KQ_max_scale * KQ_rowsum + KQ_max_add;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int l = 0; l < FA_T_C_VKQ::ne; ++l) {
                VKQ_C[i].x[l] *= KQ_max_scale;
            }
        }
    }

    if (my_valid) {
        float * dst_row_f = reinterpret_cast<float *>(dst_ptr + (int64_t(my_q) * ne02 + h) * (DV / 2));
        const int lane_hi = lane >> 4;
#pragma unroll
        for (int i16 = 0; i16 < DV / 16; ++i16) {
#pragma unroll
            for (int l = 0; l < FA_T_C_VKQ::ne; ++l) {
                const int d = i16 * 16 + 2 * l + lane_hi;
                dst_row_f[d] = fattn_normalize(VKQ_C[i16].x[l], KQ_rowsum);
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, sinks_ptr, dst_ptr, scale, ne01, ne02, ne11, ne12, s01, s02, s11, s12, s21, s22, bias, sinks_stride);
    NO_DEVICE_CODE;
#endif
}

template <int BM, int BN, int NWARPS, bool ALIAS_KV, int OCCUPANCY, bool Q_IN_LDS = true, bool FAST_EXP = true, bool LDS_BARR = false>
static void launch_fattn_far_v2_impl(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        const half2 * K_h2, size_t nb11, size_t nb12,
        const half2 * V_h2, size_t nb21, size_t nb22,
        float scale,
        const fattn_bias_indexed & bias_info,
        uint32_t sinks_stride) {
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * sinks = dst->src[4];

    const int32_t ne01      = (int32_t) Q->ne[1];
    const int32_t ne02      = (int32_t) Q->ne[2];
    const int32_t ne11      = (int32_t) K->ne[1];
    const int32_t ne12      = (int32_t) K->ne[2];
    const int32_t gqa_ratio = ne02 / ne12;
    const int32_t ntiles_q  = (ne01 + BM - 1) / BM;

    const size_t smem_Q  = Q_IN_LDS ? (size_t(BM) * 64 * sizeof(half2)) : 0;
    const size_t smem_KV = size_t(ALIAS_KV ? 1 : 2) * size_t(BN) * 64 * sizeof(half2);
    const size_t nbytes_shared = smem_Q + smem_KV;
    auto kernel = flash_attn_ext_f16_far_v2_kernel<BM, BN, NWARPS, ALIAS_KV, OCCUPANCY, Q_IN_LDS, FAST_EXP, LDS_BARR>;
    const int dev_id = ggml_cuda_get_device();
    static bool smem_raised_v2[GGML_CUDA_MAX_DEVICES] = {false};
    if (!smem_raised_v2[dev_id] && nbytes_shared > 48 * 1024) {
        CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void *>(kernel), cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes_shared));
        smem_raised_v2[dev_id] = true;
    }

    const dim3 blocks(ntiles_q * gqa_ratio, ne12, 1);
    const dim3 threads(32, NWARPS, 1);

    kernel<<<blocks, threads, nbytes_shared, ctx.stream()>>>(
        (const float2 *) Q->data,
        K_h2,
        V_h2,
        sinks ? (const float *) sinks->data : nullptr,
        (float2 *) dst->data,
        scale,
        ne01, ne02, ne11, ne12,
        int32_t(Q->nb[1] / sizeof(float2)),
        int32_t(Q->nb[2] / sizeof(float2)),
        int32_t(nb11 / sizeof(half2)),
        int32_t(nb12 / sizeof(half2)),
        int32_t(nb21 / sizeof(half2)),
        int32_t(nb22 / sizeof(half2)),
        bias_info,
        sinks_stride
    );
    CUDA_CHECK(cudaGetLastError());
}

template <int BM, int BN, int NWARPS, bool ALIAS_KV, int OCCUPANCY, bool Q_IN_LDS = true, bool FAST_EXP = true, bool LDS_BARR = false>
static __global__ __launch_bounds__(32 * NWARPS, OCCUPANCY) void flash_attn_ext_f16_swa_v2_kernel(
        const float2 * __restrict__ Q_ptr,
        const half2  * __restrict__ K_ptr,
        const half2  * __restrict__ V_ptr,
        const float  * __restrict__ sinks_ptr,
        float2       * __restrict__ dst_ptr,
        const float                 scale,
        const int32_t               ne01,
        const int32_t               ne02,
        const int32_t               ne11,
        const int32_t               ne12,
        const int32_t               s01,
        const int32_t               s02,
        const int32_t               s11,
        const int32_t               s12,
        const int32_t               s21,
        const int32_t               s22,
        const fattn_bias_indexed    bias,
        const uint32_t              sinks_stride,
        const int32_t               ring_len,
        const int32_t               ring_base_slot,
        const int32_t               ring_min_pos,
        const int32_t               n_swa) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    constexpr int DKQ            = 128;
    constexpr int DV             = 128;
    constexpr int warp_size      = 32;
    constexpr int stride_tile_KV = DKQ / 2;
    constexpr int ntiles_bn      = BN / 16;

    const int32_t gqa_ratio = ne02 / ne12;
    const int32_t ntiles_q  = (ne01 + BM - 1) / BM;

    const int32_t tile_q    = blockIdx.x % ntiles_q;
    const int32_t gqa_idx   = blockIdx.x / ntiles_q;
    const int32_t h_kv      = blockIdx.y;
    const int32_t h         = h_kv * gqa_ratio + gqa_idx;
    const int32_t q0        = tile_q * BM;

    const int32_t lane      = threadIdx.x;
    const int32_t wid       = threadIdx.y;
    const int32_t tid       = wid * warp_size + lane;

    const int32_t * rel_q_pos = bias.bias_idxs + 4 + int64_t(bias.n_streams) * bias.n_keys;

    extern __shared__ half2 smem_swa[];
    half2 * tile_Q  = smem_swa;
    half2 * tile_K  = Q_IN_LDS ? (smem_swa + BM * stride_tile_KV) : smem_swa;
    half2 * tile_Vt = ALIAS_KV ? tile_K : (tile_K + BN * stride_tile_KV);

    const int32_t j0_w     = wid * 16;
    const int32_t my_q     = q0 + j0_w + (lane & 15);
    const bool    my_valid = (my_q < ne01);
    const int32_t my_q_pos = my_valid ? rel_q_pos[my_q] : 0;

    const float scale_log2 = scale * PAOAI_LOG2E;
    const float2 * __restrict__ Q_h = Q_ptr + int64_t(h) * s02;
    FA_T_B_KQ Q_reg[Q_IN_LDS ? 1 : 8];
    if constexpr (Q_IN_LDS) {
        for (int j0 = 0; j0 < BM; j0 += NWARPS) {
            const int j  = j0 + wid;
            const int jq = q0 + j;
            if (jq < ne01) {
#pragma unroll
                for (int k0 = 0; k0 < DKQ / 2; k0 += warp_size) {
                    const int k = k0 + lane;
                    const float2 tmp = Q_h[int64_t(jq) * s01 + k];
                    tile_Q[swizzle<stride_tile_KV, half2>(uint32_t(j * stride_tile_KV + k), uint32_t(j))] = make_half2(tmp.x * scale_log2, tmp.y * scale_log2);
                }
            } else {
#pragma unroll
                for (int k0 = 0; k0 < DKQ / 2; k0 += warp_size) {
                    const int k = k0 + lane;
                    tile_Q[swizzle<stride_tile_KV, half2>(uint32_t(j * stride_tile_KV + k), uint32_t(j))] = make_half2(0.0f, 0.0f);
                }
            }
        }
        fa_barrier<LDS_BARR>();
    } else {
        if (my_valid) {
            const float2 * __restrict__ Q_row = Q_h + int64_t(my_q) * s01;
#pragma unroll
            for (int k0 = 0; k0 < 8; ++k0) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const float2 tmp = Q_row[k0 * 8 + l];
                    Q_reg[k0].x[l] = make_half2(tmp.x * scale_log2, tmp.y * scale_log2);
                }
            }
        } else {
#pragma unroll
            for (int k0 = 0; k0 < 8; ++k0) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    Q_reg[k0].x[l] = make_half2(0.0f, 0.0f);
                }
            }
        }
    }

    const int q_valid = min(BM, ne01 - q0);
    int32_t q_min_pos = INT32_MAX;
    int32_t q_max_pos = INT32_MIN;
#pragma unroll 1
    for (int j = 0; j < q_valid; ++j) {
        const int32_t qp = rel_q_pos[q0 + j];
        q_min_pos = min(q_min_pos, qp);
        q_max_pos = max(q_max_pos, qp);
    }

    const fattn_bias_indexed head_bias = bias.for_head(0, h);
    const size_t bias_elem_sz = head_bias.is_f16 ? sizeof(half) : sizeof(float);
    const void * my_bias_row  = my_valid ? ((const char *) head_bias.bias + int64_t(my_q) * head_bias.query_stride * bias_elem_sz) : head_bias.bias;

    const half2 * K_h = K_ptr + int64_t(h_kv) * s12;
    const half2 * V_h = V_ptr + int64_t(h_kv) * s22;

    FA_T_C_VKQ VKQ_C[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int l = 0; l < FA_T_C_VKQ::ne; ++l) {
            VKQ_C[i].x[l] = 0.0f;
        }
    }
    float KQ_max    = -FLT_MAX / 2.0f;
    float KQ_rowsum = 0.0f;

    const int32_t p_start = max(ring_min_pos, q_min_pos - (n_swa - 1));
    const int32_t p_end   = min(ring_min_pos + ring_len, q_max_pos + 1);
    const int32_t n_total = max(0, p_end - p_start);

    if (n_total > 0) {
        int32_t slot_start = ring_base_slot + (p_start - ring_min_pos);
        if (slot_start >= ne11) slot_start -= ne11;
        const int32_t seg1_len = min(n_total, ne11 - slot_start);
        const int32_t seg2_len = n_total - seg1_len;

        uint4 k_buf[(BN * 16) / (NWARPS * 32)];
        uint4 v_buf[BN / (NWARPS * 2)];

        for (int seg = 0; seg < 2; ++seg) {
            const int32_t seg_len   = (seg == 0) ? seg1_len : seg2_len;
            const int32_t seg_slot0 = (seg == 0) ? slot_start : 0;
            const int32_t seg_p0    = (seg == 0) ? p_start : (p_start + seg1_len);
            if (seg_len <= 0) continue;

#pragma unroll 1
            for (int off = 0; off < seg_len; off += BN) {
                const int k_VKQ_0   = seg_slot0 + off;
                const int k_VKQ_sup = min(BN, seg_len - off);
                const int p_tile_0  = seg_p0 + off;
                const bool is_full_tile = (k_VKQ_sup == BN);

                prefetch_K_v2<BN, NWARPS, true>(K_h + int64_t(k_VKQ_0) * s11, k_buf, s11, k_VKQ_sup, tid);
                store_K_v2<BN, NWARPS>(k_buf, tile_K, tid);
                fa_barrier<LDS_BARR>();

                prefetch_V_v2<BN, NWARPS, true>(V_h + int64_t(k_VKQ_0) * s21, v_buf, s21, k_VKQ_sup, wid, lane);
                __builtin_amdgcn_sched_barrier(0);

                FA_T_C_KQ KQ_C[ntiles_bn];
#pragma unroll
                for (int ib = 0; ib < ntiles_bn; ++ib) {
#pragma unroll
                    for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                        KQ_C[ib].x[l] = 0.0f;
                    }
                }
#pragma unroll
                for (int k0 = 0; k0 < 8; ++k0) {
                    FA_T_B_KQ Q_k;
                    if constexpr (Q_IN_LDS) {
                        load_ldmatrix_swizzled<stride_tile_KV>(Q_k, tile_Q, j0_w * stride_tile_KV + k0 * 8);
                    } else {
                        Q_k = Q_reg[k0];
                    }
#pragma unroll
                    for (int ib = 0; ib < ntiles_bn; ++ib) {
                        FA_T_A_KQ K_A;
                        load_ldmatrix_swizzled<stride_tile_KV>(K_A, tile_K, (ib * 16) * stride_tile_KV + k0 * 8);
                        mma(KQ_C[ib], K_A, Q_k);
                    }
                    if constexpr (!Q_IN_LDS) { __builtin_amdgcn_sched_barrier(0); }
                }

                const bool is_interior = is_full_tile
                    && (p_tile_0 + BN - 1 <= q_min_pos)
                    && (q_max_pos - p_tile_0 < n_swa);

                float KQ_max_new = KQ_max;
                if (is_interior) {
                    const bool need_bias = my_valid && ((my_q_pos - (p_tile_0 + BN - 1)) < head_bias.rel_extent);
#pragma unroll
                    for (int ib = 0; ib < ntiles_bn; ++ib) {
#pragma unroll
                        for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                            if (need_bias) {
                                const int dist = my_q_pos - (p_tile_0 + ib * 16 + FA_T_C_KQ::get_j(l));
                                if (dist < head_bias.rel_extent) {
                                    KQ_C[ib].x[l] += head_bias.load_val(my_bias_row, dist) * PAOAI_LOG2E;
                                }
                            }
                            KQ_max_new = fmaxf(KQ_max_new, KQ_C[ib].x[l] + PAOAI_FATTN_MAX_OFF_LOG2);
                        }
                    }
                } else {
#pragma unroll
                    for (int ib = 0; ib < ntiles_bn; ++ib) {
#pragma unroll
                        for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                            const int i_local = ib * 16 + FA_T_C_KQ::get_j(l);
                            const int kv_pos  = p_tile_0 + i_local;
                            const int dist    = my_q_pos - kv_pos;
                            if (my_valid && i_local < k_VKQ_sup && dist >= 0 && dist < n_swa) {
                                if (dist < head_bias.rel_extent) {
                                    KQ_C[ib].x[l] += head_bias.load_val(my_bias_row, dist) * PAOAI_LOG2E;
                                }
                                KQ_max_new = fmaxf(KQ_max_new, KQ_C[ib].x[l] + PAOAI_FATTN_MAX_OFF_LOG2);
                            } else {
                                KQ_C[ib].x[l] = -INFINITY;
                            }
                        }
                    }
                }
                KQ_max_new = fmaxf(KQ_max_new, ggml_cuda_shfl_xor(KQ_max_new, 16, warp_size));

                float KQ_rowsum_add = 0.0f;
                if (is_interior) {
#pragma unroll
                    for (int ib = 0; ib < ntiles_bn; ++ib) {
#pragma unroll
                        for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                            const float p = fa_exp2<FAST_EXP>(KQ_C[ib].x[l] - KQ_max_new);
                            KQ_C[ib].x[l] = p;
                            KQ_rowsum_add += p;
                        }
                    }
                } else {
#pragma unroll
                    for (int ib = 0; ib < ntiles_bn; ++ib) {
#pragma unroll
                        for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                            const float v = KQ_C[ib].x[l];
                            const float p = (v > -FLT_MAX / 4.0f) ? fa_exp2<FAST_EXP>(v - KQ_max_new) : 0.0f;
                            KQ_C[ib].x[l] = p;
                            KQ_rowsum_add += p;
                        }
                    }
                }

                if (KQ_max_new > KQ_max) {
                    const float KQ_max_diff  = KQ_max - KQ_max_new;
                    const float KQ_max_scale = (KQ_max_diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? fa_exp2<FAST_EXP>(KQ_max_diff) : 0.0f;
                    KQ_max = KQ_max_new;
                    KQ_rowsum = KQ_max_scale * KQ_rowsum + KQ_rowsum_add;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
#pragma unroll
                        for (int l = 0; l < FA_T_C_VKQ::ne; ++l) {
                            VKQ_C[i].x[l] *= KQ_max_scale;
                        }
                    }
                } else {
                    KQ_rowsum += KQ_rowsum_add;
                }

                transpose_store_V_v2<BN, NWARPS>(v_buf, tile_Vt, wid, lane);
                fa_barrier<LDS_BARR>();

#pragma unroll
                for (int ib = 0; ib < ntiles_bn; ++ib) {
                    const FA_T_B_VKQ B_ib = fast_get_half2_rdna3(KQ_C[ib]);
#pragma unroll
                    for (int i16 = 0; i16 < DV / 16; ++i16) {
                        FA_T_A_V16 A_v;
                        load_Vt_tile_b128<BN>(A_v, tile_Vt, i16, ib);
                        mma(VKQ_C[i16], A_v, B_ib);
                        if constexpr (!Q_IN_LDS) { __builtin_amdgcn_sched_barrier(0); }
                    }
                }
                fa_barrier<LDS_BARR>();
            }
        }
    }

    KQ_rowsum += ggml_cuda_shfl_xor(KQ_rowsum, 16, warp_size);

    if (sinks_ptr && my_valid) {
        const float sink         = sinks_ptr[h + int64_t(my_q) * sinks_stride] * PAOAI_LOG2E;
        const float KQ_max_new   = fmaxf(KQ_max, sink);
        const float KQ_max_diff  = KQ_max - KQ_max_new;
        const float KQ_max_scale = (KQ_max_diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? fa_exp2<FAST_EXP>(KQ_max_diff) : 0.0f;
        const float KQ_max_add   = fa_exp2<FAST_EXP>(sink - KQ_max_new);
        KQ_rowsum = KQ_max_scale * KQ_rowsum + KQ_max_add;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int l = 0; l < FA_T_C_VKQ::ne; ++l) {
                VKQ_C[i].x[l] *= KQ_max_scale;
            }
        }
    }

    if (my_valid) {
        float * dst_row_f = reinterpret_cast<float *>(dst_ptr + (int64_t(my_q) * ne02 + h) * (DV / 2));
        const int lane_hi = lane >> 4;
#pragma unroll
        for (int i16 = 0; i16 < DV / 16; ++i16) {
#pragma unroll
            for (int l = 0; l < FA_T_C_VKQ::ne; ++l) {
                const int d = i16 * 16 + 2 * l + lane_hi;
                dst_row_f[d] = fattn_normalize(VKQ_C[i16].x[l], KQ_rowsum);
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, sinks_ptr, dst_ptr, scale, ne01, ne02, ne11, ne12, s01, s02, s11, s12, s21, s22, bias, sinks_stride, ring_len, ring_base_slot, ring_min_pos, n_swa);
    NO_DEVICE_CODE;
#endif
}

template <int BM, int BN, int NWARPS, bool ALIAS_KV, int OCCUPANCY, bool Q_IN_LDS = true, bool FAST_EXP = true, bool LDS_BARR = false>
static void launch_fattn_swa_v2_impl(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        const half2 * K_h2, size_t nb11, size_t nb12,
        const half2 * V_h2, size_t nb21, size_t nb22,
        float scale,
        const fattn_bias_indexed & bias_info,
        uint32_t sinks_stride,
        int32_t ring_len, int32_t ring_base_slot, int32_t ring_min_pos, int32_t n_swa) {
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * sinks = dst->src[4];

    const int32_t ne01      = (int32_t) Q->ne[1];
    const int32_t ne02      = (int32_t) Q->ne[2];
    const int32_t ne11      = (int32_t) K->ne[1];
    const int32_t ne12      = (int32_t) K->ne[2];
    const int32_t gqa_ratio = ne02 / ne12;
    const int32_t ntiles_q  = (ne01 + BM - 1) / BM;

    const size_t smem_Q  = Q_IN_LDS ? (size_t(BM) * 64 * sizeof(half2)) : 0;
    const size_t smem_KV = size_t(ALIAS_KV ? 1 : 2) * size_t(BN) * 64 * sizeof(half2);
    const size_t nbytes_shared = smem_Q + smem_KV;
    auto kernel = flash_attn_ext_f16_swa_v2_kernel<BM, BN, NWARPS, ALIAS_KV, OCCUPANCY, Q_IN_LDS, FAST_EXP, LDS_BARR>;
    const int dev_id = ggml_cuda_get_device();
    static bool smem_raised_swa_v2[GGML_CUDA_MAX_DEVICES] = {false};
    if (!smem_raised_swa_v2[dev_id] && nbytes_shared > 48 * 1024) {
        CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void *>(kernel), cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes_shared));
        smem_raised_swa_v2[dev_id] = true;
    }

    const dim3 blocks(ntiles_q * gqa_ratio, ne12, 1);
    const dim3 threads(32, NWARPS, 1);

    kernel<<<blocks, threads, nbytes_shared, ctx.stream()>>>(
        (const float2 *) Q->data,
        K_h2,
        V_h2,
        sinks ? (const float *) sinks->data : nullptr,
        (float2 *) dst->data,
        scale,
        ne01, ne02, ne11, ne12,
        int32_t(Q->nb[1] / sizeof(float2)),
        int32_t(Q->nb[2] / sizeof(float2)),
        int32_t(nb11 / sizeof(half2)),
        int32_t(nb12 / sizeof(half2)),
        int32_t(nb21 / sizeof(half2)),
        int32_t(nb22 / sizeof(half2)),
        bias_info,
        sinks_stride,
        ring_len, ring_base_slot, ring_min_pos, n_swa
    );
    CUDA_CHECK(cudaGetLastError());
}


// ============================================================================
// L11.6: Zero-Spill Direct-Q8_0 Prefill SWA FlashAttention V2 (D=128)
//   - Direct block_q8_0 loads (0 ds_bpermute_b32, 6 VGPRs/prefetch: q4[4] + d_pk[2])
//   - Shuffle-free transpose_store_V_q8_direct, VGPR=255, SCR=0 B, SPILL=0/0
//   - fa_barrier<true>() (s_waitcnt lgkmcnt(0); s_barrier, 0 buffer_gl0_inv)
// ============================================================================
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)

template <bool CHECK_BOUNDS>
static __device__ __forceinline__ void prefetch_q8_4rows_direct(
        const char * __restrict__ base_b,
        uint32_t q4[4],
        uint32_t d_pk[2],
        const int32_t stride_b,
        const int k_sup,
        const int wid,
        const int lane) {
    const int r0      = wid * 4;
    const int blk_off = (lane >> 3) * 34;
    const int qs_off  = blk_off + 2 + (lane & 7) * 4;
    const char * row_p = base_b + int64_t(r0) * stride_b;
    uint16_t d16[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if constexpr (CHECK_BOUNDS) {
            if (r0 + i < k_sup) {
                d16[i] = *reinterpret_cast<const uint16_t *>(row_p + blk_off);
                uint32_t v;
                memcpy(&v, row_p + qs_off, sizeof(uint32_t));
                q4[i] = v;
            } else {
                d16[i] = 0u;
                q4[i]  = 0u;
            }
        } else {
            d16[i] = *reinterpret_cast<const uint16_t *>(row_p + blk_off);
            uint32_t v;
            memcpy(&v, row_p + qs_off, sizeof(uint32_t));
            q4[i] = v;
        }
        row_p += stride_b;
    }
    d_pk[0] = uint32_t(d16[0]) | (uint32_t(d16[1]) << 16);
    d_pk[1] = uint32_t(d16[2]) | (uint32_t(d16[3]) << 16);
}

static __device__ __forceinline__ void unpack_q8_direct_2h2(
        const uint32_t q4,
        const uint16_t d_bits,
        half2 & h01,
        half2 & h23) {
    half d_h;
    memcpy(&d_h, &d_bits, sizeof(half));
    const float d_f = __half2float(d_h);
    const float f0 = float(int8_t(q4 & 0xFFu)) * d_f;
    const float f1 = float(int8_t((q4 >> 8) & 0xFFu)) * d_f;
    const float f2 = float(int8_t((q4 >> 16) & 0xFFu)) * d_f;
    const float f3 = float(int8_t((q4 >> 24) & 0xFFu)) * d_f;
    h01 = __floats2half2_rn(f0, f1);
    h23 = __floats2half2_rn(f2, f3);
}

static __device__ __forceinline__ void store_K_q8_direct(
        const uint32_t q4[4],
        const uint32_t d_pk[2],
        half2 * __restrict__ tile_K,
        const int wid,
        const int lane) {
    const int r0 = wid * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint16_t d_bits = uint16_t((d_pk[i >> 1] >> ((i & 1) * 16)) & 0xFFFFu);
        half2 h01, h23;
        unpack_q8_direct_2h2(q4[i], d_bits, h01, h23);
        uint2 packed;
        memcpy(&packed.x, &h01, sizeof(uint32_t));
        memcpy(&packed.y, &h23, sizeof(uint32_t));
        const int r = r0 + i;
        const uint32_t swz = swizzle<64, half2>(uint32_t(r) * 64u + uint32_t(lane) * 2u, uint32_t(r));
        *reinterpret_cast<uint2 *>(tile_K + swz) = packed;
    }
}

template <int BN>
static __device__ __forceinline__ void transpose_store_V_q8_direct(
        const uint32_t q4[4],
        const uint32_t d_pk[2],
        half2 * __restrict__ tile_Vt,
        const int wid,
        const int lane) {
    const uint32_t d0 = uint32_t(lane) * 4u;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        half2 a01, a23, b01, b23;
        unpack_q8_direct_2h2(q4[2 * p + 0], uint16_t(d_pk[p] & 0xFFFFu), a01, a23);
        unpack_q8_direct_2h2(q4[2 * p + 1], uint16_t(d_pk[p] >> 16),     b01, b23);
        const uint32_t col_h2 = uint32_t(wid) * 2u + uint32_t(p);
        tile_Vt[swizzle_vt_h2<BN>(d0 + 0u, col_h2)] = __lows2half2(a01, b01);
        tile_Vt[swizzle_vt_h2<BN>(d0 + 1u, col_h2)] = __highs2half2(a01, b01);
        tile_Vt[swizzle_vt_h2<BN>(d0 + 2u, col_h2)] = __lows2half2(a23, b23);
        tile_Vt[swizzle_vt_h2<BN>(d0 + 3u, col_h2)] = __highs2half2(a23, b23);
    }
}

#endif

template <int BM, int BN, int NWARPS>
__launch_bounds__(NWARPS * 32, 1)
static __global__ void flash_attn_ext_q8_swa_v2_kernel(
        const float2 * __restrict__ Q_ptr,
        const char   * __restrict__ K_ptr,
        const char   * __restrict__ V_ptr,
        const float  * __restrict__ sinks_ptr,
        float2       * __restrict__ dst_ptr,
        const float    scale,
        const int32_t  ne01,
        const int32_t  ne02,
        const int32_t  ne11,
        const int32_t  ne12,
        const int32_t  s01,
        const int32_t  s02,
        const int32_t  s11_b,
        const int64_t  s12_b,
        const int32_t  s21_b,
        const int64_t  s22_b,
        const fattn_bias_indexed bias,
        const uint32_t sinks_stride,
        const int32_t  ring_len,
        const int32_t  ring_base_slot,
        const int32_t  ring_min_pos,
        const int32_t  n_swa) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    constexpr int warp_size      = 32;
    constexpr int DKQ            = 128;
    constexpr int DV             = 128;
    constexpr int stride_tile_KV = DKQ / 2;
    constexpr int ntiles_bn      = BN / 16;

    const int gqa_ratio = ne02 / ne12;
    const int ntiles_q  = (ne01 + BM - 1) / BM;
    const int h_kv      = blockIdx.y;
    const int g         = blockIdx.x / ntiles_q;
    const int jt        = blockIdx.x % ntiles_q;
    const int h         = h_kv * gqa_ratio + g;
    const int q0        = jt * BM;

    extern __shared__ half2 smem[];
    half2 * tile_Q  = smem;
    half2 * tile_K  = smem + BM * stride_tile_KV;
    half2 * tile_Vt = tile_K + BN * stride_tile_KV;

    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;

    const int j0_w      = wid * 16;
    const int my_j      = j0_w + (lane & 15);
    const int my_q      = q0 + my_j;
    const bool my_valid = (my_q < ne01);

    const int32_t * rel_q_pos = bias.bias_idxs + 4 + bias.n_keys;
    const int32_t   my_q_pos  = my_valid ? rel_q_pos[my_q] : -1;

    const float2 * Q_h = Q_ptr + int64_t(h) * s02;
    const float scale_log2 = scale * PAOAI_LOG2E;
    for (int j0 = 0; j0 < BM; j0 += NWARPS) {
        const int j = j0 + wid;
        const int q = q0 + j;
        if (q < ne01) {
#pragma unroll
            for (int k0 = 0; k0 < DKQ / 2; k0 += warp_size) {
                const int k = k0 + lane;
                const float2 tmp = Q_h[int64_t(q) * s01 + k];
                tile_Q[swizzle<stride_tile_KV, half2>(uint32_t(j * stride_tile_KV + k), uint32_t(j))] =
                    make_half2(tmp.x * scale_log2, tmp.y * scale_log2);
            }
        } else {
#pragma unroll
            for (int k0 = 0; k0 < DKQ / 2; k0 += warp_size) {
                const int k = k0 + lane;
                tile_Q[swizzle<stride_tile_KV, half2>(uint32_t(j * stride_tile_KV + k), uint32_t(j))] =
                    make_half2(0.0f, 0.0f);
            }
        }
    }

    const int q_valid = min(BM, ne01 - q0);
    int32_t q_min_pos = INT32_MAX;
    int32_t q_max_pos = INT32_MIN;
#pragma unroll 1
    for (int j = 0; j < q_valid; ++j) {
        const int32_t qp = rel_q_pos[q0 + j];
        q_min_pos = min(q_min_pos, qp);
        q_max_pos = max(q_max_pos, qp);
    }

    const fattn_bias_indexed head_bias = bias.for_head(0, h);
    const size_t bias_elem_sz = head_bias.is_f16 ? sizeof(half) : sizeof(float);
    const void * my_bias_row  = my_valid ? ((const char *) head_bias.bias + int64_t(my_q) * head_bias.query_stride * bias_elem_sz) : head_bias.bias;

    const char * K_h = K_ptr + int64_t(h_kv) * s12_b;
    const char * V_h = V_ptr + int64_t(h_kv) * s22_b;

    FA_T_C_VKQ VKQ_C[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int l = 0; l < FA_T_C_VKQ::ne; ++l) {
            VKQ_C[i].x[l] = 0.0f;
        }
    }
    float KQ_max    = -FLT_MAX / 2.0f;
    float KQ_rowsum = 0.0f;

    const int32_t p_start = max(ring_min_pos, q_min_pos - (n_swa - 1));
    const int32_t p_end   = min(ring_min_pos + ring_len, q_max_pos + 1);
    const int32_t n_total = max(0, p_end - p_start);

    if (n_total > 0) {
        int32_t slot_start = ring_base_slot + (p_start - ring_min_pos);
        if (slot_start >= ne11) slot_start -= ne11;
        const int32_t seg1_len = min(n_total, ne11 - slot_start);
        const int32_t seg2_len = n_total - seg1_len;

        uint32_t kv_q[4];
        uint32_t kv_d[2];

        for (int seg = 0; seg < 2; ++seg) {
            const int32_t seg_len   = (seg == 0) ? seg1_len : seg2_len;
            const int32_t seg_slot0 = (seg == 0) ? slot_start : 0;
            const int32_t seg_p0    = (seg == 0) ? p_start : (p_start + seg1_len);
            if (seg_len <= 0) continue;

#pragma unroll 1
            for (int off = 0; off < seg_len; off += BN) {
                const int k_VKQ_0   = seg_slot0 + off;
                const int k_VKQ_sup = min(BN, seg_len - off);
                const int p_tile_0  = seg_p0 + off;
                const bool is_full_tile = (k_VKQ_sup == BN);

                prefetch_q8_4rows_direct<true>(K_h + int64_t(k_VKQ_0) * s11_b, kv_q, kv_d, s11_b, k_VKQ_sup, wid, lane);
                store_K_q8_direct(kv_q, kv_d, tile_K, wid, lane);
                fa_barrier<true>();

                prefetch_q8_4rows_direct<true>(V_h + int64_t(k_VKQ_0) * s21_b, kv_q, kv_d, s21_b, k_VKQ_sup, wid, lane);
                __builtin_amdgcn_sched_barrier(0);

                FA_T_C_KQ KQ_C[ntiles_bn];
#pragma unroll
                for (int ib = 0; ib < ntiles_bn; ++ib) {
#pragma unroll
                    for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                        KQ_C[ib].x[l] = 0.0f;
                    }
                }
#pragma unroll
                for (int k0 = 0; k0 < 8; ++k0) {
                    FA_T_B_KQ Q_k;
                    load_ldmatrix_swizzled<stride_tile_KV>(Q_k, tile_Q, j0_w * stride_tile_KV + k0 * 8);
#pragma unroll
                    for (int ib = 0; ib < ntiles_bn; ++ib) {
                        FA_T_A_KQ K_A;
                        load_ldmatrix_swizzled<stride_tile_KV>(K_A, tile_K, (ib * 16) * stride_tile_KV + k0 * 8);
                        mma(KQ_C[ib], K_A, Q_k);
                    }
                }

                const bool is_interior = is_full_tile
                    && (p_tile_0 + BN - 1 <= q_min_pos)
                    && (q_max_pos - p_tile_0 < n_swa);

                float KQ_max_new = KQ_max;
                if (is_interior) {
#pragma unroll
                    for (int ib = 0; ib < ntiles_bn; ++ib) {
#pragma unroll
                        for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                            const int i_local = ib * 16 + FA_T_C_KQ::get_j(l);
                            const int dist    = my_q_pos - (p_tile_0 + i_local);
                            if (dist < head_bias.rel_extent) {
                                KQ_C[ib].x[l] += head_bias.load_val(my_bias_row, dist) * PAOAI_LOG2E;
                            }
                            KQ_max_new = fmaxf(KQ_max_new, KQ_C[ib].x[l] + PAOAI_FATTN_MAX_OFF_LOG2);
                        }
                    }
                } else {
#pragma unroll
                    for (int ib = 0; ib < ntiles_bn; ++ib) {
#pragma unroll
                        for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                            const int i_local = ib * 16 + FA_T_C_KQ::get_j(l);
                            const int kv_pos  = p_tile_0 + i_local;
                            const int dist    = my_q_pos - kv_pos;
                            if (my_valid && i_local < k_VKQ_sup && dist >= 0 && dist < n_swa) {
                                if (dist < head_bias.rel_extent) {
                                    KQ_C[ib].x[l] += head_bias.load_val(my_bias_row, dist) * PAOAI_LOG2E;
                                }
                                KQ_max_new = fmaxf(KQ_max_new, KQ_C[ib].x[l] + PAOAI_FATTN_MAX_OFF_LOG2);
                            } else {
                                KQ_C[ib].x[l] = -INFINITY;
                            }
                        }
                    }
                }
                KQ_max_new = fmaxf(KQ_max_new, ggml_cuda_shfl_xor(KQ_max_new, 16, warp_size));

                float KQ_rowsum_add = 0.0f;
                if (is_interior) {
#pragma unroll
                    for (int ib = 0; ib < ntiles_bn; ++ib) {
#pragma unroll
                        for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                            const float p = exp2f(KQ_C[ib].x[l] - KQ_max_new);
                            KQ_C[ib].x[l] = p;
                            KQ_rowsum_add += p;
                        }
                    }
                } else {
#pragma unroll
                    for (int ib = 0; ib < ntiles_bn; ++ib) {
#pragma unroll
                        for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                            const float v = KQ_C[ib].x[l];
                            const float p = (v > -FLT_MAX / 4.0f) ? exp2f(v - KQ_max_new) : 0.0f;
                            KQ_C[ib].x[l] = p;
                            KQ_rowsum_add += p;
                        }
                    }
                }

                if (KQ_max_new > KQ_max) {
                    const float KQ_max_diff  = KQ_max - KQ_max_new;
                    const float KQ_max_scale = (KQ_max_diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? exp2f(KQ_max_diff) : 0.0f;
                    KQ_max = KQ_max_new;
                    KQ_rowsum = KQ_max_scale * KQ_rowsum + KQ_rowsum_add;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
#pragma unroll
                        for (int l = 0; l < FA_T_C_VKQ::ne; ++l) {
                            VKQ_C[i].x[l] *= KQ_max_scale;
                        }
                    }
                } else {
                    KQ_rowsum += KQ_rowsum_add;
                }

                transpose_store_V_q8_direct<BN>(kv_q, kv_d, tile_Vt, wid, lane);
                fa_barrier<true>();

#pragma unroll
                for (int ib = 0; ib < ntiles_bn; ++ib) {
                    const FA_T_B_VKQ B_ib = fast_get_half2_rdna3(KQ_C[ib]);
#pragma unroll
                    for (int i16 = 0; i16 < DV / 16; ++i16) {
                        FA_T_A_V16 A_v;
                        load_Vt_tile_b128<BN>(A_v, tile_Vt, i16, ib);
                        mma(VKQ_C[i16], A_v, B_ib);
                    }
                }
                fa_barrier<true>();
            }
        }
    }

    KQ_rowsum += ggml_cuda_shfl_xor(KQ_rowsum, 16, warp_size);

    if (sinks_ptr && my_valid) {
        const float sink         = sinks_ptr[h + int64_t(my_q) * sinks_stride] * PAOAI_LOG2E;
        const float KQ_max_new   = fmaxf(KQ_max, sink);
        const float KQ_max_diff  = KQ_max - KQ_max_new;
        const float KQ_max_scale = (KQ_max_diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? exp2f(KQ_max_diff) : 0.0f;
        const float KQ_max_add   = exp2f(sink - KQ_max_new);
        KQ_rowsum = KQ_max_scale * KQ_rowsum + KQ_max_add;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int l = 0; l < FA_T_C_VKQ::ne; ++l) {
                VKQ_C[i].x[l] *= KQ_max_scale;
            }
        }
    }

    if (my_valid) {
        float * dst_row_f = reinterpret_cast<float *>(dst_ptr + (int64_t(my_q) * ne02 + h) * (DV / 2));
        const int lane_hi = lane >> 4;
#pragma unroll
        for (int i16 = 0; i16 < DV / 16; ++i16) {
#pragma unroll
            for (int l = 0; l < FA_T_C_VKQ::ne; ++l) {
                const int d = i16 * 16 + 2 * l + lane_hi;
                dst_row_f[d] = fattn_normalize(VKQ_C[i16].x[l], KQ_rowsum);
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, sinks_ptr, dst_ptr, scale, ne01, ne02, ne11, ne12, s01, s02, s11_b, s12_b, s21_b, s22_b, bias, sinks_stride, ring_len, ring_base_slot, ring_min_pos, n_swa);
    NO_DEVICE_CODE;
#endif
}

template <int BM, int BN, int NWARPS>
static void launch_fattn_swa_v2_q8_impl(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        const char * K_b, size_t nb11, size_t nb12,
        const char * V_b, size_t nb21, size_t nb22,
        float scale,
        const fattn_bias_indexed & bias_info,
        uint32_t sinks_stride,
        int32_t ring_len, int32_t ring_base_slot, int32_t ring_min_pos, int32_t n_swa) {
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * sinks = dst->src[4];

    const int32_t ne01      = (int32_t) Q->ne[1];
    const int32_t ne02      = (int32_t) Q->ne[2];
    const int32_t ne11      = (int32_t) K->ne[1];
    const int32_t ne12      = (int32_t) K->ne[2];
    const int32_t gqa_ratio = ne02 / ne12;
    const int32_t ntiles_q  = (ne01 + BM - 1) / BM;

    const size_t smem_Q  = size_t(BM) * 64 * sizeof(half2);
    const size_t smem_KV = 2 * size_t(BN) * 64 * sizeof(half2);
    const size_t nbytes_shared = smem_Q + smem_KV;
    auto kernel = flash_attn_ext_q8_swa_v2_kernel<BM, BN, NWARPS>;
    const int dev_id = ggml_cuda_get_device();
    static bool smem_raised[GGML_CUDA_MAX_DEVICES] = {false};
    if (!smem_raised[dev_id] && nbytes_shared > 48 * 1024) {
        CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void *>(kernel), cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes_shared));
        smem_raised[dev_id] = true;
    }

    const dim3 blocks(ntiles_q * gqa_ratio, ne12, 1);
    const dim3 threads(32, NWARPS, 1);

    kernel<<<blocks, threads, nbytes_shared, ctx.stream()>>>(
        (const float2 *) Q->data,
        K_b,
        V_b,
        sinks ? (const float *) sinks->data : nullptr,
        (float2 *) dst->data,
        scale,
        ne01, ne02, ne11, ne12,
        int32_t(Q->nb[1] / sizeof(float2)),
        int32_t(Q->nb[2] / sizeof(float2)),
        int32_t(nb11),
        int64_t(nb12),
        int32_t(nb21),
        int64_t(nb22),
        bias_info,
        sinks_stride,
        ring_len, ring_base_slot, ring_min_pos, n_swa
    );
    CUDA_CHECK(cudaGetLastError());
}

template <int BM, int BN, int NWARPS, bool ALIAS_KV, int OCCUPANCY>
__launch_bounds__(NWARPS * 32, OCCUPANCY)
static __global__ void flash_attn_ext_f16_far_fast_kernel(
        const float2 * __restrict__ Q_ptr,
        const half2  * __restrict__ K_ptr,
        const half2  * __restrict__ V_ptr,
        const float  * __restrict__ sinks_ptr,
        float2       * __restrict__ dst_ptr,
        const float    scale,
        const int32_t  ne01,
        const int32_t  ne02,
        const int32_t  ne11,
        const int32_t  ne12,
        const int32_t  s01,
        const int32_t  s02,
        const int32_t  s11,
        const int32_t  s12,
        const int32_t  s21,
        const int32_t  s22,
        const fattn_bias_indexed bias,
        const uint32_t sinks_stride) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    constexpr int warp_size      = 32;
    constexpr int DKQ            = 128;
    constexpr int DV             = 128;
    constexpr int stride_tile_Q  = DKQ / 2 + 4; // 68 half2
    constexpr int stride_tile_KV = DKQ / 2;     // 64 half2 (swizzled)
    constexpr int ntiles_bn      = BN / 16;

    const int gqa_ratio = ne02 / ne12;
    const int ntiles_q  = (ne01 + BM - 1) / BM;
    const int z_kv      = blockIdx.y;
    const int g         = blockIdx.x / ntiles_q;
    const int jt        = blockIdx.x % ntiles_q;
    const int h         = z_kv * gqa_ratio + g;

    const float2 * __restrict__ Q_h = Q_ptr + int64_t(h) * s02;
    const half2  * __restrict__ K_h = K_ptr + int64_t(z_kv) * s12;
    const half2  * __restrict__ V_h = V_ptr + int64_t(z_kv) * s22;

    extern __shared__ half2 smem[];
    half2 * tile_Q = smem;
    half2 * tile_K = smem + BM * stride_tile_Q;
    half2 * tile_V = ALIAS_KV ? tile_K : (tile_K + BN * stride_tile_KV);

    const int tid = threadIdx.y * warp_size + threadIdx.x;

    // 1. Load Q into tile_Q scaled by scale * LOG2E (in FP32 before F16 cast).
    const float scale_log2 = scale * PAOAI_LOG2E;
#pragma unroll
    for (int j0 = 0; j0 < BM; j0 += NWARPS) {
        const int j = j0 + threadIdx.y;
        const int q = jt * BM + j;
        if (q < ne01) {
#pragma unroll
            for (int k0 = 0; k0 < DKQ / 2; k0 += warp_size) {
                const int k = k0 + threadIdx.x;
                const float2 tmp = Q_h[int64_t(q) * s01 + k];
                tile_Q[j * stride_tile_Q + k] = make_half2(tmp.x * scale_log2, tmp.y * scale_log2);
            }
        } else {
#pragma unroll
            for (int k0 = 0; k0 < DKQ / 2; k0 += warp_size) {
                const int k = k0 + threadIdx.x;
                tile_Q[j * stride_tile_Q + k] = make_half2(0.0f, 0.0f);
            }
        }
    }

    __shared__ int32_t s_q_pos[BM];
    const int32_t k_contig = bias.bias_idxs[4 + int64_t(bias.n_streams) * bias.n_keys + 2 * bias.n_tokens_total];
    if (tid < BM) {
        const int q = jt * BM + tid;
        const int32_t * q_pos_ptr = bias.bias_idxs + 4 + bias.n_keys;
        s_q_pos[tid] = (q < ne01) ? q_pos_ptr[q] : -1;
    }

    __syncthreads();

    const int j0_w     = threadIdx.y * 16;
    const int my_j     = j0_w + FA_T_C_KQ::get_i(0);
    const int my_q     = jt * BM + my_j;
    const bool my_valid = (my_q < ne01);
    const fattn_bias_indexed head_bias = bias.for_head(0, h);

    FA_T_C_VKQ VKQ_C[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int l = 0; l < FA_T_C_VKQ::ne; ++l) {
            VKQ_C[i].x[l] = 0.0f;
        }
    }
    float KQ_max      = -FLT_MAX / 2.0f;
    float KQ_rowsum   = 0.0f;
    float my_far_bias = 0.0f;

    int32_t tile_q_min = INT32_MAX;
    int32_t tile_q_max = -1;
#pragma unroll 1
    for (int jj = 0; jj < BM; ++jj) {
        const int32_t qp = s_q_pos[jj];
        if (qp >= 0) {
            tile_q_min = min(tile_q_min, qp);
            tile_q_max = max(tile_q_max, qp);
        }
    }
    const int32_t my_q_pos = my_valid ? s_q_pos[my_j] : -1;
    const size_t  elem_sz  = head_bias.is_f16 ? sizeof(half) : sizeof(float);
    const void  * my_bias_row = my_valid
        ? (const char *) head_bias.bias + int64_t(my_q) * head_bias.query_stride * elem_sz
        : nullptr;
    if (my_valid) {
        my_far_bias = head_bias.load_val(my_bias_row, head_bias.rel_extent);
    }

    const int k_valid_end = (tile_q_max >= 0) ? min(k_contig, tile_q_max + 1) : 0;
    const int k_far_raw   = (tile_q_min != INT32_MAX && tile_q_min > head_bias.rel_extent)
        ? min(k_valid_end, tile_q_min - head_bias.rel_extent) : 0;
    const int n_far_tiles = k_far_raw / BN;
    const int k_far_end   = n_far_tiles * BN;

    // =========================================================================
    // HOT LOOP 1: Far Unmasked, Zero-Bias Tiles (98.4% @ 64K, 99.2% @ 128K)
    // =========================================================================
    for (int kb0 = 0; kb0 < n_far_tiles; ++kb0) {
        const int k_VKQ_0 = kb0 * BN;

        flash_attn_load_tile<warp_size, NWARPS, BN, DKQ, stride_tile_KV, false, false, false, false, true, half2, half2>(
            K_h, tile_K, DKQ / 2, s11, k_VKQ_0, BN, nullptr);
        __syncthreads();

        FA_T_C_KQ KQ_C[ntiles_bn];
#pragma unroll
        for (int ib = 0; ib < ntiles_bn; ++ib) {
#pragma unroll
            for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                KQ_C[ib].x[l] = 0.0f;
            }
        }
#pragma unroll
        for (int k0 = 0; k0 < 8; ++k0) {
            FA_T_B_KQ Q_k;
            load_ldmatrix(Q_k, tile_Q + j0_w * stride_tile_Q + k0 * 8, stride_tile_Q);
#pragma unroll
            for (int ib = 0; ib < ntiles_bn; ++ib) {
                FA_T_A_KQ K_A;
                load_ldmatrix_swizzled<stride_tile_KV>(K_A, tile_K, (ib * 16) * stride_tile_KV + k0 * 8);
                mma(KQ_C[ib], K_A, Q_k);
            }
        }

        if constexpr (ALIAS_KV) {
            __syncthreads();
        }
        flash_attn_load_tile<warp_size, NWARPS, BN, DV, stride_tile_KV, false, false, false, false, true, half2, half2>(
            V_h, tile_V, DV / 2, s21, k_VKQ_0, BN, nullptr);

        float KQ_max_new = KQ_max;
#pragma unroll
        for (int ib = 0; ib < ntiles_bn; ++ib) {
#pragma unroll
            for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                KQ_max_new = fmaxf(KQ_max_new, KQ_C[ib].x[l] + PAOAI_FATTN_MAX_OFF_LOG2);
            }
        }
        KQ_max_new = fmaxf(KQ_max_new, ggml_cuda_shfl_xor(KQ_max_new, 16, warp_size));

        float KQ_rowsum_add = 0.0f;
#pragma unroll
        for (int ib = 0; ib < ntiles_bn; ++ib) {
#pragma unroll
            for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                const float p = exp2f(KQ_C[ib].x[l] - KQ_max_new);
                KQ_C[ib].x[l] = p;
                KQ_rowsum_add += p;
            }
        }

        if (KQ_max_new > KQ_max) {
            const float KQ_max_diff  = KQ_max - KQ_max_new;
            const float KQ_max_scale = (KQ_max_diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? exp2f(KQ_max_diff) : 0.0f;
            KQ_max = KQ_max_new;
            KQ_rowsum = KQ_max_scale * KQ_rowsum + KQ_rowsum_add;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int l = 0; l < FA_T_C_VKQ::ne; ++l) {
                    VKQ_C[i].x[l] *= KQ_max_scale;
                }
            }
        } else {
            KQ_rowsum += KQ_rowsum_add;
        }

        __syncthreads();

#pragma unroll
        for (int ib = 0; ib < ntiles_bn; ++ib) {
            const FA_T_B_VKQ B_ib = get_half2(KQ_C[ib]);
#pragma unroll
            for (int i32 = 0; i32 < DV / 32; ++i32) {
                FA_T_A_VKQ A32;
                load_ldmatrix_trans_swizzled<stride_tile_KV>(A32, tile_V, (ib * 16) * stride_tile_KV + i32 * 16);
                const FA_T_A_V16 * A16 = reinterpret_cast<const FA_T_A_V16 *>(&A32);
                mma(VKQ_C[2 * i32 + 0], A16[0], B_ib);
                mma(VKQ_C[2 * i32 + 1], A16[1], B_ib);
            }
        }
        __syncthreads();
    }

    // =========================================================================
    // LOOP 2: Near + Causal Boundary Tail (<= 33 tiles @ BN=32)
    // =========================================================================
    for (int k_VKQ_0 = k_far_end; k_VKQ_0 < k_valid_end; k_VKQ_0 += BN) {
        const int k_VKQ_sup = min(BN, k_valid_end - k_VKQ_0);

        flash_attn_load_tile<warp_size, NWARPS, BN, DKQ, stride_tile_KV, false, true, false, false, true, half2, half2>(
            K_h, tile_K, DKQ / 2, s11, k_VKQ_0, k_VKQ_sup, nullptr);
        __syncthreads();

        FA_T_C_KQ KQ_C[ntiles_bn];
#pragma unroll
        for (int ib = 0; ib < ntiles_bn; ++ib) {
#pragma unroll
            for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                KQ_C[ib].x[l] = 0.0f;
            }
        }
#pragma unroll
        for (int k0 = 0; k0 < 8; ++k0) {
            FA_T_B_KQ Q_k;
            load_ldmatrix(Q_k, tile_Q + j0_w * stride_tile_Q + k0 * 8, stride_tile_Q);
#pragma unroll
            for (int ib = 0; ib < ntiles_bn; ++ib) {
                FA_T_A_KQ K_A;
                load_ldmatrix_swizzled<stride_tile_KV>(K_A, tile_K, (ib * 16) * stride_tile_KV + k0 * 8);
                mma(KQ_C[ib], K_A, Q_k);
            }
        }

        if constexpr (ALIAS_KV) {
            __syncthreads();
        }
        flash_attn_load_tile<warp_size, NWARPS, BN, DV, stride_tile_KV, false, true, false, false, true, half2, half2>(
            V_h, tile_V, DV / 2, s21, k_VKQ_0, k_VKQ_sup, nullptr);

        float KQ_max_new = KQ_max;
#pragma unroll
        for (int ib = 0; ib < ntiles_bn; ++ib) {
#pragma unroll
            for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                const int i_local = ib * 16 + FA_T_C_KQ::get_j(l);
                const int kv_idx  = k_VKQ_0 + i_local;
                if (my_valid && i_local < k_VKQ_sup && kv_idx <= my_q_pos) {
                    const int dist = my_q_pos - kv_idx;
                    if (dist < head_bias.rel_extent) {
                        const float b = head_bias.load_val(my_bias_row, dist);
                        KQ_C[ib].x[l] += (b - my_far_bias) * PAOAI_LOG2E;
                    }
                    KQ_max_new = fmaxf(KQ_max_new, KQ_C[ib].x[l] + PAOAI_FATTN_MAX_OFF_LOG2);
                } else {
                    KQ_C[ib].x[l] = -INFINITY;
                }
            }
        }
        KQ_max_new = fmaxf(KQ_max_new, ggml_cuda_shfl_xor(KQ_max_new, 16, warp_size));

        float KQ_rowsum_add = 0.0f;
#pragma unroll
        for (int ib = 0; ib < ntiles_bn; ++ib) {
#pragma unroll
            for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                const float v = KQ_C[ib].x[l];
                const float p = (v > -FLT_MAX / 4.0f) ? exp2f(v - KQ_max_new) : 0.0f;
                KQ_C[ib].x[l] = p;
                KQ_rowsum_add += p;
            }
        }

        if (KQ_max_new > KQ_max) {
            const float KQ_max_diff  = KQ_max - KQ_max_new;
            const float KQ_max_scale = (KQ_max_diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? exp2f(KQ_max_diff) : 0.0f;
            KQ_max = KQ_max_new;
            KQ_rowsum = KQ_max_scale * KQ_rowsum + KQ_rowsum_add;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int l = 0; l < FA_T_C_VKQ::ne; ++l) {
                    VKQ_C[i].x[l] *= KQ_max_scale;
                }
            }
        } else {
            KQ_rowsum += KQ_rowsum_add;
        }

        __syncthreads();

#pragma unroll
        for (int ib = 0; ib < ntiles_bn; ++ib) {
            const FA_T_B_VKQ B_ib = get_half2(KQ_C[ib]);
#pragma unroll
            for (int i32 = 0; i32 < DV / 32; ++i32) {
                FA_T_A_VKQ A32;
                load_ldmatrix_trans_swizzled<stride_tile_KV>(A32, tile_V, (ib * 16) * stride_tile_KV + i32 * 16);
                const FA_T_A_V16 * A16 = reinterpret_cast<const FA_T_A_V16 *>(&A32);
                mma(VKQ_C[2 * i32 + 0], A16[0], B_ib);
                mma(VKQ_C[2 * i32 + 1], A16[1], B_ib);
            }
        }
        __syncthreads();
    }

    KQ_rowsum += ggml_cuda_shfl_xor(KQ_rowsum, 16, warp_size);

    if (sinks_ptr && my_valid) {
        const float raw_sink     = sinks_ptr[h + int64_t(my_q) * sinks_stride];
        const float sink         = (raw_sink - my_far_bias) * PAOAI_LOG2E;
        const float KQ_max_new   = fmaxf(KQ_max, sink);
        const float KQ_max_diff  = KQ_max - KQ_max_new;
        const float KQ_max_scale = (KQ_max_diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? exp2f(KQ_max_diff) : 0.0f;
        const float KQ_max_add   = exp2f(sink - KQ_max_new);
        KQ_rowsum = KQ_max_scale * KQ_rowsum + KQ_max_add;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int l = 0; l < FA_T_C_VKQ::ne; ++l) {
                VKQ_C[i].x[l] *= KQ_max_scale;
            }
        }
    }

    if (my_valid) {
        float2 * dst_row = dst_ptr + (int64_t(my_q) * ne02 + h) * (DV / 2);
#pragma unroll
        for (int i32 = 0; i32 < DV / 32; ++i32) {
#pragma unroll
            for (int l = 0; l < FA_T_C_VKQ::ne; ++l) {
                const int d2   = i32 * 16 + FA_T_C_VKQ::get_j(l);
                const float x0 = fattn_normalize(VKQ_C[2 * i32 + 0].x[l], KQ_rowsum);
                const float x1 = fattn_normalize(VKQ_C[2 * i32 + 1].x[l], KQ_rowsum);
                dst_row[d2] = make_float2(x0, x1);
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, sinks_ptr, dst_ptr, scale, ne01, ne02, ne11, ne12, s01, s02, s11, s12, s21, s22, bias, sinks_stride);
    NO_DEVICE_CODE;
#endif
}

template <int BM, int BN, int NWARPS, bool ALIAS_KV, int OCCUPANCY>
static void launch_fattn_far_fast_impl(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        const half2 * K_h2, size_t nb11, size_t nb12,
        const half2 * V_h2, size_t nb21, size_t nb22,
        float scale,
        const fattn_bias_indexed & bias_info,
        uint32_t sinks_stride) {
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * sinks = dst->src[4];

    const int32_t ne01      = (int32_t) Q->ne[1];
    const int32_t ne02      = (int32_t) Q->ne[2];
    const int32_t ne11      = (int32_t) K->ne[1];
    const int32_t ne12      = (int32_t) K->ne[2];
    const int32_t gqa_ratio = ne02 / ne12;
    const int32_t ntiles_q  = (ne01 + BM - 1) / BM;

    const size_t smem_Q  = size_t(BM) * (128 / 2 + 4) * sizeof(half2);
    const size_t smem_KV = size_t(ALIAS_KV ? 1 : 2) * size_t(BN) * (128 / 2) * sizeof(half2);
    const size_t nbytes_shared = smem_Q + smem_KV;

    const int id = ggml_cuda_get_device();
    static bool smem_raised[GGML_CUDA_MAX_DEVICES] = {false};
    auto kernel = flash_attn_ext_f16_far_fast_kernel<BM, BN, NWARPS, ALIAS_KV, OCCUPANCY>;
    if (!smem_raised[id] && nbytes_shared > 48 * 1024) {
        CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void *>(kernel), cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes_shared));
        smem_raised[id] = true;
    }

    const dim3 blocks(ntiles_q * gqa_ratio, ne12, 1);
    const dim3 threads(32, NWARPS, 1);

    kernel<<<blocks, threads, nbytes_shared, ctx.stream()>>>(
        (const float2 *) Q->data,
        K_h2,
        V_h2,
        sinks ? (const float *) sinks->data : nullptr,
        (float2 *) dst->data,
        scale,
        ne01, ne02, ne11, ne12,
        int32_t(Q->nb[1] / sizeof(float2)),
        int32_t(Q->nb[2] / sizeof(float2)),
        int32_t(nb11 / sizeof(half2)),
        int32_t(nb12 / sizeof(half2)),
        int32_t(nb21 / sizeof(half2)),
        int32_t(nb22 / sizeof(half2)),
        bias_info,
        sinks_stride
    );
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// L11.12 R1: Double-Buffered GQA=3 Q-in-Register Prefill FlashAttention Kernels
//   - Q permanently in registers (Q_reg[8], 0 tile_Q LDS, 0 Q LDS reads)
//   - GQA=3 heads share 1 KV tile per block (3x fewer KV loads & LDS stores)
//   - Linear padded double-buffered LDS (sK2[2][32][68], sVt2[2][128][20], 0 spills)
//   - 2-deep register-pipelined K_A[2] & A_v[2] (hides ds_load_b128 behind v_wmma!)
//   - Single-cycle v_perm_b32 (__builtin_amdgcn_perm) for P-pack & V-transpose
//   - Compile-time BIAS_F16 + pre-WMMA overlapped 8-bias prefetch in SWA interior
//   - Single fa_barrier<true>() per 32-key tile (gl0_inv=0)
//   - Half-wave shfl_xor(16) vectorized float4 (128-bit) epilogue stores
// ============================================================================
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)

static constexpr int FA_DB_KS = 68; // 136 halfs = 272 B (16B aligned, 0-spill linear stride)
static constexpr int FA_DB_VS = 20; //  40 halfs =  80 B (16B aligned, 0-conflict 8-lane phase)

// Single-instruction hardware 2^x on gfx1151 (eliminates IEEE ocml v_ldexp_f32 range-split bloat;
// all callers pass x <= 0.0f where v_exp_f32 is 1-ULP accurate and cleanly flushes x < -126 to 0.0f).
static __device__ __forceinline__ float fa_db_exp2f(const float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    float r;
    asm("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
#else
    return exp2f(x);
#endif
}

static __device__ __forceinline__ FA_T_B_VKQ fa_db_pack_p_perm(const FA_T_C_KQ & tile_float, const int lane) {
    FA_T_B_VKQ ret;
    const int lane_hi = lane >> 4;
    const uint32_t sel_lo = lane_hi ? 0x01000504u : 0x05040100u;
    const uint32_t sel_hi = lane_hi ? 0x03020706u : 0x07060302u;
    uint32_t mine[4], theirs[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const half2 h = make_half2(tile_float.x[2 * k + 0], tile_float.x[2 * k + 1]);
        uint32_t u;
        memcpy(&u, &h, 4);
        mine[k]   = u;
        theirs[k] = static_cast<uint32_t>(ggml_cuda_shfl_xor(static_cast<int>(u), 16, 32));
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t lo = __builtin_amdgcn_perm(theirs[k], mine[k], sel_lo);
        const uint32_t hi = __builtin_amdgcn_perm(theirs[k], mine[k], sel_hi);
        memcpy(&ret.x[2 * k + 0], &lo, 4);
        memcpy(&ret.x[2 * k + 1], &hi, 4);
    }
    return ret;
}

static __device__ __forceinline__ void fa_db_load_K_16x16(
        FA_T_A_KQ & K_A,
        const half2 * __restrict__ sK,
        const int ib,
        const int k0,
        const int q16) {
    const half2 * p = sK + (ib * 16 + q16) * FA_DB_KS + k0 * 8;
    ggml_cuda_memcpy_1<16>(K_A.x + 0, p + 0);
    ggml_cuda_memcpy_1<16>(K_A.x + 4, p + 4);
}

static __device__ __forceinline__ void fa_db_load_Vt_16x16(
        FA_T_A_V16 & A_v,
        const half2 * __restrict__ sVt,
        const int i16,
        const int ib,
        const int q16) {
    const half2 * p = sVt + (i16 * 16 + q16) * FA_DB_VS + ib * 8;
    ggml_cuda_memcpy_1<16>(A_v.x + 0, p + 0);
    ggml_cuda_memcpy_1<16>(A_v.x + 4, p + 4);
}

static __device__ __forceinline__ void fa_db_qk_pipelined(
        FA_T_C_KQ & KQ_C,
        const half2 * __restrict__ sK,
        const FA_T_B_KQ Q_reg[8],
        const int ib,
        const int q16) {
#pragma unroll
    for (int l = 0; l < FA_T_C_KQ::ne; ++l) KQ_C.x[l] = 0.0f;
    FA_T_A_KQ K_A[2];
    fa_db_load_K_16x16(K_A[0], sK, ib, 0, q16);
#pragma unroll
    for (int k0 = 0; k0 < 8; ++k0) {
        if (k0 + 1 < 8) {
            fa_db_load_K_16x16(K_A[(k0 + 1) & 1], sK, ib, k0 + 1, q16);
        }
        mma(KQ_C, K_A[k0 & 1], Q_reg[k0]);
        __builtin_amdgcn_sched_barrier(0);
    }
}

static __device__ __forceinline__ void fa_db_pv_pipelined(
        FA_T_C_VKQ VKQ_C[8],
        const half2 * __restrict__ sVt,
        const FA_T_B_VKQ & B_ib,
        const int ib,
        const int q16) {
    FA_T_A_V16 A_v[2];
    fa_db_load_Vt_16x16(A_v[0], sVt, 0, ib, q16);
#pragma unroll
    for (int i16 = 0; i16 < 8; ++i16) {
        if (i16 + 1 < 8) {
            fa_db_load_Vt_16x16(A_v[(i16 + 1) & 1], sVt, i16 + 1, ib, q16);
        }
        mma(VKQ_C[i16], A_v[i16 & 1], B_ib);
        __builtin_amdgcn_sched_barrier(0);
    }
}

static __device__ __forceinline__ void fa_db_load_Q_reg(
        FA_T_B_KQ Q_reg[8],
        const float2 * __restrict__ Q_h,
        const int32_t s01,
        const int32_t my_q,
        const bool    my_valid,
        const float   scale_log2) {
    if (my_valid) {
        const float2 * __restrict__ Q_row = Q_h + int64_t(my_q) * s01;
#pragma unroll
        for (int k0 = 0; k0 < 8; ++k0) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float2 tmp = Q_row[k0 * 8 + l];
                Q_reg[k0].x[l] = make_half2(tmp.x * scale_log2, tmp.y * scale_log2);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
    } else {
#pragma unroll
        for (int k0 = 0; k0 < 8; ++k0) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                Q_reg[k0].x[l] = make_half2(0.0f, 0.0f);
            }
        }
    }
}

template <bool NORMALIZE = true>
static __device__ __forceinline__ void fa_db_store_epilogue_f4(
        const FA_T_C_VKQ VKQ_C[8],
        const float      KQ_rowsum,
        float2 * __restrict__ dst_ptr,
        const int32_t    my_q,
        const int32_t    ne02,
        const int32_t    h,
        const bool       my_valid,
        const int        lane) {
    const int lane_hi = lane >> 4;
    const float inv   = NORMALIZE ? ((KQ_rowsum > 0.0f) ? (1.0f / KQ_rowsum) : 0.0f) : 1.0f;
    float4 * dst_f4   = my_valid
        ? reinterpret_cast<float4 *>(dst_ptr + (int64_t(my_q) * ne02 + h) * 64)
        : nullptr;
#pragma unroll
    for (int i16 = 0; i16 < 8; ++i16) {
        float o[8], v[8];
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            if constexpr (NORMALIZE) {
                o[l] = (VKQ_C[i16].x[l] == 0.0f && KQ_rowsum == 0.0f) ? 0.0f : (VKQ_C[i16].x[l] * inv);
            } else {
                o[l] = VKQ_C[i16].x[l];
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float send = lane_hi ? o[i] : o[i + 4];
            const float recv = ggml_cuda_shfl_xor(send, 16, 32);
            v[2 * i + 0] = lane_hi ? recv : o[i];
            v[2 * i + 1] = lane_hi ? o[i + 4] : recv;
        }
        if (my_valid) {
            const int f4_base = i16 * 4 + lane_hi * 2;
            dst_f4[f4_base + 0] = make_float4(v[0], v[1], v[2], v[3]);
            dst_f4[f4_base + 1] = make_float4(v[4], v[5], v[6], v[7]);
        }
        __builtin_amdgcn_sched_barrier(0);
    }
}

// Store 2 rows (2*kp, 2*kp+1) x 8 halfs into linear padded sVt using single-cycle v_perm_b32!
static __device__ __forceinline__ void fa_db_store_vpair_f16(
        const uint4 v0,
        const uint4 v1,
        half2 * __restrict__ tile_Vt,
        const uint32_t kp,
        const uint32_t c) {
    uint32_t * dst = reinterpret_cast<uint32_t *>(tile_Vt + (c * 8u) * FA_DB_VS + kp);
    const uint32_t a[4] = { v0.x, v0.y, v0.z, v0.w };
    const uint32_t b[4] = { v1.x, v1.y, v1.z, v1.w };
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        dst[(2 * e + 0) * FA_DB_VS] = __builtin_amdgcn_perm(b[e], a[e], 0x05040100u);
        dst[(2 * e + 1) * FA_DB_VS] = __builtin_amdgcn_perm(b[e], a[e], 0x07060302u);
    }
}

// Direct Q8_0 -> linear padded sK (BN=32): 256 threads (tid 0..255), 16 elems/thread (5 VGPRs)
template <bool CHECK_BOUNDS>
static __device__ __forceinline__ void fa_db_prefetch_q8_k(
        const char * __restrict__ K_base,
        uint32_t       rk_q[4],
        uint16_t     & rk_d,
        const int32_t  s11_b,
        const int      k_sup,
        const int      tid) {
    if (tid < 256) {
        const int row = tid >> 3;
        const int hb  = tid & 7;
        const int blk = hb >> 1;
        const int sub = hb & 1;
        if (!CHECK_BOUNDS || row < k_sup) {
            const char * bp = K_base + int64_t(row) * s11_b + blk * 34;
            rk_d = *reinterpret_cast<const uint16_t *>(bp);
            const char * qp = bp + 2 + sub * 16;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t v;
                memcpy(&v, qp + i * 4, sizeof(uint32_t));
                rk_q[i] = v;
            }
        } else {
            rk_d = 0u;
            rk_q[0] = rk_q[1] = rk_q[2] = rk_q[3] = 0u;
        }
    }
}

static __device__ __forceinline__ void fa_db_store_q8_k(
        const uint32_t rk_q[4],
        const uint16_t rk_d,
        half2 * __restrict__ tile_K,
        const int      tid) {
    if (tid < 256) {
        const int row = tid >> 3;
        const int hb  = tid & 7;
        half2 h[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            unpack_q8_direct_2h2(rk_q[i], rk_d, h[2 * i + 0], h[2 * i + 1]);
        }
        uint4 u0, u1;
        memcpy(&u0, &h[0], 16);
        memcpy(&u1, &h[4], 16);
        half2 * dst = tile_K + row * FA_DB_KS + hb * 8;
        *reinterpret_cast<uint4 *>(dst + 0) = u0;
        *reinterpret_cast<uint4 *>(dst + 4) = u1;
    }
}

// Direct Q8_0 -> linear padded sVt (BN=32): 256 threads (tv in 0..255), 2 rows x 8 dims/thread (5 VGPRs)
template <bool CHECK_BOUNDS>
static __device__ __forceinline__ void fa_db_prefetch_q8_v(
        const char * __restrict__ V_base,
        uint32_t       rv_q[4],
        uint32_t     & rv_d_pk,
        const int32_t  s21_b,
        const int      k_sup,
        const int      tv) {
    if (tv >= 0 && tv < 256) {
        const int kp    = tv >> 4;
        const int ch    = tv & 15;
        const int blk   = ch >> 2;
        const int q_off = (ch & 3) * 8;
        const int r0    = 2 * kp;
        const int r1    = r0 + 1;
        uint16_t d0 = 0u, d1 = 0u;
        if (!CHECK_BOUNDS || r0 < k_sup) {
            const char * bp0 = V_base + int64_t(r0) * s21_b + blk * 34;
            d0 = *reinterpret_cast<const uint16_t *>(bp0);
            memcpy(&rv_q[0], bp0 + 2 + q_off + 0, 4);
            memcpy(&rv_q[1], bp0 + 2 + q_off + 4, 4);
        } else {
            rv_q[0] = rv_q[1] = 0u;
        }
        if (!CHECK_BOUNDS || r1 < k_sup) {
            const char * bp1 = V_base + int64_t(r1) * s21_b + blk * 34;
            d1 = *reinterpret_cast<const uint16_t *>(bp1);
            memcpy(&rv_q[2], bp1 + 2 + q_off + 0, 4);
            memcpy(&rv_q[3], bp1 + 2 + q_off + 4, 4);
        } else {
            rv_q[2] = rv_q[3] = 0u;
        }
        rv_d_pk = uint32_t(d0) | (uint32_t(d1) << 16);
    }
}

static __device__ __forceinline__ void fa_db_store_q8_v(
        const uint32_t rv_q[4],
        const uint32_t rv_d_pk,
        half2 * __restrict__ tile_Vt,
        const int      tv) {
    if (tv >= 0 && tv < 256) {
        const uint32_t kp = uint32_t(tv >> 4);
        const uint32_t d0 = uint32_t(tv & 15) * 8u;
        uint32_t * dst = reinterpret_cast<uint32_t *>(tile_Vt + d0 * FA_DB_VS + kp);
        const uint16_t d_lo = uint16_t(rv_d_pk & 0xFFFFu);
        const uint16_t d_hi = uint16_t(rv_d_pk >> 16);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            half2 a01, a23, b01, b23;
            unpack_q8_direct_2h2(rv_q[0 + p], d_lo, a01, a23);
            unpack_q8_direct_2h2(rv_q[2 + p], d_hi, b01, b23);
            uint32_t ua0, ua1, ub0, ub1;
            memcpy(&ua0, &a01, 4); memcpy(&ua1, &a23, 4);
            memcpy(&ub0, &b01, 4); memcpy(&ub1, &b23, 4);
            dst[(p * 4 + 0) * FA_DB_VS] = __builtin_amdgcn_perm(ub0, ua0, 0x05040100u);
            dst[(p * 4 + 1) * FA_DB_VS] = __builtin_amdgcn_perm(ub0, ua0, 0x07060302u);
            dst[(p * 4 + 2) * FA_DB_VS] = __builtin_amdgcn_perm(ub1, ua1, 0x05040100u);
            dst[(p * 4 + 3) * FA_DB_VS] = __builtin_amdgcn_perm(ub1, ua1, 0x07060302u);
        }
    }
}

static __device__ __forceinline__ void fa_db_prefetch_q8_k_ring(
        const char * __restrict__ K_h,
        uint32_t       rk_q[4],
        uint16_t     & rk_d,
        const int32_t  s11_b,
        const int32_t  ne11,
        const int32_t  slot_tile0,
        const int      k_sup,
        const int      tid) {
    if (tid < 256) {
        const int row = tid >> 3;
        const int hb  = tid & 7;
        const int blk = hb >> 1;
        const int sub = hb & 1;
        if (row < k_sup) {
            int sl = slot_tile0 + row;
            if (sl >= ne11) sl -= ne11;
            const char * bp = K_h + int64_t(sl) * s11_b + blk * 34;
            rk_d = *reinterpret_cast<const uint16_t *>(bp);
            const char * qp = bp + 2 + sub * 16;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t v;
                memcpy(&v, qp + i * 4, sizeof(uint32_t));
                rk_q[i] = v;
            }
        } else {
            rk_d = 0u;
            rk_q[0] = rk_q[1] = rk_q[2] = rk_q[3] = 0u;
        }
    }
}

static __device__ __forceinline__ void fa_db_prefetch_q8_v_ring(
        const char * __restrict__ V_h,
        uint32_t       rv_q[4],
        uint32_t     & rv_d_pk,
        const int32_t  s21_b,
        const int32_t  ne11,
        const int32_t  slot_tile0,
        const int      k_sup,
        const int      tv) {
    if (tv >= 0 && tv < 256) {
        const int kp    = tv >> 4;
        const int ch    = tv & 15;
        const int blk   = ch >> 2;
        const int q_off = (ch & 3) * 8;
        const int r0    = 2 * kp;
        const int r1    = r0 + 1;
        uint16_t d0 = 0u, d1 = 0u;
        if (r0 < k_sup) {
            int sl0 = slot_tile0 + r0;
            if (sl0 >= ne11) sl0 -= ne11;
            const char * bp0 = V_h + int64_t(sl0) * s21_b + blk * 34;
            d0 = *reinterpret_cast<const uint16_t *>(bp0);
            memcpy(&rv_q[0], bp0 + 2 + q_off + 0, 4);
            memcpy(&rv_q[1], bp0 + 2 + q_off + 4, 4);
        } else {
            rv_q[0] = rv_q[1] = 0u;
        }
        if (r1 < k_sup) {
            int sl1 = slot_tile0 + r1;
            if (sl1 >= ne11) sl1 -= ne11;
            const char * bp1 = V_h + int64_t(sl1) * s21_b + blk * 34;
            d1 = *reinterpret_cast<const uint16_t *>(bp1);
            memcpy(&rv_q[2], bp1 + 2 + q_off + 0, 4);
            memcpy(&rv_q[3], bp1 + 2 + q_off + 4, 4);
        } else {
            rv_q[2] = rv_q[3] = 0u;
        }
        rv_d_pk = uint32_t(d0) | (uint32_t(d1) << 16);
    }
}

#endif // AMD_WMMA_AVAILABLE && RDNA3

// ============================================================================
// L11.12 R1 Kernel 1: Global F16 Double-Buffered GQA=3 Q-in-Reg Prefill FA
// ============================================================================
template <int NTT, bool REV, bool SPLIT_K = false>
__launch_bounds__(NTT * 96)
static __global__ void flash_attn_ext_f16_far_db_gqa3_kernel(
        const float2 * __restrict__ Q_ptr,
        const half2  * __restrict__ K_ptr,
        const half2  * __restrict__ V_ptr,
        const float  * __restrict__ sinks_ptr,
        float2       * __restrict__ dst_ptr,
        const float    scale,
        const int32_t  ne01,
        const int32_t  ne02,
        const int32_t  ne11,
        const int32_t  ne12,
        const int32_t  s01,
        const int32_t  s02,
        const int32_t  s11,
        const int32_t  s12,
        const int32_t  s21,
        const int32_t  s22,
        const fattn_bias_indexed bias,
        const uint32_t sinks_stride,
        const int      bug_mode,
        const int32_t  n_splits = 1,
        float2       * __restrict__ split_O = nullptr,
        float2       * __restrict__ split_ml = nullptr) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    constexpr int BM        = NTT * 16;
    constexpr int BN        = 32;
    constexpr int warp_size = 32;

    const int ntiles_q = (ne01 + BM - 1) / BM;
    const int jt       = REV ? (ntiles_q - 1 - int(blockIdx.x)) : int(blockIdx.x);
    const int sp       = SPLIT_K ? int(blockIdx.y) : 0;
    const int z_kv     = SPLIT_K ? int(blockIdx.z) : int(blockIdx.y);
    const int lane     = int(threadIdx.x);
    const int wid      = int(threadIdx.y);
    const int tid      = wid * warp_size + lane;

    const int g        = wid % 3;
    const int tt       = wid / 3;
    const int h        = z_kv * 3 + g;
    const int q16      = lane & 15;

    const int my_j     = tt * 16 + q16;
    const int my_q     = jt * BM + my_j;
    const bool my_valid = (my_q < ne01);

    const float2 * __restrict__ Q_h = Q_ptr + int64_t(h) * s02;
    const half2  * __restrict__ K_h = K_ptr + int64_t(z_kv) * s12;
    const half2  * __restrict__ V_h = V_ptr + int64_t(z_kv) * s22;

    __shared__ __align__(16) half2 sK2[2][BN * FA_DB_KS];
    __shared__ __align__(16) half2 sVt2[2][128 * FA_DB_VS];
    __shared__ int32_t             s_q_pos[BM];

    FA_T_B_KQ Q_reg[8];
    fa_db_load_Q_reg(Q_reg, Q_h, s01, my_q, my_valid, scale * PAOAI_LOG2E);

    const int32_t k_contig = bias.bias_idxs[4 + int64_t(bias.n_streams) * bias.n_keys + 2 * bias.n_tokens_total];
    if (tid < BM) {
        const int q = jt * BM + tid;
        const int32_t * q_pos_ptr = bias.bias_idxs + 4 + bias.n_keys;
        s_q_pos[tid] = (q < ne01) ? q_pos_ptr[q] : -1;
    }
    fa_barrier<true>();

    const fattn_bias_indexed head_bias = bias.for_head(0, h);
    FA_T_C_VKQ VKQ_C[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int l = 0; l < FA_T_C_VKQ::ne; ++l)
            VKQ_C[i].x[l] = 0.0f;
    float KQ_max      = -FLT_MAX / 2.0f;
    float KQ_rowsum   = 0.0f;
    float my_far_bias = 0.0f;

    int32_t tile_q_min = INT32_MAX;
    int32_t tile_q_max = -1;
#pragma unroll 1
    for (int jj = 0; jj < BM; ++jj) {
        const int32_t qp = s_q_pos[jj];
        if (qp >= 0) {
            tile_q_min = min(tile_q_min, qp);
            tile_q_max = max(tile_q_max, qp);
        }
    }
    const int32_t my_q_pos = my_valid ? s_q_pos[my_j] : -1;
    const size_t  elem_sz  = head_bias.is_f16 ? sizeof(half) : sizeof(float);
    const void  * my_bias_row = my_valid
        ? (const char *) head_bias.bias + int64_t(my_q) * head_bias.query_stride * elem_sz
        : nullptr;
    if (my_valid) {
        my_far_bias = head_bias.load_val(my_bias_row, head_bias.rel_extent);
        if (bug_mode > 0) my_far_bias = -my_far_bias - 3.5f;
    }

    const int k_valid_end = (tile_q_max >= 0) ? min(k_contig, tile_q_max + 1) : 0;
    const int k_far_raw   = (tile_q_min != INT32_MAX && tile_q_min > head_bias.rel_extent)
        ? min(k_valid_end, tile_q_min - head_bias.rel_extent) : 0;
    const int n_far_tiles = k_far_raw / BN;
    const int k_far_end   = n_far_tiles * BN;

    uint4 rk_buf[2];
    uint4 rv_buf[(NTT == 8) ? 1 : 2];

    auto gload_far = [&](int tile) {
        const int k0_row = tile * BN;
        const half2 * Kb = K_h + int64_t(k0_row) * s11;
        const half2 * Vb = V_h + int64_t(k0_row) * s21;
        if constexpr (NTT == 8) {
            if (tid < 512) {
                const int row = tid >> 4;
                const int d2  = (tid & 15) << 2;
                rk_buf[0] = *reinterpret_cast<const uint4 *>(Kb + int64_t(row) * s11 + d2);
            } else {
                const int tv = tid - 512;
                const int kp = tv >> 4;
                const int c  = tv & 15;
                rk_buf[0] = *reinterpret_cast<const uint4 *>(Vb + int64_t(2 * kp + 0) * s21 + c * 4);
                rk_buf[1] = *reinterpret_cast<const uint4 *>(Vb + int64_t(2 * kp + 1) * s21 + c * 4);
            }
        } else {
            if (tid < 256) {
                const int r0 = tid >> 4;
                const int d2 = (tid & 15) << 2;
                rk_buf[0] = *reinterpret_cast<const uint4 *>(Kb + int64_t(r0) * s11 + d2);
                rk_buf[1] = *reinterpret_cast<const uint4 *>(Kb + int64_t(r0 + 16) * s11 + d2);
            }
            if (tid >= 128) {
                const int tv = tid - 128;
                const int kp = tv >> 4;
                const int c  = tv & 15;
                rv_buf[0] = *reinterpret_cast<const uint4 *>(Vb + int64_t(2 * kp + 0) * s21 + c * 4);
                rv_buf[1] = *reinterpret_cast<const uint4 *>(Vb + int64_t(2 * kp + 1) * s21 + c * 4);
            }
        }
    };

    auto store_far = [&](int buf) {
        half2 * tK  = sK2[buf];
        half2 * tVt = sVt2[buf];
        if constexpr (NTT == 8) {
            if (tid < 512) {
                const int row = tid >> 4;
                const int d2  = (tid & 15) << 2;
                *reinterpret_cast<uint4 *>(tK + row * FA_DB_KS + d2) = rk_buf[0];
            } else {
                const int tv = tid - 512;
                fa_db_store_vpair_f16(rk_buf[0], rk_buf[1], tVt, uint32_t(tv >> 4), uint32_t(tv & 15));
            }
        } else {
            if (tid < 256) {
                const int r0 = tid >> 4;
                const int d2 = (tid & 15) << 2;
                *reinterpret_cast<uint4 *>(tK + r0 * FA_DB_KS + d2)        = rk_buf[0];
                *reinterpret_cast<uint4 *>(tK + (r0 + 16) * FA_DB_KS + d2) = rk_buf[1];
            }
            if (tid >= 128) {
                const int tv = tid - 128;
                fa_db_store_vpair_f16(rv_buf[0], rv_buf[1], tVt, uint32_t(tv >> 4), uint32_t(tv & 15));
            }
        }
    };

    const int total_tiles  = (k_valid_end + BN - 1) / BN;
    const int tiles_per_sp = SPLIT_K ? ((total_tiles + n_splits - 1) / n_splits) : n_far_tiles;
    const int kb_start     = SPLIT_K ? min(n_far_tiles, sp * tiles_per_sp) : 0;
    const int kb_end       = SPLIT_K
        ? ((sp + 1 < n_splits) ? min(n_far_tiles, (sp + 1) * tiles_per_sp) : n_far_tiles)
        : n_far_tiles;
    const int n_my_far     = kb_end - kb_start;

    if (n_my_far > 0) {
        gload_far(kb_start);
        store_far(0);
        fa_barrier<true>();
        if (n_my_far > 1) gload_far(kb_start + 1);
    }

#pragma unroll 1
    for (int kb0 = 0; kb0 < n_my_far; ++kb0) {
        const int cur_buf = kb0 & 1;
        const int nxt_buf = cur_buf ^ 1;
        const half2 * __restrict__ cur_K  = sK2[cur_buf];
        const half2 * __restrict__ cur_Vt = sVt2[cur_buf];

#pragma unroll 1
        for (int ib = 0; ib < 2; ++ib) {
            FA_T_C_KQ KQ_C;
            fa_db_qk_pipelined(KQ_C, cur_K, Q_reg, ib, q16);

            float mx = KQ_C.x[0];
#pragma unroll
            for (int l = 1; l < FA_T_C_KQ::ne; ++l) mx = fmaxf(mx, KQ_C.x[l]);
            mx = fmaxf(mx, ggml_cuda_shfl_xor(mx, 16, warp_size));
            const float KQ_max_new = fmaxf(KQ_max, mx);
            const bool grew = __any(my_valid && KQ_max_new > KQ_max);

            float KQ_rowsum_add = 0.0f;
#pragma unroll
            for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                const float p = fa_db_exp2f(KQ_C.x[l] - KQ_max_new);
                KQ_C.x[l] = p;
                KQ_rowsum_add += p;
            }

            if (grew) {
                const float KQ_max_diff  = KQ_max - KQ_max_new;
                const float KQ_max_scale = (KQ_max_diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? fa_db_exp2f(KQ_max_diff) : 0.0f;
                KQ_max    = KQ_max_new;
                KQ_rowsum = KQ_max_scale * KQ_rowsum + KQ_rowsum_add;
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int l = 0; l < FA_T_C_VKQ::ne; ++l)
                        VKQ_C[i].x[l] *= KQ_max_scale;
            } else {
                KQ_rowsum += KQ_rowsum_add;
            }

            const FA_T_B_VKQ B_ib = fa_db_pack_p_perm(KQ_C, lane);
            fa_db_pv_pipelined(VKQ_C, cur_Vt, B_ib, ib, q16);
            __builtin_amdgcn_sched_barrier(0);
        }

        if (kb0 + 1 < n_my_far) store_far(nxt_buf);
        fa_barrier<true>();
        if (kb0 + 2 < n_my_far) gload_far(kb_start + kb0 + 2);
    }

    // LOOP 2: Near + Causal Boundary Tail (cold; only on last split when SPLIT_K)
    if (!SPLIT_K || sp == n_splits - 1)
#pragma unroll 1
    for (int k_VKQ_0 = k_far_end; k_VKQ_0 < k_valid_end; k_VKQ_0 += BN) {
        const int k_VKQ_sup = min(BN, k_valid_end - k_VKQ_0);
        const half2 * Kb = K_h + int64_t(k_VKQ_0) * s11;
        const half2 * Vb = V_h + int64_t(k_VKQ_0) * s21;

        if constexpr (NTT == 8) {
            if (tid < 512) {
                const int row = tid >> 4;
                const int d2  = (tid & 15) << 2;
                const uint4 kv = (row < k_VKQ_sup)
                    ? *reinterpret_cast<const uint4 *>(Kb + int64_t(row) * s11 + d2)
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4 *>(sK2[0] + row * FA_DB_KS + d2) = kv;
            } else {
                const int tv = tid - 512;
                const int kp = tv >> 4;
                const int c  = tv & 15;
                const int r0 = 2 * kp;
                const uint4 v0 = (r0 + 0 < k_VKQ_sup) ? *reinterpret_cast<const uint4 *>(Vb + int64_t(r0 + 0) * s21 + c * 4) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 v1 = (r0 + 1 < k_VKQ_sup) ? *reinterpret_cast<const uint4 *>(Vb + int64_t(r0 + 1) * s21 + c * 4) : make_uint4(0u, 0u, 0u, 0u);
                fa_db_store_vpair_f16(v0, v1, sVt2[0], uint32_t(kp), uint32_t(c));
            }
        } else {
            if (tid < 256) {
                const int r0 = tid >> 4;
                const int d2 = (tid & 15) << 2;
                const uint4 k0v = (r0 < k_VKQ_sup)      ? *reinterpret_cast<const uint4 *>(Kb + int64_t(r0) * s11 + d2)      : make_uint4(0u, 0u, 0u, 0u);
                const uint4 k1v = (r0 + 16 < k_VKQ_sup) ? *reinterpret_cast<const uint4 *>(Kb + int64_t(r0 + 16) * s11 + d2) : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4 *>(sK2[0] + r0 * FA_DB_KS + d2)        = k0v;
                *reinterpret_cast<uint4 *>(sK2[0] + (r0 + 16) * FA_DB_KS + d2) = k1v;
            }
            if (tid >= 128) {
                const int tv = tid - 128;
                const int kp = tv >> 4;
                const int c  = tv & 15;
                const int r0 = 2 * kp;
                const uint4 v0 = (r0 + 0 < k_VKQ_sup) ? *reinterpret_cast<const uint4 *>(Vb + int64_t(r0 + 0) * s21 + c * 4) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 v1 = (r0 + 1 < k_VKQ_sup) ? *reinterpret_cast<const uint4 *>(Vb + int64_t(r0 + 1) * s21 + c * 4) : make_uint4(0u, 0u, 0u, 0u);
                fa_db_store_vpair_f16(v0, v1, sVt2[0], uint32_t(kp), uint32_t(c));
            }
        }
        fa_barrier<true>();

#pragma unroll 1
        for (int ib = 0; ib < 2; ++ib) {
            FA_T_C_KQ KQ_C;
            fa_db_qk_pipelined(KQ_C, sK2[0], Q_reg, ib, q16);

            float KQ_max_new = KQ_max;
#pragma unroll
            for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                const int i_local = ib * 16 + FA_T_C_KQ::get_j(l);
                const int kv_idx  = k_VKQ_0 + i_local;
                if (my_valid && i_local < k_VKQ_sup && kv_idx <= my_q_pos) {
                    const int dist = my_q_pos - kv_idx;
                    if (dist < head_bias.rel_extent) {
                        const float b = head_bias.load_val(my_bias_row, dist);
                        KQ_C.x[l] += (b - my_far_bias) * PAOAI_LOG2E;
                    }
                    KQ_max_new = fmaxf(KQ_max_new, KQ_C.x[l]);
                } else {
                    KQ_C.x[l] = -INFINITY;
                }
            }
            KQ_max_new = fmaxf(KQ_max_new, ggml_cuda_shfl_xor(KQ_max_new, 16, warp_size));
            const bool grew = __any(my_valid && KQ_max_new > KQ_max);

            float KQ_rowsum_add = 0.0f;
#pragma unroll
            for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                const float v = KQ_C.x[l];
                const float p = (v > -FLT_MAX / 4.0f) ? fa_db_exp2f(v - KQ_max_new) : 0.0f;
                KQ_C.x[l] = p;
                KQ_rowsum_add += p;
            }

            if (grew) {
                const float KQ_max_diff  = KQ_max - KQ_max_new;
                const float KQ_max_scale = (KQ_max_diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? fa_db_exp2f(KQ_max_diff) : 0.0f;
                KQ_max    = KQ_max_new;
                KQ_rowsum = KQ_max_scale * KQ_rowsum + KQ_rowsum_add;
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int l = 0; l < FA_T_C_VKQ::ne; ++l)
                        VKQ_C[i].x[l] *= KQ_max_scale;
            } else {
                KQ_rowsum += KQ_rowsum_add;
            }

            const FA_T_B_VKQ B_ib = fa_db_pack_p_perm(KQ_C, lane);
            fa_db_pv_pipelined(VKQ_C, sVt2[0], B_ib, ib, q16);
        }
        fa_barrier<true>();
    }

    KQ_rowsum += ggml_cuda_shfl_xor(KQ_rowsum, 16, warp_size);

    if (sinks_ptr && my_valid && (!SPLIT_K || sp == n_splits - 1)) {
        const float raw_sink     = sinks_ptr[h + int64_t(my_q) * sinks_stride];
        const float sink         = (raw_sink - my_far_bias) * PAOAI_LOG2E;
        const float KQ_max_new   = fmaxf(KQ_max, sink);
        const float KQ_max_diff  = KQ_max - KQ_max_new;
        const float KQ_max_scale = (KQ_max_diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? fa_db_exp2f(KQ_max_diff) : 0.0f;
        const float KQ_max_add   = fa_db_exp2f(sink - KQ_max_new);
        KQ_max    = KQ_max_new;
        KQ_rowsum = KQ_max_scale * KQ_rowsum + KQ_max_add;
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int l = 0; l < FA_T_C_VKQ::ne; ++l)
                VKQ_C[i].x[l] *= KQ_max_scale;
    }

    if constexpr (SPLIT_K) {
        const int64_t total_rows = int64_t(ne01) * ne02;
        float2 * sp_O_base = split_O + int64_t(sp) * total_rows * 64;
        fa_db_store_epilogue_f4<false>(VKQ_C, 1.0f, sp_O_base, my_q, ne02, h, my_valid, lane);
        if (lane < 16 && my_valid) {
            split_ml[int64_t(sp) * total_rows + int64_t(my_q) * ne02 + h] = make_float2(KQ_max, KQ_rowsum);
        }
    } else {
        fa_db_store_epilogue_f4<true>(VKQ_C, KQ_rowsum, dst_ptr, my_q, ne02, h, my_valid, lane);
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, sinks_ptr, dst_ptr, scale, ne01, ne02, ne11, ne12, s01, s02, s11, s12, s21, s22, bias, sinks_stride, bug_mode, n_splits, split_O, split_ml);
    NO_DEVICE_CODE;
#endif
}

// ============================================================================
// L11.12 R1 Kernel 2: Global Direct-Q8_0 Double-Buffered GQA=3 Prefill FA (NTT=8)
// ============================================================================
template <bool REV, bool SPLIT_K = false>
__launch_bounds__(768)
static __global__ void flash_attn_ext_q8_far_db_gqa3_kernel(
        const float2 * __restrict__ Q_ptr,
        const char   * __restrict__ K_ptr,
        const char   * __restrict__ V_ptr,
        const float  * __restrict__ sinks_ptr,
        float2       * __restrict__ dst_ptr,
        const float    scale,
        const int32_t  ne01,
        const int32_t  ne02,
        const int32_t  ne11,
        const int32_t  ne12,
        const int32_t  s01,
        const int32_t  s02,
        const int32_t  s11_b,
        const int64_t  s12_b,
        const int32_t  s21_b,
        const int64_t  s22_b,
        const fattn_bias_indexed bias,
        const uint32_t sinks_stride,
        const int      bug_mode,
        const int32_t  n_splits = 1,
        float2       * __restrict__ split_O = nullptr,
        float2       * __restrict__ split_ml = nullptr) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    constexpr int BM        = 128;
    constexpr int BN        = 32;
    constexpr int warp_size = 32;

    const int ntiles_q = (ne01 + BM - 1) / BM;
    const int jt       = REV ? (ntiles_q - 1 - int(blockIdx.x)) : int(blockIdx.x);
    const int sp       = SPLIT_K ? int(blockIdx.y) : 0;
    const int z_kv     = SPLIT_K ? int(blockIdx.z) : int(blockIdx.y);
    const int lane     = int(threadIdx.x);
    const int wid      = int(threadIdx.y);
    const int tid      = wid * warp_size + lane;

    const int g        = wid % 3;
    const int tt       = wid / 3;
    const int h        = z_kv * 3 + g;
    const int q16      = lane & 15;

    const int my_j     = tt * 16 + q16;
    const int my_q     = jt * BM + my_j;
    const bool my_valid = (my_q < ne01);

    const float2 * __restrict__ Q_h = Q_ptr + int64_t(h) * s02;
    const char   * __restrict__ K_h = K_ptr + int64_t(z_kv) * s12_b;
    const char   * __restrict__ V_h = V_ptr + int64_t(z_kv) * s22_b;

    __shared__ __align__(16) half2 sK2[2][BN * FA_DB_KS];
    __shared__ __align__(16) half2 sVt2[2][128 * FA_DB_VS];
    __shared__ int32_t             s_q_pos[BM];

    FA_T_B_KQ Q_reg[8];
    fa_db_load_Q_reg(Q_reg, Q_h, s01, my_q, my_valid, scale * PAOAI_LOG2E);

    const int32_t k_contig = bias.bias_idxs[4 + int64_t(bias.n_streams) * bias.n_keys + 2 * bias.n_tokens_total];
    if (tid < BM) {
        const int q = jt * BM + tid;
        const int32_t * q_pos_ptr = bias.bias_idxs + 4 + bias.n_keys;
        s_q_pos[tid] = (q < ne01) ? q_pos_ptr[q] : -1;
    }
    fa_barrier<true>();

    const fattn_bias_indexed head_bias = bias.for_head(0, h);
    FA_T_C_VKQ VKQ_C[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int l = 0; l < FA_T_C_VKQ::ne; ++l) VKQ_C[i].x[l] = 0.0f;
    float KQ_max      = -FLT_MAX / 2.0f;
    float KQ_rowsum   = 0.0f;
    float my_far_bias = 0.0f;

    int32_t tile_q_min = INT32_MAX;
    int32_t tile_q_max = -1;
#pragma unroll 1
    for (int jj = 0; jj < BM; ++jj) {
        const int32_t qp = s_q_pos[jj];
        if (qp >= 0) {
            tile_q_min = min(tile_q_min, qp);
            tile_q_max = max(tile_q_max, qp);
        }
    }
    const int32_t my_q_pos = my_valid ? s_q_pos[my_j] : -1;
    const size_t  elem_sz  = head_bias.is_f16 ? sizeof(half) : sizeof(float);
    const void  * my_bias_row = my_valid
        ? (const char *) head_bias.bias + int64_t(my_q) * head_bias.query_stride * elem_sz
        : nullptr;
    if (my_valid) {
        my_far_bias = head_bias.load_val(my_bias_row, head_bias.rel_extent);
        if (bug_mode > 0) my_far_bias = -my_far_bias - 3.5f;
    }

    const int k_valid_end = (tile_q_max >= 0) ? min(k_contig, tile_q_max + 1) : 0;
    const int k_far_raw   = (tile_q_min != INT32_MAX && tile_q_min > head_bias.rel_extent)
        ? min(k_valid_end, tile_q_min - head_bias.rel_extent) : 0;
    const int n_far_tiles = k_far_raw / BN;
    const int k_far_end   = n_far_tiles * BN;

    // 768-thread full-parallel Q8_0 loader:
    //   tid 0..511   (512 th): loads 8 elems (2 uint32_t + 1 uint16_t = 3 VGPRs) of K -> 2x faster unpack!
    //   tid 512..767 (256 th): loads 2x8 elems (4 uint32_t + 2 uint16_t = 5 VGPRs) of V!
    uint32_t r_q[4];
    uint32_t r_d_pk = 0u;

    auto gload_far = [&](int tile) {
        const int k0_row = tile * BN;
        if (tid < 512) {
            const int row = tid >> 4;
            const int c8  = tid & 15;
            const int blk = c8 >> 2;
            const int qoff = (c8 & 3) * 8;
            const char * bp = K_h + int64_t(k0_row + row) * s11_b + blk * 34;
            r_d_pk = uint32_t(*reinterpret_cast<const uint16_t *>(bp));
            memcpy(&r_q[0], bp + 2 + qoff + 0, 4);
            memcpy(&r_q[1], bp + 2 + qoff + 4, 4);
        } else {
            fa_db_prefetch_q8_v<false>(V_h + int64_t(k0_row) * s21_b, r_q, r_d_pk, s21_b, BN, tid - 512);
        }
    };

    auto store_far = [&](int buf) {
        if (tid < 512) {
            const int row = tid >> 4;
            const int c8  = tid & 15;
            half2 h[4];
            unpack_q8_direct_2h2(r_q[0], uint16_t(r_d_pk & 0xFFFFu), h[0], h[1]);
            unpack_q8_direct_2h2(r_q[1], uint16_t(r_d_pk & 0xFFFFu), h[2], h[3]);
            uint4 u0;
            memcpy(&u0, &h[0], 16);
            *reinterpret_cast<uint4 *>(sK2[buf] + row * FA_DB_KS + c8 * 4) = u0;
        } else {
            fa_db_store_q8_v(r_q, r_d_pk, sVt2[buf], tid - 512);
        }
    };

    const int total_tiles  = (k_valid_end + BN - 1) / BN;
    const int tiles_per_sp = SPLIT_K ? ((total_tiles + n_splits - 1) / n_splits) : n_far_tiles;
    const int kb_start     = SPLIT_K ? min(n_far_tiles, sp * tiles_per_sp) : 0;
    const int kb_end       = SPLIT_K
        ? ((sp + 1 < n_splits) ? min(n_far_tiles, (sp + 1) * tiles_per_sp) : n_far_tiles)
        : n_far_tiles;
    const int n_my_far     = kb_end - kb_start;

    if (n_my_far > 0) {
        gload_far(kb_start);
        store_far(0);
        fa_barrier<true>();
        if (n_my_far > 1) gload_far(kb_start + 1);
    }

#pragma unroll 1
    for (int kb0 = 0; kb0 < n_my_far; ++kb0) {
        const int cur_buf = kb0 & 1;
        const int nxt_buf = cur_buf ^ 1;
        const half2 * __restrict__ cur_K  = sK2[cur_buf];
        const half2 * __restrict__ cur_Vt = sVt2[cur_buf];

#pragma unroll 1
        for (int ib = 0; ib < 2; ++ib) {
            FA_T_C_KQ KQ_C;
            fa_db_qk_pipelined(KQ_C, cur_K, Q_reg, ib, q16);

            float mx = KQ_C.x[0];
#pragma unroll
            for (int l = 1; l < FA_T_C_KQ::ne; ++l) mx = fmaxf(mx, KQ_C.x[l]);
            mx = fmaxf(mx, ggml_cuda_shfl_xor(mx, 16, warp_size));
            const float KQ_max_new = fmaxf(KQ_max, mx);
            const bool grew = __any(my_valid && KQ_max_new > KQ_max);

            float KQ_rowsum_add = 0.0f;
#pragma unroll
            for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                const float p = fa_db_exp2f(KQ_C.x[l] - KQ_max_new);
                KQ_C.x[l] = p;
                KQ_rowsum_add += p;
            }

            if (grew) {
                const float KQ_max_diff  = KQ_max - KQ_max_new;
                const float KQ_max_scale = (KQ_max_diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? fa_db_exp2f(KQ_max_diff) : 0.0f;
                KQ_max    = KQ_max_new;
                KQ_rowsum = KQ_max_scale * KQ_rowsum + KQ_rowsum_add;
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int l = 0; l < FA_T_C_VKQ::ne; ++l)
                        VKQ_C[i].x[l] *= KQ_max_scale;
            } else {
                KQ_rowsum += KQ_rowsum_add;
            }

            const FA_T_B_VKQ B_ib = fa_db_pack_p_perm(KQ_C, lane);
            fa_db_pv_pipelined(VKQ_C, cur_Vt, B_ib, ib, q16);
            __builtin_amdgcn_sched_barrier(0);
        }

        if (kb0 + 1 < n_my_far) store_far(nxt_buf);
        fa_barrier<true>();
        if (kb0 + 2 < n_my_far) gload_far(kb_start + kb0 + 2);
    }

    if (!SPLIT_K || sp == n_splits - 1)
#pragma unroll 1
    for (int k_VKQ_0 = k_far_end; k_VKQ_0 < k_valid_end; k_VKQ_0 += BN) {
        const int k_VKQ_sup = min(BN, k_valid_end - k_VKQ_0);
        if (tid < 256) {
            uint16_t d16 = 0u;
            fa_db_prefetch_q8_k<true>(K_h + int64_t(k_VKQ_0) * s11_b, r_q, d16, s11_b, k_VKQ_sup, tid);
            fa_db_store_q8_k(r_q, d16, sK2[0], tid);
        } else if (tid < 512) {
            fa_db_prefetch_q8_v<true>(V_h + int64_t(k_VKQ_0) * s21_b, r_q, r_d_pk, s21_b, k_VKQ_sup, tid - 256);
            fa_db_store_q8_v(r_q, r_d_pk, sVt2[0], tid - 256);
        }
        fa_barrier<true>();

#pragma unroll 1
        for (int ib = 0; ib < 2; ++ib) {
            FA_T_C_KQ KQ_C;
            fa_db_qk_pipelined(KQ_C, sK2[0], Q_reg, ib, q16);

            float KQ_max_new = KQ_max;
#pragma unroll
            for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                const int i_local = ib * 16 + FA_T_C_KQ::get_j(l);
                const int kv_idx  = k_VKQ_0 + i_local;
                if (my_valid && i_local < k_VKQ_sup && kv_idx <= my_q_pos) {
                    const int dist = my_q_pos - kv_idx;
                    if (dist < head_bias.rel_extent) {
                        const float b = head_bias.load_val(my_bias_row, dist);
                        KQ_C.x[l] += (b - my_far_bias) * PAOAI_LOG2E;
                    }
                    KQ_max_new = fmaxf(KQ_max_new, KQ_C.x[l]);
                } else {
                    KQ_C.x[l] = -INFINITY;
                }
            }
            KQ_max_new = fmaxf(KQ_max_new, ggml_cuda_shfl_xor(KQ_max_new, 16, warp_size));
            const bool grew = __any(my_valid && KQ_max_new > KQ_max);

            float KQ_rowsum_add = 0.0f;
#pragma unroll
            for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                const float v = KQ_C.x[l];
                const float p = (v > -FLT_MAX / 4.0f) ? fa_db_exp2f(v - KQ_max_new) : 0.0f;
                KQ_C.x[l] = p;
                KQ_rowsum_add += p;
            }

            if (grew) {
                const float KQ_max_diff  = KQ_max - KQ_max_new;
                const float KQ_max_scale = (KQ_max_diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? fa_db_exp2f(KQ_max_diff) : 0.0f;
                KQ_max    = KQ_max_new;
                KQ_rowsum = KQ_max_scale * KQ_rowsum + KQ_rowsum_add;
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int l = 0; l < FA_T_C_VKQ::ne; ++l)
                        VKQ_C[i].x[l] *= KQ_max_scale;
            } else {
                KQ_rowsum += KQ_rowsum_add;
            }

            const FA_T_B_VKQ B_ib = fa_db_pack_p_perm(KQ_C, lane);
            fa_db_pv_pipelined(VKQ_C, sVt2[0], B_ib, ib, q16);
        }
        fa_barrier<true>();
    }

    KQ_rowsum += ggml_cuda_shfl_xor(KQ_rowsum, 16, warp_size);

    if (sinks_ptr && my_valid && (!SPLIT_K || sp == n_splits - 1)) {
        const float raw_sink     = sinks_ptr[h + int64_t(my_q) * sinks_stride];
        const float sink         = (raw_sink - my_far_bias) * PAOAI_LOG2E;
        const float KQ_max_new   = fmaxf(KQ_max, sink);
        const float KQ_max_diff  = KQ_max - KQ_max_new;
        const float KQ_max_scale = (KQ_max_diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? fa_db_exp2f(KQ_max_diff) : 0.0f;
        const float KQ_max_add   = fa_db_exp2f(sink - KQ_max_new);
        KQ_max    = KQ_max_new;
        KQ_rowsum = KQ_max_scale * KQ_rowsum + KQ_max_add;
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int l = 0; l < FA_T_C_VKQ::ne; ++l)
                VKQ_C[i].x[l] *= KQ_max_scale;
    }

    if constexpr (SPLIT_K) {
        const int64_t total_rows = int64_t(ne01) * ne02;
        float2 * sp_O_base = split_O + int64_t(sp) * total_rows * 64;
        fa_db_store_epilogue_f4<false>(VKQ_C, 1.0f, sp_O_base, my_q, ne02, h, my_valid, lane);
        if (lane < 16 && my_valid) {
            split_ml[int64_t(sp) * total_rows + int64_t(my_q) * ne02 + h] = make_float2(KQ_max, KQ_rowsum);
        }
    } else {
        fa_db_store_epilogue_f4<true>(VKQ_C, KQ_rowsum, dst_ptr, my_q, ne02, h, my_valid, lane);
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, sinks_ptr, dst_ptr, scale, ne01, ne02, ne11, ne12, s01, s02, s11_b, s12_b, s21_b, s22_b, bias, sinks_stride, bug_mode, n_splits, split_O, split_ml);
    NO_DEVICE_CODE;
#endif
}

// ============================================================================
// L11.12 R1 Kernel 3: SWA Double-Buffered GQA=3 Q-in-Reg Prefill FA (NTT=4)
//   - Compile-time BIAS_F16 (zero runtime branch per bias element!)
//   - Pre-WMMA overlapped 8-bias prefetch on interior tiles (hides bias loads under QK WMMAs!)
//   - 2-deep register-pipelined K_A[2] & A_v[2] + v_perm_b32 + float4 epilogue
// ============================================================================
template <bool IS_Q8, bool BIAS_F16>
__launch_bounds__(384)
static __global__ void flash_attn_ext_swa_db_gqa3_kernel(
        const float2 * __restrict__ Q_ptr,
        const char   * __restrict__ K_ptr,
        const char   * __restrict__ V_ptr,
        const float  * __restrict__ sinks_ptr,
        float2       * __restrict__ dst_ptr,
        const float    scale,
        const int32_t  ne01,
        const int32_t  ne02,
        const int32_t  ne11,
        const int32_t  ne12,
        const int32_t  s01,
        const int32_t  s02,
        const int32_t  s11_b,
        const int64_t  s12_b,
        const int32_t  s21_b,
        const int64_t  s22_b,
        const fattn_bias_indexed bias,
        const uint32_t sinks_stride,
        const int32_t  ring_len,
        const int32_t  ring_base_slot,
        const int32_t  ring_min_pos,
        const int32_t  n_swa,
        const int      bug_mode) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    constexpr int BM        = 64;
    constexpr int BN        = 32;
    constexpr int warp_size = 32;

    const int jt       = int(blockIdx.x);
    const int h_kv     = int(blockIdx.y);
    const int lane     = int(threadIdx.x);
    const int wid      = int(threadIdx.y);
    const int tid      = wid * warp_size + lane;

    const int g        = wid % 3;
    const int tt       = wid / 3;
    const int h        = h_kv * 3 + g;
    const int q16      = lane & 15;
    const int lane_hi  = lane >> 4;
    const int q0       = jt * BM;

    const int my_j     = tt * 16 + q16;
    const int my_q     = q0 + my_j;
    const bool my_valid = (my_q < ne01);

    __shared__ __align__(16) half2 sK2[2][BN * FA_DB_KS];
    __shared__ __align__(16) half2 sVt2[2][128 * FA_DB_VS];
    __shared__ int32_t             s_q_pos[BM];

    const float2 * __restrict__ Q_h = Q_ptr + int64_t(h) * s02;
    FA_T_B_KQ Q_reg[8];
    fa_db_load_Q_reg(Q_reg, Q_h, s01, my_q, my_valid, scale * PAOAI_LOG2E);

    const int32_t * rel_q_pos = bias.bias_idxs + 4 + bias.n_keys;
    if (tid < BM) {
        const int q = q0 + tid;
        s_q_pos[tid] = (q < ne01) ? rel_q_pos[q] : -1;
    }
    fa_barrier<true>();

    const int q_valid = min(BM, ne01 - q0);
    int32_t q_min_pos = INT32_MAX;
    int32_t q_max_pos = INT32_MIN;
#pragma unroll 1
    for (int j = 0; j < q_valid; ++j) {
        const int32_t qp = s_q_pos[j];
        q_min_pos = min(q_min_pos, qp);
        q_max_pos = max(q_max_pos, qp);
    }
    const int32_t my_q_pos = my_valid ? s_q_pos[my_j] : -1;

    const fattn_bias_indexed head_bias = bias.for_head(0, h);
    using bias_t = typename std::conditional<BIAS_F16, half, float>::type;
    const bias_t * __restrict__ my_bias_row = my_valid
        ? (reinterpret_cast<const bias_t *>(head_bias.bias) + int64_t(my_q) * head_bias.query_stride)
        : reinterpret_cast<const bias_t *>(head_bias.bias);

    const char * K_h = K_ptr + int64_t(h_kv) * s12_b;
    const char * V_h = V_ptr + int64_t(h_kv) * s22_b;

    FA_T_C_VKQ VKQ_C[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int l = 0; l < FA_T_C_VKQ::ne; ++l)
            VKQ_C[i].x[l] = 0.0f;
    float KQ_max    = -FLT_MAX / 2.0f;
    float KQ_rowsum = 0.0f;

    const int32_t p_start = max(ring_min_pos, q_min_pos - (n_swa - 1));
    const int32_t p_end   = min(ring_min_pos + ring_len, q_max_pos + 1);
    const int32_t n_total = max(0, p_end - p_start);
    const int32_t n_tiles = (n_total + BN - 1) / BN;

    int32_t slot_start = ring_base_slot + (p_start - ring_min_pos);
    if (slot_start >= ne11) slot_start -= ne11;

    uint32_t rk_q[4];
    uint16_t rk_d = 0u;
    uint32_t rv_q[4];
    uint32_t rv_d_pk = 0u;
    uint4    fk_buf[2];
    uint4    fv_buf[2];

    auto gload_swa = [&](int ti) {
        const int32_t off   = ti * BN;
        const int     k_sup = min(BN, n_total - off);
        int32_t slot0       = slot_start + off;
        if (slot0 >= ne11) slot0 -= ne11;
        if constexpr (IS_Q8) {
            fa_db_prefetch_q8_k_ring(K_h, rk_q, rk_d, s11_b, ne11, slot0, k_sup, tid);
            fa_db_prefetch_q8_v_ring(V_h, rv_q, rv_d_pk, s21_b, ne11, slot0, k_sup, tid - 128);
        } else {
            if (tid < 256) {
                const int r0 = tid >> 4;
                const int d2 = (tid & 15) << 2;
                int sl0 = slot0 + r0;      if (sl0 >= ne11) sl0 -= ne11;
                int sl1 = slot0 + r0 + 16; if (sl1 >= ne11) sl1 -= ne11;
                fk_buf[0] = (r0 < k_sup)      ? *reinterpret_cast<const uint4 *>(K_h + int64_t(sl0) * s11_b + d2 * 4) : make_uint4(0u, 0u, 0u, 0u);
                fk_buf[1] = (r0 + 16 < k_sup) ? *reinterpret_cast<const uint4 *>(K_h + int64_t(sl1) * s11_b + d2 * 4) : make_uint4(0u, 0u, 0u, 0u);
            }
            if (tid >= 128) {
                const int tv = tid - 128;
                const int kp = tv >> 4;
                const int c  = tv & 15;
                const int r0 = 2 * kp;
                int sl0 = slot0 + r0;     if (sl0 >= ne11) sl0 -= ne11;
                int sl1 = slot0 + r0 + 1; if (sl1 >= ne11) sl1 -= ne11;
                fv_buf[0] = (r0 + 0 < k_sup) ? *reinterpret_cast<const uint4 *>(V_h + int64_t(sl0) * s21_b + c * 16) : make_uint4(0u, 0u, 0u, 0u);
                fv_buf[1] = (r0 + 1 < k_sup) ? *reinterpret_cast<const uint4 *>(V_h + int64_t(sl1) * s21_b + c * 16) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto store_swa = [&](int buf) {
        if constexpr (IS_Q8) {
            fa_db_store_q8_k(rk_q, rk_d, sK2[buf], tid);
            fa_db_store_q8_v(rv_q, rv_d_pk, sVt2[buf], tid - 128);
        } else {
            if (tid < 256) {
                const int r0 = tid >> 4;
                const int d2 = (tid & 15) << 2;
                *reinterpret_cast<uint4 *>(sK2[buf] + r0 * FA_DB_KS + d2)        = fk_buf[0];
                *reinterpret_cast<uint4 *>(sK2[buf] + (r0 + 16) * FA_DB_KS + d2) = fk_buf[1];
            }
            if (tid >= 128) {
                const int tv = tid - 128;
                fa_db_store_vpair_f16(fv_buf[0], fv_buf[1], sVt2[buf], uint32_t(tv >> 4), uint32_t(tv & 15));
            }
        }
    };

    if (n_tiles > 0) {
        gload_swa(0);
        store_swa(0);
        fa_barrier<true>();
        if (n_tiles > 1) gload_swa(1);
    }

    const int32_t eff_extent = min(n_swa, head_bias.rel_extent);

#pragma unroll 1
    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur_buf   = ti & 1;
        const int nxt_buf   = cur_buf ^ 1;
        const int32_t off   = ti * BN;
        const int k_VKQ_sup = min(BN, n_total - off);
        const int p_tile_0  = p_start + off;
        const bool is_interior = (k_VKQ_sup == BN)
            && (p_tile_0 + BN - 1 <= q_min_pos)
            && (q_max_pos - p_tile_0 < eff_extent);

        const half2 * __restrict__ cur_K  = sK2[cur_buf];
        const half2 * __restrict__ cur_Vt = sVt2[cur_buf];

#pragma unroll 1
        for (int ib = 0; ib < 2; ++ib) {
            // Overlap all 8 interior bias loads BEFORE the 8 QK^T WMMAs!
            bias_t b_pre[8];
            if (is_interior && my_valid) {
                const int d0 = my_q_pos - (p_tile_0 + ib * 16 + lane_hi);
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    b_pre[l] = my_bias_row[d0 - 2 * l];
                }
            }

            FA_T_C_KQ KQ_C;
            fa_db_qk_pipelined(KQ_C, cur_K, Q_reg, ib, q16);

            float KQ_max_new = KQ_max;
            if (is_interior) {
#pragma unroll
                for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                    if (my_valid) {
                        float b = BIAS_F16 ? __half2float(b_pre[l]) : float(b_pre[l]);
                        if (bug_mode > 0) b = -b - 2.0f;
                        KQ_C.x[l] += b * PAOAI_LOG2E;
                        KQ_max_new = fmaxf(KQ_max_new, KQ_C.x[l]);
                    }
                }
            } else {
#pragma unroll
                for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                    const int i_local = ib * 16 + FA_T_C_KQ::get_j(l);
                    const int kv_pos  = p_tile_0 + i_local;
                    const int dist    = my_q_pos - kv_pos;
                    if (my_valid && i_local < k_VKQ_sup && dist >= 0 && dist < n_swa) {
                        if (dist < head_bias.rel_extent) {
                            float b = BIAS_F16 ? __half2float(my_bias_row[dist]) : float(my_bias_row[dist]);
                            if (bug_mode > 0) b = -b - 2.0f;
                            KQ_C.x[l] += b * PAOAI_LOG2E;
                        }
                        KQ_max_new = fmaxf(KQ_max_new, KQ_C.x[l]);
                    } else {
                        KQ_C.x[l] = -INFINITY;
                    }
                }
            }
            KQ_max_new = fmaxf(KQ_max_new, ggml_cuda_shfl_xor(KQ_max_new, 16, warp_size));
            const bool grew = __any(my_valid && KQ_max_new > KQ_max);

            float KQ_rowsum_add = 0.0f;
            if (is_interior) {
#pragma unroll
                for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                    const float p = my_valid ? fa_db_exp2f(KQ_C.x[l] - KQ_max_new) : 0.0f;
                    KQ_C.x[l] = p;
                    KQ_rowsum_add += p;
                }
            } else {
#pragma unroll
                for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                    const float v = KQ_C.x[l];
                    const float p = (v > -FLT_MAX / 4.0f) ? fa_db_exp2f(v - KQ_max_new) : 0.0f;
                    KQ_C.x[l] = p;
                    KQ_rowsum_add += p;
                }
            }

            if (grew) {
                const float KQ_max_diff  = KQ_max - KQ_max_new;
                const float KQ_max_scale = (KQ_max_diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? fa_db_exp2f(KQ_max_diff) : 0.0f;
                KQ_max    = KQ_max_new;
                KQ_rowsum = KQ_max_scale * KQ_rowsum + KQ_rowsum_add;
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int l = 0; l < FA_T_C_VKQ::ne; ++l)
                        VKQ_C[i].x[l] *= KQ_max_scale;
            } else {
                KQ_rowsum += KQ_rowsum_add;
            }

            const FA_T_B_VKQ B_ib = fa_db_pack_p_perm(KQ_C, lane);
            fa_db_pv_pipelined(VKQ_C, cur_Vt, B_ib, ib, q16);
            __builtin_amdgcn_sched_barrier(0);
        }

        if (ti + 1 < n_tiles) store_swa(nxt_buf);
        fa_barrier<true>();
        if (ti + 2 < n_tiles) gload_swa(ti + 2);
    }

    KQ_rowsum += ggml_cuda_shfl_xor(KQ_rowsum, 16, warp_size);

    if (sinks_ptr && my_valid) {
        const float sink         = sinks_ptr[h + int64_t(my_q) * sinks_stride] * PAOAI_LOG2E;
        const float KQ_max_new   = fmaxf(KQ_max, sink);
        const float KQ_max_diff  = KQ_max - KQ_max_new;
        const float KQ_max_scale = (KQ_max_diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? fa_db_exp2f(KQ_max_diff) : 0.0f;
        const float KQ_max_add   = fa_db_exp2f(sink - KQ_max_new);
        KQ_rowsum = KQ_max_scale * KQ_rowsum + KQ_max_add;
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int l = 0; l < FA_T_C_VKQ::ne; ++l)
                VKQ_C[i].x[l] *= KQ_max_scale;
    }

    fa_db_store_epilogue_f4(VKQ_C, KQ_rowsum, dst_ptr, my_q, ne02, h, my_valid, lane);
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, sinks_ptr, dst_ptr, scale, ne01, ne02, ne11, ne12, s01, s02, s11_b, s12_b, s21_b, s22_b, bias, sinks_stride, ring_len, ring_base_slot, ring_min_pos, n_swa, bug_mode);
    NO_DEVICE_CODE;
#endif
}


// ============================================================================
// L11.12 R2 Split-K Reduction Kernel: coalesced float4 (32 lanes = 128 dims)
// ============================================================================
__launch_bounds__(128)
static __global__ void flash_attn_ext_db_splitk_reduce_kernel(
        const float2 * __restrict__ split_O,
        const float2 * __restrict__ split_ml,
        float2       * __restrict__ dst_ptr,
        const int64_t  total_rows,
        const int32_t  n_splits) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    const int64_t row = int64_t(blockIdx.x) * 4 + int64_t(threadIdx.y);
    if (row >= total_rows) return;
    const int lane = int(threadIdx.x);

    float m_all = -FLT_MAX / 2.0f;
    float m_s[8], l_s[8];
    for (int sp = 0; sp < n_splits; ++sp) {
        const float2 ml = split_ml[int64_t(sp) * total_rows + row];
        m_s[sp] = ml.x;
        l_s[sp] = ml.y;
        if (ml.y > 0.0f) m_all = fmaxf(m_all, ml.x);
    }

    float L_all = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int sp = 0; sp < n_splits; ++sp) {
        if (l_s[sp] > 0.0f) {
            const float diff = m_s[sp] - m_all;
            const float w = (diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? fa_db_exp2f(diff) : 0.0f;
            L_all += w * l_s[sp];
            const float4 o = reinterpret_cast<const float4 *>(
                split_O + (int64_t(sp) * total_rows + row) * 64)[lane];
            acc.x += w * o.x;
            acc.y += w * o.y;
            acc.z += w * o.z;
            acc.w += w * o.w;
        }
    }
    const float inv = (L_all > 0.0f) ? (1.0f / L_all) : 0.0f;
    reinterpret_cast<float4 *>(dst_ptr + row * 64)[lane] =
        make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
#else
    GGML_UNUSED_VARS(split_O, split_ml, dst_ptr, total_rows, n_splits);
    NO_DEVICE_CODE;
#endif
}

template <int NTT, bool REV>
static void launch_fattn_far_db_gqa3_impl(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        const half2 * K_h2, size_t nb11, size_t nb12,
        const half2 * V_h2, size_t nb21, size_t nb22,
        float scale,
        const fattn_bias_indexed & bias_info,
        uint32_t sinks_stride) {
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * sinks = dst->src[4];

    const int32_t ne01     = (int32_t) Q->ne[1];
    const int32_t ne02     = (int32_t) Q->ne[2];
    const int32_t ne11     = (int32_t) K->ne[1];
    const int32_t ne12     = (int32_t) K->ne[2];
    const int32_t BM       = NTT * 16;
    const int32_t ntiles_q = (ne01 + BM - 1) / BM;

    const int n_splits = (NTT == 8) ? compute_fa_db_splits(ne01, ne11, ntiles_q, ne12) : 1;
    const dim3 threads(32, NTT * 3, 1);
    if (n_splits > 1) {
        const int64_t total_rows = int64_t(ne01) * ne02;
        ggml_cuda_pool_alloc<float2> split_O(ctx.pool(), size_t(n_splits) * size_t(total_rows) * 64u);
        ggml_cuda_pool_alloc<float2> split_ml(ctx.pool(), size_t(n_splits) * size_t(total_rows));
        const dim3 blocks(ntiles_q, n_splits, ne12);
        flash_attn_ext_f16_far_db_gqa3_kernel<NTT, REV, true><<<blocks, threads, 0, ctx.stream()>>>(
            (const float2 *) Q->data,
            K_h2, V_h2,
            sinks ? (const float *) sinks->data : nullptr,
            (float2 *) dst->data,
            scale, ne01, ne02, ne11, ne12,
            int32_t(Q->nb[1] / sizeof(float2)),
            int32_t(Q->nb[2] / sizeof(float2)),
            int32_t(nb11 / sizeof(half2)),
            int32_t(nb12 / sizeof(half2)),
            int32_t(nb21 / sizeof(half2)),
            int32_t(nb22 / sizeof(half2)),
            bias_info, sinks_stride, paoai_t218_fa_db_bug_mode(),
            n_splits, split_O.get(), split_ml.get()
        );
        CUDA_CHECK(cudaGetLastError());
        const dim3 rblocks(uint32_t((total_rows + 3) / 4), 1, 1);
        const dim3 rthreads(32, 4, 1);
        flash_attn_ext_db_splitk_reduce_kernel<<<rblocks, rthreads, 0, ctx.stream()>>>(
            split_O.get(), split_ml.get(), (float2 *) dst->data, total_rows, n_splits
        );
        CUDA_CHECK(cudaGetLastError());
    } else {
        const dim3 blocks(ntiles_q, ne12, 1);
        flash_attn_ext_f16_far_db_gqa3_kernel<NTT, REV, false><<<blocks, threads, 0, ctx.stream()>>>(
            (const float2 *) Q->data,
            K_h2, V_h2,
            sinks ? (const float *) sinks->data : nullptr,
            (float2 *) dst->data,
            scale, ne01, ne02, ne11, ne12,
            int32_t(Q->nb[1] / sizeof(float2)),
            int32_t(Q->nb[2] / sizeof(float2)),
            int32_t(nb11 / sizeof(half2)),
            int32_t(nb12 / sizeof(half2)),
            int32_t(nb21 / sizeof(half2)),
            int32_t(nb22 / sizeof(half2)),
            bias_info, sinks_stride, paoai_t218_fa_db_bug_mode()
        );
        CUDA_CHECK(cudaGetLastError());
    }
}

template <bool REV>
static void launch_fattn_q8_far_db_gqa3_impl(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        const char * K_b, size_t nb11, size_t nb12,
        const char * V_b, size_t nb21, size_t nb22,
        float scale,
        const fattn_bias_indexed & bias_info,
        uint32_t sinks_stride) {
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * sinks = dst->src[4];

    const int32_t ne01     = (int32_t) Q->ne[1];
    const int32_t ne02     = (int32_t) Q->ne[2];
    const int32_t ne11     = (int32_t) K->ne[1];
    const int32_t ne12     = (int32_t) K->ne[2];
    const int32_t ntiles_q = (ne01 + 127) / 128;

    const int n_splits = compute_fa_db_splits(ne01, ne11, ntiles_q, ne12);
    const dim3 threads(32, 24, 1);
    if (n_splits > 1) {
        const int64_t total_rows = int64_t(ne01) * ne02;
        ggml_cuda_pool_alloc<float2> split_O(ctx.pool(), size_t(n_splits) * size_t(total_rows) * 64u);
        ggml_cuda_pool_alloc<float2> split_ml(ctx.pool(), size_t(n_splits) * size_t(total_rows));
        const dim3 blocks(ntiles_q, n_splits, ne12);
        flash_attn_ext_q8_far_db_gqa3_kernel<REV, true><<<blocks, threads, 0, ctx.stream()>>>(
            (const float2 *) Q->data,
            K_b, V_b,
            sinks ? (const float *) sinks->data : nullptr,
            (float2 *) dst->data,
            scale, ne01, ne02, ne11, ne12,
            int32_t(Q->nb[1] / sizeof(float2)),
            int32_t(Q->nb[2] / sizeof(float2)),
            int32_t(nb11), int64_t(nb12),
            int32_t(nb21), int64_t(nb22),
            bias_info, sinks_stride, paoai_t218_fa_db_bug_mode(),
            n_splits, split_O.get(), split_ml.get()
        );
        CUDA_CHECK(cudaGetLastError());
        const dim3 rblocks(uint32_t((total_rows + 3) / 4), 1, 1);
        const dim3 rthreads(32, 4, 1);
        flash_attn_ext_db_splitk_reduce_kernel<<<rblocks, rthreads, 0, ctx.stream()>>>(
            split_O.get(), split_ml.get(), (float2 *) dst->data, total_rows, n_splits
        );
        CUDA_CHECK(cudaGetLastError());
    } else {
        const dim3 blocks(ntiles_q, ne12, 1);
        flash_attn_ext_q8_far_db_gqa3_kernel<REV, false><<<blocks, threads, 0, ctx.stream()>>>(
            (const float2 *) Q->data,
            K_b, V_b,
            sinks ? (const float *) sinks->data : nullptr,
            (float2 *) dst->data,
            scale, ne01, ne02, ne11, ne12,
            int32_t(Q->nb[1] / sizeof(float2)),
            int32_t(Q->nb[2] / sizeof(float2)),
            int32_t(nb11), int64_t(nb12),
            int32_t(nb21), int64_t(nb22),
            bias_info, sinks_stride, paoai_t218_fa_db_bug_mode()
        );
        CUDA_CHECK(cudaGetLastError());
    }
}

template <bool IS_Q8>
static void launch_fattn_swa_db_gqa3_impl(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        const char * K_b, size_t nb11, size_t nb12,
        const char * V_b, size_t nb21, size_t nb22,
        float scale,
        const fattn_bias_indexed & bias_info,
        uint32_t sinks_stride,
        int32_t ring_len, int32_t ring_base_slot, int32_t ring_min_pos, int32_t n_swa) {
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * sinks = dst->src[4];

    const int32_t ne01     = (int32_t) Q->ne[1];
    const int32_t ne02     = (int32_t) Q->ne[2];
    const int32_t ne11     = (int32_t) K->ne[1];
    const int32_t ne12     = (int32_t) K->ne[2];
    const int32_t ntiles_q = (ne01 + 63) / 64;

    const dim3 blocks(ntiles_q, ne12, 1);
    const dim3 threads(32, 12, 1);
    if (bias_info.is_f16) {
        flash_attn_ext_swa_db_gqa3_kernel<IS_Q8, true><<<blocks, threads, 0, ctx.stream()>>>(
            (const float2 *) Q->data,
            K_b, V_b,
            sinks ? (const float *) sinks->data : nullptr,
            (float2 *) dst->data,
            scale, ne01, ne02, ne11, ne12,
            int32_t(Q->nb[1] / sizeof(float2)),
            int32_t(Q->nb[2] / sizeof(float2)),
            int32_t(nb11), int64_t(nb12),
            int32_t(nb21), int64_t(nb22),
            bias_info, sinks_stride,
            ring_len, ring_base_slot, ring_min_pos, n_swa, paoai_t218_fa_db_bug_mode()
        );
    } else {
        flash_attn_ext_swa_db_gqa3_kernel<IS_Q8, false><<<blocks, threads, 0, ctx.stream()>>>(
            (const float2 *) Q->data,
            K_b, V_b,
            sinks ? (const float *) sinks->data : nullptr,
            (float2 *) dst->data,
            scale, ne01, ne02, ne11, ne12,
            int32_t(Q->nb[1] / sizeof(float2)),
            int32_t(Q->nb[2] / sizeof(float2)),
            int32_t(nb11), int64_t(nb12),
            int32_t(nb21), int64_t(nb22),
            bias_info, sinks_stride,
            ring_len, ring_base_slot, ring_min_pos, n_swa, paoai_t218_fa_db_bug_mode()
        );
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_flash_attn_ext_mma_f16_far_fast(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int mode) {
    const int dev_id = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[dev_id].cc;
    if (!amd_wmma_available(cc)) {
        return false;
    }

    const ggml_tensor * Q         = dst->src[0];
    const ggml_tensor * K         = dst->src[1];
    const ggml_tensor * V         = dst->src[2];
    const ggml_tensor * mask      = dst->src[3];
    const ggml_tensor * sinks     = dst->src[4];
    const ggml_tensor * kv_rows   = dst->src[5];
    const ggml_tensor * bias      = dst->src[6];
    const ggml_tensor * bias_idxs = dst->src[7];

    if (mode <= 0 || !Q || !K || !V || !mask || !bias || !bias_idxs || kv_rows) {
        return false;
    }
    if (Q->ne[0] != 128 || V->ne[0] != 128 || Q->ne[1] < 64 || Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1) {
        return false;
    }
    if (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] != 1) {
        return false;
    }
    const bool is_global_mask = std::strstr(mask->name, "attn_inp_kq_mask") != nullptr && std::strstr(mask->name, "swa") == nullptr;
    if (!is_global_mask) {
        return false;
    }

    // Host-certified contiguous single-seq causal prefix (falls back to exact flash_attn_ext_f16 on -np 2/4, holes, non-causal!)
    if (bias_idxs->op_params[0] <= 0 || bias_idxs->op_params[0] > K->ne[1]) {
        return false;
    }

    float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
    std::memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    std::memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    std::memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    if (Q->ne[2] % K->ne[2] != 0) {
        return false;
    }

    if (!ggml_flash_attn_ext_bias_is_rel_pos(dst)) {
        return false;
    }
    const int64_t rem5 = bias_idxs->ne[0] - 2 * bias->ne[2] - 5;
    if (rem5 != mask->ne[0]) {
        return false;
    }

    cudaStream_t main_stream = ctx.stream();
    const int db_gqa3 = paoai_t218_fa_db_gqa3_mode();
    const bool is_gqa3 = (Q->ne[2] == 3 * K->ne[2]) && (((uintptr_t)dst->data & 15u) == 0u);
    if (db_gqa3 == 3 && is_gqa3 && Q->ne[1] >= 512 && bias_idxs->op_params[0] >= 2048) {
        const bool q8_ok = (K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0 &&
            K->nb[1] >= 136 && V->nb[1] >= 136 &&
            ((((uintptr_t)K->data | (uintptr_t)V->data | (uintptr_t)K->nb[1] | (uintptr_t)K->nb[2] |
               (uintptr_t)V->nb[1] | (uintptr_t)V->nb[2]) & 1u) == 0u));
        if (q8_ok) {
            const fattn_bias_indexed bias_info{
                (const void *) bias->data, (const int32_t *) bias_idxs->data,
                bias->ne[0], mask->ne[0], bias->ne[0] * bias->ne[1], 0, bias->ne[2],
                1, int32_t(bias->ne[0] - 1), true, bias->type == GGML_TYPE_F16
            };
            const uint32_t sinks_stride = (sinks && sinks->ne[1] > 1) ? uint32_t(sinks->nb[1] / sizeof(float)) : 0u;
            if (bias_idxs->op_params[0] >= 16384) {
                launch_fattn_q8_far_db_gqa3_impl<true>(ctx, dst, (const char *) K->data, K->nb[1], K->nb[2],
                    (const char *) V->data, V->nb[1], V->nb[2], scale, bias_info, sinks_stride);
            } else {
                launch_fattn_q8_far_db_gqa3_impl<false>(ctx, dst, (const char *) K->data, K->nb[1], K->nb[2],
                    (const char *) V->data, V->nb[1], V->nb[2], scale, bias_info, sinks_stride);
            }
            return true;
        }
    }

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, true, true);

    const char * K_data = (const char *) K->data;
    size_t nb11 = K->nb[1];
    size_t nb12 = K->nb[2];
    if (K->type != GGML_TYPE_F16) {
        if (f16_extra.K == 0) {
            return false;
        }
        const size_t bs = ggml_blck_size(K->type);
        const size_t ts = ggml_type_size(K->type);
        half * K_f16 = (half *) f16_extra.K;
        if (ggml_is_contiguously_allocated(K)) {
            to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(K->type);
            to_fp16(K_data, K_f16, ggml_nelements(K), main_stream);
            nb11 = nb11 * bs * sizeof(half) / ts;
            nb12 = nb12 * bs * sizeof(half) / ts;
        } else {
            to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(K->type);
            to_fp16(K_data, K_f16, K->ne[0], K->ne[1], K->ne[2], K->ne[3],
                    nb11 / ts, nb12 / ts, K->nb[3] / ts, main_stream);
            nb11 = K->ne[0] * sizeof(half);
            nb12 = K->ne[1] * nb11;
        }
        K_data = (const char *) K_f16;
    }

    const char * V_data = (const char *) V->data;
    size_t nb21 = V->nb[1];
    size_t nb22 = V->nb[2];
    if (V->type != GGML_TYPE_F16) {
        if (f16_extra.V == 0) {
            return false;
        }
        const size_t bs = ggml_blck_size(V->type);
        const size_t ts = ggml_type_size(V->type);
        half * V_f16 = (half *) f16_extra.V;
        if (ggml_is_contiguously_allocated(V)) {
            to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(V->type);
            to_fp16(V_data, V_f16, ggml_nelements(V), main_stream);
            nb21 = nb21 * bs * sizeof(half) / ts;
            nb22 = nb22 * bs * sizeof(half) / ts;
        } else {
            to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(V->type);
            to_fp16(V_data, V_f16, V->ne[0], V->ne[1], V->ne[2], V->ne[3],
                    nb21 / ts, nb22 / ts, V->nb[3] / ts, main_stream);
            nb21 = V->ne[0] * sizeof(half);
            nb22 = V->ne[1] * nb21;
        }
        V_data = (const char *) V_f16;
    }

    if (nb11 % 16 != 0 || nb12 % 16 != 0 || nb21 % 16 != 0 || nb22 % 16 != 0) {
        return false;
    }

    const fattn_bias_indexed bias_info{
        (const void *) bias->data,
        (const int32_t *) bias_idxs->data,
        bias->ne[0],
        mask->ne[0],
        bias->ne[0] * bias->ne[1],
        0,
        bias->ne[2],
        1,
        int32_t(bias->ne[0] - 1),
        true,
        bias->type == GGML_TYPE_F16
    };
    const uint32_t sinks_stride = (sinks && sinks->ne[1] > 1) ? uint32_t(sinks->nb[1] / sizeof(float)) : 0u;

    if (db_gqa3 > 0 && is_gqa3) {
        const int32_t k_ctx = bias_idxs->op_params[0];
        const bool use_ntt8 = (db_gqa3 != 5) && (Q->ne[1] >= 512) && (k_ctx >= 2048);
        const bool use_rev  = (db_gqa3 != 4) && use_ntt8 && (k_ctx >= 16384);
        if (use_rev) {
            launch_fattn_far_db_gqa3_impl<8, true>(ctx, dst, (const half2 *) K_data, nb11, nb12, (const half2 *) V_data, nb21, nb22, scale, bias_info, sinks_stride);
        } else if (use_ntt8) {
            launch_fattn_far_db_gqa3_impl<8, false>(ctx, dst, (const half2 *) K_data, nb11, nb12, (const half2 *) V_data, nb21, nb22, scale, bias_info, sinks_stride);
        } else {
            launch_fattn_far_db_gqa3_impl<4, false>(ctx, dst, (const half2 *) K_data, nb11, nb12, (const half2 *) V_data, nb21, nb22, scale, bias_info, sinks_stride);
        }
        return true;
    }

    const int fa_v2 = paoai_t218_fa_v2_mode();
    const bool allow_far_v2 = (K->type != GGML_TYPE_F16 && V->type != GGML_TYPE_F16) || (nb11 == 256 && nb21 == 256);
    if (fa_v2 > 0 && fa_v2 != 4 && allow_far_v2) {
        switch (fa_v2) {
            case 2:
                if (paoai_t218_fa_q8_prefill_mode() > 0) {
                    launch_fattn_far_v2_impl<128, 32, 8, false, 1, true, false, true>(ctx, dst, (const half2 *) K_data, nb11, nb12, (const half2 *) V_data, nb21, nb22, scale, bias_info, sinks_stride);
                } else {
                    launch_fattn_far_v2_impl<128, 32, 8, false, 1, true, false, false>(ctx, dst, (const half2 *) K_data, nb11, nb12, (const half2 *) V_data, nb21, nb22, scale, bias_info, sinks_stride);
                }
                return true;
            case 5: launch_fattn_far_v2_impl<128, 32, 8, false, 2, false, true >(ctx, dst, (const half2 *) K_data, nb11, nb12, (const half2 *) V_data, nb21, nb22, scale, bias_info, sinks_stride); return true;
            default: launch_fattn_far_v2_impl<128, 32, 8, false, 1, true,  true >(ctx, dst, (const half2 *) K_data, nb11, nb12, (const half2 *) V_data, nb21, nb22, scale, bias_info, sinks_stride); return true;
        }
    }
    launch_fattn_far_fast_impl<128, 32, 8, false, 1>(ctx, dst, (const half2 *) K_data, nb11, nb12, (const half2 *) V_data, nb21, nb22, scale, bias_info, sinks_stride);
    return true;
}

// ============================================================================
// L10A: Dedicated RDNA3.5 Wave32 WMMA SWA FlashAttention (ring-certified, 0 mask/bias_idxs loads)
// ============================================================================
template <int BM, int BN, int NWARPS, bool ALIAS_KV, int OCCUPANCY>
static __global__ __launch_bounds__(32 * NWARPS, OCCUPANCY) void flash_attn_ext_f16_swa_fast_kernel(
        const float2 * __restrict__ Q_ptr,
        const half2  * __restrict__ K_ptr,
        const half2  * __restrict__ V_ptr,
        const float  * __restrict__ sinks_ptr,
        float2       * __restrict__ dst_ptr,
        const float                 scale,
        const int32_t               ne01,
        const int32_t               ne02,
        const int32_t               ne11,
        const int32_t               ne12,
        const int32_t               s01,
        const int32_t               s02,
        const int32_t               s11,
        const int32_t               s12,
        const int32_t               s21,
        const int32_t               s22,
        const fattn_bias_indexed    bias,
        const uint32_t              sinks_stride,
        const int32_t               ring_len,
        const int32_t               ring_base_slot,
        const int32_t               ring_min_pos,
        const int32_t               n_swa) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    constexpr int DKQ            = 128;
    constexpr int DV             = 128;
    constexpr int warp_size      = 32;
    constexpr int stride_tile_Q  = DKQ / 2 + 4;
    constexpr int stride_tile_KV = DKQ / 2;
    constexpr int ntiles_bn      = BN / 16;

    const int32_t gqa_ratio = ne02 / ne12;
    const int32_t ntiles_q  = (ne01 + BM - 1) / BM;

    const int32_t tile_q    = blockIdx.x % ntiles_q;
    const int32_t gqa_idx   = blockIdx.x / ntiles_q;
    const int32_t h_kv      = blockIdx.y;
    const int32_t h         = h_kv * gqa_ratio + gqa_idx;
    const int32_t q0        = tile_q * BM;

    const int32_t lane      = threadIdx.x;
    const int32_t wid       = threadIdx.y;
    const int32_t tid       = wid * warp_size + lane;

    const int32_t * rel_q_pos = bias.bias_idxs + 4 + int64_t(bias.n_streams) * bias.n_keys;

    extern __shared__ half2 smem_swa[];
    half2 * tile_Q = smem_swa;
    half2 * tile_K = tile_Q + BM * stride_tile_Q;
    half2 * tile_V = ALIAS_KV ? tile_K : (tile_K + BN * stride_tile_KV);

    const float scale_log2 = scale * PAOAI_LOG2E;
    const float2 * Q_h = Q_ptr + int64_t(h) * s02;
    for (int idx = tid; idx < BM * (DKQ / 2); idx += NWARPS * warp_size) {
        const int j   = idx / (DKQ / 2);
        const int d2  = idx % (DKQ / 2);
        const int jq  = q0 + j;
        half2 val = make_half2(0.0f, 0.0f);
        if (jq < ne01) {
            const float2 tmp = Q_h[int64_t(jq) * s01 + d2];
            val = make_half2(tmp.x * scale_log2, tmp.y * scale_log2);
        }
        tile_Q[j * stride_tile_Q + d2] = val;
    }

    const int q_valid = min(BM, ne01 - q0);
    int32_t q_min_pos = INT32_MAX;
    int32_t q_max_pos = INT32_MIN;
    for (int j = 0; j < q_valid; ++j) {
        const int32_t qp = rel_q_pos[q0 + j];
        q_min_pos = min(q_min_pos, qp);
        q_max_pos = max(q_max_pos, qp);
    }

    const int32_t j0_w     = wid * 16;
    const int32_t my_q     = q0 + j0_w + (lane % 16);
    const bool    my_valid = (my_q < ne01);
    const int32_t my_q_pos = my_valid ? rel_q_pos[my_q] : 0;

    const fattn_bias_indexed head_bias = bias.for_head(0, h);
    const size_t bias_elem_sz = head_bias.is_f16 ? sizeof(half) : sizeof(float);
    const void * my_bias_row  = my_valid ? ((const char *) head_bias.bias + int64_t(my_q) * head_bias.query_stride * bias_elem_sz) : head_bias.bias;

    const half2 * K_h = K_ptr + int64_t(h_kv) * s12;
    const half2 * V_h = V_ptr + int64_t(h_kv) * s22;

    FA_T_C_VKQ VKQ_C[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int l = 0; l < FA_T_C_VKQ::ne; ++l) {
            VKQ_C[i].x[l] = 0.0f;
        }
    }
    float KQ_max    = -FLT_MAX / 2.0f;
    float KQ_rowsum = 0.0f;

    __syncthreads();

    const int32_t p_start = max(ring_min_pos, q_min_pos - (n_swa - 1));
    const int32_t p_end   = min(ring_min_pos + ring_len, q_max_pos + 1);
    const int32_t n_total = max(0, p_end - p_start);

    if (n_total > 0) {
        int32_t slot_start = ring_base_slot + (p_start - ring_min_pos);
        if (slot_start >= ne11) slot_start -= ne11;
        const int32_t seg1_len = min(n_total, ne11 - slot_start);
        const int32_t seg2_len = n_total - seg1_len;

        for (int seg = 0; seg < 2; ++seg) {
            const int32_t seg_len   = (seg == 0) ? seg1_len : seg2_len;
            const int32_t seg_slot0 = (seg == 0) ? slot_start : 0;
            const int32_t seg_p0    = (seg == 0) ? p_start : (p_start + seg1_len);
            if (seg_len <= 0) continue;

            for (int off = 0; off < seg_len; off += BN) {
                const int k_VKQ_0   = seg_slot0 + off;
                const int k_VKQ_sup = min(BN, seg_len - off);
                const int p_tile_0  = seg_p0 + off;

                flash_attn_load_tile<warp_size, NWARPS, BN, DKQ, stride_tile_KV, false, true, false, false, true, half2, half2>(
                    K_h, tile_K, DKQ / 2, s11, k_VKQ_0, k_VKQ_sup, nullptr);
                __syncthreads();

                FA_T_C_KQ KQ_C[ntiles_bn];
#pragma unroll
                for (int ib = 0; ib < ntiles_bn; ++ib) {
#pragma unroll
                    for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                        KQ_C[ib].x[l] = 0.0f;
                    }
                }
#pragma unroll
                for (int k0 = 0; k0 < 8; ++k0) {
                    FA_T_B_KQ Q_k;
                    load_ldmatrix(Q_k, tile_Q + j0_w * stride_tile_Q + k0 * 8, stride_tile_Q);
#pragma unroll
                    for (int ib = 0; ib < ntiles_bn; ++ib) {
                        FA_T_A_KQ K_A;
                        load_ldmatrix_swizzled<stride_tile_KV>(K_A, tile_K, (ib * 16) * stride_tile_KV + k0 * 8);
                        mma(KQ_C[ib], K_A, Q_k);
                    }
                }

                if constexpr (ALIAS_KV) {
                    __syncthreads();
                }
                flash_attn_load_tile<warp_size, NWARPS, BN, DV, stride_tile_KV, false, true, false, false, true, half2, half2>(
                    V_h, tile_V, DV / 2, s21, k_VKQ_0, k_VKQ_sup, nullptr);

                float KQ_max_new = KQ_max;
#pragma unroll
                for (int ib = 0; ib < ntiles_bn; ++ib) {
#pragma unroll
                    for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                        const int i_local = ib * 16 + FA_T_C_KQ::get_j(l);
                        const int kv_pos  = p_tile_0 + i_local;
                        const int dist    = my_q_pos - kv_pos;
                        if (my_valid && i_local < k_VKQ_sup && dist >= 0 && dist < n_swa) {
                            if (dist < head_bias.rel_extent) {
                                KQ_C[ib].x[l] += head_bias.load_val(my_bias_row, dist) * PAOAI_LOG2E;
                            }
                            KQ_max_new = fmaxf(KQ_max_new, KQ_C[ib].x[l] + PAOAI_FATTN_MAX_OFF_LOG2);
                        } else {
                            KQ_C[ib].x[l] = -INFINITY;
                        }
                    }
                }
                KQ_max_new = fmaxf(KQ_max_new, ggml_cuda_shfl_xor(KQ_max_new, 16, warp_size));

                float KQ_rowsum_add = 0.0f;
#pragma unroll
                for (int ib = 0; ib < ntiles_bn; ++ib) {
#pragma unroll
                    for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                        const float v = KQ_C[ib].x[l];
                        const float p = (v > -FLT_MAX / 4.0f) ? exp2f(v - KQ_max_new) : 0.0f;
                        KQ_C[ib].x[l] = p;
                        KQ_rowsum_add += p;
                    }
                }

                if (KQ_max_new > KQ_max) {
                    const float KQ_max_diff  = KQ_max - KQ_max_new;
                    const float KQ_max_scale = (KQ_max_diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? exp2f(KQ_max_diff) : 0.0f;
                    KQ_max = KQ_max_new;
                    KQ_rowsum = KQ_max_scale * KQ_rowsum + KQ_rowsum_add;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
#pragma unroll
                        for (int l = 0; l < FA_T_C_VKQ::ne; ++l) {
                            VKQ_C[i].x[l] *= KQ_max_scale;
                        }
                    }
                } else {
                    KQ_rowsum += KQ_rowsum_add;
                }

                __syncthreads();

#pragma unroll
                for (int ib = 0; ib < ntiles_bn; ++ib) {
                    const FA_T_B_VKQ B_ib = get_half2(KQ_C[ib]);
#pragma unroll
                    for (int i32 = 0; i32 < DV / 32; ++i32) {
                        FA_T_A_VKQ A32;
                        load_ldmatrix_trans_swizzled<stride_tile_KV>(A32, tile_V, (ib * 16) * stride_tile_KV + i32 * 16);
                        const FA_T_A_V16 * A16 = reinterpret_cast<const FA_T_A_V16 *>(&A32);
                        mma(VKQ_C[2 * i32 + 0], A16[0], B_ib);
                        mma(VKQ_C[2 * i32 + 1], A16[1], B_ib);
                    }
                }
                __syncthreads();
            }
        }
    }

    KQ_rowsum += ggml_cuda_shfl_xor(KQ_rowsum, 16, warp_size);

    if (sinks_ptr && my_valid) {
        const float sink         = sinks_ptr[h + int64_t(my_q) * sinks_stride] * PAOAI_LOG2E;
        const float KQ_max_new   = fmaxf(KQ_max, sink);
        const float KQ_max_diff  = KQ_max - KQ_max_new;
        const float KQ_max_scale = (KQ_max_diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? exp2f(KQ_max_diff) : 0.0f;
        const float KQ_max_add   = exp2f(sink - KQ_max_new);
        KQ_rowsum = KQ_max_scale * KQ_rowsum + KQ_max_add;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int l = 0; l < FA_T_C_VKQ::ne; ++l) {
                VKQ_C[i].x[l] *= KQ_max_scale;
            }
        }
    }

    if (my_valid) {
        float2 * dst_row = dst_ptr + (int64_t(my_q) * ne02 + h) * (DV / 2);
#pragma unroll
        for (int i32 = 0; i32 < DV / 32; ++i32) {
#pragma unroll
            for (int l = 0; l < FA_T_C_VKQ::ne; ++l) {
                const int d2   = i32 * 16 + FA_T_C_VKQ::get_j(l);
                const float x0 = fattn_normalize(VKQ_C[2 * i32 + 0].x[l], KQ_rowsum);
                const float x1 = fattn_normalize(VKQ_C[2 * i32 + 1].x[l], KQ_rowsum);
                dst_row[d2] = make_float2(x0, x1);
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, sinks_ptr, dst_ptr, scale, ne01, ne02, ne11, ne12, s01, s02, s11, s12, s21, s22, bias, sinks_stride, ring_len, ring_base_slot, ring_min_pos, n_swa);
    NO_DEVICE_CODE;
#endif
}

bool ggml_cuda_flash_attn_ext_mma_f16_swa_fast(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int mode) {
    const int dev_id = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[dev_id].cc;
    if (!amd_wmma_available(cc)) {
        return false;
    }

    const ggml_tensor * Q         = dst->src[0];
    const ggml_tensor * K         = dst->src[1];
    const ggml_tensor * V         = dst->src[2];
    const ggml_tensor * mask      = dst->src[3];
    const ggml_tensor * sinks     = dst->src[4];
    const ggml_tensor * kv_rows   = dst->src[5];
    const ggml_tensor * bias      = dst->src[6];
    const ggml_tensor * bias_idxs = dst->src[7];

    if (mode <= 0 || !Q || !K || !V || !mask || !bias || !bias_idxs || kv_rows) {
        return false;
    }
    if (Q->ne[0] != 128 || V->ne[0] != 128 || Q->ne[1] < 64 || Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1) {
        return false;
    }
    if (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] != 1) {
        return false;
    }
    const bool is_swa_mask = std::strstr(mask->name, "attn_inp_kq_mask") != nullptr && std::strstr(mask->name, "swa") != nullptr;
    if (!is_swa_mask) {
        return false;
    }

    const int32_t ring_len       = bias_idxs->op_params[0];
    const int32_t ring_base_slot = bias_idxs->op_params[1];
    const int32_t ring_min_pos   = bias_idxs->op_params[2];
    const int32_t n_swa          = bias_idxs->op_params[3];
    if (ring_len <= 0 || ring_len > K->ne[1] || ring_base_slot < 0 || ring_base_slot >= K->ne[1] || ring_min_pos < 0 || n_swa <= 0) {
        return false;
    }

    float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
    std::memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    std::memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    std::memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    if (Q->ne[2] % K->ne[2] != 0) {
        return false;
    }
    if (!ggml_flash_attn_ext_bias_is_rel_pos(dst)) {
        return false;
    }
    const int64_t rem5 = bias_idxs->ne[0] - 2 * bias->ne[2] - 5;
    if (rem5 != mask->ne[0]) {
        return false;
    }

    cudaStream_t main_stream = ctx.stream();
    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, true, true);

    const int q8_prefill = paoai_t218_fa_q8_prefill_mode();
    const int fa_v2_pre  = paoai_t218_fa_v2_mode();
    const bool q8_aligned = (K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0 &&
        K->nb[1] >= 136 && V->nb[1] >= 136 &&
        ((((uintptr_t)K->data | (uintptr_t)V->data | (uintptr_t)K->nb[1] | (uintptr_t)K->nb[2] |
           (uintptr_t)V->nb[1] | (uintptr_t)V->nb[2]) & 1u) == 0u));
    const int db_gqa3_swa = paoai_t218_fa_db_gqa3_mode();
    const bool is_gqa3_swa = (Q->ne[2] == 3 * K->ne[2]) && (((uintptr_t)dst->data & 15u) == 0u);
    if ((db_gqa3_swa == 2 || db_gqa3_swa == 3 || db_gqa3_swa == 5) && is_gqa3_swa && q8_aligned) {
        const fattn_bias_indexed bias_info{
            (const void *) bias->data, (const int32_t *) bias_idxs->data,
            bias->ne[0], mask->ne[0], bias->ne[0] * bias->ne[1], 0, bias->ne[2],
            1, int32_t(bias->ne[0] - 1), true, bias->type == GGML_TYPE_F16
        };
        const uint32_t sinks_stride = (sinks && sinks->ne[1] > 1) ? uint32_t(sinks->nb[1] / sizeof(float)) : 0u;
        launch_fattn_swa_db_gqa3_impl<true>(ctx, dst, (const char *) K->data, K->nb[1], K->nb[2],
            (const char *) V->data, V->nb[1], V->nb[2], scale, bias_info, sinks_stride,
            ring_len, ring_base_slot, ring_min_pos, n_swa);
        return true;
    }
    if (q8_prefill > 0 && fa_v2_pre == 2 && q8_aligned) {
        const fattn_bias_indexed bias_info{
            (const void *) bias->data,
            (const int32_t *) bias_idxs->data,
            bias->ne[0],
            mask->ne[0],
            bias->ne[0] * bias->ne[1],
            0,
            bias->ne[2],
            1,
            int32_t(bias->ne[0] - 1),
            true,
            bias->type == GGML_TYPE_F16
        };
        const uint32_t sinks_stride = (sinks && sinks->ne[1] > 1) ? uint32_t(sinks->nb[1] / sizeof(float)) : 0u;
        launch_fattn_swa_v2_q8_impl<128, 32, 8>(ctx, dst, (const char *) K->data, K->nb[1], K->nb[2],
            (const char *) V->data, V->nb[1], V->nb[2], scale, bias_info, sinks_stride,
            ring_len, ring_base_slot, ring_min_pos, n_swa);
        return true;
    }

    const char * K_data = (const char *) K->data;
    size_t nb11 = K->nb[1];
    size_t nb12 = K->nb[2];
    if (K->type != GGML_TYPE_F16) {
        if (f16_extra.K == 0) return false;
        const size_t bs = ggml_blck_size(K->type);
        const size_t ts = ggml_type_size(K->type);
        half * K_f16 = (half *) f16_extra.K;
        if (ggml_is_contiguously_allocated(K)) {
            to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(K->type);
            to_fp16(K_data, K_f16, ggml_nelements(K), main_stream);
            nb11 = nb11 * bs * sizeof(half) / ts;
            nb12 = nb12 * bs * sizeof(half) / ts;
        } else {
            to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(K->type);
            to_fp16(K_data, K_f16, K->ne[0], K->ne[1], K->ne[2], K->ne[3],
                    nb11 / ts, nb12 / ts, K->nb[3] / ts, main_stream);
            nb11 = K->ne[0] * sizeof(half);
            nb12 = K->ne[1] * nb11;
        }
        K_data = (const char *) K_f16;
    }

    const char * V_data = (const char *) V->data;
    size_t nb21 = V->nb[1];
    size_t nb22 = V->nb[2];
    if (V->type != GGML_TYPE_F16) {
        if (f16_extra.V == 0) return false;
        const size_t bs = ggml_blck_size(V->type);
        const size_t ts = ggml_type_size(V->type);
        half * V_f16 = (half *) f16_extra.V;
        if (ggml_is_contiguously_allocated(V)) {
            to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(V->type);
            to_fp16(V_data, V_f16, ggml_nelements(V), main_stream);
            nb21 = nb21 * bs * sizeof(half) / ts;
            nb22 = nb22 * bs * sizeof(half) / ts;
        } else {
            to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(V->type);
            to_fp16(V_data, V_f16, V->ne[0], V->ne[1], V->ne[2], V->ne[3],
                    nb21 / ts, nb22 / ts, V->nb[3] / ts, main_stream);
            nb21 = V->ne[0] * sizeof(half);
            nb22 = V->ne[1] * nb21;
        }
        V_data = (const char *) V_f16;
    }

    if (nb11 % 16 != 0 || nb12 % 16 != 0 || nb21 % 16 != 0 || nb22 % 16 != 0) {
        return false;
    }

    const fattn_bias_indexed bias_info{
        (const void *) bias->data,
        (const int32_t *) bias_idxs->data,
        bias->ne[0],
        mask->ne[0],
        bias->ne[0] * bias->ne[1],
        0,
        bias->ne[2],
        1,
        int32_t(bias->ne[0] - 1),
        true,
        bias->type == GGML_TYPE_F16
    };
    const uint32_t sinks_stride = (sinks && sinks->ne[1] > 1) ? uint32_t(sinks->nb[1] / sizeof(float)) : 0u;

    if ((db_gqa3_swa == 2 || db_gqa3_swa == 3 || db_gqa3_swa == 5) && is_gqa3_swa) {
        launch_fattn_swa_db_gqa3_impl<false>(ctx, dst, K_data, nb11, nb12, V_data, nb21, nb22,
            scale, bias_info, sinks_stride, ring_len, ring_base_slot, ring_min_pos, n_swa);
        return true;
    }

    const int fa_v2 = paoai_t218_fa_v2_mode();
    if (fa_v2 > 0 && fa_v2 != 3) {
        switch (fa_v2) {
            case 2:
                if (q8_prefill > 0) {
                    launch_fattn_swa_v2_impl<128, 32, 8, false, 1, true, false, true>(ctx, dst, (const half2 *) K_data, nb11, nb12, (const half2 *) V_data, nb21, nb22, scale, bias_info, sinks_stride, ring_len, ring_base_slot, ring_min_pos, n_swa);
                } else {
                    launch_fattn_swa_v2_impl<128, 32, 8, false, 1, true, false, false>(ctx, dst, (const half2 *) K_data, nb11, nb12, (const half2 *) V_data, nb21, nb22, scale, bias_info, sinks_stride, ring_len, ring_base_slot, ring_min_pos, n_swa);
                }
                return true;
            case 5: launch_fattn_swa_v2_impl<128, 32, 8, false, 2, false, true >(ctx, dst, (const half2 *) K_data, nb11, nb12, (const half2 *) V_data, nb21, nb22, scale, bias_info, sinks_stride, ring_len, ring_base_slot, ring_min_pos, n_swa); return true;
            default: launch_fattn_swa_v2_impl<128, 32, 8, false, 1, true,  true >(ctx, dst, (const half2 *) K_data, nb11, nb12, (const half2 *) V_data, nb21, nb22, scale, bias_info, sinks_stride, ring_len, ring_base_slot, ring_min_pos, n_swa); return true;
        }
    }

    constexpr int BM = 128, BN = 32, NWARPS = 8;
    const int32_t ne01      = (int32_t) Q->ne[1];
    const int32_t ne02      = (int32_t) Q->ne[2];
    const int32_t ne11      = (int32_t) K->ne[1];
    const int32_t ne12      = (int32_t) K->ne[2];
    const int32_t gqa_ratio = ne02 / ne12;
    const int32_t ntiles_q  = (ne01 + BM - 1) / BM;

    const size_t smem_Q  = size_t(BM) * (128 / 2 + 4) * sizeof(half2);
    const size_t smem_KV = 2 * size_t(BN) * (128 / 2) * sizeof(half2);
    const size_t nbytes_shared = smem_Q + smem_KV;

    static bool smem_raised_swa[GGML_CUDA_MAX_DEVICES] = {false};
    auto kernel = flash_attn_ext_f16_swa_fast_kernel<BM, BN, NWARPS, false, 1>;
    if (!smem_raised_swa[dev_id] && nbytes_shared > 48 * 1024) {
        CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void *>(kernel), cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes_shared));
        smem_raised_swa[dev_id] = true;
    }

    const dim3 blocks(ntiles_q * gqa_ratio, ne12, 1);
    const dim3 threads(32, NWARPS, 1);

    kernel<<<blocks, threads, nbytes_shared, main_stream>>>(
        (const float2 *) Q->data,
        (const half2 *) K_data,
        (const half2 *) V_data,
        sinks ? (const float *) sinks->data : nullptr,
        (float2 *) dst->data,
        scale,
        ne01, ne02, ne11, ne12,
        int32_t(Q->nb[1] / sizeof(float2)),
        int32_t(Q->nb[2] / sizeof(float2)),
        int32_t(nb11 / sizeof(half2)),
        int32_t(nb12 / sizeof(half2)),
        int32_t(nb21 / sizeof(half2)),
        int32_t(nb22 / sizeof(half2)),
        bias_info,
        sinks_stride,
        ring_len, ring_base_slot, ring_min_pos, n_swa
    );
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// =============================================================================
// L11.1: Direct Q8_0 Shared-KV Multi-Token WMMA Verify FlashAttention (T=2..8, D=128)
// Strictly gated to K->type == Q8_0 && V->type == Q8_0 on global attention layers.
// HIP-graph safe: reads k_contig and q_pos from device memory on every replay.
// =============================================================================

static __device__ __forceinline__ void load_q8_0_row_to_smem_half2_swizzled(
        const uint32_t * __restrict__ row_u32,
        half2          * __restrict__ tile_KV,
        const int r,
        const int lane) {
    const uint32_t w      = row_u32[lane];
    const uint32_t w_tail = (lane < 2) ? row_u32[32 + lane] : 0u;

    const int b   = lane >> 3; // 0..3
    const int sub = lane & 7;  // 0..7

    const int sw = (b == 0) ? 0 : (b == 1) ? 8 : (b == 2) ? 17 : 25;
    const int sh = (b & 1) ? 16 : 0;

    // Unconditional cross-lane shuffles across all 32 lanes (no divergent __shfl!)
    const uint32_t sw_val = ggml_cuda_shfl(w, sw, 32);
    const uint16_t d_bits = (uint16_t)((sw_val >> sh) & 0xFFFFu);
    half d_h;
    memcpy(&d_h, &d_bits, sizeof(half));
    const float d_f = __half2float(d_h);

    const int wi_lo = (b == 0) ? sub
                    : (b == 1) ? (9 + sub)
                    : (b == 2) ? (17 + sub)
                               : ((sub < 6) ? (26 + sub) : 0);
    const int wi_hi = (b == 0) ? (sub + 1)
                    : (b == 2) ? (18 + sub)
                               : 0;
    const int wi_tl = (sub >= 6) ? (sub - 6) : 0;

    const uint32_t vlo = ggml_cuda_shfl(w, wi_lo, 32);
    const uint32_t vhi = ggml_cuda_shfl(w, wi_hi, 32);
    const uint32_t vtl = ggml_cuda_shfl(w_tail, wi_tl, 32);

    const uint32_t q4 = ((b & 1) == 0)
        ? ((vlo >> 16) | (vhi << 16))
        : ((b == 3 && sub >= 6) ? vtl : vlo);

    const float f0 = float(int8_t(q4 & 0xFFu)) * d_f;
    const float f1 = float(int8_t((q4 >> 8) & 0xFFu)) * d_f;
    const float f2 = float(int8_t((q4 >> 16) & 0xFFu)) * d_f;
    const float f3 = float(int8_t((q4 >> 24) & 0xFFu)) * d_f;

    const half2 h01 = __floats2half2_rn(f0, f1);
    const half2 h23 = __floats2half2_rn(f2, f3);
    uint2 packed;
    memcpy(&packed.x, &h01, sizeof(uint32_t));
    memcpy(&packed.y, &h23, sizeof(uint32_t));
    const uint32_t swz = swizzle<64, half2>(uint32_t(r) * 64u + uint32_t(lane) * 2u, uint32_t(r));
    *(uint2 *)(tile_KV + swz) = packed;
}

template <int BN, int NWARPS>
static __device__ __forceinline__ void load_q8_0_tile_batched(
        const char    * __restrict__ KV_h,
        const int64_t                nb1,
        const int32_t                k0,
        const int32_t                k_sup,
        half2         * __restrict__ tile_KV,
        const int                    w,
        const int                    lane) {
    constexpr int ITERS = BN / NWARPS;
    constexpr int BATCH = 4;
    const int b     = lane >> 3;
    const int sub   = lane & 7;
    const int sw    = (b == 0) ? 0 : (b == 1) ? 8 : (b == 2) ? 17 : 25;
    const int sh    = (b & 1) ? 16 : 0;
    const int wi_lo = (b == 0) ? sub
                    : (b == 1) ? (9 + sub)
                    : (b == 2) ? (17 + sub)
                               : ((sub < 6) ? (26 + sub) : 0);
    const int wi_hi = (b == 0) ? (sub + 1)
                    : (b == 2) ? (18 + sub)
                               : 0;
    const int wi_tl = (sub >= 6) ? (sub - 6) : 0;

#pragma unroll 1
    for (int i0 = 0; i0 < ITERS; i0 += BATCH) {
        uint32_t w_buf[BATCH];
        uint32_t wt_buf[BATCH];
#pragma unroll
        for (int bi = 0; bi < BATCH; ++bi) {
            const int r = w + (i0 + bi) * NWARPS;
            if (r < k_sup) {
                const uint32_t * row_u32 = (const uint32_t *)(KV_h + int64_t(k0 + r) * nb1);
                w_buf[bi]  = row_u32[lane];
                wt_buf[bi] = (lane < 2) ? row_u32[32 + lane] : 0u;
            } else {
                w_buf[bi]  = 0u;
                wt_buf[bi] = 0u;
            }
        }
#pragma unroll
        for (int bi = 0; bi < BATCH; ++bi) {
            const int r = w + (i0 + bi) * NWARPS;
            const uint32_t swz = swizzle<64, half2>(uint32_t(r) * 64u + uint32_t(lane) * 2u, uint32_t(r));
            if (r < k_sup) {
                const uint32_t sw_val = ggml_cuda_shfl(w_buf[bi], sw, 32);
                const uint16_t d_bits = (uint16_t)((sw_val >> sh) & 0xFFFFu);
                half d_h;
                memcpy(&d_h, &d_bits, sizeof(half));
                const float d_f = __half2float(d_h);

                const uint32_t vlo = ggml_cuda_shfl(w_buf[bi], wi_lo, 32);
                const uint32_t vhi = ggml_cuda_shfl(w_buf[bi], wi_hi, 32);
                const uint32_t vtl = ggml_cuda_shfl(wt_buf[bi], wi_tl, 32);

                const uint32_t q4 = ((b & 1) == 0)
                    ? ((vlo >> 16) | (vhi << 16))
                    : ((b == 3 && sub >= 6) ? vtl : vlo);

                const float f0 = float(int8_t(q4 & 0xFFu)) * d_f;
                const float f1 = float(int8_t((q4 >> 8) & 0xFFu)) * d_f;
                const float f2 = float(int8_t((q4 >> 16) & 0xFFu)) * d_f;
                const float f3 = float(int8_t((q4 >> 24) & 0xFFu)) * d_f;

                const half2 h01 = __floats2half2_rn(f0, f1);
                const half2 h23 = __floats2half2_rn(f2, f3);
                uint2 packed;
                memcpy(&packed.x, &h01, sizeof(uint32_t));
                memcpy(&packed.y, &h23, sizeof(uint32_t));
                *(uint2 *)(tile_KV + swz) = packed;
            } else {
                *(uint2 *)(tile_KV + swz) = make_uint2(0u, 0u);
            }
        }
    }
}

template <int BM, int NWARPS_Q, int NWARPS_K, bool ALIAS_KV, bool IS_SWA = false, bool FAST_GLOBAL = false>
__launch_bounds__(32 * NWARPS_Q * NWARPS_K, 2)
static __global__ void flash_attn_ext_q8_verify_wmma_kernel(
        const float2   * __restrict__ Q_ptr,
        const char     * __restrict__ K_ptr,
        const char     * __restrict__ V_ptr,
        const half     * __restrict__ mask_ptr,
        float          * __restrict__ VKQ_parts,
        float2         * __restrict__ VKQ_meta,
        const float      scale,
        const int32_t    ne01,
        const int32_t    ne02,
        const int32_t    ne11,
        const int32_t    ne12,
        const int64_t    s01, // in float2
        const int64_t    s02, // in float2
        const int64_t    nb11,
        const int64_t    nb12,
        const int64_t    nb21,
        const int64_t    nb22,
        const int64_t    mask_ne0,
        const int64_t    bias_idxs_ne0,
        const fattn_bias_indexed bias,
        const int32_t    n_splits) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    constexpr int warp_size      = 32;
    constexpr int DKQ            = 128;
    constexpr int DV             = 128;
    constexpr int NWARPS         = NWARPS_Q * NWARPS_K;
    constexpr int BN             = 16 * NWARPS_K;
    constexpr int stride_tile_Q  = DKQ / 2 + 4; // 68 half2
    constexpr int stride_tile_KV = DKQ / 2;     // 64 half2 (swizzled)

    const int lane = threadIdx.x;
    const int w    = threadIdx.y;
    const int sp   = blockIdx.x;
    const int hk   = blockIdx.y;

    const int32_t gqa_ratio = ne02 / ne12;
    const int32_t n_q       = ne01 * gqa_ratio;

    extern __shared__ half2 smem[];
    half2 * tile_Q = smem;
    half2 * tile_K = smem + BM * stride_tile_Q;
    half2 * tile_V = ALIAS_KV ? tile_K : (tile_K + BN * stride_tile_KV);

    // 1. Load packed Q rows [0..n_q) into tile_Q scaled by scale * LOG2E
    const float scale_log2 = scale * PAOAI_LOG2E;
#pragma unroll
    for (int j0 = 0; j0 < BM; j0 += NWARPS) {
        const int j = j0 + w;
        if (j < n_q) {
            const int q_tok = j / gqa_ratio;
            const int q_h   = hk * gqa_ratio + (j % gqa_ratio);
            const float2 * Q_row = Q_ptr + int64_t(q_tok) * s01 + int64_t(q_h) * s02;
#pragma unroll
            for (int k0 = 0; k0 < DKQ / 2; k0 += warp_size) {
                const int k = k0 + lane;
                const float2 tmp = Q_row[k];
                tile_Q[j * stride_tile_Q + k] = make_half2(tmp.x * scale_log2, tmp.y * scale_log2);
            }
        } else {
#pragma unroll
            for (int k0 = 0; k0 < DKQ / 2; k0 += warp_size) {
                const int k = k0 + lane;
                tile_Q[j * stride_tile_Q + k] = make_half2(0.0f, 0.0f);
            }
        }
    }

    __shared__ int     s_tile_flags[2];
    __shared__ int32_t s_q_pos[8];
    __shared__ int32_t s_q_strm[8];
    __shared__ int32_t s_k_pos[BN];
    if constexpr (IS_SWA) {
        if (w == 0 && lane == 0) {
            s_tile_flags[0] = 0;
            s_tile_flags[1] = 0;
        }
        if (w == 0 && lane < ne01) {
            const int32_t * qp_all = bias.bias_idxs + 4 + int64_t(bias.n_streams) * bias.n_keys;
            const int32_t * qs_all = qp_all + bias.n_tokens_total;
            s_q_pos[lane]  = qp_all[lane];
            s_q_strm[lane] = qs_all[lane];
        }
    }

    // 2. Device-memory k_contig and q_pos (HIP-graph safe!)
    int32_t k_contig = 0;
    const int32_t * q_pos_ptr = nullptr;
    int32_t q_min = INT32_MAX;
    int32_t q_max = -1;
    if constexpr (!IS_SWA) {
        k_contig = bias.bias_idxs[bias_idxs_ne0 - 1];
        q_pos_ptr = bias.bias_idxs + 4 + bias.n_keys;
        for (int t = 0; t < ne01; ++t) {
            const int32_t qp = q_pos_ptr[t];
            if (qp >= 0) {
                q_min = min(q_min, qp);
                q_max = max(q_max, qp);
            }
        }
    }

    fa_barrier<IS_SWA || FAST_GLOBAL>();

    int32_t swa_q_min = INT32_MAX;
    bool swa_same_stream = false;
    int32_t swa_strm0 = 0;
    if constexpr (IS_SWA) {
        swa_same_stream = (ne01 > 0);
        swa_strm0 = (ne01 > 0) ? s_q_strm[0] : 0;
        for (int t = 0; t < ne01; ++t) {
            const int32_t qp = s_q_pos[t];
            if (qp < 0 || s_q_strm[t] != swa_strm0) {
                swa_same_stream = false;
            } else {
                swa_q_min = min(swa_q_min, qp);
            }
        }
    }

    const int wq = w % NWARPS_Q;
    const int wk = w / NWARPS_Q;

    const int j0_w     = wq * 16;
    const int my_j     = j0_w + FA_T_C_KQ::get_i(0);
    const bool my_valid = (my_j < n_q);
    const int my_t     = my_valid ? (my_j / gqa_ratio) : 0;
    const int my_h     = my_valid ? (hk * gqa_ratio + (my_j % gqa_ratio)) : 0;
    const int32_t my_q_pos = my_valid ? (IS_SWA ? s_q_pos[my_t] : q_pos_ptr[my_t]) : -1;
    const int32_t * my_swa_k_pos_ptr = IS_SWA
        ? ((bias.bias_idxs + 4) + int64_t(my_valid ? s_q_strm[my_t] : 0) * bias.n_keys)
        : nullptr;
    const int32_t * swa_k_pos_0 = IS_SWA
        ? ((bias.bias_idxs + 4) + int64_t(swa_strm0) * bias.n_keys)
        : nullptr;

    const size_t elem_sz = bias.is_f16 ? sizeof(half) : sizeof(float);
    const char * my_bias_row = my_valid
        ? ((const char *)bias.bias + (int64_t(my_t) * bias.query_stride + int64_t(my_h) * bias.n_bins) * elem_sz)
        : nullptr;
    const float my_far_bias = my_valid ? bias.load_val(my_bias_row, bias.rel_extent) : 0.0f;

    const bool fast_contig = (!IS_SWA) && (k_contig > 0 && k_contig <= ne11);
    const int32_t k_valid_end = fast_contig
        ? ((q_max >= 0) ? min(k_contig, q_max + 1) : 0)
        : ne11;
    const int32_t k_far_raw = (fast_contig && q_min != INT32_MAX && q_min > bias.rel_extent)
        ? min(k_valid_end, q_min - bias.rel_extent)
        : 0;
    const int32_t k_far_end = (k_far_raw / BN) * BN;

    const int32_t tiles_total = (k_valid_end + BN - 1) / BN;
    const int32_t t_per_sp    = (tiles_total + n_splits - 1) / n_splits;
    const int32_t tb0         = IS_SWA ? sp : (sp * t_per_sp);
    const int32_t tb1         = IS_SWA ? tiles_total : min(tiles_total, tb0 + t_per_sp);
    const int32_t tb_step     = IS_SWA ? n_splits : 1;

    FA_T_C_VKQ VKQ_C[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int l = 0; l < FA_T_C_VKQ::ne; ++l) {
            VKQ_C[i].x[l] = 0.0f;
        }
    }
    float KQ_max    = -FLT_MAX / 2.0f;
    float KQ_rowsum = 0.0f;

    const char * K_h = K_ptr + int64_t(hk) * nb12;
    const char * V_h = V_ptr + int64_t(hk) * nb22;
    int flg_p = 0;

    for (int32_t tb = tb0; tb < tb1; tb += tb_step) {
        const int32_t k0    = tb * BN;
        const int32_t k_sup = min(BN, k_valid_end - k0);
        bool swa_tile_is_far = false;

        if constexpr (IS_SWA) {
            // 3-state tile classification (0=skip, 1=HOT FAR UNMASKED, 2=near/masked)
            if (w == 0 && lane == 0) {
                s_tile_flags[flg_p ^ 1] = 0;
            }
            int local_any_fin  = 0;
            int local_any_near = (k_sup < BN || !swa_same_stream) ? 1 : 0;
            for (int t_c = w; t_c < ne01; t_c += NWARPS) {
                const half * mrow = mask_ptr + int64_t(t_c) * mask_ne0 + k0;
#pragma unroll
                for (int r_c = lane; r_c < BN; r_c += warp_size) {
                    if (r_c < k_sup) {
                        const float mf = __half2float(mrow[r_c]);
                        if (isfinite(mf)) {
                            local_any_fin = 1;
                            if (mf != 0.0f) {
                                local_any_near = 1;
                            }
                        } else {
                            local_any_near = 1;
                        }
                    }
                }
            }
            if (swa_same_stream && w == 0) {
#pragma unroll
                for (int r_c = lane; r_c < BN; r_c += warp_size) {
                    const int32_t kp = (r_c < k_sup) ? swa_k_pos_0[k0 + r_c] : INT32_MIN;
                    s_k_pos[r_c] = kp;
                    if (r_c < k_sup) {
                        const int64_t dist = (kp == INT32_MIN) ? -1 : int64_t(swa_q_min) - int64_t(kp);
                        if (dist < bias.rel_extent) {
                            local_any_near = 1;
                        }
                    }
                }
            }
            const int wf = (__any(local_any_fin) ? 1 : 0) | (__any(local_any_near) ? 2 : 0);
            if (lane == 0 && wf) {
                atomicOr(&s_tile_flags[flg_p], wf);
            }
            fa_barrier<true>();
            const int tile_flags = s_tile_flags[flg_p];
            flg_p ^= 1;
            if (!(tile_flags & 1)) {
                continue;
            }
            swa_tile_is_far = ((tile_flags & 2) == 0);
        }

        // Cooperatively load BN rows of K into swizzled tile_K
        if constexpr (IS_SWA || FAST_GLOBAL) {
            load_q8_0_tile_batched<BN, NWARPS>(K_h, nb11, k0, k_sup, tile_K, w, lane);
        } else {
#pragma unroll
            for (int iter = 0; iter < BN / NWARPS; ++iter) {
                const int r = w + iter * NWARPS;
                if (r < k_sup) {
                    const uint32_t * k_row = (const uint32_t *)(K_h + int64_t(k0 + r) * nb11);
                    load_q8_0_row_to_smem_half2_swizzled(k_row, tile_K, r, lane);
                } else {
                    const uint32_t swz = swizzle<64, half2>(uint32_t(r) * 64u + uint32_t(lane) * 2u, uint32_t(r));
                    *(uint2 *)(tile_K + swz) = make_uint2(0u, 0u);
                }
            }
        }
        fa_barrier<IS_SWA || FAST_GLOBAL>();

        // Compute 16x16 KQ_C for this warp (wq, wk) slice
        FA_T_C_KQ KQ_C;
#pragma unroll
        for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
            KQ_C.x[l] = 0.0f;
        }
#pragma unroll
        for (int k0_d = 0; k0_d < 8; ++k0_d) {
            FA_T_B_KQ Q_k;
            load_ldmatrix(Q_k, tile_Q + j0_w * stride_tile_Q + k0_d * 8, stride_tile_Q);
            FA_T_A_KQ K_A;
            load_ldmatrix_swizzled<stride_tile_KV>(K_A, tile_K, (wk * 16) * stride_tile_KV + k0_d * 8);
            mma(KQ_C, K_A, Q_k);
        }

        if constexpr (ALIAS_KV) {
            fa_barrier<IS_SWA || FAST_GLOBAL>();
        }
        // Cooperatively load BN rows of V into swizzled tile_V (overlaps with softmax when !ALIAS_KV)
        if constexpr (IS_SWA || FAST_GLOBAL) {
            load_q8_0_tile_batched<BN, NWARPS>(V_h, nb21, k0, k_sup, tile_V, w, lane);
        } else {
#pragma unroll
            for (int iter = 0; iter < BN / NWARPS; ++iter) {
                const int r = w + iter * NWARPS;
                if (r < k_sup) {
                    const uint32_t * v_row = (const uint32_t *)(V_h + int64_t(k0 + r) * nb21);
                    load_q8_0_row_to_smem_half2_swizzled(v_row, tile_V, r, lane);
                } else {
                    const uint32_t swz = swizzle<64, half2>(uint32_t(r) * 64u + uint32_t(lane) * 2u, uint32_t(r));
                    *(uint2 *)(tile_V + swz) = make_uint2(0u, 0u);
                }
            }
        }

        float KQ_max_new = KQ_max;
        if ((fast_contig && (k0 + BN <= k_far_end)) || (IS_SWA && swa_tile_is_far)) {
            // HOT FAR PATH: all 16 keys in wk slice valid, causal, zero bias!
#pragma unroll
            for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                KQ_max_new = fmaxf(KQ_max_new, KQ_C.x[l] + PAOAI_FATTN_MAX_OFF_LOG2);
            }
            KQ_max_new = fmaxf(KQ_max_new, ggml_cuda_shfl_xor(KQ_max_new, 16, warp_size));

            float KQ_rowsum_add = 0.0f;
#pragma unroll
            for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                const float p = exp2f(KQ_C.x[l] - KQ_max_new);
                KQ_C.x[l] = p;
                KQ_rowsum_add += p;
            }

            if (KQ_max_new > KQ_max) {
                const float KQ_max_diff  = KQ_max - KQ_max_new;
                const float KQ_max_scale = (KQ_max_diff >= -126.0f) ? exp2f(KQ_max_diff) : 0.0f;
                KQ_max    = KQ_max_new;
                KQ_rowsum = KQ_max_scale * KQ_rowsum + KQ_rowsum_add;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#pragma unroll
                    for (int l = 0; l < FA_T_C_VKQ::ne; ++l) {
                        VKQ_C[i].x[l] *= KQ_max_scale;
                    }
                }
            } else {
                KQ_rowsum += KQ_rowsum_add;
            }
        } else {
            // NEAR / TAIL / FALLBACK PATH
#pragma unroll
            for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                const int i_local = wk * 16 + FA_T_C_KQ::get_j(l);
                const int kv_idx  = k0 + i_local;
                if (my_valid && i_local < k_sup) {
                    if (fast_contig) {
                        if (kv_idx <= my_q_pos) {
                            const int dist = my_q_pos - kv_idx;
                            if (dist >= 0 && dist < bias.rel_extent) {
                                const float b = bias.load_val(my_bias_row, dist);
                                KQ_C.x[l] += (b - my_far_bias) * PAOAI_LOG2E;
                            }
                            KQ_max_new = fmaxf(KQ_max_new, KQ_C.x[l] + PAOAI_FATTN_MAX_OFF_LOG2);
                        } else {
                            KQ_C.x[l] = -INFINITY;
                        }
                    } else {
                        const float mv = __half2float(mask_ptr[int64_t(my_t) * mask_ne0 + kv_idx]);
                        if (isfinite(mv)) {
                            int bin;
                            if constexpr (IS_SWA) {
                                const int32_t kp = swa_same_stream ? s_k_pos[i_local] : my_swa_k_pos_ptr[kv_idx];
                                const int64_t dist = (kp == INT32_MIN) ? -1 : int64_t(my_q_pos) - int64_t(kp);
                                bin = (dist >= 0 && dist < bias.rel_extent) ? int(dist) : bias.rel_extent;
                            } else {
                                bin = bias.get_bin(my_t, kv_idx);
                            }
                            if (bin >= 0 && bin < bias.rel_extent) {
                                const float b = bias.load_val(my_bias_row, bin);
                                KQ_C.x[l] += (b - my_far_bias) * PAOAI_LOG2E;
                            } else if (bin < 0) {
                                KQ_C.x[l] += (-my_far_bias) * PAOAI_LOG2E;
                            }
                            KQ_C.x[l] += mv * PAOAI_LOG2E;
                            KQ_max_new = fmaxf(KQ_max_new, KQ_C.x[l] + PAOAI_FATTN_MAX_OFF_LOG2);
                        } else {
                            KQ_C.x[l] = -INFINITY;
                        }
                    }
                } else {
                    KQ_C.x[l] = -INFINITY;
                }
            }
            KQ_max_new = fmaxf(KQ_max_new, ggml_cuda_shfl_xor(KQ_max_new, 16, warp_size));

            float KQ_rowsum_add = 0.0f;
#pragma unroll
            for (int l = 0; l < FA_T_C_KQ::ne; ++l) {
                const float v = KQ_C.x[l];
                const float p = (v > -FLT_MAX / 4.0f) ? exp2f(v - KQ_max_new) : 0.0f;
                KQ_C.x[l] = p;
                KQ_rowsum_add += p;
            }

            if (KQ_max_new > KQ_max) {
                const float KQ_max_diff  = KQ_max - KQ_max_new;
                const float KQ_max_scale = (KQ_max_diff >= -126.0f) ? exp2f(KQ_max_diff) : 0.0f;
                KQ_max    = KQ_max_new;
                KQ_rowsum = KQ_max_scale * KQ_rowsum + KQ_rowsum_add;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#pragma unroll
                    for (int l = 0; l < FA_T_C_VKQ::ne; ++l) {
                        VKQ_C[i].x[l] *= KQ_max_scale;
                    }
                }
            } else {
                KQ_rowsum += KQ_rowsum_add;
            }
        }

        fa_barrier<IS_SWA || FAST_GLOBAL>();

        const FA_T_B_VKQ B_v = get_half2(KQ_C);
#pragma unroll
        for (int i32 = 0; i32 < DV / 32; ++i32) {
            FA_T_A_VKQ A32;
            load_ldmatrix_trans_swizzled<stride_tile_KV>(A32, tile_V, (wk * 16) * stride_tile_KV + i32 * 16);
            const FA_T_A_V16 * A16 = reinterpret_cast<const FA_T_A_V16 *>(&A32);
            mma(VKQ_C[2 * i32 + 0], A16[0], B_v);
            mma(VKQ_C[2 * i32 + 1], A16[1], B_v);
        }
        fa_barrier<IS_SWA || FAST_GLOBAL>();
    }

    // 3. Write partial (VKQ_C, KQ_max, KQ_rowsum) into slot eff_sp = sp * NWARPS_K + wk
    KQ_rowsum += ggml_cuda_shfl_xor(KQ_rowsum, 16, warp_size);

    if (my_valid) {
        const int32_t total_splits = n_splits * NWARPS_K;
        const int32_t eff_sp       = sp * NWARPS_K + wk;
        const int64_t row_id       = int64_t(my_t) * ne02 + my_h;
        float2 * part_row = reinterpret_cast<float2 *>(VKQ_parts + (row_id * total_splits + eff_sp) * 128);
#pragma unroll
        for (int i32 = 0; i32 < DV / 32; ++i32) {
#pragma unroll
            for (int l = 0; l < FA_T_C_VKQ::ne; ++l) {
                const int d2 = i32 * 16 + FA_T_C_VKQ::get_j(l);
                part_row[d2] = make_float2(VKQ_C[2 * i32 + 0].x[l], VKQ_C[2 * i32 + 1].x[l]);
            }
        }
        if (lane < 16) {
            VKQ_meta[row_id * total_splits + eff_sp] = make_float2(KQ_max, KQ_rowsum);
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, VKQ_parts, VKQ_meta,
                     scale, ne01, ne02, ne11, ne12, s01, s02, nb11, nb12, nb21, nb22,
                     mask_ne0, bias_idxs_ne0, bias, n_splits);
    NO_DEVICE_CODE;
#endif
}

__launch_bounds__(128, 2)
static __global__ void flash_attn_q8_verify_combine_kernel(
        const float              * __restrict__ VKQ_parts,
        const float2             * __restrict__ VKQ_meta,
        const float              * __restrict__ sinks_ptr,
        float                    * __restrict__ dst_ptr,
        const fattn_bias_indexed   bias,
        const uint32_t             sinks_stride,
        const int32_t              n_splits) {
    const int t    = blockIdx.x;
    const int h    = blockIdx.y;
    const int ne02 = gridDim.y;
    const int tid  = threadIdx.x; // 0..127

    const int64_t row_id = int64_t(t) * ne02 + h;
    const float  * parts = VKQ_parts + row_id * n_splits * 128;
    const float2 * meta  = VKQ_meta  + row_id * n_splits;

    float m_max = -FLT_MAX / 2.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float2 mv = meta[sp];
        if (mv.y > 0.0f) {
            m_max = fmaxf(m_max, mv.x);
        }
    }

    float sink_log2 = -FLT_MAX / 2.0f;
    if (sinks_ptr) {
        const size_t elem_sz = bias.is_f16 ? sizeof(half) : sizeof(float);
        const char * bias_row = (const char *)bias.bias + (int64_t(t) * bias.query_stride + int64_t(h) * bias.n_bins) * elem_sz;
        const float far_b    = bias.load_val(bias_row, bias.rel_extent);
        const float raw_sink = sinks_ptr[h + int64_t(t) * sinks_stride];
        sink_log2 = (raw_sink - far_b) * PAOAI_LOG2E;
        m_max = fmaxf(m_max, sink_log2);
    }

    float num = 0.0f;
    float den = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float2 mv = meta[sp];
        if (mv.y > 0.0f) {
            const float diff = mv.x - m_max;
            const float w    = (diff >= -126.0f) ? exp2f(diff) : 0.0f;
            num += w * parts[sp * 128 + tid];
            den += w * mv.y;
        }
    }
    if (sinks_ptr) {
        const float d_snk = sink_log2 - m_max;
        if (d_snk >= -126.0f) {
            den += exp2f(d_snk);
        }
    }

    dst_ptr[row_id * 128 + tid] = fattn_normalize(num, den);
}

bool ggml_cuda_flash_attn_ext_q8_verify(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int mode) {
    if (mode <= 0) {
        return false;
    }
    const int dev_id = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[dev_id].cc;
    if (!amd_wmma_available(cc)) {
        return false;
    }

    const ggml_tensor * Q         = dst->src[0];
    const ggml_tensor * K         = dst->src[1];
    const ggml_tensor * V         = dst->src[2];
    const ggml_tensor * mask      = dst->src[3];
    const ggml_tensor * sinks     = dst->src[4];
    const ggml_tensor * kv_rows   = dst->src[5];
    const ggml_tensor * bias      = dst->src[6];
    const ggml_tensor * bias_idxs = dst->src[7];

    if (!Q || !K || !V || !mask || kv_rows || !bias || !bias_idxs) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_Q8_0 || V->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (Q->ne[0] != 128 || V->ne[0] != 128 || Q->ne[1] < 2 || Q->ne[1] > 8 ||
            Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1) {
        return false;
    }
    if (K->ne[1] < 512) {
        return false;
    }
    if (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] != 1) {
        return false;
    }
    const bool is_swa_mask    = std::strstr(mask->name, "swa") != nullptr;
    const bool is_global_mask = !is_swa_mask && (std::strstr(mask->name, "attn_inp_kq_mask") != nullptr);
    const int  swa_mode       = is_swa_mask ? paoai_t218_fa_q8_swa_verify_mode() : 0;
    if (!is_global_mask && !(is_swa_mask && swa_mode > 0)) {
        return false;
    }
    if (!ggml_flash_attn_ext_bias_is_indexed(dst) || !ggml_flash_attn_ext_bias_is_rel_pos(dst)) {
        return false;
    }
    if (bias->ne[1] != Q->ne[2]) {
        return false;
    }
    const int64_t rem5 = bias_idxs->ne[0] - 2 * bias->ne[2] - 5;
    int32_t n_streams = 1;
    if (is_global_mask) {
        if (rem5 != mask->ne[0]) {
            return false;
        }
        if (bias_idxs->op_params[0] <= 0 || bias_idxs->op_params[0] > K->ne[1]) {
            return false;
        }
    } else {
        const bool has_k_contig = (rem5 > 0 && (rem5 % mask->ne[0]) == 0);
        const int64_t rem4 = bias_idxs->ne[0] - 2 * bias->ne[2] - 4;
        if (has_k_contig) {
            n_streams = int32_t(rem5 / mask->ne[0]);
        } else if (rem4 > 0 && (rem4 % mask->ne[0]) == 0) {
            n_streams = int32_t(rem4 / mask->ne[0]);
        } else {
            return false;
        }
        if (n_streams <= 0) {
            return false;
        }
    }

    float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
    std::memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    std::memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    std::memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    if (Q->ne[2] % K->ne[2] != 0) {
        return false;
    }
    const int32_t gqa_ratio = int32_t(Q->ne[2] / K->ne[2]);
    const int32_t n_q       = int32_t(Q->ne[1]) * gqa_ratio;
    if (n_q <= 0 || n_q > 32) {
        return false;
    }

    // Strict alignment guards for coalesced 4B Q8_0 reads and 8B float2 Q/dst
    if ((((uintptr_t)K->data | (uintptr_t)V->data | (uintptr_t)K->nb[1] | (uintptr_t)K->nb[2] |
          (uintptr_t)V->nb[1] | (uintptr_t)V->nb[2]) & 3u) != 0u) {
        return false;
    }
    if ((((uintptr_t)Q->data | (uintptr_t)dst->data | (uintptr_t)Q->nb[1] | (uintptr_t)Q->nb[2]) & 7u) != 0u) {
        return false;
    }

    const bool use_bm16     = (n_q <= 16);
    const int32_t nwarps_k  = use_bm16 ? 4 : 2;
    const int32_t bn        = 16 * nwarps_k;
    const int32_t ne01      = int32_t(Q->ne[1]);
    const int32_t ne02      = int32_t(Q->ne[2]);
    const int32_t ne11      = int32_t(K->ne[1]);
    const int32_t ne12      = int32_t(K->ne[2]);

    const int v2_mode = is_global_mask ? ggml_cuda_t218_fa_q8_verify_v2_mode() : 0;
    int32_t n_splits = (ne11 >= 8192) ? ((v2_mode > 0 && use_bm16) ? 40 : 32) : (ne11 >= 2048) ? 16 : 8;
    if (is_swa_mask) {
        n_splits = 10;
        const int32_t max_tiles = (ne11 + bn - 1) / bn;
        if (n_splits > max_tiles) {
            n_splits = max_tiles > 0 ? max_tiles : 1;
        }
    }

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, true, true);
    const size_t avail_bytes = (f16_extra.K != 0 && f16_extra.end > f16_extra.K)
        ? size_t(f16_extra.end - f16_extra.K) : 0u;

    auto calc_bytes = [&](int32_t tot_sp) -> std::pair<size_t, size_t> {
        const size_t parts_b = size_t(ne01) * size_t(ne02) * size_t(tot_sp) * 128u * sizeof(float);
        const size_t parts_aligned = (parts_b + 255u) & ~size_t(255u);
        const size_t meta_b  = size_t(ne01) * size_t(ne02) * size_t(tot_sp) * sizeof(float2);
        return {parts_aligned, parts_aligned + meta_b};
    };

    ggml_cuda_pool_alloc<char> swa_pool_buf(ctx.pool());
    char * scratch_base = nullptr;
    int32_t total_splits = n_splits * nwarps_k;
    if (is_global_mask) {
        if (avail_bytes == 0u) {
            return false;
        }
        while (n_splits > 1 && calc_bytes(n_splits * nwarps_k).second > avail_bytes) {
            n_splits >>= 1;
        }
        total_splits = n_splits * nwarps_k;
        if (calc_bytes(total_splits).second > avail_bytes) {
            return false;
        }
        scratch_base = reinterpret_cast<char *>(f16_extra.K);
    } else {
        const size_t need_b = calc_bytes(total_splits).second;
        if (avail_bytes >= need_b) {
            scratch_base = reinterpret_cast<char *>(f16_extra.K);
        } else {
            swa_pool_buf.alloc(need_b);
            scratch_base = swa_pool_buf.get();
        }
    }

    float  * VKQ_parts = reinterpret_cast<float *>(scratch_base);
    float2 * VKQ_meta  = reinterpret_cast<float2 *>(scratch_base + calc_bytes(total_splits).first);

    const fattn_bias_indexed bias_info{
        (const void *) bias->data,
        (const int32_t *) bias_idxs->data,
        bias->ne[0],
        mask->ne[0],
        bias->ne[0] * bias->ne[1],
        0,
        bias->ne[2],
        n_streams,
        int32_t(bias->ne[0] - 1),
        true,
        bias->type == GGML_TYPE_F16
    };
    const uint32_t sinks_stride = (sinks && sinks->ne[1] > 1) ? uint32_t(sinks->nb[1] / sizeof(float)) : 0u;

    cudaStream_t main_stream = ctx.stream();
    const dim3 blocks(n_splits, ne12, 1);
    const dim3 threads(32, 4, 1);

    if (use_bm16) {
        constexpr size_t nbytes_smem = (16 * 68 + 64 * 64) * sizeof(half2);
        if (is_swa_mask) {
            flash_attn_ext_q8_verify_wmma_kernel<16, 1, 4, true, true, false><<<blocks, threads, nbytes_smem, main_stream>>>(
                (const float2 *) Q->data, (const char *) K->data, (const char *) V->data,
                (const half *) mask->data, VKQ_parts, VKQ_meta, scale,
                ne01, ne02, ne11, ne12,
                int64_t(Q->nb[1] / sizeof(float2)), int64_t(Q->nb[2] / sizeof(float2)),
                int64_t(K->nb[1]), int64_t(K->nb[2]), int64_t(V->nb[1]), int64_t(V->nb[2]),
                mask->ne[0], bias_idxs->ne[0], bias_info, n_splits);
        } else if (v2_mode > 0) {
            flash_attn_ext_q8_verify_wmma_kernel<16, 1, 4, true, false, true><<<blocks, threads, nbytes_smem, main_stream>>>(
                (const float2 *) Q->data, (const char *) K->data, (const char *) V->data,
                (const half *) mask->data, VKQ_parts, VKQ_meta, scale,
                ne01, ne02, ne11, ne12,
                int64_t(Q->nb[1] / sizeof(float2)), int64_t(Q->nb[2] / sizeof(float2)),
                int64_t(K->nb[1]), int64_t(K->nb[2]), int64_t(V->nb[1]), int64_t(V->nb[2]),
                mask->ne[0], bias_idxs->ne[0], bias_info, n_splits);
        } else {
            flash_attn_ext_q8_verify_wmma_kernel<16, 1, 4, true, false, false><<<blocks, threads, nbytes_smem, main_stream>>>(
                (const float2 *) Q->data, (const char *) K->data, (const char *) V->data,
                (const half *) mask->data, VKQ_parts, VKQ_meta, scale,
                ne01, ne02, ne11, ne12,
                int64_t(Q->nb[1] / sizeof(float2)), int64_t(Q->nb[2] / sizeof(float2)),
                int64_t(K->nb[1]), int64_t(K->nb[2]), int64_t(V->nb[1]), int64_t(V->nb[2]),
                mask->ne[0], bias_idxs->ne[0], bias_info, n_splits);
        }
    } else {
        constexpr size_t nbytes_smem = (32 * 68 + 2 * 32 * 64) * sizeof(half2);
        if (is_swa_mask) {
            flash_attn_ext_q8_verify_wmma_kernel<32, 2, 2, false, true, false><<<blocks, threads, nbytes_smem, main_stream>>>(
                (const float2 *) Q->data, (const char *) K->data, (const char *) V->data,
                (const half *) mask->data, VKQ_parts, VKQ_meta, scale,
                ne01, ne02, ne11, ne12,
                int64_t(Q->nb[1] / sizeof(float2)), int64_t(Q->nb[2] / sizeof(float2)),
                int64_t(K->nb[1]), int64_t(K->nb[2]), int64_t(V->nb[1]), int64_t(V->nb[2]),
                mask->ne[0], bias_idxs->ne[0], bias_info, n_splits);
        } else if (v2_mode > 0) {
            flash_attn_ext_q8_verify_wmma_kernel<32, 2, 2, false, false, true><<<blocks, threads, nbytes_smem, main_stream>>>(
                (const float2 *) Q->data, (const char *) K->data, (const char *) V->data,
                (const half *) mask->data, VKQ_parts, VKQ_meta, scale,
                ne01, ne02, ne11, ne12,
                int64_t(Q->nb[1] / sizeof(float2)), int64_t(Q->nb[2] / sizeof(float2)),
                int64_t(K->nb[1]), int64_t(K->nb[2]), int64_t(V->nb[1]), int64_t(V->nb[2]),
                mask->ne[0], bias_idxs->ne[0], bias_info, n_splits);
        } else {
            flash_attn_ext_q8_verify_wmma_kernel<32, 2, 2, false, false, false><<<blocks, threads, nbytes_smem, main_stream>>>(
                (const float2 *) Q->data, (const char *) K->data, (const char *) V->data,
                (const half *) mask->data, VKQ_parts, VKQ_meta, scale,
                ne01, ne02, ne11, ne12,
                int64_t(Q->nb[1] / sizeof(float2)), int64_t(Q->nb[2] / sizeof(float2)),
                int64_t(K->nb[1]), int64_t(K->nb[2]), int64_t(V->nb[1]), int64_t(V->nb[2]),
                mask->ne[0], bias_idxs->ne[0], bias_info, n_splits);
        }
    }
    CUDA_CHECK(cudaGetLastError());

    const dim3 cblocks(ne01, ne02, 1);
    const dim3 cthreads(128, 1, 1);
    flash_attn_q8_verify_combine_kernel<<<cblocks, cthreads, 0, main_stream>>>(
        VKQ_parts, VKQ_meta, sinks ? (const float *) sinks->data : nullptr,
        (float *) dst->data, bias_info, sinks_stride, total_splits);
    CUDA_CHECK(cudaGetLastError());
    return true;
}


// =============================================================================
// L11.7: HIP-Graph-Safe GQA-Shared Direct-Q8_0 T=1 Decode FlashAttention (D=128)
//   - Reads each 136B Q8_0 K/V row ONCE shared across GQA=3 query heads
//   - 100% HIP-graph safe: reads k_contig, q_pos, q_stream from device memory
//   - Global far-tile fast path (0 mask/bias_idxs/bias loads past rel_extent)
//   - SWA & multi-seq (-np 2) mask pre-skip BEFORE loading K/V (skips 67%+ slots)
//   - Controlled by PAOAI_T218_FA_Q8_DECODE=0|1|2|3 (default 0 during dev)
// =============================================================================

template <int NWARPS, int GQA, bool IS_GLOBAL, bool SINGLE_SPLIT>
__launch_bounds__(32 * NWARPS, 4)
static __global__ void flash_attn_ext_q8_decode_gqa_kernel(
        const float    * __restrict__ Q_ptr,
        const char     * __restrict__ K_ptr,
        const char     * __restrict__ V_ptr,
        const half     * __restrict__ mask_ptr,
        const float    * __restrict__ sinks_ptr,
        float          * __restrict__ dst_or_parts,
        float2         * __restrict__ VKQ_meta,
        const float      scale,
        const int32_t    ne02,
        const int32_t    ne11,
        const int64_t    s02_f,
        const int64_t    s11_b,
        const int64_t    s12_b,
        const int64_t    s21_b,
        const int64_t    s22_b,
        const int64_t    bias_idxs_ne0,
        const bool       has_k_contig,
        const fattn_bias_indexed bias,
        const int32_t    n_splits) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int sp   = blockIdx.x;
    const int hk   = blockIdx.y;

    const int ib  = lane >> 3; // 0..3 (block_q8_0 index in D=128)
    const int iqs = lane & 7;  // 0..7 (4-byte int8 quad in block_q8_0::qs)

    const float scale_log2 = scale * PAOAI_LOG2E;

    // 1. Load Q[0..GQA-1] and quantize ONCE into Q8_1 in registers (native v_dot4_i32_i8)
    int   q_i32[GQA];
    float q_ds[GQA];
    const void * bias_row[GQA];
    float far_bias[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        const int h = hk * GQA + g;
        const float4 qv = *reinterpret_cast<const float4 *>(Q_ptr + int64_t(h) * s02_f + lane * 4);
        float amax = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, 1, 32));
        const float qd   = amax / 127.0f;
        const float invd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const uint8_t b0 = uint8_t(int8_t(rintf(qv.x * invd)));
        const uint8_t b1 = uint8_t(int8_t(rintf(qv.y * invd)));
        const uint8_t b2 = uint8_t(int8_t(rintf(qv.z * invd)));
        const uint8_t b3 = uint8_t(int8_t(rintf(qv.w * invd)));
        q_i32[g] = int(uint32_t(b0) | (uint32_t(b1) << 8) | (uint32_t(b2) << 16) | (uint32_t(b3) << 24));
        q_ds[g]  = qd * scale_log2;

        const fattn_bias_indexed hb = bias.for_head(0, h);
        bias_row[g] = hb.bias;
        far_bias[g] = hb.load_val(hb.bias, hb.rel_extent);
    }

    // 2. Read dynamic per-token metadata from device memory (100% HIP-graph safe!)
    const int32_t * k_pos_all  = bias.bias_idxs + 4;
    const int32_t * q_pos_ptr  = k_pos_all + int64_t(bias.n_streams) * bias.n_keys;
    const int32_t * q_strm_ptr = q_pos_ptr + bias.n_tokens_total;
    const int32_t   q_pos      = q_pos_ptr[0];
    const int32_t   q_stream   = q_strm_ptr[0];
    const int32_t * k_pos_strm = k_pos_all + int64_t(q_stream) * bias.n_keys;

    const char * K_h = K_ptr + int64_t(hk) * s12_b;
    const char * V_h = V_ptr + int64_t(hk) * s22_b;

    float4 O_acc[GQA];
    float  m_val[GQA];
    float  l_val[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        O_acc[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        m_val[g] = -FLT_MAX / 2.0f;
        l_val[g] = 0.0f;
    }

    auto process_kv_row = [&](const int k, const float add_bias_log2[GQA]) {
        // Overlap K and V DRAM loads upfront to hide V latency behind K dp4a + shuffles
        const block_q8_0 * kb = reinterpret_cast<const block_q8_0 *>(K_h + int64_t(k) * s11_b) + ib;
        const block_q8_0 * vb = reinterpret_cast<const block_q8_0 *>(V_h + int64_t(k) * s21_b) + ib;
        int k_q4, v_q4;
        ggml_cuda_memcpy_1<4, 2>(&k_q4, kb->qs + 4 * iqs);
        const float k_d = __half2float(kb->d);
        ggml_cuda_memcpy_1<4, 2>(&v_q4, vb->qs + 4 * iqs);
        const float v_d = __half2float(vb->d);

        float s_g[GQA];
#pragma unroll
        for (int g = 0; g < GQA; ++g) {
            int sumi = ggml_cuda_dp4a(k_q4, q_i32[g], 0);
            sumi += ggml_cuda_shfl_xor(sumi, 4, 32);
            sumi += ggml_cuda_shfl_xor(sumi, 2, 32);
            sumi += ggml_cuda_shfl_xor(sumi, 1, 32);
            float dot = float(sumi) * (k_d * q_ds[g]);
            dot += ggml_cuda_shfl_xor(dot, 16, 32);
            dot += ggml_cuda_shfl_xor(dot,  8, 32);
            s_g[g] = dot + add_bias_log2[g];
        }

        const float v0 = float(int8_t(v_q4 & 0xFF));
        const float v1 = float(int8_t((v_q4 >> 8) & 0xFF));
        const float v2 = float(int8_t((v_q4 >> 16) & 0xFF));
        const float v3 = float(int8_t((v_q4 >> 24) & 0xFF));

#pragma unroll
        for (int g = 0; g < GQA; ++g) {
            const float s = s_g[g];
            if (s > m_val[g]) {
                const float diff = m_val[g] - s;
                const float sc   = (diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? exp2f(diff) : 0.0f;
                m_val[g]  = s;
                l_val[g]  = l_val[g] * sc + 1.0f;
                O_acc[g].x = fmaf(v_d, v0, O_acc[g].x * sc);
                O_acc[g].y = fmaf(v_d, v1, O_acc[g].y * sc);
                O_acc[g].z = fmaf(v_d, v2, O_acc[g].z * sc);
                O_acc[g].w = fmaf(v_d, v3, O_acc[g].w * sc);
            } else {
                const float diff = s - m_val[g];
                const float p    = (diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? exp2f(diff) : 0.0f;
                const float pd   = p * v_d;
                l_val[g]  += p;
                O_acc[g].x = fmaf(pd, v0, O_acc[g].x);
                O_acc[g].y = fmaf(pd, v1, O_acc[g].y);
                O_acc[g].z = fmaf(pd, v2, O_acc[g].z);
                O_acc[g].w = fmaf(pd, v3, O_acc[g].w);
            }
        }
    };

    if constexpr (IS_GLOBAL) {
        const int32_t k_contig = has_k_contig ? bias.bias_idxs[bias_idxs_ne0 - 1] : 0;
        const bool use_far_shift = (k_contig > 0 && k_contig <= ne11 && q_stream == 0 && q_pos >= 0);
        const int32_t k_valid_end = use_far_shift ? min(k_contig, q_pos + 1) : ne11;
        const int32_t k_far_end   = (use_far_shift && q_pos > bias.rel_extent)
                                  ? min(k_valid_end, q_pos - bias.rel_extent) : 0;

        const int32_t chunk = (k_valid_end + n_splits - 1) / n_splits;
        const int32_t k_lo  = sp * chunk;
        const int32_t k_hi  = min(k_valid_end, k_lo + chunk);

        // Far fast path: 0 mask loads, 0 bias_idxs loads, 0 bias loads!
        const int32_t far_hi = min(k_hi, k_far_end);
        const float zero_b[GQA] = {0.0f, 0.0f, 0.0f};
#pragma unroll 1
        for (int k = k_lo + wid; k < far_hi; k += NWARPS) {
            process_kv_row(k, zero_b);
        }

        // Near / general tail: mask pre-skip BEFORE loading K/V!
        const int32_t near_lo = max(k_lo, k_far_end);
#pragma unroll 1
        for (int k = near_lo + wid; k < k_hi; k += NWARPS) {
            const float mf = __half2float(mask_ptr[k]);
            if (mf < -1e4f) {
                continue;
            }
            const int32_t kp   = k_pos_strm[k];
            const int64_t dist = (kp == INT32_MIN) ? -1 : int64_t(q_pos) - int64_t(kp);
            float b_log2[GQA];
#pragma unroll
            for (int g = 0; g < GQA; ++g) {
                const float bv = (dist >= 0 && dist < bias.rel_extent)
                               ? bias.load_val(bias_row[g], dist)
                               : far_bias[g];
                b_log2[g] = (mf + (use_far_shift ? (bv - far_bias[g]) : bv)) * PAOAI_LOG2E;
            }
            process_kv_row(k, b_log2);
        }

        if (use_far_shift) {
#pragma unroll
            for (int g = 0; g < GQA; ++g) {
                if (l_val[g] > 0.0f) {
                    m_val[g] += far_bias[g] * PAOAI_LOG2E;
                }
            }
        }
    } else {
        // SWA path: strided 16-key tiles across splits so all 40 CUs share active ring slots equally
#pragma unroll 1
        for (int32_t k_base = sp * 16; k_base < ne11; k_base += n_splits * 16) {
            const int32_t k_lim = min(ne11, k_base + 16);
#pragma unroll 1
            for (int32_t k = k_base + wid; k < k_lim; k += NWARPS) {
                const float mf = __half2float(mask_ptr[k]);
                if (mf < -1e4f) {
                    continue;
                }
                const int32_t kp   = k_pos_strm[k];
                const int64_t dist = (kp == INT32_MIN) ? -1 : int64_t(q_pos) - int64_t(kp);
                float b_log2[GQA];
#pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    const float bv = (dist >= 0 && dist < bias.rel_extent)
                                   ? bias.load_val(bias_row[g], dist)
                                   : far_bias[g];
                    b_log2[g] = (mf + bv) * PAOAI_LOG2E;
                }
                process_kv_row(k, b_log2);
            }
        }
    }

    // 3. Intra-block NWARPS reduction in LDS (6,240 B, 0 buffer_gl0_inv!)
    __shared__ float4 smem_O[NWARPS][GQA][32];
    __shared__ float  smem_m[NWARPS][GQA];
    __shared__ float  smem_l[NWARPS][GQA];

#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        smem_O[wid][g][lane] = O_acc[g];
        if (lane == 0) {
            smem_m[wid][g] = m_val[g];
            smem_l[wid][g] = l_val[g];
        }
    }
    fa_barrier<true>();

    if (wid == 0) {
#pragma unroll
        for (int g = 0; g < GQA; ++g) {
            const int h = hk * GQA + g;
            float m_blk = -FLT_MAX / 2.0f;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                if (smem_l[w][g] > 0.0f) {
                    m_blk = fmaxf(m_blk, smem_m[w][g]);
                }
            }
            if constexpr (SINGLE_SPLIT) {
                if (sinks_ptr) {
                    m_blk = fmaxf(m_blk, sinks_ptr[h] * PAOAI_LOG2E);
                }
            }

            float  l_blk = 0.0f;
            float4 o_blk = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                const float lw = smem_l[w][g];
                if (lw > 0.0f) {
                    const float diff = smem_m[w][g] - m_blk;
                    const float sc   = (diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? exp2f(diff) : 0.0f;
                    const float4 ow  = smem_O[w][g][lane];
                    l_blk  += lw * sc;
                    o_blk.x += ow.x * sc;
                    o_blk.y += ow.y * sc;
                    o_blk.z += ow.z * sc;
                    o_blk.w += ow.w * sc;
                }
            }
            if constexpr (SINGLE_SPLIT) {
                if (sinks_ptr) {
                    const float diff = sinks_ptr[h] * PAOAI_LOG2E - m_blk;
                    l_blk += (diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? exp2f(diff) : 0.0f;
                }
                const float4 out4 = make_float4(
                    fattn_normalize(o_blk.x, l_blk),
                    fattn_normalize(o_blk.y, l_blk),
                    fattn_normalize(o_blk.z, l_blk),
                    fattn_normalize(o_blk.w, l_blk));
                *reinterpret_cast<float4 *>(dst_or_parts + int64_t(h) * 128 + lane * 4) = out4;
            } else {
                *reinterpret_cast<float4 *>(dst_or_parts + (int64_t(h) * n_splits + sp) * 128 + lane * 4) = o_blk;
                if (lane == 0) {
                    VKQ_meta[int64_t(h) * n_splits + sp] = make_float2(m_blk, l_blk);
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, sinks_ptr, dst_or_parts, VKQ_meta,
        scale, ne02, ne11, s02_f, s11_b, s12_b, s21_b, s22_b,
        bias_idxs_ne0, has_k_contig, bias, n_splits);
    NO_DEVICE_CODE;
#endif
}

static __global__ void flash_attn_q8_decode_combine_kernel(
        const float  * __restrict__ VKQ_parts,
        const float2 * __restrict__ VKQ_meta,
        const float  * __restrict__ sinks_ptr,
        float        * __restrict__ dst_ptr,
        const int32_t  n_splits) {
    const int h = blockIdx.x;
    const int d = threadIdx.x; // 0..127

    const float2 * meta_h = VKQ_meta + int64_t(h) * n_splits;
    float m_max = -FLT_MAX / 2.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float2 ml = meta_h[sp];
        if (ml.y > 0.0f) {
            m_max = fmaxf(m_max, ml.x);
        }
    }
    if (sinks_ptr) {
        m_max = fmaxf(m_max, sinks_ptr[h] * PAOAI_LOG2E);
    }

    float l_tot = 0.0f;
    float acc   = 0.0f;
    const float * parts_h = VKQ_parts + int64_t(h) * n_splits * 128 + d;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float2 ml = meta_h[sp];
        if (ml.y > 0.0f) {
            const float diff = ml.x - m_max;
            const float sc   = (diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? exp2f(diff) : 0.0f;
            l_tot += ml.y * sc;
            acc   += parts_h[int64_t(sp) * 128] * sc;
        }
    }
    if (sinks_ptr) {
        const float diff = sinks_ptr[h] * PAOAI_LOG2E - m_max;
        l_tot += (diff >= PAOAI_SOFTMAX_FTZ_LOG2) ? exp2f(diff) : 0.0f;
    }

    dst_ptr[int64_t(h) * 128 + d] = fattn_normalize(acc, l_tot);
}

bool ggml_cuda_flash_attn_ext_q8_decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int mode) {
    if (mode <= 0) {
        return false;
    }
    const int dev_id = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[dev_id].cc;
    if (!amd_wmma_available(cc)) {
        return false;
    }

    const ggml_tensor * Q         = dst->src[0];
    const ggml_tensor * K         = dst->src[1];
    const ggml_tensor * V         = dst->src[2];
    const ggml_tensor * mask      = dst->src[3];
    const ggml_tensor * sinks     = dst->src[4];
    const ggml_tensor * kv_rows   = dst->src[5];
    const ggml_tensor * bias      = dst->src[6];
    const ggml_tensor * bias_idxs = dst->src[7];

    if (!Q || !K || !V || !mask || kv_rows || !bias || !bias_idxs) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_Q8_0 || V->type != GGML_TYPE_Q8_0 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (Q->ne[0] != 128 || V->ne[0] != 128 || dst->ne[0] != 128 || dst->nb[1] != 128 * sizeof(float) ||
            Q->ne[1] != 1 || Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1) {
        return false;
    }
    if (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] != 1 || mask->ne[0] < K->ne[1]) {
        return false;
    }
    if (!ggml_flash_attn_ext_bias_is_indexed(dst) || !ggml_flash_attn_ext_bias_is_rel_pos(dst)) {
        return false;
    }
    const bool is_swa = std::strstr(mask->name, "swa") != nullptr;
    const bool is_global = !is_swa && (std::strstr(mask->name, "attn_inp_kq_mask") != nullptr);
    if (!is_global && !is_swa) {
        return false;
    }

    const int32_t ne02 = int32_t(Q->ne[2]);
    const int32_t ne12 = int32_t(K->ne[2]);
    const int32_t ne11 = int32_t(K->ne[1]);
    if (ne12 <= 0 || ne02 != ne12 * 3 || ne11 < 512) {
        return false;
    }

    float scale = 1.0f;
    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    std::memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    std::memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    std::memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    const int64_t rem5 = bias_idxs->ne[0] - 2 * bias->ne[2] - 5;
    const bool has_k_contig = (rem5 > 0 && (rem5 % mask->ne[0]) == 0);
    const int32_t n_streams = int32_t(has_k_contig ? (rem5 / mask->ne[0]) : ((bias_idxs->ne[0] - 2 * bias->ne[2] - 4) / mask->ne[0]));
    if (n_streams <= 0) {
        return false;
    }
    const fattn_bias_indexed bias_info{
        (const void *) bias->data,
        (const int32_t *) bias_idxs->data,
        bias->ne[0],
        mask->ne[0],
        bias->ne[0] * bias->ne[1],
        0,
        bias->ne[2],
        n_streams,
        int32_t(bias->ne[0] - 1),
        true,
        bias->type == GGML_TYPE_F16
    };

    int32_t n_splits = is_global
        ? ((ne11 >= 8192) ? 32 : (ne11 >= 2048) ? 24 : 16)
        : ((ne11 >= 2048) ? 32 : 16);
    if (n_splits > ne11) {
        n_splits = 1;
    }

    cudaStream_t main_stream = ctx.stream();
    constexpr int NWARPS = 4;
    const dim3 blocks(n_splits, ne12, 1);
    const dim3 threads(32, NWARPS, 1);

    if (n_splits == 1) {
        if (is_global) {
            flash_attn_ext_q8_decode_gqa_kernel<NWARPS, 3, true, true><<<blocks, threads, 0, main_stream>>>(
                (const float *) Q->data, (const char *) K->data, (const char *) V->data,
                (const half *) mask->data, sinks ? (const float *) sinks->data : nullptr,
                (float *) dst->data, nullptr, scale,
                ne02, ne11,
                int64_t(Q->nb[2] / sizeof(float)),
                int64_t(K->nb[1]), int64_t(K->nb[2]),
                int64_t(V->nb[1]), int64_t(V->nb[2]),
                bias_idxs->ne[0], has_k_contig, bias_info, 1);
        } else {
            flash_attn_ext_q8_decode_gqa_kernel<NWARPS, 3, false, true><<<blocks, threads, 0, main_stream>>>(
                (const float *) Q->data, (const char *) K->data, (const char *) V->data,
                (const half *) mask->data, sinks ? (const float *) sinks->data : nullptr,
                (float *) dst->data, nullptr, scale,
                ne02, ne11,
                int64_t(Q->nb[2] / sizeof(float)),
                int64_t(K->nb[1]), int64_t(K->nb[2]),
                int64_t(V->nb[1]), int64_t(V->nb[2]),
                bias_idxs->ne[0], has_k_contig, bias_info, 1);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    ggml_cuda_pool_alloc<float>  parts_alloc(ctx.pool(), size_t(ne02) * size_t(n_splits) * 128u);
    ggml_cuda_pool_alloc<float2> meta_alloc(ctx.pool(),  size_t(ne02) * size_t(n_splits));

    if (is_global) {
        flash_attn_ext_q8_decode_gqa_kernel<NWARPS, 3, true, false><<<blocks, threads, 0, main_stream>>>(
            (const float *) Q->data, (const char *) K->data, (const char *) V->data,
            (const half *) mask->data, sinks ? (const float *) sinks->data : nullptr,
            parts_alloc.ptr, meta_alloc.ptr, scale,
            ne02, ne11,
            int64_t(Q->nb[2] / sizeof(float)),
            int64_t(K->nb[1]), int64_t(K->nb[2]),
            int64_t(V->nb[1]), int64_t(V->nb[2]),
            bias_idxs->ne[0], has_k_contig, bias_info, n_splits);
    } else {
        flash_attn_ext_q8_decode_gqa_kernel<NWARPS, 3, false, false><<<blocks, threads, 0, main_stream>>>(
            (const float *) Q->data, (const char *) K->data, (const char *) V->data,
            (const half *) mask->data, sinks ? (const float *) sinks->data : nullptr,
            parts_alloc.ptr, meta_alloc.ptr, scale,
            ne02, ne11,
            int64_t(Q->nb[2] / sizeof(float)),
            int64_t(K->nb[1]), int64_t(K->nb[2]),
            int64_t(V->nb[1]), int64_t(V->nb[2]),
            bias_idxs->ne[0], has_k_contig, bias_info, n_splits);
    }
    CUDA_CHECK(cudaGetLastError());

    flash_attn_q8_decode_combine_kernel<<<dim3(ne02, 1, 1), dim3(128, 1, 1), 0, main_stream>>>(
        parts_alloc.ptr, meta_alloc.ptr, sinks ? (const float *) sinks->data : nullptr,
        (float *) dst->data, n_splits);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
