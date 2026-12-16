#include "gated_delta_net.cuh"
#include "ggml-cuda/common.cuh"
#include "paoai-p2.h"
#include "unary.cuh"
#include "mmq.cuh"
#ifdef GGML_PAO_NPU
#include "paoai-npu.h"
#endif

#include <mutex>
#include <unordered_map>


// Warp reduction without the LDS crossbar: on RDNA the generic warp_reduce_sum compiles to 5 dependent
// ds_bpermute round trips (~100+ cycles each), which dominates the per-token latency of the recurrence.
// Same pairing/order of additions as warp_reduce_sum<32> (xor 16, 8, 4, 2, 1), so the result is bit-identical.
#if defined(GGML_USE_HIP) && (defined(RDNA3) || defined(RDNA4))
template <int mask>
static __device__ __forceinline__ float gdn_dpp_row_xmask(const float x) {
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x160 | mask, 0xf, 0xf, true));
}
static __device__ __forceinline__ float gdn_permlanex16_swap(const float x) {
    return __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(x), __float_as_int(x), 0x76543210, 0xFEDCBA98, true, false));
}
static __device__ __forceinline__ float gdn_warp_reduce_sum32(float x) {
    x += gdn_permlanex16_swap(x);
    x += gdn_dpp_row_xmask<8>(x);
    x += gdn_dpp_row_xmask<4>(x);
    x += gdn_dpp_row_xmask<2>(x);
    x += gdn_dpp_row_xmask<1>(x);
    return x;
}
#define GDN_DPP_REDUCE 1
#endif // defined(GGML_USE_HIP) && (defined(RDNA3) || defined(RDNA4))

template <int width>
static __device__ __forceinline__ float gdn_warp_reduce_sum(const float x) {
#if defined(GDN_DPP_REDUCE)
    if constexpr (width == 32) {
        return gdn_warp_reduce_sum32(x);
    }
#endif // defined(GDN_DPP_REDUCE)
    return warp_reduce_sum<width>(x);
}

static constexpr int gated_delta_net_num_warps(int cc) {
    return GGML_CUDA_CC_IS_RDNA3_5(cc) ? 32 : 4;
}

static_assert(gated_delta_net_num_warps(GGML_CUDA_CC_RDNA3_5) == 32);
static_assert(gated_delta_net_num_warps(GGML_CUDA_CC_RDNA3) == 4);

#if defined(RDNA3_5)
static constexpr int gdn_num_warps = gated_delta_net_num_warps(GGML_CUDA_CC_RDNA3_5);
#else
static constexpr int gdn_num_warps = gated_delta_net_num_warps(GGML_CUDA_CC_RDNA3);
#endif

template <int S_v, bool KDA, bool keep_rs_t>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * gdn_num_warps, 2)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    // each warp owns one column, using warp-level primitives to reduce across rows
    const int      lane     = threadIdx.x;
    const int      col      = blockIdx.z * blockDim.y + threadIdx.y;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    constexpr int rows_per_lane = (S_v + warp_size - 1) / warp_size;
    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * warp_size + lane;
        s_shard[r]  = curr_state[i];
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        const float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * warp_size + lane;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        if constexpr (!KDA) {
            const float g_val = expf(*g_t);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = gdn_warp_reduce_sum<warp_size>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = gdn_warp_reduce_sum<warp_size>(attn_partial);

            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                kv_shard += expf(g_t[i]) * s_shard[r] * k_reg[r];
            }

            float kv_col = gdn_warp_reduce_sum<warp_size>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                s_shard[r]  = expf(g_t[i]) * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = gdn_warp_reduce_sum<warp_size>(attn_partial);

            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * warp_size + lane;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * warp_size + lane;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

template <int H>
__global__ void __launch_bounds__(512, 2)
gated_delta_net_kda_tiled_128_cuda(const float * q,
                                   const float * k,
                                   const float * v,
                                   const float * g,
                                   const float * beta,
                                   const float * curr_state,
                                   float *       dst,
                                   float *       state,
                                   int64_t       n_tokens,
                                   int64_t       sq1,
                                   int64_t       sq2,
                                   int64_t       sq3,
                                   int64_t       sv1,
                                   int64_t       sv2,
                                   int64_t       sv3,
                                   int64_t       sb1,
                                   int64_t       sb2,
                                   int64_t       sb3,
                                   const uint3   neqk1_magic,
                                   const uint3   rq3_magic,
                                   float         scale) {
    constexpr int S_v = 128;
    constexpr int token_tile = 16;
    constexpr int warp_size = 32;
    constexpr int rows_per_lane = S_v / warp_size;

    __shared__ float q_shared[token_tile][S_v];
    __shared__ float k_shared[token_tile][S_v];
    __shared__ float g_shared[token_tile][S_v];
    __shared__ float beta_shared[token_tile];

    const int h_idx = blockIdx.x;
    const int sequence = blockIdx.y;
    const int lane = threadIdx.x;
    const int col = blockIdx.z * blockDim.y + threadIdx.y;
    const int thread = threadIdx.y * warp_size + lane;
    const int nthreads = blockDim.y * warp_size;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const int64_t state_offset = (sequence * H + h_idx) * S_v * S_v;
    curr_state += state_offset + col * S_v;
    state += state_offset;
    dst += (sequence * n_tokens * H + h_idx) * S_v;

    float s_shard[rows_per_lane];
    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        s_shard[r] = curr_state[r * warp_size + lane];
    }

    for (int t0 = 0; t0 < n_tokens; t0 += token_tile) {
        const int tile_size = min((int64_t) token_tile, n_tokens - t0);
        for (int idx = thread; idx < tile_size * S_v; idx += nthreads) {
            const int tt = idx / S_v;
            const int i = idx % S_v;
            const int t = t0 + tt;
            const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
            q_shared[tt][i] = q[iq3 * sq3 + t * sq2 + iq1 * sq1 + i];
            k_shared[tt][i] = k[iq3 * sq3 + t * sq2 + iq1 * sq1 + i];
            g_shared[tt][i] = g[gb_offset * S_v + i];
        }
        if (thread < tile_size) {
            beta_shared[thread] = beta[sequence * sb3 + (t0 + thread) * sb2 + h_idx * sb1];
        }
        __syncthreads();

        for (int tt = 0; tt < tile_size; ++tt) {
            const int t = t0 + tt;
            const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;
            float k_reg[rows_per_lane];
            float q_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                const int i = r * warp_size + lane;
                k_reg[r] = k_shared[tt][i];
                q_reg[r] = q_shared[tt][i];
            }

            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                const int i = r * warp_size + lane;
                kv_shard += expf(g_shared[tt][i]) * s_shard[r] * k_reg[r];
            }
            const float kv_col = gdn_warp_reduce_sum<warp_size>(kv_shard);
            const float delta_col = (v_t[col] - kv_col) * beta_shared[tt];

            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                const int i = r * warp_size + lane;
                s_shard[r] = expf(g_shared[tt][i]) * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }
            const float attn_col = gdn_warp_reduce_sum<warp_size>(attn_partial);
            if (lane == 0) {
                dst[(int64_t) t * S_v * H + col] = attn_col * scale;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        state[col * S_v + r * warp_size + lane] = s_shard[r];
    }
}

// Non-KDA variant with the per-token inputs (q, k, g, beta, v) staged in shared memory for a tile of tokens,
// and COLS state columns per warp (k/q are loaded once per token for all columns, and the number of waves
// competing for issue slots shrinks). The recurrence itself is unchanged: for every column the same
// operations are executed in the same order as in gated_delta_net_cuda, so results are bit-identical.
template <int S_v, int NUM_WARPS, int COLS, int TOKEN_TILE, bool keep_rs_t>
__global__ void __launch_bounds__(32 * NUM_WARPS, 1)
gated_delta_net_tiled_cuda(const float * q,
                           const float * k,
                           const float * v,
                           const float * g,
                           const float * beta,
                           const float * curr_state,
                           float *       dst,
                           float *       state,
                           int64_t       H,
                           int64_t       n_tokens,
                           int64_t       sq1,
                           int64_t       sq2,
                           int64_t       sq3,
                           int64_t       sv1,
                           int64_t       sv2,
                           int64_t       sv3,
                           int64_t       sb1,
                           int64_t       sb2,
                           int64_t       sb3,
                           const uint3   neqk1_magic,
                           const uint3   rq3_magic,
                           float         scale,
                           int64_t       state_slot_stride,
                           int           K) {
    constexpr int warp_size     = 32;
    constexpr int rows_per_lane = S_v / warp_size;
    constexpr int block_cols    = NUM_WARPS * COLS;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of the warp size");
    static_assert(S_v % block_cols == 0, "block columns must divide S_v");

    __shared__ float q_shared[TOKEN_TILE][S_v];
    __shared__ float k_shared[TOKEN_TILE][S_v];
    __shared__ float v_shared[TOKEN_TILE][block_cols];
    __shared__ float g_shared[TOKEN_TILE];
    __shared__ float beta_shared[TOKEN_TILE];

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      lane     = threadIdx.x;
    const int      col0     = blockIdx.z * block_cols;          // first column of the block
    const int      colw     = threadIdx.y * COLS;               // first column of this warp inside the block
    const int      thread   = threadIdx.y * warp_size + lane;
    constexpr int  nthreads = NUM_WARPS * warp_size;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const int64_t state_in_offset  = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + (col0 + colw) * S_v;
    float * attn_data = dst + (sequence * n_tokens * H + h_idx) * S_v + col0 + colw;

    float s_shard[COLS][rows_per_lane];

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int c = 0; c < COLS; c++) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            s_shard[c][r] = curr_state[c * S_v + r * warp_size + lane];
        }
    }

    for (int t0 = 0; t0 < n_tokens; t0 += TOKEN_TILE) {
        const int tile_size = min((int64_t) TOKEN_TILE, n_tokens - t0);

        for (int idx = thread; idx < tile_size * S_v; idx += nthreads) {
            const int tt = idx / S_v;
            const int i  = idx % S_v;
            const int t  = t0 + tt;
            q_shared[tt][i] = q[iq3 * sq3 + t * sq2 + iq1 * sq1 + i];
            k_shared[tt][i] = k[iq3 * sq3 + t * sq2 + iq1 * sq1 + i];
        }
        for (int idx = thread; idx < tile_size * block_cols; idx += nthreads) {
            const int tt = idx / block_cols;
            const int c  = idx % block_cols;
            const int t  = t0 + tt;
            v_shared[tt][c] = v[sequence * sv3 + t * sv2 + h_idx * sv1 + col0 + c];
        }
        if (thread < tile_size) {
            const int64_t gb_offset = sequence * sb3 + (t0 + thread) * sb2 + h_idx * sb1;
            g_shared[thread]    = g[gb_offset];
            beta_shared[thread] = beta[gb_offset];
        }
        __syncthreads();

        for (int tt = 0; tt < tile_size; ++tt) {
            const int t = t0 + tt;

            float k_reg[rows_per_lane];
            float q_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                k_reg[r] = k_shared[tt][i];
                q_reg[r] = q_shared[tt][i];
            }

            const float g_val    = expf(g_shared[tt]);
            const float beta_val = beta_shared[tt];

            // The FMA contractions are spelled out so that the results are bit-identical to the
            // compiler's contraction of gated_delta_net_cuda (fma chains from 0, fma(-g, kv, v)*beta,
            // fma(g, s, k*delta)) independently of the surrounding code.
            float attn_col[COLS];
#pragma unroll
            for (int c = 0; c < COLS; c++) {
                // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
                float kv_shard = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    kv_shard = fmaf(s_shard[c][r], k_reg[r], kv_shard);
                }
                const float kv_col = gdn_warp_reduce_sum<warp_size>(kv_shard);

                // delta[col] = (v[col] - g * kv[col]) * beta
                const float delta_col = fmaf(-g_val, kv_col, v_shared[tt][colw + c]) * beta_val;

                // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
                // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
                float attn_partial = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    s_shard[c][r] = fmaf(g_val, s_shard[c][r], k_reg[r] * delta_col);
                    attn_partial  = fmaf(s_shard[c][r], q_reg[r], attn_partial);
                }
                attn_col[c] = gdn_warp_reduce_sum<warp_size>(attn_partial);
            }

            if (lane < COLS) {
                float a = attn_col[0];
#pragma unroll
                for (int c = 1; c < COLS; c++) {
                    a = lane == c ? attn_col[c] : a;
                }
                attn_data[(int64_t) t * S_v * H + lane] = a * scale;
            }

            if constexpr (keep_rs_t) {
                const int target_slot = (int) n_tokens - 1 - t;
                if (target_slot >= 0 && target_slot < K) {
                    float * snapshot = state + target_slot * state_slot_stride + (col0 + colw) * S_v;
#pragma unroll
                    for (int c = 0; c < COLS; c++) {
#pragma unroll
                        for (int r = 0; r < rows_per_lane; r++) {
                            snapshot[c * S_v + r * warp_size + lane] = s_shard[c][r];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if constexpr (!keep_rs_t) {
#pragma unroll
        for (int c = 0; c < COLS; c++) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                state[(col0 + colw + c) * S_v + r * warp_size + lane] = s_shard[c][r];
            }
        }
    }
}


// ---------------------------------------------------------------------------------------------
// Chunked Gated DeltaNet prefill (RDNA3.5, S_v = 128, non-KDA, final state only, n_seqs == 1).
// Per chunk of CL tokens (G = in-chunk cumsum of g, D[r][s] = exp(G_r - G_s)):
//   A[r][s] = beta_r (k_r.k_s) D[r][s] (s < r),   T' = (I + A)^-1 diag(beta)
//   U  = T' (V - diag(e^G) K S0)                          (all delta-rule corrections, one product)
//   O  = scale diag(e^G) Q S0 + P U,   P[r][s] = scale (q_r.k_s) D[r][s] (s <= r)
//   S1 = e^{G_L} S0 + K^T diag(e^{G_L - G}) U
// gdn_chunk_prep_kernel: fully parallel, one block per (chunk, k-head) for its H/Hk value heads. Produces the chunk's
//     q/k (optionally through the fused causal conv + SiLU and the fused L2 norm) and v as fp16 rows, KK^T / QK^T on
//     WMMA, T by a barrier-free wave-level forward substitution, and writes T', P and the gate factors.
// gdn_chunk_scan_kernel: one block (8 waves) per value head, sequential over chunks; wave w owns 16 state columns
//     in fp32 WMMA accumulators. The chunk's q/k/T'/P are staged once per block in LDS (K^T transposed on the way in)
//     and the next chunk is prefetched into registers. Optionally applies the gated RMS norm of the output (fused).
// WMMA operands are fp16 with fp32 accumulation: not bit-identical to the sequential kernels (NMSE ~2e-7).
// GGML_GDN_CHUNK=0 disables the path (and every fusion that depends on it), GGML_GDN_CHUNK_MIN sets the token threshold.
#if defined(GGML_USE_HIP) && defined(RDNA3_5)
#define GDNC_ENABLED 1
#endif
#ifndef GDNC_SCAN_WAVES
#define GDNC_SCAN_WAVES 6
#endif
typedef _Float16 gdnc_v16h __attribute__((ext_vector_type(16)));
typedef float    gdnc_v8f  __attribute__((ext_vector_type(8)));

#if defined(GDNC_ENABLED)
#define GDNC_WMMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((a), (b), (c))
// A/B operand fragment from a row-major fp16 matrix: lane holds row (lane & 15), 16 consecutive k
static __device__ __forceinline__ gdnc_v16h gdnc_frag(const _Float16 * base, const int stride, const int row0, const int k0, const int lane) {
    const _Float16 * p = base + (row0 + (lane & 15)) * stride + k0;
    gdnc_v16h f;
    const uint4 a = *(const uint4 *) p, b = *(const uint4 *) (p + 8);
    __builtin_memcpy(&f, &a, 16); __builtin_memcpy(((char *) &f) + 16, &b, 16);
    return f;
}
// same, from 16 consecutive fp32 values
static __device__ __forceinline__ gdnc_v16h gdnc_frag_f32(const float * p) {
    gdnc_v16h f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 x = ((const float4 *) p)[j];
        f[4 * j + 0] = (_Float16) x.x; f[4 * j + 1] = (_Float16) x.y;
        f[4 * j + 2] = (_Float16) x.z; f[4 * j + 3] = (_Float16) x.w;
    }
    return f;
}
// accumulator tile (lane: column lane&15, rows 2e + (lane>>4)) -> B fragment (lane: column lane&15, rows 0..15)
static __device__ __forceinline__ gdnc_v16h gdnc_acc_to_frag(const gdnc_v8f & acc, const int lane) {
    gdnc_v16h f;
    const bool hi = lane >= 16;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float own = acc[e];
        const float oth = __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(own), __float_as_int(own), 0x76543210, 0xFEDCBA98, true, false));
        f[2 * e]     = (_Float16) (hi ? oth : own);
        f[2 * e + 1] = (_Float16) (hi ? own : oth);
    }
    return f;
}
#endif

// inputs of the chunk kernels: the q/k/v views of the GDN op, or (fused conv) the raw conv input x [T, C] with the
// conv history [C, 3] and taps [C, 4]: q/k/v element (t, c) is then silu(sum_j w[c][j] * in(t - 3 + j, c)), the
// ssm_conv_f32 + SiLU arithmetic of gdn_conv_direct_kernel
struct gdnc_in {
    const float * q;  const float * k;  const float * v;
    int64_t       sq1, sq2, sv1, sv2;
    const float * x;  const float * st; const float * cw;   // x == nullptr: read the views
    int64_t       C, qc, kc, vc;                            // x row stride, channel of element 0 of the q / k / v views
};

#if defined(GDNC_ENABLED)
// channels c..c+3 of token t through the causal conv + SiLU; wt[ch][j] = tap j of channel c + ch
static __device__ __forceinline__ float4 gdnc_conv4(const gdnc_in & in, const float (&wt)[4][4], const int64_t t, const int64_t c) {
    float s[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int64_t u = t - 3 + j;
        float xv[4];
        if (u >= 0) {
            const float4 v4 = *(const float4 *) (in.x + u * in.C + c);
            xv[0] = v4.x; xv[1] = v4.y; xv[2] = v4.z; xv[3] = v4.w;
        } else {
#pragma unroll
            for (int ch = 0; ch < 4; ++ch) xv[ch] = in.st[(c + ch) * 3 + (u + 3)];
        }
#pragma unroll
        for (int ch = 0; ch < 4; ++ch) s[ch] = fmaf(xv[ch], wt[ch][j], s[ch]);
    }
    float4 o;
    o.x = ggml_cuda_op_silu_single(s[0] + 0.0f); o.y = ggml_cuda_op_silu_single(s[1] + 0.0f);
    o.z = ggml_cuda_op_silu_single(s[2] + 0.0f); o.w = ggml_cuda_op_silu_single(s[3] + 0.0f);
    return o;
}
static __device__ __forceinline__ void gdnc_load_taps(const gdnc_in & in, const int64_t c, float (&wt)[4][4]) {
#pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        const float4 w4 = *(const float4 *) (in.cw + (c + ch) * 4);
        wt[ch][0] = w4.x; wt[ch][1] = w4.y; wt[ch][2] = w4.z; wt[ch][3] = w4.w;
    }
}
static __device__ __forceinline__ uint2 gdnc_pack4h(const float4 v) {
    const _Float16 h[4] = { (_Float16) v.x, (_Float16) v.y, (_Float16) v.z, (_Float16) v.w };
    uint2 u;
    __builtin_memcpy(&u, h, 8);
    return u;
}
// P2-L2a: 10-__shfl in-wave 4x32 half transpose (10 per pass x 2 passes = 20 __shfl, 1-way KTs stores)
static __device__ __forceinline__ void gdnc_kts_transpose_4x32(
        const uint4 v, const int pass, const int lane, uint32_t & r01, uint32_t & r23) {
    const int src0 = (lane & 24) | (4 * pass) | ((lane >> 1) & 3);
    const uint32_t w0 = __shfl(v.x, src0, 32);
    const uint32_t w1 = __shfl(v.y, src0, 32);
    const uint32_t w2 = __shfl(v.z, src0, 32);
    const uint32_t w3 = __shfl(v.w, src0, 32);
    const uint32_t a   = (lane & 1) ? w2 : w0;
    const uint32_t b   = (lane & 1) ? w3 : w1;
    const uint32_t a_o = __shfl_xor(a, 8, 32);
    const uint32_t b_o = __shfl_xor(b, 8, 32);
    const uint32_t p0  = ((lane >> 3) & 1) ? ((a_o >> 16) | (a & 0xffff0000u)) : ((a & 0xffffu) | ((a_o & 0xffffu) << 16));
    const uint32_t p1  = ((lane >> 3) & 1) ? ((b_o >> 16) | (b & 0xffff0000u)) : ((b & 0xffffu) | ((b_o & 0xffffu) << 16));
    const uint32_t p0_o = __shfl_xor(p0, 16, 32);
    const uint32_t p1_o = __shfl_xor(p1, 16, 32);
    const uint32_t t01 = (lane < 16) ? p0 : p1_o;
    const uint32_t t23 = (lane < 16) ? p0_o : p1;
    const int src_f = (((lane >> 1) & 1) << 4) | ((lane & 1) << 3) | (lane >> 2);
    r01 = __shfl(t01, src_f, 32);
    r23 = __shfl(t23, src_f, 32);
}
#endif

// K1: one block per (chunk, k-head), handling the H/Hk value heads that share it. Produces the (normalized) q/k and v
// of the chunk as fp16 rows (Qh/Kh [Hk, T, 128], Vh [H, T, 128]) for the scan, plus T', P and the gate factors.
template <int CL>
__global__ void __launch_bounds__(256)
gdn_chunk_prep_kernel(const gdnc_in in, const float * __restrict__ g,
        const float * __restrict__ beta, _Float16 * __restrict__ Tb, _Float16 * __restrict__ Pb, float2 * __restrict__ Gb,
        _Float16 * __restrict__ Qh, _Float16 * __restrict__ Kh, _Float16 * __restrict__ Vh,
        const int H, const int Hk, const int n_tokens, const int nch,
        const int64_t sb1, const int64_t sb2, const float scale,
        const float qk_eps, const float qk_mul) {
#if defined(GDNC_ENABLED)
    constexpr int SK   = 136;
    constexpr int NT   = CL / 16;
    constexpr int NTRI = NT * (NT + 1) / 2;
    constexpr int MR   = CL / 32;
    constexpr int CPW  = CL / 8;
    constexpr int NQK  = CL * 32 / 256;
    constexpr int RMAX = 4;
    __shared__ __align__(16) _Float16 Ks[CL * SK];
    __shared__ __align__(16) _Float16 Qs[CL * SK];
    __shared__ float KK[CL][CL + 1];
    __shared__ float QK[CL][CL + 1];
    __shared__ float A[CL][CL + 1];
    __shared__ float Gs[RMAX][CL], bs[RMAX][CL];
    const int hk = blockIdx.x, ch = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int cl = lane & 15, rh = lane >> 4;
    const int R = H / Hk;
    const int t0 = ch * CL, Lc = min(CL, n_tokens - t0);
    const int i4 = (tid & 31) * 4;   // this thread's 4 channels of every row it handles (row = (idx >> 5))

    {
        float4 kv[NQK], qv[NQK];
        if (in.x) {
            float wq[4][4], wk[4][4];
            gdnc_load_taps(in, in.qc + (int64_t) hk * in.sq1 + i4, wq);
            gdnc_load_taps(in, in.kc + (int64_t) hk * in.sq1 + i4, wk);
#pragma unroll
            for (int j = 0; j < NQK; ++j) {
                const int r = (tid + 256 * j) >> 5;
                const int64_t t = t0 + min(r, Lc - 1);
                qv[j] = gdnc_conv4(in, wq, t, in.qc + (int64_t) hk * in.sq1 + i4);
                kv[j] = gdnc_conv4(in, wk, t, in.kc + (int64_t) hk * in.sq1 + i4);
            }
        } else {
#pragma unroll
            for (int j = 0; j < NQK; ++j) {
                const int r = (tid + 256 * j) >> 5;
                const int64_t o = (int64_t) (t0 + min(r, Lc - 1)) * in.sq2 + (int64_t) hk * in.sq1 + i4;
                kv[j] = *(const float4 *) (in.k + o);
                qv[j] = *(const float4 *) (in.q + o);
            }
        }
        if (qk_eps >= 0.0f) {
            // fused q/k L2 norm: a row's 128 values are the float4s of one wave (row = idx >> 5)
#pragma unroll
            for (int j = 0; j < NQK; ++j) {
                const float sk = gdn_warp_reduce_sum<32>(kv[j].x * kv[j].x + kv[j].y * kv[j].y + kv[j].z * kv[j].z + kv[j].w * kv[j].w);
                const float sq = gdn_warp_reduce_sum<32>(qv[j].x * qv[j].x + qv[j].y * qv[j].y + qv[j].z * qv[j].z + qv[j].w * qv[j].w);
                const float fk = qk_mul * rsqrtf(sk + qk_eps), fq = qk_mul * rsqrtf(sq + qk_eps);
                kv[j].x *= fk; kv[j].y *= fk; kv[j].z *= fk; kv[j].w *= fk;
                qv[j].x *= fq; qv[j].y *= fq; qv[j].z *= fq; qv[j].w *= fq;
            }
        }
#pragma unroll
        for (int j = 0; j < NQK; ++j) {
            const int r = (tid + 256 * j) >> 5;
            const bool ok = r < Lc;
            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const uint2 kh = gdnc_pack4h(ok ? kv[j] : z4), qh = gdnc_pack4h(ok ? qv[j] : z4);
            *(uint2 *) (Ks + r * SK + i4) = kh;
            *(uint2 *) (Qs + r * SK + i4) = qh;
            if (ok) {
                const int64_t o = ((int64_t) hk * n_tokens + t0 + r) * 128 + i4;
                *(uint2 *) (Kh + o) = kh;
                *(uint2 *) (Qh + o) = qh;
            }
        }
        // v of the R value heads of this k-head -> Vh (fp16)
        for (int jh = 0; jh < R; ++jh) {
            const int h = hk + jh * Hk;
            float wv[4][4];
            if (in.x) gdnc_load_taps(in, in.vc + (int64_t) h * in.sv1 + i4, wv);
#pragma unroll
            for (int j = 0; j < NQK; ++j) {
                const int r = (tid + 256 * j) >> 5;
                if (r >= Lc) continue;
                const int64_t t = t0 + r;
                const float4 vv = in.x ? gdnc_conv4(in, wv, t, in.vc + (int64_t) h * in.sv1 + i4)
                                       : *(const float4 *) (in.v + t * in.sv2 + (int64_t) h * in.sv1 + i4);
                *(uint2 *) (Vh + ((int64_t) h * n_tokens + t) * 128 + i4) = gdnc_pack4h(vv);
            }
        }
    }
    for (int idx = tid; idx < R * CL; idx += 256) {
        const int j = idx / CL, r = idx % CL, h = hk + j * Hk;
        const int64_t o = (int64_t) (t0 + r) * sb2 + (int64_t) h * sb1;
        Gs[j][r] = r < Lc ? g[o]    : 0.0f;
        bs[j][r] = r < Lc ? beta[o] : 0.0f;
    }
    __syncthreads();
    if (tid < R) {
        float gv[CL];
#pragma unroll
        for (int r = 0; r < CL; ++r) gv[r] = Gs[tid][r];
#pragma unroll
        for (int r = 1; r < CL; ++r) gv[r] += gv[r - 1];
#pragma unroll
        for (int r = 0; r < CL; ++r) Gs[tid][r] = gv[r];
    }
    // raw lower-triangular tiles of K K^T and Q K^T (shared by all value heads of this k-head)
    for (int job = wave; job < 2 * NTRI; job += 8) {
        const bool isq = job >= NTRI;
        int jj = isq ? job - NTRI : job, rt = 0;
        while (jj >= rt + 1) { jj -= rt + 1; ++rt; }
        const int st = jj;
        const _Float16 * As = isq ? Qs : Ks;
        gdnc_v8f acc = {};
#pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            acc = GDNC_WMMA(gdnc_frag(As, SK, rt * 16, kk, lane), gdnc_frag(Ks, SK, st * 16, kk, lane), acc);
        }
        float (*D)[CL + 1] = isq ? QK : KK;
#pragma unroll
        for (int e = 0; e < 8; ++e) D[rt * 16 + 2 * e + rh][st * 16 + cl] = acc[e];
    }
    __syncthreads();

    for (int j = 0; j < R; ++j) {
        const int h = hk + j * Hk;
        _Float16 * Pp = Pb + ((int64_t) h * nch + ch) * CL * CL;
        for (int idx = tid; idx < CL * CL; idx += 256) {
            const int r = idx / CL, s = idx % CL;
            const float d = s <= r ? expf(Gs[j][r] - Gs[j][s]) : 0.0f;
            A[r][s] = s < r ? bs[j][r] * KK[r][s] * d : 0.0f;
            Pp[idx] = (_Float16) (s <= r ? scale * QK[r][s] * d : 0.0f);
        }
        if (tid < CL) {
            Gb[((int64_t) h * nch + ch) * CL + tid] = make_float2(expf(Gs[j][tid]), expf(Gs[j][CL - 1] - Gs[j][tid]));
        }
        __syncthreads();
        // T = (I + A)^-1 column by column, barrier-free: lane owns rows lane + 32 m, the wave CPW columns
        {
            const int j0 = wave * CPW;
            float x[MR][CPW];
#pragma unroll
            for (int m = 0; m < MR; ++m)
#pragma unroll
                for (int c = 0; c < CPW; ++c) x[m][c] = (lane + 32 * m == j0 + c) ? 1.0f : 0.0f;
#pragma unroll
            for (int qq = 0; qq < CL - 1; ++qq) {
                if (qq < j0) continue;
                float a[MR];
#pragma unroll
                for (int m = 0; m < MR; ++m) a[m] = A[lane + 32 * m][qq];
#pragma unroll
                for (int c = 0; c < CPW; ++c) {
                    const float xq = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x[qq / 32][c]), qq % 32));
#pragma unroll
                    for (int m = 0; m < MR; ++m) x[m][c] = fmaf(-a[m], xq, x[m][c]);
                }
            }
            _Float16 * Tp = Tb + ((int64_t) h * nch + ch) * CL * CL;
#pragma unroll
            for (int m = 0; m < MR; ++m) {
                const int r = lane + 32 * m;
                _Float16 tmp[CPW];
#pragma unroll
                for (int c = 0; c < CPW; ++c) tmp[c] = (_Float16) (x[m][c] * bs[j][j0 + c]);
                __builtin_memcpy(Tp + r * CL + j0, tmp, sizeof(tmp));
            }
        }
        __syncthreads();
    }
#else
    NO_DEVICE_CODE;
#endif
}

// P2-L1: sibling prep kernel reading NPU deferred bf16 C buffer directly (baseline gdn_chunk_prep_kernel stays untouched)
struct gdnc_in_c16 {
    const uint16_t * x16;
    const float *    st;
    const float *    cw;
    int64_t          sq1, sv1, C, qc, kc, vc;
    unsigned *       xflag;
    unsigned         xbit;
};

#if defined(GDNC_ENABLED)
static __device__ __forceinline__ float4 gdnc_conv4_c16(const gdnc_in_c16 & in, const float (&wt)[4][4],
        const int64_t t, const int64_t c, bool & bad_x, const bool valid_tok) {
    float s[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int64_t u = t - 3 + j;
        float xv[4];
        if (u >= 0) {
            const uint2 u2 = *(const uint2 *) (in.x16 + u * in.C + c);
            uint16_t h[4];
            __builtin_memcpy(h, &u2, sizeof(h));
#pragma unroll
            for (int ch = 0; ch < 4; ++ch) {
                if (valid_tok && (h[ch] & 0x7f80) == 0x7f80) {
                    bad_x = true;
                }
                xv[ch] = __uint_as_float((uint32_t) h[ch] << 16);
            }
        } else {
#pragma unroll
            for (int ch = 0; ch < 4; ++ch) xv[ch] = in.st[(c + ch) * 3 + (u + 3)];
        }
#pragma unroll
        for (int ch = 0; ch < 4; ++ch) s[ch] = fmaf(xv[ch], wt[ch][j], s[ch]);
    }
    float4 o;
    o.x = ggml_cuda_op_silu_single(s[0] + 0.0f); o.y = ggml_cuda_op_silu_single(s[1] + 0.0f);
    o.z = ggml_cuda_op_silu_single(s[2] + 0.0f); o.w = ggml_cuda_op_silu_single(s[3] + 0.0f);
    return o;
}
#endif

template <int CL>
__global__ void __launch_bounds__(256)
gdn_chunk_prep_c16_kernel(const gdnc_in_c16 in, const float * __restrict__ g,
        const float * __restrict__ beta, _Float16 * __restrict__ Tb, _Float16 * __restrict__ Pb, float2 * __restrict__ Gb,
        _Float16 * __restrict__ Qh, _Float16 * __restrict__ Kh, _Float16 * __restrict__ Vh,
        const int H, const int Hk, const int n_tokens, const int nch,
        const int64_t sb1, const int64_t sb2, const float scale,
        const float qk_eps, const float qk_mul) {
#if defined(GDNC_ENABLED)
    constexpr int SK   = 136;
    constexpr int NT   = CL / 16;
    constexpr int NTRI = NT * (NT + 1) / 2;
    constexpr int MR   = CL / 32;
    constexpr int CPW  = CL / 8;
    constexpr int NQK  = CL * 32 / 256;
    constexpr int RMAX = 4;
    __shared__ __align__(16) _Float16 Ks[CL * SK];
    __shared__ __align__(16) _Float16 Qs[CL * SK];
    __shared__ float KK[CL][CL + 1];
    __shared__ float QK[CL][CL + 1];
    __shared__ float A[CL][CL + 1];
    __shared__ float Gs[RMAX][CL], bs[RMAX][CL];
    const int hk = blockIdx.x, ch = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int cl = lane & 15, rh = lane >> 4;
    const int R = H / Hk;
    const int t0 = ch * CL, Lc = min(CL, n_tokens - t0);
    const int i4 = (tid & 31) * 4;

    {
        float4 kv[NQK], qv[NQK];
        bool bad_x = false;
        float wq[4][4], wk[4][4];
#pragma unroll
        for (int ch_ = 0; ch_ < 4; ++ch_) {
            const float4 q4 = *(const float4 *) (in.cw + (in.qc + (int64_t) hk * in.sq1 + i4 + ch_) * 4);
            const float4 k4 = *(const float4 *) (in.cw + (in.kc + (int64_t) hk * in.sq1 + i4 + ch_) * 4);
            wq[ch_][0] = q4.x; wq[ch_][1] = q4.y; wq[ch_][2] = q4.z; wq[ch_][3] = q4.w;
            wk[ch_][0] = k4.x; wk[ch_][1] = k4.y; wk[ch_][2] = k4.z; wk[ch_][3] = k4.w;
        }
#pragma unroll
        for (int j = 0; j < NQK; ++j) {
            const int r = (tid + 256 * j) >> 5;
            const bool ok = r < Lc;
            const int64_t t = t0 + min(r, Lc - 1);
            qv[j] = gdnc_conv4_c16(in, wq, t, in.qc + (int64_t) hk * in.sq1 + i4, bad_x, ok);
            kv[j] = gdnc_conv4_c16(in, wk, t, in.kc + (int64_t) hk * in.sq1 + i4, bad_x, ok);
        }
        if (qk_eps >= 0.0f) {
#pragma unroll
            for (int j = 0; j < NQK; ++j) {
                const float sk = gdn_warp_reduce_sum<32>(kv[j].x * kv[j].x + kv[j].y * kv[j].y + kv[j].z * kv[j].z + kv[j].w * kv[j].w);
                const float sq = gdn_warp_reduce_sum<32>(qv[j].x * qv[j].x + qv[j].y * qv[j].y + qv[j].z * qv[j].z + qv[j].w * qv[j].w);
                const float fk = qk_mul * rsqrtf(sk + qk_eps), fq = qk_mul * rsqrtf(sq + qk_eps);
                kv[j].x *= fk; kv[j].y *= fk; kv[j].z *= fk; kv[j].w *= fk;
                qv[j].x *= fq; qv[j].y *= fq; qv[j].z *= fq; qv[j].w *= fq;
            }
        }
#pragma unroll
        for (int j = 0; j < NQK; ++j) {
            const int r = (tid + 256 * j) >> 5;
            const bool ok = r < Lc;
            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const uint2 kh = gdnc_pack4h(ok ? kv[j] : z4), qh = gdnc_pack4h(ok ? qv[j] : z4);
            *(uint2 *) (Ks + r * SK + i4) = kh;
            *(uint2 *) (Qs + r * SK + i4) = qh;
            if (ok) {
                const int64_t o = ((int64_t) hk * n_tokens + t0 + r) * 128 + i4;
                *(uint2 *) (Kh + o) = kh;
                *(uint2 *) (Qh + o) = qh;
            }
        }
        for (int jh = 0; jh < R; ++jh) {
            const int h = hk + jh * Hk;
            float wv[4][4];
#pragma unroll
            for (int ch_ = 0; ch_ < 4; ++ch_) {
                const float4 w4 = *(const float4 *) (in.cw + (in.vc + (int64_t) h * in.sv1 + i4 + ch_) * 4);
                wv[ch_][0] = w4.x; wv[ch_][1] = w4.y; wv[ch_][2] = w4.z; wv[ch_][3] = w4.w;
            }
#pragma unroll
            for (int j = 0; j < NQK; ++j) {
                const int r = (tid + 256 * j) >> 5;
                if (r >= Lc) continue;
                const int64_t t = t0 + r;
                const float4 vv = gdnc_conv4_c16(in, wv, t, in.vc + (int64_t) h * in.sv1 + i4, bad_x, true);
                *(uint2 *) (Vh + ((int64_t) h * n_tokens + t) * 128 + i4) = gdnc_pack4h(vv);
            }
        }
        if (bad_x) {
            atomicOr_system(in.xflag, in.xbit);
        }
    }
    for (int idx = tid; idx < R * CL; idx += 256) {
        const int j = idx / CL, r = idx % CL, h = hk + j * Hk;
        const int64_t o = (int64_t) (t0 + r) * sb2 + (int64_t) h * sb1;
        Gs[j][r] = r < Lc ? g[o]    : 0.0f;
        bs[j][r] = r < Lc ? beta[o] : 0.0f;
    }
    __syncthreads();
    if (tid < R) {
        float gv[CL];
#pragma unroll
        for (int r = 0; r < CL; ++r) gv[r] = Gs[tid][r];
#pragma unroll
        for (int r = 1; r < CL; ++r) gv[r] += gv[r - 1];
#pragma unroll
        for (int r = 0; r < CL; ++r) Gs[tid][r] = gv[r];
    }
    for (int job = wave; job < 2 * NTRI; job += 8) {
        const bool isq = job >= NTRI;
        int jj = isq ? job - NTRI : job, rt = 0;
        while (jj >= rt + 1) { jj -= rt + 1; ++rt; }
        const int st = jj;
        const _Float16 * As = isq ? Qs : Ks;
        gdnc_v8f acc = {};
#pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            acc = GDNC_WMMA(gdnc_frag(As, SK, rt * 16, kk, lane), gdnc_frag(Ks, SK, st * 16, kk, lane), acc);
        }
        float (*D)[CL + 1] = isq ? QK : KK;
#pragma unroll
        for (int e = 0; e < 8; ++e) D[rt * 16 + 2 * e + rh][st * 16 + cl] = acc[e];
    }
    __syncthreads();

    for (int j = 0; j < R; ++j) {
        const int h = hk + j * Hk;
        _Float16 * Pp = Pb + ((int64_t) h * nch + ch) * CL * CL;
        for (int idx = tid; idx < CL * CL; idx += 256) {
            const int r = idx / CL, s = idx % CL;
            const float d = s <= r ? expf(Gs[j][r] - Gs[j][s]) : 0.0f;
            A[r][s] = s < r ? bs[j][r] * KK[r][s] * d : 0.0f;
            Pp[idx] = (_Float16) (s <= r ? scale * QK[r][s] * d : 0.0f);
        }
        if (tid < CL) {
            Gb[((int64_t) h * nch + ch) * CL + tid] = make_float2(expf(Gs[j][tid]), expf(Gs[j][CL - 1] - Gs[j][tid]));
        }
        __syncthreads();
        {
            const int j0 = wave * CPW;
            float x[MR][CPW];
#pragma unroll
            for (int m = 0; m < MR; ++m)
#pragma unroll
                for (int c = 0; c < CPW; ++c) x[m][c] = (lane + 32 * m == j0 + c) ? 1.0f : 0.0f;
#pragma unroll
            for (int qq = 0; qq < CL - 1; ++qq) {
                if (qq < j0) continue;
                float a[MR];
#pragma unroll
                for (int m = 0; m < MR; ++m) a[m] = A[lane + 32 * m][qq];
#pragma unroll
                for (int c = 0; c < CPW; ++c) {
                    const float xq = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x[qq / 32][c]), qq % 32));
#pragma unroll
                    for (int m = 0; m < MR; ++m) x[m][c] = fmaf(-a[m], xq, x[m][c]);
                }
            }
            _Float16 * Tp = Tb + ((int64_t) h * nch + ch) * CL * CL;
#pragma unroll
            for (int m = 0; m < MR; ++m) {
                const int r = lane + 32 * m;
                _Float16 tmp[CPW];
#pragma unroll
                for (int c = 0; c < CPW; ++c) tmp[c] = (_Float16) (x[m][c] * bs[j][j0 + c]);
                __builtin_memcpy(Tp + r * CL + j0, tmp, sizeof(tmp));
            }
        }
        __syncthreads();
    }
#else
    NO_DEVICE_CODE;
#endif
}

// K2: one block (8 waves) per value head, wave w owns state columns [16 w, 16 w + 16). The chunk's q/k/T'/P are
// staged once per block in LDS (K^T transposed on the way in); the next chunk is prefetched into registers.
// Untouched baseline kernel:
template <int CL>
__global__ void __launch_bounds__(256, GDNC_SCAN_WAVES)
gdn_chunk_scan_kernel(const _Float16 * __restrict__ Qh, const _Float16 * __restrict__ Kh, const _Float16 * __restrict__ Vh,
        const float * __restrict__ curr_state, float * __restrict__ dst, float * __restrict__ state,
        const _Float16 * __restrict__ Tb, const _Float16 * __restrict__ Pb, const float2 * __restrict__ Gb,
        const int H, const int Hk, const int n_tokens, const int nch, const float scale,
        const float * __restrict__ on_w, const float * __restrict__ on_z, float * __restrict__ on_out, uint16_t * __restrict__ on_out16,
        const float on_eps) {
#if defined(GDNC_ENABLED)
    constexpr int NT  = CL / 16;
    constexpr int SQ  = 136;
    constexpr int ST  = CL + 8;
    constexpr int NQK = CL * 32 / 256;            // 4-half groups of q (and of k) per thread per chunk
    constexpr int NTP = 2 * CL * CL / 8 / 256;         // uint4 of T'/P per thread per chunk
    static_assert(NTP * 256 == 2 * CL * CL / 8, "T'/P staging must divide evenly");
    __shared__ __align__(16) _Float16 Qs[CL * SQ];
    __shared__ __align__(16) _Float16 Ks[CL * SQ];
    __shared__ __align__(16) _Float16 KTs[128 * ST];
    __shared__ __align__(16) _Float16 Ts[CL * ST];
    __shared__ __align__(16) _Float16 Ps[CL * ST];
    __shared__ float2 Gs[CL];
    __shared__ float  red[CL][9];   // fused gated norm: per-row partial sums of squares of the 8 waves
    const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int hk = h % Hk;
    const int cl = lane & 15, rh = lane >> 4, col = wave * 16 + cl;

    const float * s_in = curr_state + (int64_t) h * 128 * 128;
    gdnc_v8f S[8];
#pragma unroll
    for (int it = 0; it < 8; ++it)
#pragma unroll
        for (int e = 0; e < 8; ++e) S[it][e] = s_in[col * 128 + it * 16 + 2 * e + rh];

    const _Float16 * kh = Kh + (int64_t) hk * n_tokens * 128;   // prep's fp16 rows: normalized q / k, v
    const _Float16 * qh = Qh + (int64_t) hk * n_tokens * 128;
    const _Float16 * vh = Vh + (int64_t) h * n_tokens * 128 + col;

    uint2 pk[NQK], pq[NQK];
    uint4  ptp[NTP];
    float2 pg = make_float2(0.0f, 0.0f);
    float  pv[NT][8];
    float  pz[NT][8];   // fused output norm: the gate z of this lane's rows / column, prefetched with v
    const float * zh = on_z ? on_z + (int64_t) h * 128 + col : nullptr;
    auto prefetch = [&](const int ch) {
        const int t0 = ch * CL;
#pragma unroll
        for (int j = 0; j < NQK; ++j) {
            const int idx = tid + 256 * j, r = idx >> 5, i = (idx & 31) * 4;
            const int64_t o = (int64_t) min(t0 + r, n_tokens - 1) * 128 + i;
            pk[j] = *(const uint2 *) (kh + o);
            pq[j] = *(const uint2 *) (qh + o);
        }
        const _Float16 * Tp = Tb + ((int64_t) h * nch + ch) * CL * CL;
        const _Float16 * Pp = Pb + ((int64_t) h * nch + ch) * CL * CL;
#pragma unroll
        for (int j = 0; j < NTP; ++j) {
            // 2 CL^2 / 8 is a multiple of 256 for CL = 32 / 64: no guard (a divergent guard forces vmcnt(0) at the join)
            const int idx = tid + 256 * j;
            const int w = idx % (CL * CL / 8);
            ptp[j] = *(const uint4 *) ((idx < CL * CL / 8 ? Tp : Pp) + w * 8);
        }
        pg = Gb[((int64_t) h * nch + ch) * CL + (tid % CL)];
    };
    // v / z of a chunk: issued right after the previous chunk consumed its own (one register copy each)
    auto prefetch_v = [&](const int ch) {
        const int t0 = ch * CL;
#pragma unroll
        for (int rt = 0; rt < NT; ++rt)
#pragma unroll
            for (int e = 0; e < 8; ++e) pv[rt][e] = (float) vh[(int64_t) min(t0 + rt * 16 + 2 * e + rh, n_tokens - 1) * 128];
    };
    auto prefetch_z = [&](const int ch) {
        const int t0 = ch * CL;
#pragma unroll
        for (int rt = 0; rt < NT; ++rt)
#pragma unroll
            for (int e = 0; e < 8; ++e) pz[rt][e] = zh[(int64_t) min(t0 + rt * 16 + 2 * e + rh, n_tokens - 1) * H * 128];
    };
    prefetch(0);
    prefetch_v(0);
    if (zh) prefetch_z(0);

    for (int ch = 0; ch < nch; ++ch) {
        const int t0 = ch * CL;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NQK; ++j) {
            const int idx = tid + 256 * j, r = idx >> 5, i = (idx & 31) * 4;
            *(uint2 *) (Ks + r * SQ + i) = pk[j];
            *(uint2 *) (Qs + r * SQ + i) = pq[j];
            _Float16 kk4[4];
            __builtin_memcpy(kk4, &pk[j], 8);
            KTs[(i + 0) * ST + r] = kk4[0]; KTs[(i + 1) * ST + r] = kk4[1];
            KTs[(i + 2) * ST + r] = kk4[2]; KTs[(i + 3) * ST + r] = kk4[3];
        }
#pragma unroll
        for (int j = 0; j < NTP; ++j) {
            const int idx = tid + 256 * j;
            const int w = idx % (CL * CL / 8), r = w / (CL / 8), c8 = (w % (CL / 8)) * 8;
            *(uint4 *) ((idx < CL * CL / 8 ? Ts : Ps) + r * ST + c8) = ptp[j];
        }
        if (tid < CL) Gs[tid] = pg;
        __syncthreads();
        // unconditional (clamped): a branch here makes the compiler drain the prefetch before the compute
        prefetch(min(ch + 1, nch - 1));

        // K S0, Q S0
        gdnc_v8f ks[NT], qs[NT];
#pragma unroll
        for (int rt = 0; rt < NT; ++rt) { ks[rt] = gdnc_v8f{}; qs[rt] = gdnc_v8f{}; }
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const gdnc_v16h sb = gdnc_acc_to_frag(S[it], lane);
#pragma unroll
            for (int rt = 0; rt < NT; ++rt) {
                ks[rt] = GDNC_WMMA(gdnc_frag(Ks, SQ, rt * 16, it * 16, lane), sb, ks[rt]);
                qs[rt] = GDNC_WMMA(gdnc_frag(Qs, SQ, rt * 16, it * 16, lane), sb, qs[rt]);
            }
        }
        // U = T' (V - diag(e^G) K S0)
        gdnc_v16h YB[NT];
#pragma unroll
        for (int rt = 0; rt < NT; ++rt) {
            gdnc_v8f y;
#pragma unroll
            for (int e = 0; e < 8; ++e) y[e] = fmaf(-Gs[rt * 16 + 2 * e + rh].x, ks[rt][e], pv[rt][e]);
            YB[rt] = gdnc_acc_to_frag(y, lane);
        }
        prefetch_v(min(ch + 1, nch - 1));
        gdnc_v8f U[NT];
        gdnc_v16h UB[NT];
#pragma unroll
        for (int rt = 0; rt < NT; ++rt) {
            gdnc_v8f u = {};
#pragma unroll
            for (int st = 0; st <= rt; ++st) u = GDNC_WMMA(gdnc_frag(Ts, ST, rt * 16, st * 16, lane), YB[st], u);
            U[rt]  = u;
            UB[rt] = gdnc_acc_to_frag(u, lane);
        }
        // S1 = e^{G_L} S0 + K^T diag(e^{G_L - G}) U
        gdnc_v16h UB2[NT];
#pragma unroll
        for (int st = 0; st < NT; ++st) {
            gdnc_v8f u;
#pragma unroll
            for (int e = 0; e < 8; ++e) u[e] = U[st][e] * Gs[st * 16 + 2 * e + rh].y;
            UB2[st] = gdnc_acc_to_frag(u, lane);
        }
        const float eGL = Gs[CL - 1].x;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            gdnc_v8f acc;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] = S[it][e] * eGL;
#pragma unroll
            for (int st = 0; st < NT; ++st) acc = GDNC_WMMA(gdnc_frag(KTs, ST, it * 16, st * 16, lane), UB2[st], acc);
            S[it] = acc;
        }
        // O = scale diag(e^G) Q S0 + P U
        gdnc_v8f O[NT];
#pragma unroll
        for (int rt = 0; rt < NT; ++rt) {
            gdnc_v8f o;
#pragma unroll
            for (int e = 0; e < 8; ++e) o[e] = qs[rt][e] * (Gs[rt * 16 + 2 * e + rh].x * scale);
#pragma unroll
            for (int st = 0; st <= rt; ++st) o = GDNC_WMMA(gdnc_frag(Ps, ST, rt * 16, st * 16, lane), UB[st], o);
            O[rt] = o;
        }
        if (on_z == nullptr) {
#pragma unroll
            for (int rt = 0; rt < NT; ++rt)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int t = t0 + rt * 16 + 2 * e + rh;
                    if (t < n_tokens) dst[((int64_t) t * H + h) * 128 + col] = O[rt][e];
                }
        } else {
            // fused gated RMS norm (rms_rows_f32<true>): v = rsqrt(mean(o^2) + eps) * o * w * sigmoid(z)
#pragma unroll
            for (int rt = 0; rt < NT; ++rt)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float p = O[rt][e] * O[rt][e];
                    p += __shfl_xor(p, 1, 32); p += __shfl_xor(p, 2, 32); p += __shfl_xor(p, 4, 32); p += __shfl_xor(p, 8, 32);
                    if (cl == 0) red[rt * 16 + 2 * e + rh][wave] = p;
                }
            __syncthreads();
            const float wc = on_w[col];
#pragma unroll
            for (int rt = 0; rt < NT; ++rt)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r = rt * 16 + 2 * e + rh, t = t0 + r;
                    float ss = 0.0f;
#pragma unroll
                    for (int w8 = 0; w8 < 8; ++w8) ss += red[r][w8];
                    if (t < n_tokens) {
                        const int64_t oi = ((int64_t) t * H + h) * 128 + col;
                        const float sc = rsqrtf(ss / 128.0f + on_eps);
                        const float v  = (sc * O[rt][e] * wc) * (1.0f / (1.0f + expf(-pz[rt][e])));
                        if (on_out) on_out[oi] = v;
                        if (on_out16) on_out16[oi] = ggml_cuda_f32_to_bf16_rne(v);
                    }
                }
            prefetch_z(min(ch + 1, nch - 1));
        }
    }

    float * s_out = state + (int64_t) h * 128 * 128;
#pragma unroll
    for (int it = 0; it < 8; ++it)
#pragma unroll
        for (int e = 0; e < 8; ++e) s_out[col * 128 + it * 16 + 2 * e + rh] = S[it][e];
#else
    NO_DEVICE_CODE;
#endif
}

// S14 Phase 2 sibling scan kernel: P2_LDS (1-way 20-shfl KTs + uint4 Ks/Qs, zero PromoteAlloca arrays) & P2_OUTNORM (silu/z16/f16)
template <int CL, bool P2_LDS, bool P2_OUTNORM, bool Z_IS_16>
__global__ void __launch_bounds__(256, GDNC_SCAN_WAVES)
gdn_chunk_scan_p2_kernel(const _Float16 * __restrict__ Qh, const _Float16 * __restrict__ Kh, const _Float16 * __restrict__ Vh,
        const float * __restrict__ curr_state, float * __restrict__ dst, float * __restrict__ state,
        const _Float16 * __restrict__ Tb, const _Float16 * __restrict__ Pb, const float2 * __restrict__ Gb,
        const int H, const int Hk, const int n_tokens, const int nch, const float scale,
        const float * __restrict__ on_w, const void * __restrict__ on_z_raw, float * __restrict__ on_out, uint16_t * __restrict__ on_out16,
        const float on_eps, unsigned * on_zflag, const unsigned on_zbit, const unsigned on_flags) {
#if defined(GDNC_ENABLED)
    constexpr int NT  = CL / 16;
    constexpr int SQ  = 136;
    constexpr int ST  = CL + 8;
    constexpr int NQK = CL * 32 / 256;
    constexpr int NTP = 2 * CL * CL / 8 / 256;
    static_assert(NTP * 256 == 2 * CL * CL / 8, "T'/P staging must divide evenly");
    static_assert(!P2_LDS || CL == 32, "P2-L2a transpose requires CL == 32");
    static_assert(!Z_IS_16 || P2_OUTNORM, "Z_IS_16 requires P2_OUTNORM");
    __shared__ __align__(16) _Float16 Qs[CL * SQ];
    __shared__ __align__(16) _Float16 Ks[CL * SQ];
    __shared__ __align__(16) _Float16 KTs[128 * ST];
    __shared__ __align__(16) _Float16 Ts[CL * ST];
    __shared__ __align__(16) _Float16 Ps[CL * ST];
    __shared__ float2 Gs[CL];
    __shared__ float  red[CL][9];
    const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int hk = h % Hk;
    const int cl = lane & 15, rh = lane >> 4, col = wave * 16 + cl;

    const float * s_in = curr_state + (int64_t) h * 128 * 128;
    gdnc_v8f S[8];
#pragma unroll
    for (int it = 0; it < 8; ++it)
#pragma unroll
        for (int e = 0; e < 8; ++e) S[it][e] = s_in[col * 128 + it * 16 + 2 * e + rh];

    const _Float16 * kh = Kh + (int64_t) hk * n_tokens * 128;
    const _Float16 * qh = Qh + (int64_t) hk * n_tokens * 128;
    const _Float16 * vh = Vh + (int64_t) h * n_tokens * 128 + col;

    uint2 pk[P2_LDS ? 1 : NQK], pq[P2_LDS ? 1 : NQK];
    uint4 pk4_0, pk4_1, pq4_0, pq4_1;   // named scalars: zero PromoteAlloca array LDS spill
    uint4 ptp[NTP];
    float2 pg = make_float2(0.0f, 0.0f);
    float pv[NT][8];
    float pz[Z_IS_16 ? 1 : NT][Z_IS_16 ? 1 : 8];
    uint32_t pz16[Z_IS_16 ? NT : 1][Z_IS_16 ? 4 : 1];
    bool bad_z = false;
    const bool has_on = P2_OUTNORM || (on_z_raw != nullptr);
    const int w_r = (wave & 3) * 8, w_k = (wave >> 2) * 64;
    const int c8 = w_k + 8 * (lane & 7);
    const int r0 = w_r + (lane >> 3), r1 = w_r + 4 + (lane >> 3);

    auto prefetch = [&](const int ch) {
        const int t0 = ch * CL;
        if constexpr (P2_LDS) {
            const int64_t o0 = (int64_t) min(t0 + r0, n_tokens - 1) * 128 + c8;
            const int64_t o1 = (int64_t) min(t0 + r1, n_tokens - 1) * 128 + c8;
            pk4_0 = *(const uint4 *) (kh + o0);
            pq4_0 = *(const uint4 *) (qh + o0);
            pk4_1 = *(const uint4 *) (kh + o1);
            pq4_1 = *(const uint4 *) (qh + o1);
        } else {
#pragma unroll
            for (int j = 0; j < NQK; ++j) {
                const int idx = tid + 256 * j, r = idx >> 5, i = (idx & 31) * 4;
                const int64_t o = (int64_t) min(t0 + r, n_tokens - 1) * 128 + i;
                pk[j] = *(const uint2 *) (kh + o);
                pq[j] = *(const uint2 *) (qh + o);
            }
        }
        const _Float16 * Tp = Tb + ((int64_t) h * nch + ch) * CL * CL;
        const _Float16 * Pp = Pb + ((int64_t) h * nch + ch) * CL * CL;
#pragma unroll
        for (int j = 0; j < NTP; ++j) {
            const int idx = tid + 256 * j;
            const int w = idx % (CL * CL / 8);
            ptp[j] = *(const uint4 *) ((idx < CL * CL / 8 ? Tp : Pp) + w * 8);
        }
        pg = Gb[((int64_t) h * nch + ch) * CL + (tid % CL)];
    };
    auto prefetch_v = [&](const int ch) {
        const int t0 = ch * CL;
#pragma unroll
        for (int rt = 0; rt < NT; ++rt)
#pragma unroll
            for (int e = 0; e < 8; ++e) pv[rt][e] = (float) vh[(int64_t) min(t0 + rt * 16 + 2 * e + rh, n_tokens - 1) * 128];
    };
    auto prefetch_z = [&](const int ch) {
        const int t0 = ch * CL;
        if constexpr (Z_IS_16) {
            const uint16_t * zh16 = (const uint16_t *) on_z_raw + (int64_t) h * 128 + col;
#pragma unroll
            for (int rt = 0; rt < NT; ++rt)
#pragma unroll
                for (int e2 = 0; e2 < 4; ++e2) {
                    const int t0_e = t0 + rt * 16 + 4 * e2 + rh;
                    const uint16_t u0 = zh16[(int64_t) min(t0_e, n_tokens - 1) * H * 128];
                    const uint16_t u1 = zh16[(int64_t) min(t0_e + 2, n_tokens - 1) * H * 128];
                    pz16[rt][e2] = (uint32_t) u0 | ((uint32_t) u1 << 16);
                }
        } else {
            const float * zh = (const float *) on_z_raw + (int64_t) h * 128 + col;
#pragma unroll
            for (int rt = 0; rt < NT; ++rt)
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    pz[rt][e] = zh[(int64_t) min(t0 + rt * 16 + 2 * e + rh, n_tokens - 1) * H * 128];
        }
    };
    prefetch(0);
    prefetch_v(0);
    if (has_on) prefetch_z(0);

    for (int ch = 0; ch < nch; ++ch) {
        const int t0 = ch * CL;
        __syncthreads();
        if constexpr (P2_LDS) {
            *(uint4 *) (Ks + r0 * SQ + c8) = pk4_0;
            *(uint4 *) (Qs + r0 * SQ + c8) = pq4_0;
            *(uint4 *) (Ks + r1 * SQ + c8) = pk4_1;
            *(uint4 *) (Qs + r1 * SQ + c8) = pq4_1;
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                uint32_t r01_0, r23_0, r01_1, r23_1;
                gdnc_kts_transpose_4x32(pk4_0, pass, lane, r01_0, r23_0);
                gdnc_kts_transpose_4x32(pk4_1, pass, lane, r01_1, r23_1);
                *(uint4 *) (KTs + (w_k + 32 * pass + lane) * ST + w_r) = make_uint4(r01_0, r23_0, r01_1, r23_1);
            }
        } else {
#pragma unroll
            for (int j = 0; j < NQK; ++j) {
                const int idx = tid + 256 * j, r = idx >> 5, i = (idx & 31) * 4;
                *(uint2 *) (Ks + r * SQ + i) = pk[j];
                *(uint2 *) (Qs + r * SQ + i) = pq[j];
                _Float16 kk4[4];
                __builtin_memcpy(kk4, &pk[j], 8);
                KTs[(i + 0) * ST + r] = kk4[0]; KTs[(i + 1) * ST + r] = kk4[1];
                KTs[(i + 2) * ST + r] = kk4[2]; KTs[(i + 3) * ST + r] = kk4[3];
            }
        }
#pragma unroll
        for (int j = 0; j < NTP; ++j) {
            const int idx = tid + 256 * j;
            const int w = idx % (CL * CL / 8), r = w / (CL / 8), col8 = (w % (CL / 8)) * 8;
            *(uint4 *) ((idx < CL * CL / 8 ? Ts : Ps) + r * ST + col8) = ptp[j];
        }
        if (tid < CL) Gs[tid] = pg;
        __syncthreads();
        prefetch(min(ch + 1, nch - 1));

        gdnc_v8f ks[NT], qs[NT];
#pragma unroll
        for (int rt = 0; rt < NT; ++rt) { ks[rt] = gdnc_v8f{}; qs[rt] = gdnc_v8f{}; }
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const gdnc_v16h sb = gdnc_acc_to_frag(S[it], lane);
#pragma unroll
            for (int rt = 0; rt < NT; ++rt) {
                ks[rt] = GDNC_WMMA(gdnc_frag(Ks, SQ, rt * 16, it * 16, lane), sb, ks[rt]);
                qs[rt] = GDNC_WMMA(gdnc_frag(Qs, SQ, rt * 16, it * 16, lane), sb, qs[rt]);
            }
        }
        gdnc_v16h YB[NT];
#pragma unroll
        for (int rt = 0; rt < NT; ++rt) {
            gdnc_v8f y;
#pragma unroll
            for (int e = 0; e < 8; ++e) y[e] = fmaf(-Gs[rt * 16 + 2 * e + rh].x, ks[rt][e], pv[rt][e]);
            YB[rt] = gdnc_acc_to_frag(y, lane);
        }
        prefetch_v(min(ch + 1, nch - 1));
        gdnc_v8f U[NT];
        gdnc_v16h UB[NT];
#pragma unroll
        for (int rt = 0; rt < NT; ++rt) {
            gdnc_v8f u = {};
#pragma unroll
            for (int st = 0; st <= rt; ++st) u = GDNC_WMMA(gdnc_frag(Ts, ST, rt * 16, st * 16, lane), YB[st], u);
            U[rt]  = u;
            UB[rt] = gdnc_acc_to_frag(u, lane);
        }
        gdnc_v16h UB2[NT];
#pragma unroll
        for (int st = 0; st < NT; ++st) {
            gdnc_v8f u;
#pragma unroll
            for (int e = 0; e < 8; ++e) u[e] = U[st][e] * Gs[st * 16 + 2 * e + rh].y;
            UB2[st] = gdnc_acc_to_frag(u, lane);
        }
        const float eGL = Gs[CL - 1].x;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            gdnc_v8f acc;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] = S[it][e] * eGL;
#pragma unroll
            for (int st = 0; st < NT; ++st) acc = GDNC_WMMA(gdnc_frag(KTs, ST, it * 16, st * 16, lane), UB2[st], acc);
            S[it] = acc;
        }
        gdnc_v8f O[NT];
#pragma unroll
        for (int rt = 0; rt < NT; ++rt) {
            gdnc_v8f o;
#pragma unroll
            for (int e = 0; e < 8; ++e) o[e] = qs[rt][e] * (Gs[rt * 16 + 2 * e + rh].x * scale);
#pragma unroll
            for (int st = 0; st <= rt; ++st) o = GDNC_WMMA(gdnc_frag(Ps, ST, rt * 16, st * 16, lane), UB[st], o);
            O[rt] = o;
        }
        if (!has_on) {
#pragma unroll
            for (int rt = 0; rt < NT; ++rt)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int t = t0 + rt * 16 + 2 * e + rh;
                    if (t < n_tokens) dst[((int64_t) t * H + h) * 128 + col] = O[rt][e];
                }
        } else {
#pragma unroll
            for (int rt = 0; rt < NT; ++rt)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float p = O[rt][e] * O[rt][e];
                    p += __shfl_xor(p, 1, 32); p += __shfl_xor(p, 2, 32); p += __shfl_xor(p, 4, 32); p += __shfl_xor(p, 8, 32);
                    if (cl == 0) red[rt * 16 + 2 * e + rh][wave] = p;
                }
            __syncthreads();
            const float wc = on_w[col];
#pragma unroll
            for (int rt = 0; rt < NT; ++rt)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r = rt * 16 + 2 * e + rh, t = t0 + r;
                    float ss;
                    if constexpr (P2_OUTNORM) {
                        ss = ((red[r][0] + red[r][1]) + (red[r][2] + red[r][3])) +
                             ((red[r][4] + red[r][5]) + (red[r][6] + red[r][7]));
                    } else {
                        ss = 0.0f;
#pragma unroll
                        for (int w8 = 0; w8 < 8; ++w8) ss += red[r][w8];
                    }
                    if (t < n_tokens) {
                        const int64_t oi = ((int64_t) t * H + h) * 128 + col;
                        const float sc = rsqrtf(ss / 128.0f + on_eps);
                        float zc;
                        if constexpr (Z_IS_16) {
                            const uint32_t pk_z = pz16[rt][e >> 1];
                            const uint16_t u = (uint16_t) ((e & 1) ? (pk_z >> 16) : (pk_z & 0xffffu));
                            if ((u & 0x7f80) == 0x7f80) bad_z = true;
                            zc = __uint_as_float((uint32_t) u << 16);
                        } else {
                            zc = pz[rt][e];
                        }
                        const float gz = (P2_OUTNORM && (on_flags & 1u)) ? (zc / (1.0f + expf(-zc)))
                                                                         : (1.0f / (1.0f + expf(-zc)));
                        const float v  = (sc * O[rt][e] * wc) * gz;
                        if (on_out) on_out[oi] = v;
                        if (on_out16) {
                            if constexpr (P2_OUTNORM) {
                                on_out16[oi] = (on_flags & 2u) ? __half_as_ushort(__float2half_rn(v))
                                                               : ggml_cuda_f32_to_bf16_rne(v);
                            } else {
                                on_out16[oi] = ggml_cuda_f32_to_bf16_rne(v);
                            }
                        }
                    }
                }
            prefetch_z(min(ch + 1, nch - 1));
        }
    }
    if constexpr (Z_IS_16) {
        if (bad_z) {
            atomicOr_system(on_zflag, on_zbit);
        }
    } else {
        (void) bad_z; (void) on_zflag; (void) on_zbit; (void) on_flags;
    }

    float * s_out = state + (int64_t) h * 128 * 128;
#pragma unroll
    for (int it = 0; it < 8; ++it)
#pragma unroll
        for (int e = 0; e < 8; ++e) s_out[col * 128 + it * 16 + 2 * e + rh] = S[it][e];
#else
    NO_DEVICE_CODE;
#endif
}

static bool gdn_chunk_enabled() {
    static const int v = getenv("GGML_GDN_CHUNK") ? atoi(getenv("GGML_GDN_CHUNK")) : 1;
    return v != 0;
}

static int gdn_chunk_min_tokens() {
    static const int v = getenv("GGML_GDN_CHUNK_MIN") ? atoi(getenv("GGML_GDN_CHUNK_MIN")) : 256;
    return v;
}

// the dispatch condition of the chunked prefill path (single source of truth for the op and the q/k-norm fusion)
static bool gdn_chunk_eligible_raw(const int cc, const bool kda, const bool keep_rs, const int64_t S_v, const int64_t H,
        const int64_t Hk, const int64_t n_tokens, const int64_t n_seqs, const int64_t sq1, const int64_t sq2,
        const void * q_d, const void * k_d) {
#if defined(GGML_USE_HIP)
    const bool aligned = sq1 % 4 == 0 && sq2 % 4 == 0 && ((uintptr_t) q_d) % 16 == 0 && ((uintptr_t) k_d) % 16 == 0;
    return !kda && !keep_rs && GGML_CUDA_CC_IS_RDNA3_5(cc) && S_v == 128 && n_seqs == 1 && n_tokens >= gdn_chunk_min_tokens() &&
        aligned && Hk > 0 && H % Hk == 0 && H / Hk <= 4 && gdn_chunk_enabled();
#else
    GGML_UNUSED(cc); GGML_UNUSED(kda); GGML_UNUSED(keep_rs); GGML_UNUSED(S_v); GGML_UNUSED(H); GGML_UNUSED(Hk);
    GGML_UNUSED(n_tokens); GGML_UNUSED(n_seqs); GGML_UNUSED(sq1); GGML_UNUSED(sq2); GGML_UNUSED(q_d); GGML_UNUSED(k_d);
    return false;
#endif
}

bool ggml_cuda_gdn_chunk_eligible(const ggml_tensor * gdn, const ggml_tensor * q, const ggml_tensor * k) {
    const ggml_tensor * v = gdn->src[2];
    if (gdn->op != GGML_OP_GATED_DELTA_NET || q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(q, k) || !ggml_are_same_stride(q, k) || !ggml_is_contiguous_rows(q) || q->ne[1] != gdn->src[0]->ne[1]) {
        return false;
    }
    const int  cc      = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const bool kda     = gdn->src[3]->ne[0] == v->ne[0];
    const bool keep_rs = ggml_get_op_params_i32(gdn, 0) > 1;
    return gdn_chunk_eligible_raw(cc, kda, keep_rs, v->ne[0], v->ne[1], q->ne[1], v->ne[2], v->ne[3],
        (int64_t) (q->nb[1] / sizeof(float)), (int64_t) (q->nb[2] / sizeof(float)), q->data, k->data);
}

struct gdn_qk_norm_ovr {
    const ggml_tensor * q;
    const ggml_tensor * k;
    float eps;
    float mul;
};
static std::mutex                                                   g_gdn_qk_mtx;
static std::unordered_map<const ggml_tensor *, gdn_qk_norm_ovr>     g_gdn_qk;

struct gdn_conv_ovr {
    const float * x;
    const float * st;
    const float * cw;
    int64_t       C, qc, kc, vc;
    const uint16_t * x16;
    unsigned *       xflag;
    unsigned         xbit;
    const void *     xdefer_d;
};
static std::unordered_map<const ggml_tensor *, gdn_conv_ovr> g_gdn_conv;

void ggml_cuda_gdn_set_conv(const ggml_tensor * gdn, const float * x, const float * st, const float * cw,
        int64_t C, int64_t qc, int64_t kc, int64_t vc,
        const uint16_t * x16, unsigned * xflag, unsigned xbit, const void * xdefer_d) {
    std::lock_guard<std::mutex> lk(g_gdn_qk_mtx);
    g_gdn_conv[gdn] = { x, st, cw, C, qc, kc, vc, x16, xflag, xbit, xdefer_d };
}

struct gdn_out_norm_ovr {
    const float * w;
    const float * z;
    float *       out;
    uint16_t *    out16;
    float         eps;
    const uint16_t * z16;
    unsigned *       zflag;
    unsigned         zbit;
    const void *     zdefer_d;
    bool             silu;
    bool             out16_is_f16;
    size_t           z_wait_bytes;
};
static std::unordered_map<const ggml_tensor *, gdn_out_norm_ovr> g_gdn_on;

void ggml_cuda_gdn_set_out_norm(const ggml_tensor * gdn, const float * w, const float * z, float * out, uint16_t * out16, float eps,
        const uint16_t * z16, unsigned * zflag, unsigned zbit, const void * zdefer_d,
        bool silu, bool out16_is_f16, size_t z_wait_bytes) {
    std::lock_guard<std::mutex> lk(g_gdn_qk_mtx);
    g_gdn_on[gdn] = { w, z, out, out16, eps, z16, zflag, zbit, zdefer_d, silu, out16_is_f16, z_wait_bytes };
}

bool ggml_cuda_gdn_chunk_eligible_node(const ggml_tensor * gdn) {
    const ggml_tensor * q = gdn->src[0], * k = gdn->src[1];
    {
        std::lock_guard<std::mutex> lk(g_gdn_qk_mtx);
        auto it = g_gdn_qk.find(gdn);
        if (it != g_gdn_qk.end()) { q = it->second.q; k = it->second.k; }
    }
    return ggml_cuda_gdn_chunk_eligible(gdn, q, k);
}

void ggml_cuda_gdn_set_qk_norm(const ggml_tensor * gdn, const ggml_tensor * q_raw, const ggml_tensor * k_raw, float eps, float mul) {
    std::lock_guard<std::mutex> lk(g_gdn_qk_mtx);
    g_gdn_qk[gdn] = { q_raw, k_raw, eps, mul };
}

// QS1 replay kernels (spec QS-S3 E4). Inserted into gated_delta_net.cu before launch_gated_delta_net; the AR kernel // PaoAI QS1
// (gated_delta_net_cuda), the tiled kernel and the cache fusion are not touched. // PaoAI QS1
// One warp per state column; grid (H, 1, S_v / num_warps), block (32, num_warps): the AR launch's grid and block (the // PaoAI QS1
// same num_warps rule as launch_gated_delta_net, see ggml_cuda_qs1_num_warps). The arithmetic is the AR kernel's statements // PaoAI QS1
// (EXPLICIT_FMA false) or the explicit fmaf form of gated_delta_net_tiled_cuda (true); gdn_warp_reduce_sum and expf as in the // PaoAI QS1
// AR kernel. The counts (n_acc, p) come from device memory (ctrl), never from kernel arguments. // PaoAI QS1
template <bool EXPLICIT_FMA, int rows_per_lane> // PaoAI QS1
static __device__ __forceinline__ void gdn_qs1_update(float (&s_shard)[rows_per_lane], const float (&k_reg)[rows_per_lane], // PaoAI QS1
                                                       const float v_col, const float g_val, const float beta_val) { // PaoAI QS1
    float kv_shard = 0.0f; // PaoAI QS1
    if constexpr (!EXPLICIT_FMA) { // PaoAI QS1
#pragma unroll // PaoAI QS1
        for (int r = 0; r < rows_per_lane; r++) { // PaoAI QS1
            kv_shard += s_shard[r] * k_reg[r]; // PaoAI QS1
        } // PaoAI QS1
    } else { // PaoAI QS1
#pragma unroll // PaoAI QS1
        for (int r = 0; r < rows_per_lane; r++) { // PaoAI QS1
            kv_shard = fmaf(s_shard[r], k_reg[r], kv_shard); // PaoAI QS1
        } // PaoAI QS1
    } // PaoAI QS1
    const float kv_col = gdn_warp_reduce_sum<32>(kv_shard); // PaoAI QS1
    float delta_col; // PaoAI QS1
    if constexpr (!EXPLICIT_FMA) { // PaoAI QS1
        delta_col = (v_col - g_val * kv_col) * beta_val; // PaoAI QS1
    } else { // PaoAI QS1
        delta_col = fmaf(-g_val, kv_col, v_col) * beta_val; // PaoAI QS1
    } // PaoAI QS1
#pragma unroll // PaoAI QS1
    for (int r = 0; r < rows_per_lane; r++) { // PaoAI QS1
        if constexpr (!EXPLICIT_FMA) { // PaoAI QS1
            s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col; // PaoAI QS1
        } else { // PaoAI QS1
            s_shard[r] = fmaf(g_val, s_shard[r], k_reg[r] * delta_col); // PaoAI QS1
        } // PaoAI QS1
    } // PaoAI QS1
} // PaoAI QS1
 // PaoAI QS1
template <bool EXPLICIT_FMA, int rows_per_lane> // PaoAI QS1
static __device__ __forceinline__ float gdn_qs1_attn(const float (&s_shard)[rows_per_lane], const float (&q_reg)[rows_per_lane]) { // PaoAI QS1
    float attn_partial = 0.0f; // PaoAI QS1
#pragma unroll // PaoAI QS1
    for (int r = 0; r < rows_per_lane; r++) { // PaoAI QS1
        if constexpr (!EXPLICIT_FMA) { // PaoAI QS1
            attn_partial += s_shard[r] * q_reg[r]; // PaoAI QS1
        } else { // PaoAI QS1
            attn_partial = fmaf(s_shard[r], q_reg[r], attn_partial); // PaoAI QS1
        } // PaoAI QS1
    } // PaoAI QS1
    return gdn_warp_reduce_sum<32>(attn_partial); // PaoAI QS1
} // PaoAI QS1
 // PaoAI QS1
// rp, n <= 15: replay the n_acc accepted words of bank row p, run the call's n words with outputs, store the committed // PaoAI QS1
// state after n - m words (m = min(n, P); after the replay when n <= P), write the new bank row (positions 0..m-1 = words // PaoAI QS1
// n-m..n-1, zeros after). Word layout: k [S_k, H_k] at 0, v [S_v, H], g (log) [H], beta [H]; w = S_k*H_k + S_v*H + 2*H. // PaoAI QS1
template <int S_v, bool EXPLICIT_FMA> // PaoAI QS1
__global__ void __launch_bounds__(32 * gdn_num_warps, 2) // PaoAI QS1
gated_delta_net_rp_cuda(const float * q, const float * k, const float * v, const float * g, const float * beta, // PaoAI QS1
                        const float * s0, const float * bank, const int32_t * ctrl, float * attn_out, float * commit_out, // PaoAI QS1
                        float * bank_out, int64_t H, int64_t H_k, int64_t n_tokens, int64_t S_k, // PaoAI QS1
                        int64_t sq1, int64_t sq2, int64_t sv1, int64_t sv2, int64_t sb1, int64_t sb2, // PaoAI QS1
                        const uint3 neqk1_magic, float scale, int P, int bank_flip) { // PaoAI QS1
    constexpr int warp_size = 32; // PaoAI QS1
    constexpr int rows_per_lane = S_v / warp_size; // PaoAI QS1
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of the warp size"); // PaoAI QS1
 // PaoAI QS1
    const int h_idx = blockIdx.x; // PaoAI QS1
    const int lane  = threadIdx.x; // PaoAI QS1
    const int col   = blockIdx.z * blockDim.y + threadIdx.y; // PaoAI QS1
 // PaoAI QS1
    const int64_t w = S_k * H_k + S_v * H + 2 * H; // PaoAI QS1
    const int64_t m = n_tokens < (int64_t) P ? n_tokens : (int64_t) P; // PaoAI QS1
    const int64_t commit_at = n_tokens - m; // PaoAI QS1
 // PaoAI QS1
    int n_acc = ctrl[0]; // PaoAI QS1
    n_acc = n_acc < 0 ? 0 : (n_acc > P ? P : n_acc); // PaoAI QS1
    int p = ctrl[1]; // PaoAI QS1
    p = p < 0 ? 0 : (p > 1 ? 1 : p); // PaoAI QS1
    const float * bank_row = bank + (int64_t) p * P * w; // PaoAI QS1
 // PaoAI QS1
    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic); // PaoAI QS1
 // PaoAI QS1
    float s_shard[rows_per_lane]; // PaoAI QS1
    const float * st = s0 + (int64_t) h_idx * S_v * S_v + col * S_v; // PaoAI QS1
#pragma unroll // PaoAI QS1
    for (int r = 0; r < rows_per_lane; r++) { // PaoAI QS1
        s_shard[r] = st[r * warp_size + lane]; // PaoAI QS1
    } // PaoAI QS1
 // PaoAI QS1
    for (int i = 0; i < n_acc; i++) { // PaoAI QS1
        const float * wd = bank_row + (int64_t) i * w; // PaoAI QS1
        const float * k_w = wd + (int64_t) iq1 * S_k; // PaoAI QS1
        float k_reg[rows_per_lane]; // PaoAI QS1
#pragma unroll // PaoAI QS1
        for (int r = 0; r < rows_per_lane; r++) { // PaoAI QS1
            k_reg[r] = k_w[r * warp_size + lane]; // PaoAI QS1
        } // PaoAI QS1
        const float g_val    = expf(wd[S_k * H_k + S_v * H + h_idx]); // PaoAI QS1
        const float beta_val = wd[S_k * H_k + S_v * H + H + h_idx]; // PaoAI QS1
        gdn_qs1_update<EXPLICIT_FMA, rows_per_lane>(s_shard, k_reg, wd[S_k * H_k + h_idx * S_v + col], g_val, beta_val); // PaoAI QS1
    } // PaoAI QS1
 // PaoAI QS1
    if (commit_at == 0) { // PaoAI QS1
#pragma unroll // PaoAI QS1
        for (int r = 0; r < rows_per_lane; r++) { // PaoAI QS1
            commit_out[(int64_t) h_idx * S_v * S_v + col * S_v + r * warp_size + lane] = s_shard[r]; // PaoAI QS1
        } // PaoAI QS1
    } // PaoAI QS1
 // PaoAI QS1
    for (int64_t t = 0; t < n_tokens; t++) { // PaoAI QS1
        const float * q_t = q + t * sq2 + iq1 * sq1; // PaoAI QS1
        const float * k_t = k + t * sq2 + iq1 * sq1; // PaoAI QS1
        const float * v_t = v + t * sv2 + h_idx * sv1; // PaoAI QS1
        const int64_t gb  = t * sb2 + h_idx * sb1; // PaoAI QS1
        const float beta_val = beta[gb]; // PaoAI QS1
        const float g_val    = expf(g[gb]); // PaoAI QS1
 // PaoAI QS1
        float k_reg[rows_per_lane]; // PaoAI QS1
        float q_reg[rows_per_lane]; // PaoAI QS1
#pragma unroll // PaoAI QS1
        for (int r = 0; r < rows_per_lane; r++) { // PaoAI QS1
            const int i = r * warp_size + lane; // PaoAI QS1
            k_reg[r] = k_t[i]; // PaoAI QS1
            q_reg[r] = q_t[i]; // PaoAI QS1
        } // PaoAI QS1
        gdn_qs1_update<EXPLICIT_FMA, rows_per_lane>(s_shard, k_reg, v_t[col], g_val, beta_val); // PaoAI QS1
        const float attn_col = gdn_qs1_attn<EXPLICIT_FMA, rows_per_lane>(s_shard, q_reg); // PaoAI QS1
        if (lane == 0) { // PaoAI QS1
            attn_out[(t * H + h_idx) * S_v + col] = attn_col * scale; // PaoAI QS1
        } // PaoAI QS1
        if (t + 1 == commit_at) { // PaoAI QS1
#pragma unroll // PaoAI QS1
            for (int r = 0; r < rows_per_lane; r++) { // PaoAI QS1
                commit_out[(int64_t) h_idx * S_v * S_v + col * S_v + r * warp_size + lane] = s_shard[r]; // PaoAI QS1
            } // PaoAI QS1
        } // PaoAI QS1
    } // PaoAI QS1
 // PaoAI QS1
    // the new bank row: k by blocks with h_idx < H_k (z == 0, warp 0), v by lane 0 of each column, g and beta by z == 0, // PaoAI QS1
    // warp 0, lane 0; positions past m are zeros // PaoAI QS1
    for (int pos = 0; pos < P; pos++) { // PaoAI QS1
        const bool live = pos < m; // PaoAI QS1
        const int64_t t = n_tokens - m + pos; // PaoAI QS1
        float * wo = bank_out + (bank_flip ? (int64_t) (1 - p) * P * w : 0) + (int64_t) pos * w; // PaoAI QS1
        if (blockIdx.z == 0 && threadIdx.y == 0 && h_idx < H_k) { // PaoAI QS1
            for (int s = lane; s < S_k; s += warp_size) { // PaoAI QS1
                wo[h_idx * S_k + s] = live ? k[t * sq2 + h_idx * sq1 + s] : 0.0f; // PaoAI QS1
            } // PaoAI QS1
        } // PaoAI QS1
        if (lane == 0) { // PaoAI QS1
            wo[S_k * H_k + h_idx * S_v + col] = live ? v[t * sv2 + h_idx * sv1 + col] : 0.0f; // PaoAI QS1
        } // PaoAI QS1
        if (blockIdx.z == 0 && threadIdx.y == 0 && lane == 0) { // PaoAI QS1
            wo[S_k * H_k + S_v * H + h_idx]     = live ? g[t * sb2 + h_idx * sb1] : 0.0f; // PaoAI QS1
            wo[S_k * H_k + S_v * H + H + h_idx] = live ? beta[t * sb2 + h_idx * sb1] : 0.0f; // PaoAI QS1
        } // PaoAI QS1
    } // PaoAI QS1
} // PaoAI QS1
 // PaoAI QS1
// cm: s0 updated by the first n_acc words of bank row p (the replay of the rp kernel without the call's words) // PaoAI QS1
template <int S_v, bool EXPLICIT_FMA> // PaoAI QS1
__global__ void __launch_bounds__(32 * gdn_num_warps, 2) // PaoAI QS1
gated_delta_net_cm_cuda(const float * s0, const float * bank, const int32_t * ctrl, float * out, // PaoAI QS1
                        int64_t H, int64_t H_k, int64_t S_k, const uint3 neqk1_magic, int P) { // PaoAI QS1
    constexpr int warp_size = 32; // PaoAI QS1
    constexpr int rows_per_lane = S_v / warp_size; // PaoAI QS1
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of the warp size"); // PaoAI QS1
 // PaoAI QS1
    const int h_idx = blockIdx.x; // PaoAI QS1
    const int lane  = threadIdx.x; // PaoAI QS1
    const int col   = blockIdx.z * blockDim.y + threadIdx.y; // PaoAI QS1
    const int64_t w = S_k * H_k + S_v * H + 2 * H; // PaoAI QS1
 // PaoAI QS1
    int n_acc = ctrl[0]; // PaoAI QS1
    n_acc = n_acc < 0 ? 0 : (n_acc > P ? P : n_acc); // PaoAI QS1
    int p = ctrl[1]; // PaoAI QS1
    p = p < 0 ? 0 : (p > 1 ? 1 : p); // PaoAI QS1
    const float * bank_row = bank + (int64_t) p * P * w; // PaoAI QS1
 // PaoAI QS1
    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic); // PaoAI QS1
 // PaoAI QS1
    float s_shard[rows_per_lane]; // PaoAI QS1
    const float * st = s0 + (int64_t) h_idx * S_v * S_v + col * S_v; // PaoAI QS1
#pragma unroll // PaoAI QS1
    for (int r = 0; r < rows_per_lane; r++) { // PaoAI QS1
        s_shard[r] = st[r * warp_size + lane]; // PaoAI QS1
    } // PaoAI QS1
 // PaoAI QS1
    for (int i = 0; i < n_acc; i++) { // PaoAI QS1
        const float * wd = bank_row + (int64_t) i * w; // PaoAI QS1
        const float * k_w = wd + (int64_t) iq1 * S_k; // PaoAI QS1
        float k_reg[rows_per_lane]; // PaoAI QS1
#pragma unroll // PaoAI QS1
        for (int r = 0; r < rows_per_lane; r++) { // PaoAI QS1
            k_reg[r] = k_w[r * warp_size + lane]; // PaoAI QS1
        } // PaoAI QS1
        const float g_val    = expf(wd[S_k * H_k + S_v * H + h_idx]); // PaoAI QS1
        const float beta_val = wd[S_k * H_k + S_v * H + H + h_idx]; // PaoAI QS1
        gdn_qs1_update<EXPLICIT_FMA, rows_per_lane>(s_shard, k_reg, wd[S_k * H_k + h_idx * S_v + col], g_val, beta_val); // PaoAI QS1
    } // PaoAI QS1
 // PaoAI QS1
#pragma unroll // PaoAI QS1
    for (int r = 0; r < rows_per_lane; r++) { // PaoAI QS1
        out[(int64_t) h_idx * S_v * S_v + col * S_v + r * warp_size + lane] = s_shard[r]; // PaoAI QS1
    } // PaoAI QS1
} // PaoAI QS1
 // PaoAI QS1
// bank copy for the n >= 16 path: one thread per bank element (the same layout and the same zeros as the rp kernel) // PaoAI QS1
__global__ void gdn_qs1_bank_copy_kernel(const float * k, const float * v, const float * g, const float * beta, // PaoAI QS1
                                         float * bank_out, int64_t n, int64_t P, int64_t H, int64_t H_k, int64_t S_k, // PaoAI QS1
                                         int64_t S_v, int64_t sq1, int64_t sq2, int64_t sv1, int64_t sv2, // PaoAI QS1
                                         int64_t sb1, int64_t sb2, const int32_t * ctrl, int bank_flip) { // PaoAI QS1
    const int64_t w     = S_k * H_k + S_v * H + 2 * H; // PaoAI QS1
    const int64_t total = P * w; // PaoAI QS1
    const int64_t idx   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; // PaoAI QS1
    if (idx >= total) { // PaoAI QS1
        return; // PaoAI QS1
    } // PaoAI QS1
    const int64_t pos  = idx / w; // PaoAI QS1
    const int64_t o    = idx % w; // PaoAI QS1
    const int64_t m    = n < P ? n : P; // PaoAI QS1
    float val = 0.0f; // PaoAI QS1
    if (pos < m) { // PaoAI QS1
        const int64_t t = n - m + pos; // PaoAI QS1
        if (o < S_k * H_k) { // PaoAI QS1
            const int64_t hk = o / S_k; // PaoAI QS1
            const int64_t s  = o % S_k; // PaoAI QS1
            val = k[t * sq2 + hk * sq1 + s]; // PaoAI QS1
        } else if (o < S_k * H_k + S_v * H) { // PaoAI QS1
            const int64_t r  = o - S_k * H_k; // PaoAI QS1
            const int64_t hv = r / S_v; // PaoAI QS1
            const int64_t c  = r % S_v; // PaoAI QS1
            val = v[t * sv2 + hv * sv1 + c]; // PaoAI QS1
        } else if (o < S_k * H_k + S_v * H + H) { // PaoAI QS1
            const int64_t hh = o - S_k * H_k - S_v * H; // PaoAI QS1
            val = g[t * sb2 + hh * sb1]; // PaoAI QS1
        } else { // PaoAI QS1
            const int64_t hh = o - S_k * H_k - S_v * H - H; // PaoAI QS1
            val = beta[t * sb2 + hh * sb1]; // PaoAI QS1
        } // PaoAI QS1
    } // PaoAI QS1
    int p = ctrl[1]; // PaoAI QS1
    p = p < 0 ? 0 : (p > 1 ? 1 : p); // PaoAI QS1
    bank_out[(bank_flip ? (int64_t) (1 - p) * P * w : 0) + idx] = val; // PaoAI QS1
} // PaoAI QS1
 // PaoAI QS1
template <bool KDA, bool keep_rs_t>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, cudaStream_t stream) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const int warp_size = ggml_cuda_info().devices[id].warp_size;
    // Qwen3.6 PP2048 measured faster on gfx1151 on 2026-09-02. Retest if occupancy changes.
    const int num_warps = GGML_CUDA_CC_IS_RDNA3_5(cc) && S_v == 128 && (H == 32 || H == 48 || H == 64) && !KDA ? 32 :
        (GGML_CUDA_CC_IS_RDNA3_5(cc) ? 16 : gated_delta_net_num_warps(cc));
    dim3      grid_dims(H, n_seqs, (S_v + num_warps - 1) / num_warps);
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    if constexpr (KDA && !keep_rs_t) {
        if (GGML_CUDA_CC_IS_RDNA3_5(cc) && S_v == 128 && (H == 16 || H == 32) && n_tokens >= 16 && n_seqs == 1) {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
            auto kernel = H == 16 ? gated_delta_net_kda_tiled_128_cuda<16> : gated_delta_net_kda_tiled_128_cuda<32>;
            ggml_cuda_kernel_launch(kernel, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, n_tokens,
                sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                neqk1_magic, rq3_magic, scale);
            return;
        }
    }

    if constexpr (!KDA) {
        if (GGML_CUDA_CC_IS_RDNA3_5(cc) && S_v == 128 && num_warps == 32 && n_tokens >= 16) {
            // 16 warps x 4 columns per block, 16-token tiles: best of the swept configurations on gfx1151
            //     (2048 tokens, H=32: 5.03 ms -> 2.2 ms; H=64: 9.29 ms -> 4.5 ms).
            const int cfg = getenv("GGML_GDN_TILE_CFG") ? atoi(getenv("GGML_GDN_TILE_CFG")) : (H == 48 ? 1 : 0);
            auto launch_tiled = [&](auto kernel, int warps, int cols) {
                const dim3 tiled_grid(H, n_seqs, S_v / (warps * cols));
                const dim3 tiled_block(warp_size, warps, 1);
                const ggml_cuda_kernel_launch_params launch_params(tiled_grid, tiled_block, 0, stream);
                ggml_cuda_kernel_launch(kernel, launch_params,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens,
                    sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                    neqk1_magic, rq3_magic, scale, state_slot_stride, K);
            };
            switch (cfg) {
                case 1: launch_tiled(gated_delta_net_tiled_cuda<128, 8,  8, 16, keep_rs_t>, 8,  8); break;
                case 2: launch_tiled(gated_delta_net_tiled_cuda<128, 32, 2, 16, keep_rs_t>, 32, 2); break;
                case 3: launch_tiled(gated_delta_net_tiled_cuda<128, 16, 4,  8, keep_rs_t>, 16, 4); break;
                default: launch_tiled(gated_delta_net_tiled_cuda<128, 16, 4, 16, keep_rs_t>, 16, 4); break;
            }
            return;
        }
    }

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<16, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<32, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<64, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K);
            break;
        }
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

// QS1 (spec QS-S3 E6): dump hook of the keep calls. Env QS1_GDN_DUMP=<dir> (read once); unset = no behaviour change. Every keep // PaoAI QS1
// call appends one line to <dir>/index.txt as key=value pairs: call=<no> K=<K> n=<n> s0=<s0 device pointer> layer=<layer guess = // PaoAI QS1
// call mod 48> pass=<call / 48> file=<gdn-<call>.bin, or none when the call is not dumped>. For the layers in // PaoAI QS1
// QS1_GDN_DUMP_LAYERS (default 0,23,47) and the passes below QS1_GDN_DUMP_PASSES (default 10) the call goes to // PaoAI QS1
// <dir>/gdn-<call>.bin: a header of 19 little-endian int32 (magic "QS1D", version 1, n, H, H_k, S_v, S_k, K, layer, pass, // PaoAI QS1
// sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3: strides in floats), then q, k, v, g, beta compacted (per token and head), // PaoAI QS1
// s0, the attention rows, and the min(n, K) slots read from state + slot * slot_stride. The chunked path (returns before // PaoAI QS1
// this hook) is not dumped. A set hook on a captured stream aborts (run with GGML_CUDA_DISABLE_GRAPHS=1). // PaoAI QS1
static void qs1_gdn_dump_call(ggml_backend_cuda_context & ctx, const float * q_d, const float * k_d, const float * v_d, // PaoAI QS1
                              const float * g_d, const float * b_d, const float * s0_d, const float * attn_d, // PaoAI QS1
                              const float * state_d, int64_t slot_stride, int64_t S_v, int64_t H, int64_t H_k, // PaoAI QS1
                              int64_t n_tokens, int64_t S_k, int K, int64_t sq1, int64_t sq2, int64_t sq3, int64_t sv1, // PaoAI QS1
                              int64_t sv2, int64_t sv3, int64_t sb1, int64_t sb2, int64_t sb3) { // PaoAI QS1
    static const char * dir = getenv("QS1_GDN_DUMP"); // PaoAI QS1
    if (dir == nullptr || dir[0] == '\0') { // PaoAI QS1
        return; // PaoAI QS1
    } // PaoAI QS1
    cudaStream_t stream = ctx.stream(); // PaoAI QS1
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone; // PaoAI QS1
    CUDA_CHECK(cudaStreamIsCapturing(stream, &cap)); // PaoAI QS1
    if (cap != cudaStreamCaptureStatusNone) { // PaoAI QS1
        GGML_ABORT("QS1_GDN_DUMP is set but the stream is capturing: run with GGML_CUDA_DISABLE_GRAPHS=1"); // PaoAI QS1
    } // PaoAI QS1
    static int64_t calls = 0; // PaoAI QS1
    const int64_t call  = calls++; // PaoAI QS1
    const int     layer = (int) (call % 48); // PaoAI QS1
    const int     pass  = (int) (call / 48); // PaoAI QS1
    static const std::vector<int> layers = [] { // PaoAI QS1
        std::vector<int> v; // PaoAI QS1
        const char * env = getenv("QS1_GDN_DUMP_LAYERS"); // PaoAI QS1
        std::string str  = env != nullptr ? env : "0,23,47"; // PaoAI QS1
        std::string cur; // PaoAI QS1
        for (char c : str + ",") { // PaoAI QS1
            if (c == ',') { // PaoAI QS1
                if (!cur.empty()) { // PaoAI QS1
                    v.push_back(atoi(cur.c_str())); // PaoAI QS1
                } // PaoAI QS1
                cur.clear(); // PaoAI QS1
            } else { // PaoAI QS1
                cur += c; // PaoAI QS1
            } // PaoAI QS1
        } // PaoAI QS1
        return v; // PaoAI QS1
    }(); // PaoAI QS1
    static const int passes = getenv("QS1_GDN_DUMP_PASSES") != nullptr ? atoi(getenv("QS1_GDN_DUMP_PASSES")) : 10; // PaoAI QS1
    const bool dumped = std::find(layers.begin(), layers.end(), layer) != layers.end() && pass < passes; // PaoAI QS1
    { // PaoAI QS1
        const std::string idx_path = std::string(dir) + "/index.txt"; // PaoAI QS1
        FILE * fi = fopen(idx_path.c_str(), "a"); // PaoAI QS1
        if (fi != nullptr) { // PaoAI QS1
            const std::string file = dumped ? "gdn-" + std::to_string(call) + ".bin" : std::string("none"); // PaoAI QS1
            fprintf(fi, "call=%lld K=%d n=%lld s0=%p layer=%d pass=%d file=%s\n", (long long) call, K, (long long) n_tokens, // PaoAI QS1
                    (const void *) s0_d, layer, pass, file.c_str()); // PaoAI QS1
            fclose(fi); // PaoAI QS1
        } // PaoAI QS1
    } // PaoAI QS1
    if (!dumped) { // PaoAI QS1
        return; // PaoAI QS1
    } // PaoAI QS1
 // PaoAI QS1
    CUDA_CHECK(cudaStreamSynchronize(stream)); // PaoAI QS1
    std::vector<float> buf; // PaoAI QS1
    auto put = [&](const float * base, int64_t n_t, int64_t n_h, int64_t len, int64_t s_t, int64_t s_h) { // PaoAI QS1
        for (int64_t t = 0; t < n_t; ++t) { // PaoAI QS1
            for (int64_t h = 0; h < n_h; ++h) { // PaoAI QS1
                const size_t off = buf.size(); // PaoAI QS1
                buf.resize(off + (size_t) len); // PaoAI QS1
                CUDA_CHECK(cudaMemcpy(buf.data() + off, base + t * s_t + h * s_h, (size_t) len * sizeof(float), // PaoAI QS1
                                      cudaMemcpyDeviceToHost)); // PaoAI QS1
            } // PaoAI QS1
        } // PaoAI QS1
    }; // PaoAI QS1
    put(q_d, n_tokens, H_k, S_k, sq2, sq1); // PaoAI QS1
    put(k_d, n_tokens, H_k, S_k, sq2, sq1); // PaoAI QS1
    put(v_d, n_tokens, H, S_v, sv2, sv1); // PaoAI QS1
    put(g_d, n_tokens, H, 1, sb2, sb1); // PaoAI QS1
    put(b_d, n_tokens, H, 1, sb2, sb1); // PaoAI QS1
    const int64_t D = S_v * S_v * H; // PaoAI QS1
    put(s0_d, 1, 1, D, 0, 0); // PaoAI QS1
    put(attn_d, 1, 1, S_v * H * n_tokens, 0, 0); // PaoAI QS1
    const int64_t m = std::min<int64_t>(n_tokens, K); // PaoAI QS1
    for (int64_t s = 0; s < m; ++s) { // PaoAI QS1
        put(state_d + s * slot_stride, 1, 1, D, 0, 0); // PaoAI QS1
    } // PaoAI QS1
 // PaoAI QS1
    const std::vector<int32_t> hdr = { 0x44315351, 1, (int32_t) n_tokens, (int32_t) H, (int32_t) H_k, (int32_t) S_v, // PaoAI QS1
        (int32_t) S_k, K, layer, pass, (int32_t) sq1, (int32_t) sq2, (int32_t) sq3, (int32_t) sv1, (int32_t) sv2, // PaoAI QS1
        (int32_t) sv3, (int32_t) sb1, (int32_t) sb2, (int32_t) sb3 }; // PaoAI QS1
    const std::string path = std::string(dir) + "/gdn-" + std::to_string(call) + ".bin"; // PaoAI QS1
    FILE * f = fopen(path.c_str(), "wb"); // PaoAI QS1
    if (f == nullptr) { // PaoAI QS1
        GGML_LOG_ERROR("QS1_GDN_DUMP: cannot write %s\n", path.c_str()); // PaoAI QS1
        return; // PaoAI QS1
    } // PaoAI QS1
    fwrite(hdr.data(), sizeof(int32_t), hdr.size(), f); // PaoAI QS1
    fwrite(buf.data(), sizeof(float), buf.size(), f); // PaoAI QS1
    fclose(f); // PaoAI QS1
} // PaoAI QS1
 // PaoAI QS1
static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache) {
    // q/k-norm fusion: the normalized q/k were never computed; read the raw views and normalize in the chunk kernels
    gdn_qk_norm_ovr qk_ovr  = { nullptr, nullptr, -1.0f, 1.0f };
    {
        std::lock_guard<std::mutex> lk(g_gdn_qk_mtx);
        auto it = g_gdn_qk.find(dst);
        if (it != g_gdn_qk.end()) {
            qk_ovr = it->second;
            g_gdn_qk.erase(it);
        }
    }
    gdn_out_norm_ovr on_ovr = { nullptr, nullptr, nullptr, nullptr, 0.0f, nullptr, nullptr, 0u, nullptr, false, false };
    {
        std::lock_guard<std::mutex> lk(g_gdn_qk_mtx);
        auto it = g_gdn_on.find(dst);
        if (it != g_gdn_on.end()) {
            on_ovr = it->second;
            g_gdn_on.erase(it);
        }
    }
    gdn_conv_ovr cv_ovr = { nullptr, nullptr, nullptr, 0, 0, 0, 0, nullptr, nullptr, 0u, nullptr };
    {
        std::lock_guard<std::mutex> lk(g_gdn_qk_mtx);
        auto it = g_gdn_conv.find(dst);
        if (it != g_gdn_conv.end()) {
            cv_ovr = it->second;
            g_gdn_conv.erase(it);
        }
    }
    ggml_tensor * src_q     = qk_ovr.q ? (ggml_tensor *) qk_ovr.q : dst->src[0];
    ggml_tensor * src_k     = qk_ovr.k ? (ggml_tensor *) qk_ovr.k : dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    const int64_t rq3 = nev3 / neq3;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = nbq1 / sizeof(float);
    const int64_t sq2 = nbq2 / sizeof(float);
    const int64_t sq3 = nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

#if defined(GGML_USE_HIP)
    {
        const int dev = ggml_cuda_get_device();
        const int cc  = ggml_cuda_info().devices[dev].cc;
        const float qk_eps = qk_ovr.q ? qk_ovr.eps : -1.0f;
        const float qk_mul = qk_ovr.q ? qk_ovr.mul : 1.0f;
        const bool eligible = gdn_chunk_eligible_raw(cc, kda, keep_rs, S_v, H, neqk1, n_tokens, n_seqs, sq1, sq2, q_d, k_d);
        if ((qk_ovr.q || on_ovr.z || on_ovr.z16 || cv_ovr.x || cv_ovr.x16) && !eligible) {
            GGML_ABORT("gated_delta_net: conv / q/k / output norms were fused for %s but the chunked path is not taken", dst->name);
        }
        if (eligible) {
            const bool use_x16 = cv_ovr.x16 != nullptr;
            const bool use_lds = paoai_p2_gdn_lds();
            const bool use_p2_on = on_ovr.z16 != nullptr || on_ovr.silu || on_ovr.out16_is_f16;
            const bool z_is_16 = on_ovr.z16 != nullptr;
            const unsigned on_flags = (on_ovr.silu ? 1u : 0u) | (on_ovr.out16_is_f16 ? 2u : 0u);
            auto run = [&](auto CLc) {
                constexpr int CL = decltype(CLc)::value;
                const int nch = (int) ((n_tokens + CL - 1) / CL);
                ggml_cuda_pool_alloc<_Float16> Tb(ctx.pool(), (size_t) H * nch * CL * CL);
                ggml_cuda_pool_alloc<_Float16> Pb(ctx.pool(), (size_t) H * nch * CL * CL);
                ggml_cuda_pool_alloc<float2>   Gb(ctx.pool(), (size_t) H * nch * CL);
                ggml_cuda_pool_alloc<_Float16> Qh(ctx.pool(), (size_t) neqk1 * n_tokens * 128);
                ggml_cuda_pool_alloc<_Float16> Kh(ctx.pool(), (size_t) neqk1 * n_tokens * 128);
                ggml_cuda_pool_alloc<_Float16> Vh(ctx.pool(), (size_t) H * n_tokens * 128);
                if (use_x16) {
                    gdnc_in_c16 in16 = { cv_ovr.x16, cv_ovr.st, cv_ovr.cw, sq1, sv1, cv_ovr.C,
                                         cv_ovr.qc, cv_ovr.kc, cv_ovr.vc, cv_ovr.xflag, cv_ovr.xbit };
                    gdn_chunk_prep_c16_kernel<CL><<<dim3(neqk1, nch), 256, 0, stream>>>(in16, g_d, b_d,
                        Tb.get(), Pb.get(), Gb.get(), Qh.get(), Kh.get(), Vh.get(), (int) H, (int) neqk1, (int) n_tokens, nch,
                        sb1, sb2, scale, qk_eps, qk_mul);
                } else {
                    gdnc_in in = { q_d, k_d, v_d, sq1, sq2, sv1, sv2, cv_ovr.x, cv_ovr.st, cv_ovr.cw, cv_ovr.C,
                                   cv_ovr.qc, cv_ovr.kc, cv_ovr.vc };
                    gdn_chunk_prep_kernel<CL><<<dim3(neqk1, nch), 256, 0, stream>>>(in, g_d, b_d,
                        Tb.get(), Pb.get(), Gb.get(), Qh.get(), Kh.get(), Vh.get(), (int) H, (int) neqk1, (int) n_tokens, nch,
                        sb1, sb2, scale, qk_eps, qk_mul);
                }
#ifdef GGML_PAO_NPU
                if (on_ovr.z_wait_bytes > 0 && on_ovr.z != nullptr) {
                    const void * p[2] = { (const void *) on_ovr.z, (const void *) on_ovr.out };
                    const size_t b[2] = { on_ovr.z_wait_bytes, on_ovr.out ? on_ovr.z_wait_bytes : 0 };
                    pao_npu_before_core(p, b, on_ovr.out ? 2 : 1);
                }
#endif
                const void * on_z_raw = z_is_16 ? (const void *) on_ovr.z16 : (const void *) on_ovr.z;
                auto launch_scan_p2 = [&](auto LdsC, auto OnC, auto Z16C) {
                    gdn_chunk_scan_p2_kernel<CL, decltype(LdsC)::value, decltype(OnC)::value, decltype(Z16C)::value>
                        <<<dim3(H), 256, 0, stream>>>(
                            Qh.get(), Kh.get(), Vh.get(), s_d, dst_d, state_d,
                            Tb.get(), Pb.get(), Gb.get(), (int) H, (int) neqk1, (int) n_tokens, nch, scale,
                            on_ovr.w, on_z_raw, on_ovr.out, on_ovr.out16, on_ovr.eps,
                            on_ovr.zflag, on_ovr.zbit, on_flags);
                };
                if (!use_lds && !use_p2_on) {
                    gdn_chunk_scan_kernel<CL><<<dim3(H), 256, 0, stream>>>(
                        Qh.get(), Kh.get(), Vh.get(), s_d, dst_d, state_d,
                        Tb.get(), Pb.get(), Gb.get(), (int) H, (int) neqk1, (int) n_tokens, nch, scale,
                        on_ovr.w, on_ovr.z, on_ovr.out, on_ovr.out16, on_ovr.eps);
                } else if (!use_p2_on) {
                    launch_scan_p2(std::true_type{}, std::false_type{}, std::false_type{});
                } else if (use_lds) {
                    if (z_is_16) launch_scan_p2(std::true_type{}, std::true_type{}, std::true_type{});
                    else         launch_scan_p2(std::true_type{}, std::true_type{}, std::false_type{});
                } else {
                    if (z_is_16) launch_scan_p2(std::false_type{}, std::true_type{}, std::true_type{});
                    else         launch_scan_p2(std::false_type{}, std::true_type{}, std::false_type{});
                }
                CUDA_CHECK(cudaGetLastError());
            };
            run(std::integral_constant<int, 32>{});
#ifdef GGML_PAO_NPU
            if (cv_ovr.xdefer_d) pao_npu_defer_done(cv_ovr.xdefer_d);
            if (on_ovr.zdefer_d) pao_npu_defer_done(on_ovr.zdefer_d);
#endif
            return;
        }
    }
#endif
    if (kda) {
        if (keep_rs) {
            launch_gated_delta_net<true, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream);
        } else {
            launch_gated_delta_net<true, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream);
        }
    } else {
        if (keep_rs) {
            launch_gated_delta_net<false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream);
        } else {
            launch_gated_delta_net<false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream);
        }
    }
    // QS1 (spec QS-S3 E6): dump hook of the keep calls (off unless QS1_GDN_DUMP is set) // PaoAI QS1
    if (keep_rs) { // PaoAI QS1
        qs1_gdn_dump_call(ctx, q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, state_slot_stride, S_v, H, neqk1, // PaoAI QS1
            n_tokens, nek0, K, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3); // PaoAI QS1
    } // PaoAI QS1
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}
// QS1 replay ops, host side (spec QS-S3 E4/E5). rp with n < 16: one replay kernel (replay, n words with outputs, committed // PaoAI QS1
// state after n - m words, bank row). rp with n >= 16: the cm kernel into a pool buffer, today's tiled keep kernel with // PaoAI QS1
// K = P + 1 from it into a pool buffer, a D2D copy of slot P to the committed destination, and the bank copy kernel. // PaoAI QS1
// The result tail is the committed state and the new bank row; in the unfused graph the set_rows op writes the bank. // PaoAI QS1
// the same num_warps rule as launch_gated_delta_net (S_v 128, !KDA): 32 on RDNA3.5 for H 32, 48, 64 // PaoAI QS1
static int ggml_cuda_qs1_num_warps(int cc, int64_t H) { // PaoAI QS1
    return GGML_CUDA_CC_IS_RDNA3_5(cc) && (H == 32 || H == 48 || H == 64) ? 32 : // PaoAI QS1
        (GGML_CUDA_CC_IS_RDNA3_5(cc) ? 16 : gated_delta_net_num_warps(cc)); // PaoAI QS1
} // PaoAI QS1
 // PaoAI QS1
static void ggml_cuda_qs1_launch_cm(const float * s0_d, const float * bank_d, const int32_t * ctrl_d, float * out_d, // PaoAI QS1
                                    int64_t H, int64_t H_k, int64_t S_k, int P, int form, cudaStream_t stream) { // PaoAI QS1
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc; // PaoAI QS1
    const int nw = ggml_cuda_qs1_num_warps(cc, H); // PaoAI QS1
    const dim3 grid(H, 1, 128 / nw); // PaoAI QS1
    const dim3 block(32, nw, 1); // PaoAI QS1
    const uint3 magic = init_fastdiv_values(H_k); // PaoAI QS1
    if (form == 1) { // PaoAI QS1
        gated_delta_net_cm_cuda<128, true><<<grid, block, 0, stream>>>(s0_d, bank_d, ctrl_d, out_d, H, H_k, S_k, magic, P); // PaoAI QS1
    } else { // PaoAI QS1
        gated_delta_net_cm_cuda<128, false><<<grid, block, 0, stream>>>(s0_d, bank_d, ctrl_d, out_d, H, H_k, S_k, magic, P); // PaoAI QS1
    } // PaoAI QS1
    CUDA_CHECK(cudaGetLastError()); // PaoAI QS1
} // PaoAI QS1
 // PaoAI QS1
// unfused (commit_dst and bank_dst null): the committed state and the bank row are the result tails (the graph's cpy and // PaoAI QS1
// set_rows nodes copy them); fused: the committed state goes to commit_dst and the bank row to row 1 - ctrl[1] of bank_dst // PaoAI QS1
static void ggml_cuda_op_gated_delta_net_rp_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst, float * commit_dst, // PaoAI QS1
                                                 float * bank_dst) { // PaoAI QS1
    const ggml_tensor * src_q    = dst->src[0]; // PaoAI QS1
    const ggml_tensor * src_k    = dst->src[1]; // PaoAI QS1
    const ggml_tensor * src_v    = dst->src[2]; // PaoAI QS1
    const ggml_tensor * src_g    = dst->src[3]; // PaoAI QS1
    const ggml_tensor * src_beta = dst->src[4]; // PaoAI QS1
    const ggml_tensor * src_s0   = dst->src[5]; // PaoAI QS1
    const ggml_tensor * src_bank = dst->src[6]; // PaoAI QS1
    const ggml_tensor * src_ctrl = dst->src[7]; // PaoAI QS1
 // PaoAI QS1
    const int64_t S_v  = src_v->ne[0]; // PaoAI QS1
    const int64_t H    = src_v->ne[1]; // PaoAI QS1
    const int64_t n    = src_v->ne[2]; // PaoAI QS1
    const int64_t H_k  = src_k->ne[1]; // PaoAI QS1
    const int64_t S_k  = src_k->ne[0]; // PaoAI QS1
    const int     P    = ggml_get_op_params_i32(dst, 0); // PaoAI QS1
    const int     form = ggml_get_op_params_i32(dst, 1); // PaoAI QS1
    GGML_ASSERT(S_v == 128 && S_k == 128 && H % H_k == 0 && src_v->ne[3] == 1); // PaoAI QS1
    GGML_ASSERT(form == 0 || form == 1); // PaoAI QS1
 // PaoAI QS1
    const int64_t A = S_v * H * n; // PaoAI QS1
    const int64_t D = S_v * S_v * H; // PaoAI QS1
    float * attn_d   = (float *) dst->data; // PaoAI QS1
    float * commit_d = commit_dst != nullptr ? commit_dst : attn_d + A; // PaoAI QS1
    float * bank_out = bank_dst   != nullptr ? bank_dst   : commit_d + D; // PaoAI QS1
    const int bank_flip = bank_dst != nullptr ? 1 : 0; // PaoAI QS1
 // PaoAI QS1
    const float   * q_d    = (const float *) src_q->data; // PaoAI QS1
    const float   * k_d    = (const float *) src_k->data; // PaoAI QS1
    const float   * v_d    = (const float *) src_v->data; // PaoAI QS1
    const float   * g_d    = (const float *) src_g->data; // PaoAI QS1
    const float   * b_d    = (const float *) src_beta->data; // PaoAI QS1
    const float   * s0_d   = (const float *) src_s0->data; // PaoAI QS1
    const float   * bank_in = (const float *) src_bank->data; // PaoAI QS1
    const int32_t * ctrl_d = (const int32_t *) src_ctrl->data; // PaoAI QS1
 // PaoAI QS1
    const int64_t sq1 = src_q->nb[1] / sizeof(float); // PaoAI QS1
    const int64_t sq2 = src_q->nb[2] / sizeof(float); // PaoAI QS1
    const int64_t sq3 = src_q->nb[3] / sizeof(float); // PaoAI QS1
    const int64_t sv1 = src_v->nb[1] / sizeof(float); // PaoAI QS1
    const int64_t sv2 = src_v->nb[2] / sizeof(float); // PaoAI QS1
    const int64_t sv3 = src_v->nb[3] / sizeof(float); // PaoAI QS1
    const int64_t sb1 = src_beta->nb[1] / sizeof(float); // PaoAI QS1
    const int64_t sb2 = src_beta->nb[2] / sizeof(float); // PaoAI QS1
    const int64_t sb3 = src_beta->nb[3] / sizeof(float); // PaoAI QS1
    const float scale = 1.0f / sqrtf((float) S_v); // PaoAI QS1
    cudaStream_t stream = ctx.stream(); // PaoAI QS1
 // PaoAI QS1
    if (n < 16) { // PaoAI QS1
        const int nw = ggml_cuda_qs1_num_warps(ggml_cuda_info().devices[ggml_cuda_get_device()].cc, H); // PaoAI QS1
        const dim3 grid(H, 1, S_v / nw); // PaoAI QS1
        const dim3 block(32, nw, 1); // PaoAI QS1
        const uint3 magic = init_fastdiv_values(H_k); // PaoAI QS1
        if (form == 1) { // PaoAI QS1
            gated_delta_net_rp_cuda<128, true><<<grid, block, 0, stream>>>(q_d, k_d, v_d, g_d, b_d, s0_d, bank_in, ctrl_d, // PaoAI QS1
                attn_d, commit_d, bank_out, H, H_k, n, S_k, sq1, sq2, sv1, sv2, sb1, sb2, magic, scale, P, bank_flip); // PaoAI QS1
        } else { // PaoAI QS1
            gated_delta_net_rp_cuda<128, false><<<grid, block, 0, stream>>>(q_d, k_d, v_d, g_d, b_d, s0_d, bank_in, ctrl_d, // PaoAI QS1
                attn_d, commit_d, bank_out, H, H_k, n, S_k, sq1, sq2, sv1, sv2, sb1, sb2, magic, scale, P, bank_flip); // PaoAI QS1
        } // PaoAI QS1
        CUDA_CHECK(cudaGetLastError()); // PaoAI QS1
        return; // PaoAI QS1
    } // PaoAI QS1
 // PaoAI QS1
    ggml_cuda_pool_alloc<float> replayed(ctx.pool(), (size_t) D); // PaoAI QS1
    ggml_cuda_qs1_launch_cm(s0_d, bank_in, ctrl_d, replayed.get(), H, H_k, S_k, P, form, stream); // PaoAI QS1
 // PaoAI QS1
    ggml_cuda_pool_alloc<float> slots(ctx.pool(), (size_t) (P + 1) * (size_t) D); // PaoAI QS1
    launch_gated_delta_net<false, true>(q_d, k_d, v_d, g_d, b_d, replayed.get(), attn_d, slots.get(), // PaoAI QS1
        S_v, H, n, 1, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, H_k, 1, scale, D, P + 1, stream); // PaoAI QS1
 // PaoAI QS1
    CUDA_CHECK(cudaMemcpyAsync(commit_d, slots.get() + (size_t) P * (size_t) D, (size_t) D * sizeof(float), // PaoAI QS1
        cudaMemcpyDeviceToDevice, stream)); // PaoAI QS1
 // PaoAI QS1
    const int64_t total = (int64_t) P * (S_k * H_k + S_v * H + 2 * H); // PaoAI QS1
    gdn_qs1_bank_copy_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, stream>>>(k_d, v_d, g_d, b_d, bank_out, n, P, // PaoAI QS1
        H, H_k, S_k, S_v, sq1, sq2, sv1, sv2, sb1, sb2, ctrl_d, bank_flip); // PaoAI QS1
    CUDA_CHECK(cudaGetLastError()); // PaoAI QS1
} // PaoAI QS1
 // PaoAI QS1
void ggml_cuda_op_gated_delta_net_rp(ggml_backend_cuda_context & ctx, ggml_tensor * dst) { // PaoAI QS1
    ggml_cuda_op_gated_delta_net_rp_impl(ctx, dst, nullptr, nullptr); // PaoAI QS1
} // PaoAI QS1
 // PaoAI QS1
void ggml_cuda_op_gated_delta_net_rp_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_qs1_rp_fused fused) { // PaoAI QS1
    ggml_cuda_op_gated_delta_net_rp_impl(ctx, dst, fused.commit, fused.bank); // PaoAI QS1
} // PaoAI QS1
 // PaoAI QS1
void ggml_cuda_op_gated_delta_net_cm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) { // PaoAI QS1
    const ggml_tensor * src_s0   = dst->src[0]; // PaoAI QS1
    const ggml_tensor * src_bank = dst->src[1]; // PaoAI QS1
    const ggml_tensor * src_ctrl = dst->src[2]; // PaoAI QS1
 // PaoAI QS1
    const int P    = ggml_get_op_params_i32(dst, 0); // PaoAI QS1
    const int form = ggml_get_op_params_i32(dst, 1); // PaoAI QS1
    const int H_k = ggml_get_op_params_i32(dst, 2); // PaoAI QS1
    const int S_k = ggml_get_op_params_i32(dst, 3); // PaoAI QS1
    const int64_t S_v = src_s0->ne[0]; // PaoAI QS1
    const int64_t H   = src_s0->ne[2]; // PaoAI QS1
    GGML_ASSERT(S_v == 128 && S_k == 128 && H % H_k == 0); // PaoAI QS1
    GGML_ASSERT(form == 0 || form == 1); // PaoAI QS1
 // PaoAI QS1
    ggml_cuda_qs1_launch_cm((const float *) src_s0->data, (const float *) src_bank->data, (const int32_t *) src_ctrl->data, // PaoAI QS1
        (float *) dst->data, H, H_k, S_k, P, form, ctx.stream()); // PaoAI QS1
} // PaoAI QS1
 // PaoAI QS1

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}

// ---------------------------------------------------------------------------------------------
// Fused Qwen3.5/3.6 Gated DeltaNet decode step (n_tokens == 1, n_seqs == 1, S == 128): one block per value
// head computes the causal conv + SiLU of its q/k/v channels (writing the shifted conv state back into the
// cache), the q/k L2 norms, the gate (softplus) and beta (sigmoid), the recurrence with the new state written
// straight into the cache, and the gated RMS norm of the attention output. This replaces 14 graph nodes
// (11 kernels plus their ~2 us launch gaps on gfx1151) that together take ~50 us per layer in decode.
//
// Every op is spelled with the same operation order and FMA contraction as the kernels it replaces
// (ssm_conv_f32, l2_norm_dual_f32_s128, unary/binary elementwise, gated_delta_net_cuda, rms_norm_f32<128>),
// so the outputs are bit-identical to the unfused graph.

static __device__ __forceinline__ float gdn_decode_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float gdn_decode_softplus(float x) {
    return (x > 20.0f) ? x : logf(1.0f + expf(x));
}

template <int S, int D_CONV>
__global__ void __launch_bounds__(32 * 32, 1)
gdn_decode_fused_cuda(const ggml_cuda_gdn_decode_args args) {
    constexpr int warp_size     = 32;
    constexpr int nwarps        = 32;
    constexpr int rows_per_lane = S / warp_size;
    constexpr int cols_per_warp = S / nwarps;
    static_assert(S == warp_size * rows_per_lane && S == nwarps * cols_per_warp);

    __shared__ float q_c[S];
    __shared__ float k_c[S];
    __shared__ float v_c[S];
    __shared__ float q_n[S];
    __shared__ float k_n[S];
    __shared__ float attn[S];
    __shared__ float red[4];

    const int h      = blockIdx.x;                 // value head
    const int lane   = threadIdx.x;
    const int warp   = threadIdx.y;
    const int thread = warp * warp_size + lane;
    const int hk     = h % args.H_k;               // key/query head (fastmodulo(h_idx, neqk1) in gated_delta_net_cuda)

    // 1. causal conv + SiLU for this head's q, k and v channels; shift the conv state (CPY conv_state_last)
    if (thread < 3 * S) {
        const int part = thread / S;               // 0: q, 1: k, 2: v
        const int i    = thread % S;
        const int c    = part == 0 ? hk * S : part == 1 ? args.H_k * S + hk * S : 2 * args.H_k * S + h * S;
        const int ch   = c + i;

        float x[D_CONV];
        float w[D_CONV];
#pragma unroll
        for (int j = 0; j < D_CONV - 1; j++) {
            x[j] = args.conv_state_in[ch * (D_CONV - 1) + j];
        }
        x[D_CONV - 1] = args.qkv[ch * args.qkv_stride];
#pragma unroll
        for (int j = 0; j < D_CONV; j++) {
            w[j] = args.conv_w[ch * D_CONV + j];
        }

        // ssm_conv_f32: fma chain from 0, then the (zero) bias add, then SiLU
        float sumf = fmaf(x[0], w[0], 0.0f);
#pragma unroll
        for (int j = 1; j < D_CONV; j++) {
            sumf = fmaf(x[j], w[j], sumf);
        }
        sumf += args.conv_bias;
        const float y = ggml_cuda_op_silu_single(sumf);

        if (part == 0) {
            q_c[i] = y;
        } else if (part == 1) {
            k_c[i] = y;
        } else {
            v_c[i] = y;
        }

        // q/k channels are shared by H_v/H_k value heads: the first one writes the conv state
        if (part == 2 || h == hk) {
#pragma unroll
            for (int j = 0; j < D_CONV - 1; j++) {
                args.conv_state_out[ch * (D_CONV - 1) + j] = x[j + 1];
            }
        }
    }
    __syncthreads();

    // 2. l2_norm_dual_f32_s128 for q (warp 0) and k (warp 1)
    if (warp < 2) {
        const float * x = warp == 0 ? q_c : k_c;
        float *       y = warp == 0 ? q_n : k_n;
        float tmp = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const float xi = x[r * warp_size + lane];
            tmp = fmaf(xi, xi, tmp);
        }
        tmp = gdn_warp_reduce_sum<warp_size>(tmp);
        const float scale = rsqrtf(fmaxf(tmp, args.eps_l2 * args.eps_l2));
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            y[r * warp_size + lane] = scale * x[r * warp_size + lane];
        }
    }

    // gate = softplus(alpha + dt_bias) * A, beta = sigmoid(beta): scalar per head, computed by every thread
    const float alpha_biased = args.alpha[h] + args.dt_bias[h];
    const float gate         = gdn_decode_softplus(alpha_biased) * args.ssm_a[h];
    const float beta_val     = gdn_decode_sigmoid(args.beta[h]);
    const float g_val        = expf(gate);
    __syncthreads();

    // 3. recurrence (gated_delta_net_cuda), cols_per_warp state columns per warp
    {
        const float * state_in  = args.state_cache + (int64_t) args.state_ids[0] * args.state_row_stride + (int64_t) h * S * S;
        float *       state_out = args.state_out + (int64_t) h * S * S;
        const int     colw      = warp * cols_per_warp;

        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            k_reg[r] = k_n[r * warp_size + lane];
            q_reg[r] = q_n[r * warp_size + lane];
        }

        float s_shard[cols_per_warp][rows_per_lane];
#pragma unroll
        for (int c = 0; c < cols_per_warp; c++) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[c][r] = state_in[(colw + c) * S + r * warp_size + lane];
            }
        }

        // same explicit contractions as gated_delta_net_tiled_cuda (bit-identical to gated_delta_net_cuda)
        float attn_col[cols_per_warp];
#pragma unroll
        for (int c = 0; c < cols_per_warp; c++) {
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard = fmaf(s_shard[c][r], k_reg[r], kv_shard);
            }
            const float kv_col = gdn_warp_reduce_sum<warp_size>(kv_shard);

            const float delta_col = fmaf(-g_val, kv_col, v_c[colw + c]) * beta_val;

            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[c][r] = fmaf(g_val, s_shard[c][r], k_reg[r] * delta_col);
                attn_partial  = fmaf(s_shard[c][r], q_reg[r], attn_partial);
            }
            attn_col[c] = gdn_warp_reduce_sum<warp_size>(attn_partial);
        }

        if (lane < cols_per_warp) {
            float a = attn_col[0];
#pragma unroll
            for (int c = 1; c < cols_per_warp; c++) {
                a = lane == c ? attn_col[c] : a;
            }
            attn[colw + lane] = a * args.scale;
        }

#pragma unroll
        for (int c = 0; c < cols_per_warp; c++) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                state_out[(colw + c) * S + r * warp_size + lane] = s_shard[c][r];
            }
        }
    }
    __syncthreads();

    // 4. pre-norm attention output to the scratch buffer (the gated rms norm runs as a second kernel: its
    //    destination may alias inputs of this kernel that other blocks are still reading)
    if (thread < S) {
        args.attn_out[(int64_t) h * S + thread] = attn[thread];
    }
}

// rms_norm_f32<128, true>: per-warp partial sums, then the second-level butterfly of block_reduce over
// lanes 0..3 (which reduces to (s0 + s2) + (s1 + s3)), times the norm weight
template <int S>
__global__ void __launch_bounds__(S, 1)
gdn_decode_norm_cuda(const float * attn, const float * norm_w, float * out, const float eps) {
    constexpr int warp_size = 32;
    static_assert(S == 4 * warp_size);
    __shared__ float red[4];

    const int h    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid / warp_size;
    const int lane = tid % warp_size;

    const float xi   = attn[(int64_t) h * S + tid];
    const float part = gdn_warp_reduce_sum<warp_size>(fmaf(xi, xi, 0.0f));
    if (lane == 0) {
        red[warp] = part;
    }
    __syncthreads();
    const float tmp   = (red[0] + red[2]) + (red[1] + red[3]);
    const float mean  = tmp / (float) S;
    const float scale = rsqrtf(mean + eps);
    out[(int64_t) h * S + tid] = scale * xi * norm_w[tid];
}

void ggml_cuda_op_gdn_decode_fused_prenorm(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_decode_args & args_in, float * attn_scratch) {
    GGML_ASSERT(args_in.S == 128 && args_in.d_conv == 4);
    ggml_cuda_gdn_decode_args args = args_in;
    args.attn_out = attn_scratch;

    const dim3 grid(args.H_v, 1, 1);
    const dim3 block(32, 32, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid, block, 0, ctx.stream());
    ggml_cuda_kernel_launch(gdn_decode_fused_cuda<128, 4>, launch_params, args);
}

void ggml_cuda_op_gdn_decode_fused(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_decode_args & args_in) {
    GGML_ASSERT(args_in.S == 128 && args_in.d_conv == 4);
    ggml_cuda_pool_alloc<float> attn(ctx.pool(), args_in.S * args_in.H_v);
    ggml_cuda_gdn_decode_args args = args_in;
    args.attn_out = attn.get();
    ggml_cuda_op_gdn_decode_fused_prenorm(ctx, args, attn.get());

    const dim3 grid(args.H_v, 1, 1);
    const dim3 norm_block(128, 1, 1);
    const ggml_cuda_kernel_launch_params norm_params = ggml_cuda_kernel_launch_params(grid, norm_block, 0, ctx.stream());
    ggml_cuda_kernel_launch(gdn_decode_norm_cuda<128>, norm_params, attn.get(), args.norm_w, args.out, args.eps_rms);
}

// ---------------------------------------------------------------------------------------------
// Phase TG-2 (TG2-L1/L2): Fused Qwen3.5 GDN speculative verify step (n_tokens = 2..16, n_seqs = 1, S == 128).
// Bit-identical to the unfused sequence:
//   concat(conv_state, qkv^T) -> K x conv cpy -> get_rows(state) -> ssm_conv -> silu ->
//   q/k rms_norm+scale (or l2_norm) -> gate/beta -> gdn_rp (or gdn+cpy) -> rms_norm -> mul(w) -> [silu(z)*mul].

template <bool NT_STORE>
static __device__ __forceinline__ void gdn_verify_store_float(float * dst, float val) {
    if constexpr (NT_STORE) {
#if defined(__clang__)
        __builtin_nontemporal_store(val, dst);
#else
        *dst = val;
#endif
    } else {
        *dst = val;
    }
}

template <int S, int D_CONV, bool EXPLICIT_FMA, bool IS_RP, bool NT_STORE>
__global__ void __launch_bounds__(32 * 32, 1)
gdn_verify_fused_cuda(const ggml_cuda_gdn_verify_args args, float * __restrict__ attn_out_scratch) {
    constexpr int warp_size     = 32;
    constexpr int nwarps        = 32;
    constexpr int rows_per_lane = S / warp_size; // 4
    constexpr int cols_per_warp = S / nwarps;    // 4
    static_assert(S == 128 && D_CONV == 4);

    __shared__ float q_c[S];
    __shared__ float k_c[S];
    __shared__ float v_c[S];
    __shared__ float q_n[S];
    __shared__ float k_n[S];
    __shared__ float attn[S];
    __shared__ float red_q[4];
    __shared__ float red_k[4];

    const int h      = blockIdx.x;
    const int lane   = threadIdx.x;
    const int warp   = threadIdx.y;
    const int thread = warp * warp_size + lane;
    const int hk     = h % (int) args.H_k;
    const int n_tok  = (int) args.n_tokens;

    // 1. Load recurrent state s0 [S, S] directly from state_cache (zero intermediate copy)
    const int     colw     = warp * cols_per_warp;
    const float * state_in = args.state_cache + (int64_t) args.state_ids[0] * args.state_row_stride + (int64_t) h * S * S;
    float s_shard[cols_per_warp][rows_per_lane];
#pragma unroll
    for (int c = 0; c < cols_per_warp; c++) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            s_shard[c][r] = state_in[(colw + c) * S + r * warp_size + lane];
        }
    }

    // 2. If RP replay: load ctrl and replay pending bank words; write commit_out if commit_at == 0
    const int64_t w_bank = args.S * args.H_k + args.S * args.H_v + 2 * args.H_v;
    int rp_p = 0;
    int rp_m = 0;
    int rp_commit_at = n_tok;
    if constexpr (IS_RP) {
        int n_acc = args.rp_ctrl[0];
        n_acc = n_acc < 0 ? 0 : (n_acc > args.rp_P ? args.rp_P : n_acc);
        rp_p = args.rp_ctrl[1];
        rp_p = rp_p < 0 ? 0 : (rp_p > 1 ? 1 : rp_p);
        rp_m = n_tok < args.rp_P ? n_tok : args.rp_P;
        rp_commit_at = n_tok - rp_m;

        const float * bank_row = args.rp_bank_in + (int64_t) rp_p * args.rp_P * w_bank;
        for (int iw = 0; iw < n_acc; iw++) {
            const float * wd  = bank_row + (int64_t) iw * w_bank;
            const float * k_w = wd + (int64_t) hk * S;
            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = k_w[r * warp_size + lane];
            }
            const float g_val    = expf(wd[args.S * args.H_k + args.S * args.H_v + h]);
            const float beta_val = wd[args.S * args.H_k + args.S * args.H_v + args.H_v + h];
#pragma unroll
            for (int c = 0; c < cols_per_warp; c++) {
                if (args.rp_form == 1) {
                    gdn_qs1_update<true, rows_per_lane>(
                        s_shard[c], k_reg, wd[args.S * args.H_k + h * S + colw + c], g_val, beta_val);
                } else {
                    gdn_qs1_update<false, rows_per_lane>(
                        s_shard[c], k_reg, wd[args.S * args.H_k + h * S + colw + c], g_val, beta_val);
                }
            }
        }
        if (rp_commit_at == 0) {
            float * co = args.rp_commit_out + (int64_t) h * S * S;
#pragma unroll
            for (int c = 0; c < cols_per_warp; c++) {
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    gdn_verify_store_float<NT_STORE>(&co[(colw + c) * S + r * warp_size + lane], s_shard[c][r]);
                }
            }
        }
    }

    // 3. Load conv history (3 frames) + all n_tok new qkv frames into registers for threads < 3 * S (384),
    //    and write all K conv snapshots in one pass (safe: conv_state_in never aliases conv_snap_ptrs).
    int   conv_part = 0;
    int   conv_ch   = 0;
    float conv_w_reg[D_CONV];
    float x_hist[(D_CONV - 1) + 16];
    if (thread < 3 * S) {
        conv_part     = thread / S; // 0:q, 1:k, 2:v
        const int i   = thread % S;
        const int base = conv_part == 0 ? hk * S : conv_part == 1 ? (int) args.H_k * S + hk * S : 2 * (int) args.H_k * S + h * S;
        conv_ch       = base + i;
#pragma unroll
        for (int j = 0; j < D_CONV - 1; j++) {
            x_hist[j] = args.conv_state_in[conv_ch * (D_CONV - 1) + j];
        }
        for (int t = 0; t < n_tok; t++) {
            x_hist[(D_CONV - 1) + t] = args.qkv[t * args.qkv_stride_tok + conv_ch];
        }
#pragma unroll
        for (int j = 0; j < D_CONV; j++) {
            conv_w_reg[j] = args.conv_w[conv_ch * D_CONV + j];
        }
        if (conv_part == 2 || h == hk) {
            for (int ks = 0; ks < args.n_conv_snaps; ks++) {
                const int s0 = args.conv_snap_s_idx[ks];
                float * dst_s = args.conv_snap_ptrs[ks] + (int64_t) conv_ch * (D_CONV - 1);
#pragma unroll
                for (int j = 0; j < D_CONV - 1; j++) {
                    dst_s[j] = x_hist[s0 + j];
                }
            }
        }
    }

    // 4. Loop across tokens t = 0..n_tok - 1
    const int plain_written = (!IS_RP && args.plain_K > 0) ? (n_tok < args.plain_K ? n_tok : args.plain_K) : 0;

    for (int t = 0; t < n_tok; t++) {
        // 4a. Conv + SiLU + partial L2/RMS norm square sum
        float qk_xi = 0.0f;
        if (thread < 3 * S) {
            float sumf = fmaf(x_hist[t], conv_w_reg[0], 0.0f);
#pragma unroll
            for (int j = 1; j < D_CONV; j++) {
                sumf = fmaf(x_hist[t + j], conv_w_reg[j], sumf);
            }
            sumf += args.conv_bias;
            const float y = ggml_cuda_op_silu_single(sumf);
            if (conv_part == 0) {
                q_c[thread] = y;
                qk_xi = y;
            } else if (conv_part == 1) {
                k_c[thread - S] = y;
                qk_xi = y;
            } else {
                v_c[thread - 2 * S] = y;
            }
        }
        if (warp < 8) {
            float sq = gdn_warp_reduce_sum<warp_size>(fmaf(qk_xi, qk_xi, 0.0f));
            if (lane == 0) {
                if (warp < 4) red_q[warp]     = sq;
                else          red_k[warp - 4] = sq;
            }
        }
        __syncthreads();

        // 4b. Finalize exact build_gdn_l2_norm on q_c & k_c + compute gate & beta for token t
        if (warp < 8) {
            const float * red = (warp < 4) ? red_q : red_k;
            const float s = (red[0] + red[2]) + (red[1] + red[3]);
            const float ns = args.use_rms_mean
                ? rsqrtf(s / (float) S + args.eps_qk)
                : rsqrtf(fmaxf(s, args.eps_qk * args.eps_qk));
            const float out_v = (warp < 4)
                ? (args.use_rms_mean ? args.qk_scale * (ns * qk_xi) : ns * qk_xi)
                : (args.use_rms_mean ? args.qk_scale * (ns * qk_xi) : ns * qk_xi);
            if (warp < 4) q_n[thread]     = out_v;
            else          k_n[thread - S] = out_v;
        }
        const float alpha_biased = args.alpha[(int64_t) t * args.alpha_stride_t + h] + args.dt_bias[h];
        const float gate         = gdn_decode_softplus(alpha_biased) * args.ssm_a[h];
        const float beta_val     = gdn_decode_sigmoid(args.beta[(int64_t) t * args.beta_stride_t + h]);
        const float g_val        = expf(gate);
        __syncthreads();

        // 4c. Exact recurrence update + attn output
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            k_reg[r] = k_n[r * warp_size + lane];
            q_reg[r] = q_n[r * warp_size + lane];
        }
        float attn_col[cols_per_warp];
#pragma unroll
        for (int c = 0; c < cols_per_warp; c++) {
            gdn_qs1_update<EXPLICIT_FMA, rows_per_lane>(s_shard[c], k_reg, v_c[colw + c], g_val, beta_val);
            attn_col[c] = gdn_qs1_attn<EXPLICIT_FMA, rows_per_lane>(s_shard[c], q_reg);
        }
        if (lane < cols_per_warp) {
            float a = attn_col[0];
#pragma unroll
            for (int c = 1; c < cols_per_warp; c++) {
                a = lane == c ? attn_col[c] : a;
            }
            attn[colw + lane] = a * args.scale;
        }

        // 4d. Store state snapshots / RP commit + bank words
        if constexpr (IS_RP) {
            if (t + 1 == rp_commit_at) {
                float * co = args.rp_commit_out + (int64_t) h * S * S;
#pragma unroll
                for (int c = 0; c < cols_per_warp; c++) {
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        gdn_verify_store_float<NT_STORE>(&co[(colw + c) * S + r * warp_size + lane], s_shard[c][r]);
                    }
                }
            }
            if (t >= n_tok - rp_m) {
                const int pos = t - (n_tok - rp_m);
                float * wo = args.rp_bank_out + (args.rp_bank_flip ? (int64_t) (1 - rp_p) * args.rp_P * w_bank : 0) + (int64_t) pos * w_bank;
                if (thread < S && h < (int) args.H_k) {
                    wo[(int64_t) h * S + thread] = k_n[thread];
                }
                if (thread >= 2 * S && thread < 3 * S) {
                    const int i = thread - 2 * S;
                    wo[args.S * args.H_k + (int64_t) h * S + i] = v_c[i];
                }
                if (thread == 0) {
                    wo[args.S * args.H_k + args.S * args.H_v + h]              = gate;
                    wo[args.S * args.H_k + args.S * args.H_v + args.H_v + h] = beta_val;
                }
            }
        } else {
            const int slot = n_tok - 1 - t;
            if (slot < plain_written) {
                float * so = args.plain_state_out + (int64_t) slot * args.plain_slot_stride + (int64_t) h * S * S;
#pragma unroll
                for (int c = 0; c < cols_per_warp; c++) {
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        gdn_verify_store_float<NT_STORE>(&so[(colw + c) * S + r * warp_size + lane], s_shard[c][r]);
                    }
                }
            }
        }

        __syncthreads();
        if (thread < S) {
            attn_out_scratch[((int64_t) t * args.H_v + h) * S + thread] = attn[thread];
        }
    }

    // 5. Zero trailing unused bank positions (pos = rp_m .. rp_P - 1) if RP
    if constexpr (IS_RP) {
        for (int pos = rp_m; pos < args.rp_P; pos++) {
            float * wo = args.rp_bank_out + (args.rp_bank_flip ? (int64_t) (1 - rp_p) * args.rp_P * w_bank : 0) + (int64_t) pos * w_bank;
            if (thread < S && h < (int) args.H_k) {
                wo[(int64_t) h * S + thread] = 0.0f;
            }
            if (thread >= 2 * S && thread < 3 * S) {
                const int i = thread - 2 * S;
                wo[args.S * args.H_k + (int64_t) h * S + i] = 0.0f;
            }
            if (thread == 0) {
                wo[args.S * args.H_k + args.S * args.H_v + h]              = 0.0f;
                wo[args.S * args.H_k + args.S * args.H_v + args.H_v + h] = 0.0f;
            }
        }
    }
}

static __device__ __forceinline__ float pao_p17_fp_barrier(float v) {
#if defined(__HIP_PLATFORM_AMD__)
    asm volatile("" : "+v"(v));
#endif
    return v;
}

template <int S>
__global__ void __launch_bounds__(S, 1)
gdn_verify_norm_gate_cuda(
        const float * __restrict__ attn_in,
        const float * __restrict__ norm_w,
        const float * __restrict__ z_in,
        float * __restrict__ out,
        const float eps,
        const int64_t H_v,
        const void * __restrict__ prefetch_ptr,
        const size_t prefetch_bytes,
        const int64_t z_stride_t,
        const int z_is_sigmoid,
        block_q8_1 * __restrict__ out_q8,
        block_q8_1_mmq * __restrict__ out_mmq) {
    constexpr int warp_size = 32;
    static_assert(S == 4 * warp_size);
    __shared__ float red[4];

    const int h    = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid / warp_size;
    const int lane = tid % warp_size;

    const int64_t idx = ((int64_t) t * H_v + h) * S + tid;
    const float xi    = attn_in[idx];
    const float part  = gdn_warp_reduce_sum<warp_size>(fmaf(xi, xi, 0.0f));
    if (lane == 0) {
        red[warp] = part;
    }
    __syncthreads();
    const float tmp   = (red[0] + red[2]) + (red[1] + red[3]);
    const float mean  = tmp / (float) S;
    const float scale = rsqrtf(mean + eps);
    float res = scale * xi * norm_w[tid];
    if (z_in != nullptr) {
        const float zv = z_in[(int64_t) t * z_stride_t + (int64_t) h * S + tid];
        const float gv = z_is_sigmoid ? (1.0f / (1.0f + expf(-zv))) : ggml_cuda_op_silu_single(zv);
        res = res * gv;
    }
    out[idx] = res;

    if (out_q8 != nullptr || out_mmq != nullptr) {
        const float vq = pao_p17_fp_barrier(res);
        float amax = warp_reduce_max<QK8_1>(fabsf(vq));
        if (out_q8 != nullptr) {
            const float wsum = warp_reduce_sum<QK8_1>(vq);
            const float d    = amax / 127.0f;
            const int8_t q    = amax == 0.0f ? 0 : (int8_t) roundf(vq / d);
            const int64_t blk = ((int64_t) t * H_v + h) * 4 + warp;
            out_q8[blk].qs[lane] = q;
            if (lane == 0) {
                out_q8[blk].ds = make_half2(d, wsum);
            }
        }
        if (out_mmq != nullptr) {
            const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
            const int8_t q_m  = amax == 0.0f ? 0 : (int8_t) roundf(vq * d_inv);
            const float d_m   = amax == 0.0f ? 0.0f : 1.0f / d_inv;
            const int64_t ib = (int64_t) h * (int64_t) gridDim.y + (int64_t) t;
            out_mmq[ib].qs[tid] = q_m;
            if (lane == 0) {
                out_mmq[ib].d4[warp] = d_m;
            }
        }
    }

    if (prefetch_ptr != nullptr && prefetch_bytes > 0 && t == (int) gridDim.y - 1) {
        const uint8_t * base = (const uint8_t *) prefetch_ptr;
        const size_t per_h = prefetch_bytes / (size_t) H_v;
        const size_t off0  = (size_t) h * per_h + (size_t) tid * 64;
        uint32_t acc = 0;
        for (size_t off = off0; off + 4 <= (size_t) (h + 1) * per_h && off + 4 <= prefetch_bytes; off += (size_t) S * 64) {
            acc ^= *(const volatile uint32_t *) (base + off);
        }
        if (tid == -1) {
            out[0] = (float) acc;
        }
    }
}

void ggml_cuda_op_gdn_verify_fused(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_verify_args & args) {
    GGML_ASSERT(args.S == 128 && args.d_conv == 4 && args.n_tokens >= 2 && args.n_tokens <= 16);
    ggml_cuda_pool_alloc<float> attn(ctx.pool(), (size_t) args.S * args.H_v * args.n_tokens);

    const dim3 grid(args.H_v, 1, 1);
    const dim3 block(32, 32, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid, block, 0, ctx.stream());

    const bool explicit_fma = (args.n_tokens == 16) || (args.is_rp && args.rp_form == 1);
    auto dispatch_fused = [&](auto fma_tag, auto rp_tag, auto nt_tag) {
        constexpr bool FMA = decltype(fma_tag)::value;
        constexpr bool RP  = decltype(rp_tag)::value;
        constexpr bool NT  = decltype(nt_tag)::value;
        ggml_cuda_kernel_launch(gdn_verify_fused_cuda<128, 4, FMA, RP, NT>, launch_params, args, attn.get());
    };
    auto dispatch_nt = [&](auto fma_tag, auto rp_tag) {
        if (args.nt_store) dispatch_fused(fma_tag, rp_tag, std::true_type{});
        else               dispatch_fused(fma_tag, rp_tag, std::false_type{});
    };
    auto dispatch_rp = [&](auto fma_tag) {
        if (args.is_rp) dispatch_nt(fma_tag, std::true_type{});
        else            dispatch_nt(fma_tag, std::false_type{});
    };
    if (explicit_fma) dispatch_rp(std::true_type{});
    else              dispatch_rp(std::false_type{});

    const dim3 norm_grid(args.H_v, args.n_tokens, 1);
    const dim3 norm_block(128, 1, 1);
    const ggml_cuda_kernel_launch_params norm_params = ggml_cuda_kernel_launch_params(norm_grid, norm_block, 0, ctx.stream());
    const int64_t z_stride = args.z_stride_t > 0 ? args.z_stride_t : args.S * args.H_v;
    ggml_cuda_kernel_launch(
        gdn_verify_norm_gate_cuda<128>, norm_params,
        attn.get(), args.norm_w, args.z_in, args.out, args.eps_rms, args.H_v,
        args.prefetch_ptr, args.prefetch_bytes,
        z_stride, args.z_is_sigmoid ? 1 : 0, (block_q8_1 *) args.out_q8, (block_q8_1_mmq *) args.out_mmq);
}
