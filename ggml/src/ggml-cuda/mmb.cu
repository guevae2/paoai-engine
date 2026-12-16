// Modified by PaoAI (Mini-spec DT, research/27b-pe/dt1/plan-dt1.md DT-F1): alpha/beta (M 48, K 5,120) on a narrower tile, behind
// PAOAI_AB_TILE (read once; unset or 0 = today's tile; 1 = 64 x 32, WTM/WTN 16/16; 2 = 64 x 64, WTM/WTN 32/16; any other
// value = today's tile and one warning line). The pick fires only for type 101, M <= 64, K 5,120, T 511 or 512; with
// the pick 0 the old launch below is unchanged. PaoAI engine (MIT).
// Modified by PaoAI (Mini-spec JY, roadmap § 6l-E.19.23): ggml_cuda_rf4_f16_produce lets a producer write F1's f16 input copy itself (GGML_CUDA_ROCMFP4_IN16, read
// once; on unless 0); F1 stops the run when such a copy is missing and the input's F32 data was never written. PaoAI engine (MIT).
// Modified by PaoAI (Mini-spec JN, roadmap § 6l-E.19.15): the two block settings' defaults are Mini-spec JM's kept choice (the
// 5,120-row floor, the narrow tail on); GGML_CUDA_ROCMFP4_WIDE_MIN=6144 GGML_CUDA_ROCMFP4_NARROW_TAIL=0 give the old choice back.
// PaoAI engine (MIT).
// Modified by PaoAI (Mini-spec JM, roadmap § 6l-E.19.14): ggml_cuda_mul_mat_mmb_rf4's block choice behind two settings, read once
// (GGML_CUDA_ROCMFP4_WIDE_MIN, GGML_CUDA_ROCMFP4_NARROW_TAIL); unset, the choice is unchanged. PaoAI engine (MIT).
// Modified by PaoAI (Mini-spec FU, roadmap § 6l-E.19.6): the two ROCmFP4 types (100, 101) decoded straight into f16 in the fused
// kernel (fused-kernel ids 8 and 9), its matrix step in f16 for those ids only, an f16 copy of the inputs shared by the matrices
// that read the same input, and ggml_cuda_mul_mat_mmb_rf4; the BF16 paths are unchanged. PaoAI engine (MIT).
// Modified by PaoAI (Mini-spec LCF, roadmap § 6l-R.32, F2): PAOAI_IDX_SCORE_WRITE=1 (read once; unset or 0 = the old check) lets the
// fused indexer scorer's support check take 4 to 16 columns (1 to 4 writing tokens x 4 heads) without the 512-column floor; every
// other mmb path keeps 512; the scorer kernels are unchanged. PaoAI engine (MIT).
#include "paoai_ab_tile.h" // PaoAI (Mini-spec DT): the alpha/beta tile's pick and grid, host-compilable
#include "paoai_le.h" // PaoAI (Mini-spec LE): the lever E probe's switch, host-compilable
#include "mmb.cuh"
#include "paoai-npu-hook.cuh" // PaoAI (E2 part D): the NPU hook; empty unless built with GGML_PAO_NPU
#include "unary.cuh"
#include "convert.cuh"   // PaoAI (FU D3): ggml_get_to_fp16_cuda
#include <unordered_map>
#include <map>
#include <utility>
#include "mmid.cuh"
#include <cstdlib>
#include <vector>
#include <unordered_set>

namespace {

typedef short v16s __attribute__((ext_vector_type(16)));
typedef float v8f  __attribute__((ext_vector_type(8)));
constexpr int MMB_BK = 64, MMB_NT = 256, MMB_LDS_STRIDE = MMB_BK + 8;

__device__ __forceinline__ uint16_t mmb_f2bf(float f) { uint32_t u = __float_as_uint(f); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }
// same RNE as mmb_f2bf on both halves, the two high halves joined by one v_perm_b32 (no mov_b16 + and_or). Unguarded
// like the other __builtin_amdgcn_perm uses in this file: device code here is AMD-only.
__device__ __forceinline__ uint32_t mmb_pack2(float a, float b) {
    uint32_t ua = __float_as_uint(a), ub = __float_as_uint(b);
    ua += 0x7fffu + ((ua >> 16) & 1u); ub += 0x7fffu + ((ub >> 16) & 1u);
    return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
}
__constant__ int8_t mmb_kv_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
__device__ __forceinline__ float mmb_h2f(uint16_t h) { return (float) __builtin_bit_cast(_Float16, h); }

__global__ void mmb_cvt_f32_bf16(const float * __restrict__ x, uint16_t * __restrict__ y, const size_t n) {
    size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i + 8 <= n) {
        const float4 a = *(const float4 *)(x + i), b = *(const float4 *)(x + i + 4);
        uint4 o; o.x = mmb_pack2(a.x, a.y); o.y = mmb_pack2(a.z, a.w); o.z = mmb_pack2(b.x, b.y); o.w = mmb_pack2(b.z, b.w);
        *(uint4 *)(y + i) = o;
    } else {
        for (; i < n; ++i) y[i] = mmb_f2bf(x[i]);
    }
}

}
#include "mmb-quant.cuh"
namespace {

// dequantize one weight row's two consecutive IQ4_NL blocks (36 bytes) into 64 bf16 in LDS.
// LUT held in registers as (kv + 128) bytes and applied with v_perm_b32 (4 nibbles per op pair) instead of a per-lane
// indexed constant array (which lowers to one scalar-byte memory load per element). The value kv*d is produced as
// fma(kv+128, d, -128*d): -128*d is exact, so the single rounding equals RN(kv*d) -> bitwise the same BF16 as before.
__device__ __forceinline__ void mmb_dq_row36(const uint4 w0, const uint4 w1, const uint32_t w2, uint32_t * arow) {
    const uint32_t ws[9] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w, w2};
    const float d0 = mmb_h2f((uint16_t)(ws[0] & 0xffff)), d1 = mmb_h2f((uint16_t)(ws[4] >> 16));
    const uint32_t q0[4] = { (ws[0] >> 16) | (ws[1] << 16), (ws[1] >> 16) | (ws[2] << 16), (ws[2] >> 16) | (ws[3] << 16), (ws[3] >> 16) | (ws[4] << 16) };
    const uint32_t q1[4] = { ws[5], ws[6], ws[7], ws[8] };
    // kv + 128 = {1,24,45,63,79,93,106,118,129,141,153,166,181,197,217,241} packed little-endian, 4 per dword
    const uint32_t L0 = 0x3f2d1801u, L1 = 0x766a5d4fu, L2 = 0xa6998d81u, L3 = 0xf1d9c5b5u;
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const float d = blk ? d1 : d0; const float md = -128.0f * d; const uint32_t * q = blk ? q1 : q0; uint32_t * out = arow + blk * 16;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = q[w];
            const uint32_t nib[2] = { v & 0x0F0F0F0Fu, (v >> 4) & 0x0F0F0F0Fu };
            float x[2][4];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t n = nib[h];
                const uint32_t sel = n & 0x07070707u;
                const uint32_t pA = __builtin_amdgcn_perm(L1, L0, sel);   // entries 0..7
                const uint32_t pB = __builtin_amdgcn_perm(L3, L2, sel);   // entries 8..15
                const uint32_t m  = ((n >> 3) & 0x01010101u) * 0xFFu;      // 0xFF where the nibble >= 8
                const uint32_t u  = (pA & ~m) | (pB & m);
                x[h][0] = fmaf((float)(u & 0xFFu), d, md);
                x[h][1] = fmaf((float)((u >> 8) & 0xFFu), d, md);
                x[h][2] = fmaf((float)((u >> 16) & 0xFFu), d, md);
                x[h][3] = fmaf((float)(u >> 24), d, md);
            }
            out[2*w] = mmb_pack2(x[0][0], x[0][1]); out[2*w + 1] = mmb_pack2(x[0][2], x[0][3]);
            out[8 + 2*w] = mmb_pack2(x[1][0], x[1][1]); out[8 + 2*w + 1] = mmb_pack2(x[1][2], x[1][3]);
        }
    }
}

// dequantize one weight row's two consecutive Q8_0 blocks (68 bytes: d0 qs0[32] d1 qs1[32]) into 64 bf16 in LDS
__device__ __forceinline__ void mmb_dq_row68(const uint4 w0, const uint4 w1, const uint4 w2, const uint4 w3, const uint32_t w4, uint32_t * arow) {
    const uint32_t ws[17] = {w0.x,w0.y,w0.z,w0.w, w1.x,w1.y,w1.z,w1.w, w2.x,w2.y,w2.z,w2.w, w3.x,w3.y,w3.z,w3.w, w4};
    const float d0 = mmb_h2f((uint16_t)(ws[0] & 0xffff)), d1 = mmb_h2f((uint16_t)(ws[8] >> 16));
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const float d = blk ? d1 : d0; uint32_t * out = arow + blk * 16;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t v = blk ? ws[9 + w] : ((ws[w] >> 16) | (ws[w + 1] << 16));
            const float e0 = d * (float)(int8_t)(v      ), e1 = d * (float)(int8_t)(v >>  8);
            const float e2 = d * (float)(int8_t)(v >> 16), e3 = d * (float)(int8_t)(v >> 24);
            out[2*w] = mmb_pack2(e0, e1); out[2*w + 1] = mmb_pack2(e2, e3);
        }
    }
}

// PaoAI (Mini-spec FU, D1): one weight row's 64-wide step of the two ROCmFP4 types decoded straight into 64 f16 in LDS.
// A weight is kvalues_rocmfp4[n] (0, +-1, +-2, +-3, +-4, +-6, +-8, +-10) times a UE4M3 scale d (rocmfp4_scale_decode). kv has at most
// 3 significant bits and d at most 4, both inside f16's normal range, so f16(kv) * f16(d) is one exact multiply: the same value the
// 16-bit copy (dequantize_rocmfp4 / _fast, then f16) gives. f16(kv) is a high byte from a 16-entry v_perm_b32 table; its low byte is 0.
constexpr int MMB_WT_RF4 = 8, MMB_WT_RF4F = 9;   // fused-kernel ids: type 100 (two half-block scales), type 101 (one scale)
typedef _Float16 mmb_v16h __attribute__((ext_vector_type(16)));   // the f16 WMMA step's operand type (same 32 bytes as v16s)
__device__ __forceinline__ uint32_t mmb_rf4_hi4(const uint32_t n) {   // four nibbles (one per byte) -> four f16(kv) high bytes
    const uint32_t sel = n & 0x07070707u;
    const uint32_t pos = __builtin_amdgcn_perm(0x49484644u, 0x42403C00u, sel);   // kv  0,  1,  2,  3 |  4,  6,  8,  10
    const uint32_t neg = __builtin_amdgcn_perm(0xC9C8C6C4u, 0xC2C0BC00u, sel);   // kv  0, -1, -2, -3 | -4, -6, -8, -10
    const uint32_t m   = ((n >> 3) & 0x01010101u) * 0xFFu;                      // 0xFF where the nibble >= 8
    return (pos & ~m) | (neg & m);
}
// PaoAI (Mini-spec LE2, the lever E2 probe): the conversion's cheaper forms, each the same bits as today's (host proof, exhaustive:
// research/27b-pe/le2/code/test_e2_exact.cpp). CV = 0 is today's code. CV >= 5: the UE4M3 scale byte straight to f16 bits, no branch
// and no f32: exp > 0 is ((exp + 7) << 10) | (man << 7) = ((e & 127) + 56) << 7; exp == 0 is man / 1024, a normal f16 whose high byte
// comes from an 8-entry table (its low byte is 0); e == 0 and e == 127 give 0.
template <int CV> __device__ __forceinline__ _Float16 mmb_rf4_scale(const uint32_t e) {
    if constexpr (CV >= 5) {
        const uint32_t nrm = ((e & 127u) + 56u) << 7;
        const uint32_t sub = (__builtin_amdgcn_perm(0x1F1E1D1Cu, 0x1A181400u, e & 7u) & 0xFFu) << 8;
        const uint32_t h = ((e & 0x78u) == 0u) ? sub : ((e == 127u) ? 0u : nrm);
        return __builtin_bit_cast(_Float16, (uint16_t) h);
    } else return (_Float16) rocmfp4_scale_decode((uint8_t) e);
}
// CV >= 6: the sign bit set only where the magnitude is not zero (a nonzero high byte, 0x3C to 0x49, has bit 5 or bit 6 set), so a
// zero weight stays +0 as today: one table lookup a nibble dword and no integer multiply.
template <int CV> __device__ __forceinline__ uint32_t mmb_rf4_hi4v(const uint32_t n) {
    if constexpr (CV >= 6) {
        const uint32_t pos = __builtin_amdgcn_perm(0x49484644u, 0x42403C00u, n & 0x07070707u);
        return pos | ((n << 4) & ((pos << 1) | (pos << 2)) & 0x80808080u);
    } else return mmb_rf4_hi4(n);
}
// CV == 7: a byte pair spread into two f16 high bytes by one byte permute; LOW picks bytes 0, 1 or 2, 3. Selectors 0 to 3 take the
// value's bytes and selector 4 takes a byte of the constant-zero operand (only selectors 0 to 7 are used, as in every other kernel here).
template <int CV, bool LOW> __device__ __forceinline__ uint32_t mmb_rf4_spread(const uint32_t v) {
    if constexpr (CV == 7) return __builtin_amdgcn_perm(0u, v, LOW ? 0x01040004u : 0x03040204u);
    else if constexpr (LOW) return ((v & 0xFFu) << 8) | ((v & 0xFF00u) << 16);
    else return ((v >> 8) & 0xFF00u) | (v & 0xFF000000u);
}
template <int OFF> __device__ __forceinline__ uint32_t mmb_rf4_dw(const uint32_t * ws) {   // the 4 bytes from byte OFF of the window
    if constexpr (OFF % 4 == 0) return ws[OFF / 4];
    else return (ws[OFF / 4] >> (8 * (OFF % 4))) | (ws[OFF / 4 + 1] << (32 - 8 * (OFF % 4)));
}
template <int OFF> __device__ __forceinline__ uint8_t mmb_rf4_byte(const uint32_t * ws) { return (uint8_t)(ws[OFF / 4] >> (8 * (OFF % 4))); }
__device__ __forceinline__ uint32_t mmb_rf4_mul(const uint32_t h2, const _Float16 d) {   // two packed f16 times d (exact here)
    typedef _Float16 mmb_v2h __attribute__((ext_vector_type(2)));
    const mmb_v2h dd = {d, d};
    return __builtin_bit_cast(uint32_t, __builtin_bit_cast(mmb_v2h, h2) * dd);
}
// The step's bytes sit in a 9-dword window read from a 4-byte-aligned start. Q0 / Q1: the byte offsets of the two blocks' 16 nibble
// bytes; E0L / E0H, E1L / E1H: the scale bytes for each block's low nibbles (elements 0..15) and high nibbles (16..31); type 101 names
// its one scale byte twice. Element j of a block is qs[j]'s low nibble, element 16 + j its high nibble (dequantize_block's order).
template <int Q0, int E0L, int E0H, int Q1, int E1L, int E1H, int CV = 0>
__device__ __forceinline__ void mmb_dq_rf4(const uint4 w0, const uint4 w1, const uint32_t w2, uint32_t * arow) {
    const uint32_t ws[9] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w, w2};
    if constexpr (CV >= 5) {   // PaoAI (Mini-spec LE2): the same loop with the cheaper helpers; CV = 0 below is today's code, untouched
        const _Float16 dv[2][2] = {
            { mmb_rf4_scale<CV>(mmb_rf4_byte<E0L>(ws)), mmb_rf4_scale<CV>(mmb_rf4_byte<E0H>(ws)) },
            { mmb_rf4_scale<CV>(mmb_rf4_byte<E1L>(ws)), mmb_rf4_scale<CV>(mmb_rf4_byte<E1H>(ws)) } };
        const uint32_t qv[2][4] = { { mmb_rf4_dw<Q0>(ws), mmb_rf4_dw<Q0 + 4>(ws), mmb_rf4_dw<Q0 + 8>(ws), mmb_rf4_dw<Q0 + 12>(ws) },
                                    { mmb_rf4_dw<Q1>(ws), mmb_rf4_dw<Q1 + 4>(ws), mmb_rf4_dw<Q1 + 8>(ws), mmb_rf4_dw<Q1 + 12>(ws) } };
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            uint32_t * out = arow + blk * 16;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t lo = mmb_rf4_hi4v<CV>(qv[blk][w] & 0x0F0F0F0Fu), hi = mmb_rf4_hi4v<CV>((qv[blk][w] >> 4) & 0x0F0F0F0Fu);
                out[2*w]         = mmb_rf4_mul(mmb_rf4_spread<CV, true>(lo),  dv[blk][0]);
                out[2*w + 1]     = mmb_rf4_mul(mmb_rf4_spread<CV, false>(lo), dv[blk][0]);
                out[8 + 2*w]     = mmb_rf4_mul(mmb_rf4_spread<CV, true>(hi),  dv[blk][1]);
                out[8 + 2*w + 1] = mmb_rf4_mul(mmb_rf4_spread<CV, false>(hi), dv[blk][1]);
            }
        }
        return;
    }
    const _Float16 d[2][2] = {
        { (_Float16) rocmfp4_scale_decode(mmb_rf4_byte<E0L>(ws)), (_Float16) rocmfp4_scale_decode(mmb_rf4_byte<E0H>(ws)) },
        { (_Float16) rocmfp4_scale_decode(mmb_rf4_byte<E1L>(ws)), (_Float16) rocmfp4_scale_decode(mmb_rf4_byte<E1H>(ws)) } };
    const uint32_t q[2][4] = { { mmb_rf4_dw<Q0>(ws), mmb_rf4_dw<Q0 + 4>(ws), mmb_rf4_dw<Q0 + 8>(ws), mmb_rf4_dw<Q0 + 12>(ws) },
                               { mmb_rf4_dw<Q1>(ws), mmb_rf4_dw<Q1 + 4>(ws), mmb_rf4_dw<Q1 + 8>(ws), mmb_rf4_dw<Q1 + 12>(ws) } };
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        uint32_t * out = arow + blk * 16;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t lo = mmb_rf4_hi4(q[blk][w] & 0x0F0F0F0Fu), hi = mmb_rf4_hi4((q[blk][w] >> 4) & 0x0F0F0F0Fu);
            out[2*w]         = mmb_rf4_mul(((lo & 0xFFu) << 8) | ((lo & 0xFF00u) << 16), d[blk][0]);   // elements 4w, 4w + 1
            out[2*w + 1]     = mmb_rf4_mul(((lo >> 8) & 0xFF00u) | (lo & 0xFF000000u), d[blk][0]);    // 4w + 2, 4w + 3
            out[8 + 2*w]     = mmb_rf4_mul(((hi & 0xFFu) << 8) | ((hi & 0xFF00u) << 16), d[blk][1]);   // 16 + 4w, ...
            out[8 + 2*w + 1] = mmb_rf4_mul(((hi >> 8) & 0xFF00u) | (hi & 0xFF000000u), d[blk][1]);
        }
    }
}

// PaoAI (Mini-spec LE, probe variant 4): one block (32 weights) of a row, the arithmetic of mmb_dq_rf4's loop body unchanged,
// so two threads can each convert one block of the same row and store the same 16 dwords mmb_dq_rf4 stores for it.
// CV >= 5 uses LE2's cheaper bitwise/permute conversions (bitwise-exact to CV = 0); CV = 0 leaves mmb_rf4_dual_kernel unchanged.
template <int Q, int EL, int EH, int CV = 0>
__device__ __forceinline__ void mmb_dq_rf4_blk(const uint4 w0, const uint4 w1, const uint32_t w2, uint4 * r) {
    const uint32_t ws[9] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w, w2};
    if constexpr (CV >= 5) {
        const _Float16 d[2] = { mmb_rf4_scale<CV>(mmb_rf4_byte<EL>(ws)), mmb_rf4_scale<CV>(mmb_rf4_byte<EH>(ws)) };
        const uint32_t q[4] = { mmb_rf4_dw<Q>(ws), mmb_rf4_dw<Q + 4>(ws), mmb_rf4_dw<Q + 8>(ws), mmb_rf4_dw<Q + 12>(ws) };
        uint32_t o[16];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t lo = mmb_rf4_hi4v<CV>(q[w] & 0x0F0F0F0Fu), hi = mmb_rf4_hi4v<CV>((q[w] >> 4) & 0x0F0F0F0Fu);
            o[2*w]         = mmb_rf4_mul(mmb_rf4_spread<CV, true>(lo),  d[0]);
            o[2*w + 1]     = mmb_rf4_mul(mmb_rf4_spread<CV, false>(lo), d[0]);
            o[8 + 2*w]     = mmb_rf4_mul(mmb_rf4_spread<CV, true>(hi),  d[1]);
            o[8 + 2*w + 1] = mmb_rf4_mul(mmb_rf4_spread<CV, false>(hi), d[1]);
        }
#pragma unroll
        for (int v = 0; v < 4; ++v) r[v] = make_uint4(o[4*v], o[4*v + 1], o[4*v + 2], o[4*v + 3]);
        return;
    }
    const _Float16 d[2] = { (_Float16) rocmfp4_scale_decode(mmb_rf4_byte<EL>(ws)), (_Float16) rocmfp4_scale_decode(mmb_rf4_byte<EH>(ws)) };
    const uint32_t q[4] = { mmb_rf4_dw<Q>(ws), mmb_rf4_dw<Q + 4>(ws), mmb_rf4_dw<Q + 8>(ws), mmb_rf4_dw<Q + 12>(ws) };
    uint32_t o[16];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t lo = mmb_rf4_hi4(q[w] & 0x0F0F0F0Fu), hi = mmb_rf4_hi4((q[w] >> 4) & 0x0F0F0F0Fu);
        o[2*w]         = mmb_rf4_mul(((lo & 0xFFu) << 8) | ((lo & 0xFF00u) << 16), d[0]);
        o[2*w + 1]     = mmb_rf4_mul(((lo >> 8) & 0xFF00u) | (lo & 0xFF000000u), d[0]);
        o[8 + 2*w]     = mmb_rf4_mul(((hi & 0xFFu) << 8) | ((hi & 0xFF00u) << 16), d[1]);
        o[8 + 2*w + 1] = mmb_rf4_mul(((hi >> 8) & 0xFF00u) | (hi & 0xFF000000u), d[1]);
    }
#pragma unroll
    for (int v = 0; v < 4; ++v) r[v] = make_uint4(o[4*v], o[4*v + 1], o[4*v + 2], o[4*v + 3]);
}


// PaoAI Phase P2 (PAOAI_35B_DENSE_V2): LDS-only barrier (gl0_inv=0) + wave32 lockstep wait
__device__ __forceinline__ void pao_d2_lds_bar() {
#if defined(GGML_USE_HIP) && defined(__AMDGCN__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}
__device__ __forceinline__ void pao_d2_wave_wait() {
#if defined(GGML_USE_HIP) && defined(__AMDGCN__)
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
}

template <typename DRowFn>
__device__ __forceinline__ void pao_d2_store_tile(const v8f & acc, float * __restrict__ stg, float * __restrict__ D, uint16_t * __restrict__ Dh,
        const bool store_f32, const int M, DRowFn drow, const int n_base, const int m_base, const int lane) {
    const int cm = lane & 15, cn = lane >> 4;
#pragma unroll
    for (int e = 0; e < 8; ++e) { stg[(2 * e + cn) * 16 + cm] = acc[e]; }
    pao_d2_wave_wait();
    const int n = lane >> 1, half = lane & 1;
    const int dr = drow(n_base + n);
    if (dr >= 0) {
        const float4 v0 = *(const float4 *)(stg + n * 16 + half * 8);
        const float4 v1 = *(const float4 *)(stg + n * 16 + half * 8 + 4);
        const size_t base = (size_t)dr * M + m_base + half * 8;
        const bool full = m_base + 16 <= M;
        if (store_f32) {
            if (full && (M & 3) == 0) { *(float4 *)(D + base) = v0; *(float4 *)(D + base + 4) = v1; }
            else { const float vv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                   for (int k = 0; k < 8; ++k) { if (m_base + half * 8 + k < M) D[base + k] = vv[k]; } }
        }
        if (Dh) {
            if (full && (M & 7) == 0) { *(uint4 *)(Dh + base) = make_uint4(mmb_pack2(v0.x, v0.y), mmb_pack2(v0.z, v0.w), mmb_pack2(v1.x, v1.y), mmb_pack2(v1.z, v1.w)); }
            else { const float vv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                   for (int k = 0; k < 8; ++k) { if (m_base + half * 8 + k < M) Dh[base + k] = mmb_f2bf(vv[k]); } }
        }
    }
    pao_d2_wave_wait();
}

template <int BM, int BN, int WTM, int WTN, int WTYPE, int NT = 256, bool SWZ_M8 = false, int MIN_BLK = 2>
__global__ void __launch_bounds__(NT, MIN_BLK)
pao_d2_dense_kernel(const uint8_t * __restrict__ W, const uint16_t * __restrict__ Xh, float * __restrict__ D, uint16_t * __restrict__ Dh,
        const bool store_f32, const int M, const int K, const int T) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    NO_DEVICE_CODE;
#else
    static_assert((BM / WTM) * (BN / WTN) * 32 == NT, "Wave geometry mismatch");
    __shared__ __align__(16) uint16_t As[BM * MMB_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Bs[BN * MMB_LDS_STRIDE];

    int bm_idx = blockIdx.x, bn_idx = blockIdx.y;
    if constexpr (SWZ_M8) {
        const int gm = gridDim.x, gn = gridDim.y;
        const int gid = blockIdx.y * gm + blockIdx.x;
        constexpr int SWZ = 8;
        const int gsize = SWZ * gn;
        const int g_id = gid / gsize;
        const int first_m = g_id * SWZ;
        const int cur_swz = min(SWZ, gm - first_m);
        const int in_g = gid - g_id * gsize;
        bm_idx = first_m + (in_g % cur_swz);
        bn_idx = in_g / cur_swz;
    }

    const int m0 = bm_idx * BM, t0 = bn_idx * BN;
    const size_t wrow_bytes = mmb_row_bytes<WTYPE>(K);
    const uint8_t * Wbase = W + (size_t) m0 * wrow_bytes;
    const int a_rows = M - m0;
    constexpr int WAVES_M = BM / WTM, TM = WTM / 16, TN = WTN / 16;
    constexpr int A_ITEMS = (BM + NT - 1) / NT;
    constexpr int B_ITEMS = (BN * 8) / NT;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave % WAVES_M, wn = wave / WAVES_M;

    uint4 a0[A_ITEMS], a1[A_ITEMS], a3[A_ITEMS], a4[A_ITEMS], a5[A_ITEMS], a6[A_ITEMS], a7[A_ITEMS], a8[A_ITEMS];
    uint32_t a2[A_ITEMS];
    uint4 bst[B_ITEMS];
    int brow[B_ITEMS];
#pragma unroll
    for (int i = 0; i < B_ITEMS; ++i) {
        const int c = tid + i * NT;
        const int bi = t0 + (c >> 3);
        brow[i] = (bi < T) ? bi : -1;
    }

    auto load_regs = [&](const int ks) {
#pragma unroll
        for (int i = 0; i < A_ITEMS; ++i) {
            const int row = tid + i * NT;
            if (row < BM && row < a_rows) {
                if constexpr (WTYPE == 1) {
                    const uint8_t * p = Wbase + (size_t)row * wrow_bytes + (size_t)ks * 68;
                    a0[i] = *(const uint4 *)(p);
                    a1[i] = *(const uint4 *)(p + 16);
                    a3[i] = *(const uint4 *)(p + 32);
                    a4[i] = *(const uint4 *)(p + 48);
                    a2[i] = *(const uint32_t *)(p + 64);
                } else if constexpr (WTYPE == 2) {
                    const uint4 * p = (const uint4 *)(Wbase + (size_t)row * wrow_bytes + (size_t)ks * 128);
                    a0[i] = p[0]; a1[i] = p[1]; a3[i] = p[2]; a4[i] = p[3];
                    a5[i] = p[4]; a6[i] = p[5]; a7[i] = p[6]; a8[i] = p[7];
                }
            } else {
                a0[i] = a1[i] = a3[i] = a4[i] = a5[i] = a6[i] = a7[i] = a8[i] = make_uint4(0,0,0,0);
                a2[i] = 0;
            }
        }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) {
            const int c = tid + i * NT;
            const int off = (c & 7) * 8;
            bst[i] = (brow[i] >= 0)
                ? *(const uint4 *)(Xh + (size_t)brow[i] * K + ks * MMB_BK + off)
                : make_uint4(0,0,0,0);
        }
    };

    auto store_lds = [&]() {
#pragma unroll
        for (int i = 0; i < A_ITEMS; ++i) {
            const int row = tid + i * NT;
            if (row < BM) {
                if constexpr (WTYPE == 1) {
                    mmb_dq_row68(a0[i], a1[i], a3[i], a4[i], a2[i], (uint32_t *)(As + row * MMB_LDS_STRIDE));
                } else if constexpr (WTYPE == 2) {
                    uint4 * d = (uint4 *)(As + row * MMB_LDS_STRIDE);
                    d[0] = a0[i]; d[1] = a1[i]; d[2] = a3[i]; d[3] = a4[i];
                    d[4] = a5[i]; d[5] = a6[i]; d[6] = a7[i]; d[7] = a8[i];
                }
            }
        }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) {
            const int c = tid + i * NT;
            *(uint4 *)(Bs + (c >> 3) * MMB_LDS_STRIDE + (c & 7) * 8) = bst[i];
        }
    };

    v8f acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.f;

    const int nks = K / MMB_BK;
    load_regs(0); store_lds(); pao_d2_lds_bar();
    for (int ks = 0; ks < nks; ++ks) {
        if (ks + 1 < nks) load_regs(ks + 1);
#pragma unroll
        for (int kk = 0; kk < MMB_BK; kk += 16) {
            v16s a[TM], b[TN]; const int r = lane & 15;
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const uint16_t * p = As + (wm * WTM + i * 16 + r) * MMB_LDS_STRIDE + kk;
                const uint4 v0 = *(const uint4 *)p, v1 = *(const uint4 *)(p + 8);
                a[i] = __builtin_bit_cast(v16s, (uint4[2]){v0, v1});
            }
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const uint16_t * p = Bs + (wn * WTN + j * 16 + r) * MMB_LDS_STRIDE + kk;
                const uint4 v0 = *(const uint4 *)p, v1 = *(const uint4 *)(p + 8);
                b[j] = __builtin_bit_cast(v16s, (uint4[2]){v0, v1});
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], a[i], acc[i][j]);
        }
        pao_d2_lds_bar();
        if (ks + 1 < nks) { store_lds(); pao_d2_lds_bar(); }
    }
    float * stg = (float *)((BN * MMB_LDS_STRIDE * 2 >= (NT / 32) * 1024) ? Bs : As) + wave * 256;
    auto drow = [&](int i) { return (t0 + i < T) ? t0 + i : -1; };
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int ml = wm * WTM + i * 16; const bool ok = ml < a_rows;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            if (ok) pao_d2_store_tile(acc[i][j], stg, D, Dh, store_f32, M, drow, wn * WTN + j * 16, m0 + ml, lane);
        }
    }
#endif
}

// Default ON (1); PAOAI_35B_DENSE_V2=0 restores exact baseline mmb_dense_kernel
static bool pao_35b_dense_v2_on() {
    static const bool v = []() {
        const char * e = getenv("PAOAI_35B_DENSE_V2");
        if (!e || !e[0]) return true;
        return atoi(e) != 0;
    }();
    return v;
}

template <typename DRowFn>
__device__ __forceinline__ void mmb_store_tile(const v8f & acc, float * __restrict__ stg, float * __restrict__ D, uint16_t * __restrict__ Dh,
        const bool store_f32, const int M, DRowFn drow, const int n_base, const int m_base, const int lane) {
    const int cm = lane & 15, cn = lane >> 4;
#pragma unroll
    for (int e = 0; e < 8; ++e) { stg[(2 * e + cn) * 16 + cm] = acc[e]; }
    __syncthreads();
    const int n = lane >> 1, half = lane & 1;
    const int dr = drow(n_base + n);
    if (dr >= 0) {
        const float4 v0 = *(const float4 *)(stg + n * 16 + half * 8), v1 = *(const float4 *)(stg + n * 16 + half * 8 + 4);
        const size_t base = (size_t)dr * M + m_base + half * 8;
        const bool full = m_base + 16 <= M;
        if (store_f32) {
            if (full && (M & 3) == 0) { *(float4 *)(D + base) = v0; *(float4 *)(D + base + 4) = v1; }
            else { const float vv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                   for (int k = 0; k < 8; ++k) { if (m_base + half * 8 + k < M) D[base + k] = vv[k]; } }
        }
        if (Dh) {
            if (full && (M & 7) == 0) { *(uint4 *)(Dh + base) = make_uint4(mmb_pack2(v0.x, v0.y), mmb_pack2(v0.z, v0.w), mmb_pack2(v1.x, v1.y), mmb_pack2(v1.z, v1.w)); }
            else { const float vv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                   for (int k = 0; k < 8; ++k) { if (m_base + half * 8 + k < M) Dh[base + k] = mmb_f2bf(vv[k]); } }
        }
    }
    __syncthreads();
}
// PaoAI (Mini-spec LE, the lever E probe): LE = 0 is today's code, word for word. 1 = knock-out, the commit stores unconverted
// bytes (timing only). 2 = knock-out, every fetch reads K slice 0 or 1 (always cached; timing only). 3 = shared-memory reads
// ahead. 4 = each weight row's two blocks converted by two threads. 5, 6, 7 = round le2's cheaper conversions (mmb_dq_rf4's CV):
// the scale straight to f16 bits; + the sign without a second table; + the byte spreads by permute. Variants exist only for the two 4-bit ids.
template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, int LE = 0, typename XRowFn, typename DRowFn>
__device__ __forceinline__ void mmb_tile_gemm(const uint8_t * __restrict__ Wbase, const size_t wrow_bytes, const int a_rows,
        const uint16_t * __restrict__ Xh, const int K, XRowFn xrow, float * __restrict__ D, uint16_t * __restrict__ Dh, const bool store_f32, const int M, DRowFn drow, const int m0,
        const int n_cols, uint16_t * As, uint16_t * Bs) {
    constexpr int WAVES_M = BM / WTM, TM = WTM / 16, TN = WTN / 16;
    constexpr int A_ITEMS = (BM + MMB_NT - 1) / MMB_NT;
    constexpr int B_ITEMS = (BN * 8) / MMB_NT;
    static_assert(LE == 0 || WTYPE == MMB_WT_RF4 || WTYPE == MMB_WT_RF4F, "the LE variants are for the two 4-bit ids only");
    static_assert(LE != 4 || (BM == 128 && MMB_NT == 256), "variant 4 pairs thread t with thread t + 128 on one weight row");
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave % WAVES_M, wn = wave / WAVES_M;
    uint4 a0[A_ITEMS], a1[A_ITEMS], a3[A_ITEMS], a4[A_ITEMS], a5[A_ITEMS], a6[A_ITEMS], a7[A_ITEMS], a8[A_ITEMS]; uint32_t a2[A_ITEMS];
    uint4 bst[B_ITEMS];
    int brow[B_ITEMS];
#pragma unroll
    for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; brow[i] = xrow(c >> 3); }

    int weight_ks = 0;
    auto load_regs = [&](const int ks) {
        weight_ks = ks;
#pragma unroll
        for (int i = 0; i < A_ITEMS; ++i) {
            const int row = (LE == 4) ? (tid & (BM - 1)) : tid + i * MMB_NT;
            if (row < BM && row < a_rows) {
                if constexpr (WTYPE == 0) { const uint8_t * p = Wbase + (size_t)row * wrow_bytes + (size_t)ks * 36;
                    a0[i] = *(const uint4 *)(p); a1[i] = *(const uint4 *)(p + 16); a2[i] = *(const uint32_t *)(p + 32); }
                else if constexpr (WTYPE == 1) { const uint8_t * p = Wbase + (size_t)row * wrow_bytes + (size_t)ks * 68;
                    a0[i] = *(const uint4 *)(p); a1[i] = *(const uint4 *)(p + 16); a3[i] = *(const uint4 *)(p + 32); a4[i] = *(const uint4 *)(p + 48); a2[i] = *(const uint32_t *)(p + 64); }
                else if constexpr (WTYPE == 32 + GGML_TYPE_Q5_1) {
                    const uint4 * p = (const uint4 *)(Wbase + (size_t)row * wrow_bytes + (size_t)ks * 48);
                    a0[i] = p[0]; a1[i] = p[1]; a3[i] = p[2];
                }
                else if constexpr (WTYPE == MMB_WT_RF4 || WTYPE == MMB_WT_RF4F) {   // PaoAI (FU D1): 9 dwords from a 4-byte-aligned start
                    const size_t st = WTYPE == MMB_WT_RF4 ? (size_t)ks * 36 : (((size_t)ks * 34) & ~(size_t)3);
                    const uint8_t * p = Wbase + (size_t)row * wrow_bytes + st;
                    a0[i] = *(const uint4 *)(p); a1[i] = *(const uint4 *)(p + 16); a2[i] = *(const uint32_t *)(p + 32); }
                else if constexpr (WTYPE == 2) { const uint4 * p = (const uint4 *)(Wbase + (size_t)row * wrow_bytes + (size_t)ks * 128);
                    a0[i] = p[0]; a1[i] = p[1]; a3[i] = p[2]; a4[i] = p[3]; a5[i] = p[4]; a6[i] = p[5]; a7[i] = p[6]; a8[i] = p[7]; }
            } else { a0[i] = make_uint4(0,0,0,0); a1[i] = make_uint4(0,0,0,0); a3[i] = make_uint4(0,0,0,0); a4[i] = make_uint4(0,0,0,0); a5[i] = a6[i] = a7[i] = a8[i] = make_uint4(0,0,0,0); a2[i] = 0; }
        }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) {
            const int c = tid + i * MMB_NT; const int off = (c & 7) * 8;
            bst[i] = (brow[i] >= 0) ? *(const uint4 *)(Xh + (size_t)brow[i] * K + ks * MMB_BK + off) : make_uint4(0,0,0,0);
        }
    };
    auto store_lds = [&]() {
        if constexpr (WTYPE >= 32 && WTYPE != 32 + GGML_TYPE_Q5_1) mmb_load_quant_tile<WTYPE, BM, MMB_LDS_STRIDE>(Wbase, wrow_bytes, a_rows, weight_ks, As);
        if constexpr (LE == 1) {   // knock-out: the same eight 16-byte stores a row, the bytes unconverted (sign and mantissa kept, exponent set to 15: every value normal, magnitude in [1, 2))
            if (tid < BM) { uint4 * d = (uint4 *)(As + tid * MMB_LDS_STRIDE); const uint32_t m = 0x83FF83FFu, e = 0x3C003C00u;
                const uint4 r0 = make_uint4((a0[0].x & m) | e, (a0[0].y & m) | e, (a0[0].z & m) | e, (a0[0].w & m) | e), r1 = make_uint4((a1[0].x & m) | e, (a1[0].y & m) | e, (a1[0].z & m) | e, (a1[0].w & m) | e);
                const uint4 r2 = make_uint4((a2[0] & m) | e, r0.y, r1.z, r0.w);
                d[0] = r0; d[1] = r1; d[2] = r2; d[3] = r0; d[4] = r1; d[5] = r2; d[6] = r0; d[7] = r1; }
        } else if constexpr (LE == 4) {   // each thread converts one block of row tid & 127: threads 0..127 the first, 128..255 the second
            const int row = tid & (BM - 1); uint4 r[4];
            if constexpr (WTYPE == MMB_WT_RF4) {
                if (tid < BM) mmb_dq_rf4_blk<0, 16, 17>(a0[0], a1[0], a2[0], r); else mmb_dq_rf4_blk<18, 34, 35>(a0[0], a1[0], a2[0], r);
            } else if (weight_ks & 1) {
                if (tid < BM) mmb_dq_rf4_blk<2, 18, 18>(a0[0], a1[0], a2[0], r); else mmb_dq_rf4_blk<19, 35, 35>(a0[0], a1[0], a2[0], r);
            } else {
                if (tid < BM) mmb_dq_rf4_blk<0, 16, 16>(a0[0], a1[0], a2[0], r); else mmb_dq_rf4_blk<17, 33, 33>(a0[0], a1[0], a2[0], r);
            }
            uint4 * d = (uint4 *)(As + row * MMB_LDS_STRIDE) + (tid < BM ? 0 : 4);   // one store site: four 16-byte stores, the widths today's code stores
            d[0] = r[0]; d[1] = r[1]; d[2] = r[2]; d[3] = r[3];
        } else
#pragma unroll
        for (int i = 0; i < A_ITEMS; ++i) { const int row = tid + i * MMB_NT; if (row < BM) {
            if constexpr (WTYPE == 0) mmb_dq_row36(a0[i], a1[i], a2[i], (uint32_t *)(As + row * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 1) mmb_dq_row68(a0[i], a1[i], a3[i], a4[i], a2[i], (uint32_t *)(As + row * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 32 + GGML_TYPE_Q5_1) mmb_dq_q51_pair(a0[i], a1[i], a3[i], (uint32_t *)(As + row * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == MMB_WT_RF4) mmb_dq_rf4<0, 16, 17, 18, 34, 35, (LE >= 5 ? LE : 0)>(a0[i], a1[i], a2[i], (uint32_t *)(As + row * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == MMB_WT_RF4F) {   // type 101: 34-byte steps, so an odd step starts 2 bytes into its window
                if (weight_ks & 1) mmb_dq_rf4<2, 18, 18, 19, 35, 35, (LE >= 5 ? LE : 0)>(a0[i], a1[i], a2[i], (uint32_t *)(As + row * MMB_LDS_STRIDE));
                else               mmb_dq_rf4<0, 16, 16, 17, 33, 33, (LE >= 5 ? LE : 0)>(a0[i], a1[i], a2[i], (uint32_t *)(As + row * MMB_LDS_STRIDE)); }
            else if constexpr (WTYPE == 2) { uint4 * d = (uint4 *)(As + row * MMB_LDS_STRIDE); d[0] = a0[i]; d[1] = a1[i]; d[2] = a3[i]; d[3] = a4[i]; d[4] = a5[i]; d[5] = a6[i]; d[6] = a7[i]; d[7] = a8[i]; } } }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; *(uint4 *)(Bs + (c >> 3) * MMB_LDS_STRIDE + (c & 7) * 8) = bst[i]; }
    };

    v8f acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.f;

    bool jact[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) jact[j] = !TAIL || (wn * WTN + j * 16) < n_cols;   // whole fragments past the valid columns are never stored
    const int nks = K / MMB_BK;
    load_regs(0); store_lds(); __syncthreads();
    for (int ks = 0; ks < nks; ++ks) {
        if constexpr (LE == 2) { if (ks + 1 < nks) load_regs((ks + 1) & 1); }   // knock-out: K slice 0 or 1 only, so the fetch is always cached
        else if (ks + 1 < nks) load_regs(ks + 1);
        if constexpr (LE == 3) {   // shared-memory reads ahead; every acc[i][j] takes the same products in the same order
            const int r = lane & 15;
            const uint16_t * const ap = As + (wm * WTM + r) * MMB_LDS_STRIDE;
            const uint16_t * const bp = Bs + (wn * WTN + r) * MMB_LDS_STRIDE;
            auto lda = [&](const int i, const int kk) { const uint16_t * p = ap + i * 16 * MMB_LDS_STRIDE + kk;
                const uint4 v0 = *(const uint4 *)p, v1 = *(const uint4 *)(p + 8); return __builtin_bit_cast(v16s, (uint4[2]){v0, v1}); };
            auto ldb = [&](const int j, const int kk) { const uint16_t * p = bp + j * 16 * MMB_LDS_STRIDE + kk;
                const uint4 v0 = *(const uint4 *)p, v1 = *(const uint4 *)(p + 8); return __builtin_bit_cast(v16s, (uint4[2]){v0, v1}); };
            v16s a_cur = lda(0, 0), a_nxt = a_cur, b[TN];
#pragma unroll
            for (int j = 0; j < TN; ++j) { if constexpr (TAIL) { if (!jact[j]) continue; } b[j] = ldb(j, 0); }
#pragma unroll
            for (int kk = 0; kk < MMB_BK; kk += 16) {
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const bool last_row = i == TM - 1, last_kk = kk + 16 >= MMB_BK;
                    if (!last_row) a_nxt = lda(i + 1, kk); else if (!last_kk) a_nxt = lda(0, kk + 16);
                    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                    for (int j = 0; j < TN; ++j) { if constexpr (TAIL) { if (!jact[j]) continue; }
                        acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(mmb_v16h, b[j]), __builtin_bit_cast(mmb_v16h, a_cur), acc[i][j]);
                        if (last_row && !last_kk) { b[j] = ldb(j, kk + 16); __builtin_amdgcn_sched_barrier(0); }
                    }
                    a_cur = a_nxt;
                }
            }
        } else
#pragma unroll
        for (int kk = 0; kk < MMB_BK; kk += 16) {
            v16s a[TM], b[TN]; const int r = lane & 15;
#pragma unroll
            for (int i = 0; i < TM; ++i) { const uint16_t * p = As + (wm * WTM + i * 16 + r) * MMB_LDS_STRIDE + kk;
                const uint4 v0 = *(const uint4 *)p, v1 = *(const uint4 *)(p + 8); a[i] = __builtin_bit_cast(v16s, (uint4[2]){v0, v1}); }
#pragma unroll
            for (int j = 0; j < TN; ++j) { if constexpr (TAIL) { if (!jact[j]) continue; } const uint16_t * p = Bs + (wn * WTN + j * 16 + r) * MMB_LDS_STRIDE + kk;
                const uint4 v0 = *(const uint4 *)p, v1 = *(const uint4 *)(p + 8); b[j] = __builtin_bit_cast(v16s, (uint4[2]){v0, v1}); }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) { if constexpr (TAIL) { if (!jact[j]) continue; }
                    // PaoAI (FU D2): the ROCmFP4 ids hold f16 weights and f16 inputs; every other id keeps the BF16 step
                    if constexpr (WTYPE == MMB_WT_RF4 || WTYPE == MMB_WT_RF4F) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                        __builtin_bit_cast(mmb_v16h, b[j]), __builtin_bit_cast(mmb_v16h, a[i]), acc[i][j]);
                    else acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], a[i], acc[i][j]); }
        }
        __syncthreads();
        if (ks + 1 < nks) store_lds();
        __syncthreads();
    }
    // epilogue through LDS (per-wave 1 KB stage in the now-free A/B tile area); tiles are 16 rows, a_rows is a
    // multiple of 32 in this model, so whole tiles are either valid or beyond a_rows
    float * stg = (float *)((BN * MMB_LDS_STRIDE * 2 >= MMB_NT / 32 * 1024) ? Bs : As) + wave * 256;
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int ml = wm * WTM + i * 16; const bool ok = ml < a_rows;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            if (ok && jact[j]) mmb_store_tile(acc[i][j], stg, D, Dh, store_f32, M, drow, wn * WTN + j * 16, m0 + ml, lane);
            else { __syncthreads(); __syncthreads(); }
        }
    }
}

template <int BM, int BN, int WTM, int WTN, int WTYPE>
__global__ void __launch_bounds__(MMB_NT, 2)
mmb_dense_kernel(const uint8_t * __restrict__ W, const uint16_t * __restrict__ Xh, float * __restrict__ D, uint16_t * __restrict__ Dh, const bool store_f32, const int M, const int K, const int T) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    NO_DEVICE_CODE; // WMMA kernels are RDNA3-only; the host gate keeps other devices off this path
#else
    __shared__ __align__(16) uint16_t As[BM * MMB_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Bs[BN * MMB_LDS_STRIDE];
    const int m0 = blockIdx.x * BM, t0 = blockIdx.y * BN;
    const size_t wrow_bytes = mmb_row_bytes<WTYPE>(K);
    mmb_tile_gemm<BM, BN, WTM, WTN, WTYPE, false>(W + (size_t)m0 * wrow_bytes, wrow_bytes, M - m0, Xh, K,
        [&](int i) { return (t0 + i < T) ? t0 + i : -1; }, D, Dh, store_f32, M, [&](int i) { return (t0 + i < T) ? t0 + i : -1; }, m0, T - t0, As, Bs);
#endif
}

// PaoAI (Mini-spec LE): the probe's kernel, mmb_dense_kernel with the variant number in its name so a trace shows which one ran
// Phase P8: IQ4_NL split-destination wrapper around exact proven mmb_tile_gemm<128,128,32,64,0,false>
template <int BM, int BN, int WTM, int WTN, int WTYPE>
__global__ void __launch_bounds__(MMB_NT, 2)
pao_p8_iq4_split2_kernel(const uint8_t * __restrict__ W, const uint16_t * __restrict__ Xh,
        float * __restrict__ D0, float * __restrict__ D1,
        const int M, const int split_m, const int K, const int T) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    NO_DEVICE_CODE;
#else
    __shared__ __align__(16) uint16_t As[BM * MMB_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Bs[BN * MMB_LDS_STRIDE];
    const int m0 = blockIdx.x * BM, t0 = blockIdx.y * BN;
    const size_t wrow_bytes = mmb_row_bytes<WTYPE>(K);
    const bool is_d1 = (m0 >= split_m);
    float * D_use = is_d1 ? D1 : D0;
    const int ld_use = is_d1 ? (M - split_m) : split_m;
    const int m0_use = is_d1 ? (m0 - split_m) : m0;
    mmb_tile_gemm<BM, BN, WTM, WTN, WTYPE, false>(W + (size_t)m0 * wrow_bytes, wrow_bytes, M - m0, Xh, K,
        [&](int i) { return (t0 + i < T) ? t0 + i : -1; }, D_use, (uint16_t *) nullptr, true, ld_use,
        [&](int i) { return (t0 + i < T) ? t0 + i : -1; }, m0_use, T - t0, As, Bs);
#endif
}

template <int BM, int BN, int WTM, int WTN, int WTYPE, int LE>
__global__ void __launch_bounds__(MMB_NT, 2)
mmb_dense_kernel_le(const uint8_t * __restrict__ W, const uint16_t * __restrict__ Xh, float * __restrict__ D, uint16_t * __restrict__ Dh, const bool store_f32, const int M, const int K, const int T) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    NO_DEVICE_CODE;
#else
    __shared__ __align__(16) uint16_t As[BM * MMB_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Bs[BN * MMB_LDS_STRIDE];
    const int m0 = blockIdx.x * BM, t0 = blockIdx.y * BN;
    const size_t wrow_bytes = mmb_row_bytes<WTYPE>(K);
    mmb_tile_gemm<BM, BN, WTM, WTN, WTYPE, false, LE>(W + (size_t)m0 * wrow_bytes, wrow_bytes, M - m0, Xh, K,
        [&](int i) { return (t0 + i < T) ? t0 + i : -1; }, D, Dh, store_f32, M, [&](int i) { return (t0 + i < T) ? t0 + i : -1; }, m0, T - t0, As, Bs);
#endif
}

// P4-L2 (spec-phase4-1000tps.md r1 Sec 2.2): dual RF4 (type 101) GEMM (M1 + M2 <= 96) with double-buffered LDS
// and optional inline F32 -> F16 RNE activation conversion.
template <bool F32_IN>
__global__ void __launch_bounds__(192)
mmb_rf4_dual_kernel(const uint8_t * __restrict__ W1, const uint8_t * __restrict__ W2,
        const void * __restrict__ X_in, float * __restrict__ D1, float * __restrict__ D2,
        const int M1, const int M2, const int K, const int T) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    NO_DEVICE_CODE;
#else
    constexpr int BM = 96, BN = 16, BK = 64, LDS_STRIDE = 72, NT = 192;
    __shared__ __align__(16) uint16_t As[2][BM * LDS_STRIDE];
    __shared__ __align__(16) uint16_t Bs[2][BN * LDS_STRIDE];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int t0   = blockIdx.y * BN;
    const int M    = M1 + M2;
    const size_t wrow_bytes = mmb_row_bytes<MMB_WT_RF4F>(K);

    const int raw_row  = tid < 96 ? tid : tid - 96;
    const int blk_half = tid < 96 ? 0 : 1;
    const int gr       = raw_row < M ? raw_row : (M - 1);
    const uint8_t * w_row_ptr = gr < M1
        ? W1 + (size_t) gr * wrow_bytes
        : W2 + (size_t) (gr - M1) * wrow_bytes;

    auto load_store_tile = [&](const int ks, const int buf) {
        const size_t st = (((size_t) ks * 34) & ~(size_t) 3);
        const uint8_t * p = w_row_ptr + st;
        const uint4 w0 = *(const uint4 *) p;
        const uint4 w1 = *(const uint4 *) (p + 16);
        const uint32_t w2 = *(const uint32_t *) (p + 32);
        uint4 r[4];
        if (ks & 1) {
            if (blk_half == 0) mmb_dq_rf4_blk<2, 18, 18>(w0, w1, w2, r);
            else               mmb_dq_rf4_blk<19, 35, 35>(w0, w1, w2, r);
        } else {
            if (blk_half == 0) mmb_dq_rf4_blk<0, 16, 16>(w0, w1, w2, r);
            else               mmb_dq_rf4_blk<17, 33, 33>(w0, w1, w2, r);
        }
        if (raw_row >= M) {
            r[0] = r[1] = r[2] = r[3] = make_uint4(0u, 0u, 0u, 0u);
        }
        uint4 * as_dst = (uint4 *) (&As[buf][raw_row * LDS_STRIDE + blk_half * 32]);
        as_dst[0] = r[0];
        as_dst[1] = r[1];
        as_dst[2] = r[2];
        as_dst[3] = r[3];

        if constexpr (!F32_IN) {
            const uint16_t * Xh = (const uint16_t *) X_in;
            for (int c = tid; c < 128; c += NT) {
                const int row = c >> 3;
                const int col = (c & 7) * 8;
                uint4 xval = make_uint4(0u, 0u, 0u, 0u);
                if (t0 + row < T) {
                    xval = *(const uint4 *) (Xh + (size_t) (t0 + row) * K + (size_t) ks * BK + col);
                }
                *(uint4 *) (&Bs[buf][row * LDS_STRIDE + col]) = xval;
            }
        } else {
            const float * X = (const float *) X_in;
            for (int c = tid; c < 256; c += NT) {
                const int row = c >> 4;
                const int col = (c & 15) * 4;
                uint2 xval = make_uint2(0u, 0u);
                if (t0 + row < T) {
                    const float4 v = *(const float4 *) (X + (size_t) (t0 + row) * K + (size_t) ks * BK + col);
                    const __half2 h01 = make_half2(__float2half_rn(v.x), __float2half_rn(v.y));
                    const __half2 h23 = make_half2(__float2half_rn(v.z), __float2half_rn(v.w));
                    xval = make_uint2(__builtin_bit_cast(uint32_t, h01), __builtin_bit_cast(uint32_t, h23));
                }
                *(uint2 *) (&Bs[buf][row * LDS_STRIDE + col]) = xval;
            }
        }
    };

    v8f acc;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        acc[e] = 0.0f;
    }

    const int nks = K / BK;
    load_store_tile(0, 0);
    __syncthreads();

    for (int ks = 0; ks < nks; ++ks) {
        const int buf = ks & 1;
        const int nxt = buf ^ 1;
        if (ks + 1 < nks) {
            load_store_tile(ks + 1, nxt);
        }
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            const int r = lane & 15;
            const uint16_t * ap = &As[buf][(wave * 16 + r) * LDS_STRIDE + kk];
            const uint16_t * bp = &Bs[buf][r * LDS_STRIDE + kk];
            const uint4 a0 = *(const uint4 *) ap, a1 = *(const uint4 *) (ap + 8);
            const uint4 b0 = *(const uint4 *) bp, b1 = *(const uint4 *) (bp + 8);
            const v16s a_vec = __builtin_bit_cast(v16s, (uint4[2]){ a0, a1 });
            const v16s b_vec = __builtin_bit_cast(v16s, (uint4[2]){ b0, b1 });
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                __builtin_bit_cast(mmb_v16h, b_vec),
                __builtin_bit_cast(mmb_v16h, a_vec),
                acc);
        }
        __syncthreads();
    }

    const int m_base = wave * 16;
    float * stg = (float *) &As[0][0] + wave * 256;
    const int cm = lane & 15, cn = lane >> 4;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        stg[(2 * e + cn) * 16 + cm] = acc[e];
    }
    __syncthreads();

    if (m_base < M) {
        const int t = t0 + (lane >> 1);
        if (t < T) {
            const int half_col = lane & 1;
            const float4 v0 = *(const float4 *) (stg + (lane >> 1) * 16 + half_col * 8);
            const float4 v1 = *(const float4 *) (stg + (lane >> 1) * 16 + half_col * 8 + 4);
            float * D_out = (m_base < M1)
                ? (D1 + (size_t) t * M1 + m_base + half_col * 8)
                : (D2 + (size_t) t * M2 + (m_base - M1) + half_col * 8);
            if (((uintptr_t) D_out & 15) == 0) {
                *(float4 *) D_out       = v0;
                *(float4 *) (D_out + 4) = v1;
            } else {
                const float vv[8] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w };
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    D_out[k] = vv[k];
                }
            }
        }
    }
#endif
}

// PaoAI (Phase TG-1, spec-tg1-wide-verify-pd.md): skinny BN=16 WMMA kernel for T <= 16 (types 100 and 101).
// Software-pipelined K-loop (1 __syncthreads() per K-step), double-buffered LDS, and CV=7 RF4 dequant.
template <int WTYPE, int BM, int MIN_BLOCKS>
__global__ void __launch_bounds__((BM / 16) * 32, MIN_BLOCKS)
mmb_rf4_skinny_kernel(const uint8_t * __restrict__ W, const uint16_t * __restrict__ Xh,
        float * __restrict__ D, const int M, const int K, const int T) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    NO_DEVICE_CODE;
#else
    static_assert(BM == 32 || BM == 64, "mmb_rf4_skinny_kernel supports BM 32 or 64");
    static_assert(WTYPE == MMB_WT_RF4 || WTYPE == MMB_WT_RF4F, "mmb_rf4_skinny_kernel supports RF4 / RF4F only");
    constexpr int BN = 16, BK = 64, LDS_STRIDE = 72, NT = (BM / 16) * 32, ROW_SHIFT = (BM == 32) ? 5 : 6;
    constexpr int B_ITEMS = (BN * 8) / NT;
    __shared__ __align__(16) uint16_t As[2][BM * LDS_STRIDE];
    __shared__ __align__(16) uint16_t Bs[2][BN * LDS_STRIDE];

    const int tid      = threadIdx.x;
    const int lane     = tid & 31;
    const int wave     = tid >> 5;
    const int m0       = blockIdx.x * BM;
    const int t0       = blockIdx.y * BN;
    const int raw_row  = tid & (BM - 1);
    const int blk_half = tid >> ROW_SHIFT;
    const size_t wrow_bytes = mmb_row_bytes<WTYPE>(K);
    const int gr       = (m0 + raw_row < M) ? (m0 + raw_row) : (M - 1);
    const uint8_t * w_row_ptr = W + (size_t) gr * wrow_bytes;

    int brow[B_ITEMS];
    int bcol[B_ITEMS];
#pragma unroll
    for (int i = 0; i < B_ITEMS; ++i) {
        const int c = tid + i * NT;
        const int r = c >> 3;
        brow[i] = (t0 + r < T) ? (t0 + r) : -1;
        bcol[i] = (c & 7) * 8;
    }

    uint4 w0_reg = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_reg = make_uint4(0u, 0u, 0u, 0u);
    uint32_t w2_reg = 0u;
    uint4 bx_reg[B_ITEMS];

    auto load_regs = [&](const int ks) {
        const size_t st = (WTYPE == MMB_WT_RF4) ? (size_t) ks * 36 : (((size_t) ks * 34) & ~(size_t) 3);
        const uint8_t * p = w_row_ptr + st;
        w0_reg = *(const uint4 *) p;
        w1_reg = *(const uint4 *) (p + 16);
        w2_reg = *(const uint32_t *) (p + 32);
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) {
            bx_reg[i] = (brow[i] >= 0)
                ? *(const uint4 *) (Xh + (size_t) brow[i] * K + (size_t) ks * BK + bcol[i])
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto store_lds = [&](const int ks, const int buf) {
        uint4 r[4];
        if constexpr (WTYPE == MMB_WT_RF4) {
            if (blk_half == 0) mmb_dq_rf4_blk<0, 16, 17, 7>(w0_reg, w1_reg, w2_reg, r);
            else               mmb_dq_rf4_blk<18, 34, 35, 7>(w0_reg, w1_reg, w2_reg, r);
        } else {
            if (ks & 1) {
                if (blk_half == 0) mmb_dq_rf4_blk<2, 18, 18, 7>(w0_reg, w1_reg, w2_reg, r);
                else               mmb_dq_rf4_blk<19, 35, 35, 7>(w0_reg, w1_reg, w2_reg, r);
            } else {
                if (blk_half == 0) mmb_dq_rf4_blk<0, 16, 16, 7>(w0_reg, w1_reg, w2_reg, r);
                else               mmb_dq_rf4_blk<17, 33, 33, 7>(w0_reg, w1_reg, w2_reg, r);
            }
        }
        if (m0 + raw_row >= M) {
            r[0] = r[1] = r[2] = r[3] = make_uint4(0u, 0u, 0u, 0u);
        }
        uint4 * as_dst = (uint4 *) (&As[buf][raw_row * LDS_STRIDE + blk_half * 32]);
        as_dst[0] = r[0];
        as_dst[1] = r[1];
        as_dst[2] = r[2];
        as_dst[3] = r[3];
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) {
            const int c = tid + i * NT;
            *(uint4 *) (&Bs[buf][(c >> 3) * LDS_STRIDE + (c & 7) * 8]) = bx_reg[i];
        }
    };

    v8f acc;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        acc[e] = 0.0f;
    }

    const int nks = K / BK;
    if (nks > 0) {
        load_regs(0);
        store_lds(0, 0);
        __syncthreads();
    }

    for (int ks = 0; ks < nks; ++ks) {
        const int buf = ks & 1;
        const int nxt = buf ^ 1;
        if (ks + 1 < nks) {
            load_regs(ks + 1);
        }
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            const int r = lane & 15;
            const uint16_t * ap = &As[buf][(wave * 16 + r) * LDS_STRIDE + kk];
            const uint16_t * bp = &Bs[buf][r * LDS_STRIDE + kk];
            const uint4 a0 = *(const uint4 *) ap, a1 = *(const uint4 *) (ap + 8);
            const uint4 b0 = *(const uint4 *) bp, b1 = *(const uint4 *) (bp + 8);
            const v16s a_vec = __builtin_bit_cast(v16s, (uint4[2]){ a0, a1 });
            const v16s b_vec = __builtin_bit_cast(v16s, (uint4[2]){ b0, b1 });
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                __builtin_bit_cast(mmb_v16h, b_vec),
                __builtin_bit_cast(mmb_v16h, a_vec),
                acc);
        }
        if (ks + 1 < nks) {
            store_lds(ks + 1, nxt);
        }
        __syncthreads();
    }

    const int m_base = m0 + wave * 16;
    float * stg = (float *) &As[0][0] + wave * 256;
    const int cm = lane & 15, cn = lane >> 4;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        stg[(2 * e + cn) * 16 + cm] = acc[e];
    }
    __syncthreads();

    if (m_base < M) {
        const int t = t0 + (lane >> 1);
        if (t < T) {
            const int half_col = lane & 1;
            const float4 v0 = *(const float4 *) (stg + (lane >> 1) * 16 + half_col * 8);
            const float4 v1 = *(const float4 *) (stg + (lane >> 1) * 16 + half_col * 8 + 4);
            float * D_out = D + (size_t) t * M + m_base + half_col * 8;
            if (((uintptr_t) D_out & 15) == 0 && (M & 3) == 0 && m_base + 16 <= M) {
                *(float4 *) D_out       = v0;
                *(float4 *) (D_out + 4) = v1;
            } else {
                const float vv[8] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w };
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (m_base + half_col * 8 + k < M) {
                        D_out[k] = vv[k];
                    }
                }
            }
        }
    }
#endif
}

#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ float gm_mul_rn(const float a, const float b) { float r; asm("v_mul_f32_e32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b)); return r; }
__device__ __forceinline__ float gm_add_rn(const float a, const float b) { float r; asm("v_add_f32_e32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b)); return r; }
#else
__device__ __forceinline__ float gm_mul_rn(const float a, const float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float gm_add_rn(const float a, const float b) { return __fadd_rn(a, b); }
#endif
__device__ __forceinline__ float gm_sigmoid(const float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float gm_bf2f(const uint16_t h) { return __uint_as_float(((uint32_t) h) << 16); }


// ============================================================================
// PaoAI Phase P4 (Qwen4-35B-A3B v2):
//   1. pao_p4_dense_split2_kernel: split-destination Q8_0 128x128 WMMA for qkvz
//      (m0 < split_m -> dst0 [ld=split_m], m0 >= split_m -> dst1 [ld=M-split_m])
//   2. pao_p4_hc_gate_mix_bf16_kernel: zero-spill 2-WG/CU (32,768 B XOR-swizzled LDS,
//      all-256 weight load, gl0_inv=0, 2-tokens/warp epilogue preserving L1/TLB locality)
// ============================================================================
template <int BM, int BN, int WTM, int WTN, int WTYPE, int NT = 256, int MIN_BLK = 2>
__global__ void __launch_bounds__(NT, MIN_BLK)
pao_p4_dense_split2_kernel(const uint8_t * __restrict__ W, const uint16_t * __restrict__ Xh,
        float * __restrict__ D0, float * __restrict__ D1,
        const int M, const int split_m, const int K, const int T) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    NO_DEVICE_CODE;
#else
    static_assert((BM / WTM) * (BN / WTN) * 32 == NT, "Wave geometry mismatch");
    __shared__ __align__(16) uint16_t As[BM * MMB_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Bs[BN * MMB_LDS_STRIDE];

    const int m0 = blockIdx.x * BM, t0 = blockIdx.y * BN;
    const size_t wrow_bytes = mmb_row_bytes<WTYPE>(K);
    const uint8_t * Wbase = W + (size_t) m0 * wrow_bytes;
    const int a_rows = M - m0;
    constexpr int WAVES_M = BM / WTM, TM = WTM / 16, TN = WTN / 16;
    constexpr int A_ITEMS = (BM + NT - 1) / NT;
    constexpr int B_ITEMS = (BN * 8) / NT;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave % WAVES_M, wn = wave / WAVES_M;

    uint4 a0[A_ITEMS], a1[A_ITEMS], a3[A_ITEMS], a4[A_ITEMS];
    uint32_t a2[A_ITEMS];
    uint4 bst[B_ITEMS];
    int brow_c[B_ITEMS];
    uint32_t bvalid_mask = 0u;
#pragma unroll
    for (int i = 0; i < B_ITEMS; ++i) {
        const int c = tid + i * NT;
        const int bi = t0 + (c >> 3);
        const bool ok = bi < T;
        if (ok) bvalid_mask |= (1u << i);
        brow_c[i] = ok ? bi : (T - 1);
    }

    const bool w_act = (tid < BM);
    const bool wr_ok = (tid < a_rows);
    const uint8_t * w_row_ptr = Wbase + (size_t)((w_act && wr_ok) ? tid : 0) * wrow_bytes;

    auto load_regs = [&](const int ks) {
        if (w_act) {
            const uint8_t * p = w_row_ptr + (size_t)ks * 68;
            a0[0] = *(const uint4 *)(p);
            a1[0] = *(const uint4 *)(p + 16);
            a3[0] = *(const uint4 *)(p + 32);
            a4[0] = *(const uint4 *)(p + 48);
            a2[0] = *(const uint32_t *)(p + 64);
        }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) {
            const int c = tid + i * NT;
            const int off = (c & 7) * 8;
            bst[i] = *(const uint4 *)(Xh + (size_t)brow_c[i] * K + ks * MMB_BK + off);
        }
    };

    auto store_lds = [&]() {
        const uint4 z = make_uint4(0, 0, 0, 0);
        if (w_act) {
            if (wr_ok) {
                mmb_dq_row68(a0[0], a1[0], a3[0], a4[0], a2[0], (uint32_t *)(As + tid * MMB_LDS_STRIDE));
            } else {
                uint4 * da = (uint4 *)(As + tid * MMB_LDS_STRIDE);
                for (int q = 0; q < 8; ++q) da[q] = z;
            }
        }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) {
            const int c = tid + i * NT;
            uint4 bv = bst[i];
            if (!(bvalid_mask & (1u << i))) bv = z;
            *(uint4 *)(Bs + (c >> 3) * MMB_LDS_STRIDE + (c & 7) * 8) = bv;
        }
    };

    v8f acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.f;

    const int nks = K / MMB_BK;
    load_regs(0); store_lds(); pao_d2_lds_bar();
    for (int ks = 0; ks < nks; ++ks) {
        if (ks + 1 < nks) load_regs(ks + 1);
#pragma unroll
        for (int kk = 0; kk < MMB_BK; kk += 16) {
            v16s a[TM], b[TN]; const int r = lane & 15;
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const uint16_t * p = As + (wm * WTM + i * 16 + r) * MMB_LDS_STRIDE + kk;
                const uint4 v0 = *(const uint4 *)p, v1 = *(const uint4 *)(p + 8);
                a[i] = __builtin_bit_cast(v16s, (uint4[2]){v0, v1});
            }
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const uint16_t * p = Bs + (wn * WTN + j * 16 + r) * MMB_LDS_STRIDE + kk;
                const uint4 v0 = *(const uint4 *)p, v1 = *(const uint4 *)(p + 8);
                b[j] = __builtin_bit_cast(v16s, (uint4[2]){v0, v1});
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], a[i], acc[i][j]);
        }
        pao_d2_lds_bar();
        if (ks + 1 < nks) { store_lds(); pao_d2_lds_bar(); }
    }

    const bool is_d1 = (m0 >= split_m);
    float * D_use = is_d1 ? D1 : D0;
    const int ld_use = is_d1 ? (M - split_m) : split_m;
    const int m0_use = is_d1 ? (m0 - split_m) : m0;

    float * stg = (float *)((BN * MMB_LDS_STRIDE * 2 >= (NT / 32) * 1024) ? Bs : As) + wave * 256;
    auto drow = [&](int i) { return (t0 + i < T) ? t0 + i : -1; };
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int ml = wm * WTM + i * 16; const bool ok = ml < a_rows;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            if (ok) pao_d2_store_tile(acc[i][j], stg, D_use, (uint16_t *) nullptr, true, ld_use, drow, wn * WTN + j * 16, m0_use + ml, lane);
        }
    }
#endif
}

__global__ void __launch_bounds__(MMB_NT, 2)
pao_p4_hc_gate_mix_bf16_kernel(const uint8_t * __restrict__ W, const uint16_t * __restrict__ Lo, const uint16_t * __restrict__ Xn,
        float * __restrict__ Out, uint16_t * __restrict__ OutH, const bool store_f32,
        const int E, const int K, const int T, const float scale, const float bias) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    NO_DEVICE_CODE;
#else
    // Exact 32,768 B XOR-swizzled LDS (2 WGs/CU = 16 waves/CU on gfx1151!), SCR=0 B, gl0_inv=0, 2-tok/warp epilogue!
    constexpr int HC = 4, CH = 32, BN = 128, BM = HC * CH;
    __shared__ __align__(16) uint16_t As[BM * 64]; // 16,384 B
    __shared__ __align__(16) uint16_t Bs[BN * 64]; // 16,384 B
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 1, wn = wave >> 1;
    const int e0 = blockIdx.x * CH, t0 = blockIdx.y * BN;
    const size_t wrow_bytes = (size_t) K * 2;
    constexpr int B_ITEMS = (BN * 8) / MMB_NT; // 4

    const int w_row  = tid >> 1;
    const int w_half = tid & 1;
    const int wc     = w_row >> 5;
    const int wch    = w_row & 31;
    const uint8_t * arow = W + (size_t)(wc * E + e0 + wch) * wrow_bytes + (size_t)w_half * 64;

    uint4 aw0, aw1, aw2, aw3;
    uint4 bst0, bst1, bst2, bst3;

    auto load_regs = [&](const int ks) {
        const uint4 * wp = (const uint4 *)(arow + (size_t)ks * MMB_BK * 2);
        aw0 = wp[0]; aw1 = wp[1]; aw2 = wp[2]; aw3 = wp[3];
        const int off = (tid & 7) * 8;
        const uint16_t * lo_k = Lo + (size_t)ks * MMB_BK + off;
        const int bi0 = t0 + ((tid + 0 * MMB_NT) >> 3);
        const int bi1 = t0 + ((tid + 1 * MMB_NT) >> 3);
        const int bi2 = t0 + ((tid + 2 * MMB_NT) >> 3);
        const int bi3 = t0 + ((tid + 3 * MMB_NT) >> 3);
        bst0 = make_uint4(0,0,0,0); if (bi0 < T) bst0 = *(const uint4 *)(lo_k + (size_t)bi0 * K);
        bst1 = make_uint4(0,0,0,0); if (bi1 < T) bst1 = *(const uint4 *)(lo_k + (size_t)bi1 * K);
        bst2 = make_uint4(0,0,0,0); if (bi2 < T) bst2 = *(const uint4 *)(lo_k + (size_t)bi2 * K);
        bst3 = make_uint4(0,0,0,0); if (bi3 < T) bst3 = *(const uint4 *)(lo_k + (size_t)bi3 * K);
    };
    auto store_lds = [&]() {
        const int swa = w_row & 7;
        uint4 * da = (uint4 *)(As + w_row * 64);
        da[(w_half * 4 + 0) ^ swa] = aw0;
        da[(w_half * 4 + 1) ^ swa] = aw1;
        da[(w_half * 4 + 2) ^ swa] = aw2;
        da[(w_half * 4 + 3) ^ swa] = aw3;
        const int bc = tid & 7;
        const int br0 = (tid + 0 * MMB_NT) >> 3; ((uint4 *)(Bs + br0 * 64))[bc ^ (br0 & 7)] = bst0;
        const int br1 = (tid + 1 * MMB_NT) >> 3; ((uint4 *)(Bs + br1 * 64))[bc ^ (br1 & 7)] = bst1;
        const int br2 = (tid + 2 * MMB_NT) >> 3; ((uint4 *)(Bs + br2 * 64))[bc ^ (br2 & 7)] = bst2;
        const int br3 = (tid + 3 * MMB_NT) >> 3; ((uint4 *)(Bs + br3 * 64))[bc ^ (br3 & 7)] = bst3;
    };

    v8f acc[HC][2];
#pragma unroll
    for (int c = 0; c < HC; ++c)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[c][j][e] = 0.f;

    const int nks = K / MMB_BK;
    const int r = lane & 15;
    load_regs(0); store_lds(); pao_d2_lds_bar();
    for (int ks = 0; ks < nks; ++ks) {
        if (ks + 1 < nks) load_regs(ks + 1);
#pragma unroll 1
        for (int kk = 0; kk < MMB_BK; kk += 16) {
            const int c0 = kk >> 3, c1 = c0 + 1;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int br = wn * 32 + j * 16 + r;
                const uint4 * pb = (const uint4 *)(Bs + br * 64);
                const v16s bv = __builtin_bit_cast(v16s, (uint4[2]){ pb[c0 ^ (br & 7)], pb[c1 ^ (br & 7)] });
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    const int ar = c * CH + wm * 16 + r;
                    const uint4 * pa = (const uint4 *)(As + ar * 64);
                    const v16s av = __builtin_bit_cast(v16s, (uint4[2]){ pa[c0 ^ (ar & 7)], pa[c1 ^ (ar & 7)] });
                    acc[c][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bv, av, acc[c][j]);
                }
            }
        }
        pao_d2_lds_bar();
        if (ks + 1 < nks) { store_lds(); pao_d2_lds_bar(); }
    }

    // Exact 2-tokens/warp epilogue at 2 WGs/CU (zero L1/TLB thrash, bit-exact to stock!)
    const int cm = lane & 15, cn = lane >> 4;
    const int ch = e0 + wm * 16 + cm;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t = t0 + wn * 32 + j * 16 + 2 * e + cn;
            if (t >= T) continue;
            const uint16_t * xr = Xn + (size_t)t * ((size_t)HC * E) + ch;
            float s = 0.f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const float g = __uint_as_float(((uint32_t) mmb_f2bf(acc[c][j][e])) << 16);
                const float term = gm_mul_rn(gm_bf2f(xr[(size_t)c * E]), gm_sigmoid(g));
                s = (c == 0) ? term : gm_add_rn(s, term);
            }
            const float o = scale * s + bias;
            if (store_f32) Out[(size_t)t * E + ch] = o;
            if (OutH) OutH[(size_t)t * E + ch] = mmb_f2bf(o);
        }
    }
#endif
}

template <int HC, int WTYPE = 0>
__global__ void __launch_bounds__(MMB_NT, 2)
hc_gate_mix_kernel(const uint8_t * __restrict__ W, const uint16_t * __restrict__ Lo, const uint16_t * __restrict__ Xn, float * __restrict__ Out,
        uint16_t * __restrict__ OutH, const bool store_f32,
        const int E, const int K, const int T, const float scale, const float bias) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    // WMMA (wave32, 16x16x16 bf16/f16 into f32) exists only on RDNA3; the host gate keeps other devices off this path
    NO_DEVICE_CODE;
#else
    constexpr int CH = 32, BN = 128, BM = HC * CH;
    static_assert(BM <= MMB_NT, "one A row per thread");
    __shared__ __align__(16) uint16_t As[BM * MMB_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Bs[BN * MMB_LDS_STRIDE];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 1, wn = wave >> 1;                 // wave: 16 channels (all HC streams) x 32 tokens
    const int e0 = blockIdx.x * CH, t0 = blockIdx.y * BN;
    const size_t wrow_bytes = mmb_row_bytes<WTYPE>(K);
    constexpr int B_ITEMS = (BN * 8) / MMB_NT;
    uint4 a0 = make_uint4(0,0,0,0), a1 = make_uint4(0,0,0,0); uint32_t a2 = 0; uint4 bst[B_ITEMS]; int brow[B_ITEMS];
    uint4 aw[WTYPE == 2 ? 8 : 1];
    const uint8_t * arow = W;
    if (tid < BM) { const int c = tid / CH, i = tid - c * CH; arow = W + (size_t)(c * E + e0 + i) * wrow_bytes; }
#pragma unroll
    for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; const int t = t0 + (c >> 3); brow[i] = t < T ? t : -1; }
    int weight_ks = 0;
    auto load_regs = [&](const int ks) {
        weight_ks = ks;
        if constexpr (WTYPE == 0) if (tid < BM) { const uint8_t * p = arow + (size_t)ks * 36; a0 = *(const uint4 *)(p); a1 = *(const uint4 *)(p + 16); a2 = *(const uint32_t *)(p + 32); }
        if constexpr (WTYPE == 2) if (tid < BM) { const uint4 * p = (const uint4 *)(arow + (size_t)ks * MMB_BK * 2);
#pragma unroll
            for (int q = 0; q < 8; ++q) aw[q] = p[q]; }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; const int off = (c & 7) * 8;
            bst[i] = (brow[i] >= 0) ? *(const uint4 *)(Lo + (size_t)brow[i] * K + ks * MMB_BK + off) : make_uint4(0,0,0,0); }
    };
    auto store_lds = [&]() {
        if constexpr (WTYPE == 0) { if (tid < BM) mmb_dq_row36(a0, a1, a2, (uint32_t *)(As + tid * MMB_LDS_STRIDE)); }
        else if constexpr (WTYPE == 2) { if (tid < BM) {
#pragma unroll
            for (int q = 0; q < 8; ++q) *(uint4 *)(As + tid * MMB_LDS_STRIDE + q * 8) = aw[q]; } }
        else {
            constexpr int TYPE = WTYPE == 1 ? GGML_TYPE_Q8_0 : WTYPE - 32;
            for (int row = tid / 8; row < BM; row += MMB_NT / 8) {
                const int c = row / CH, ch = row % CH;
                mmb_decode_slice<(ggml_type)TYPE>(W + (size_t)(c * E + e0 + ch) * wrow_bytes, weight_ks * 64, As + row * MMB_LDS_STRIDE, tid % 8);
            }
        }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; *(uint4 *)(Bs + (c >> 3) * MMB_LDS_STRIDE + (c & 7) * 8) = bst[i]; }
    };
    v8f acc[HC][2];
#pragma unroll
    for (int c = 0; c < HC; ++c)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[c][j][e] = 0.f;
    const int nks = K / MMB_BK;
    load_regs(0); store_lds(); __syncthreads();
    for (int ks = 0; ks < nks; ++ks) {
        if (ks + 1 < nks) load_regs(ks + 1);
#pragma unroll
        for (int kk = 0; kk < MMB_BK; kk += 16) {
            v16s a[HC], b[2]; const int r = lane & 15;
#pragma unroll
            for (int c = 0; c < HC; ++c) { const uint16_t * p = As + (c * CH + wm * 16 + r) * MMB_LDS_STRIDE + kk;
                const uint4 v0 = *(const uint4 *)p, v1 = *(const uint4 *)(p + 8); a[c] = __builtin_bit_cast(v16s, (uint4[2]){v0, v1}); }
#pragma unroll
            for (int j = 0; j < 2; ++j) { const uint16_t * p = Bs + (wn * 32 + j * 16 + r) * MMB_LDS_STRIDE + kk;
                const uint4 v0 = *(const uint4 *)p, v1 = *(const uint4 *)(p + 8); b[j] = __builtin_bit_cast(v16s, (uint4[2]){v0, v1}); }
#pragma unroll
            for (int c = 0; c < HC; ++c)
#pragma unroll
                for (int j = 0; j < 2; ++j) acc[c][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], a[c], acc[c][j]);
        }
        __syncthreads();
        if (ks + 1 < nks) store_lds();
        __syncthreads();
    }
    // epilogue: lane holds channel (lane & 15) of the wave's 16 and tokens 2e + (lane >> 4) of each 16-token fragment
    const int cm = lane & 15, cn = lane >> 4; const int ch = e0 + wm * 16 + cm;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t = t0 + wn * 32 + j * 16 + 2 * e + cn;
            if (t >= T) continue;
            const uint16_t * xr = Xn + (size_t)t * ((size_t)HC * E) + ch;
            float s = 0.f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const float g = __uint_as_float(((uint32_t) mmb_f2bf(acc[c][j][e])) << 16);   // the gate GEMM's BF16 epilogue rounding
                const float term = gm_mul_rn(gm_bf2f(xr[(size_t)c * E]), gm_sigmoid(g));
                s = (c == 0) ? term : gm_add_rn(s, term);
            }
            const float o = scale * s + bias;
            if (store_f32) Out[(size_t)t * E + ch] = o;
            if (OutH) OutH[(size_t)t * E + ch] = mmb_f2bf(o);
        }
    }
#endif
}


// ============================================================================
// PaoAI Phase P3 (Qwen4-35B-A3B v2): Pipelined Routed MoE Prefill WMMA
//   - Pipelined uint4 Q4_K / Q5_K / Q6_K down + branchless straight-line WMMA
//   - Pipelined uint4 Q5_K glu + gl0_inv=0 Q4_K glu (V<=170, bar=3, gl0=0)
//   - Native FP16 (_Float16, 10-bit mantissa) down16 output cutting 20.94 GB R+W
// ============================================================================
__device__ __forceinline__ uint4 pao_p3_ld_u4_unaligned(const uint8_t * p) {
    uint4 v;
    memcpy(&v, p, sizeof(uint4));
    return v;
}

__device__ __forceinline__ void pao_p3_dq_q4k_half(const uint4 q0, const uint4 meta, const int slice,
        uint32_t * out, const int half) {
    const float d = mmb_h2f((uint16_t) meta.x), dm = mmb_h2f((uint16_t)(meta.x >> 16));
    auto byte = [&](int i) { const uint32_t word = i < 4 ? meta.y : i < 8 ? meta.z : meta.w; return (word >> (8 * (i & 3))) & 255u; };
    auto scale_min = [&](int i, float & ds, float & ms) {
        const uint32_t sc = i < 4 ? byte(i) & 63u : (byte(i + 4) & 15u) | ((byte(i - 4) >> 6) << 4);
        const uint32_t mn = i < 4 ? byte(i + 4) & 63u : (byte(i + 4) >> 4) | ((byte(i) >> 6) << 4);
        ds = d * (float)sc; ms = dm * (float)mn;
    };
    float d0, d1, m0, m1;
    scale_min(2 * slice, d0, m0); scale_min(2 * slice + 1, d1, m1);
    const uint32_t qw[4] = { q0.x, q0.y, q0.z, q0.w };
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int wj = j + 4 * half;
        const uint32_t q = qw[j];
        out[2*wj]          = mmb_pack2(d0 * (float)(q & 15u) - m0,         d0 * (float)((q >>  8) & 15u) - m0);
        out[2*wj + 1]      = mmb_pack2(d0 * (float)((q >> 16) & 15u) - m0, d0 * (float)((q >> 24) & 15u) - m0);
        out[16 + 2*wj]     = mmb_pack2(d1 * (float)((q >>  4) & 15u) - m1, d1 * (float)((q >> 12) & 15u) - m1);
        out[16 + 2*wj + 1] = mmb_pack2(d1 * (float)((q >> 20) & 15u) - m1, d1 * (float)( q >> 28)        - m1);
    }
}

__device__ __forceinline__ void pao_p3_dq_q5k_half(const uint4 q0, const uint4 qh0, const uint4 meta, const int slice,
        uint32_t * out, const int half) {
    const float d = mmb_h2f((uint16_t) meta.x), dm = mmb_h2f((uint16_t)(meta.x >> 16));
    auto byte = [&](int i) { const uint32_t word = i < 4 ? meta.y : i < 8 ? meta.z : meta.w; return (word >> (8 * (i & 3))) & 255u; };
    auto scale_min = [&](int i, float & ds, float & ms) {
        const uint32_t sc = i < 4 ? byte(i) & 63u : (byte(i + 4) & 15u) | ((byte(i - 4) >> 6) << 4);
        const uint32_t mn = i < 4 ? byte(i + 4) & 63u : (byte(i + 4) >> 4) | ((byte(i) >> 6) << 4);
        ds = d * (float)sc; ms = dm * (float)mn;
    };
    float d0, d1, m0, m1;
    scale_min(2 * slice, d0, m0); scale_min(2 * slice + 1, d1, m1);
    const uint32_t sh0 = (uint32_t)(2 * slice);
    const uint32_t qw[4] = { q0.x,  q0.y,  q0.z,  q0.w  };
    const uint32_t hw[4] = { qh0.x, qh0.y, qh0.z, qh0.w };
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int wj = j + 4 * half;
        const uint32_t q = qw[j];
        const uint32_t h = hw[j] >> sh0;
        const uint32_t l0 = (q & 15u)         | ((h & 1u) << 4);
        const uint32_t l1 = ((q >>  8) & 15u) | (((h >>  8) & 1u) << 4);
        const uint32_t l2 = ((q >> 16) & 15u) | (((h >> 16) & 1u) << 4);
        const uint32_t l3 = ((q >> 24) & 15u) | (((h >> 24) & 1u) << 4);
        const uint32_t u0 = ((q >>  4) & 15u) | ((h & 2u) << 3);
        const uint32_t u1 = ((q >> 12) & 15u) | (((h >>  8) & 2u) << 3);
        const uint32_t u2 = ((q >> 20) & 15u) | (((h >> 16) & 2u) << 3);
        const uint32_t u3 = ( q >> 28)        | (((h >> 24) & 2u) << 3);
        out[2*wj]          = mmb_pack2(d0 * (float)l0 - m0, d0 * (float)l1 - m0);
        out[2*wj + 1]      = mmb_pack2(d0 * (float)l2 - m0, d0 * (float)l3 - m0);
        out[16 + 2*wj]     = mmb_pack2(d1 * (float)u0 - m1, d1 * (float)u1 - m1);
        out[16 + 2*wj + 1] = mmb_pack2(d1 * (float)u2 - m1, d1 * (float)u3 - m1);
    }
}

__device__ __forceinline__ void pao_p3_dq_q6k_half(const uint4 ql0, const uint4 ql1, const uint4 qh0, const uint4 qh1,
        const uint32_t sc_d, const int slice, uint32_t * out, const int half) {
    const int8_t sc0 = (int8_t)(sc_d & 0xffu);
    const int8_t sc1 = (int8_t)((sc_d >> 8) & 0xffu);
    const float d    = mmb_h2f((uint16_t)(sc_d >> 16));
    const float ds0  = d * (float)sc0, ds1 = d * (float)sc1;
    const uint32_t sub   = (uint32_t)(slice & 1);
    const uint32_t ql_sh = sub * 4u;
    const uint32_t qh_sh = (sub * 2u + (uint32_t)half) * 2u;
    auto dec16 = [&](const uint4 qlv, const uint4 qhv, const float ds, uint32_t * dst) {
        const uint32_t qlw[4] = { qlv.x, qlv.y, qlv.z, qlv.w };
        const uint32_t qhw[4] = { qhv.x, qhv.y, qhv.z, qhv.w };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t ql = qlw[j] >> ql_sh;
            const uint32_t qh = qhw[j] >> qh_sh;
            const int v0 = (int)((ql & 15u)         | ((qh & 3u) << 4))         - 32;
            const int v1 = (int)(((ql >>  8) & 15u) | (((qh >>  8) & 3u) << 4)) - 32;
            const int v2 = (int)(((ql >> 16) & 15u) | (((qh >> 16) & 3u) << 4)) - 32;
            const int v3 = (int)(((ql >> 24) & 15u) | (((qh >> 24) & 3u) << 4)) - 32;
            dst[2*j]     = mmb_pack2(ds * (float)v0, ds * (float)v1);
            dst[2*j + 1] = mmb_pack2(ds * (float)v2, ds * (float)v3);
        }
    };
    dec16(ql0, qh0, ds0, out + half * 16);
    dec16(ql1, qh1, ds1, out + half * 16 + 8);
}

__device__ __forceinline__ void pao_p3_dq_q8_0_half(const uint4 q0, const uint4 q1,
        const uint32_t d16, uint32_t * out, const int half) {
    const float d = mmb_h2f((uint16_t)(d16 & 0xffffu));
    const uint32_t ws[8] = { q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w };
    uint32_t * dst = out + half * 16;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const uint32_t v = ws[w];
        const float e0 = d * (float)(int8_t)(v      ), e1 = d * (float)(int8_t)(v >>  8);
        const float e2 = d * (float)(int8_t)(v >> 16), e3 = d * (float)(int8_t)(v >> 24);
        dst[2*w]     = mmb_pack2(e0, e1);
        dst[2*w + 1] = mmb_pack2(e2, e3);
    }
}

// Wave32 lockstep epilogue: D16_MODE=1 BF16, D16_MODE=2 native FP16 (_Float16, 10-bit mantissa)
template <int D16_MODE, typename DRowFn>
__device__ __forceinline__ void pao_p3_store_tile(const v8f & acc, float * __restrict__ stg, float * __restrict__ D, uint16_t * __restrict__ Dh,
        const bool store_f32, const int M, DRowFn drow, const int n_base, const int m_base, const int lane) {
    const int cm = lane & 15, cn = lane >> 4;
#pragma unroll
    for (int e = 0; e < 8; ++e) { stg[(2 * e + cn) * 16 + cm] = acc[e]; }
    __builtin_amdgcn_s_waitcnt(0x007f);
    const int n = lane >> 1, half = lane & 1;
    const int dr = drow(n_base + n);
    if (dr >= 0) {
        const float4 v0 = *(const float4 *)(stg + n * 16 + half * 8), v1 = *(const float4 *)(stg + n * 16 + half * 8 + 4);
        const size_t base = (size_t)dr * M + m_base + half * 8;
        const bool full = m_base + 16 <= M;
        if (store_f32) {
            if (full && (M & 3) == 0) { *(float4 *)(D + base) = v0; *(float4 *)(D + base + 4) = v1; }
            else { const float vv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                   for (int k = 0; k < 8; ++k) { if (m_base + half * 8 + k < M) D[base + k] = vv[k]; } }
        }
        if (Dh) {
            if constexpr (D16_MODE == 2) {
                if (full && (M & 7) == 0) {
                    const __half2 h0 = make_half2(__float2half_rn(v0.x), __float2half_rn(v0.y));
                    const __half2 h1 = make_half2(__float2half_rn(v0.z), __float2half_rn(v0.w));
                    const __half2 h2 = make_half2(__float2half_rn(v1.x), __float2half_rn(v1.y));
                    const __half2 h3 = make_half2(__float2half_rn(v1.z), __float2half_rn(v1.w));
                    *(uint4 *)(Dh + base) = make_uint4(
                        __builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1),
                        __builtin_bit_cast(uint32_t, h2), __builtin_bit_cast(uint32_t, h3));
                } else {
                    const float vv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                    for (int k = 0; k < 8; ++k) { if (m_base + half * 8 + k < M) Dh[base + k] = __builtin_bit_cast(uint16_t, __float2half_rn(vv[k])); }
                }
            } else {
                if (full && (M & 7) == 0) { *(uint4 *)(Dh + base) = make_uint4(mmb_pack2(v0.x, v0.y), mmb_pack2(v0.z, v0.w), mmb_pack2(v1.x, v1.y), mmb_pack2(v1.z, v1.w)); }
                else { const float vv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                       for (int k = 0; k < 8; ++k) { if (m_base + half * 8 + k < M) Dh[base + k] = mmb_f2bf(vv[k]); } }
            }
        }
    }
    __builtin_amdgcn_s_waitcnt(0x007f);
}

// Phase P3 routed down GEMM: Q4_K (44), Q5_K (45), Q6_K (46)
// Unconditional clamped loads + branchless straight-line WMMA + gl0_inv=0 + 0-barrier epilogue
template <int BM, int BN, int WTM, int WTN, int WTYPE, int D16_MODE>
__global__ void __launch_bounds__(MMB_NT, 2)
pao_p3_routed_kernel(const uint8_t * __restrict__ W, const size_t expert_bytes, const uint16_t * __restrict__ Xh,
        float * __restrict__ D, uint16_t * __restrict__ Dh, const bool store_f32,
        const int32_t * __restrict__ ids_src, const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ bounds,
        const uint32_t * __restrict__ desc, const int M, const int K) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    NO_DEVICE_CODE;
#else
    constexpr int WAVES_M = BM / WTM, TM = WTM / 16, TN = WTN / 16;
    constexpr int B_ITEMS = (BN * 8) / MMB_NT;
    __shared__ __align__(16) uint16_t As[BM * MMB_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Bs[BN * MMB_LDS_STRIDE];

    const uint32_t dsc = desc[blockIdx.y];
    if (dsc == UINT32_MAX) return;
    const int e  = dsc & 0xffff, jt = dsc >> 16;
    const int r0 = bounds[e] + jt * BN, cnt = bounds[e + 1] - r0;
    if (cnt <= 0) return;
    const int m0 = blockIdx.x * BM;
    const int a_rows = M - m0;
    const size_t wrow_bytes = mmb_row_bytes<WTYPE>(K);
    const uint8_t * Wbase = W + (size_t)e * expert_bytes + (size_t)m0 * wrow_bytes;

    const int tid    = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm     = wave % WAVES_M, wn = wave / WAVES_M;
    const int a_row  = tid >> 1;
    const int a_half = tid & 1;
    const bool a_act = (a_row < BM) && (a_row < a_rows);
    const uint8_t * w_row_ptr = Wbase + (size_t)(a_act ? a_row : 0) * wrow_bytes;

    uint4 reg_meta, reg_q0, reg_qh0, reg_q1, reg_qh1;
    uint32_t reg_scd = 0u;
    uint4 bst[B_ITEMS];
    int brow_c[B_ITEMS];
    uint32_t bvalid_mask = 0u;
#pragma unroll
    for (int i = 0; i < B_ITEMS; ++i) {
        const int c = tid + i * MMB_NT;
        const int col = c >> 3;
        const bool ok = col < cnt;
        if (ok) bvalid_mask |= (1u << i);
        brow_c[i] = ids_src[r0 + (ok ? col : (cnt - 1))];
    }

    int weight_ks = 0;
    auto load_regs = [&](const int ks) {
        weight_ks = ks;
        if constexpr (WTYPE == 32 + GGML_TYPE_Q4_K) {
            const uint8_t * p = w_row_ptr + (size_t)(ks >> 2) * sizeof(block_q4_K);
            reg_meta = *(const uint4 *)p;
            reg_q0   = *(const uint4 *)(p + 16 + (ks & 3) * 32 + a_half * 16);
        } else if constexpr (WTYPE == 32 + GGML_TYPE_Q5_K) {
            const uint8_t * p = w_row_ptr + (size_t)(ks >> 2) * sizeof(block_q5_K);
            reg_meta = *(const uint4 *)p;
            reg_qh0  = *(const uint4 *)(p + 16 + a_half * 16);
            reg_q0   = *(const uint4 *)(p + 48 + (ks & 3) * 32 + a_half * 16);
        } else if constexpr (WTYPE == 32 + GGML_TYPE_Q6_K) {
            const uint8_t * p = w_row_ptr + (size_t)(ks >> 2) * sizeof(block_q6_K);
            const int slice = ks & 3, ip = slice >> 1, sub = slice & 1;
            reg_q0  = pao_p3_ld_u4_unaligned(p + 64 * ip + 32 * a_half);
            reg_q1  = pao_p3_ld_u4_unaligned(p + 64 * ip + 32 * a_half + 16);
            reg_qh0 = pao_p3_ld_u4_unaligned(p + 128 + 32 * ip);
            reg_qh1 = pao_p3_ld_u4_unaligned(p + 128 + 32 * ip + 16);
            const int sc_i = 8 * ip + 4 * sub + 2 * a_half;
            const uint32_t s0 = (uint32_t)p[192 + sc_i];
            const uint32_t s1 = (uint32_t)p[192 + sc_i + 1];
            uint16_t dh16; memcpy(&dh16, p + 208, 2);
            reg_scd = s0 | (s1 << 8) | ((uint32_t)dh16 << 16);
        } else if constexpr (WTYPE == 1) {
            const uint8_t * p = w_row_ptr + (size_t)ks * 68 + a_half * 34;
            uint16_t dh16; memcpy(&dh16, p, 2);
            reg_scd = (uint32_t)dh16;
            reg_q0  = pao_p3_ld_u4_unaligned(p + 2);
            reg_q1  = pao_p3_ld_u4_unaligned(p + 18);
        }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) {
            const int c = tid + i * MMB_NT; const int off = (c & 7) * 8;
            bst[i] = *(const uint4 *)(Xh + (size_t)brow_c[i] * K + ks * MMB_BK + off);
        }
    };

    auto store_lds = [&]() {
        if (a_row < BM) {
            uint32_t * row_u32 = (uint32_t *)(As + a_row * MMB_LDS_STRIDE);
            if (a_act) {
                if constexpr (WTYPE == 32 + GGML_TYPE_Q4_K) {
                    pao_p3_dq_q4k_half(reg_q0, reg_meta, weight_ks & 3, row_u32, a_half);
                } else if constexpr (WTYPE == 32 + GGML_TYPE_Q5_K) {
                    pao_p3_dq_q5k_half(reg_q0, reg_qh0, reg_meta, weight_ks & 3, row_u32, a_half);
                } else if constexpr (WTYPE == 32 + GGML_TYPE_Q6_K) {
                    pao_p3_dq_q6k_half(reg_q0, reg_q1, reg_qh0, reg_qh1, reg_scd, weight_ks & 3, row_u32, a_half);
                } else if constexpr (WTYPE == 1) {
                    pao_p3_dq_q8_0_half(reg_q0, reg_q1, reg_scd, row_u32, a_half);
                }
            } else {
                const uint4 z = make_uint4(0,0,0,0);
                uint4 * d4 = (uint4 *)(As + a_row * MMB_LDS_STRIDE + a_half * 32);
                d4[0] = z; d4[1] = z; d4[2] = z; d4[3] = z;
            }
        }
        const uint4 z = make_uint4(0,0,0,0);
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) {
            const int c = tid + i * MMB_NT;
            uint4 bv = bst[i];
            if (!(bvalid_mask & (1u << i))) bv = z;
            *(uint4 *)(Bs + (c >> 3) * MMB_LDS_STRIDE + (c & 7) * 8) = bv;
        }
    };

    v8f acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int q = 0; q < 8; ++q) acc[i][j][q] = 0.f;

    const int nks = K / MMB_BK;
    load_regs(0); store_lds(); pao_d2_lds_bar();
    for (int ks = 0; ks < nks; ++ks) {
        if (ks + 1 < nks) load_regs(ks + 1);
#pragma unroll
        for (int kk = 0; kk < MMB_BK; kk += 16) {
            v16s a[TM], b[TN]; const int r = lane & 15;
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const uint16_t * p = As + (wm * WTM + i * 16 + r) * MMB_LDS_STRIDE + kk;
                const uint4 v0 = *(const uint4 *)p, v1 = *(const uint4 *)(p + 8);
                a[i] = __builtin_bit_cast(v16s, (uint4[2]){v0, v1});
            }
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const uint16_t * p = Bs + (wn * WTN + j * 16 + r) * MMB_LDS_STRIDE + kk;
                const uint4 v0 = *(const uint4 *)p, v1 = *(const uint4 *)(p + 8);
                b[j] = __builtin_bit_cast(v16s, (uint4[2]){v0, v1});
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], a[i], acc[i][j]);
                }
        }
        pao_d2_lds_bar();
        if (ks + 1 < nks) { store_lds(); pao_d2_lds_bar(); }
    }

    float * stg = (float *)((BN * MMB_LDS_STRIDE * 2 >= (MMB_NT / 32) * 1024) ? Bs : As) + wave * 256;
    auto drow = [&](int idx) { return (idx < cnt) ? ids_dst[r0 + idx] : -1; };
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int ml = wm * WTM + i * 16; const bool ok = ml < a_rows;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            if (ok && (wn * WTN + j * 16) < cnt) {
                pao_p3_store_tile<D16_MODE>(acc[i][j], stg, D, Dh, store_f32, M, drow, wn * WTN + j * 16, m0 + ml, lane);
            }
        }
    }
#endif
}

// Phase P3 routed GLU: exact low-VGPR schedule (V<=175, SCR=0, bar=3, gl0=0) for Q4_K (44) & Q5_K (45)
template <int BM, int BN, int WTM, int WTN, int WTYPE>
__global__ void __launch_bounds__(MMB_NT, 2)
pao_p3_routed_glu_kernel(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu, const size_t expert_bytes,
        const uint16_t * __restrict__ Xh, float * __restrict__ D, uint16_t * __restrict__ Dh, const bool store_f32,
        const int32_t * __restrict__ ids_src, const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ bounds,
        const uint32_t * __restrict__ desc, const int M, const int K) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    NO_DEVICE_CODE;
#else
    static_assert(BM == 64 && MMB_NT == 256, "pao_p3_routed_glu_kernel assumes BM=64, NT=256");
    constexpr int WAVES_M = BM / WTM, TM = WTM / 16, TN = WTN / 16;
    constexpr int B_ITEMS = (BN * 8) / MMB_NT;
    __shared__ __align__(16) uint16_t Ag[BM * MMB_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Au[BM * MMB_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Bs[BN * MMB_LDS_STRIDE];

    const uint32_t dsc = desc[blockIdx.y];
    if (dsc == UINT32_MAX) return;
    const int e  = dsc & 0xffff, jt = dsc >> 16;
    const int r0 = bounds[e] + jt * BN, cnt = bounds[e + 1] - r0;
    if (cnt <= 0) return;
    const int m0 = blockIdx.x * BM;
    const int a_rows = M - m0;
    const size_t wrow_bytes = mmb_row_bytes<WTYPE>(K);
    const uint8_t * Wgb = Wg + (size_t)e * expert_bytes + (size_t)m0 * wrow_bytes;
    const uint8_t * Wub = Wu + (size_t)e * expert_bytes + (size_t)m0 * wrow_bytes;

    const int tid    = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm     = wave % WAVES_M, wn = wave / WAVES_M;
    const int row    = tid >> 1;
    const int half   = tid & 1;
    const bool w_act = (row < BM); // wave-uniform for BM=64, NT=256 (waves 0..3 true, waves 4..7 false)
    const bool wr_ok = (row < a_rows);
    const int  wr    = (w_act && wr_ok) ? row : 0;
    const uint8_t * Wg_r = Wgb + (size_t)wr * wrow_bytes;
    const uint8_t * Wu_r = Wub + (size_t)wr * wrow_bytes;

    uint4 gm, um, g0, u0, gqh, uqh;
    uint4 bst[B_ITEMS];
    int brow_c[B_ITEMS];
    uint32_t bvalid_mask = 0u;
#pragma unroll
    for (int i = 0; i < B_ITEMS; ++i) {
        const int c = tid + i * MMB_NT;
        const int col = c >> 3;
        const bool ok = col < cnt;
        if (ok) bvalid_mask |= (1u << i);
        brow_c[i] = ids_src[r0 + (ok ? col : (cnt - 1))];
    }

    int weight_ks = 0;
    auto load_regs = [&](const int ks) {
        weight_ks = ks;
        if (w_act) {
            if constexpr (WTYPE == 32 + GGML_TYPE_Q4_K) {
                const uint8_t * pg = Wg_r + (size_t)(ks >> 2) * sizeof(block_q4_K);
                const uint8_t * pu = Wu_r + (size_t)(ks >> 2) * sizeof(block_q4_K);
                gm = *(const uint4 *)pg; um = *(const uint4 *)pu;
                const int off = 16 + (ks & 3) * 32 + half * 16;
                g0 = *(const uint4 *)(pg + off); u0 = *(const uint4 *)(pu + off);
            } else if constexpr (WTYPE == 32 + GGML_TYPE_Q5_K) {
                const uint8_t * pg = Wg_r + (size_t)(ks >> 2) * sizeof(block_q5_K);
                const uint8_t * pu = Wu_r + (size_t)(ks >> 2) * sizeof(block_q5_K);
                gm  = *(const uint4 *)pg; um  = *(const uint4 *)pu;
                gqh = *(const uint4 *)(pg + 16 + half * 16);
                uqh = *(const uint4 *)(pu + 16 + half * 16);
                const int off = 48 + (ks & 3) * 32 + half * 16;
                g0  = *(const uint4 *)(pg + off); u0  = *(const uint4 *)(pu + off);
            }
        }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) {
            const int c = tid + i * MMB_NT; const int off = (c & 7) * 8;
            bst[i] = *(const uint4 *)(Xh + (size_t)brow_c[i] * K + ks * MMB_BK + off);
        }
    };

    auto store_lds = [&]() {
        const uint4 z = make_uint4(0, 0, 0, 0);
        if (w_act) {
            if (wr_ok) {
                if constexpr (WTYPE == 32 + GGML_TYPE_Q4_K) {
                    mmb_dq_q4k_slice<true>(g0, g0, gm, weight_ks & 3, (uint32_t *)(Ag + row * MMB_LDS_STRIDE), half);
                    mmb_dq_q4k_slice<true>(u0, u0, um, weight_ks & 3, (uint32_t *)(Au + row * MMB_LDS_STRIDE), half);
                } else if constexpr (WTYPE == 32 + GGML_TYPE_Q5_K) {
                    pao_p3_dq_q5k_half(g0, gqh, gm, weight_ks & 3, (uint32_t *)(Ag + row * MMB_LDS_STRIDE), half);
                    pao_p3_dq_q5k_half(u0, uqh, um, weight_ks & 3, (uint32_t *)(Au + row * MMB_LDS_STRIDE), half);
                }
            } else {
                uint4 * dg = (uint4 *)(Ag + row * MMB_LDS_STRIDE + half * 32);
                uint4 * du = (uint4 *)(Au + row * MMB_LDS_STRIDE + half * 32);
                dg[0] = z; dg[1] = z; dg[2] = z; dg[3] = z;
                du[0] = z; du[1] = z; du[2] = z; du[3] = z;
            }
        }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) {
            const int c = tid + i * MMB_NT;
            uint4 bv = bst[i];
            if (!(bvalid_mask & (1u << i))) bv = z;
            *(uint4 *)(Bs + (c >> 3) * MMB_LDS_STRIDE + (c & 7) * 8) = bv;
        }
    };

    v8f accg[TM][TN], accu[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int q = 0; q < 8; ++q) { accg[i][j][q] = 0.f; accu[i][j][q] = 0.f; }

    bool jact[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) jact[j] = (wn * WTN + j * 16) < cnt;

    const int nks = K / MMB_BK;
    load_regs(0); store_lds(); pao_d2_lds_bar();
    for (int ks = 0; ks < nks; ++ks) {
        if (ks + 1 < nks) load_regs(ks + 1);
#pragma unroll
        for (int kk = 0; kk < MMB_BK; kk += 16) {
            v16s ag[TM], au[TM], b[TN]; const int r = lane & 15;
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int off = (wm * WTM + i * 16 + r) * MMB_LDS_STRIDE + kk;
                ag[i] = __builtin_bit_cast(v16s, (uint4[2]){ *(const uint4 *)(Ag + off), *(const uint4 *)(Ag + off + 8) });
                au[i] = __builtin_bit_cast(v16s, (uint4[2]){ *(const uint4 *)(Au + off), *(const uint4 *)(Au + off + 8) });
            }
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                if (!jact[j]) continue;
                const uint16_t * p = Bs + (wn * WTN + j * 16 + r) * MMB_LDS_STRIDE + kk;
                b[j] = __builtin_bit_cast(v16s, (uint4[2]){ *(const uint4 *)p, *(const uint4 *)(p + 8) });
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    if (!jact[j]) continue;
                    accg[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], ag[i], accg[i][j]);
                    accu[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], au[i], accu[i][j]);
                }
        }
        pao_d2_lds_bar();
        if (ks + 1 < nks) { store_lds(); pao_d2_lds_bar(); }
    }

    float * stg = (float *)((BN * MMB_LDS_STRIDE * 2 >= (MMB_NT / 32) * 1024) ? Bs : Ag) + wave * 256;
    auto drow = [&](int idx) { return (idx < cnt) ? ids_dst[r0 + idx] : -1; };
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int ml = wm * WTM + i * 16; const bool ok = ml < a_rows;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            if (ok && jact[j]) {
                v8f v;
#pragma unroll
                for (int q = 0; q < 8; ++q) { v[q] = ggml_cuda_op_silu_single(accg[i][j][q]) * accu[i][j][q]; }
                pao_p3_store_tile<1>(v, stg, D, Dh, store_f32, M, drow, wn * WTN + j * 16, m0 + ml, lane);
            }
        }
    }
#endif
}

// Phase P8B routed GLU: all-256-thread split Wg (tid<128) / Wu (tid>=128) for Q6_K (46) & Q8_0 (1)
// Halves VGPR load pressure vs single-thread dual load -> SCR=0 B, gl0_inv=0, flat=0, 2 WGs/CU
template <int BM, int BN, int WTM, int WTN, int WTYPE>
__global__ void __launch_bounds__(MMB_NT, 2)
pao_p8b_routed_glu_split_kernel(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu, const size_t expert_bytes,
        const uint16_t * __restrict__ Xh, float * __restrict__ D, uint16_t * __restrict__ Dh, const bool store_f32,
        const int32_t * __restrict__ ids_src, const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ bounds,
        const uint32_t * __restrict__ desc, const int M, const int K) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    NO_DEVICE_CODE;
#else
    static_assert(BM == 64 && MMB_NT == 256, "pao_p8b_routed_glu_split_kernel assumes BM=64, NT=256");
    constexpr int WAVES_M = BM / WTM, TM = WTM / 16, TN = WTN / 16;
    constexpr int B_ITEMS = (BN * 8) / MMB_NT;
    __shared__ __align__(16) uint16_t Ag[BM * MMB_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Au[BM * MMB_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Bs[BN * MMB_LDS_STRIDE];

    const uint32_t dsc = desc[blockIdx.y];
    if (dsc == UINT32_MAX) return;
    const int e  = dsc & 0xffff, jt = dsc >> 16;
    const int r0 = bounds[e] + jt * BN, cnt = bounds[e + 1] - r0;
    if (cnt <= 0) return;
    const int m0 = blockIdx.x * BM;
    const int a_rows = M - m0;
    const size_t wrow_bytes = mmb_row_bytes<WTYPE>(K);
    const uint8_t * Wgb = Wg + (size_t)e * expert_bytes + (size_t)m0 * wrow_bytes;
    const uint8_t * Wub = Wu + (size_t)e * expert_bytes + (size_t)m0 * wrow_bytes;

    const int tid    = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm     = wave % WAVES_M, wn = wave / WAVES_M;
    const bool is_u  = (tid >= 128); // wave-uniform: waves 0..3 -> Wg/Ag, waves 4..7 -> Wu/Au
    const int sp_row = (tid & 127) >> 1;
    const int half   = tid & 1;
    const bool sp_ok = (sp_row < a_rows);
    const uint8_t * W_r = (is_u ? Wub : Wgb) + (size_t)(sp_ok ? sp_row : 0) * wrow_bytes;

    uint4 reg_q0, reg_q1, reg_qh0, reg_qh1;
    uint32_t reg_scd = 0u;
    uint4 bst[B_ITEMS];
    int brow_c[B_ITEMS];
    uint32_t bvalid_mask = 0u;
#pragma unroll
    for (int i = 0; i < B_ITEMS; ++i) {
        const int c = tid + i * MMB_NT;
        const int col = c >> 3;
        const bool ok = col < cnt;
        if (ok) bvalid_mask |= (1u << i);
        brow_c[i] = ids_src[r0 + (ok ? col : (cnt - 1))];
    }

    int weight_ks = 0;
    auto load_regs = [&](const int ks) {
        weight_ks = ks;
        if constexpr (WTYPE == 32 + GGML_TYPE_Q6_K) {
            const uint8_t * p = W_r + (size_t)(ks >> 2) * sizeof(block_q6_K);
            const int slice = ks & 3, ip = slice >> 1, sub = slice & 1;
            reg_q0  = pao_p3_ld_u4_unaligned(p + 64 * ip + 32 * half);
            reg_q1  = pao_p3_ld_u4_unaligned(p + 64 * ip + 32 * half + 16);
            reg_qh0 = pao_p3_ld_u4_unaligned(p + 128 + 32 * ip);
            reg_qh1 = pao_p3_ld_u4_unaligned(p + 128 + 32 * ip + 16);
            const int sc_i = 8 * ip + 4 * sub + 2 * half;
            const uint32_t s0 = (uint32_t)p[192 + sc_i];
            const uint32_t s1 = (uint32_t)p[192 + sc_i + 1];
            uint16_t dh16; memcpy(&dh16, p + 208, 2);
            reg_scd = s0 | (s1 << 8) | ((uint32_t)dh16 << 16);
        } else if constexpr (WTYPE == 1) {
            const uint8_t * p = W_r + (size_t)ks * 68 + half * 34;
            uint16_t dh16; memcpy(&dh16, p, 2);
            reg_scd = (uint32_t)dh16;
            reg_q0  = pao_p3_ld_u4_unaligned(p + 2);
            reg_q1  = pao_p3_ld_u4_unaligned(p + 18);
        }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) {
            const int c = tid + i * MMB_NT; const int off = (c & 7) * 8;
            bst[i] = *(const uint4 *)(Xh + (size_t)brow_c[i] * K + ks * MMB_BK + off);
        }
    };

    auto store_lds = [&]() {
        const uint4 z = make_uint4(0, 0, 0, 0);
        auto emit_a = [&](uint16_t * Abuf) {
            if (sp_ok) {
                if constexpr (WTYPE == 32 + GGML_TYPE_Q6_K) {
                    pao_p3_dq_q6k_half(reg_q0, reg_q1, reg_qh0, reg_qh1, reg_scd, weight_ks & 3, (uint32_t *)(Abuf + sp_row * MMB_LDS_STRIDE), half);
                } else if constexpr (WTYPE == 1) {
                    pao_p3_dq_q8_0_half(reg_q0, reg_q1, reg_scd, (uint32_t *)(Abuf + sp_row * MMB_LDS_STRIDE), half);
                }
            } else {
                uint4 * da = (uint4 *)(Abuf + sp_row * MMB_LDS_STRIDE + half * 32);
                da[0] = z; da[1] = z; da[2] = z; da[3] = z;
            }
        };
        if (is_u) emit_a(Au);
        else      emit_a(Ag);
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) {
            const int c = tid + i * MMB_NT;
            uint4 bv = bst[i];
            if (!(bvalid_mask & (1u << i))) bv = z;
            *(uint4 *)(Bs + (c >> 3) * MMB_LDS_STRIDE + (c & 7) * 8) = bv;
        }
    };

    v8f accg[TM][TN], accu[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int q = 0; q < 8; ++q) { accg[i][j][q] = 0.f; accu[i][j][q] = 0.f; }

    bool jact[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) jact[j] = (wn * WTN + j * 16) < cnt;

    const int nks = K / MMB_BK;
    load_regs(0); store_lds(); pao_d2_lds_bar();
    for (int ks = 0; ks < nks; ++ks) {
        if (ks + 1 < nks) load_regs(ks + 1);
#pragma unroll
        for (int kk = 0; kk < MMB_BK; kk += 16) {
            v16s ag[TM], au[TM], b[TN]; const int r = lane & 15;
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int off = (wm * WTM + i * 16 + r) * MMB_LDS_STRIDE + kk;
                ag[i] = __builtin_bit_cast(v16s, (uint4[2]){ *(const uint4 *)(Ag + off), *(const uint4 *)(Ag + off + 8) });
                au[i] = __builtin_bit_cast(v16s, (uint4[2]){ *(const uint4 *)(Au + off), *(const uint4 *)(Au + off + 8) });
            }
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                if (!jact[j]) continue;
                const uint16_t * p = Bs + (wn * WTN + j * 16 + r) * MMB_LDS_STRIDE + kk;
                b[j] = __builtin_bit_cast(v16s, (uint4[2]){ *(const uint4 *)p, *(const uint4 *)(p + 8) });
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    if (!jact[j]) continue;
                    accg[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], ag[i], accg[i][j]);
                    accu[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], au[i], accu[i][j]);
                }
        }
        pao_d2_lds_bar();
        if (ks + 1 < nks) { store_lds(); pao_d2_lds_bar(); }
    }

    float * stg = (float *)((BN * MMB_LDS_STRIDE * 2 >= (MMB_NT / 32) * 1024) ? Bs : Ag) + wave * 256;
    auto drow = [&](int idx) { return (idx < cnt) ? ids_dst[r0 + idx] : -1; };
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int ml = wm * WTM + i * 16; const bool ok = ml < a_rows;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            if (ok && jact[j]) {
                v8f v;
#pragma unroll
                for (int q = 0; q < 8; ++q) { v[q] = ggml_cuda_op_silu_single(accg[i][j][q]) * accu[i][j][q]; }
                pao_p3_store_tile<1>(v, stg, D, Dh, store_f32, M, drow, wn * WTN + j * 16, m0 + ml, lane);
            }
        }
    }
#endif
}

template <int BM, int BN, int WTM, int WTN, int WTYPE = 0>
__global__ void __launch_bounds__(MMB_NT, 2)
mmb_routed_kernel(const uint8_t * __restrict__ W, const size_t expert_bytes, const uint16_t * __restrict__ Xh, float * __restrict__ D,
        uint16_t * __restrict__ Dh, const bool store_f32,
        const int32_t * __restrict__ ids_src, const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ bounds,
        const uint32_t * __restrict__ desc, const int M, const int K) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    NO_DEVICE_CODE; // WMMA kernels are RDNA3-only; the host gate keeps other devices off this path
#else
    __shared__ __align__(16) uint16_t As[BM * MMB_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Bs[BN * MMB_LDS_STRIDE];
    const uint32_t dsc = desc[blockIdx.y];
    if (dsc == UINT32_MAX) return;   // uniform across the block, before any barrier
    const int e = dsc & 0xffff, jt = dsc >> 16;
    const int r0 = bounds[e] + jt * BN, cnt = bounds[e + 1] - r0;
    const int m0 = blockIdx.x * BM;
    const size_t wrow_bytes = mmb_row_bytes<WTYPE>(K);
    mmb_tile_gemm<BM, BN, WTM, WTN, WTYPE, true>(W + (size_t)e * expert_bytes + (size_t)m0 * wrow_bytes, wrow_bytes, M - m0, Xh, K,
        [&](int i) { return (i < cnt) ? ids_src[r0 + i] : -1; }, D, Dh, store_f32, M, [&](int i) { return (i < cnt) ? ids_dst[r0 + i] : -1; }, m0, cnt, As, Bs);
#endif
}

template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool Q4K_HALF, typename XRowFn, typename DRowFn>
__device__ __forceinline__ void mmb_tile_gemm_glu(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu, const size_t wrow_bytes, const int a_rows,
        const uint16_t * __restrict__ Xh, const int K, XRowFn xrow, float * __restrict__ D, uint16_t * __restrict__ Dh, const bool store_f32, const int M, DRowFn drow, const int m0,
        const int n_cols, uint16_t * Ag, uint16_t * Au, uint16_t * Bs) {
    constexpr int WAVES_M = BM / WTM, TM = WTM / 16, TN = WTN / 16;
    constexpr int A_ITEMS = (BM + MMB_NT - 1) / MMB_NT;
    constexpr int B_ITEMS = (BN * 8) / MMB_NT;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave % WAVES_M, wn = wave / WAVES_M;
    uint4 g0[A_ITEMS], g1[A_ITEMS], u0[A_ITEMS], u1[A_ITEMS]; uint32_t g2[A_ITEMS], u2[A_ITEMS];
    uint4 gm[A_ITEMS], um[A_ITEMS];
    uint4 bst[B_ITEMS];
    int brow[B_ITEMS];
#pragma unroll
    for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; brow[i] = xrow(c >> 3); }
    // IQ3_S: prefetch the per-lane block fields into registers during the WMMA loop (8 lanes per row, 8 weights per lane),
    // grid table in LDS; decode in store_lds. Same fp32 arithmetic as dequantize_iq3_s -> bit-identical.
    constexpr bool IQ3 = WTYPE == 32 + GGML_TYPE_IQ3_S;
    constexpr int Q3R = IQ3 ? (BM * 8) / MMB_NT : 1;
    uint32_t q3g[Q3R][2], q3u[Q3R][2];
    __shared__ uint32_t q3grid[IQ3 ? 512 : 1];
    if constexpr (IQ3) { for (int i = tid; i < 512; i += MMB_NT) q3grid[i] = iq3s_grid[i]; }
    // IQ2_XXS (6u A2): same register prefetch for the 2-bit experts. Per lane and row: the 32-bit sign/scale word of its
    // 32-weight group and (d | grid index << 16); the grid table stays in global memory (an LDS copy would add 2 KiB per block).
    constexpr bool IQ2X = WTYPE == 32 + GGML_TYPE_IQ2_XXS;
    constexpr int Q2R = IQ2X ? (BM * 8) / MMB_NT : 1;
    const bool q2pf = IQ2X && mmb_iq2xxs_pf_dev;
    uint32_t q2g[Q2R][2], q2u[Q2R][2];
    constexpr bool IQ4X = WTYPE == 32 + GGML_TYPE_IQ4_XS;
    constexpr int Q4R = IQ4X ? (BM * 8) / MMB_NT : 1;
    const bool q4pf = IQ4X && mmb_iq4xs_pf_dev;
    uint32_t q4g[Q4R][2], q4u[Q4R][2];
    int weight_ks = 0;
    auto load_regs = [&](const int ks) {
        weight_ks = ks;
        if constexpr (IQ3) {
            const int l8 = tid & 7, sub = l8 & 1, il = l8 >> 1, ib = ((ks * MMB_BK) % QK_K) / 32 + sub;
#pragma unroll
            for (int r = 0; r < Q3R; ++r) {
                const int row = (tid >> 3) + r * (MMB_NT / 8);
                if (row < a_rows) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const block_iq3_s * x = (const block_iq3_s *)((h ? Wu : Wg) + (size_t)row * wrow_bytes) + (ks * MMB_BK) / QK_K;
                        const uint32_t q2 = *(const uint16_t *)(x->qs + 8 * ib + 2 * il);
                        const uint32_t w0 = q2 | ((uint32_t)x->qh[ib] << 16) | ((uint32_t)x->signs[4 * ib + il] << 24);
                        const uint32_t w1 = (uint32_t)*(const uint16_t *)&x->d | ((uint32_t)((x->scales[ib / 2] >> 4 * (ib % 2)) & 0xf) << 16);
                        if (h) { q3u[r][0] = w0; q3u[r][1] = w1; } else { q3g[r][0] = w0; q3g[r][1] = w1; }
                    }
                } else { q3g[r][0] = q3g[r][1] = q3u[r][0] = q3u[r][1] = 0u; } // d = 0 -> zero rows (never stored)
            }
        }
        if constexpr (IQ2X) {
            if (q2pf) {
                // lane -> (il = l8>>1, ib = ib0 + (l8&1)): the 6s one-group-per-lane mapping; ib0 = 2 * (ks & 3), block ks >> 2
                const int l8 = tid & 7, il = l8 >> 1, ib = 2 * (ks & 3) + (l8 & 1);
#pragma unroll
                for (int r = 0; r < Q2R; ++r) {
                    const int row = (tid >> 3) + r * (MMB_NT / 8);
                    if (row < a_rows) {
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const block_iq2_xxs * x = (const block_iq2_xxs *)((h ? Wu : Wg) + (size_t)row * wrow_bytes) + (ks >> 2);
                            const uint16_t * q2 = x->qs + 4 * ib;
                            const uint32_t w0 = (uint32_t) q2[2] | ((uint32_t) q2[3] << 16);
                            const uint32_t w1 = (uint32_t) *(const uint16_t *)&x->d | ((uint32_t) ((const uint8_t *) q2)[il] << 16);
                            if (h) { q2u[r][0] = w0; q2u[r][1] = w1; } else { q2g[r][0] = w0; q2g[r][1] = w1; }
                        }
                    } else { q2g[r][0] = q2g[r][1] = q2u[r][0] = q2u[r][1] = 0u; }
                }
            }
        }
        if constexpr (IQ4X) {
            if (q4pf) {
                const int l8 = tid & 7, sub = l8 & 1, il = l8 >> 1, ib = 2 * (ks & 3) + sub;
#pragma unroll
                for (int r = 0; r < Q4R; ++r) {
                    const int row = (tid >> 3) + r * (MMB_NT / 8);
                    if (row < a_rows) {
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const block_iq4_xs * x = (const block_iq4_xs *)((h ? Wu : Wg) + (size_t)row * wrow_bytes) + (ks >> 2);
                            const uint2 hdr = *(const uint2 *) x;
                            const uint32_t ls = ((hdr.y >> (4 * ib)) & 0xfu) | (((hdr.x >> (16 + 2 * ib)) & 3u) << 4);
                            const uint32_t w0 = *(const uint32_t *)(x->qs + 16 * ib + 4 * il);
                            const uint32_t w1 = (hdr.x & 0xffffu) | (ls << 16);
                            if (h) { q4u[r][0] = w0; q4u[r][1] = w1; } else { q4g[r][0] = w0; q4g[r][1] = w1; }
                        }
                    } else { q4g[r][0] = q4g[r][1] = q4u[r][0] = q4u[r][1] = 0u; }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < A_ITEMS; ++i) {
            const int row = Q4K_HALF ? (tid + i * MMB_NT) / 2 : tid + i * MMB_NT;
            if constexpr (WTYPE == 0) {
            if (row < BM && row < a_rows) {
                const uint8_t * pg = Wg + (size_t)row * wrow_bytes + (size_t)ks * 36;
                const uint8_t * pu = Wu + (size_t)row * wrow_bytes + (size_t)ks * 36;
                g0[i] = *(const uint4 *)(pg); g1[i] = *(const uint4 *)(pg + 16); g2[i] = *(const uint32_t *)(pg + 32);
                u0[i] = *(const uint4 *)(pu); u1[i] = *(const uint4 *)(pu + 16); u2[i] = *(const uint32_t *)(pu + 32);
            } else { g0[i] = g1[i] = u0[i] = u1[i] = make_uint4(0,0,0,0); g2[i] = u2[i] = 0; }
            } else if constexpr (WTYPE == 32 + GGML_TYPE_Q4_K) {
                if (row < BM && row < a_rows) {
                    const uint8_t * pg = Wg + (size_t)row * wrow_bytes + (size_t)(ks / 4) * sizeof(block_q4_K);
                    const uint8_t * pu = Wu + (size_t)row * wrow_bytes + (size_t)(ks / 4) * sizeof(block_q4_K);
                    gm[i] = *(const uint4 *)pg; um[i] = *(const uint4 *)pu;
                    const int offset = 16 + (ks & 3) * 32 + (Q4K_HALF ? (tid & 1) * 16 : 0);
                    g0[i] = *(const uint4 *)(pg + offset); u0[i] = *(const uint4 *)(pu + offset);
                    if constexpr (!Q4K_HALF) {
                        g1[i] = *(const uint4 *)(pg + offset + 16); u1[i] = *(const uint4 *)(pu + offset + 16);
                    }
                } else { gm[i] = um[i] = g0[i] = g1[i] = u0[i] = u1[i] = make_uint4(0,0,0,0); }
            }
        }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) {
            const int c = tid + i * MMB_NT; const int off = (c & 7) * 8;
            bst[i] = (brow[i] >= 0) ? *(const uint4 *)(Xh + (size_t)brow[i] * K + ks * MMB_BK + off) : make_uint4(0,0,0,0);
        }
    };
    auto store_lds = [&]() {
        if constexpr (IQ3) {
            const int l8 = tid & 7, sub = l8 & 1, il = l8 >> 1;
#pragma unroll
            for (int r = 0; r < Q3R; ++r) {
                const int row = (tid >> 3) + r * (MMB_NT / 8);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    // branchless (padding rows decode to zero); d * grid is exact in fp32, rounded to bf16 (RNE) and packed
                    // with one v_perm per pair; the signs are applied after packing as an XOR of the bf16 sign bits
                    // (RNE is sign-symmetric: bf16(-v) == bf16(v) ^ 0x8000), bit-identical to dequantize_iq3_s
                    const uint32_t w0 = h ? q3u[r][0] : q3g[r][0], w1 = h ? q3u[r][1] : q3g[r][1];
                    const uint32_t qh = (w0 >> 16) & 0xff, sg = w0 >> 24;
                    const uint32_t g1 = q3grid[(w0 & 0xff) | ((qh << (8 - 2 * il)) & 256)];
                    const uint32_t g2 = q3grid[((w0 >> 8) & 0xff) | ((qh << (7 - 2 * il)) & 256)];
                    const float d = __half2float(__ushort_as_half((unsigned short)(w1 & 0xffff))) * (1 + 2 * (int)(w1 >> 16));
                    auto rb = [](const float x) { const uint32_t u = __float_as_uint(x); return u + 0x7fffu + ((u >> 16) & 1u); };
                    auto pk = [&](const uint32_t g, const int j) {
                        return __builtin_amdgcn_perm(rb(d * (float)((g >> (8 * j + 8)) & 0xff)), rb(d * (float)((g >> (8 * j)) & 0xff)), 0x07060302u); };
                    uint4 o;
                    o.x = pk(g1, 0) ^ ((sg &  1u) << 15 | (sg &   2u) << 30);
                    o.y = pk(g1, 2) ^ ((sg &  4u) << 13 | (sg &   8u) << 28);
                    o.z = pk(g2, 0) ^ ((sg & 16u) << 11 | (sg &  32u) << 26);
                    o.w = pk(g2, 2) ^ ((sg & 64u) <<  9 | (sg & 128u) << 24);
                    *(uint4 *)((h ? Au : Ag) + row * MMB_LDS_STRIDE + 32 * sub + 8 * il) = o;
                }
            }
        } else if constexpr (WTYPE != 0 && WTYPE != 32 + GGML_TYPE_Q4_K) {
            if (IQ2X && q2pf) {
                // decode the prefetched fields: d * grid[j] * (+-1) in FP32, then RNE to bf16 (mmb_pack2 == mmb_f2bf per half),
                // the expression and order of dequantize_iq2_xxs -> bit-identical tiles; padding rows store zeros like
                // mmb_load_quant_tile
                const int l8 = tid & 7, sub = l8 & 1, il = l8 >> 1;
#pragma unroll
                for (int r = 0; r < Q2R; ++r) {
                    const int row = (tid >> 3) + r * (MMB_NT / 8);
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint32_t w0 = h ? q2u[r][0] : q2g[r][0], w1 = h ? q2u[r][1] : q2g[r][1];
                        const float d = __half2float(__ushort_as_half((unsigned short)(w1 & 0xffff))) * (0.5f + (w0 >> 28)) * 0.25f;
                        const uint8_t * grid = (const uint8_t *)(iq2xxs_grid + (w1 >> 16));
                        const uint8_t signs = ksigns_iq2xs[(w0 >> 7 * il) & 127];
                        float v[8];
#pragma unroll
                        for (int j = 0; j < 8; ++j) v[j] = d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                        uint4 o;
                        o.x = mmb_pack2(v[0], v[1]); o.y = mmb_pack2(v[2], v[3]); o.z = mmb_pack2(v[4], v[5]); o.w = mmb_pack2(v[6], v[7]);
                        if (row >= a_rows) o = make_uint4(0, 0, 0, 0);
                        if (row < BM) *(uint4 *)((h ? Au : Ag) + row * MMB_LDS_STRIDE + 32 * sub + 8 * il) = o;
                    }
                }
            } else if (IQ4X && q4pf) {
                const int l8 = tid & 7, sub = l8 & 1, il = l8 >> 1;
#pragma unroll
                for (int r = 0; r < Q4R; ++r) {
                    const int row = (tid >> 3) + r * (MMB_NT / 8);
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        uint16_t * dst_lo = (h ? Au : Ag) + row * MMB_LDS_STRIDE + 32 * sub + 4 * il;
                        uint16_t * dst_hi = dst_lo + 16;
                        if (row < a_rows) {
                            const uint32_t w0 = h ? q4u[r][0] : q4g[r][0], w1 = h ? q4u[r][1] : q4g[r][1];
                            const float d = __half2float(__ushort_as_half((unsigned short)(w1 & 0xffffu))) * (float)((int)(w1 >> 16) - 32);
                            mmb_iq4xs_decode8(w0, d, dst_lo, dst_hi);
                        } else if (row < BM) {
                            *(uint2 *)dst_lo = make_uint2(0, 0);
                            *(uint2 *)dst_hi = make_uint2(0, 0);
                        }
                    }
                }
            } else {
                constexpr int LOAD_TYPE = WTYPE == 1 ? 32 + GGML_TYPE_Q8_0 : WTYPE;
                mmb_load_quant_tile<LOAD_TYPE, BM, MMB_LDS_STRIDE>(Wg, wrow_bytes, a_rows, weight_ks, Ag);
                mmb_load_quant_tile<LOAD_TYPE, BM, MMB_LDS_STRIDE>(Wu, wrow_bytes, a_rows, weight_ks, Au);
            }
        }

#pragma unroll
        for (int i = 0; i < A_ITEMS; ++i) {
            const int row = Q4K_HALF ? (tid + i * MMB_NT) / 2 : tid + i * MMB_NT;
            if (row < BM) {
                if constexpr (WTYPE == 0) {
                    mmb_dq_row36(g0[i], g1[i], g2[i], (uint32_t *)(Ag + row * MMB_LDS_STRIDE));
                    mmb_dq_row36(u0[i], u1[i], u2[i], (uint32_t *)(Au + row * MMB_LDS_STRIDE));
                } else if constexpr (WTYPE == 32 + GGML_TYPE_Q4_K) {
                    mmb_dq_q4k_slice<Q4K_HALF>(g0[i], Q4K_HALF ? g0[i] : g1[i], gm[i], weight_ks & 3, (uint32_t *)(Ag + row * MMB_LDS_STRIDE), tid & 1);
                    mmb_dq_q4k_slice<Q4K_HALF>(u0[i], Q4K_HALF ? u0[i] : u1[i], um[i], weight_ks & 3, (uint32_t *)(Au + row * MMB_LDS_STRIDE), tid & 1);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; *(uint4 *)(Bs + (c >> 3) * MMB_LDS_STRIDE + (c & 7) * 8) = bst[i]; }
    };
    v8f accg[TM][TN], accu[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) { accg[i][j][e] = 0.f; accu[i][j][e] = 0.f; }
    bool jact[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) jact[j] = !TAIL || (wn * WTN + j * 16) < n_cols;
    const int nks = K / MMB_BK;
    load_regs(0); if constexpr (IQ3) __syncthreads(); store_lds(); __syncthreads();
    for (int ks = 0; ks < nks; ++ks) {
        if (ks + 1 < nks) load_regs(ks + 1);
#pragma unroll
        for (int kk = 0; kk < MMB_BK; kk += 16) {
            v16s ag[TM], au[TM], b[TN]; const int r = lane & 15;
#pragma unroll
            for (int i = 0; i < TM; ++i) { const int off = (wm * WTM + i * 16 + r) * MMB_LDS_STRIDE + kk;
                ag[i] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Ag + off), *(const uint4 *)(Ag + off + 8)});
                au[i] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Au + off), *(const uint4 *)(Au + off + 8)}); }
#pragma unroll
            for (int j = 0; j < TN; ++j) { if constexpr (TAIL) { if (!jact[j]) continue; } const uint16_t * p = Bs + (wn * WTN + j * 16 + r) * MMB_LDS_STRIDE + kk;
                b[j] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)p, *(const uint4 *)(p + 8)}); }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    if constexpr (TAIL) { if (!jact[j]) continue; }
                    accg[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], ag[i], accg[i][j]);
                    accu[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], au[i], accu[i][j]);
                }
        }
        __syncthreads();
        if (ks + 1 < nks) store_lds();
        __syncthreads();
    }
    float * stg = (float *)((BN * MMB_LDS_STRIDE * 2 >= MMB_NT / 32 * 1024) ? Bs : Ag) + wave * 256;
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int ml = wm * WTM + i * 16; const bool ok = ml < a_rows;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            if (ok && jact[j]) {
                v8f v;
#pragma unroll
                for (int e = 0; e < 8; ++e) { v[e] = ggml_cuda_op_silu_single(accg[i][j][e]) * accu[i][j][e]; }
                mmb_store_tile(v, stg, D, Dh, store_f32, M, drow, wn * WTN + j * 16, m0 + ml, lane);
            } else { __syncthreads(); __syncthreads(); }
        }
    }
}

template <int BM, int BN, int WTM, int WTN, int WTYPE = 0, bool Q4K_HALF = false>
__global__ void __launch_bounds__(MMB_NT, 2)
mmb_routed_glu_kernel(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu, const size_t expert_bytes, const uint16_t * __restrict__ Xh,
        float * __restrict__ D, uint16_t * __restrict__ Dh, const bool store_f32,
        const int32_t * __restrict__ ids_src, const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ bounds,
        const uint32_t * __restrict__ desc, const int M, const int K) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    NO_DEVICE_CODE; // WMMA kernels are RDNA3-only; the host gate keeps other devices off this path
#else
    __shared__ __align__(16) uint16_t Ag[BM * MMB_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Au[BM * MMB_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Bs[BN * MMB_LDS_STRIDE];
    const uint32_t dsc = desc[blockIdx.y];
    if (dsc == UINT32_MAX) return;
    const int e = dsc & 0xffff, jt = dsc >> 16;
    const int r0 = bounds[e] + jt * BN, cnt = bounds[e + 1] - r0;
    const int m0 = blockIdx.x * BM;
    const size_t wrow_bytes = mmb_row_bytes<WTYPE>(K);
    mmb_tile_gemm_glu<BM, BN, WTM, WTN, WTYPE, true, Q4K_HALF>(Wg + (size_t)e * expert_bytes + (size_t)m0 * wrow_bytes, Wu + (size_t)e * expert_bytes + (size_t)m0 * wrow_bytes, wrow_bytes, M - m0, Xh, K,
        [&](int i) { return (i < cnt) ? ids_src[r0 + i] : -1; }, D, Dh, store_f32, M, [&](int i) { return (i < cnt) ? ids_dst[r0 + i] : -1; }, m0, cnt, Ag, Au, Bs);
#endif
}

// F32 x F32 -> F32 GEMM on WMMA: operands split into F16 hi + lo at tile load; TWO: Xhi*Whi + Xlo*Whi, !TWO adds Xhi*Wlo, !XSPLIT keeps only Xhi*Whi.
__device__ __forceinline__ void mmb_split2(float x, uint16_t & hi, uint16_t & lo) {
    hi = __builtin_bit_cast(uint16_t, (_Float16) x); lo = __builtin_bit_cast(uint16_t, (_Float16) (x - (float) __builtin_bit_cast(_Float16, hi)));
}
// EPI == 1 (qwen4exp QSA indexer scorer): the T columns are (query, head) pairs with 4 heads, and D is [M, T/4] with
// D[q*M + m] = ((relu(h0) + relu(h1)) + relu(h2)) + relu(h3) (+ log(step(float(tails[q]) - float(starts[m]))) when
// tails != nullptr): the exact expression the separate GEMM, idx_relu_sum and visibility chain evaluate.
template <int BM, int BN, int WTM, int WTN, bool TWO, bool XSPLIT, int EPI = 0>
__global__ void __launch_bounds__(MMB_NT, 2)
mmb_f32split_kernel(const float * __restrict__ W, const float * __restrict__ X, float * __restrict__ D, const int M, const int K, const int T,
        const float * __restrict__ W2 = nullptr, float * __restrict__ D2 = nullptr, const int M1 = 0,
        const int32_t * __restrict__ tails = nullptr, const int32_t * __restrict__ starts = nullptr) {
    // W2 != nullptr: two GEMMs on the same X, rows [0, M1) from W -> D (ld M1) and rows [M1, M) from W2 -> D2 (ld M - M1)
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    // WMMA (wave32, 16x16x16 bf16/f16 into f32) exists only on RDNA3; the host gate keeps other devices off this path
    NO_DEVICE_CODE;
#else
    constexpr int BKs = 32, LS = BKs + 8, WAVES_M = BM / WTM, TM = WTM / 16, TN = WTN / 16;
    static_assert(WAVES_M * (BN / WTN) * 32 == MMB_NT, "tile must use every wave");
    __shared__ __align__(16) uint16_t Ah[BM * LS], Al[TWO ? 8 : BM * LS], Bh[BN * LS], Bl[XSPLIT ? BN * LS : 8];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, wm = wave % WAVES_M, wn = wave / WAVES_M;
    const int m0 = blockIdx.x * BM, t0 = blockIdx.y * BN;
    v8f acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.f;
    constexpr int A_CH = BM * BKs / 4, B_CH = BN * BKs / 4;
    // one register stage: the next K slice is fetched while the current one is multiplied (unguarded loads with
    // clamped rows, zeroed at the LDS store: a divergent guard would make the compiler drain them at the join)
    constexpr int A_IT = (A_CH + MMB_NT - 1) / MMB_NT, B_IT = (B_CH + MMB_NT - 1) / MMB_NT;
    static_assert(A_CH % MMB_NT == 0 && B_CH % MMB_NT == 0, "f32split staging assumes whole passes");
    float4 ra[A_IT], rb[B_IT];
    auto gload = [&](const int k0) {
#pragma unroll
        for (int i = 0; i < A_IT; ++i) { const int idx = tid + i * MMB_NT, row = idx >> 3, c4 = (idx & 7) * 4;
            const int gr = min(m0 + row, M - 1);
            const float * wr = (W2 && gr >= M1) ? W2 + (size_t) (gr - M1) * K : W + (size_t) gr * K;
            ra[i] = *(const float4 *)(wr + k0 + c4); }
#pragma unroll
        for (int i = 0; i < B_IT; ++i) { const int idx = tid + i * MMB_NT, row = idx >> 3, c4 = (idx & 7) * 4;
            rb[i] = *(const float4 *)(X + (size_t) min(t0 + row, T - 1) * K + k0 + c4); }
    };
    auto lstore = [&]() {
#pragma unroll
        for (int i = 0; i < A_IT; ++i) { const int idx = tid + i * MMB_NT, row = idx >> 3, c4 = (idx & 7) * 4;
            const float4 v = m0 + row < M ? ra[i] : make_float4(0.f,0.f,0.f,0.f);
            uint16_t h[4], l[4]; mmb_split2(v.x,h[0],l[0]); mmb_split2(v.y,h[1],l[1]); mmb_split2(v.z,h[2],l[2]); mmb_split2(v.w,h[3],l[3]);
            *(uint2 *)(Ah + row * LS + c4) = make_uint2((uint32_t)h[0] | ((uint32_t)h[1] << 16), (uint32_t)h[2] | ((uint32_t)h[3] << 16));
            if constexpr (!TWO) *(uint2 *)(Al + row * LS + c4) = make_uint2((uint32_t)l[0] | ((uint32_t)l[1] << 16), (uint32_t)l[2] | ((uint32_t)l[3] << 16)); }
#pragma unroll
        for (int i = 0; i < B_IT; ++i) { const int idx = tid + i * MMB_NT, row = idx >> 3, c4 = (idx & 7) * 4;
            const float4 v = t0 + row < T ? rb[i] : make_float4(0.f,0.f,0.f,0.f);
            uint16_t h[4], l[4]; mmb_split2(v.x,h[0],l[0]); mmb_split2(v.y,h[1],l[1]); mmb_split2(v.z,h[2],l[2]); mmb_split2(v.w,h[3],l[3]);
            *(uint2 *)(Bh + row * LS + c4) = make_uint2((uint32_t)h[0] | ((uint32_t)h[1] << 16), (uint32_t)h[2] | ((uint32_t)h[3] << 16));
            if constexpr (XSPLIT) *(uint2 *)(Bl + row * LS + c4) = make_uint2((uint32_t)l[0] | ((uint32_t)l[1] << 16), (uint32_t)l[2] | ((uint32_t)l[3] << 16)); }
    };
    gload(0);
    for (int k0 = 0; k0 < K; k0 += BKs) {
        lstore();
        __syncthreads();
        gload(min(k0 + BKs, K - BKs));
        const int r = lane & 15;
#pragma unroll
        for (int kk = 0; kk < BKs; kk += 16) {
            v16s ah[TM], al[TM], bh[TN], bl[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) { const int off = (wm * WTM + i * 16 + r) * LS + kk;
                ah[i] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Ah + off), *(const uint4 *)(Ah + off + 8)});
                if constexpr (!TWO) al[i] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Al + off), *(const uint4 *)(Al + off + 8)}); }
#pragma unroll
            for (int j = 0; j < TN; ++j) { const int off = (wn * WTN + j * 16 + r) * LS + kk;
                bh[j] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Bh + off), *(const uint4 *)(Bh + off + 8)});
                if constexpr (XSPLIT) bl[j] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Bl + off), *(const uint4 *)(Bl + off + 8)}); }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(bh[j], ah[i], acc[i][j]);
                    if constexpr (XSPLIT) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(bl[j], ah[i], acc[i][j]);
                    if constexpr (!TWO) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(bh[j], al[i], acc[i][j]);
                }
        }
        __syncthreads();
    }
    const int cm = lane & 15, cn = lane >> 4;
    if constexpr (EPI == 1) {
        // lane holds t = base + 4p + cn (e = 2p) and base + 4p + 2 + cn (e = 2p + 1): heads cn and 2 + cn of query
        // base/4 + p; lane ^ 16 holds the other two heads of the same (m, query). The shuffles run on every lane.
        const int Q = T >> 2;
#pragma unroll
        for (int i = 0; i < TM; ++i) { const int m = m0 + wm * WTM + i * 16 + cm;
            const float sm = (tails && m < M) ? (float) starts[m] : 0.0f;
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                float o[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) o[e] = __shfl_xor(acc[i][j][e], 16, 32);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float h0 = cn == 0 ? acc[i][j][2 * p]     : o[2 * p];
                    const float h1 = cn == 0 ? o[2 * p]             : acc[i][j][2 * p];
                    const float h2 = cn == 0 ? acc[i][j][2 * p + 1] : o[2 * p + 1];
                    const float h3 = cn == 0 ? o[2 * p + 1]         : acc[i][j][2 * p + 1];
                    float s = fmaxf(h0, 0.0f);
                    s = s + fmaxf(h1, 0.0f);
                    s = s + fmaxf(h2, 0.0f);
                    s = s + fmaxf(h3, 0.0f);
                    const int q = ((t0 + wn * WTN + j * 16) >> 2) + p;
                    if ((p >> 1) == cn && m < M && q < Q) {
                        if (tails) {
                            const float d    = (float) tails[q] - sm;
                            const float step = d > 0.0f;
                            s = s + logf(step);
                        }
                        D[(size_t) q * M + m] = s;
                    }
                }
            }
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) { const int m = m0 + wm * WTM + i * 16 + cm; if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) { const int t = t0 + wn * WTN + j * 16 + 2 * e + cn; if (t < T) {
                if (W2) { if (m < M1) D[(size_t) t * M1 + m] = acc[i][j][e]; else D2[(size_t) t * (M - M1) + (m - M1)] = acc[i][j][e]; }
                else D[(size_t) t * M + m] = acc[i][j][e]; } } }
#endif
}


// qwen4exp QSA indexer scorer with the keys stationary. mmb_f32split_kernel<..., EPI=1> re-reads its key tile for every
// 128-column tile of the 2048 (query, head) columns, which spills the ~32 MB of pooled F32 keys per layer (250k depth)
// out of the Infinity Cache. Here each workgroup rounds its BM key rows to F16 into LDS once and walks all T columns,
// staging each 128-column chunk of the queries (pre-rounded to F16 once per call) in LDS. Every output tile issues the
// same WMMAs on the same F16 fragments in the same K order as the split kernel (TWO, !XSPLIT: hi parts only), and the
// epilogue computes the same values, so the result matches it bit for bit.
__global__ void mmb_f32_to_f16_kernel(const float * __restrict__ x, uint16_t * __restrict__ y, const int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __builtin_bit_cast(uint16_t, (_Float16) x[i]);
}

template <int BM, int BN, int WAVES_M>
__global__ void __launch_bounds__(MMB_NT, 1)
mmb_idx_score_kernel(const float * __restrict__ W, const uint16_t * __restrict__ Xh, float * __restrict__ D,
        const int M, const int K, const int T, const int32_t * __restrict__ tails, const int32_t * __restrict__ starts) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    NO_DEVICE_CODE;
#else
    constexpr int KMAX = 128, LS = KMAX + 8;
    constexpr int WAVES_N = MMB_NT / 32 / WAVES_M, WTM = BM / WAVES_M, WTN = BN / WAVES_N, TM = WTM / 16, TN = WTN / 16;
    static_assert(WAVES_M * WAVES_N * 32 == MMB_NT && TM >= 1 && TN >= 1 && WTM % 16 == 0 && WTN % 16 == 0, "tile must use every wave");
    __shared__ __align__(16) uint16_t Ah[BM * LS];
    __shared__ __align__(16) uint16_t Bh[BN * LS];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, wm = wave % WAVES_M, wn = wave / WAVES_M;
    const int m0 = blockIdx.x * BM;
    const int K4 = K / 4, K8 = K / 8;

    // keys -> F16 (the hi part of mmb_split2), rows past M are zero
    for (int idx = tid; idx < BM * K4; idx += MMB_NT) {
        const int row = idx / K4, c4 = (idx % K4) * 4;
        const float4 v = m0 + row < M ? *(const float4 *)(W + (size_t) (m0 + row) * K + c4) : make_float4(0.f, 0.f, 0.f, 0.f);
        const uint32_t h0 = __builtin_bit_cast(uint16_t, (_Float16) v.x), h1 = __builtin_bit_cast(uint16_t, (_Float16) v.y);
        const uint32_t h2 = __builtin_bit_cast(uint16_t, (_Float16) v.z), h3 = __builtin_bit_cast(uint16_t, (_Float16) v.w);
        *(uint2 *)(Ah + row * LS + c4) = make_uint2(h0 | (h1 << 16), h2 | (h3 << 16));
    }

    // query chunks: BN rows x K halfs, 8 halfs per load; columns past T are zero
    constexpr int B_IT = BN * KMAX / 8 / MMB_NT;
    uint4 rb[B_IT];
    const int b_loads = BN * K8;
    auto gload = [&](const int t0) {
#pragma unroll
        for (int it = 0; it < B_IT; ++it) {
            const int idx = tid + it * MMB_NT;
            const int row = idx / K8, c8 = (idx % K8) * 8;
            rb[it] = (idx < b_loads && t0 + row < T) ? *(const uint4 *)(Xh + (size_t) (t0 + row) * K + c8) : make_uint4(0, 0, 0, 0);
        }
    };
    auto lstore = [&]() {
#pragma unroll
        for (int it = 0; it < B_IT; ++it) {
            const int idx = tid + it * MMB_NT;
            if (idx < b_loads) { const int row = idx / K8, c8 = (idx % K8) * 8; *(uint4 *)(Bh + row * LS + c8) = rb[it]; }
        }
    };

    const int r = lane & 15, cm = lane & 15, cn = lane >> 4;
    const int Q = T >> 2;
    float sm[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) { const int m = m0 + wm * WTM + i * 16 + cm; sm[i] = (tails && m < M) ? (float) starts[m] : 0.0f; }

    gload(0);
    for (int t0 = 0; t0 < T; t0 += BN) {
        __syncthreads();   // the previous chunk is consumed (and the keys are stored on the first pass)
        lstore();
        __syncthreads();
        if (t0 + BN < T) gload(t0 + BN);
        v8f acc[TM][TN];
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j)
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.f;
        for (int k0 = 0; k0 < K; k0 += 16) {
            v16s ah[TM], bh[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) { const int off = (wm * WTM + i * 16 + r) * LS + k0;
                ah[i] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Ah + off), *(const uint4 *)(Ah + off + 8)}); }
#pragma unroll
            for (int j = 0; j < TN; ++j) { const int off = (wn * WTN + j * 16 + r) * LS + k0;
                bh[j] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Bh + off), *(const uint4 *)(Bh + off + 8)}); }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(bh[j], ah[i], acc[i][j]);
        }
        // epilogue of mmb_f32split_kernel<..., EPI=1>
#pragma unroll
        for (int i = 0; i < TM; ++i) { const int m = m0 + wm * WTM + i * 16 + cm;
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                float o[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) o[e] = __shfl_xor(acc[i][j][e], 16, 32);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float h0 = cn == 0 ? acc[i][j][2 * p]     : o[2 * p];
                    const float h1 = cn == 0 ? o[2 * p]             : acc[i][j][2 * p];
                    const float h2 = cn == 0 ? acc[i][j][2 * p + 1] : o[2 * p + 1];
                    const float h3 = cn == 0 ? o[2 * p + 1]         : acc[i][j][2 * p + 1];
                    float s = fmaxf(h0, 0.0f);
                    s = s + fmaxf(h1, 0.0f);
                    s = s + fmaxf(h2, 0.0f);
                    s = s + fmaxf(h3, 0.0f);
                    const int q = ((t0 + wn * WTN + j * 16) >> 2) + p;
                    if ((p >> 1) == cn && m < M && q < Q) {
                        if (tails) {
                            // log(step(d)) is exactly 0 or -inf, and s >= +0, so this is s + logf(step)
                            const float d = (float) tails[q] - sm[i];
                            s = d > 0.0f ? s + 0.0f : -INFINITY;
                        }
                        D[(size_t) q * M + m] = s;
                    }
                }
            }
        }
    }
#endif
}


// PaoAI Phase P19 (Bit 8): K=128 Specialized 2-WG/CU (32,768 B XOR-swizzled LDS, gl0_inv=0) Indexer Scorer
static int pao_35b_p19_pp_mask_mmb() {
    static const int m = []() {
        const char * e = getenv("PAOAI_35B_P19_PP");
        return (e && e[0]) ? atoi(e) : 12; // sealed default ON (Bit 4 BUG-6 | Bit 8 idx_score_k128); =0 exact P18B rollback
    }();
    return m;
}

static int pao_35b_p21_idx_tg_mask_mmb() {
    static const int m = []() {
        const char * e = getenv("PAOAI_35B_P21_IDX_TG");
        return (e && e[0]) ? atoi(e) : 3; // sealed default ON (Bit 1 TG-5 T=4..64 kernel | Bit 2 F16 qsa_keys); =0 exact rollback
    }();
    return m;
}

// PaoAI Phase P21B (TG-5): Wave32 PM4-clean (SCR=0, FLT=0, GL0=0, kcp=0x0408) fused decode/verify idx_score
// Handles Q=1..16 (T=4..64), K=128, M>64 with direct F16 or F32 keys, zero extra X conversion launch, fused ReLU+sum4+vis.
// NT=128 (WAVES_M=4, WAVES_N=1) for BN=16/32; NT=256 (WAVES_M=4, WAVES_N=2, TN=2) for BN=64 -> low VGPRs & 2-3 WGs/CU!
template <bool W_IS_F16, int BN, int NT>
__global__ void __launch_bounds__(NT, (BN == 16) ? 3 : 2)
pao_p21_idx_score_tg_wmma_kernel(
        const void * __restrict__ W_void, const float * __restrict__ X, float * __restrict__ D,
        const int M, const int T, const int32_t * __restrict__ tails, const int32_t * __restrict__ starts) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    NO_DEVICE_CODE;
#else
    constexpr int BM = 64;
    constexpr int K  = 128;
    constexpr int WAVES_M = 4;
    constexpr int WAVES_N = (NT / 32) / WAVES_M; // 1 for NT=128 (BN=16/32), 2 for NT=256 (BN=64)
    constexpr int WTN = BN / WAVES_N;            // 16 (BN=16), 32 (BN=32 & BN=64!)
    constexpr int TN = WTN / 16;                 // 1 or 2 -> <= 16 acc VGPRs!
    __shared__ __align__(16) uint16_t Ah[BM * K]; // 16,384 B
    __shared__ __align__(16) uint16_t Bh[BN * K]; // 4/8/16 KiB (Total 20/24/32 KiB -> 2-3 WGs/CU)
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2;
    const int m0 = blockIdx.x * BM;

    // 1. Coalesced W load (64 rows x 128 cols = 1024 vec8 -> 1024/NT iters; bounded unroll keeps VGPRs low)
    constexpr int A_ITERS = (BM * 16) / NT;
#pragma unroll 2
    for (int it = 0; it < A_ITERS; ++it) {
        const int idx = tid + it * NT;
        const int row = idx >> 4, c = idx & 15;
        uint4 h8 = make_uint4(0, 0, 0, 0);
        if (m0 + row < M) {
            if constexpr (W_IS_F16) {
                h8 = *(const uint4 *) (((const uint16_t *) W_void) + (size_t) (m0 + row) * K + c * 8);
            } else {
                const float * wp = ((const float *) W_void) + (size_t) (m0 + row) * K + c * 8;
                const float4 v0 = *(const float4 *) wp;
                const float4 v1 = *(const float4 *) (wp + 4);
                const uint32_t a0 = __builtin_bit_cast(uint16_t, (_Float16) v0.x), a1 = __builtin_bit_cast(uint16_t, (_Float16) v0.y);
                const uint32_t a2 = __builtin_bit_cast(uint16_t, (_Float16) v0.z), a3 = __builtin_bit_cast(uint16_t, (_Float16) v0.w);
                const uint32_t b0 = __builtin_bit_cast(uint16_t, (_Float16) v1.x), b1 = __builtin_bit_cast(uint16_t, (_Float16) v1.y);
                const uint32_t b2 = __builtin_bit_cast(uint16_t, (_Float16) v1.z), b3 = __builtin_bit_cast(uint16_t, (_Float16) v1.w);
                h8 = make_uint4(a0 | (a1 << 16), a2 | (a3 << 16), b0 | (b1 << 16), b2 | (b3 << 16));
            }
        }
        ((uint4 *) (Ah + row * K))[c ^ (row & 7)] = h8;
    }

    // 2. Load L2-hot X (T x 128 F32 -> F16) straight into Bh (no separate convert launch!)
    constexpr int B_ITERS = (BN * 16) / NT;
#pragma unroll 2
    for (int it = 0; it < B_ITERS; ++it) {
        const int idx = tid + it * NT;
        const int row = idx >> 4, c = idx & 15;
        uint4 h8 = make_uint4(0, 0, 0, 0);
        if (row < T) {
            const float * xp = X + (size_t) row * K + c * 8;
            const float4 v0 = *(const float4 *) xp;
            const float4 v1 = *(const float4 *) (xp + 4);
            const uint32_t a0 = __builtin_bit_cast(uint16_t, (_Float16) v0.x), a1 = __builtin_bit_cast(uint16_t, (_Float16) v0.y);
            const uint32_t a2 = __builtin_bit_cast(uint16_t, (_Float16) v0.z), a3 = __builtin_bit_cast(uint16_t, (_Float16) v0.w);
            const uint32_t b0 = __builtin_bit_cast(uint16_t, (_Float16) v1.x), b1 = __builtin_bit_cast(uint16_t, (_Float16) v1.y);
            const uint32_t b2 = __builtin_bit_cast(uint16_t, (_Float16) v1.z), b3 = __builtin_bit_cast(uint16_t, (_Float16) v1.w);
            h8 = make_uint4(a0 | (a1 << 16), a2 | (a3 << 16), b0 | (b1 << 16), b2 | (b3 << 16));
        }
        ((uint4 *) (Bh + row * K))[c ^ (row & 7)] = h8;
    }
    pao_d2_lds_bar();

    const int r = lane & 15, cm = lane & 15, cn = lane >> 4;
    const int sw = r & 7;
    const uint4 * pah_base = (const uint4 *) (Ah + (wm * 16 + r) * K);
    const uint4 * pbh_base = (const uint4 *) (Bh + (wn * WTN + r) * K);

    v8f acc[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[j][e] = 0.0f;
    }

#pragma unroll 2
    for (int k0 = 0; k0 < 128; k0 += 16) {
        const int c0s = (k0 >> 3) ^ sw;
        const int c1s = ((k0 >> 3) + 1) ^ sw;
        const v16s ah = __builtin_bit_cast(v16s, (uint4[2]){ pah_base[c0s], pah_base[c1s] });
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const uint4 * pb = pbh_base + j * 256;
            const v16s bh = __builtin_bit_cast(v16s, (uint4[2]){ pb[c0s], pb[c1s] });
            acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(bh, ah, acc[j]);
        }
    }

    const int m = m0 + wm * 16 + cm;
    const int Q = T >> 2;
    const float sm = (tails && m < M) ? (float) starts[m] : 0.0f;
    const int q_base = (wn * WTN) >> 2;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        float o[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] = __shfl_xor(acc[j][e], 16, 32);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float h0 = cn == 0 ? acc[j][2 * p]     : o[2 * p];
            const float h1 = cn == 0 ? o[2 * p]          : acc[j][2 * p];
            const float h2 = cn == 0 ? acc[j][2 * p + 1] : o[2 * p + 1];
            const float h3 = cn == 0 ? o[2 * p + 1]      : acc[j][2 * p + 1];
            float s = fmaxf(h0, 0.0f);
            s = s + fmaxf(h1, 0.0f);
            s = s + fmaxf(h2, 0.0f);
            s = s + fmaxf(h3, 0.0f);
            const int q = q_base + (j << 2) + p;
            if ((p >> 1) == cn && m < M && q < Q) {
                if (tails) {
                    const float d = (float) tails[q] - sm;
                    s = d > 0.0f ? s + 0.0f : -INFINITY;
                }
                D[(size_t) q * M + m] = s;
            }
        }
    }
#endif
}

template <int BM, int BN, int WAVES_M, bool W_IS_F16 = false>
__global__ void __launch_bounds__(MMB_NT, 2)
pao_p19_idx_score_k128_2wg_kernel(const void * __restrict__ W_void, const uint16_t * __restrict__ Xh, float * __restrict__ D,
        const int M, const int T, const int32_t * __restrict__ tails, const int32_t * __restrict__ starts) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    NO_DEVICE_CODE;
#else
    constexpr int K = 128;
    constexpr int WAVES_N = MMB_NT / 32 / WAVES_M, WTM = BM / WAVES_M, WTN = BN / WAVES_N, TM = WTM / 16, TN = WTN / 16;
    __shared__ __align__(16) uint16_t Ah[BM * K]; // 16,384 B
    __shared__ __align__(16) uint16_t Bh[BN * K]; // 16,384 B (Total = 32,768 B exact -> 2 WGs/CU!)
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, wm = wave % WAVES_M, wn = wave / WAVES_M;
    const int m0 = blockIdx.x * BM;

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * MMB_NT;
        const int row = idx >> 4, c = idx & 15;
        uint4 h8 = make_uint4(0, 0, 0, 0);
        if (m0 + row < M) {
            if constexpr (W_IS_F16) {
                h8 = *(const uint4 *) (((const uint16_t *) W_void) + (size_t)(m0 + row) * K + c * 8);
            } else {
                const float * wp = ((const float *) W_void) + (size_t)(m0 + row) * K + c * 8;
                const float4 v0 = *(const float4 *)wp;
                const float4 v1 = *(const float4 *)(wp + 4);
                const uint32_t a0 = __builtin_bit_cast(uint16_t, (_Float16) v0.x), a1 = __builtin_bit_cast(uint16_t, (_Float16) v0.y);
                const uint32_t a2 = __builtin_bit_cast(uint16_t, (_Float16) v0.z), a3 = __builtin_bit_cast(uint16_t, (_Float16) v0.w);
                const uint32_t b0 = __builtin_bit_cast(uint16_t, (_Float16) v1.x), b1 = __builtin_bit_cast(uint16_t, (_Float16) v1.y);
                const uint32_t b2 = __builtin_bit_cast(uint16_t, (_Float16) v1.z), b3 = __builtin_bit_cast(uint16_t, (_Float16) v1.w);
                h8 = make_uint4(a0 | (a1 << 16), a2 | (a3 << 16), b0 | (b1 << 16), b2 | (b3 << 16));
            }
        }
        ((uint4 *)(Ah + row * K))[c ^ (row & 7)] = h8;
    }

    uint4 rb[4];
    const int c_b = tid & 15;
    const int br0 = tid >> 4, br1 = (tid + 256) >> 4, br2 = (tid + 512) >> 4, br3 = (tid + 768) >> 4;
    auto gload = [&](const int t0) {
        rb[0] = (t0 + br0 < T) ? *(const uint4 *)(Xh + (size_t)(t0 + br0) * K + c_b * 8) : make_uint4(0, 0, 0, 0);
        rb[1] = (t0 + br1 < T) ? *(const uint4 *)(Xh + (size_t)(t0 + br1) * K + c_b * 8) : make_uint4(0, 0, 0, 0);
        rb[2] = (t0 + br2 < T) ? *(const uint4 *)(Xh + (size_t)(t0 + br2) * K + c_b * 8) : make_uint4(0, 0, 0, 0);
        rb[3] = (t0 + br3 < T) ? *(const uint4 *)(Xh + (size_t)(t0 + br3) * K + c_b * 8) : make_uint4(0, 0, 0, 0);
    };
    auto lstore = [&]() {
        ((uint4 *)(Bh + br0 * K))[c_b ^ (br0 & 7)] = rb[0];
        ((uint4 *)(Bh + br1 * K))[c_b ^ (br1 & 7)] = rb[1];
        ((uint4 *)(Bh + br2 * K))[c_b ^ (br2 & 7)] = rb[2];
        ((uint4 *)(Bh + br3 * K))[c_b ^ (br3 & 7)] = rb[3];
    };

    const int r = lane & 15, cm = lane & 15, cn = lane >> 4;
    const int sw = r & 7;
    const uint4 * pah_base = (const uint4 *)(Ah + (wm * WTM + r) * K);
    const uint4 * pbh_base = (const uint4 *)(Bh + (wn * WTN + r) * K);
    const int Q = T >> 2;
    float sm[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) { const int m = m0 + wm * WTM + i * 16 + cm; sm[i] = (tails && m < M) ? (float) starts[m] : 0.0f; }

    gload(0);
    for (int t0 = 0; t0 < T; t0 += BN) {
        pao_d2_lds_bar();
        lstore();
        pao_d2_lds_bar();
        if (t0 + BN < T) gload(t0 + BN);
        v8f acc[TM][TN];
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j)
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.f;
#pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            const int c0s = (k0 >> 3) ^ sw;
            const int c1s = ((k0 >> 3) + 1) ^ sw;
            v16s ah[TM], bh[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const uint4 * pa = pah_base + i * 256;
                ah[i] = __builtin_bit_cast(v16s, (uint4[2]){ pa[c0s], pa[c1s] });
            }
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const uint4 * pb = pbh_base + j * 256;
                bh[j] = __builtin_bit_cast(v16s, (uint4[2]){ pb[c0s], pb[c1s] });
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(bh[j], ah[i], acc[i][j]);
        }
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int m = m0 + wm * WTM + i * 16 + cm;
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                float o[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) o[e] = __shfl_xor(acc[i][j][e], 16, 32);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float h0 = cn == 0 ? acc[i][j][2 * p]     : o[2 * p];
                    const float h1 = cn == 0 ? o[2 * p]             : acc[i][j][2 * p];
                    const float h2 = cn == 0 ? acc[i][j][2 * p + 1] : o[2 * p + 1];
                    const float h3 = cn == 0 ? o[2 * p + 1]         : acc[i][j][2 * p + 1];
                    float s = fmaxf(h0, 0.0f);
                    s = s + fmaxf(h1, 0.0f);
                    s = s + fmaxf(h2, 0.0f);
                    s = s + fmaxf(h3, 0.0f);
                    const int q = ((t0 + wn * WTN + j * 16) >> 2) + p;
                    if ((p >> 1) == cn && m < M && q < Q) {
                        if (tails) {
                            const float d = (float) tails[q] - sm[i];
                            s = d > 0.0f ? s + 0.0f : -INFINITY;
                        }
                        D[(size_t) q * M + m] = s;
                    }
                }
            }
        }
    }
#endif
}


// PaoAI Phase P20 (PP-9): Once-per-layer W_f16 cache + 30 MB MALL-resident u16 idx_score + fused topk_u16_expand_512
__global__ void __launch_bounds__(256, 4)
pao_p20_f32_to_f16_vec8_kernel(const float * __restrict__ src, uint16_t * __restrict__ dst, const int64_t n_vec8) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_vec8) return;
    const float * p = src + i * 8;
    const float4 v0 = *(const float4 *) p;
    const float4 v1 = *(const float4 *) (p + 4);
    const uint32_t a0 = __builtin_bit_cast(uint16_t, (_Float16) v0.x);
    const uint32_t a1 = __builtin_bit_cast(uint16_t, (_Float16) v0.y);
    const uint32_t a2 = __builtin_bit_cast(uint16_t, (_Float16) v0.z);
    const uint32_t a3 = __builtin_bit_cast(uint16_t, (_Float16) v0.w);
    const uint32_t b0 = __builtin_bit_cast(uint16_t, (_Float16) v1.x);
    const uint32_t b1 = __builtin_bit_cast(uint16_t, (_Float16) v1.y);
    const uint32_t b2 = __builtin_bit_cast(uint16_t, (_Float16) v1.z);
    const uint32_t b3 = __builtin_bit_cast(uint16_t, (_Float16) v1.w);
    ((uint4 *) dst)[i] = make_uint4(a0 | (a1 << 16), a2 | (a3 << 16), b0 | (b1 << 16), b2 | (b3 << 16));
}

template <int BM, int BN, int WAVES_M>
__global__ void __launch_bounds__(MMB_NT, 2)
pao_p20_idx_score_f16w_u16out_kernel(
        const uint16_t * __restrict__ Wh, const uint16_t * __restrict__ Xh, uint16_t * __restrict__ Du,
        const int M, const int M_stride, const int T,
        const int32_t * __restrict__ tails, const int32_t * __restrict__ starts) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    NO_DEVICE_CODE;
#else
    constexpr int K = 128;
    constexpr int WAVES_N = MMB_NT / 32 / WAVES_M, WTM = BM / WAVES_M, WTN = BN / WAVES_N, TM = WTM / 16, TN = WTN / 16;
    __shared__ __align__(16) uint16_t Ah[BM * K]; // 16,384 B
    __shared__ __align__(16) uint16_t Bh[BN * K]; // 16,384 B (Total = 32,768 B exact -> 2 WGs/CU!)
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, wm = wave % WAVES_M, wn = wave / WAVES_M;
    const int m0 = blockIdx.x * BM;

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * MMB_NT;
        const int row = idx >> 4, c = idx & 15;
        uint4 h8 = (m0 + row < M) ? *(const uint4 *)(Wh + (size_t)(m0 + row) * K + c * 8) : make_uint4(0, 0, 0, 0);
        ((uint4 *)(Ah + row * K))[c ^ (row & 7)] = h8;
    }

    uint4 rb[4];
    const int c_b = tid & 15;
    const int br0 = tid >> 4, br1 = (tid + 256) >> 4, br2 = (tid + 512) >> 4, br3 = (tid + 768) >> 4;
    auto gload = [&](const int t0) {
        rb[0] = (t0 + br0 < T) ? *(const uint4 *)(Xh + (size_t)(t0 + br0) * K + c_b * 8) : make_uint4(0, 0, 0, 0);
        rb[1] = (t0 + br1 < T) ? *(const uint4 *)(Xh + (size_t)(t0 + br1) * K + c_b * 8) : make_uint4(0, 0, 0, 0);
        rb[2] = (t0 + br2 < T) ? *(const uint4 *)(Xh + (size_t)(t0 + br2) * K + c_b * 8) : make_uint4(0, 0, 0, 0);
        rb[3] = (t0 + br3 < T) ? *(const uint4 *)(Xh + (size_t)(t0 + br3) * K + c_b * 8) : make_uint4(0, 0, 0, 0);
    };
    auto lstore = [&]() {
        ((uint4 *)(Bh + br0 * K))[c_b ^ (br0 & 7)] = rb[0];
        ((uint4 *)(Bh + br1 * K))[c_b ^ (br1 & 7)] = rb[1];
        ((uint4 *)(Bh + br2 * K))[c_b ^ (br2 & 7)] = rb[2];
        ((uint4 *)(Bh + br3 * K))[c_b ^ (br3 & 7)] = rb[3];
    };

    const int r = lane & 15, cm = lane & 15, cn = lane >> 4;
    const int sw = r & 7;
    const uint4 * pah_base = (const uint4 *)(Ah + (wm * WTM + r) * K);
    const uint4 * pbh_base = (const uint4 *)(Bh + (wn * WTN + r) * K);
    const int Q = T >> 2;
    int32_t sm_i[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) { const int m = m0 + wm * WTM + i * 16 + cm; sm_i[i] = (tails && m < M) ? starts[m] : 0; }

    gload(0);
    for (int t0 = 0; t0 < T; t0 += BN) {
        pao_d2_lds_bar();
        lstore();
        pao_d2_lds_bar();
        if (t0 + BN < T) gload(t0 + BN);
        v8f acc[TM][TN];
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j)
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.f;
#pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            const int c0s = (k0 >> 3) ^ sw;
            const int c1s = ((k0 >> 3) + 1) ^ sw;
            v16s ah[TM], bh[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const uint4 * pa = pah_base + i * 256;
                ah[i] = __builtin_bit_cast(v16s, (uint4[2]){ pa[c0s], pa[c1s] });
            }
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const uint4 * pb = pbh_base + j * 256;
                bh[j] = __builtin_bit_cast(v16s, (uint4[2]){ pb[c0s], pb[c1s] });
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(bh[j], ah[i], acc[i][j]);
        }
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int q_base = ((t0 + wn * WTN + j * 16) >> 2) + (cn << 1);
            const int32_t tq0 = (tails && q_base < Q)     ? tails[q_base]     : 0;
            const int32_t tq1 = (tails && q_base + 1 < Q) ? tails[q_base + 1] : 0;
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int m = m0 + wm * WTM + i * 16 + cm;
                float peer[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float sv = (cn == 0) ? acc[i][j][4 + k] : acc[i][j][k];
                    peer[k] = __shfl_xor(sv, 16, 32);
                }
#pragma unroll
                for (int lp = 0; lp < 2; ++lp) {
                    const float own0 = (cn == 0) ? acc[i][j][2 * lp]     : acc[i][j][4 + 2 * lp];
                    const float own1 = (cn == 0) ? acc[i][j][2 * lp + 1] : acc[i][j][4 + 2 * lp + 1];
                    const float h0 = (cn == 0) ? own0 : peer[2 * lp];
                    const float h1 = (cn == 0) ? peer[2 * lp] : own0;
                    const float h2 = (cn == 0) ? own1 : peer[2 * lp + 1];
                    const float h3 = (cn == 0) ? peer[2 * lp + 1] : own1;
                    float s = fmaxf(h0, 0.0f);
                    s = s + fmaxf(h1, 0.0f);
                    s = s + fmaxf(h2, 0.0f);
                    s = s + fmaxf(h3, 0.0f);
                    const int q = q_base + lp;
                    const int32_t tq = (lp == 0) ? tq0 : tq1;
                    if (m < M && q < Q) {
                        uint16_t u = 0;
                        if (!tails || tq > sm_i[i]) {
                            u = (uint16_t) (__builtin_bit_cast(uint16_t, (_Float16) fminf(s, 65504.0f)) + 1u);
                        }
                        Du[(size_t) q * M_stride + m] = u;
                    }
                }
            }
        }
    }
#endif
}

// Fused Radix Top-512 (10+5 bit on FP16-ordered u16) + Hybrid Wave/LDS Bitonic Sort + Cells int4 Gather + Coalesced Store
// Total LDS = 26,908 B <= 32,768 B -> 2 WGs/CU on gfx1151, GL0 = 0!
__global__ void __launch_bounds__(512, 2)
pao_p20_topk_u16_expand_512_kernel(
        const uint16_t * __restrict__ Du,
        const int M, const int M_stride,
        const char * __restrict__ cells, const size_t cell_row_bytes,
        const char * __restrict__ tail, const size_t tail_row_bytes,
        char * __restrict__ output, const size_t out_row_bytes) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    NO_DEVICE_CODE;
#else
    constexpr int NT = 512;
    constexpr int K  = 512;
    constexpr int CAP = 4096;

    __shared__ int      hist10[1024]; // 4,096 B
    __shared__ int      red[32];      //   128 B
    __shared__ int      hist5[32];    //   128 B
    __shared__ uint8_t  csub[CAP];    // 4,096 B
    __shared__ int      ccol[CAP];    // 16,384 B (reused as 2048-int output transpose buffer in Step 6!)
    __shared__ uint32_t sel[K];       // 2,048 B
    __shared__ int      n_out, n_cand, n_eq, b10_s, rank_s, thr5_s, above5_s; // 28 B

    const int q    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;

    const uint16_t * __restrict__ row = Du + (size_t) q * M_stride;
    int * __restrict__ out = (int *) (output + (size_t) q * out_row_bytes);
    const int * __restrict__ rem = (const int *) (tail + (size_t) q * tail_row_bytes);
    const bool cells_aligned16 = (cell_row_bytes == 16) && ((((uintptr_t) cells) & 15) == 0);

    // Step 0: Fast path when M == 512 (all 512 blocks already sorted ascending!)
    if (M == K) {
        const uint16_t u = row[tid];
        int4 c4 = make_int4(-1, -1, -1, -1);
        if (u != 0) {
            if (cells_aligned16) {
                c4 = *(const int4 *) (cells + (size_t) tid * 16);
            } else {
                const int * cp = (const int *) (cells + (size_t) tid * cell_row_bytes);
                c4 = make_int4(cp[0], cp[1], cp[2], cp[3]);
            }
        }
        ccol[tid * 4 + 0] = c4.x;
        ccol[tid * 4 + 1] = c4.y;
        ccol[tid * 4 + 2] = c4.z;
        ccol[tid * 4 + 3] = c4.w;
        pao_d2_lds_bar();
        out[tid +    0] = ccol[tid +    0];
        out[tid +  512] = ccol[tid +  512];
        out[tid + 1024] = ccol[tid + 1024];
        out[tid + 1536] = ccol[tid + 1536];
        if (tid < 3) out[2048 + tid] = rem[tid];
        return;
    }

    // Step 1: Zero histograms & Pass 1 (10-bit top radix: (u >> 5) & 1023)
    hist10[tid]       = 0;
    hist10[tid + 512] = 0;
    if (tid < 32) hist5[tid] = 0;
    if (tid == 0) { n_out = 0; n_cand = 0; n_eq = 0; }
    pao_d2_lds_bar();

    const int n_vec = M >> 3;
    const uint4 * __restrict__ row4 = (const uint4 *) row;
    int z_cnt = 0;

    auto acc_top = [&](const uint32_t w) {
        const uint32_t t0 = (w >> 5) & 1023u;
        const uint32_t t1 = (w >> 21) & 1023u;
        if (t0 == 0u) ++z_cnt; else atomicAdd(&hist10[t0], 1);
        if (t1 == 0u) ++z_cnt; else atomicAdd(&hist10[t1], 1);
    };

    for (int vi = tid; vi < n_vec; vi += NT) {
        const uint4 v0 = row4[vi];
        acc_top(v0.x); acc_top(v0.y); acc_top(v0.z); acc_top(v0.w);
    }
    if (tid < (M & 7)) {
        const uint32_t t = (row[(n_vec << 3) + tid] >> 5) & 1023u;
        if (t == 0u) ++z_cnt; else atomicAdd(&hist10[t], 1);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) z_cnt += __shfl_xor(z_cnt, off, 32);
    if (lane == 0 && z_cnt > 0) atomicAdd(&hist10[0], z_cnt);
    pao_d2_lds_bar();

    // Step 2: 3-barrier wave-shuffle reverse prefix scan on hist10[1024] -> b10_s, rank_s
    const int c0 = hist10[1023 - 2 * tid];
    const int c1 = hist10[1022 - 2 * tid];
    int w_inc = c0 + c1;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int t = __shfl_up(w_inc, off, 32);
        if (lane >= off) w_inc += t;
    }
    if (lane == 31) red[wave] = w_inc;
    pao_d2_lds_bar();
    if (tid < 16) {
        int wv = red[tid];
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int t = __shfl_up(wv, off, 32);
            if (tid >= off) wv += t;
        }
        red[tid] = wv;
    }
    pao_d2_lds_bar();
    const int w_base  = (wave > 0) ? red[wave - 1] : 0;
    const int pref_hi = w_base + w_inc;
    const int pref_lo = pref_hi - c1;
    const int prev    = pref_lo - c0;
    if (prev < K && pref_lo >= K) {
        b10_s  = 1023 - 2 * tid;
        rank_s = K - prev;
    } else if (pref_lo < K && pref_hi >= K) {
        b10_s  = 1022 - 2 * tid;
        rank_s = K - pref_lo;
    }
    pao_d2_lds_bar();

    // Step 3: Pass 2 — emit top > b10 directly to sel[], compact top == b10 (if fits), AND build hist5[32] in one pass!
    const uint32_t b10    = (uint32_t) b10_s;
    const int      rank10 = rank_s;
    const int      bucket = hist10[b10];
    const bool     fits   = (bucket <= CAP);
    int sub0_cnt = 0;

    auto place_u = [&](const int col, const uint32_t u) {
        const uint32_t top = (u >> 5) & 1023u;
        if (top > b10) {
            sel[atomicAdd(&n_out, 1)] = (uint32_t) col;
        } else if (top == b10) {
            const uint32_t sub = u & 31u;
            if (fits) {
                const int p = atomicAdd(&n_cand, 1);
                csub[p] = (uint8_t) sub;
                ccol[p] = col;
            }
            if (sub == 0u) ++sub0_cnt; else atomicAdd(&hist5[sub], 1);
        }
    };

    auto place_w = [&](const int col0, const uint32_t w) {
        place_u(col0,     w & 0xFFFFu);
        place_u(col0 + 1, w >> 16);
    };

    for (int vi = tid; vi < n_vec; vi += NT) {
        const uint4 v0 = row4[vi];
        const int c_a = vi << 3;
        place_w(c_a + 0, v0.x); place_w(c_a + 2, v0.y); place_w(c_a + 4, v0.z); place_w(c_a + 6, v0.w);
    }
    if (tid < (M & 7)) {
        const int c_t = (n_vec << 3) + tid;
        place_u(c_t, row[c_t]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sub0_cnt += __shfl_xor(sub0_cnt, off, 32);
    if (lane == 0 && sub0_cnt > 0) atomicAdd(&hist5[0], sub0_cnt);
    pao_d2_lds_bar();

    // Step 4: Single-wave32 resolve of remaining 5 bits -> thr5_s, rank_s (need_eq), above5_s
    if (tid < 32) {
        const int cs = hist5[31 - tid];
        int pref = cs;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int t = __shfl_up(pref, off, 32);
            if (tid >= off) pref += t;
        }
        const int pv = pref - cs;
        if (pv < rank10 && pref >= rank10) {
            thr5_s   = 31 - tid;
            rank_s   = rank10 - pv;
            above5_s = pv;
        }
    }
    pao_d2_lds_bar();

    const int      thr5    = thr5_s;
    const int      need_eq = rank_s;
    const int      above5  = above5_s;
    const int      eq_tot  = hist5[thr5];
    const uint16_t thr_u   = (uint16_t) ((b10 << 5) | (uint32_t) thr5);
    const uint32_t eq_flag = (thr_u == 0u) ? 0x80000000u : 0u;

    if (fits) {
        const int ncand = n_cand;
        const bool collect_eq = (eq_tot <= 1024);
        for (int i = tid; i < ncand; i += NT) {
            const int s = (int) csub[i];
            if (s > thr5) {
                sel[atomicAdd(&n_out, 1)] = (uint32_t) ccol[i];
            } else if (collect_eq && s == thr5) {
                hist10[atomicAdd(&n_eq, 1)] = ccol[i];
            }
        }
        pao_d2_lds_bar();
        const int base = n_out;
        if (collect_eq) {
            const int ne = n_eq;
            for (int i = tid; i < ne; i += NT) {
                const int col = hist10[i];
                int less = 0;
                for (int j = 0; j < ne; ++j) less += (hist10[j] < col);
                if (less < need_eq) sel[base + less] = (uint32_t) col | eq_flag;
            }
            pao_d2_lds_bar();
        } else {
            int taken = 0;
            for (int c0_s = 0; c0_s < M && taken < need_eq; c0_s += NT) {
                const int c = c0_s + tid;
                const bool eq = (c < M) && (row[c] == thr_u);
                const unsigned long long bm = __ballot(eq);
                if (lane == 0) red[wave] = __popcll(bm);
                pao_d2_lds_bar();
                int before = taken;
                int total  = 0;
#pragma unroll
                for (int w = 0; w < 16; ++w) {
                    const int rv = red[w];
                    if (w < wave) before += rv;
                    total += rv;
                }
                const int pos = before + __popcll(bm & ((1ULL << lane) - 1ULL));
                if (eq && pos < need_eq) sel[base + pos] = (uint32_t) c | eq_flag;
                taken += total;
                pao_d2_lds_bar();
            }
        }
    } else {
        if (above5 > 0) {
            for (int c = tid; c < M; c += NT) {
                const uint32_t u = row[c];
                if (((u >> 5) & 1023u) == b10 && (int)(u & 31u) > thr5) {
                    sel[atomicAdd(&n_out, 1)] = (uint32_t) c;
                }
            }
            pao_d2_lds_bar();
        }
        const int base = n_out;
        int taken = 0;
        for (int c0_s = 0; c0_s < M && taken < need_eq; c0_s += NT) {
            const int c = c0_s + tid;
            const bool eq = (c < M) && (row[c] == thr_u);
            const unsigned long long bm = __ballot(eq);
            if (lane == 0) red[wave] = __popcll(bm);
            pao_d2_lds_bar();
            int before = taken;
            int total  = 0;
#pragma unroll
            for (int w = 0; w < 16; ++w) {
                const int rv = red[w];
                if (w < wave) before += rv;
                total += rv;
            }
            const int pos = before + __popcll(bm & ((1ULL << lane) - 1ULL));
            if (eq && pos < need_eq) sel[base + pos] = (uint32_t) c | eq_flag;
            taken += total;
            pao_d2_lds_bar();
        }
    }

    // Step 5: Hybrid wave32-shuffle + LDS bitonic sort of sel[0..511] ascending by (entry & 0x7FFFFFFFu)
    uint32_t v = sel[tid];
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool dir_hi = (tid & size) != 0;
#pragma unroll
        for (int dist = size >> 1; dist > 0; dist >>= 1) {
            const uint32_t o  = __shfl_xor(v, dist, 32);
            const bool want_max = dir_hi ^ ((tid & dist) != 0);
            const uint32_t kv = v & 0x7FFFFFFFu, ko = o & 0x7FFFFFFFu;
            if (want_max ? (kv < ko) : (kv > ko)) v = o;
        }
    }
    sel[tid] = v;
    pao_d2_lds_bar();

#pragma nounroll
    for (int size = 64; size <= 512; size <<= 1) {
        const bool dir_hi = (tid & size) != 0;
        for (int dist = size >> 1; dist >= 32; dist >>= 1) {
            const uint32_t v0 = sel[tid];
            const uint32_t o  = sel[tid ^ dist];
            pao_d2_lds_bar();
            const bool want_max = dir_hi ^ ((tid & dist) != 0);
            const uint32_t kv = v0 & 0x7FFFFFFFu, ko = o & 0x7FFFFFFFu;
            sel[tid] = (want_max ? (kv < ko) : (kv > ko)) ? o : v0;
            pao_d2_lds_bar();
        }
        v = sel[tid];
#pragma unroll
        for (int dist = 16; dist > 0; dist >>= 1) {
            const uint32_t o  = __shfl_xor(v, dist, 32);
            const bool want_max = dir_hi ^ ((tid & dist) != 0);
            const uint32_t kv = v & 0x7FFFFFFFu, ko = o & 0x7FFFFFFFu;
            if (want_max ? (kv < ko) : (kv > ko)) v = o;
        }
        if (size < 512) {
            sel[tid] = v;
            pao_d2_lds_bar();
        }
    }

    // Step 6: Coalesced int4 cells gather + dead-ccol transpose -> stride-1 coalesced int32 store + tail[0..2]
    const int  blk   = (int) (v & 0x7FFFFFFFu);
    const bool valid = (v & 0x80000000u) == 0u;
    int4 c4 = make_int4(-1, -1, -1, -1);
    if (valid && blk < M) {
        if (cells_aligned16) {
            c4 = *(const int4 *) (cells + (size_t) blk * 16);
        } else {
            const int * cp = (const int *) (cells + (size_t) blk * cell_row_bytes);
            c4 = make_int4(cp[0], cp[1], cp[2], cp[3]);
        }
    }
    ccol[tid * 4 + 0] = c4.x;
    ccol[tid * 4 + 1] = c4.y;
    ccol[tid * 4 + 2] = c4.z;
    ccol[tid * 4 + 3] = c4.w;
    pao_d2_lds_bar();

    out[tid +    0] = ccol[tid +    0];
    out[tid +  512] = ccol[tid +  512];
    out[tid + 1024] = ccol[tid + 1024];
    out[tid + 1536] = ccol[tid + 1536];
    if (tid < 3) out[2048 + tid] = rem[tid];
#endif
}

// two tile classes: experts with >= thresh rows get BN_BIG-row tiles, the rest BN_SMALL-row tiles (fewer wasted rows on tiny experts)
__global__ void mmb_build_desc2(const int32_t * __restrict__ bounds, uint32_t * __restrict__ desc_big, uint32_t * __restrict__ desc_small,
        const int E, const int nbig_max, const int nsmall_max, const int BN_BIG, const int BN_SMALL, const int thresh) {
    __shared__ int sb[1024], ss[1024];
    const int e = threadIdx.x;
    for (int i = e; i < nbig_max;   i += blockDim.x) desc_big[i]   = UINT32_MAX;
    for (int i = e; i < nsmall_max; i += blockDim.x) desc_small[i] = UINT32_MAX;
    int cnt = (e < E) ? bounds[e + 1] - bounds[e] : 0;
    const bool big = cnt >= thresh;
    const int tb = big ? (cnt + BN_BIG - 1) / BN_BIG : 0;
    const int ts = big ? 0 : (cnt + BN_SMALL - 1) / BN_SMALL;
    sb[e] = tb; ss[e] = ts;
    __syncthreads();
    for (int off = 1; off < 1024; off <<= 1) {
        const int vb = (e >= off) ? sb[e - off] : 0, vs = (e >= off) ? ss[e - off] : 0;
        __syncthreads();
        sb[e] += vb; ss[e] += vs;
        __syncthreads();
    }
    const int bb = sb[e] - tb, bs = ss[e] - ts;
    for (int jt = 0; jt < tb; ++jt) { const int idx = bb + jt; if (idx < nbig_max)   desc_big[idx]   = (uint32_t)e | ((uint32_t)jt << 16); }
    for (int jt = 0; jt < ts; ++jt) { const int idx = bs + jt; if (idx < nsmall_max) desc_small[idx] = (uint32_t)e | ((uint32_t)jt << 16); }
}

} // namespace

struct mmb_cache_entry { const ggml_tensor * root; const void * data; size_t n; ggml_cuda_pool_alloc<uint16_t> * buf;
                         unsigned long long gen = 0; };   // PaoAI (E4 I5): cache16 entry generation (0 = none)
struct mmb_f32_gen_entry { const ggml_tensor * root; const void * data; size_t n; unsigned long long gen; };
// PaoAI (E4 I5): every new cache16 entry (either insert site) takes the next number, so an evicted entry whose buffer
// comes back from the pool at the same address is never mistaken for the old one by the NPU hook's packed-A sharing.
static unsigned long long mmb_cache16_next_gen() { static unsigned long long g = 0; return ++g; }
struct ggml_cuda_mmb_context {
    struct workspace {
        std::vector<mmb_cache_entry> cache;
        std::vector<mmb_cache_entry> cache16;   // PaoAI (FU D3): f16 input copies for the ROCmFP4 ids (never read by the BF16 paths)
        std::vector<const ggml_tensor *> nof32;   // PaoAI (Mini-spec JY): inputs whose producer wrote only F1's f16 copy
        std::vector<mmb_f32_gen_entry> f32_gens; // P2-L3: generation ids for direct F32 -> E1 NPU pack sharing (A3)
        mmb_cache_entry slots[5] = {};
        size_t slot_cap[5] = {};
        // PaoAI Phase P20 (PP-9): monotonic W_f16 cache per stream (reset on begin_graph, freed on release_all)
        uint16_t * p20_w_f16 = nullptr;
        size_t     p20_w_cap_rows = 0;
        const ggml_tensor * p20_w_root = nullptr;
        const void * p20_w_data = nullptr;
        int        p20_w_rows_done = 0;
    };
    workspace streams[GGML_CUDA_MAX_STREAMS];
    std::unordered_set<const ggml_tensor *> bf16_only;
    std::unordered_set<const ggml_tensor *> fp16_only;
    std::unordered_map<const void *, uint16_t *> shadow;
    std::map<std::pair<const void *, const void *>, uint16_t *> shadow_pair;
    size_t shadow_bytes = 0;
};

namespace {

static ggml_cuda_mmb_context & mmb_state(ggml_backend_cuda_context & ctx) {
    if (!ctx.mmb) {
        ctx.mmb = new ggml_cuda_mmb_context;
    }
    return *ctx.mmb;
}

static ggml_cuda_mmb_context::workspace & mmb_workspace(ggml_backend_cuda_context & ctx) {
    return mmb_state(ctx).streams[ctx.curr_stream_no];
}

static size_t mmb_cache_max() { return 4; }
static const ggml_tensor * mmb_root(const ggml_tensor * t) { return t->view_src ? t->view_src : t; }
static uint16_t * mmb_cache_insert(ggml_backend_cuda_context & ctx, const ggml_tensor * t, const size_t n) {
    if (mmb_workspace(ctx).cache.size() >= mmb_cache_max()) { delete mmb_workspace(ctx).cache.front().buf; mmb_workspace(ctx).cache.erase(mmb_workspace(ctx).cache.begin()); }
    auto * buf = new ggml_cuda_pool_alloc<uint16_t>(ctx.pool(), n);
    mmb_workspace(ctx).cache.push_back({mmb_root(t), t->data, n, buf});
    return buf->get();
}
static const uint16_t * mmb_bf16_activation(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const size_t n, cudaStream_t stream) {
    const ggml_tensor * root = mmb_root(src1);
    // Slot producers have graph dependencies; temporary conversions belong to their stream.
    for (auto & work : mmb_state(ctx).streams) {
        for (auto & e : work.slots) if (e.buf && e.root == root && e.data == src1->data && e.n == n) return e.buf->get();
    }
    for (auto & e : mmb_workspace(ctx).cache) if (e.root == root && e.data == src1->data && e.n == n) return e.buf->get();
    uint16_t * buf = mmb_cache_insert(ctx, src1, n);
    mmb_cvt_f32_bf16<<<(unsigned)((n / 8 + 255) / 256), 256, 0, stream>>>((const float *) src1->data, buf, n);
    return buf;
}
// PaoAI (FU D3): the f16 copy of an F32 input for the ROCmFP4 ids, made once per input and graph by the same converter the
// 16-bit copy route uses (ggml_get_to_fp16_cuda: round to nearest), then shared by the matrices that read the same input
static const uint16_t * mmb_f16_activation(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const size_t n, cudaStream_t stream,
                                           unsigned long long * gen = nullptr) {   // PaoAI (E4 I5): gen = the entry's number
    auto & c = mmb_workspace(ctx).cache16; const ggml_tensor * root = mmb_root(src1);
    for (auto & e : c) if (e.root == root && e.data == src1->data && e.n == n) { if (gen) *gen = e.gen; return e.buf->get(); }
    for (const ggml_tensor * t : mmb_workspace(ctx).nof32) {   // PaoAI (Mini-spec JY): no F32 data to copy from
        if (t == root) GGML_ABORT("ROCmFP4: no f16 copy of %s, and its F32 data was never written", src1->name);
    }
    if (c.size() >= mmb_cache_max()) { delete c.front().buf; c.erase(c.begin()); }
    auto * buf = new ggml_cuda_pool_alloc<uint16_t>(ctx.pool(), n);
    c.push_back({root, src1->data, n, buf, mmb_cache16_next_gen()});
    if (gen) *gen = c.back().gen;
    ggml_get_to_fp16_cuda(GGML_TYPE_F32)(src1->data, (half *) buf->get(), (int64_t) n, stream);
    return buf->get();
}
// P2-L3: look up an existing cache16 entry or F32-unwritten mark without converting F32->F16.
static const uint16_t * mmb_f16_lookup(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const size_t n,
                                       unsigned long long * gen, bool * is_nof32) {
    auto & w = mmb_workspace(ctx);
    const ggml_tensor * root = mmb_root(src1);
    if (is_nof32) *is_nof32 = false;
    for (auto & e : w.cache16) {
        if (e.root == root && e.data == src1->data && e.n == n) {
            if (gen) *gen = e.gen;
            return e.buf->get();
        }
    }
    for (const ggml_tensor * t : w.nof32) {
        if (t == root) {
            if (is_nof32) *is_nof32 = true;
            return nullptr;
        }
    }
    return nullptr;
}
static unsigned long long mmb_f32_gen_get(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const size_t n) {
    auto & fg = mmb_workspace(ctx).f32_gens;
    const ggml_tensor * root = mmb_root(src1);
    for (auto & e : fg) {
        if (e.root == root && e.data == src1->data && e.n == n) return e.gen;
    }
    if (fg.size() >= 16) fg.erase(fg.begin());
    const unsigned long long gen = mmb_cache16_next_gen();
    fg.push_back({root, src1->data, n, gen});
    return gen;
}

// Shadow BF16 copies of IQ4_NL dense weights: dequantised once (same LUT*scale -> BF16 RNE as mmb_dq_row36, so the
// WMMA inputs are bitwise identical) so the dense GEMM runs the dequant-free WTYPE=2 path.
__global__ void mmb_dq_q6k_bf16_kernel(const uint8_t * __restrict__ W, uint16_t * __restrict__ out, const size_t nblocks) {
    const size_t b = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const uint8_t * p  = W + b * 210;
    const uint8_t * ql = p, * qh = p + 128;
    const int8_t  * sc = (const int8_t *) (p + 192);
    const float d = mmb_h2f(*(const uint16_t *) (p + 208));
    uint16_t * o = out + b * 256;
    for (int n = 0; n < 2; ++n) {
        const uint8_t * QL = ql + 64 * n; const uint8_t * QH = qh + 32 * n; const int8_t * S = sc + 8 * n; uint16_t * Y = o + 128 * n;
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int8_t q1 = (int8_t)((QL[l +  0] & 0xF) | (((QH[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = (int8_t)((QL[l + 32] & 0xF) | (((QH[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = (int8_t)((QL[l +  0] >>  4) | (((QH[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = (int8_t)((QL[l + 32] >>  4) | (((QH[l] >> 6) & 3) << 4)) - 32;
            Y[l +  0] = mmb_f2bf(d * S[is + 0] * q1);
            Y[l + 32] = mmb_f2bf(d * S[is + 2] * q2);
            Y[l + 64] = mmb_f2bf(d * S[is + 4] * q3);
            Y[l + 96] = mmb_f2bf(d * S[is + 6] * q4);
        }
    }
}

__global__ void mmb_dq_q8_0_bf16_kernel(const uint8_t * __restrict__ W, uint16_t * __restrict__ out, const size_t nblocks) {
    const size_t b = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const uint8_t * p = W + b * 34;
    const float d = mmb_h2f((uint16_t)(p[0] | (p[1] << 8)));
    uint32_t * o = (uint32_t *) (out + b * 32);
#pragma unroll
    for (int j = 0; j < 16; ++j) o[j] = mmb_pack2(d * (float)(int8_t) p[2 + 2 * j], d * (float)(int8_t) p[3 + 2 * j]);
}

// HC Q8_0 matrices (hc_*_down [10240 -> 320], hc_*_up [320 -> 10240]) get a BF16 shadow: their GEMMs re-decode the
// whole matrix per token tile. MMB_SHADOW_Q8=0 disables.
// --- PaoAI Phase P9 (PAOAI_35B_P9_PP, SEALED default=2, =0 exact P8B rollback): 39 MB F32 router BF16 shadow ---
static int pao_35b_p9_pp_mask() {
    static const int m = []() {
        const char * e = getenv("PAOAI_35B_P9_PP");
        return (e && e[0]) ? atoi(e) : 2;
    }();
    return m;
}

__global__ void mmb_f32_to_bf16_kernel(const float * __restrict__ W, uint32_t * __restrict__ out, const size_t npairs) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npairs) return;
    out[i] = mmb_pack2(W[2 * i], W[2 * i + 1]);
}

static bool mmb_is_p9_router_f32(const ggml_tensor * w) {
    if ((pao_35b_p9_pp_mask() & 2) == 0) return false;
    if (!w || w->type != GGML_TYPE_F32 || w->op != GGML_OP_NONE || !w->data || !w->buffer ||
        w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w)) return false;
    return w->ne[0] >= 512 && (w->ne[0] % 64) == 0 && w->ne[1] >= 64 && w->ne[1] <= 512;
}

static bool mmb_is_hc_q8(const ggml_tensor * w) {
    static const bool on = getenv("MMB_SHADOW_Q8") ? atoi(getenv("MMB_SHADOW_Q8")) != 0 : true;
    // HC down [10240 -> 320] reads its weights once per token tile: Q8_0 (68 B / 64 weights) beats the BF16 shadow
    // (128 B) there, so only the HC up / gate weights get a shadow unless MMB_HCD_SHADOW=1
    static const bool down = getenv("MMB_HCD_SHADOW") ? atoi(getenv("MMB_HCD_SHADOW")) != 0 : false;
    if (!on || !w || w->type != GGML_TYPE_Q8_0 || w->op != GGML_OP_NONE || !w->data || !w->buffer || w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w)) return false;
    return (down && w->ne[0] >= 4096 && w->ne[1] <= 384) || (w->ne[0] <= 384 && w->ne[1] >= 4096);
}

__global__ void mmb_dq_iq4nl_bf16_kernel(const uint8_t * __restrict__ W, uint16_t * __restrict__ out, const size_t nblocks) {
    const size_t b = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const uint8_t * p = W + b * 18;
    const float d = mmb_h2f(*(const uint16_t *) p);
    const uint32_t * q = (const uint32_t *) (p + 2);
    uint32_t * o = (uint32_t *) (out + b * 32);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t v = q[w];
        const float l0 = d * mmb_kv_iq4nl[(v      ) & 0xF], h0 = d * mmb_kv_iq4nl[(v >>  4) & 0xF];
        const float l1 = d * mmb_kv_iq4nl[(v >>  8) & 0xF], h1 = d * mmb_kv_iq4nl[(v >> 12) & 0xF];
        const float l2 = d * mmb_kv_iq4nl[(v >> 16) & 0xF], h2 = d * mmb_kv_iq4nl[(v >> 20) & 0xF];
        const float l3 = d * mmb_kv_iq4nl[(v >> 24) & 0xF], h3 = d * mmb_kv_iq4nl[(v >> 28) & 0xF];
        o[2*w] = mmb_pack2(l0, l1); o[2*w + 1] = mmb_pack2(l2, l3); o[8 + 2*w] = mmb_pack2(h0, h1); o[8 + 2*w + 1] = mmb_pack2(h2, h3);
    }
}
int    mmb_shadow_mode(){ return 2; }
bool   mmb_shadow()    { return mmb_shadow_mode() != 0; }
bool   mmb_shadow_q6k(){ return mmb_shadow_mode() >= 1; }
size_t mmb_shadow_cap(){ return (size_t) 6144 << 20; }
static bool mmb_is_resident_q6k(const ggml_tensor * w) { return w && w->type == GGML_TYPE_Q6_K && w->op == GGML_OP_NONE && w->data && w->buffer && w->ne[2] == 1 && w->ne[3] == 1 && ggml_is_contiguous(w) && w->ne[0] % 256 == 0 && w->ne[1] <= 32768; }
static bool mmb_is_resident_iq4(const ggml_tensor * w) { return w && w->type == GGML_TYPE_IQ4_NL && w->op == GGML_OP_NONE && w->data && w->buffer && w->ne[2] == 1 && w->ne[3] == 1 && ggml_is_contiguous(w); }
static bool mmb_is_row_concat(const ggml_tensor * w) {
    return w && w->op == GGML_OP_CONCAT && w->type == GGML_TYPE_IQ4_NL && ggml_get_op_params_i32(w, 0) == 1 && mmb_is_resident_iq4(w->src[0]) && mmb_is_resident_iq4(w->src[1]) &&
           w->src[0]->ne[0] == w->src[1]->ne[0] && w->ne[0] == w->src[0]->ne[0] && w->ne[1] == w->src[0]->ne[1] + w->src[1]->ne[1];
}
static const uint16_t * mmb_shadow_lookup(ggml_backend_cuda_context & ctx, const ggml_tensor * w) {
    if (w->op == GGML_OP_CONCAT) { auto it = mmb_state(ctx).shadow_pair.find({w->src[0]->data, w->src[1]->data}); return it == mmb_state(ctx).shadow_pair.end() ? nullptr : it->second; }
    auto it = mmb_state(ctx).shadow.find(w->data); return it == mmb_state(ctx).shadow.end() ? nullptr : it->second;
}

// RDNA3.5 (gfx1151) only, tuned for qwen4exp shapes. On gfx1151 (ROCm 7.2.1) it lost to MMQ on other archs: dense qwen35 prefill 3.4-3.9x slower, MoE 14-28% (PR #75).
// So each backend context opts in by model arch. Drop the opt-in when mmb matches MMQ on those archs.
bool mmb_enabled(const ggml_backend_cuda_context & ctx) {
    return ctx.mmb_opt_in && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[ctx.device].cc);
}
int  mmb_min_t()   { return 512; }
int  mmb_f32split_mode(){ return 2; }
bool mmb_f32split() { return true; }
bool mmb_bf16w()    { return true; }
bool mmb_hc16()    { return true; }
int  mmb_tall_mode(){ return 2; }
bool mmb_tall()    { return mmb_tall_mode() != 0; }
bool mmb_gatemix_flag() { return true; }
bool mmb_down16_flag() { return true; }
bool mmb_glu()     { static const bool v = getenv("MMB_GLU") ? atoi(getenv("MMB_GLU")) != 0 : true; return v; }

} // namespace

const uint16_t * ggml_cuda_mmb_cache_lookup(ggml_backend_cuda_context & ctx, const ggml_tensor * t) {
    const ggml_tensor * root = mmb_root(t);
    for (auto & work : mmb_state(ctx).streams) {
        for (auto & e : work.slots) if (e.buf && e.root == root && e.data == t->data) return e.buf->get();
    }
    for (auto & e : mmb_workspace(ctx).cache) if (e.root == root && e.data == t->data) return e.buf->get();
    return nullptr;
}
uint16_t * ggml_cuda_mmb_slot_reserve(ggml_backend_cuda_context & ctx, int slot, const ggml_tensor * t, size_t n) {
    mmb_cache_entry & e = mmb_workspace(ctx).slots[slot];
    if (e.buf && mmb_workspace(ctx).slot_cap[slot] < n) {
#ifdef USE_CUDA_GRAPH
        if ((ggml_backend_cuda_context::paoai_35b_p21_harden_mask() & 1) != 0) {
            ctx.invalidate_cuda_graphs();
        }
#endif
        delete e.buf; e.buf = nullptr;
    }
    if (!e.buf) { e.buf = new ggml_cuda_pool_alloc<uint16_t>(ctx.pool(), n); mmb_workspace(ctx).slot_cap[slot] = n; }
    e.root = mmb_root(t); e.data = t->data; e.n = n;
    return e.buf->get();
}
void ggml_cuda_mmb_marks_clear(ggml_backend_cuda_context & ctx) { if (ctx.mmb) { ctx.mmb->bf16_only.clear(); ctx.mmb->fp16_only.clear(); } }
size_t ggml_cuda_mmb_marks_count(ggml_backend_cuda_context & ctx) { return ctx.mmb ? (ctx.mmb->bf16_only.size() + ctx.mmb->fp16_only.size()) : 0; }
void ggml_cuda_mmb_mark_bf16_only(ggml_backend_cuda_context & ctx, const ggml_tensor * t) { mmb_state(ctx).bf16_only.insert(t); }
bool ggml_cuda_mmb_is_bf16_only(ggml_backend_cuda_context & ctx, const ggml_tensor * t) { return ctx.mmb && ctx.mmb->bf16_only.count(t) > 0; }
int ggml_cuda_pao_35b_moe_pp_v2_mode() {
    static const int v = []() {
        const char * e = getenv("PAOAI_35B_MOE_PP_V2");
        if (!e || !e[0]) return 1; // SEALED default ON (FP16 down16); set =0 for P2 rollback or =2 for F32 down
        return atoi(e);
    }();
    return v;
}
bool ggml_cuda_pao_35b_p8b_moe_q6q8_on() {
    static const bool v = []() {
        const char * e = getenv("PAOAI_35B_P8B_MOE_Q6Q8");
        if (!e || !e[0]) return 1 != 0;
        return atoi(e) != 0;
    }();
    return v;
}

int ggml_cuda_pao_35b_p12_fuse_mask() {
    static const int v = []() {
        const char * e = getenv("PAOAI_35B_P12_FUSE");
        if (!e || !e[0]) return 14;
        return atoi(e);
    }();
    return v;
}

int ggml_cuda_pao_35b_p13_fuse_mask() {
    static const int v = []() {
        const char * e = getenv("PAOAI_35B_P13_FUSE");
        if (!e || !e[0]) return 15;
        return atoi(e);
    }();
    return v;
}

void ggml_cuda_mmb_mark_fp16_only(ggml_backend_cuda_context & ctx, const ggml_tensor * t) { mmb_state(ctx).fp16_only.insert(t); }
bool ggml_cuda_mmb_is_fp16_only(ggml_backend_cuda_context & ctx, const ggml_tensor * t) { return ctx.mmb && ctx.mmb->fp16_only.count(t) > 0; }
// 6s: copy MMB_IQ2XXS_FAST (default 1) to the device flag once per device, before the first MMB launch on it
static void mmb_iq2xxs_fast_init(const int device) {
    static bool done[GGML_CUDA_MAX_DEVICES] = {};
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || done[device]) return;
    done[device] = true;
    const int v = getenv("MMB_IQ2XXS_FAST") ? (atoi(getenv("MMB_IQ2XXS_FAST")) != 0) : 1;
    const int pf = getenv("MMB_IQ2XXS_PREFETCH") ? (atoi(getenv("MMB_IQ2XXS_PREFETCH")) != 0) : 1;
    const int v4 = getenv("MMB_IQ4XS_FAST") ? (atoi(getenv("MMB_IQ4XS_FAST")) != 0) : 1;
    const int pf4 = getenv("MMB_IQ4XS_PREFETCH") ? (atoi(getenv("MMB_IQ4XS_PREFETCH")) != 0) : 1;
    ggml_cuda_set_device(device);
#if defined(GGML_USE_HIP)
    CUDA_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(mmb_iq2xxs_fast_dev), &v, sizeof(v)));   // blocking, once, before any graph capture
    CUDA_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(mmb_iq2xxs_pf_dev), &pf, sizeof(pf)));
    CUDA_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(mmb_iq4xs_fast_dev), &v4, sizeof(v4)));
    CUDA_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(mmb_iq4xs_pf_dev), &pf4, sizeof(pf4)));
#else
    CUDA_CHECK(cudaMemcpyToSymbol(mmb_iq2xxs_fast_dev, &v, sizeof(v)));
    CUDA_CHECK(cudaMemcpyToSymbol(mmb_iq2xxs_pf_dev, &pf, sizeof(pf)));
    CUDA_CHECK(cudaMemcpyToSymbol(mmb_iq4xs_fast_dev, &v4, sizeof(v4)));
    CUDA_CHECK(cudaMemcpyToSymbol(mmb_iq4xs_pf_dev, &pf4, sizeof(pf4)));
#endif
    GGML_LOG_INFO("MMB: IQ2_XXS fast=%d pf=%d, IQ4_XS fast=%d pf=%d\n", v, pf, v4, pf4);
}

void ggml_cuda_mmb_begin_graph(ggml_backend_cuda_context & ctx) {
    mmb_iq2xxs_fast_init(ctx.device);
    if (!ctx.mmb) return;
    for (auto & work : mmb_state(ctx).streams) {
        for (auto & e : work.cache) delete e.buf;
        work.cache.clear();
        for (auto & e : work.cache16) delete e.buf;   // PaoAI (FU D3)
        work.cache16.clear();
        work.nof32.clear();   // PaoAI (Mini-spec JY)
        work.f32_gens.clear();   // P2-L3
        for (auto & e : work.slots) { e.root = nullptr; e.data = nullptr; e.n = 0; }
        work.p20_w_root = nullptr;
        work.p20_w_data = nullptr;
        work.p20_w_rows_done = 0;
    }
}
void ggml_cuda_mmb_release_all(ggml_backend_cuda_context & ctx) {
    if (!ctx.mmb) return;
    ggml_cuda_mmb_begin_graph(ctx);
    for (auto & work : ctx.mmb->streams) {
        for (auto & e : work.slots) delete e.buf;
        if (work.p20_w_f16) { CUDA_CHECK(cudaFree(work.p20_w_f16)); work.p20_w_f16 = nullptr; work.p20_w_cap_rows = 0; }
    }
    for (auto & e : ctx.mmb->shadow) CUDA_CHECK(cudaFree(e.second));
    for (auto & e : ctx.mmb->shadow_pair) CUDA_CHECK(cudaFree(e.second));
    delete ctx.mmb;
    ctx.mmb = nullptr;
}
// A producer writes the BF16 copy of t itself: the entry is found by the MMB GEMM that reads t next.
uint16_t * ggml_cuda_mmb_cache_produce(ggml_backend_cuda_context & ctx, const ggml_tensor * t, size_t n) {
    if (!mmb_enabled(ctx)) return nullptr;
    return mmb_cache_insert(ctx, t, n);
}
// PaoAI (Mini-spec JY, roadmap § 6l-E.19.23): a producer writes F1's f16 copy of t itself, keyed the way mmb_f16_activation looks it
// up (t's root, t's data, n elements); f32_skipped = t carries the 16-bit-only mark and its F32 data is never written
uint16_t * ggml_cuda_rf4_f16_produce(ggml_backend_cuda_context & ctx, const ggml_tensor * t, size_t n, bool f32_skipped) {
    auto & w = mmb_workspace(ctx); auto & c = w.cache16; const ggml_tensor * root = mmb_root(t);
    if (c.size() >= mmb_cache_max()) { delete c.front().buf; c.erase(c.begin()); }
    auto * buf = new ggml_cuda_pool_alloc<uint16_t>(ctx.pool(), n);
    c.push_back({root, t->data, n, buf, mmb_cache16_next_gen()});
    if (f32_skipped) w.nof32.push_back(root);
    return buf->get();
}
bool ggml_cuda_rf4_in16() {
    static const bool v = !getenv("GGML_CUDA_ROCMFP4_IN16") || atoi(getenv("GGML_CUDA_ROCMFP4_IN16")) != 0;
    return v;
}
uint16_t * ggml_cuda_mmb_cache_reserve(ggml_backend_cuda_context & ctx, const ggml_tensor * t, size_t n) {
    if (!mmb_enabled(ctx) || ggml_nrows(t) < mmb_min_t()) return nullptr;
    return ggml_cuda_mmb_slot_reserve(ctx, 0, t, n);
}

bool ggml_cuda_mmb_supported_mm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (!mmb_enabled(ctx)) return false;
    const bool quant = mmb_quant_type(src0->type);
    const bool bf16w = src0->type == GGML_TYPE_BF16 && mmb_bf16w();
    const bool f32w  = src0->type == GGML_TYPE_F32 && mmb_f32split();
    if (quant && src0->ne[0] % ggml_blck_size(src0->type) != 0) return false;
    if ((!quant && !bf16w && !f32w) || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (src0->ne[2] != 1 || src0->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    const int64_t K = src0->ne[0], M = src0->ne[1];
    if ((f32w ? K % 32 : K % 64) != 0 || src1->ne[0] != K || dst->ne[0] != M) return false;
    const int64_t T = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (T < mmb_min_t() || T > INT32_MAX / 4) return false;
    return ggml_nrows(dst) == T;
}

bool ggml_cuda_mmb_supported_mmid(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst) {
    if (!mmb_enabled(ctx)) return false;
    if (!mmb_quant_type(src0->type) || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    const int64_t K = src0->ne[0], M = src0->ne[1], E = src0->ne[2];
    if (src0->ne[3] != 1 || K % 64 != 0 || E < 1 || E > 1024) return false;
    if (K % ggml_blck_size(src0->type) != 0) return false;
    const int64_t n_used = ids->ne[0], T = ids->ne[1];
    if (src1->ne[0] != K || src1->ne[3] != 1 || src1->ne[2] != T) return false;
    if (src1->ne[1] != 1 && src1->ne[1] != n_used) return false;
    if (dst->ne[0] != M || dst->ne[1] != n_used || dst->ne[2] != T || dst->ne[3] != 1) return false;
    if (ids->nb[0] != sizeof(int32_t) || ids->ne[2] != 1 || ids->ne[3] != 1) return false;
    if (T < mmb_min_t() || n_used > 64 || (T * n_used) >> 16 >= 1024) return false;   // tile index must fit in 16 bits per expert
    return true;
}

// geometry ggml_cuda_mul_mat_mmb picks for an F32 weight with M > 64; the fused scorer only takes 0 and 5
static int mmb_f32_tile_for(int M) {
    static const int FT_env = getenv("MMB_F32_TILE") ? atoi(getenv("MMB_F32_TILE")) : -1;
    return FT_env >= 0 ? FT_env : (M <= 1024 ? 5 : 0);
}

// PaoAI (LCF F2): ggml_cuda_mmb_supported_mm's conditions for F32 keys (the f32w case), with its column floor (mmb_min_t()) replaced
// by 4 to 16 columns; used only with PAOAI_IDX_SCORE_WRITE=1
static bool paoai_mmb_idx_score_write_ok(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * dst) {
    if (!mmb_enabled(ctx) || !mmb_f32split()) return false;
    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (src0->ne[2] != 1 || src0->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    const int64_t K = src0->ne[0], M = src0->ne[1];
    if (K % 32 != 0 || src1->ne[0] != K || dst->ne[0] != M) return false;
    const int64_t T = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (T < 4 || T > 16) return false;
    return ggml_nrows(dst) == T;
}

bool ggml_cuda_mmb_idx_score_supported(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * mm, int heads) {
    // PaoAI Phase P21B (TG-5): Wave32 fused T=4..64 decode/verify scorer + direct F16 qsa_keys support (all T>=4)
    const int p21_tg_m = pao_35b_p21_idx_tg_mask_mmb();
    if (p21_tg_m != 0 && heads == 4 && mmb_enabled(ctx)) {
        const bool src0_f16 = (src0->type == GGML_TYPE_F16);
        const bool src0_f32 = (src0->type == GGML_TYPE_F32);
        const int64_t K = src0->ne[0], M = src0->ne[1];
        const int64_t T = src1->ne[1] * src1->ne[2] * src1->ne[3];
        const bool align_ok = (!src0->data || (((uintptr_t) src0->data) & 15) == 0) &&
                              (!src1->data || (((uintptr_t) src1->data) & 15) == 0);
        if (K == 128 && M > 64 && T >= 4 && (T & 3) == 0 &&
                src0->ne[2] == 1 && src0->ne[3] == 1 &&
                src1->ne[0] == 128 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
                src1->type == GGML_TYPE_F32 && mm->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(mm) &&
                ggml_nrows(mm) == T && align_ok) {
            if (((p21_tg_m & 1) != 0 && (src0_f32 || src0_f16) && T <= 64) ||
                    ((p21_tg_m & 2) != 0 && src0_f16 && (T >= mmb_min_t() || (p21_tg_m & 1) != 0))) {
                return true;
            }
        }
    }
    // PaoAI (LCF F2): with PAOAI_IDX_SCORE_WRITE=1 also 4 to 16 columns (the writing steps); unset = the general check only
    static const bool paoai_score_write = getenv("PAOAI_IDX_SCORE_WRITE") != nullptr && atoi(getenv("PAOAI_IDX_SCORE_WRITE")) != 0;
    const bool paoai_few = paoai_score_write && paoai_mmb_idx_score_write_ok(ctx, src0, src1, mm);
    if (heads != 4 || src0->type != GGML_TYPE_F32 || !(paoai_few || ggml_cuda_mmb_supported_mm(ctx, src0, src1, mm))) return false;
    const int64_t M = src0->ne[1], T = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (M <= 64 || T % 4 != 0 || src1->ne[2] != 1 || src1->ne[3] != 1) return false;
    const int FT = mmb_f32_tile_for((int) M);
    return FT == 0 || FT == 5;
}

void ggml_cuda_mmb_idx_score(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const int32_t * tails, const int32_t * starts) {
    cudaStream_t stream = ctx.stream();
    const int K = (int) src0->ne[0], M = (int) src0->ne[1];
    const int T = (int) (src1->ne[1] * src1->ne[2] * src1->ne[3]);
    const float * X = (const float *) src1->data; float * D = (float *) dst->data;
    const int p21_tg_m = pao_35b_p21_idx_tg_mask_mmb();
    const bool src0_f16 = (src0->type == GGML_TYPE_F16);

    // PaoAI Phase P21B (TG-5): Wave32 PM4-clean fused decode/verify scorer for Q=1..16 (T=4..64)
    if ((p21_tg_m & 1) != 0 && K == 128 && M > 64 && T >= 4 && T <= 64 && (T & 3) == 0 &&
            (src0_f16 || src0->type == GGML_TYPE_F32) &&
            (((uintptr_t) src0->data) & 15) == 0 && (((uintptr_t) src1->data) & 15) == 0) {
        const unsigned grid = (unsigned) ((M + 63) / 64);
        if (src0_f16) {
            if (T <= 16) {
                pao_p21_idx_score_tg_wmma_kernel<true, 16, 128><<<grid, 128, 0, stream>>>(src0->data, X, D, M, T, tails, starts);
            } else if (T <= 32) {
                pao_p21_idx_score_tg_wmma_kernel<true, 32, 128><<<grid, 128, 0, stream>>>(src0->data, X, D, M, T, tails, starts);
            } else {
                pao_p21_idx_score_tg_wmma_kernel<true, 64, 256><<<grid, 256, 0, stream>>>(src0->data, X, D, M, T, tails, starts);
            }
        } else {
            if (T <= 16) {
                pao_p21_idx_score_tg_wmma_kernel<false, 16, 128><<<grid, 128, 0, stream>>>(src0->data, X, D, M, T, tails, starts);
            } else if (T <= 32) {
                pao_p21_idx_score_tg_wmma_kernel<false, 32, 128><<<grid, 128, 0, stream>>>(src0->data, X, D, M, T, tails, starts);
            } else {
                pao_p21_idx_score_tg_wmma_kernel<false, 64, 256><<<grid, 256, 0, stream>>>(src0->data, X, D, M, T, tails, starts);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // Direct F16 qsa_keys path for non-P20 prefill / medium T > 64 (all M > 64)
    if (src0_f16 && K == 128 && M > 64) {
        ggml_cuda_pool_alloc<uint16_t> xh(ctx.pool(), (size_t) T * K);
        const int64_t n = (int64_t) T * K;
        mmb_f32_to_f16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(X, xh.get(), n);
        pao_p19_idx_score_k128_2wg_kernel<64, 64, 2, true><<<(M + 63) / 64, MMB_NT, 0, stream>>>(src0->data, xh.get(), D, M, T, tails, starts);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const float * W = (const float *) src0->data;
    // keys-stationary scorer for the wide case (MMB_IDX_SCORE_V2=0 keeps the split kernel; same result)
    static const bool v2 = getenv("MMB_IDX_SCORE_V2") == nullptr || atoi(getenv("MMB_IDX_SCORE_V2")) != 0;
    if (v2 && mmb_f32_tile_for(M) == 0 && K <= 128 && K % 16 == 0) {
        ggml_cuda_pool_alloc<uint16_t> xh(ctx.pool(), (size_t) T * K);
        const int64_t n = (int64_t) T * K;
        mmb_f32_to_f16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(X, xh.get(), n);
        if ((pao_35b_p19_pp_mask_mmb() & 8) != 0 && K == 128) {
            pao_p19_idx_score_k128_2wg_kernel<64, 64, 2, false><<<(M + 63) / 64, MMB_NT, 0, stream>>>(W, xh.get(), D, M, T, tails, starts);
        } else {
            mmb_idx_score_kernel<64, 64, 2><<<(M + 63) / 64, MMB_NT, 0, stream>>>(W, xh.get(), D, M, K, T, tails, starts);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (mmb_f32_tile_for(M) == 5) {
        dim3 g((M + 31) / 32, (T + 63) / 64);
        mmb_f32split_kernel<32, 64, 16, 16, true, false, 1><<<g, MMB_NT, 0, stream>>>(W, X, D, M, K, T, nullptr, nullptr, 0, tails, starts);
    } else {
        dim3 g((M + 127) / 128, (T + 127) / 128);
        mmb_f32split_kernel<128, 128, 32, 64, true, false, 1><<<g, MMB_NT, 0, stream>>>(W, X, D, M, K, T, nullptr, nullptr, 0, tails, starts);
    }
    CUDA_CHECK(cudaGetLastError());
}

int ggml_cuda_pao_35b_p21_idx_tg_mask() {
    return pao_35b_p21_idx_tg_mask_mmb();
}

int ggml_cuda_pao_35b_p20_idx_mask() {
    static const int m = []() {
        const char * e = getenv("PAOAI_35B_P20_IDX");
        return (e && e[0]) ? atoi(e) : 9; // sealed default ON (Bit 1 PP-9 | Bit 8 L39 store_only); =0 exact P19 rollback
    }();
    return m;
}

void ggml_cuda_pao_p20_idx_score_topk_expand(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * score_scratch,
        int w_max_M,
        const int32_t * tails, const int32_t * starts,
        const char * cells, size_t cell_row_bytes,
        const char * tail, size_t tail_row_bytes,
        char * out_ptr, size_t out_row_bytes) {
    cudaStream_t stream = ctx.stream();
    const int K = (int) src0->ne[0];
    const int M = (int) src0->ne[1];
    const int T = (int) (src1->ne[1] * src1->ne[2] * src1->ne[3]);
    const int Q = T >> 2;
    GGML_ASSERT(K == 128 && (T & 3) == 0 && M >= 512 && Q >= 1);

    const float * X = (const float *) src1->data;
    const uint16_t * W_f16_ptr = nullptr;

    // 1. Zero-copy direct F16 qsa_cache when src0 is already GGML_TYPE_F16 (P21B Bit 2); else P21A-hardened W_f16 cache!
    if (src0->type == GGML_TYPE_F16) {
        W_f16_ptr = (const uint16_t *) src0->data;
    } else {
        const float * W = (const float *) src0->data;
        const ggml_tensor * w_root = mmb_root(src0);
        const int target_M = (w_max_M >= M) ? w_max_M : M;
        auto & work = mmb_workspace(ctx);
        if ((size_t) target_M > work.p20_w_cap_rows) {
            const bool p21_harden = (ggml_backend_cuda_context::paoai_35b_p21_harden_mask() & 1) != 0;
            // Pre-allocate >= 65536 rows (16 MiB) covering 0..256K with 0 reallocs; if >256K grows, invalidate HIP/PM4 graphs before free!
            const size_t new_cap = p21_harden
                ? std::max<size_t>((size_t) target_M + 2048, (size_t) 65536)
                : ((size_t) target_M + 2048);
            if (work.p20_w_f16) {
#ifdef USE_CUDA_GRAPH
                if (p21_harden) {
                    ctx.invalidate_cuda_graphs();
                }
#endif
                CUDA_CHECK(cudaFree(work.p20_w_f16));
                work.p20_w_f16 = nullptr;
                work.p20_w_cap_rows = 0;
            }
            CUDA_CHECK(cudaMalloc(&work.p20_w_f16, new_cap * 128 * sizeof(uint16_t)));
            work.p20_w_cap_rows = new_cap;
            work.p20_w_root = nullptr;
            work.p20_w_data = nullptr;
            work.p20_w_rows_done = 0;
        }
        if (work.p20_w_root != w_root || work.p20_w_data != src0->data) {
            work.p20_w_root = w_root;
            work.p20_w_data = src0->data;
            work.p20_w_rows_done = 0;
        }
        if (target_M > work.p20_w_rows_done) {
            const int r0 = work.p20_w_rows_done;
            const int dr = target_M - r0;
            const int64_t n_vec8 = (int64_t) dr * 16;
            pao_p20_f32_to_f16_vec8_kernel<<<(unsigned) ((n_vec8 + 255) / 256), 256, 0, stream>>>(
                    W + (size_t) r0 * 128, work.p20_w_f16 + (size_t) r0 * 128, n_vec8);
            work.p20_w_rows_done = target_M;
        }
        W_f16_ptr = work.p20_w_f16;
    }

    // 2. Convert full strip X (F32 -> F16) once into MALL-hot pool buffer (0.5 MB for Q=512)
    ggml_cuda_pool_alloc<uint16_t> xh(ctx.pool(), (size_t) T * 128);
    {
        const int64_t n_vec8 = (int64_t) T * 16;
        pao_p20_f32_to_f16_vec8_kernel<<<(unsigned) ((n_vec8 + 255) / 256), 256, 0, stream>>>(X, xh.get(), n_vec8);
    }

    // 3. Pick 30 MB MALL-resident sub_Q in {64, 128, 256, 512} (sub_Q=512 @ <=64K, sub_Q=256 @ 128K -> 100% MALL-resident!)
    // PaoAI Phase P22 (PP-11, Bit 2): when W_f16 + min Du (sub_Q=64) already exceeds 30 MB MALL (>=~384K ctx),
    // shrinking sub_Q to 64 gives zero MALL hit while reloading W_f16 8x from DRAM — keep sub_Q=512 instead!
    static const int p22_longctx_mmb = []() {
        const char * e = getenv("PAOAI_35B_P22_LONGCTX");
        return (e && e[0]) ? atoi(e) : 7; // sealed default ON (LEAK-2 + PP-11 + sparse pack/ctkd); =0 exact P21 rollback
    }();
    constexpr size_t mall_budget = (30ull << 20);
    const int M_stride = (M + 7) & ~7;
    const size_t w_bytes = (size_t) M * 128 * sizeof(uint16_t);
    int sub_Q = 512;
    const bool p22_bypass_mall_shrink = ((p22_longctx_mmb & 2) != 0) &&
            ((w_bytes + (size_t) 64 * (size_t) M_stride * sizeof(uint16_t)) > mall_budget);
    if (!p22_bypass_mall_shrink) {
        while (sub_Q > 64 && (w_bytes + (size_t) sub_Q * (size_t) M_stride * sizeof(uint16_t)) > mall_budget) {
            sub_Q >>= 1;
        }
    }
    if (sub_Q > Q) sub_Q = Q;
    const size_t scratch_bytes = ggml_nbytes(score_scratch);
    while (sub_Q > 64 && ((size_t) sub_Q * (size_t) M_stride * sizeof(uint16_t)) > scratch_bytes) {
        sub_Q >>= 1;
    }
    GGML_ASSERT((size_t) sub_Q * (size_t) M_stride * sizeof(uint16_t) <= scratch_bytes);
    uint16_t * Du = (uint16_t *) score_scratch->data;

    // 4. Interleaved sub-strip pipeline: idx_score (writes MALL-hot u16) -> immediately consumed by topk_u16_expand_512!
    for (int q0 = 0; q0 < Q; q0 += sub_Q) {
        const int cur_Q = (q0 + sub_Q <= Q) ? sub_Q : (Q - q0);
        const int cur_T = cur_Q << 2;
        pao_p20_idx_score_f16w_u16out_kernel<64, 64, 2><<<(M + 63) / 64, MMB_NT, 0, stream>>>(
                W_f16_ptr, xh.get() + (size_t) q0 * 4 * 128, Du,
                M, M_stride, cur_T,
                tails ? (tails + q0) : nullptr, starts);
        pao_p20_topk_u16_expand_512_kernel<<<(unsigned) cur_Q, 512, 0, stream>>>(
                Du, M, M_stride,
                cells, cell_row_bytes,
                tail + (size_t) q0 * tail_row_bytes, tail_row_bytes,
                out_ptr + (size_t) q0 * out_row_bytes, out_row_bytes);
    }
    CUDA_CHECK(cudaGetLastError());
}


void ggml_cuda_mul_mat_mmb(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();
    const int K = (int) src0->ne[0], M = (int) src0->ne[1];
    const int T = (int) (src1->ne[1] * src1->ne[2] * src1->ne[3]);
    if (src0->type == GGML_TYPE_F32) {
        const float * W = (const float *) src0->data, * X = (const float *) src1->data; float * D = (float *) dst->data;
        if ((pao_35b_p9_pp_mask() & 2) != 0 && (K % 64) == 0) {
            const uint16_t * rsh = mmb_shadow_lookup(ctx, src0);
            if (rsh) {
                const uint16_t * xhp = mmb_bf16_activation(ctx, src1, (size_t) T * K, stream);
                if (M <= 128) {
                    dim3 g((M + 63) / 64, (T + 15) / 16);
                    pao_d2_dense_kernel<64, 16, 32, 16, 2, 64, false, 4><<<g, 64, 0, stream>>>((const uint8_t *) rsh, xhp, D, (uint16_t *) nullptr, true, M, K, T);
                } else {
                    dim3 g((M + 127) / 128, (T + 63) / 64);
                    pao_d2_dense_kernel<128, 64, 32, 32, 2, 256, false, 2><<<g, 256, 0, stream>>>((const uint8_t *) rsh, xhp, D, (uint16_t *) nullptr, true, M, K, T);
                }
                CUDA_CHECK(cudaGetLastError()); return;
            }
        }
        // MMB_F32_TILE narrows the M>64 F32 GEMM (e.g. the M=512 MoE router) for more blocks per ubatch chunk.
        // 0 keeps master's 128x128 tile. Valid geometries satisfy (8/WAVES_M)*WTN == BN (the kernel's static_assert).
        // Default: 5 (32x64) for M <= 1024 (the M=512 router: 87 -> 77 ms per pp4096 on gfx1151, about -0.4% GPU time),
        // 128x128 above, where the narrow tile would reload the activations ~3x more per output. Every geometry keeps the
        // per-output K order, so the output is the same.
        static const int FT_env = getenv("MMB_F32_TILE") ? atoi(getenv("MMB_F32_TILE")) : -1;
        const int FT = FT_env >= 0 ? FT_env : (M <= 1024 ? 5 : 0);
        // MMB_F32_SMALL: M <= 64 (ssm_alpha / ssm_beta [2560 -> 48]) launches only T/128 blocks at 64x128 (32 at 4096 tokens
        // on 40 CUs); narrower token tiles give 2-4x the blocks with the same per-output K order (bit-identical)
        static const int FS = getenv("MMB_F32_SMALL") ? atoi(getenv("MMB_F32_SMALL")) : 2;
        if (M <= 64 && FS == 2) {
            dim3 grid((M + 63) / 64, (T + 31) / 32);
            mmb_f32split_kernel<64, 32, 16, 16, true, false><<<grid, MMB_NT, 0, stream>>>(W, X, D, M, K, T);
        } else if (M <= 64 && FS == 1) {
            dim3 grid((M + 63) / 64, (T + 63) / 64);
            mmb_f32split_kernel<64, 64, 16, 32, true, false><<<grid, MMB_NT, 0, stream>>>(W, X, D, M, K, T);
        } else if (M <= 64) {
            dim3 grid((M + 63) / 64, (T + 127) / 128);
            mmb_f32split_kernel<64, 128, 16, 64, true, false><<<grid, MMB_NT, 0, stream>>>(W, X, D, M, K, T);
        } else if (FT == 1) { dim3 g((M + 63) / 64,  (T + 127) / 128); mmb_f32split_kernel< 64, 128, 32, 32, true, false><<<g, MMB_NT, 0, stream>>>(W, X, D, M, K, T); }
        else if (FT == 4)   { dim3 g((M + 31) / 32,  (T + 127) / 128); mmb_f32split_kernel< 32, 128, 32, 16, true, false><<<g, MMB_NT, 0, stream>>>(W, X, D, M, K, T); }
        else if (FT == 5)   { dim3 g((M + 31) / 32,  (T + 63) / 64);   mmb_f32split_kernel< 32,  64, 16, 16, true, false><<<g, MMB_NT, 0, stream>>>(W, X, D, M, K, T); }
        else if (FT == 6)   { dim3 g((M + 63) / 64,  (T + 63) / 64);   mmb_f32split_kernel< 64,  64, 32, 16, true, false><<<g, MMB_NT, 0, stream>>>(W, X, D, M, K, T); }
        else                { dim3 g((M + 127) / 128,(T + 127) / 128); mmb_f32split_kernel<128, 128, 32, 64, true, false><<<g, MMB_NT, 0, stream>>>(W, X, D, M, K, T);
        }
        CUDA_CHECK(cudaGetLastError()); return;
    }
    if (src0->type == GGML_TYPE_Q8_0) {
        const bool npu_ok = !pao_npu_unified_mode() || T >= PAO_NPU_UNIFIED_MIN_T;
        if (npu_ok && pao_npu_enabled() && pao_npu_will_take_kind(src0->name)) {
            if (pao_npu_pack_f32_supported()) {
                const unsigned long long f32_gen = mmb_f32_gen_get(ctx, src1, (size_t) T * K);
                if (pao_npu_take_f32(ctx, src0, (const float *) src1->data, T, K, M, dst, f32_gen)) return;
            } else {
                unsigned long long xgen = 0;
                const uint16_t * xh = mmb_f16_activation(ctx, src1, (size_t) T * K, stream, &xgen);
                if (pao_npu_take(ctx, src0, xh, T, K, M, dst, xgen)) return;
            }
        }
    }
    const uint16_t * xhp = mmb_bf16_activation(ctx, src1, (size_t) T * K, stream);
    const uint8_t * W = (const uint8_t *) src0->data; float * D = (float *) dst->data;
    if (mmb_tall() && src0->type == GGML_TYPE_IQ4_NL && M <= 384 && K >= 4096 && T >= 2048) {   // tall-M tile: HC down|inject [10240 -> 324], activations read once
        static const int wide = mmb_tall_mode() >= 2;
        if (wide) { dim3 grid(1, (T + 63) / 64); mmb_dense_kernel<384, 64, 96, 32, 0><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, (uint16_t *) nullptr, true, M, K, T); }
        else      { dim3 grid(1, (T + 31) / 32); mmb_dense_kernel<384, 32, 96, 16, 0><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, (uint16_t *) nullptr, true, M, K, T); }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    // Q8_0 HC down [10240 -> 320]: at 128x128 tiles only 3x(T/128) blocks with a K=10240 loop (occupancy-bound).
    // Narrower tiles keep the per-output K accumulation order (bit-identical) but launch 3-10x more blocks.
    // MMB_HCD_TILE: 0 = generic path, 1 <64,128,32,32>, 2 <32,128,32,16>, 3 <64,64,32,16>, 4 <32,64,16,16>, 5 <64,32,16,16>
    const uint16_t * hc_shadow = mmb_is_hc_q8(src0) ? mmb_shadow_lookup(ctx, src0) : nullptr;
    static const int HCD = getenv("MMB_HCD_TILE") ? atoi(getenv("MMB_HCD_TILE")) : 3;
    if (HCD && src0->type == GGML_TYPE_Q8_0 && M <= 384 && K >= 4096 && T >= 512) {
        const bool hbf = ggml_cuda_mmb_blk16() && ggml_cuda_mmb_is_bf16_only(ctx, dst) && (M & 7) == 0;
        uint16_t * Dh2 = hbf ? (uint16_t *) dst->data : nullptr; const bool sf = !hbf;
        if (pao_35b_dense_v2_on() && !hc_shadow) {
            dim3 g((M + 63) / 64, (T + 31) / 32);
            pao_d2_dense_kernel<64, 32, 32, 32, 1, 64, false, 4><<<g, 64, 0, stream>>>(W, xhp, D, Dh2, sf, M, K, T);
            CUDA_CHECK(cudaGetLastError()); return;
        }
        auto go = [&](auto tag, const uint8_t * WP) {
            constexpr int WT = decltype(tag)::value;
            if      (HCD == 1) { dim3 g((M + 63) / 64, (T + 127) / 128); mmb_dense_kernel<64, 128, 32, 32, WT><<<g, MMB_NT, 0, stream>>>(WP, xhp, D, Dh2, sf, M, K, T); }
            else if (HCD == 2) { dim3 g((M + 31) / 32, (T + 127) / 128); mmb_dense_kernel<32, 128, 32, 16, WT><<<g, MMB_NT, 0, stream>>>(WP, xhp, D, Dh2, sf, M, K, T); }
            else if (HCD == 3) { dim3 g((M + 63) / 64, (T + 63) / 64);   mmb_dense_kernel<64, 64, 32, 16, WT><<<g, MMB_NT, 0, stream>>>(WP, xhp, D, Dh2, sf, M, K, T); }
            else if (HCD == 4) { dim3 g((M + 31) / 32, (T + 63) / 64);   mmb_dense_kernel<32, 64, 16, 16, WT><<<g, MMB_NT, 0, stream>>>(WP, xhp, D, Dh2, sf, M, K, T); }
            else if (HCD == 6) { dim3 g(1, (T + 31) / 32);               mmb_dense_kernel<384, 32, 96, 16, WT><<<g, MMB_NT, 0, stream>>>(WP, xhp, D, Dh2, sf, M, K, T); }
            else               { dim3 g((M + 63) / 64, (T + 31) / 32);   mmb_dense_kernel<64, 32, 16, 16, WT><<<g, MMB_NT, 0, stream>>>(WP, xhp, D, Dh2, sf, M, K, T); }
        };
        if (hc_shadow) go(std::integral_constant<int, 2>{}, (const uint8_t *) hc_shadow);
        else           go(std::integral_constant<int, 1>{}, W);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const uint16_t * shadow_pre = ((src0->type == GGML_TYPE_IQ4_NL && mmb_shadow()) || src0->type == GGML_TYPE_Q6_K) ? mmb_shadow_lookup(ctx, src0) : nullptr;
    const bool big = (M >= 6144 && K >= 2560) || (shadow_pre && K >= 2560 && T >= 4096);
    uint16_t * Dh = (mmb_hc16() && K == 320 && M == 10240) ? ggml_cuda_mmb_slot_reserve(ctx, 1, dst, (size_t) T * M) : nullptr;
    bool store_f32 = !(Dh && ggml_cuda_mmb_is_bf16_only(ctx, dst));
    if (ggml_cuda_mmb_blk16() && !Dh && ggml_cuda_mmb_is_bf16_only(ctx, dst) && (M & 7) == 0) {
        Dh = (uint16_t *) dst->data; store_f32 = false;
    }
    dim3 grid((M + 127) / 128, big ? (T + 255) / 256 : (T + 127) / 128);
    const uint16_t * shadow = shadow_pre;
    // MMB_DENSE_TILE narrows the shared-expert / dense GEMM tiles for more blocks per ubatch chunk.
#define MMB_SMALL_DENSE(WT, WP) do { \
    static const int DT_ = getenv("MMB_DENSE_TILE") ? atoi(getenv("MMB_DENSE_TILE")) : 0; \
    if (DT_ == 1) { dim3 gd((M + 63) / 64, (T + 127) / 128); mmb_dense_kernel<64, 128, 32, 32, WT><<<gd, MMB_NT, 0, stream>>>(WP, xhp, D, Dh, store_f32, M, K, T); } \
    else if (DT_ == 2) { dim3 gd((M + 31) / 32, (T + 127) / 128); mmb_dense_kernel<32, 128, 32, 16, WT><<<gd, MMB_NT, 0, stream>>>(WP, xhp, D, Dh, store_f32, M, K, T); } \
    else if (DT_ == 3) { dim3 gd((M + 63) / 64, (T + 63) / 64); mmb_dense_kernel<64, 64, 32, 16, WT><<<gd, MMB_NT, 0, stream>>>(WP, xhp, D, Dh, store_f32, M, K, T); } \
    else { mmb_dense_kernel<128, 128, 32, 64, WT><<<grid, MMB_NT, 0, stream>>>(WP, xhp, D, Dh, store_f32, M, K, T); } \
} while (0)

    if (pao_35b_dense_v2_on() && (shadow || src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_BF16)) {
        const uint8_t * WP = shadow ? (const uint8_t *) shadow : W;
        const bool is_q8 = (!shadow && src0->type == GGML_TYPE_Q8_0);
        auto go_d2 = [&](auto tag) {
            constexpr int WT = decltype(tag)::value;
            if (M <= 128) {
                dim3 g((M + 63) / 64, (T + 15) / 16);
                pao_d2_dense_kernel<64, 16, 32, 16, WT, 64, false, 4><<<g, 64, 0, stream>>>(WP, xhp, D, Dh, store_f32, M, K, T);
                return;
            }
            if (M <= 512 && K >= 2048) {
                dim3 g((M + 127) / 128, (T + 63) / 64);
                pao_d2_dense_kernel<128, 64, 32, 32, WT, 256, false, 2><<<g, 256, 0, stream>>>(WP, xhp, D, Dh, store_f32, M, K, T);
                return;
            }
            if constexpr (WT == 2) {
                dim3 g((M + 127) / 128, (T + 127) / 128);
                if (M >= 4096) pao_d2_dense_kernel<128, 128, 32, 64, 2, 256, true, 2><<<g, 256, 0, stream>>>(WP, xhp, D, Dh, store_f32, M, K, T);
                else           pao_d2_dense_kernel<128, 128, 32, 64, 2, 256, false, 2><<<g, 256, 0, stream>>>(WP, xhp, D, Dh, store_f32, M, K, T);
            } else {
                dim3 g((M + 127) / 128, (T + 127) / 128);
                pao_d2_dense_kernel<128, 128, 32, 64, 1, 256, false, 2><<<g, 256, 0, stream>>>(WP, xhp, D, Dh, store_f32, M, K, T);
            }
        };
        if (is_q8) go_d2(std::integral_constant<int, 1>{});
        else       go_d2(std::integral_constant<int, 2>{});
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (shadow) {
        if (big) mmb_dense_kernel<128, 256, 64, 64, 2><<<grid, MMB_NT, 0, stream>>>((const uint8_t *) shadow, xhp, D, Dh, store_f32, M, K, T);
        else     { MMB_SMALL_DENSE(2, (const uint8_t *) shadow); }
    } else if (src0->type == GGML_TYPE_IQ4_NL) {
        if (big) mmb_dense_kernel<128, 256, 64, 64, 0><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
        else     { MMB_SMALL_DENSE(0, W); }
    } else if (src0->type == GGML_TYPE_Q8_0) {
        if (big) mmb_dense_kernel<128, 256, 64, 64, 1><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
        else     { MMB_SMALL_DENSE(1, W); }
    } else if (mmb_quant_type(src0->type)) {
        mmb_dispatch_quant(src0->type, [&](auto tag) {
            constexpr int WT = decltype(tag)::value;
            if (big) mmb_dense_kernel<128, 256, 64, 64, WT><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
            else     { MMB_SMALL_DENSE(WT, W); }
        });
    } else {
        if (big) mmb_dense_kernel<128, 256, 64, 64, 2><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
        else     { MMB_SMALL_DENSE(2, W); }
    }
    CUDA_CHECK(cudaGetLastError());
}

// PaoAI (Phase TG-1, spec-tg1-wide-verify-pd.md): default-off skinny BN=16 WMMA selector for T in [PAOAI_SKINNY_MIN_T, PAOAI_SKINNY_MAX_T].
// PAOAI_SKINNY_WMMA: unset or 0 = off; 1 = BM=32 (4 WGs/CU on M=5120); 2 = BM=64 (2 WGs/CU on M=5120).
bool ggml_cuda_mmb_rf4_skinny_active(int64_t T, int * mode_out) {
    static const int mode = [] {
        const char * e = getenv("PAOAI_SKINNY_WMMA");
        if (!e || !e[0] || (e[0] == '0' && !e[1])) return 0;
        if (e[0] == '1' && !e[1]) {
            GGML_LOG_INFO("PAOAI_SKINNY_WMMA=1: skinny BN=16 WMMA kernel (BM=32, NT=64) active\n");
            return 1;
        }
        if (e[0] == '2' && !e[1]) {
            GGML_LOG_INFO("PAOAI_SKINNY_WMMA=2: skinny BN=16 WMMA kernel (BM=64, NT=128) active\n");
            return 2;
        }
        GGML_LOG_WARN("PAOAI_SKINNY_WMMA must be unset, 0, 1 or 2 (got \"%s\"); leaving off\n", e);
        return 0;
    }();
    if (mode == 0) {
        return false;
    }
    static const int min_t = [] {
        const char * e = getenv("PAOAI_SKINNY_MIN_T");
        int v = (e && e[0]) ? atoi(e) : 9;
        if (v < 1) v = 1;
        if (v > 16) v = 16;
        return v;
    }();
    static const int max_t = [] {
        const char * e = getenv("PAOAI_SKINNY_MAX_T");
        int v = (e && e[0]) ? atoi(e) : 16;
        if (v < 1) v = 1;
        if (v > 64) v = 64;
        return v;
    }();
    if (T < min_t || T > max_t) {
        return false;
    }
    if (mode_out) {
        *mode_out = mode;
    }
    return true;
}

// PaoAI (Mini-spec FU, D4): types 100 / 101 on RDNA 3.5 with the context's flag set; K a multiple of 64 (type 101: of 128, so its
// last 34-byte step starts 2 bytes into its 36-byte window and the window never passes the row's end); M a multiple of 16 (whole
// 16-row output tiles); at least GGML_CUDA_ROCMFP4_FUSED_MIN rows (read once; default 512, mmb_min_t; set lower for op tests only)
bool ggml_cuda_mmb_rf4_supported(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (!ctx.rocmfp4_fused || !GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[ctx.device].cc)) return false;
    if (src0->type != GGML_TYPE_Q4_0_ROCMFP4 && src0->type != GGML_TYPE_Q4_0_ROCMFP4_FAST) return false;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || src0->ne[2] != 1 || src0->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    const int64_t K = src0->ne[0], M = src0->ne[1];
    if (K % (src0->type == GGML_TYPE_Q4_0_ROCMFP4_FAST ? 128 : 64) != 0 || M % 16 != 0 || src1->ne[0] != K || dst->ne[0] != M) return false;
    static const int64_t floor_t = getenv("GGML_CUDA_ROCMFP4_FUSED_MIN") && atoi(getenv("GGML_CUDA_ROCMFP4_FUSED_MIN")) > 0 ?
        atoi(getenv("GGML_CUDA_ROCMFP4_FUSED_MIN")) : mmb_min_t();
    const int64_t T = src1->ne[1] * src1->ne[2] * src1->ne[3];
    const bool skinny_ok = ggml_cuda_mmb_rf4_skinny_active(T);
    if ((!skinny_ok && T < floor_t) || T > INT32_MAX / 4) return false;
    return ggml_nrows(dst) == T;
}

// PaoAI (Mini-spec FU, roadmap § 6l-E.19.6): a ROCmFP4 matrix (type 100 or 101) from ggml_cuda_mmb_rf4_supported's batches:
// the f16 inputs (shared copy), the fused kernel with the type's own decoder and the f16 matrix step, a 32-bit result in dst.
// The tile split is the dense path's own (128 x 256 for M >= 6144 and K >= 2560, else 128 x 128).
// PaoAI (Mini-spec JM, roadmap § 6l-E.19.14): two settings, read once; unset, the split above is unchanged.
// GGML_CUDA_ROCMFP4_WIDE_MIN=<rows> moves the 128 x 256 tile's row floor (5120 puts the 27B's 5,120-row matrices on it);
// GGML_CUDA_ROCMFP4_NARROW_TAIL=1 takes the 128 x 128 tile when the 128 x 256 tile's last column of words would be half empty
// or less (T % 256 from 1 to 128). Every output keeps the same sums in the same order with either tile: the tile only decides
// which threads compute it.
// PaoAI (Mini-spec JN, roadmap § 6l-E.19.15): unset, the two settings now give that kept choice (a floor of 5120, the narrow tail
// on); GGML_CUDA_ROCMFP4_WIDE_MIN=6144 with GGML_CUDA_ROCMFP4_NARROW_TAIL=0 give the split in the first line above.
void ggml_cuda_mul_mat_mmb_rf4(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();
    const int K = (int) src0->ne[0], M = (int) src0->ne[1];
    const int T = (int) (src1->ne[1] * src1->ne[2] * src1->ne[3]);
    unsigned long long xgen = 0;   // PaoAI (E4 I5)
    const bool npu_ok = !pao_npu_unified_mode() || (T >= PAO_NPU_UNIFIED_MIN_T && !ggml_cuda_mmb_rf4_skinny_active(T));
    if (npu_ok && pao_npu_pack_f32_supported() && pao_npu_will_take_kind(src0->name)) {
        bool is_nof32 = false;
        const uint16_t * xh_cached = mmb_f16_lookup(ctx, src1, (size_t) T * K, &xgen, &is_nof32);
        if (xh_cached) {
            if (pao_npu_take(ctx, src0, xh_cached, T, K, M, dst, xgen)) return;
        } else if (!is_nof32) {
            const unsigned long long f32_gen = mmb_f32_gen_get(ctx, src1, (size_t) T * K);
            if (pao_npu_take_f32(ctx, src0, (const float *) src1->data, T, K, M, dst, f32_gen)) return;
        }
    }
    const uint16_t * xh = mmb_f16_activation(ctx, src1, (size_t) T * K, stream, &xgen);
    if (npu_ok && pao_npu_take(ctx, src0, xh, T, K, M, dst, xgen)) return;   // PaoAI (E2 part D): PAOAI_NPU=1 and one of the 7 kinds
    const uint8_t * W = (const uint8_t *) src0->data; float * D = (float *) dst->data;
    int skinny_mode = 0;
    if (ggml_cuda_mmb_rf4_skinny_active(T, &skinny_mode)) {
        if (skinny_mode == 1) {
            const dim3 g((M + 31) / 32, (T + 15) / 16);
            if (src0->type == GGML_TYPE_Q4_0_ROCMFP4) {
                mmb_rf4_skinny_kernel<MMB_WT_RF4,  32, 4><<<g, 64,  0, stream>>>(W, xh, D, M, K, T);
            } else {
                GGML_ASSERT(src0->type == GGML_TYPE_Q4_0_ROCMFP4_FAST);
                mmb_rf4_skinny_kernel<MMB_WT_RF4F, 32, 4><<<g, 64,  0, stream>>>(W, xh, D, M, K, T);
            }
        } else {
            const dim3 g((M + 63) / 64, (T + 15) / 16);
            if (src0->type == GGML_TYPE_Q4_0_ROCMFP4) {
                mmb_rf4_skinny_kernel<MMB_WT_RF4,  64, 2><<<g, 128, 0, stream>>>(W, xh, D, M, K, T);
            } else {
                GGML_ASSERT(src0->type == GGML_TYPE_Q4_0_ROCMFP4_FAST);
                mmb_rf4_skinny_kernel<MMB_WT_RF4F, 64, 2><<<g, 128, 0, stream>>>(W, xh, D, M, K, T);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    static const int wide_min = getenv("GGML_CUDA_ROCMFP4_WIDE_MIN") && atoi(getenv("GGML_CUDA_ROCMFP4_WIDE_MIN")) > 0 ?
        atoi(getenv("GGML_CUDA_ROCMFP4_WIDE_MIN")) : 5120;
    static const bool narrow_tail = !getenv("GGML_CUDA_ROCMFP4_NARROW_TAIL") || atoi(getenv("GGML_CUDA_ROCMFP4_NARROW_TAIL")) != 0;
    // PaoAI (Mini-spec DT): the alpha/beta tile's setting, read once beside the JM settings: unset or 0 = today's tile;
    // 1 = the 64 x 32 tile; 2 = the 64 x 64 tile; any other value = today's tile and one warning line
    static const int ab_tile_set = [] {
        const char * e = getenv("PAOAI_AB_TILE");
        if (!e || !e[0] || (e[0] == '0' && !e[1])) return 0;
        if (e[0] == '1' && !e[1]) { GGML_LOG_INFO("PAOAI_AB_TILE=1: alpha/beta on the 64x32 tile (WTM 16, WTN 16)\n"); return 1; }
        if (e[0] == '2' && !e[1]) { GGML_LOG_INFO("PAOAI_AB_TILE=2: alpha/beta on the 64x64 tile (WTM 32, WTN 16)\n"); return 2; }
        GGML_LOG_WARN("PAOAI_AB_TILE must be unset, 0, 1 or 2 (got \"%s\"); using today's tile\n", e);
        return 0;
    }();
    // PaoAI (Mini-spec LE, the lever E probe): read once; unset or 0 = today's launches below, unchanged. 1 to 4 = the probe's
    // variant of the 128 x 256 and 128 x 128 kernels (mmb_dense_kernel_le); any other value = today's launches and one warning.
    static const int le_set = [] {
        const char * e = getenv("PAOAI_LE"); const int v = paoai_le_parse(e);
        if (v > 0) GGML_LOG_INFO("PAOAI_LE=%d: the lever E probe's kernel variant (1, 2 = timing only, wrong answers by design; 5, 6, 7 = round le2, same words)\n", v);
        if (v < 0) GGML_LOG_WARN("PAOAI_LE must be unset or 0 to 7 (got \"%s\"); using today's kernels\n", e);
        return v > 0 ? v : 0;
    }();
    const int tail = T % 256;
    const bool big = M >= wide_min && K >= 2560 && !(narrow_tail && tail != 0 && tail <= 128);
    const dim3 grid((M + 127) / 128, big ? (T + 255) / 256 : (T + 127) / 128);
    if (paoai_le_take(le_set, paoai_ab_tile_pick(M, K, T, (int) src0->type, ab_tile_set))) {   // the pick is 0 for type 100 by its own rule
#define PAOAI_LE_GO(WT, N) do { if (big) mmb_dense_kernel_le<128, 256, 64, 64, WT, N><<<grid, MMB_NT, 0, stream>>>(W, xh, D, (uint16_t *) nullptr, true, M, K, T); \
                                else     mmb_dense_kernel_le<128, 128, 32, 64, WT, N><<<grid, MMB_NT, 0, stream>>>(W, xh, D, (uint16_t *) nullptr, true, M, K, T); } while (0)
#define PAOAI_LE_PICK(WT) do { switch (le_set) { case 1: PAOAI_LE_GO(WT, 1); break; case 2: PAOAI_LE_GO(WT, 2); break; case 3: PAOAI_LE_GO(WT, 3); break; case 4: PAOAI_LE_GO(WT, 4); break; case 5: PAOAI_LE_GO(WT, 5); break; case 6: PAOAI_LE_GO(WT, 6); break; case 7: PAOAI_LE_GO(WT, 7); break; default: GGML_ABORT("PAOAI_LE: a setting with no kernel variant"); } } while (0)
        if (src0->type == GGML_TYPE_Q4_0_ROCMFP4) PAOAI_LE_PICK(MMB_WT_RF4);
        else { GGML_ASSERT(src0->type == GGML_TYPE_Q4_0_ROCMFP4_FAST); PAOAI_LE_PICK(MMB_WT_RF4F); }
#undef PAOAI_LE_PICK
#undef PAOAI_LE_GO
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (src0->type == GGML_TYPE_Q4_0_ROCMFP4) {
        if (big) mmb_dense_kernel<128, 256, 64, 64, MMB_WT_RF4><<<grid, MMB_NT, 0, stream>>>(W, xh, D, (uint16_t *) nullptr, true, M, K, T);
        else     mmb_dense_kernel<128, 128, 32, 64, MMB_WT_RF4><<<grid, MMB_NT, 0, stream>>>(W, xh, D, (uint16_t *) nullptr, true, M, K, T);
    } else {
        GGML_ASSERT(src0->type == GGML_TYPE_Q4_0_ROCMFP4_FAST);
        // PaoAI (Mini-spec DT): alpha/beta on a narrower tile -- the pick fires only for alpha/beta's own shape
        // (type 101, WTYPE 9 = MMB_WT_RF4F, M <= 64, K 5,120, T 511 or 512); every other call takes today's
        // launch below unchanged (the same kernels, grids and arguments)
        const int paoai_tile = paoai_ab_tile_pick(M, K, T, (int) src0->type, ab_tile_set);
        if (paoai_tile == 1) {
            int gx = 0, gy = 0;
            paoai_ab_tile_grid(M, T, paoai_tile, &gx, &gy);
            dim3 g(gx, gy);
            mmb_dense_kernel<64, 32, 16, 16, MMB_WT_RF4F><<<g, MMB_NT, 0, stream>>>(W, xh, D, (uint16_t *) nullptr, true, M, K, T); // WTM/WTN 16/16: compile-probe-dt1.json tiles[].args (BM 64, BN 32, WTM 16, WTN 16, WTYPE 9)
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (paoai_tile == 2) {
            int gx = 0, gy = 0;
            paoai_ab_tile_grid(M, T, paoai_tile, &gx, &gy);
            dim3 g(gx, gy);
            mmb_dense_kernel<64, 64, 32, 16, MMB_WT_RF4F><<<g, MMB_NT, 0, stream>>>(W, xh, D, (uint16_t *) nullptr, true, M, K, T); // WTM/WTN 32/16: compile-probe-dt1.json tiles[].args (BM 64, BN 64, WTM 32, WTN 16, WTYPE 9)
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (big) mmb_dense_kernel<128, 256, 64, 64, MMB_WT_RF4F><<<grid, MMB_NT, 0, stream>>>(W, xh, D, (uint16_t *) nullptr, true, M, K, T);
        else     mmb_dense_kernel<128, 128, 32, 64, MMB_WT_RF4F><<<grid, MMB_NT, 0, stream>>>(W, xh, D, (uint16_t *) nullptr, true, M, K, T);
    }
    CUDA_CHECK(cudaGetLastError());
}

// two F32-weight GEMMs [K -> M1] and [K -> M2] (M1 + M2 <= 128) on the same F32 activations, one pass over X
bool ggml_cuda_mmb_f32_dual(ggml_backend_cuda_context & ctx, const ggml_tensor * w1, const ggml_tensor * w2, const ggml_tensor * x,
        ggml_tensor * d1, ggml_tensor * d2) {
    const int K = (int) w1->ne[0], M1 = (int) w1->ne[1], M2 = (int) w2->ne[1];
    const int T = (int) (x->ne[1] * x->ne[2] * x->ne[3]);
    if (w1->type != GGML_TYPE_F32 || w2->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || w2->ne[0] != K || x->ne[0] != K ||
            M1 + M2 > 128 || M1 % 16 != 0 || K % 32 != 0 || !ggml_is_contiguous(w1) || !ggml_is_contiguous(w2) || !ggml_is_contiguous(x) ||
            !ggml_is_contiguous(d1) || !ggml_is_contiguous(d2) || ggml_nelements(d1) != (int64_t) M1 * T || ggml_nelements(d2) != (int64_t) M2 * T) {
        return false;
    }
    const int M = M1 + M2;
    dim3 grid((M + 63) / 64, (T + 31) / 32);
    mmb_f32split_kernel<64, 32, 16, 16, true, false><<<grid, MMB_NT, 0, ctx.stream()>>>((const float *) w1->data, (const float *) x->data,
        (float *) d1->data, M, K, T, (const float *) w2->data, (float *) d2->data, M1);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_mmb_v2_on() {
    static const bool v = [] {
        const char * e = getenv("PAOAI_MMB_V2");
        if (!e || !e[0] || (e[0] == '0' && !e[1])) return false;
        if (e[0] == '1' && !e[1]) {
            GGML_LOG_INFO("PAOAI_MMB_V2=1: dual RF4 GEMM + inline F32->F16\n");
            return true;
        }
        GGML_ABORT("PaoAI P4-L2: PAOAI_MMB_V2=%s is not 0 or 1", e);
    }();
    return v;
}

static bool mmb_rf4_dual_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) return false;
    const uintptr_t a0 = (uintptr_t) a->data, a1 = a0 + ggml_nbytes(a);
    const uintptr_t b0 = (uintptr_t) b->data, b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

bool ggml_cuda_mmb_rf4_dual(ggml_backend_cuda_context & ctx, const ggml_tensor * w1, const ggml_tensor * w2,
        const ggml_tensor * x, ggml_tensor * d1, ggml_tensor * d2) {
    if (!w1 || !w2 || !x || !d1 || !d2) return false;
    if (!GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[ctx.device].cc)) return false;
    if (w1->type != GGML_TYPE_Q4_0_ROCMFP4_FAST || w2->type != GGML_TYPE_Q4_0_ROCMFP4_FAST ||
            x->type != GGML_TYPE_F32 || d1->type != GGML_TYPE_F32 || d2->type != GGML_TYPE_F32) {
        return false;
    }
    if (w1->ne[2] != 1 || w1->ne[3] != 1 || w2->ne[2] != 1 || w2->ne[3] != 1) return false;
    const int64_t K = w1->ne[0], M1 = w1->ne[1], M2 = w2->ne[1];
    const int64_t T = x->ne[1] * x->ne[2] * x->ne[3];
    if (w2->ne[0] != K || x->ne[0] != K || d1->ne[0] != M1 || d2->ne[0] != M2) return false;
    if (K <= 0 || (K % 128) != 0 || M1 < 16 || M2 < 16 || (M1 % 16) != 0 || (M2 % 16) != 0 || M1 + M2 > 96) return false;
    if (T < 1 || T > INT32_MAX / 4) return false;
    if (ggml_nrows(d1) != T || ggml_nrows(d2) != T ||
            ggml_nelements(d1) != M1 * T || ggml_nelements(d2) != M2 * T) {
        return false;
    }
    if (!ggml_is_contiguous(w1) || !ggml_is_contiguous(w2) || !ggml_is_contiguous(x) ||
            !ggml_is_contiguous(d1) || !ggml_is_contiguous(d2)) {
        return false;
    }
    if (!w1->data || !w2->data || !x->data || !d1->data || !d2->data) return false;
    if (((uintptr_t) x->data & 15) != 0) return false;
    const ggml_tensor * bufs[5] = { d1, d2, x, w1, w2 };
    for (int a = 0; a < 5; ++a) {
        for (int b = a + 1; b < 5; ++b) {
            if (mmb_rf4_dual_overlap(bufs[a], bufs[b])) return false;
        }
    }
    if (pao_npu_will_take_kind(w1->name) || pao_npu_will_take_kind(w2->name)) return false;

    unsigned long long xgen = 0;
    bool is_nof32 = false;
    const uint16_t * xh_cached = mmb_f16_lookup(ctx, x, (size_t) T * K, &xgen, &is_nof32);
    if (!xh_cached && is_nof32) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    const dim3 grid(1, (unsigned) ((T + 15) / 16));
    if (xh_cached) {
        mmb_rf4_dual_kernel<false><<<grid, 192, 0, stream>>>(
            (const uint8_t *) w1->data, (const uint8_t *) w2->data, (const void *) xh_cached,
            (float *) d1->data, (float *) d2->data, (int) M1, (int) M2, (int) K, (int) T);
    } else {
        mmb_rf4_dual_kernel<true><<<grid, 192, 0, stream>>>(
            (const uint8_t *) w1->data, (const uint8_t *) w2->data, (const void *) x->data,
            (float *) d1->data, (float *) d2->data, (int) M1, (int) M2, (int) K, (int) T);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_mmb_gatemix() { return mmb_gatemix_flag(); }
bool ggml_cuda_mmb_down16() { return mmb_down16_flag(); }
bool ggml_cuda_mmb_blk16() { return true; }
bool ggml_cuda_mmb_res16()  { return true; }
bool ggml_cuda_pao_35b_p4_enabled() {
    static const bool v = []() {
        const char * e = getenv("PAOAI_35B_P4_HC_QKVZ");
        if (!e || !e[0]) return 1 != 0; // SEALED default ON; set =0 for P3 rollback
        return atoi(e) != 0;
    }();
    return v;
}

bool ggml_cuda_mul_mat_mmb_split2(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst0, ggml_tensor * dst1, const int split_m) {
    static const bool p8_iq4_split2_on = !getenv("PAOAI_35B_P8_IQ4_SPLIT2") || atoi(getenv("PAOAI_35B_P8_IQ4_SPLIT2")) != 0;
    const bool is_iq4 = (p8_iq4_split2_on && src0->type == GGML_TYPE_IQ4_NL);
    if (!is_iq4 && src0->type != GGML_TYPE_Q8_0) return false;
    const int K = (int) src0->ne[0], M = (int) src0->ne[1];
    const int T = (int) (src1->ne[1] * src1->ne[2] * src1->ne[3]);
    if (T < 512 || (K % MMB_BK) != 0 || (split_m % 128) != 0 || split_m <= 0 || split_m >= M) return false;
    if (dst0->type != GGML_TYPE_F32 || dst1->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(dst0) || !ggml_is_contiguous(dst1)) return false;
    if (dst0->ne[0] != split_m || dst1->ne[0] != M - split_m) return false;
    if ((int) ggml_nrows(dst0) != T || (int) ggml_nrows(dst1) != T) return false;
    const bool npu_ok = !pao_npu_unified_mode() || T >= PAO_NPU_UNIFIED_MIN_T;
    if (npu_ok && pao_npu_enabled() && pao_npu_will_take_kind(src0->name)) return false;
    cudaStream_t stream = ctx.stream();
    const uint16_t * xhp = mmb_bf16_activation(ctx, src1, (size_t) T * K, stream);
    dim3 g((M + 127) / 128, (T + 127) / 128);
    if (is_iq4) {
        pao_p8_iq4_split2_kernel<128, 128, 32, 64, 0><<<g, MMB_NT, 0, stream>>>(
            (const uint8_t *) src0->data, xhp, (float *) dst0->data, (float *) dst1->data,
            M, split_m, K, T);
    } else {
        pao_p4_dense_split2_kernel<128, 128, 32, 64, 1, 256, 2><<<g, 256, 0, stream>>>(
            (const uint8_t *) src0->data, xhp, (float *) dst0->data, (float *) dst1->data,
            M, split_m, K, T);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_hc_gate_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * lo, const ggml_tensor * xn, ggml_tensor * dst,
        const int hc, const float scale, const float bias) {
    if (!mmb_gatemix_flag() || hc != 4 || !mmb_quant_type(w->type) || lo->type != GGML_TYPE_F32 || !ggml_is_contiguous(lo) || !ggml_is_contiguous(dst)) return false;
    const int K = (int) w->ne[0], M = (int) w->ne[1], E = (int) dst->ne[0]; const int T = (int) ggml_nrows(dst);
    if (K % ggml_blck_size(w->type) != 0) return false;
    if (K % MMB_BK != 0 || M != hc * E || E % 32 != 0 || lo->ne[0] != K || ggml_nrows(lo) != T || xn->ne[0] != M || ggml_nrows(xn) != T || T < mmb_min_t()) return false;
    const uint16_t * xn16 = ggml_cuda_mmb_cache_lookup(ctx, xn);
    if (!xn16) return false;
    cudaStream_t stream = ctx.stream();
    const uint16_t * lo16 = mmb_bf16_activation(ctx, lo, (size_t) T * K, stream);
    uint16_t * outh = ggml_cuda_mmb_slot_reserve(ctx, 3, dst, (size_t) T * E);
    const bool store_f32 = !(outh && ggml_cuda_mmb_is_bf16_only(ctx, dst));
    dim3 grid(E / 32, (T + 127) / 128);
    const uint16_t * hc_shadow = mmb_is_hc_q8(w) ? mmb_shadow_lookup(ctx, w) : nullptr;
    if (hc_shadow && ggml_cuda_pao_35b_p4_enabled() && (E % 32 == 0) && (K % MMB_BK == 0) && T >= 1) {
        pao_p4_hc_gate_mix_bf16_kernel<<<grid, MMB_NT, 0, stream>>>((const uint8_t *) hc_shadow, lo16, xn16, (float *) dst->data, outh, store_f32, E, K, T, scale, bias);
    } else if (hc_shadow) {
        hc_gate_mix_kernel<4, 2><<<grid, MMB_NT, 0, stream>>>((const uint8_t *) hc_shadow, lo16, xn16, (float *) dst->data, outh, store_f32, E, K, T, scale, bias);
    } else
    mmb_dispatch_quant(w->type, [&](auto tag) {
        constexpr int WT = decltype(tag)::value;
    hc_gate_mix_kernel<4, WT><<<grid, MMB_NT, 0, stream>>>((const uint8_t *) w->data, lo16, xn16, (float *) dst->data, outh, store_f32, E, K, T, scale, bias);
    });
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void ggml_cuda_mul_mat_id_mmb(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();
    const int K = (int) src0->ne[0], M = (int) src0->ne[1], E = (int) src0->ne[2];
    const int ne11 = (int) src1->ne[1], T = (int) src1->ne[2], n_used = (int) ids->ne[0];
    const int n_rows_x = ne11 * T, n_rows = n_used * T;
    constexpr int BN = 128;

    const uint16_t * xhp = mmb_bf16_activation(ctx, src1, (size_t) n_rows_x * K, stream);

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), n_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), n_rows);
    ggml_cuda_pool_alloc<int32_t> bounds(ctx.pool(), E + 1);
    const int si1  = (int) (ids->nb[1] / sizeof(int32_t));
    const int sis1 = (int) (src1->nb[2] / src1->nb[1]);
    if (!ggml_cuda_launch_mm_ids_bounded(ctx, (const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), bounds.get(),
            E, T, n_used, ne11, si1, sis1, /*inverse=*/false, stream)) {
        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), bounds.get(),
            E, T, n_used, ne11, si1, sis1, /*write_inverse=*/false, stream);
    }
    constexpr int BN_SMALL = 32;
    // THRESH=32 (was 128): more MoE experts use the wide BN tile during prefill.
    // Measured on qwen3.8-flash-next / gfx1151, -p 2048 -d 0,12000,32000,64000:
    // +3.6% d0, +4.7% d12k, +4.0% d32k, +1.9% d64k vs THRESH=128; byte-identical
    // output, test-backend-ops 29643/29643. Env MMB_THRESH overrides.
    static const int THRESH = getenv("MMB_THRESH") ? atoi(getenv("MMB_THRESH")) : 32;
    const int nbig_max   = n_rows / BN + E + 1;
    const int nsmall_max = E * ((THRESH + BN_SMALL - 1) / BN_SMALL) + 1;
    ggml_cuda_pool_alloc<uint32_t> desc_big(ctx.pool(), nbig_max);
    ggml_cuda_pool_alloc<uint32_t> desc_small(ctx.pool(), nsmall_max);
    mmb_build_desc2<<<1, 1024, 0, stream>>>(bounds.get(), desc_big.get(), desc_small.get(), E, nbig_max, nsmall_max, BN, BN_SMALL, THRESH);

    const uint8_t * W = (const uint8_t *) src0->data; float * D = (float *) dst->data; const size_t eb = (size_t) src0->nb[2];
    const bool is_fp16_out = mmb_down16_flag() && ggml_cuda_mmb_is_fp16_only(ctx, dst);
    const bool is_bf16_out = !is_fp16_out && mmb_down16_flag() && ggml_cuda_mmb_is_bf16_only(ctx, dst);
    uint16_t * Dh = (is_fp16_out || is_bf16_out) ? (uint16_t *) dst->data : nullptr;
    const bool store_f32 = Dh == nullptr;
    const int p3m = ggml_cuda_pao_35b_moe_pp_v2_mode();
    if (p3m > 0 && (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K ||
            (ggml_cuda_pao_35b_p8b_moe_q6q8_on() && src0->type == GGML_TYPE_Q8_0))) {
        const dim3 gbig((M + 127) / 128, nbig_max), gsmall((M + 127) / 128, nsmall_max);
        auto dispatch_p3_down = [&](auto wt_tag) {
            constexpr int WT = decltype(wt_tag)::value;
            if (is_fp16_out) {
                pao_p3_routed_kernel<128, BN, 32, 64, WT, 2><<<gbig, MMB_NT, 0, stream>>>(W, eb, xhp, D, Dh, store_f32, ids_src1.get(), ids_dst.get(), bounds.get(), desc_big.get(), M, K);
                pao_p3_routed_kernel<128, BN_SMALL, 32, 16, WT, 2><<<gsmall, MMB_NT, 0, stream>>>(W, eb, xhp, D, Dh, store_f32, ids_src1.get(), ids_dst.get(), bounds.get(), desc_small.get(), M, K);
            } else {
                pao_p3_routed_kernel<128, BN, 32, 64, WT, 1><<<gbig, MMB_NT, 0, stream>>>(W, eb, xhp, D, Dh, store_f32, ids_src1.get(), ids_dst.get(), bounds.get(), desc_big.get(), M, K);
                pao_p3_routed_kernel<128, BN_SMALL, 32, 16, WT, 1><<<gsmall, MMB_NT, 0, stream>>>(W, eb, xhp, D, Dh, store_f32, ids_src1.get(), ids_dst.get(), bounds.get(), desc_small.get(), M, K);
            }
        };
        if (src0->type == GGML_TYPE_Q4_K)      dispatch_p3_down(std::integral_constant<int, 32 + GGML_TYPE_Q4_K>{});
        else if (src0->type == GGML_TYPE_Q5_K) dispatch_p3_down(std::integral_constant<int, 32 + GGML_TYPE_Q5_K>{});
        else if (src0->type == GGML_TYPE_Q6_K) dispatch_p3_down(std::integral_constant<int, 32 + GGML_TYPE_Q6_K>{});
        else                                   dispatch_p3_down(std::integral_constant<int, 1>{});
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    static const int RT = getenv("MMB_ROUTED_TILE") ? atoi(getenv("MMB_ROUTED_TILE")) : 0;
    dim3 gbig((M + 127) / 128, nbig_max), gsmall((M + 127) / 128, nsmall_max);
    mmb_dispatch_quant(src0->type, [&](auto tag) {
        constexpr int WT = decltype(tag)::value;
    if (RT == 1) {
        const dim3 gb((M + 63) / 64, nbig_max), gs((M + 63) / 64, nsmall_max);
        mmb_routed_kernel<64, BN, 32, 32, WT><<<gb, MMB_NT, 0, stream>>>(W, eb, xhp, D, Dh, store_f32, ids_src1.get(), ids_dst.get(), bounds.get(), desc_big.get(), M, K);
        mmb_routed_kernel<64, BN_SMALL, 16, 16, WT><<<gs, MMB_NT, 0, stream>>>(W, eb, xhp, D, Dh, store_f32, ids_src1.get(), ids_dst.get(), bounds.get(), desc_small.get(), M, K);
    } else {
    mmb_routed_kernel<128, BN, 32, 64, WT><<<gbig, MMB_NT, 0, stream>>>(W, eb, xhp, D, Dh, store_f32, ids_src1.get(), ids_dst.get(), bounds.get(), desc_big.get(), M, K);
    mmb_routed_kernel<128, BN_SMALL, 32, 16, WT><<<gsmall, MMB_NT, 0, stream>>>(W, eb, xhp, D, Dh, store_f32, ids_src1.get(), ids_dst.get(), bounds.get(), desc_small.get(), M, K);
    }
    });
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_mmb_supported_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gw, const ggml_tensor * uw, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * glu) {
    if (!mmb_enabled(ctx) || !mmb_glu() || !gw || !uw || !src1 || !ids || !glu) return false;
    if (!mmb_quant_type(gw->type) || uw->type != gw->type) return false;
    if (!ggml_are_same_shape(gw, uw) || gw->nb[1] != uw->nb[1] || gw->nb[2] != uw->nb[2]) return false;
    if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0) return false;
    if (glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) || !glu->src[0] || !glu->src[1]) return false;
    if (glu->src[0]->op != GGML_OP_MUL_MAT_ID || glu->src[1]->op != GGML_OP_MUL_MAT_ID) return false;
    if (glu->src[0]->src[0] != gw || glu->src[1]->src[0] != uw || glu->src[0]->src[1] != src1 || glu->src[1]->src[1] != src1 || glu->src[0]->src[2] != ids || glu->src[1]->src[2] != ids) return false;
    if (ggml_nelements(glu) != ggml_nelements(glu->src[0]) || glu->ne[0] != gw->ne[1]) return false;
    return ggml_cuda_mmb_supported_mmid(ctx, gw, src1, ids, glu->src[0]) && ggml_cuda_mmb_supported_mmid(ctx, uw, src1, ids, glu->src[1]);
}

void ggml_cuda_mul_mat_id_mmb_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gw, const ggml_tensor * uw, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * glu) {
    cudaStream_t stream = ctx.stream();
    const int K = (int) gw->ne[0], M = (int) gw->ne[1], E = (int) gw->ne[2];
    const int ne11 = (int) src1->ne[1], T = (int) src1->ne[2], n_used = (int) ids->ne[0];
    const int n_rows_x = ne11 * T, n_rows = n_used * T;
    static const int BN_sel = getenv("MMB_BN") ? atoi(getenv("MMB_BN")) : 128;
    const uint16_t * xhp = mmb_bf16_activation(ctx, src1, (size_t) n_rows_x * K, stream);
    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), n_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), n_rows);
    ggml_cuda_pool_alloc<int32_t> bounds(ctx.pool(), E + 1);
    const int si1  = (int) (ids->nb[1] / sizeof(int32_t));
    const int sis1 = (int) (src1->nb[2] / src1->nb[1]);
    if (!ggml_cuda_launch_mm_ids_bounded(ctx, (const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), bounds.get(),
            E, T, n_used, ne11, si1, sis1, /*inverse=*/false, stream)) {
        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), bounds.get(),
            E, T, n_used, ne11, si1, sis1, /*write_inverse=*/false, stream);
    }
    constexpr int BN_SMALL = 32;
    // THRESH=32 (was 128): more MoE experts use the wide BN tile during prefill.
    // Measured on qwen3.8-flash-next / gfx1151, -p 2048 -d 0,12000,32000,64000:
    // +3.6% d0, +4.7% d12k, +4.0% d32k, +1.9% d64k vs THRESH=128; byte-identical
    // output, test-backend-ops 29643/29643. Env MMB_THRESH overrides.
    static const int THRESH = getenv("MMB_THRESH") ? atoi(getenv("MMB_THRESH")) : 32;
    const int BN_rt = BN_sel;
    // actual tile counts for the chosen BN; pool sized for the smallest BN (largest count) so any BN_sel fits
    const int nbig_max   = n_rows / BN_rt + E + 1;
    const int nbig_cap   = n_rows / 64 + E + 1;
    const int nsmall_max = E * ((THRESH + BN_SMALL - 1) / BN_SMALL) + 1;
    ggml_cuda_pool_alloc<uint32_t> desc_big(ctx.pool(), nbig_cap);
    ggml_cuda_pool_alloc<uint32_t> desc_small(ctx.pool(), nsmall_max);
    mmb_build_desc2<<<1, 1024, 0, stream>>>(bounds.get(), desc_big.get(), desc_small.get(), E, nbig_cap, nsmall_max, BN_rt, BN_SMALL, THRESH);
    uint16_t * Dh = ggml_cuda_mmb_slot_reserve(ctx, 2, glu, (size_t) n_rows * M);
    const bool store_f32 = !ggml_cuda_mmb_is_bf16_only(ctx, glu);
    const uint8_t * Wg = (const uint8_t *) gw->data, * Wu = (const uint8_t *) uw->data; float * D = (float *) glu->data; const size_t eb = (size_t) gw->nb[2];
    // MMB_BM_BIG / MMB_BM_SMALL widen the M tile (n_ff_exp rows per block) to halve the M-tile count and the
    // B-tile reloads at small rows/expert.  BM=128 needs a matching (WTM,WTN) to keep the 8 waves full.
    static const int BM_BIG   = getenv("MMB_BM_BIG")   ? atoi(getenv("MMB_BM_BIG"))   : 64;
    static const int BM_SMALL = getenv("MMB_BM_SMALL") ? atoi(getenv("MMB_BM_SMALL")) : 64;
    // gfx1151 / ROCm 10, Qwen3.8 Q4_K pp4096: routed GLU 510 -> 476 ms in a GPU trace.
    // Retest if quant decode or lane layout changes; MMB_Q4K_HALF=0 restores one lane per row.
    const int p3m = ggml_cuda_pao_35b_moe_pp_v2_mode();
    if (p3m > 0 && BN_sel == 128 && BM_BIG == 64 && BM_SMALL == 64 &&
            (gw->type == GGML_TYPE_Q4_K || gw->type == GGML_TYPE_Q5_K)) {
        const dim3 gbig((M + 63) / 64, nbig_max), gsmall((M + 63) / 64, nsmall_max);
        if (gw->type == GGML_TYPE_Q4_K) {
            pao_p3_routed_glu_kernel<64, 128, 32, 32, 32 + GGML_TYPE_Q4_K><<<gbig, MMB_NT, 0, stream>>>(Wg, Wu, eb, xhp, D, Dh, store_f32, ids_src1.get(), ids_dst.get(), bounds.get(), desc_big.get(), M, K);
            pao_p3_routed_glu_kernel<64, BN_SMALL, 16, 16, 32 + GGML_TYPE_Q4_K><<<gsmall, MMB_NT, 0, stream>>>(Wg, Wu, eb, xhp, D, Dh, store_f32, ids_src1.get(), ids_dst.get(), bounds.get(), desc_small.get(), M, K);
        } else {
            pao_p3_routed_glu_kernel<64, 128, 32, 32, 32 + GGML_TYPE_Q5_K><<<gbig, MMB_NT, 0, stream>>>(Wg, Wu, eb, xhp, D, Dh, store_f32, ids_src1.get(), ids_dst.get(), bounds.get(), desc_big.get(), M, K);
            pao_p3_routed_glu_kernel<64, BN_SMALL, 16, 16, 32 + GGML_TYPE_Q5_K><<<gsmall, MMB_NT, 0, stream>>>(Wg, Wu, eb, xhp, D, Dh, store_f32, ids_src1.get(), ids_dst.get(), bounds.get(), desc_small.get(), M, K);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (p3m > 0 && ggml_cuda_pao_35b_p8b_moe_q6q8_on() && BN_sel == 128 && BM_BIG == 64 && BM_SMALL == 64 &&
            (gw->type == GGML_TYPE_Q6_K || gw->type == GGML_TYPE_Q8_0)) {
        const dim3 gbig((M + 63) / 64, nbig_max), gsmall((M + 63) / 64, nsmall_max);
        if (gw->type == GGML_TYPE_Q6_K) {
            pao_p8b_routed_glu_split_kernel<64, 128, 32, 32, 32 + GGML_TYPE_Q6_K><<<gbig, MMB_NT, 0, stream>>>(Wg, Wu, eb, xhp, D, Dh, store_f32, ids_src1.get(), ids_dst.get(), bounds.get(), desc_big.get(), M, K);
            pao_p8b_routed_glu_split_kernel<64, BN_SMALL, 16, 16, 32 + GGML_TYPE_Q6_K><<<gsmall, MMB_NT, 0, stream>>>(Wg, Wu, eb, xhp, D, Dh, store_f32, ids_src1.get(), ids_dst.get(), bounds.get(), desc_small.get(), M, K);
        } else {
            pao_p8b_routed_glu_split_kernel<64, 128, 32, 32, 1><<<gbig, MMB_NT, 0, stream>>>(Wg, Wu, eb, xhp, D, Dh, store_f32, ids_src1.get(), ids_dst.get(), bounds.get(), desc_big.get(), M, K);
            pao_p8b_routed_glu_split_kernel<64, BN_SMALL, 16, 16, 1><<<gsmall, MMB_NT, 0, stream>>>(Wg, Wu, eb, xhp, D, Dh, store_f32, ids_src1.get(), ids_dst.get(), bounds.get(), desc_small.get(), M, K);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    static const bool q4k_half = getenv("MMB_Q4K_HALF") ? atoi(getenv("MMB_Q4K_HALF")) != 0 : true;
    mmb_dispatch_quant(gw->type, [&](auto tag) {
        constexpr int WT = decltype(tag)::value;
        if (BM_BIG == 128 && BN_sel != 256) {
            const dim3 gbig((M + 127) / 128, nbig_max);
            mmb_routed_glu_kernel<128, 128, 64, 32, WT><<<gbig, MMB_NT, 0, stream>>>(Wg, Wu, eb, xhp, D, Dh, store_f32, ids_src1.get(), ids_dst.get(), bounds.get(), desc_big.get(), M, K);
        } else {
            auto launch_big = [&](auto bn_tag) {
                constexpr int BN = decltype(bn_tag)::value;
                const dim3 gbig((M + 63) / 64, nbig_max);
                if constexpr (WT == 32 + GGML_TYPE_Q4_K && BN == 128) {
                    if (q4k_half) {
                        mmb_routed_glu_kernel<64, BN, 32, BN / 4, WT, true><<<gbig, MMB_NT, 0, stream>>>(Wg, Wu, eb, xhp, D, Dh, store_f32, ids_src1.get(), ids_dst.get(), bounds.get(), desc_big.get(), M, K);
                    } else {
                        mmb_routed_glu_kernel<64, BN, 32, BN / 4, WT><<<gbig, MMB_NT, 0, stream>>>(Wg, Wu, eb, xhp, D, Dh, store_f32, ids_src1.get(), ids_dst.get(), bounds.get(), desc_big.get(), M, K);
                    }
                } else {
                    mmb_routed_glu_kernel<64, BN, 32, BN / 4, WT><<<gbig, MMB_NT, 0, stream>>>(Wg, Wu, eb, xhp, D, Dh, store_f32, ids_src1.get(), ids_dst.get(), bounds.get(), desc_big.get(), M, K);
                }
            };
            if (BN_sel == 256) launch_big(std::integral_constant<int,256>{});
            else               launch_big(std::integral_constant<int,128>{});
        }
        if (BM_SMALL == 128) {
            const dim3 gsmall((M + 127) / 128, nsmall_max);
            mmb_routed_glu_kernel<128, BN_SMALL, 32, 16, WT><<<gsmall, MMB_NT, 0, stream>>>(Wg, Wu, eb, xhp, D, Dh, store_f32, ids_src1.get(), ids_dst.get(), bounds.get(), desc_small.get(), M, K);
        } else {
            const dim3 gsmall((M + 63) / 64, nsmall_max);
            if constexpr (WT == 32 + GGML_TYPE_Q4_K) {
                if (q4k_half) {
                    mmb_routed_glu_kernel<64, BN_SMALL, 16, 16, WT, true><<<gsmall, MMB_NT, 0, stream>>>(Wg, Wu, eb, xhp, D, Dh, store_f32, ids_src1.get(), ids_dst.get(), bounds.get(), desc_small.get(), M, K);
                } else {
                    mmb_routed_glu_kernel<64, BN_SMALL, 16, 16, WT><<<gsmall, MMB_NT, 0, stream>>>(Wg, Wu, eb, xhp, D, Dh, store_f32, ids_src1.get(), ids_dst.get(), bounds.get(), desc_small.get(), M, K);
                }
            } else {
                mmb_routed_glu_kernel<64, BN_SMALL, 16, 16, WT><<<gsmall, MMB_NT, 0, stream>>>(Wg, Wu, eb, xhp, D, Dh, store_f32, ids_src1.get(), ids_dst.get(), bounds.get(), desc_small.get(), M, K);
            }
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

// Called from graph_optimize (outside stream capture): create the shadow for an eligible IQ4_NL dense weight.
void ggml_cuda_mmb_shadow_prepare(ggml_backend_cuda_context & ctx, const ggml_tensor * w) {
    if (!w) return;
    if (mmb_is_p9_router_f32(w)) {
        if (mmb_state(ctx).shadow.count(w->data) > 0) return;
        const size_t n = (size_t) w->ne[0] * w->ne[1], bytes = n * 2;
        if (mmb_state(ctx).shadow_bytes + bytes > mmb_shadow_cap()) return;
        uint16_t * buf = nullptr;
        if (cudaMalloc((void **) &buf, bytes) != cudaSuccess) { GGML_LOG_WARN("MMB_SHADOW router alloc failed (%zu bytes)\n", bytes); return; }
        mmb_f32_to_bf16_kernel<<<(unsigned) ((n / 2 + 255) / 256), 256, 0, ctx.stream()>>>((const float *) w->data, (uint32_t *) buf, n / 2);
        CUDA_CHECK(cudaGetLastError());
        mmb_state(ctx).shadow[w->data] = buf; mmb_state(ctx).shadow_bytes += bytes;
        return;
    }
    if (mmb_is_hc_q8(w)) {
        if (mmb_state(ctx).shadow.count(w->data) > 0) return;
        const size_t n = (size_t) w->ne[0] * w->ne[1], bytes = n * 2;
        if (mmb_state(ctx).shadow_bytes + bytes > mmb_shadow_cap()) return;
        uint16_t * buf = nullptr;
        if (cudaMalloc((void **) &buf, bytes) != cudaSuccess) { GGML_LOG_WARN("MMB_SHADOW alloc failed (%zu bytes)\n", bytes); return; }
        mmb_dq_q8_0_bf16_kernel<<<(unsigned) ((n / 32 + 255) / 256), 256, 0, ctx.stream()>>>((const uint8_t *) w->data, buf, n / 32);
        CUDA_CHECK(cudaGetLastError());
        mmb_state(ctx).shadow[w->data] = buf; mmb_state(ctx).shadow_bytes += bytes;
        return;
    }
    if (mmb_is_resident_q6k(w)) {
        if (!mmb_shadow_q6k() || mmb_state(ctx).shadow.count(w->data) > 0) return;
        const size_t n = (size_t) w->ne[0] * w->ne[1], bytes = n * 2;
        if (mmb_state(ctx).shadow_bytes + bytes > mmb_shadow_cap()) { GGML_LOG_INFO("MMB_SHADOW cap reached; %s stays Q6_K\n", w->name); return; }
        uint16_t * buf = nullptr;
        if (cudaMalloc((void **) &buf, bytes) != cudaSuccess) { GGML_LOG_WARN("MMB_SHADOW alloc failed (%zu bytes)\n", bytes); return; }
        mmb_dq_q6k_bf16_kernel<<<(unsigned) ((n / 256 + 255) / 256), 256, 0, ctx.stream()>>>((const uint8_t *) w->data, buf, n / 256);
        CUDA_CHECK(cudaGetLastError());
        mmb_state(ctx).shadow[w->data] = buf; mmb_state(ctx).shadow_bytes += bytes;
        return;
    }
    if (mmb_shadow_mode() != 1) return;               // mode 2: Q6_K only
    const bool concat = mmb_is_row_concat(w);
    if (!concat && !mmb_is_resident_iq4(w)) return;
    if (concat ? mmb_state(ctx).shadow_pair.count({w->src[0]->data, w->src[1]->data}) > 0 : mmb_state(ctx).shadow.count(w->data) > 0) return;
    const size_t n = (size_t) w->ne[0] * w->ne[1];
    const size_t bytes = n * 2;
    if (mmb_state(ctx).shadow_bytes + bytes > mmb_shadow_cap()) { static bool warned = false; if (!warned) { GGML_LOG_INFO("MMB_SHADOW cap reached at %.1f MB; further weights stay IQ4_NL\n", mmb_state(ctx).shadow_bytes / 1048576.0); warned = true; } return; }
    uint16_t * buf = nullptr;
    if (cudaMalloc((void **) &buf, bytes) != cudaSuccess) { GGML_LOG_WARN("MMB_SHADOW alloc failed (%zu bytes)\n", bytes); return; }
    if (concat) {
        const size_t n0 = (size_t) w->src[0]->ne[0] * w->src[0]->ne[1], n1 = (size_t) w->src[1]->ne[0] * w->src[1]->ne[1];
        mmb_dq_iq4nl_bf16_kernel<<<(unsigned) ((n0 / 32 + 255) / 256), 256, 0, ctx.stream()>>>((const uint8_t *) w->src[0]->data, buf, n0 / 32);
        mmb_dq_iq4nl_bf16_kernel<<<(unsigned) ((n1 / 32 + 255) / 256), 256, 0, ctx.stream()>>>((const uint8_t *) w->src[1]->data, buf + n0, n1 / 32);
        mmb_state(ctx).shadow_pair[{w->src[0]->data, w->src[1]->data}] = buf;
    } else {
        mmb_dq_iq4nl_bf16_kernel<<<(unsigned) ((n / 32 + 255) / 256), 256, 0, ctx.stream()>>>((const uint8_t *) w->data, buf, n / 32);
        mmb_state(ctx).shadow[w->data] = buf;
    }
    CUDA_CHECK(cudaGetLastError());
    mmb_state(ctx).shadow_bytes += bytes;
}
