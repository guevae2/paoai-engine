#pragma once
// Modified by PaoAI (Mini-spec FU, roadmap § 6l-E.19.6): mmb_row_bytes knows the fused-kernel ids 8 and 9 (the ROCmFP4 types).
#include "dequantize.cuh"
#include <type_traits>

// 6s: 1 = IQ2_XXS slices decode one 8-weight group per lane (only the 64 weights the tile needs); 0 = the generic loop
// (4 calls per lane over the whole 256-weight block, 3 of 4 results discarded). Same arithmetic per weight -> bit-identical.
// Set once from MMB_IQ2XXS_FAST (default 1) by mmb_iq2xxs_fast_init() before the first MMB launch.
static __device__ int mmb_iq2xxs_fast_dev = 1;
// 6u A2: 1 = the routed GLU kernel reads each lane's IQ2_XXS block fields (d, grid index, sign/scale word) into registers
// during the previous K step's WMMA loop and decodes from registers (same arithmetic as dequantize_iq2_xxs); 0 = decode in
// store_lds through mmb_decode_slice (the 6s path). From MMB_IQ2XXS_PREFETCH (default 1), set with mmb_iq2xxs_fast_dev.
static __device__ int mmb_iq2xxs_pf_dev = 1;
static __device__ int mmb_iq4xs_fast_dev = 1;
static __device__ int mmb_iq4xs_pf_dev = 1;

// Bit-exact IQ4_XS 8-weight (4-byte qs) decode into two 8-byte-aligned LDS uint2 stores (dst_lo[0..3], dst_hi[0..3]).
// Uses the same v_perm_b32 (kv + 128) LUT and fmaf(kv+128, d, -128*d) trick as mmb_dq_row36 -> bit-identical to d * kvalues_iq4nl[n].
__device__ __forceinline__ void mmb_iq4xs_decode8(const uint32_t q4, const float d, uint16_t * dst_lo, uint16_t * dst_hi) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t L0 = 0x3f2d1801u, L1 = 0x766a5d4fu, L2 = 0xa6998d81u, L3 = 0xf1d9c5b5u;
    const float md = -128.0f * d;
    const uint32_t nib[2] = { q4 & 0x0F0F0F0Fu, (q4 >> 4) & 0x0F0F0F0Fu };
    uint2 out[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint32_t n = nib[h];
        const uint32_t sel = n & 0x07070707u;
        const uint32_t pA = __builtin_amdgcn_perm(L1, L0, sel);
        const uint32_t pB = __builtin_amdgcn_perm(L3, L2, sel);
        const uint32_t m  = ((n >> 3) & 0x01010101u) * 0xFFu;
        const uint32_t u  = (pA & ~m) | (pB & m);
        const float v0 = fmaf((float)(u & 0xFFu), d, md);
        const float v1 = fmaf((float)((u >> 8) & 0xFFu), d, md);
        const float v2 = fmaf((float)((u >> 16) & 0xFFu), d, md);
        const float v3 = fmaf((float)(u >> 24), d, md);
        out[h].x = mmb_pack2(v0, v1);
        out[h].y = mmb_pack2(v2, v3);
    }
    *(uint2 *)dst_lo = out[0];
    *(uint2 *)dst_hi = out[1];
#else
    for (int j = 0; j < 4; ++j) {
        const uint8_t b = (q4 >> (8 * j)) & 0xFFu;
        dst_lo[j] = mmb_f2bf(d * kvalues_iq4nl[b & 0xf]);
        dst_hi[j] = mmb_f2bf(d * kvalues_iq4nl[b >> 4]);
    }
#endif
}

struct mmb_quant_slice {
    uint16_t * dst;
    int begin;
    int offset = 0;
    struct element {
        uint16_t * dst;
        int index;
        __device__ void operator=(float value) const {
            if (index >= 0 && index < 64) dst[index] = mmb_f2bf(value);
        }
    };
    __device__ mmb_quant_slice operator+(int64_t n) const { return {dst, begin, offset + (int) n}; }
    __device__ element operator[](int64_t n) const { return {dst, offset + (int) n - begin}; }
};

template <ggml_type TYPE>
__device__ __forceinline__ void mmb_decode_slice(const void * row, const int k0, uint16_t * dst, const int lane) {
    constexpr int QK = ggml_cuda_type_traits<TYPE>::qk;
    if constexpr (TYPE == GGML_TYPE_Q1_0) {
        constexpr int QR = ggml_cuda_type_traits<TYPE>::qr;
#pragma unroll
        for (int p = lane; p < 32; p += 8) {
            const int pos = k0 + 2 * p, ib = pos / QK, qs = (pos % QK) / QR;
            float2 v;
            dequantize_q1_0(row, ib, qs, v);
            const int o = ib * QK + qs - k0;
            dst[o] = mmb_f2bf(v.x);
            dst[o + (QR == 1 ? 1 : QK / 2)] = mmb_f2bf(v.y);
        }
    }
    else if constexpr (TYPE == GGML_TYPE_Q2_0) {
        constexpr int QR = ggml_cuda_type_traits<TYPE>::qr;
#pragma unroll
        for (int p = lane; p < 32; p += 8) {
            const int pos = k0 + 2 * p, ib = pos / QK, qs = (pos % QK) / QR;
            float2 v;
            dequantize_q2_0(row, ib, qs, v);
            const int o = ib * QK + qs - k0;
            dst[o] = mmb_f2bf(v.x);
            dst[o + (QR == 1 ? 1 : QK / 2)] = mmb_f2bf(v.y);
        }
    }
    else if constexpr (TYPE == GGML_TYPE_Q4_0) {
        constexpr int QR = ggml_cuda_type_traits<TYPE>::qr;
#pragma unroll
        for (int p = lane; p < 32; p += 8) {
            const int pos = k0 + 2 * p, ib = pos / QK, qs = (pos % QK) / QR;
            float2 v;
            dequantize_q4_0(row, ib, qs, v);
            const int o = ib * QK + qs - k0;
            dst[o] = mmb_f2bf(v.x);
            dst[o + (QR == 1 ? 1 : QK / 2)] = mmb_f2bf(v.y);
        }
    }
    else if constexpr (TYPE == GGML_TYPE_Q4_1) {
        constexpr int QR = ggml_cuda_type_traits<TYPE>::qr;
#pragma unroll
        for (int p = lane; p < 32; p += 8) {
            const int pos = k0 + 2 * p, ib = pos / QK, qs = (pos % QK) / QR;
            float2 v;
            dequantize_q4_1(row, ib, qs, v);
            const int o = ib * QK + qs - k0;
            dst[o] = mmb_f2bf(v.x);
            dst[o + (QR == 1 ? 1 : QK / 2)] = mmb_f2bf(v.y);
        }
    }
    else if constexpr (TYPE == GGML_TYPE_Q5_0) {
        constexpr int QR = ggml_cuda_type_traits<TYPE>::qr;
#pragma unroll
        for (int p = lane; p < 32; p += 8) {
            const int pos = k0 + 2 * p, ib = pos / QK, qs = (pos % QK) / QR;
            float2 v;
            dequantize_q5_0(row, ib, qs, v);
            const int o = ib * QK + qs - k0;
            dst[o] = mmb_f2bf(v.x);
            dst[o + (QR == 1 ? 1 : QK / 2)] = mmb_f2bf(v.y);
        }
    }
    else if constexpr (TYPE == GGML_TYPE_Q5_1) {
        constexpr int QR = ggml_cuda_type_traits<TYPE>::qr;
#pragma unroll
        for (int p = lane; p < 32; p += 8) {
            const int pos = k0 + 2 * p, ib = pos / QK, qs = (pos % QK) / QR;
            float2 v;
            dequantize_q5_1(row, ib, qs, v);
            const int o = ib * QK + qs - k0;
            dst[o] = mmb_f2bf(v.x);
            dst[o + (QR == 1 ? 1 : QK / 2)] = mmb_f2bf(v.y);
        }
    }
    else if constexpr (TYPE == GGML_TYPE_Q8_0) {
        constexpr int QR = ggml_cuda_type_traits<TYPE>::qr;
#pragma unroll
        for (int p = lane; p < 32; p += 8) {
            const int pos = k0 + 2 * p, ib = pos / QK, qs = (pos % QK) / QR;
            float2 v;
            dequantize_q8_0(row, ib, qs, v);
            const int o = ib * QK + qs - k0;
            dst[o] = mmb_f2bf(v.x);
            dst[o + (QR == 1 ? 1 : QK / 2)] = mmb_f2bf(v.y);
        }
    }
    else if constexpr (TYPE == GGML_TYPE_Q2_K) {
        const mmb_quant_slice out{dst, k0 % QK};
#pragma unroll
        for (int tid = lane; tid < 64; tid += 8) dequantize_q2_K<float>(row, k0 / QK, out, tid);
    }
    else if constexpr (TYPE == GGML_TYPE_Q3_K) {
        const mmb_quant_slice out{dst, k0 % QK};
#pragma unroll
        for (int tid = lane; tid < 64; tid += 8) dequantize_q3_K<float>(row, k0 / QK, out, tid);
    }
    else if constexpr (TYPE == GGML_TYPE_Q4_K) {
        const mmb_quant_slice out{dst, k0 % QK};
        const int tid = (k0 % QK) / 64 * 8 + lane;
        dequantize_q4_K<float>(row, k0 / QK, out, tid);
    }
    else if constexpr (TYPE == GGML_TYPE_Q5_K) {
        // dequantize_q5_K maps tid -> il = tid/16 (0..3), ir = tid%16 (0..15) writing only [64*il .. 64*il+63].
        // Restrict to the active 64-wide slice -> 2 calls/lane instead of 8 (bit-identical).
        const mmb_quant_slice out{dst, k0 % QK};
        const int tid0 = ((k0 % QK) / 64) * 16;
        dequantize_q5_K<float>(row, k0 / QK, out, tid0 + lane);
        dequantize_q5_K<float>(row, k0 / QK, out, tid0 + lane + 8);
    }
    else if constexpr (TYPE == GGML_TYPE_Q6_K) {
        const mmb_quant_slice out{dst, k0 % QK};
#pragma unroll
        for (int tid = lane; tid < 64; tid += 8) dequantize_q6_K<float>(row, k0 / QK, out, tid);
    }
    else if constexpr (TYPE == GGML_TYPE_IQ1_S) {
        const mmb_quant_slice out{dst, k0 % QK};
#pragma unroll
        for (int tid = lane; tid < 32; tid += 8) dequantize_iq1_s<float>(row, k0 / QK, out, tid);
    }
    else if constexpr (TYPE == GGML_TYPE_IQ1_M) {
        const mmb_quant_slice out{dst, k0 % QK};
#pragma unroll
        for (int tid = lane; tid < 32; tid += 8) dequantize_iq1_m<float>(row, k0 / QK, out, tid);
    }
    else if constexpr (TYPE == GGML_TYPE_IQ2_XXS) {
        const mmb_quant_slice out{dst, k0 % QK};
        if (mmb_iq2xxs_fast_dev) {
            // lane -> (il = lane>>1, ib = ib0 + (lane&1)): the two 32-weight groups of this 64-wide slice, 8 weights per lane,
            // each of the 64 positions written exactly once (k0 is a multiple of 64, so ib0 is even and ib0 + 1 <= 7)
            const int ib0 = (k0 % QK) / 32;
            dequantize_iq2_xxs<float>(row, k0 / QK, out, (lane >> 1) * 8 + ib0 + (lane & 1));
        } else {
#pragma unroll
            for (int tid = lane; tid < 32; tid += 8) dequantize_iq2_xxs<float>(row, k0 / QK, out, tid);
        }
    }
    else if constexpr (TYPE == GGML_TYPE_IQ2_XS) {
        const mmb_quant_slice out{dst, k0 % QK};
#pragma unroll
        for (int tid = lane; tid < 32; tid += 8) dequantize_iq2_xs<float>(row, k0 / QK, out, tid);
    }
    else if constexpr (TYPE == GGML_TYPE_IQ2_S) {
        const mmb_quant_slice out{dst, k0 % QK};
#pragma unroll
        for (int tid = lane; tid < 32; tid += 8) dequantize_iq2_s<float>(row, k0 / QK, out, tid);
    }
    else if constexpr (TYPE == GGML_TYPE_IQ3_XXS) {
        const mmb_quant_slice out{dst, k0 % QK};
#pragma unroll
        for (int tid = lane; tid < 32; tid += 8) dequantize_iq3_xxs<float>(row, k0 / QK, out, tid);
    }
    else if constexpr (TYPE == GGML_TYPE_IQ3_S) {
        // lane -> (il = lane>>1, ib = ib0 + (lane&1)): 8 consecutive weights, one 16-byte LDS store.
        // Same arithmetic as dequantize_iq3_s (d * grid * sign in fp32, then RNE bf16) -> bit-identical.
        const block_iq3_s * x = (const block_iq3_s *) row + k0 / QK;
        const int ib0 = (k0 % QK) / 32, sub = lane & 1, il = lane >> 1, ib = ib0 + sub;
        const uint16_t q2 = *(const uint16_t *)(x->qs + 8 * ib + 2 * il);
        const int qh = x->qh[ib];
        const uint32_t g1 = iq3s_grid[(q2 & 0xff) | ((qh << (8 - 2 * il)) & 256)];
        const uint32_t g2 = iq3s_grid[(q2 >> 8)   | ((qh << (7 - 2 * il)) & 256)];
        const float d = (float) x->d * (1 + 2 * ((x->scales[ib / 2] >> 4 * (ib % 2)) & 0xf));
        const int signs = x->signs[4 * ib + il];
        float v[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j + 0] = d * (float)((g1 >> (8 * j)) & 0xff) * (signs & (1 << (j + 0)) ? -1.f : 1.f);
            v[j + 4] = d * (float)((g2 >> (8 * j)) & 0xff) * (signs & (1 << (j + 4)) ? -1.f : 1.f);
        }
        uint4 o; o.x = mmb_pack2(v[0], v[1]); o.y = mmb_pack2(v[2], v[3]); o.z = mmb_pack2(v[4], v[5]); o.w = mmb_pack2(v[6], v[7]);
        *(uint4 *)(dst + 32 * sub + 8 * il) = o;
    }
    else if constexpr (TYPE == GGML_TYPE_IQ4_XS) {
        if (mmb_iq4xs_fast_dev) {
            const block_iq4_xs * x = (const block_iq4_xs *) row + k0 / QK;
            const int ib0 = (k0 % QK) / 32, sub = lane & 1, il = lane >> 1, ib = ib0 + sub;
            const uint2 hdr = *(const uint2 *) x;
            const uint32_t ls = ((hdr.y >> (4 * ib)) & 0xfu) | (((hdr.x >> (16 + 2 * ib)) & 3u) << 4);
            const float d = __half2float(__ushort_as_half((unsigned short)(hdr.x & 0xffffu))) * (float)((int)ls - 32);
            const uint32_t q4 = *(const uint32_t *)(x->qs + 16 * ib + 4 * il);
            mmb_iq4xs_decode8(q4, d, dst + 32 * sub + 4 * il, dst + 32 * sub + 4 * il + 16);
        } else {
            // decode only the two 32-blocks of this 64-wide K slice (tid = il*8 + ib): 1 call/lane instead of 4
            const mmb_quant_slice out{dst, k0 % QK};
            const int ib0 = (k0 % QK) / 32;
            dequantize_iq4_xs<float>(row, k0 / QK, out, (lane >> 1) * 8 + ib0 + (lane & 1));
        }
    }
    else if constexpr (TYPE == GGML_TYPE_IQ4_NL) {
#pragma unroll
        for (int p = lane; p < 32; p += 8) {
            const int pos = k0 + 2 * p, ib = pos / 32, q = (pos % 32) / 2;
            const block_iq4_nl & b = ((const block_iq4_nl *) row)[ib];
            const int o = ib * 32 + q - k0;
            dst[o] = mmb_f2bf((float)b.d * kvalues_iq4nl[b.qs[q] & 15]);
            dst[o + 16] = mmb_f2bf((float)b.d * kvalues_iq4nl[b.qs[q] >> 4]);
        }
    }
    else if constexpr (TYPE == GGML_TYPE_MXFP4) {
#pragma unroll
        for (int p = lane; p < 32; p += 8) {
            const int pos = k0 + 2 * p, ib = pos / QK, q = (pos % QK) / 2;
            const block_mxfp4 & b = ((const block_mxfp4 *) row)[ib];
            const float d = ggml_cuda_e8m0_to_fp32(b.e);
            const int o = ib * QK + q - k0;
            dst[o] = mmb_f2bf(d * kvalues_mxfp4[b.qs[q] & 15] * 0.5f);
            dst[o + QK / 2] = mmb_f2bf(d * kvalues_mxfp4[b.qs[q] >> 4] * 0.5f);
        }
    }
    else if constexpr (TYPE == GGML_TYPE_NVFP4) {
#pragma unroll
        for (int p = lane; p < 32; p += 8) {
            const int pos = k0 + 2 * p, ib = pos / QK, in = pos % QK;
            const int sub = in / QK_NVFP4_SUB, j = (in % QK_NVFP4_SUB) / 2;
            const block_nvfp4 & b = ((const block_nvfp4 *) row)[ib];
            const float d = ggml_cuda_ue4m3_to_fp32(b.d[sub]);
            const uint8_t q = b.qs[sub * (QK_NVFP4_SUB / 2) + j];
            const int o = ib * QK + sub * QK_NVFP4_SUB + j - k0;
            dst[o] = mmb_f2bf(d * kvalues_mxfp4[q & 15]);
            dst[o + QK_NVFP4_SUB / 2] = mmb_f2bf(d * kvalues_mxfp4[q >> 4]);
        }
    }
}

template <int WTYPE>
__host__ __device__ constexpr size_t mmb_row_bytes(int k) {
    if constexpr (WTYPE == 0) return (size_t)(k / 32) * 18;
    else if constexpr (WTYPE == 1) return (size_t)(k / 32) * 34;
    else if constexpr (WTYPE == 8) return (size_t)(k / 32) * 18;   // PaoAI (Mini-spec FU): ROCmFP4, type 100 (mmb.cu MMB_WT_RF4)
    else if constexpr (WTYPE == 9) return (size_t)(k / 32) * 17;   // PaoAI (Mini-spec FU): ROCmFP4 fast, type 101 (MMB_WT_RF4F)
    else if constexpr (WTYPE == 2) return (size_t)k * 2;
    else {
        using traits = ggml_cuda_type_traits<(ggml_type)(WTYPE - 32)>;
        return (size_t)(k / traits::qk) * traits::bs;
    }
}

template <int WTYPE, int BM, int STRIDE>
__device__ __forceinline__ void mmb_load_quant_tile(const uint8_t * weights, size_t row_bytes, int rows, int ks, uint16_t * tile) {
    for (int row = threadIdx.x / 8; row < BM; row += blockDim.x / 8) {
        uint16_t * dst = tile + row * STRIDE;
        const int lane = threadIdx.x % 8;
        if (row < rows) mmb_decode_slice<(ggml_type)(WTYPE - 32)>(weights + row * row_bytes, ks * 64, dst, lane);
        else {
#pragma unroll
            for (int k = lane; k < 64; k += 8) dst[k] = 0;
        }
    }
}

static bool mmb_quant_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            return true;
        default: return false;
    }
}

template <typename Fn>
static void mmb_dispatch_quant(ggml_type type, Fn fn) {
    switch (type) {
        case GGML_TYPE_Q1_0: fn(std::integral_constant<int, 32 + GGML_TYPE_Q1_0>{}); break;
        case GGML_TYPE_Q2_0: fn(std::integral_constant<int, 32 + GGML_TYPE_Q2_0>{}); break;
        case GGML_TYPE_Q4_0: fn(std::integral_constant<int, 32 + GGML_TYPE_Q4_0>{}); break;
        case GGML_TYPE_Q4_1: fn(std::integral_constant<int, 32 + GGML_TYPE_Q4_1>{}); break;
        case GGML_TYPE_Q5_0: fn(std::integral_constant<int, 32 + GGML_TYPE_Q5_0>{}); break;
        case GGML_TYPE_Q5_1: fn(std::integral_constant<int, 32 + GGML_TYPE_Q5_1>{}); break;
        case GGML_TYPE_Q8_0: fn(std::integral_constant<int, 1>{}); break;
        case GGML_TYPE_Q2_K: fn(std::integral_constant<int, 32 + GGML_TYPE_Q2_K>{}); break;
        case GGML_TYPE_Q3_K: fn(std::integral_constant<int, 32 + GGML_TYPE_Q3_K>{}); break;
        case GGML_TYPE_Q4_K: fn(std::integral_constant<int, 32 + GGML_TYPE_Q4_K>{}); break;
        case GGML_TYPE_Q5_K: fn(std::integral_constant<int, 32 + GGML_TYPE_Q5_K>{}); break;
        case GGML_TYPE_Q6_K: fn(std::integral_constant<int, 32 + GGML_TYPE_Q6_K>{}); break;
        case GGML_TYPE_IQ1_S: fn(std::integral_constant<int, 32 + GGML_TYPE_IQ1_S>{}); break;
        case GGML_TYPE_IQ1_M: fn(std::integral_constant<int, 32 + GGML_TYPE_IQ1_M>{}); break;
        case GGML_TYPE_IQ2_XXS: fn(std::integral_constant<int, 32 + GGML_TYPE_IQ2_XXS>{}); break;
        case GGML_TYPE_IQ2_XS: fn(std::integral_constant<int, 32 + GGML_TYPE_IQ2_XS>{}); break;
        case GGML_TYPE_IQ2_S: fn(std::integral_constant<int, 32 + GGML_TYPE_IQ2_S>{}); break;
        case GGML_TYPE_IQ3_XXS: fn(std::integral_constant<int, 32 + GGML_TYPE_IQ3_XXS>{}); break;
        case GGML_TYPE_IQ3_S: fn(std::integral_constant<int, 32 + GGML_TYPE_IQ3_S>{}); break;
        case GGML_TYPE_IQ4_XS: fn(std::integral_constant<int, 32 + GGML_TYPE_IQ4_XS>{}); break;
        case GGML_TYPE_IQ4_NL: fn(std::integral_constant<int, 0>{}); break;
        case GGML_TYPE_MXFP4: fn(std::integral_constant<int, 32 + GGML_TYPE_MXFP4>{}); break;
        case GGML_TYPE_NVFP4: fn(std::integral_constant<int, 32 + GGML_TYPE_NVFP4>{}); break;
        default: GGML_ABORT("unsupported MMB quant type");
    }
}

template <bool HALF = false>
__device__ __forceinline__ void mmb_dq_q4k_slice(uint4 q0, uint4 q1, uint4 meta, int slice, uint32_t * out, int half = 0) {
    const float d = mmb_h2f((uint16_t) meta.x), dm = mmb_h2f((uint16_t)(meta.x >> 16));
    auto byte = [&](int i) { const uint32_t word = i < 4 ? meta.y : i < 8 ? meta.z : meta.w; return (word >> (8 * (i & 3))) & 255; };
    auto scale_min = [&](int i, float & ds, float & ms) {
        const uint32_t sc = i < 4 ? byte(i) & 63 : (byte(i + 4) & 15) | ((byte(i - 4) >> 6) << 4);
        const uint32_t mn = i < 4 ? byte(i + 4) & 63 : (byte(i + 4) >> 4) | ((byte(i) >> 6) << 4);
        ds = d * sc; ms = dm * mn;
    };
    float d0, d1, m0, m1;
    scale_min(2 * slice, d0, m0); scale_min(2 * slice + 1, d1, m1);
    const uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
    for (int j = 0; j < (HALF ? 4 : 8); ++j) {
        const int wj = HALF ? j + 4 * half : j;
        const uint32_t q = words[j];
        out[2*wj] = mmb_pack2(d0 * (q & 15) - m0, d0 * ((q >> 8) & 15) - m0);
        out[2*wj + 1] = mmb_pack2(d0 * ((q >> 16) & 15) - m0, d0 * ((q >> 24) & 15) - m0);
        out[16 + 2*wj] = mmb_pack2(d1 * ((q >> 4) & 15) - m1, d1 * ((q >> 12) & 15) - m1);
        out[16 + 2*wj + 1] = mmb_pack2(d1 * ((q >> 20) & 15) - m1, d1 * (q >> 28) - m1);
    }
}


__device__ __forceinline__ void mmb_dq_q51_pair(uint4 a, uint4 b, uint4 c, uint32_t * out) {
    const uint32_t words[12] = {a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w,c.x,c.y,c.z,c.w};
#pragma unroll
    for (int block = 0; block < 2; ++block) {
        const uint32_t dm = words[block * 6], high = words[block * 6 + 1];
        const float d = mmb_h2f((uint16_t)dm), m = mmb_h2f((uint16_t)(dm >> 16));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q = words[block * 6 + 2 + j];
            float lo[4], hi[4];
#pragma unroll
            for (int lane = 0; lane < 4; ++lane) {
                const int low = ((q >> (8 * lane)) & 15) | (((high >> (4 * j + lane)) & 1) << 4);
                const int upper = ((q >> (8 * lane + 4)) & 15) | (((high >> (16 + 4 * j + lane)) & 1) << 4);
                lo[lane] = d * low + m; hi[lane] = d * upper + m;
            }
            out[block * 16 + 2*j] = mmb_pack2(lo[0],lo[1]);
            out[block * 16 + 2*j + 1] = mmb_pack2(lo[2],lo[3]);
            out[block * 16 + 8 + 2*j] = mmb_pack2(hi[0],hi[1]);
            out[block * 16 + 8 + 2*j + 1] = mmb_pack2(hi[2],hi[3]);
        }
    }
}
