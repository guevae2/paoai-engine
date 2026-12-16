// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// E1 GPU-side helpers, core part (spec-e1.md section 3.3). Own code, written from the bfp16ebs8 format facts in
// ns3/pack_ns3.py's header and the XF layout contract there. Nothing here is copied from any example or kernel source.
//
// This header holds the per-block arithmetic and the A-stream address as __host__ __device__ functions, so the same
// source runs on the GPU (e1_gpu.hip) and on the desk CPU (desk test: g++ with E1_HOST_ONLY, compared with
// pack_ns3.pack_a byte for byte).
//
// bfp16ebs8 block (9 bytes, 8 values along K): byte 0 = exponent E, bytes 1..8 = two's-complement mantissas q_j;
// value_j = q_j * 2^(E - 133). Our rounding (the pack_ns3 rule, frozen): E = the largest float32 exponent field of the
// 8 values (an all-zero or all-subnormal block writes E = 0 and scales as E = 1); q_j = round-half-even(v_j * 2^(133 -
// max(E, 1))), clamped to [-128, 127]; no negative zero.
#pragma once
#include <stdint.h>
#include <stddef.h>

#if defined(E1_HOST_ONLY)
#include <math.h>
#include <string.h>
#define E1_HD inline
#else
#include <hip/hip_runtime.h>
#define E1_HD __host__ __device__ inline
#endif

// XF design constants (design_ns3.DESIGNS["XF"]): register block RI = 2 rows, so G = 4 / RI = 2.
#define E1_RI 2
#define E1_G (4 / E1_RI)
#define E1_SUB 72          // one sub-tile: 8 rows x (1 exponent + 8 mantissas)

E1_HD uint32_t e1_f32_bits(float x) {
#if defined(E1_HOST_ONLY)
    uint32_t u; memcpy(&u, &x, 4); return u;
#else
    return __float_as_uint(x);
#endif
}

// One 8-value block -> 9 bytes (exponent, then 8 mantissas). v must be finite.
E1_HD void e1_block9(const float v[8], uint8_t out[9]) {
    uint32_t fmax = 0;
    for (int j = 0; j < 8; ++j) {
        const uint32_t f = (e1_f32_bits(v[j]) >> 23) & 0xFFu;
        fmax = f > fmax ? f : fmax;
    }
    const int e = fmax < 1u ? 1 : (int) fmax;
    out[0] = (uint8_t) fmax;
    for (int j = 0; j < 8; ++j) {
        // v * 2^(133 - e) is exact (power-of-two scale, |result| < 128 by the choice of e); rintf rounds half to even.
        float q = rintf(ldexpf(v[j], 133 - e));
        q = q > 127.0f ? 127.0f : (q < -128.0f ? -128.0f : q);
        const int qi = (int) q;            // -0.0f becomes 0: no negative zero
        out[1 + j] = (uint8_t) (int8_t) qi;
    }
}

// Byte offset of the 72-byte sub-tile that holds rows [8 rb, 8 rb + 8) and K block kb (values [8 kb, 8 kb + 8)) in the
// XF A stream for M rows (M % 512 == 0) and K (K % 64 == 0). pack_ns3.pack_a order: [r][mt][s][p][g][k_sub][i][72],
// with rb = 4 L + r, L = ((mt * 4 + p) * G + g) * RI + i, kb = 8 s + k_sub.
E1_HD size_t e1_a_subtile_offset(int rb, int kb, int M, int K) {
    const int r = rb & 3, L = rb >> 2;
    const int i = L % E1_RI, t = L / E1_RI;
    const int g = t % E1_G, u = t / E1_G;
    const int p = u & 3, mt = u >> 2;
    const int s = kb >> 3, ks = kb & 7;
    const size_t MT = (size_t) M / 512, S = (size_t) K / 64;
    return ((((((((size_t) r * MT + mt) * S + s) * 4 + p) * E1_G + g) * 8 + ks) * E1_RI + i) * E1_SUB);
}

// One sub-tile: 8 rows x 8 values. row_ptr(w) gives row 8 rb + w of X as float values (rows >= m_valid are zero).
// Writes 72 bytes at dst (dst is 4-byte aligned: every sub-tile offset is a multiple of 72).
template <typename LoadRow>
E1_HD void e1_subtile(LoadRow load8, uint8_t *dst) {
    uint8_t buf[E1_SUB];
    for (int w = 0; w < 8; ++w) {
        float v[8];
        load8(w, v);
        e1_block9(v, buf + 9 * w);
    }
    uint32_t *d32 = (uint32_t *) dst;
    for (int x = 0; x < E1_SUB / 4; ++x) {
        const uint32_t word = (uint32_t) buf[4 * x] | ((uint32_t) buf[4 * x + 1] << 8) |
                              ((uint32_t) buf[4 * x + 2] << 16) | ((uint32_t) buf[4 * x + 3] << 24);
        d32[x] = word;
    }
}

// bf16 bits -> float (exact).
E1_HD float e1_bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
#if defined(E1_HOST_ONLY)
    float f; memcpy(&f, &u, 4); return f;
#else
    return __uint_as_float(u);
#endif
}
