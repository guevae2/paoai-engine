// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// E1 weight converter, core part (spec-e1.md section 3.4). Own code, written from FORMAT FACTS only (the ROCmFP4 block
// layout, code book and scale rule, recorded in spec-e1.md section 1 with their file:line sources); no line of the
// engine's MIT FP4 port or of any kernel/example source is copied. Shared by the GPU kernel (e1_conv.hip) and the desk
// test (g++ -DE1_HOST_ONLY), like e1_gpu_core.h.
//
// Source: GGUF dense tensors of ggml type 100 (block of 32 weights, 18 B: qs[16] then two scale bytes; weights 0-15 =
// low nibbles of qs[0..15] with scale byte 0, weights 16-31 = high nibbles with scale byte 1) or type 101 (17 B: qs[16]
// then one scale byte for all 32). A GGUF tensor [K, N] stores N rows of K weights, rows back to back.
// Code c (4 bits): magnitude {0,1,2,3,4,6,8,10}[c & 7], negative if c & 8. Scale byte s: s > 0x7e -> 0; else with
// E = s >> 3, M = s & 7: E == 0 -> M * 2^-10, else (8 + M) * 2^(E - 11). Weight = magnitude * sign * scale (exact in f32).
// Target: the XF B stream (pack_ns3.pack_b, W^T given as N rows of K): order [c][nt][s][jg][k_sub][j][72], NT 128,
// RJ 2, JG = NT / 8 / RJ = 8, NTL = N / 1024; one 72-byte sub-tile = 8 rows of N x one 8-value K block.
#pragma once
#include "e1_gpu_core.h"

#define E1_NT 128
#define E1_RJ 2
#define E1_JG (E1_NT / 8 / E1_RJ)
#define E1_MAXSEG 3

// One source tensor placed at rows [n0, n0 + rows) of the fused N range.
struct E1Seg {
    const uint8_t *data;   // first byte of row 0 (device pointer on the GPU, host pointer on the desk)
    int type;              // 100 or 101
    int n0, rows;
};

struct E1ConvArgs {
    E1Seg seg[E1_MAXSEG];
    int nseg, N, K;
};

E1_HD float e1_fp4_scale(uint8_t s) {
    if (s > 0x7e) return 0.0f;
    const int E = s >> 3, M = s & 7;
    return E == 0 ? ldexpf((float) M, -10) : ldexpf((float) (8 + M), E - 11);
}

E1_HD float e1_fp4_mag(int c) {
    const float t[8] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 10.0f};   // the code book, format fact F9
    return t[c & 7];
}

E1_HD int64_t e1_fp4_row_bytes(int type, int K) { return (int64_t) (K / 32) * (type == 100 ? 18 : 17); }
E1_HD int64_t e1_q8_0_row_bytes(int K) { return (int64_t) (K / 32) * 34; }
E1_HD int64_t e1_seg_row_bytes(int type, int K) { return type == 8 ? e1_q8_0_row_bytes(K) : e1_fp4_row_bytes(type, K); }

// IEEE-754 binary16 -> binary32 without device header dependency.
E1_HD float e1_fp16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31;
    const uint32_t e = (h >> 10) & 31u;
    const uint32_t m = h & 1023u;
    float f = 0.0f;
    if (e == 0) {
        f = ldexpf((float) m, -24);
    } else if (e == 31) {
        f = 0.0f;
    } else {
        f = ldexpf((float) (1024u + m), (int) e - 25);
    }
    return s ? -f : f;
}

E1_HD void e1_q8_0_load8(const uint8_t *row, int kb, float v[8]) {
    const int b = kb >> 2, p0 = (kb & 3) * 8;
    const uint8_t *blk = row + (int64_t) b * 34;
    const uint16_t dh = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
    const float d = e1_fp16_to_f32(dh);
    for (int j = 0; j < 8; ++j) {
        v[j] = (float) (int8_t) blk[2 + p0 + j] * d;
    }
}

// The 8 weights k = 8 kb .. 8 kb + 7 of row r of one tensor (all inside one 32-block and one half of it).
E1_HD void e1_fp4_load8(const uint8_t *row, int type, int kb, float v[8]) {
    const int b = kb >> 2, p0 = (kb & 3) * 8;
    const uint8_t *blk = row + (int64_t) b * (type == 100 ? 18 : 17);
    const bool hi = p0 >= 16;
    const uint8_t sb = type == 100 ? blk[16 + (hi ? 1 : 0)] : blk[16];
    const float d = e1_fp4_scale(sb);
    const int q0 = hi ? p0 - 16 : p0;
    for (int j = 0; j < 8; ++j) {
        const uint8_t byte = blk[q0 + j];
        const int c = hi ? (byte >> 4) : (byte & 0xF);
        const float mag = e1_fp4_mag(c) * d;
        v[j] = (c & 8) ? -mag : mag;
    }
}

E1_HD size_t e1_b_subtile_offset(int nb, int kb, int N, int K) {
    const int NTL = N / 1024;
    const int j = nb % E1_RJ, q = nb / E1_RJ;
    const int jg = q % E1_JG, q2 = q / E1_JG;
    const int t = q2 % NTL, c = q2 / NTL;
    const int s = kb >> 3, ks = kb & 7;
    const size_t S = (size_t) K / 64;
    return ((((((size_t) c * NTL + t) * S + s) * E1_JG + jg) * 8 + ks) * E1_RJ + j) * E1_SUB;
}

// Fill one B sub-tile (rows 8 nb .. 8 nb + 7 of the fused N range, K block kb).
E1_HD void e1_conv_subtile(const E1ConvArgs &a, int nb, int kb, uint8_t *B) {
    auto load8 = [&](int w, float v[8]) {
        const int n = nb * 8 + w;
        for (int i = 0; i < a.nseg; ++i) {
            const E1Seg &g = a.seg[i];
            if (n >= g.n0 && n < g.n0 + g.rows) {
                const uint8_t *rp = g.data + (int64_t) (n - g.n0) * e1_seg_row_bytes(g.type, a.K);
                if (g.type == 8) {
                    e1_q8_0_load8(rp, kb, v);
                } else {
                    e1_fp4_load8(rp, g.type, kb, v);
                }
                return;
            }
        }
        for (int j = 0; j < 8; ++j) v[j] = 0.0f;   // zero-padded tail rows [next, a.N) when N_raw < N_pad
    };
    e1_subtile(load8, B + e1_b_subtile_offset(nb, kb, a.N, a.K));
}

// Argument check shared by the GPU entry and the desk driver: segments sorted, contiguous, each 8-row aligned;
// N % 1024 == 0; K % 64 == 0; types 8 (Q8_0), 100 or 101. Trailing rows [next, a.N) zero-padded for Q8_0 (e.g. 2560->3072).
E1_HD bool e1_conv_args_ok(const E1ConvArgs &a) {
    if (a.nseg < 1 || a.nseg > E1_MAXSEG || a.N <= 0 || a.N % 1024 || a.K <= 0 || a.K % 64) return false;
    int next = 0;
    for (int i = 0; i < a.nseg; ++i) {
        const E1Seg &g = a.seg[i];
        if (!g.data || (g.type != 8 && g.type != 100 && g.type != 101) || g.n0 != next || g.rows <= 0 || g.rows % 8) return false;
        next += g.rows;
    }
    return next == a.N || (a.seg[0].type == 8 && next <= a.N);
}
