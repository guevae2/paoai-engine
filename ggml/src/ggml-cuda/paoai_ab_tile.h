// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
//
// PaoAI (Mini-spec DT, research/27b-pe/dt1/plan-dt1.md DT-F1): the alpha/beta projection's tile pick and grid,
// in its own small header so a host-only test compiles it (plain C++; no GPU headers, no ggml headers).
//
// The launcher ggml_cuda_mul_mat_mmb_rf4 (ggml/src/ggml-cuda/mmb.cu) calls
//
//     paoai_ab_tile_pick(M, K, T, wtype, setting)
//
// with M = src0->ne[1], K = src0->ne[0], wtype = (int) src0->type, setting = PAOAI_AB_TILE's once-read value, and
//
//     T = src1->ne[1] * src1->ne[2] * src1->ne[3]
//
// -- the launcher's word count (the call's tokens over batch and heads; NOT K, NOT the matrix's column count).
//
// It returns the setting (1 = the 64 x 32 tile, 2 = the 64 x 64 tile) only when the weight type is alpha/beta's
// (type 101 = GGML_TYPE_Q4_0_ROCMFP4_FAST, whose fused-kernel id 9 = MMB_WT_RF4F the new launches use),
// M <= 64 (alpha/beta's 48 rows; M 64 is the last single-row-block case), K == 5,120 and T is 511 or 512 (the
// 8K read's piece sizes); it returns 0 (= today's launch) for every other call, so k/v (type 100, M 1,024),
// the gate (type 101, M 6,144), qkv (M 10,240) and the FFN keep today's launch.
// setting 0, 3, -1 or any other value that is not 1 or 2 returns 0.
//
// The tile table pins the two legal (BM, BN, WTM, WTN) pairs: the kernel needs (BM/WTM) * (BN/WTN) == 8 waves
// (MMB_NT 256 = 8 waves of 32 threads) with WTM and WTN multiples of 16; a wrong pair compiles clean but
// writes into the next column block (plan-dt1.md DT-3, the plan check's high finding), so the rule is
// static_asserted here and a wrong pair cannot even compile.
#ifndef PAOAI_AB_TILE_H
#define PAOAI_AB_TILE_H

struct paoai_ab_tile_dims { int bm, bn, wtm, wtn; };

// pick 0 is today's 128-row launch (no entry of its own); picks 1 and 2 are Mini-spec DT's two candidates
static constexpr paoai_ab_tile_dims paoai_ab_tiles[3] = {
    {0, 0, 0, 0},       // pick 0: unused (today's launch)
    {64, 32, 16, 16},   // pick 1: 64 x 32, WTM/WTN 16/16 -- (64/16) * (32/16) = 4 * 2 = 8 waves
    {64, 64, 32, 16},   // pick 2: 64 x 64, WTM/WTN 32/16 -- (64/32) * (64/16) = 2 * 4 = 8 waves
};
static_assert((paoai_ab_tiles[1].bm / paoai_ab_tiles[1].wtm) * (paoai_ab_tiles[1].bn / paoai_ab_tiles[1].wtn) == 8,
    "the 64x32 tile must make 8 waves of 32 threads");
static_assert((paoai_ab_tiles[2].bm / paoai_ab_tiles[2].wtm) * (paoai_ab_tiles[2].bn / paoai_ab_tiles[2].wtn) == 8,
    "the 64x64 tile must make 8 waves of 32 threads");
static_assert(paoai_ab_tiles[1].wtm % 16 == 0 && paoai_ab_tiles[1].wtn % 16 == 0,
    "the 64x32 tile's WTM and WTN must be multiples of 16 (the WMMA fragment size)");
static_assert(paoai_ab_tiles[2].wtm % 16 == 0 && paoai_ab_tiles[2].wtn % 16 == 0,
    "the 64x64 tile's WTM and WTN must be multiples of 16 (the WMMA fragment size)");

static inline int paoai_ab_tile_pick(int M, int K, int T, int wtype, int setting) {
    if (setting != 1 && setting != 2) return 0;
    if (wtype != 101) return 0;          // alpha/beta's weight type (GGML_TYPE_Q4_0_ROCMFP4_FAST; WTYPE 9 = MMB_WT_RF4F)
    if (M > 64) return 0;                // alpha/beta's 48 rows; M 64 is the last single-row-block case
    if (K != 5120) return 0;
    if (T != 511 && T != 512) return 0;  // the 8K read's piece sizes only; every other read keeps today's tile
    return setting;
}

// the launch grid for a picked tile: ((M + BM - 1) / BM, (T + BN - 1) / BN) -- M 48 gives x 1 for both tiles
// (GB's M / 64 rule would give x 0 and launch nothing), T 511 and T 512 give y 16 for pick 1 and y 8 for
// pick 2. pick 0 (today's launch) writes 0, 0: the caller must not use the grid when the pick is 0.
static inline void paoai_ab_tile_grid(int M, int T, int pick, int * gx, int * gy) {
    if (pick != 1 && pick != 2) { *gx = 0; *gy = 0; return; }
    const paoai_ab_tile_dims t = paoai_ab_tiles[pick];
    *gx = (M + t.bm - 1) / t.bm;
    *gy = (T + t.bn - 1) / t.bn;
}

#endif // PAOAI_AB_TILE_H
