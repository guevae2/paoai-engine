// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// Mini-spec FK (roadmap § 6l-E.19.41, FK-F3 to FK-F5): P18's turned 4-bit FFN path on the graphics chip. Our own code.
#pragma once

#include "common.cuh"

// GGML_CUDA_PAO_FK=1 (read once): the same switch llama reads (src/llama-pao-fk.h); off: nothing here runs
bool ggml_cuda_pao_fk_on();
// type 120's product on this chip: src1 F32 (the turned words' 32-bit values, or found as 4-bit words in the cache), dst F32
bool ggml_cuda_pao_fk_supported(int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
void ggml_cuda_pao_fk_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
// the 32-wide turn (a MUL_MAT with the Hadamard hint and a 32 x 32 src0): writes dst's F32 (butterflies, then the 32-bit constant,
// as the drift switch) and, with the switch on, dst's 4-bit words into the cache; false = not taken (the caller's own route)
bool ggml_cuda_pao_fk_turn(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
// FK-F5's merges, called from ggml_cuda_try_fuse with the switch on: 0 = no match; GGML_CUDA_FUSED_SELF-style -1 = node i done;
// n > 0 = nodes i to i + n done
int  ggml_cuda_pao_fk_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
void ggml_cuda_pao_fk_begin_graph(ggml_backend_cuda_context & ctx);
void ggml_cuda_pao_fk_release(ggml_backend_cuda_context & ctx);

// P4-L1 (spec-phase4-1000tps.md r1 Sec 2.1): PAOAI_FK_SWIZZLE=0..3 (default 0).
int ggml_cuda_pao_fk_swizzle();

template <int SWIZZLE>
__host__ __device__ __forceinline__ void pao_fk_swizzle_coords(
        const int bx, const int by, const int gx, const int gy, int & mb, int & tb) {
    mb = bx;
    tb = by;
    if constexpr (SWIZZLE > 0) {
        constexpr int M_GRP = SWIZZLE == 1 ? 1 : (SWIZZLE == 2 ? 2 : 4);
        const uint32_t ugx = (uint32_t) gx;
        const uint32_t ugy = (uint32_t) gy;
        const uint32_t id = (uint32_t) bx + (uint32_t) by * ugx;
        const uint32_t group = id / ((uint32_t) M_GRP * ugy);
        const uint32_t m_start = group * (uint32_t) M_GRP;
        const uint32_t tail_rem = ugx - m_start;
        const uint32_t m_w = (uint32_t) M_GRP < tail_rem ? (uint32_t) M_GRP : tail_rem;
        const uint32_t rem = id - m_start * ugy;
        tb = (int) (rem / m_w);
        mb = (int) (m_start + (rem % m_w));
    }
}

void ggml_cuda_pao_fk_mm_w64_swizzle(cudaStream_t s, const uint8_t * W, const uint4 * xc, const float * xd,
        float * D, int M, int T, int G, int swizzle);
void ggml_cuda_pao_fk_ffn_w64_swizzle(cudaStream_t s, const uint8_t * Wg, const uint8_t * Wu, const uint8_t * xw,
        int64_t nx, uint8_t * words, int M, int T, int G, int swizzle);

// P4-L3 (spec-phase4-1000tps.md r1 Sec 2.3): addnorm16[_c16] -> k_pfk_words64 merge hooks.
bool ggml_cuda_pao_fk_words64_active();
int  ggml_cuda_pao_fk_match_turn_after(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int j2, const ggml_tensor * mul);
uint8_t * ggml_cuda_pao_fk_commit_turn_words(ggml_backend_cuda_context & ctx, const ggml_tensor * mul, const ggml_tensor * turn);
size_t ggml_cuda_pao_fk_nof32_count(const ggml_backend_cuda_context & ctx);
const uint8_t * ggml_cuda_pao_fk_find_words(const ggml_backend_cuda_context & ctx, const ggml_tensor * t, size_t n);

// P6 (spec-phase6-ffn-kernel.md r1): faster FFN inner-loop math (all default 0).
int ggml_cuda_pao_fk_lds_pack();
int ggml_cuda_pao_fk_sched();
int ggml_cuda_pao_fk_dd_hoist();

__host__ __device__ __forceinline__ void pao_fk_swizzle_coords_rt(
        const int swizzle, const int bx, const int by, const int gx, const int gy, int & mb, int & tb) {
    mb = bx;
    tb = by;
    if (swizzle > 0) {
        const int m_grp = swizzle == 1 ? 1 : (swizzle == 2 ? 2 : 4);
        const uint32_t ugx = (uint32_t) gx;
        const uint32_t ugy = (uint32_t) gy;
        const uint32_t id = (uint32_t) bx + (uint32_t) by * ugx;
        const uint32_t group = id / ((uint32_t) m_grp * ugy);
        const uint32_t m_start = group * (uint32_t) m_grp;
        const uint32_t tail_rem = ugx - m_start;
        const uint32_t m_w = (uint32_t) m_grp < tail_rem ? (uint32_t) m_grp : tail_rem;
        const uint32_t rem = id - m_start * ugy;
        tb = (int) (rem / m_w);
        mb = (int) (m_start + (rem % m_w));
    }
}

void ggml_cuda_pao_fk_mm_w64_p6(cudaStream_t s, const uint8_t * W, const uint4 * xc, const float * xd,
        float * D, int M, int T, int G, int swizzle, int lds_pack, int sched, int dd_hoist);
void ggml_cuda_pao_fk_ffn_w64_p6(cudaStream_t s, const uint8_t * Wg, const uint8_t * Wu, const uint8_t * xw,
        int64_t nx, uint8_t * words, int M, int T, int G, int swizzle, int lds_pack, int sched, int dd_hoist);
