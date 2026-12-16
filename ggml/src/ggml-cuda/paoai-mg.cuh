// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// PaoAI (Mini-spec MG, roadmap § 6l-E.19.39): the same-words merges for the 27B's reading. Each runs only when its setting is set to a non-zero value (read once):
// GGML_CUDA_PAO_ADDNORM16 (M1), GGML_CUDA_PAO_ATTNOUT16 (M2), GGML_CUDA_PAO_QPATH (M3). Unset or 0 = today's kernels.
#pragma once
#include "common.cuh"

// m = 1 (M1), 2 (M2) or 3 (M3); the three settings are read once, and one line names them in the log
bool ggml_cuda_pao_mg_on(int m);

// M1: sum = a + b (k_bin_bcast's op_add), then rms_norm(sum) * w with rms_norm_f32<1024, true>'s reduction, one block of 1024 per row;
// out32 and out16 (F1's f16 copy, rounded as convert_f32_f16_cont rounds) may each be null
void ggml_cuda_pao_addnorm16(ggml_backend_cuda_context & ctx, const float * a, const float * b, float * sum, const float * w,
        float * out32, half * out16, int ncols, int64_t nrows, float eps);

// PaoAI (PH1 C3, spec-ph1.md r1): M1 with one operand read as bf16 straight from the NPU's C part (side 0 = a, 1 = b; o = the other,
// f32), widened at load (bits << 16: the bytes today's unpack writes), the sum in the same operand order; a NaN/Inf bf16 sets bit in flag
void ggml_cuda_pao_addnorm16_c16(ggml_backend_cuda_context & ctx, const uint16_t * c16, int side, const float * o, float * sum,
        const float * w, float * out32, half * out16, int ncols, int64_t nrows, float eps, unsigned * flag, unsigned bit);

// M2: per row of 64 numbers, fwht_cuda<64>'s turn of fa (its scale), then sigmoid(gate) * that, the gate read as cont_sigmoid_mul reads
// it (rows of n numbers, o0 numbers apart); out32 and out16 may each be null
void ggml_cuda_pao_attnout16(ggml_backend_cuda_context & ctx, const float * fa, const float * gate, float * out32, half * out16,
        int64_t nelem, int64_t n, int64_t o0, float scale);

// M3 (in rope.cu, which holds rope_yarn): RMS_NORM(x) * w as rms_rows_f32<false, false> computes it, the multi-section rope with
// rope's own settings, and fwht_cuda<256>'s turn, one wave per row of 256, into had's data
void ggml_cuda_pao_qpath(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, float eps,
        const ggml_tensor * rope, ggml_tensor * had);

// P4-L3 (spec-phase4-1000tps.md r1 Sec 2.3): PAOAI_P4_ADDNORM_WORDS=0..1 (default 0) fused addnorm16[_c16] -> k_pfk_words64.
bool ggml_cuda_pao_addnorm_words_on();
void ggml_cuda_pao_addnorm16_words64(ggml_backend_cuda_context & ctx, const float * a, const float * b, float * sum,
        const float * w, uint8_t * words, int ncols, int64_t nrows, float eps);
void ggml_cuda_pao_addnorm16_c16_words64(ggml_backend_cuda_context & ctx, const uint16_t * c16, int side, const float * o,
        float * sum, const float * w, uint8_t * words, int ncols, int64_t nrows, float eps, unsigned * flag, unsigned bit);
int  ggml_cuda_pao_addnorm_words64_plan(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, uint16_t * dst16, int & j3_out);
