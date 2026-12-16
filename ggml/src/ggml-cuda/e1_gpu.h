// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// E1 GPU helpers, public API (spec-e1.md section 3.3). Own code.
//   e1_pack_a_*  : X (row-major, rows of K values, row stride ldx elements) -> the XF bfp16ebs8 A stream for M rows,
//                  written straight into A (a GPU pointer; in E1 the hipMalloc buffer that XRT imports, path m7r).
//                  Rows [m_valid, M) are written as zero blocks (9 zero bytes each), so a 384-row piece pads to 512.
//   e1_unpack_c  : C (bf16, row-major, M rows of N, the NPU output) -> dst float, columns [col0, col0 + ncols) of
//                  rows [0, m_valid); dst row stride ldd elements. One call per output tensor (in_lin: qkv, then gate).
// Every call checks its arguments and returns hipErrorInvalidValue on a bad one (nothing launched). Asynchronous on s.
#pragma once
#include <stdint.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#ifdef __cplusplus
extern "C" {
#endif
hipError_t e1_pack_a_f16(const __half *X, int64_t ldx, int m_valid, int M, int K, uint8_t *A, hipStream_t s);
hipError_t e1_pack_a_f32(const float *X, int64_t ldx, int m_valid, int M, int K, uint8_t *A, hipStream_t s);
hipError_t e1_unpack_c(const uint16_t *C, int M, int N, int m_valid, int col0, int ncols, float *dst, int64_t ldd,
                       hipStream_t s);
#ifdef __cplusplus
}
#endif
