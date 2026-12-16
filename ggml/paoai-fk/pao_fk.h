// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// Mini-spec FK (roadmap § 6l-E.19.41, FK-F2): the two PaoAI types of P18's turned 4-bit FFN path. Our own code.
//   GGML_TYPE_PAO_Q4T (120): the FFN weights after the 32-wide turn, in Q4_0's 18-byte block (the 16-bit scale, then value j + 8 in the
//       low nibble of byte j and value j + 16 + 8 in its high nibble), so its to_float and from_float_ref are Q4_0's own functions.
//   GGML_TYPE_PAO_Q4W (121): the words, never in a file: a 32-bit scale and the same 16 bytes of codes + 8 (20 bytes a group of 32),
//       rounded by the drift switch's rule (a4sim.cu k_a4sim<32> without its turn; the graph turns first): m = the value of the largest
//       size with the larger value on a size tie (+0 for a group of zeros), d = m / -8 at 32 bits, id = 1 / d (0 when d is 0),
//       code + 8 = min(15, (int)(x * id + 8.5)) with the product and the sum each rounded to 32 bits (never one fused multiply-add).
//   pao_vec_dot_q4t_q4w: one row of 120 times one row of 121 as the graphics chip's F4 computes it: per group of 32 the whole-number
//       sum of the code products, then that sum times (the weight scale times the word scale) added to the row's 32-bit total.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

#define QK_PAO_FK 32

typedef struct {
    float   d;                    // the 32-bit word scale
    uint8_t qs[QK_PAO_FK / 2];    // code + 8: value j in the low nibble of byte j, value j + 16 in its high nibble
} block_pao_q4w;

void  pao_quantize_row_q4w_ref(const float * GGML_RESTRICT x, block_pao_q4w * GGML_RESTRICT y, int64_t k);
void  pao_dequantize_row_q4w(const block_pao_q4w * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);
bool  pao_validate_row_q4w(const void * data, size_t nbytes);
float pao_vec_dot_q4t_q4w(int n, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy);

#ifdef __cplusplus
}
#endif
