// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// Mini-spec FK (roadmap § 6l-E.19.41, FK-F2): the processor's side of the two PaoAI types (pao_fk.h has the rules). Our own code.
#include "pao_fk.h"

#include <assert.h>
#include <math.h>

typedef struct {
    ggml_fp16_t d;
    uint8_t     qs[QK_PAO_FK / 2];
} pao_block_q4t;   // Q4_0's block, the layout of type 120

static_assert(sizeof(pao_block_q4t) == 18, "type 120 holds Q4_0's 18-byte block");
static_assert(sizeof(block_pao_q4w) == 20, "type 121 is a 32-bit scale and 16 bytes of codes");

// FK commit 3: x * id + 8.5 in ONE rounding (fmaf), as the chip computes it: hipcc makes one fused multiply-add (v_fmaak_f32) of
// __fadd_rn(__fmul_rn(x, id), 8.5f) in k_pfk_words and in the drift switch k_a4sim (HIP's __fmul_rn does not stop contraction);
// two roundings here took the next code on about 1 value in 10 million (block K's stop, 11-02)

void pao_quantize_row_q4w_ref(const float * GGML_RESTRICT x, block_pao_q4w * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_PAO_FK == 0);
    const int64_t nb = k / QK_PAO_FK;
    for (int64_t i = 0; i < nb; i++) {
        const float * v = x + i * QK_PAO_FK;
        float amax = 0.0f, m = 0.0f;   // a group of zeros keeps m = +0
        for (int j = 0; j < QK_PAO_FK; j++) {
            const float a = fabsf(v[j]);
            if (a > amax) {
                amax = a; m = v[j];
            } else if (a == amax && v[j] > m) {
                m = v[j];   // a size tie: the larger value
            }
        }
        const float d  = m / -8.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t q[QK_PAO_FK];
        for (int j = 0; j < QK_PAO_FK; j++) {
            const int qi = (int) fmaf(v[j], id, 8.5f);
            q[j] = (uint8_t) (qi < 15 ? qi : 15);
        }
        y[i].d = d;
        for (int j = 0; j < QK_PAO_FK / 2; j++) {
            y[i].qs[j] = (uint8_t) (q[j] | (q[j + QK_PAO_FK / 2] << 4));
        }
    }
}

void pao_dequantize_row_q4w(const block_pao_q4w * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_PAO_FK == 0);
    const int64_t nb = k / QK_PAO_FK;
    for (int64_t i = 0; i < nb; i++) {
        for (int j = 0; j < QK_PAO_FK / 2; j++) {
            y[i * QK_PAO_FK + j]                 = (float) ((x[i].qs[j] & 0x0F) - 8) * x[i].d;
            y[i * QK_PAO_FK + j + QK_PAO_FK / 2] = (float) ((x[i].qs[j] >> 4) - 8) * x[i].d;
        }
    }
}

bool pao_validate_row_q4w(const void * data, size_t nbytes) {
    if (nbytes % sizeof(block_pao_q4w) != 0) {
        return false;
    }
    const block_pao_q4w * b = (const block_pao_q4w *) data;
    for (size_t i = 0; i < nbytes / sizeof(block_pao_q4w); i++) {
        if (!isfinite(b[i].d)) {
            return false;
        }
    }
    return true;
}

float pao_vec_dot_q4t_q4w(int n, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy) {
    assert(n % QK_PAO_FK == 0);
    const pao_block_q4t * x = (const pao_block_q4t *) vx;
    const block_pao_q4w * y = (const block_pao_q4w *) vy;
    float sumf = 0.0f;
    for (int i = 0; i < n / QK_PAO_FK; i++) {
        int isum = 0;
        for (int j = 0; j < QK_PAO_FK / 2; j++) {
            isum += ((x[i].qs[j] & 0x0F) - 8) * ((y[i].qs[j] & 0x0F) - 8);
            isum += ((x[i].qs[j] >>   4) - 8) * ((y[i].qs[j] >>   4) - 8);
        }
        sumf += (float) isum * (ggml_fp16_to_fp32(x[i].d) * y[i].d);
    }
    return sumf;
}
