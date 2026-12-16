// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// PaoAI LW2 (spec LW2 r2 sec 3A.1): small-batch GQA pack for flash attention on an f16 K/V cache. For a 1..8 token batch
// (MTP helper, speculative verify) with grouped query heads, the rows of each KV head are split into S = 2 virtual heads,
// so flash attention reads each KV head once per batch instead of once per group of query heads. Same math per row (each
// row keeps its own mask row); only the layout changes. The port of the F1 pack (lw2-desk/vk-src, Vulkan, ours).
// PAOAI_LW2_PACK, read once: exactly "1" = on; any other value or unset = off (today's graph, the same nodes in the same order).
#pragma once

#include "ggml.h"
#include "llama-impl.h" // LLAMA_LOG_INFO

#include <cstdint>
#include <cstdlib>
#include <cstring>

// the switch: read once; one log line either way (on the first call)
static inline bool llama_pao_lw2_on() {
    static const bool v = []() -> bool {
        const char * e  = getenv("PAOAI_LW2_PACK");
        const bool   on = e != nullptr && strcmp(e, "1") == 0;
        LLAMA_LOG_INFO("PaoAI LW2: pack for 1-8 token batches on an f16 cache: %s\n", on ? "on" : "off");
        return on;
    }();
    return v;
}

// the max batch width for LW2 pack: read once from PAOAI_LW2_MAX_T (default 8; valid 8..16)
static inline int64_t llama_pao_lw2_max_t() {
    static const int64_t v = []() -> int64_t {
        const char * e = getenv("PAOAI_LW2_MAX_T");
        int64_t r = 8;
        if (e != nullptr && e[0] != '\0') {
            char * end = nullptr;
            long val = strtol(e, &end, 10);
            if (end == e || *end != '\0' || val < 8 || val > 16) {
                GGML_ABORT("PAOAI_LW2_MAX_T must be in 8..16 (got '%s')", e);
            }
            r = (int64_t) val;
        }
        LLAMA_LOG_INFO("PaoAI LW2: max T = %lld\n", (long long) r);
        return r;
    }();
    return v;
}

// the shape gate, without the env switch: 1..max_t tokens, grouped q (gqa even and >= 2), f16 K and V, one stream, a plain
// f16 causal mask [n_kv, T], no sinks, no v_mla, no top_k, no alibi bias
static inline bool llama_pao_lw2_shape_ok(const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v,
                                          const ggml_tensor * kq_mask, const ggml_tensor * sinks,
                                          const ggml_tensor * v_mla, const ggml_tensor * top_k,
                                          int64_t n_stream, float max_bias) {
    if (q == nullptr || k == nullptr || v == nullptr || kq_mask == nullptr) {
        return false;
    }
    const int64_t T   = q->ne[1];
    const int64_t H   = q->ne[2];
    const int64_t Hkv = k->ne[2];
    if (T < 1 || T > llama_pao_lw2_max_t()) {
        return false;
    }
    if (Hkv <= 0 || H % Hkv != 0) {
        return false;
    }
    const int64_t gqa = H / Hkv;
    if (gqa < 2 || gqa % 2 != 0) {
        return false;
    }
    // PaoAI Phase P16 (BUG-5): D=256 GQA=8 T=2..16 uses zero-scratch FP32 WMMA dense FA (qsa-decode.cu)
    // directly without LW2 pack, eliminating 30 cont/repeat ops/pass and SCR=148B MMA_F16 PM4 fallback=scratch.
    static const bool p16_on = []() {
        const char * e = getenv("PAOAI_35B_P16_FA_PM4");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0; // sealed default ON (=0 rollback)
    }();
    if (p16_on && q->ne[0] == 256 && k->ne[0] == 256 && v->ne[0] == 256 && gqa == 8 && T >= 2 && T <= 16) {
        return false;
    }
    if (k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16) {
        return false;
    }
    if (n_stream != 1 || q->ne[3] != 1) {
        return false;
    }
    if (kq_mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(kq_mask)) {
        return false;
    }
    if (kq_mask->ne[1] != T || kq_mask->ne[2] != 1 || kq_mask->ne[3] != 1) {
        return false;
    }
    if (sinks != nullptr || v_mla != nullptr || top_k != nullptr) {
        return false;
    }
    if (max_bias != 0.0f) {
        return false;
    }
    return true;
}

// the gate used by build_attn_mha: the switch AND the shape gate (the switch is evaluated first, so its line always prints)
static inline bool llama_pao_lw2_ok(const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v,
                                    const ggml_tensor * kq_mask, const ggml_tensor * sinks,
                                    const ggml_tensor * v_mla, const ggml_tensor * top_k,
                                    int64_t n_stream, float max_bias) {
    return llama_pao_lw2_on() && llama_pao_lw2_shape_ok(q, k, v, kq_mask, sinks, v_mla, top_k, n_stream, max_bias);
}

// the pack itself (no gate here: the caller checks it). q is the permuted view [D, T, H, 1] as build_attn_mha passes it,
// k and v are the f16 cache views [D, n_kv, Hkv, 1], mask is [n_kv, T] f16. S = 2 virtual heads per KV head:
//   qp   = cont(q) -> reshape_4d(D, T*gqa/2, 2*Hkv, 1)           (row r = t + T*(g % (gqa/2)), vh = g / (gqa/2) + 2*kvh)
//   mp   = repeat_4d(mask, n_kv, T*gqa/2, 1, 1)                  (row r has the mask row of token r % T)
//   fa   = flash_attn_ext(qp, k, v, mp)                          -> *fa_out (the op: caller registers it as fused)
//   out  = reshape_4d(fa, hsv, 2*Hkv, T, gqa/2) -> cont(permute(0,2,3,1)) -> reshape_4d(hsv, H, T, 1)
// Returns out [hsv, H, T, 1]; the caller's reshape_2d (llama-graph.cpp) then gives [hsv*H, T] as today.
static inline ggml_tensor * llama_pao_lw2_fattn(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                                                ggml_tensor * mask, float scale, float max_bias, float softcap,
                                                int64_t n_kv_max, ggml_tensor ** fa_out) {
    const int64_t S    = 2;
    const int64_t T    = q->ne[1];
    const int64_t H    = q->ne[2];
    const int64_t Hkv  = k->ne[2];
    const int64_t gqa  = H / Hkv;
    const int64_t m    = gqa / S;   // q heads per virtual head
    const int64_t hd   = q->ne[0];

    static bool printed[17] = {};
    if (T >= 1 && T <= 16 && !printed[T]) {
        printed[T] = true;
        LLAMA_LOG_INFO("PaoAI LW2: packed T=%lld rows=%lld heads=%lld\n", (long long) T, (long long) (T * m), (long long) (S * Hkv));
    }

    ggml_tensor * qp = ggml_cont(ctx, q);                                      // PaoAI LW2
    qp = ggml_reshape_4d(ctx, qp, hd, T * m, S * Hkv, 1);                      // PaoAI LW2
    ggml_tensor * mp = ggml_repeat_4d(ctx, mask, mask->ne[0], T * m, 1, 1);    // PaoAI LW2

    ggml_tensor * fa = ggml_flash_attn_ext(ctx, qp, k, v, mp, scale, max_bias, softcap); // PaoAI LW2
    ggml_flash_attn_ext_set_n_kv_max(fa, static_cast<int32_t>(n_kv_max));      // PaoAI LW2
    ggml_prec_set_acc(fa, GGML_PREC_F32);                                      // PaoAI LW2
    *fa_out = fa;                                                              // PaoAI LW2

    const int64_t hsv = fa->ne[0];                                             // PaoAI LW2
    ggml_tensor * out = ggml_reshape_4d(ctx, fa, hsv, S * Hkv, T, m);          // PaoAI LW2
    out = ggml_cont(ctx, ggml_permute(ctx, out, 0, 2, 3, 1));                  // PaoAI LW2
    out = ggml_reshape_4d(ctx, out, hsv, H, T, 1);                             // PaoAI LW2
    return out;                                                                // PaoAI LW2
}
