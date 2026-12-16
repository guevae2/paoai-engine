// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// Mini-spec FK (roadmap § 6l-E.19.41, FK-F2): P18's graph switch. GGML_CUDA_PAO_FK=1 (read once) loads the qwen35 file's turned 4-bit
// FFN copies (type 120) and their 32-wide turn, and lets a piece of LLAMA_PAO_FK_MIN_TOKENS words or more read them; unset or any
// other value: the copies are skipped and the graph is today's. The floor is F1's (mmb_min_t) and F4's in ggml-cuda (paoai-fk.cu).
#pragma once

#include <cstdint>
#include <cstdlib>

#include "llama-impl.h"   // PaoAI (Plan PF): the floor setting's two log lines

static inline bool llama_pao_fk_on() {
    static const bool v = getenv("GGML_CUDA_PAO_FK") != nullptr && atoi(getenv("GGML_CUDA_PAO_FK")) == 1;
    return v;
}

// PaoAI (K64, spec-k64.md r1 D2): PAOAI_FK_W64, read once, the same parse as paoai-fk.cu's pfk_w64(): "1" = on, unset, empty or
// "0" = off, anything else = off here (the kernel library aborts on it). The loader uses it to refuse a file whose FFN copies'
// type does not match the switch.
static inline bool llama_pao_fk_w64_on() {
    static const bool v = [] {
        const char * e = getenv("PAOAI_FK_W64");
        if (e == nullptr || e[0] == '\0' || (e[0] == '0' && e[1] == '\0')) return false;
        if (e[0] == '1' && e[1] == '\0') return true;
        GGML_ABORT("PaoAI K64: PAOAI_FK_W64=%s is not 0 or 1", e);   // K64R-08: the kernel library aborts on it too, but only at the first product; here the model load stops
    }();
    return v;
}

constexpr int64_t LLAMA_PAO_FK_MIN_TOKENS = 512;

// PaoAI (Plan PF, research/27b-pe/pf1/plan-pf1.md, idea P23): the floor as a setting. PAOAI_FK_MIN_T, read once: unset or empty =
// LLAMA_PAO_FK_MIN_TOKENS (today's graph, unchanged); an integer from 1 to 512 = pieces of that many words or more take the FK path
// (one info line); any other value = 512 and one warning line. The chip side needs no change: its op takes any piece length.
static inline int64_t llama_pao_fk_min_tokens() {
    static const int64_t v = []() -> int64_t {
        const char * e = getenv("PAOAI_FK_MIN_T");
        if (e == nullptr || e[0] == '\0') return LLAMA_PAO_FK_MIN_TOKENS;
        char * end = nullptr;
        const long x = strtol(e, &end, 10);
        if (end == e || *end != '\0' || x < 1 || x > LLAMA_PAO_FK_MIN_TOKENS) {
            LLAMA_LOG_WARN("PAOAI_FK_MIN_T must be 1 to 512 (got \"%s\"); using 512\n", e);
            return LLAMA_PAO_FK_MIN_TOKENS;
        }
        LLAMA_LOG_INFO("PAOAI_FK_MIN_T=%ld: pieces of %ld words or more take the FK path\n", x, x);
        return (int64_t) x;
    }();
    return v;
}
