// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// S14 Phase 2 default-off runtime feature flags (spec-phase2-gdn-smallops.md r1).
// All 4 flags default OFF (0); invalid strings warn cleanly and stay OFF.
#pragma once
#include <cstdio>
#include <cstdlib>

static inline bool paoai_p2_parse_flag(const char * name) {
    const char * e = std::getenv(name);
    if (!e || !e[0] || (e[0] == '0' && !e[1])) {
        return false;
    }
    if (e[0] == '1' && !e[1]) {
        return true;
    }
#ifdef GGML_LOG_WARN
    GGML_LOG_WARN("PaoAI P2: %s must be unset, 0 or 1 (got \"%s\"); off\n", name, e);
#else
    std::fprintf(stderr, "PaoAI P2: %s must be unset, 0 or 1 (got \"%s\"); off\n", name, e);
#endif
    return false;
}

static inline bool paoai_p2_gdn_conv(void)    { static const bool v = paoai_p2_parse_flag("PAOAI_P2_GDN_CONV");    return v; }
static inline bool paoai_p2_gdn_lds(void)     { static const bool v = paoai_p2_parse_flag("PAOAI_P2_GDN_LDS");     return v; }
static inline bool paoai_p2_gdn_outnorm(void) { static const bool v = paoai_p2_parse_flag("PAOAI_P2_GDN_OUTNORM"); return v; }
static inline bool paoai_p2_pack_f32(void)    { static const bool v = paoai_p2_parse_flag("PAOAI_P2_PACK_F32");    return v; }
