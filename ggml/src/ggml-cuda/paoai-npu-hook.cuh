// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// E2 part D, the engine side of the hook (spec-e2.md r1 section 3 D). Own code. Included by mmb.cu and ggml-cuda.cu
// after common.cuh. Built with -DGGML_PAO_NPU (CMake option GGML_PAO_NPU=ON); without it both functions are empty
// inlines and the engine is today's engine.
//   mmb.cu, ggml_cuda_mul_mat_mmb_rf4, right after `xh = mmb_f16_activation(...)` and before paoai_le_take and every
//   launch:   if (pao_npu_take(ctx, src0, xh, T, K, M, dst)) return;
//   ggml-cuda.cu, ~ggml_backend_cuda_context, after its lock wait and before any stream is synced or destroyed:
//   pao_npu_end(this);
// With PAOAI_NPU unset (or anything but exactly "1") pao_npu_take is one read of a static int and returns false.
#pragma once
#ifdef GGML_PAO_NPU
#include "paoai-npu.h"   // same folder: $ENG/ggml/src/ggml-cuda/ (spec-e2.md r1 section 3 C)

static inline bool pao_npu_take(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const uint16_t * xh,
                                int T, int K, int M, ggml_tensor * dst, unsigned long long xgen = 0) {
    if (!pao_npu_enabled()) {
        return false;
    }
    const PaoNpuCall c = { src0->name, (int) src0->type, src0->data, K, M, T, xh, (float *) dst->data,
                           (void *) ctx.stream(), (const void *) &ctx, xgen, (const void *) dst, nullptr, 0 };
    return pao_npu_take_core(&c) != 0;
}

static inline bool pao_npu_take_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const float * xf32,
                                    int T, int K, int M, ggml_tensor * dst, unsigned long long xgen = 0) {
    if (!pao_npu_enabled()) {
        return false;
    }
    const PaoNpuCall c = { src0->name, (int) src0->type, src0->data, K, M, T, nullptr, (float *) dst->data,
                           (void *) ctx.stream(), (const void *) &ctx, xgen, (const void *) dst, xf32, 1 };
    return pao_npu_take_core(&c) != 0;
}

static inline void pao_npu_end(const ggml_backend_cuda_context * ctx) {
    if (pao_npu_enabled()) {
        pao_npu_end_core((const void *) ctx);
    }
}

// E3 part C: ggml-cuda.cu graph node loop, right before ggml_cuda_try_fuse(cgraph, i):
//   pao_npu_before(cgraph->nodes, cgraph->n_nodes, i);
// and right after the loop:   pao_npu_drain();
// Async mode only (pao_npu_pending() is 0 otherwise, so this is two static reads per node). The ranges are node i and
// the next pao_npu_win() nodes (PAOAI_NPU_WIN, default PAO_NPU_WIN_DEFAULT 4, at most PAO_NPU_FUSE_WINDOW 16; pao_npu_after_fuse checks a longer span): each node's own data, every src and every
// src's view_src. A pending dst overlapping any range is waited for and unpacked on the stream before the node runs.
#define PAO_NPU_FUSE_WINDOW 16   // the most nodes ahead the before-node check may cover

// E3 live1 (H6, 2026-11-27): the look-ahead is PAOAI_NPU_WIN nodes (0..16; unset = PAO_NPU_WIN_DEFAULT 4: live1 W4 831.87 vs W16 ~782 t/s, logits sha-equal). A shorter
// look-ahead only changes WHEN the host waits (every byte a kernel reads is the same once its jobs are unpacked). The
// one risk: a fused span longer than the look-ahead reading a pending dst. pao_npu_after_fuse checks exactly that, node
// by node beyond the look-ahead, and aborts if it ever happens (loud, never a silent wrong result).
// Phase 7 P7-L1 (spec-phase7-gpu-npu-overlap.md r1): PAOAI_NPU_WIN_EXACT=1 forces pre-node lookahead to 0
// so non-dependent GPU ops never stall ahead of consumers; multi-node matchers guard their spans with pao_npu_wait_span().
static inline int pao_npu_win_exact(void) {
    static const int v = [] {
        const char * e = getenv("PAOAI_NPU_WIN_EXACT");
        if (!e || !e[0] || (e[0] == '0' && !e[1])) return 0;
        if (e[0] == '1' && !e[1]) {
            const char * w = getenv("PAOAI_NPU_WIN");
            if (w && w[0] && !(w[0] == '0' && !w[1])) {
                GGML_ABORT("PaoAI P7-L1: PAOAI_NPU_WIN_EXACT=1 conflicts with PAOAI_NPU_WIN=%s", w);
            }
            fprintf(stderr, "PAOAI_NPU_WIN_EXACT=1: exact-consumer lookahead (win=0 + matcher wait_span)\n");
            fflush(stderr);
            return 1;
        }
        GGML_ABORT("PaoAI P7-L1: PAOAI_NPU_WIN_EXACT=%s is not 0 or 1", e);
    }();
    return v;
}

static inline int pao_npu_win(void) {
    if (pao_npu_win_exact()) {
        return 0;
    }
    static int w = -1;
    if (w < 0) {
        const char * e = getenv("PAOAI_NPU_WIN");
        int v = (e && *e) ? atoi(e) : PAO_NPU_WIN_DEFAULT;
        w = v < 0 ? 0 : (v > PAO_NPU_FUSE_WINDOW ? PAO_NPU_FUSE_WINDOW : v);
    }
    return w;
}

// byte ranges of nodes k0..k1: each node's own data, every src and every src's view_src
static inline int pao_npu_ranges(ggml_tensor * const * nodes, int n_nodes, int k0, int k1, const void ** p, size_t * b) {
    int n = 0;
    for (int k = k0; k < n_nodes && k <= k1; ++k) {
        const ggml_tensor * t = nodes[k];
        p[n] = t->data; b[n] = ggml_nbytes(t); ++n;
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * s = t->src[j];
            if (!s) {
                continue;
            }
            p[n] = s->data; b[n] = ggml_nbytes(s); ++n;
            if (s->view_src) {
                p[n] = s->view_src->data; b[n] = ggml_nbytes(s->view_src); ++n;
            }
        }
    }
    return n;
}

// PaoAI (PH1, spec-ph1.md r1 C1 / C5): the rules for live deferred entries (site = the node whose launch reads C, reader =
// the one node that reads the dst). Before node i: a reader already behind i was skipped inside some fused launch that did
// not read C = abort (loud, never a silent wrong result); a site behind i whose launch did not take the entry = enqueue
// today's unpack now, before the reader runs.
static inline void pao_npu_defer_before(int i) {
    if (!pao_npu_defer_mode()) {
        return;
    }
    const void * d[16]; int cls[16], site[16], reader[16];
    const int n = pao_npu_defer_live(d, cls, site, reader, 16);
    for (int k = 0; k < n; ++k) {
        if (i > reader[k]) {
            GGML_ABORT("PaoAI NPU: deferred dst %p (class %d, site %d, reader %d) still live at node %d", d[k], cls[k], site[k], reader[k], i);
        }
        if (site[k] < i) {
            pao_npu_defer_materialize(d[k]);
        }
    }
}

// right after ggml_cuda_try_fuse at node i: 0 = node i computes alone next (a qkv entry is taken or materialized inside
// ggml_cuda_op_concat; any other class is materialized here); a fused launch that covered a live entry's reader = abort.
static inline void pao_npu_defer_after(int i, int nodes_to_skip) {
    if (!pao_npu_defer_mode()) {
        return;
    }
    const void * d[16]; int cls[16], site[16], reader[16];
    const int n = pao_npu_defer_live(d, cls, site, reader, 16);
    for (int k = 0; k < n; ++k) {
        if (nodes_to_skip == 0) {
            if (reader[k] == i && cls[k] != 1) {
                pao_npu_defer_materialize(d[k]);
            }
            continue;
        }
        const int end = nodes_to_skip > 0 ? i + nodes_to_skip : i;
        if (reader[k] >= i && reader[k] <= end) {
            GGML_ABORT("PaoAI NPU: fused launch at node %d (%d nodes) covered deferred reader %d (class %d) without reading C", i, nodes_to_skip, reader[k], cls[k]);
        }
    }
}

static inline void pao_npu_before(ggml_tensor * const * nodes, int n_nodes, int i) {
    if (!pao_npu_enabled() || pao_npu_pending() == 0) {
        return;
    }
    pao_npu_defer_before(i);   // PH1 (no-op while PAOAI_NPU_DEFER is off)
    enum { MAXR = (PAO_NPU_FUSE_WINDOW + 1) * (1 + 2 * GGML_MAX_SRC) };
    const void * p[MAXR];
    size_t b[MAXR];
    const int n = pao_npu_ranges(nodes, n_nodes, i, i + pao_npu_win(), p, b);
    pao_npu_before_core(p, b, n);
}

// E3H-02 (e3-s6): a fusion that runs an NPU-taking MUL_MAT through ggml_cuda_compute_forward INSIDE ggml_cuda_try_fuse (the norm-gated
// match with a gate MUL_MAT, ggml-cuda.cu norm-gated branch) creates its job after pao_npu_before(i) and reads the output in the same call.
// Wait for every pending job that overlaps nodes k0..k1 before that kernel (same ranges as pao_npu_before).
static inline void pao_npu_wait_span(ggml_tensor * const * nodes, int n_nodes, int k0, int k1) {
    if (!pao_npu_enabled() || pao_npu_pending() == 0 || k1 < k0) {
        return;
    }
    enum { MAXR = (PAO_NPU_FUSE_WINDOW + 1) * (1 + 2 * GGML_MAX_SRC) };
    const void * p[MAXR];
    size_t b[MAXR];
    for (int ks = k0; ks <= k1 && pao_npu_pending() != 0; ks += PAO_NPU_FUSE_WINDOW + 1) {
        const int ke = k1 < ks + PAO_NPU_FUSE_WINDOW ? k1 : ks + PAO_NPU_FUSE_WINDOW;
        const int n = pao_npu_ranges(nodes, n_nodes, ks, ke, p, b);
        pao_npu_before_core(p, b, n);
    }
}

static inline void pao_npu_wait_fuse_span(ggml_tensor * const * nodes, int n_nodes, int k0, int k1) {
    if (!pao_npu_win_exact() || k1 < k0 || !pao_npu_enabled() || pao_npu_pending() == 0) {
        return;
    }
    for (int ks = k0; ks <= k1; ks += PAO_NPU_FUSE_WINDOW + 1) {
        const int ke = k1 < ks + PAO_NPU_FUSE_WINDOW ? k1 : ks + PAO_NPU_FUSE_WINDOW;
        pao_npu_wait_span(nodes, n_nodes, ks, ke);
    }
}

static inline void pao_npu_drain(void) {
    if (pao_npu_enabled() && pao_npu_pending() != 0) {
        pao_npu_drain_core();
    }
}

// right after ggml_cuda_try_fuse(cgraph, i): nodes_to_skip nodes after i ran in the same launch
static inline void pao_npu_after_fuse(ggml_tensor * const * nodes, int n_nodes, int i, int nodes_to_skip) {
    if (!pao_npu_enabled()) {
        return;
    }
    pao_npu_span_note(nodes_to_skip);
    pao_npu_defer_after(i, nodes_to_skip);   // PH1 (no-op while PAOAI_NPU_DEFER is off)
    const int w = pao_npu_win();
    if (nodes_to_skip <= w || pao_npu_pending() == 0) {
        return;
    }
    if (nodes_to_skip > PAO_NPU_FUSE_WINDOW && !pao_npu_win_exact()) {
        GGML_ABORT("PaoAI NPU: a fused span of %d nodes is longer than PAO_NPU_FUSE_WINDOW %d with NPU jobs pending", nodes_to_skip + 1, PAO_NPU_FUSE_WINDOW);
    }
    enum { MAXR = (PAO_NPU_FUSE_WINDOW + 1) * (1 + 2 * GGML_MAX_SRC) };
    const void * p[MAXR];
    size_t b[MAXR];
    for (int ks = i + w + 1; ks <= i + nodes_to_skip; ks += PAO_NPU_FUSE_WINDOW + 1) {
        const int ke = (i + nodes_to_skip) < (ks + PAO_NPU_FUSE_WINDOW) ? (i + nodes_to_skip) : (ks + PAO_NPU_FUSE_WINDOW);
        const int n = pao_npu_ranges(nodes, n_nodes, ks, ke, p, b);
        if (pao_npu_hits_core(p, b, n) != 0) {
            GGML_ABORT("PaoAI NPU: fused span of %d nodes at node %d (%s) read a pending NPU dst beyond PAOAI_NPU_WIN %d", nodes_to_skip + 1, i, nodes[i]->name, w);
        }
    }
}
#else
#define PAO_NPU_UNIFIED_MIN_T 128
#define PAO_NPU_FUSE_WINDOW 16
static inline int pao_npu_defer_mode(void) { return 0; }
static inline bool paoai_npu_skip_split_drain(void) { return false; }
static inline int pao_npu_unified_min_t(void) { return PAO_NPU_UNIFIED_MIN_T; }
static inline int pao_npu_enabled(void) { return 0; }
static inline int pao_npu_unified_mode(void) { return 0; }
static inline int pao_npu_will_take_kind(const char *) { return 0; }
static inline int pao_npu_pack_f32_supported(void) { return 0; }
static inline bool pao_npu_take(ggml_backend_cuda_context &, const ggml_tensor *, const uint16_t *, int, int, int,
                                ggml_tensor *, unsigned long long = 0) {
    return false;
}
static inline bool pao_npu_take_f32(ggml_backend_cuda_context &, const ggml_tensor *, const float *, int, int, int,
                                    ggml_tensor *, unsigned long long = 0) {
    return false;
}
static inline int pao_npu_win_exact(void) { return 0; }
static inline void pao_npu_end(const ggml_backend_cuda_context *) {}
static inline void pao_npu_before(ggml_tensor * const *, int, int) {}
static inline void pao_npu_drain(void) {}
static inline void pao_npu_after_fuse(ggml_tensor * const *, int, int, int) {}
static inline void pao_npu_wait_span(ggml_tensor * const *, int, int, int) {}
static inline void pao_npu_wait_fuse_span(ggml_tensor * const *, int, int, int) {}
#endif
