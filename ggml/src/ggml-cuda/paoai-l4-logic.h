// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// PaoAI (Mini-spec L4, roadmap § 6l-R.25): the decisions of L4-Q and L4-C, plain C++ over ggml_cgraph with no GPU call, so the CPU
// test (research/fn-runtime-6lr/l/test_l4_logic.cpp) builds this header with g++ against ggml's CPU library. paoai-l4.cu holds the
// GPU side: the switches, the evaluation hooks, the kept 8-bit buffer, the merged copy kernel, the byte checks and the log lines.
//
// L4-Q (PAOAI_L4_Q=1): one remembered input per context. A matrix job reads the 8-bit form that a job earlier in the same graph
//   evaluation made, instead of making it again, when its input has the same key (address, row length, row count, row step; F32 rows
//   evenly spaced) and no node that ran since that fill wrote into those bytes. The write check follows the order the jobs run in:
//   see paoai_l4_q_decide.
// L4-C (PAOAI_L4_C=1): 2 to 8 copy nodes that save windows of one concat's output into one cache tensor (build_conv_state_at's
//   conv-state saves, qwen4exp.cpp) run as one copy job that writes the same bytes.
#pragma once

#include "ggml.h"
#include "ggml-impl.h"   // struct ggml_cgraph (nodes, n_nodes)

#include <cstddef>
#include <cstdint>
#include <unordered_map>

#define PAOAI_L4_LOOKAHEAD 64   // the matrix node of a job sits at most this many nodes after the job's first node
#define PAOAI_L4_MAX_RUN   8    // copies merged into one job at most

// ---- L4-Q -----------------------------------------------------------------------------------------------------------------------

struct paoai_l4_key {
    uintptr_t addr     = 0;   // first byte
    int64_t   row_len  = 0;   // values per row
    int64_t   nrows    = 0;   // rows
    int64_t   row_step = 0;   // bytes from one row to the next (row_len · 4 for a single row)
};

inline bool paoai_l4_key_equal(const paoai_l4_key & a, const paoai_l4_key & b) {
    return a.addr == b.addr && a.row_len == b.row_len && a.nrows == b.nrows && a.row_step == b.row_step;
}

// one past the last byte the rows cover
inline uintptr_t paoai_l4_key_end(const paoai_l4_key & k) {
    return k.addr + (uintptr_t) ((k.nrows - 1) * k.row_step + k.row_len * (int64_t) sizeof(float));
}

// the key of an F32 input whose rows are evenly spaced: row (i1, i2, i3) starts at (i1 + ne1 · (i2 + ne2 · i3)) · row_step, the
// order the quantize writes its 8-bit rows in (quantize.cu: i_cont), so two shapes over the same rows give the same 8-bit bytes
inline bool paoai_l4_key_of(const ggml_tensor * t, paoai_l4_key & k) {
    if (t == nullptr || t->data == nullptr || t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || t->ne[0] <= 0) {
        return false;
    }
    const int64_t ne1 = t->ne[1], ne2 = t->ne[2], ne3 = t->ne[3];
    const int64_t nrows = ne1 * ne2 * ne3;
    if (nrows <= 0) {
        return false;
    }
    const int64_t row_bytes = t->ne[0] * (int64_t) sizeof(float);
    const int64_t step = nrows == 1 ? row_bytes : ne1 > 1 ? (int64_t) t->nb[1] : ne2 > 1 ? (int64_t) t->nb[2] : (int64_t) t->nb[3];
    if ((ne1 > 1 && (int64_t) t->nb[1] != step) || (ne2 > 1 && (int64_t) t->nb[2] != ne1 * step) ||
        (ne3 > 1 && (int64_t) t->nb[3] != ne1 * ne2 * step) || step < row_bytes) {
        return false;
    }
    k.addr     = (uintptr_t) t->data;
    k.row_len  = t->ne[0];
    k.nrows    = nrows;
    k.row_step = step;
    return true;
}

// a node that writes nothing when the graph runs (the engine's own test, ggml_cuda_is_view_or_noop in ggml-cuda.cu)
inline bool paoai_l4_is_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_VIEW ||
           t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

inline bool paoai_l4_span_overlaps(const ggml_tensor * t, uintptr_t lo, uintptr_t hi) {
    if (t == nullptr || t->data == nullptr) {
        return false;
    }
    const uintptr_t a = (uintptr_t) t->data;
    return a < hi && lo < a + ggml_nbytes(t);
}

// does node t, when it runs, write into [lo, hi)? Its own bytes [data, data + ggml_nbytes); a custom node also every source's;
// a no-op node nothing
inline bool paoai_l4_writes_into(const ggml_tensor * t, uintptr_t lo, uintptr_t hi) {
    if (paoai_l4_is_noop(t)) {
        return false;
    }
    if (paoai_l4_span_overlaps(t, lo, hi)) {
        return true;
    }
    if (t->op == GGML_OP_CUSTOM || t->op == GGML_OP_MAP_CUSTOM1 || t->op == GGML_OP_MAP_CUSTOM2 || t->op == GGML_OP_MAP_CUSTOM3) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (paoai_l4_span_overlaps(t->src[s], lo, hi)) {
                return true;
            }
        }
    }
    return false;
}

// what the jobs of one evaluation did; a captured graph keeps its own and adds them at every launch (a replay runs no host code)
struct paoai_l4_counts {
    int64_t q_taken  = 0;   // quantize jobs not run: the matrix job read the kept 8-bit form
    int64_t c_runs   = 0;   // merged copy jobs
    int64_t c_copies = 0;   // copy nodes those jobs covered
    int64_t checks   = 0;   // byte checks (PAOAI_L4_VERIFY=1): one per skip and one per merged job
};

inline void paoai_l4_counts_add(paoai_l4_counts & a, const paoai_l4_counts & b) {
    a.q_taken += b.q_taken; a.c_runs += b.c_runs; a.c_copies += b.c_copies; a.checks += b.checks;
}

// per context; cgraph is set only while a graph is evaluated (captured or run directly)
struct paoai_l4_state {
    const ggml_cgraph * cgraph = nullptr;
    const std::unordered_map<const ggml_tensor *, int> * pre = nullptr; // nodes an earlier kernel wrote ahead of their place
    bool q_on = false;            // L4-Q in this evaluation
    bool c_on = false;            // L4-C in this evaluation
    int  job  = 0;                // the first node of the job being run (set by the node loop)
    int  scan = 0;                // the nodes before this one are checked
    bool         valid = false;   // the remembered input
    paoai_l4_key key;
    uintptr_t    lo = 0, hi = 0;  // its bytes
    void * buf      = nullptr;    // the kept 8-bit buffer (pool memory, handed back when the evaluation ends)
    size_t buf_size = 0;          // its size as the pool gave it
    paoai_l4_counts n;            // this evaluation
    int64_t ns = 0;               // host time of the L4 decisions in this evaluation
};

// the write check over the nodes [scan, upto): all of them have run
inline void paoai_l4_walk(paoai_l4_state & s, int upto) {
    for (; s.scan < upto; ++s.scan) {
        const ggml_tensor * t = s.cgraph->nodes[s.scan];
        if (s.valid && (t->flags & GGML_TENSOR_FLAG_COMPUTE) && paoai_l4_writes_into(t, s.lo, s.hi)) {
            s.valid = false;
        }
    }
}

enum paoai_l4_q_act {
    PAOAI_L4_Q_TODAY = 0,   // quantize into a pool temp, as without L4
    PAOAI_L4_Q_FILL  = 1,   // quantize into the kept buffer, then remember this input
    PAOAI_L4_Q_SKIP  = 2,   // no quantize: the matrix job reads the kept buffer
};

// At the quantize of src1 for the job that computes dst (mmvq.cu). in_own_buffer: src1's bytes lie inside its own backend buffer
// (graph memory, which only graph nodes write during an evaluation; a pool copy is never remembered). k gets src1's key.
inline paoai_l4_q_act paoai_l4_q_decide(paoai_l4_state & s, const ggml_tensor * src1, const ggml_tensor * dst, bool in_own_buffer,
        paoai_l4_key & k) {
    if (!s.q_on || s.cgraph == nullptr) {
        return PAOAI_L4_Q_TODAY;
    }
    // 1. every node before the job's first node has run
    paoai_l4_walk(s, s.job);
    // 2. nodes an earlier kernel wrote ahead of their place in the graph
    if (s.valid && s.pre != nullptr) {
        for (const auto & e : *s.pre) {
            if (paoai_l4_writes_into(e.first, s.lo, s.hi)) {
                s.valid = false;
                break;
            }
        }
    }
    // 3. the matrix node's place in its job; the job's nodes before it may run before the quantize, so they count as writes now
    //    (the walk stays at the job's first node: the next quantize checks them again, against the input remembered then)
    int m = -1;
    for (int j = s.job; j < s.cgraph->n_nodes && j < s.job + PAOAI_L4_LOOKAHEAD; ++j) {
        if (s.cgraph->nodes[j] == dst) {
            m = j;
            break;
        }
    }
    if (m < 0) {
        return PAOAI_L4_Q_TODAY;
    }
    for (int j = s.job; s.valid && j < m; ++j) {
        const ggml_tensor * t = s.cgraph->nodes[j];
        if ((t->flags & GGML_TENSOR_FLAG_COMPUTE) && paoai_l4_writes_into(t, s.lo, s.hi)) {
            s.valid = false;
        }
    }
    if (!in_own_buffer || !paoai_l4_key_of(src1, k)) {
        return PAOAI_L4_Q_TODAY;
    }
    return s.valid && paoai_l4_key_equal(s.key, k) ? PAOAI_L4_Q_SKIP : PAOAI_L4_Q_FILL;
}

// after a fill: the kept buffer now holds k's 8-bit form
inline void paoai_l4_q_remember(paoai_l4_state & s, const paoai_l4_key & k) {
    s.key   = k;
    s.lo    = k.addr;
    s.hi    = paoai_l4_key_end(k);
    s.valid = true;
}

// ---- L4-C -----------------------------------------------------------------------------------------------------------------------

struct paoai_l4_copy_run {
    int k    = 0;                               // copy nodes in the run (a merge needs 2 or more)
    int last = -1;                              // index of the run's last copy node
    int node[PAOAI_L4_MAX_RUN] = {};            // the copy nodes
    const char * src[PAOAI_L4_MAX_RUN] = {};    // each window's first source byte
    char *       dst[PAOAI_L4_MAX_RUN] = {};    // each destination's first byte
    int64_t ne[4] = {};                         // the windows' shape
    int64_t nb[4] = {};                         // their strides in bytes
    int64_t n = 0;                              // values per window
};

inline bool paoai_l4_bytes_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const uintptr_t a0 = (uintptr_t) a->data, b0 = (uintptr_t) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// The run of copy nodes from node i (FR-L4-5): each copies a view of one F32 tensor that a GGML_OP_CONCAT node made (one shape, one
// set of strides) into a contiguous view of one F32 tensor (one shape); only no-op nodes sit between them; the destinations overlap
// neither each other nor the concat's output; no node of the run is an output; every copy is a node to compute. Returns r.k.
inline int paoai_l4_copy_match(const ggml_cgraph * g, int i, paoai_l4_copy_run & r) {
    r.k = 0;
    r.last = -1;
    const ggml_tensor * first = g->nodes[i];
    if (first->op != GGML_OP_CPY || first->src[0] == nullptr || first->src[1] == nullptr) {
        return 0;
    }
    const ggml_tensor * cat  = first->src[0]->view_src;
    const ggml_tensor * root = first->src[1]->view_src != nullptr ? first->src[1]->view_src : first->src[1];
    if (cat == nullptr || cat->data == nullptr || cat->type != GGML_TYPE_F32 || root->type != GGML_TYPE_F32) {
        return 0;
    }
    if (cat->op != GGML_OP_CONCAT) {
        return 0;
    }
    for (int d = 0; d < 4; ++d) {
        r.ne[d] = first->src[0]->ne[d];
        r.nb[d] = (int64_t) first->src[0]->nb[d];
    }
    r.n = ggml_nelements(first->src[0]);
    for (int j = i; j < g->n_nodes && r.k < PAOAI_L4_MAX_RUN; ++j) {
        const ggml_tensor * t = g->nodes[j];
        if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            break;
        }
        if (j > i && paoai_l4_is_noop(t)) {
            continue;                              // a view between the saves
        }
        const ggml_tensor * s = t->src[0];
        const ggml_tensor * d = t->src[1];
        if (t->op != GGML_OP_CPY || t->type != GGML_TYPE_F32 || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || s == nullptr ||
            d == nullptr || s->type != GGML_TYPE_F32 || d->type != GGML_TYPE_F32 || s->data == nullptr || d->data == nullptr) {
            break;
        }
        if (s->view_src != cat) {
            break;                                 // another source tensor
        }
        bool same = ggml_nelements(s) == r.n && ggml_nelements(d) == r.n && ggml_is_contiguous(d) &&
            (d->view_src != nullptr ? d->view_src : d) == root;
        for (int a = 0; a < 4 && same; ++a) {
            same = s->ne[a] == r.ne[a] && (int64_t) s->nb[a] == r.nb[a] && d->ne[a] == first->src[1]->ne[a];
        }
        if (!same) {
            break;
        }
        if (paoai_l4_bytes_overlap(d, cat)) {
            break;                                 // a destination over the concat's output
        }
        bool clash = false;
        for (int w = 0; w < r.k && !clash; ++w) {
            clash = paoai_l4_bytes_overlap(d, g->nodes[r.node[w]]->src[1]);
        }
        if (clash) {
            break;                                 // two destinations overlap
        }
        r.node[r.k] = j;
        r.src[r.k]  = (const char *) s->data;
        r.dst[r.k]  = (char *) d->data;
        r.k++;
        r.last = j;
    }
    if (r.k < 2) {
        r.k = 0;
        r.last = -1;
    }
    return r.k;
}

// ---- the engine side (paoai-l4.cu) ----------------------------------------------------------------------------------------------

struct ggml_backend_cuda_context;

// mmvq.cu, at the quantize: the 8-bit form for the matrix job to read, or nullptr = quantize into a pool temp as before
const char * paoai_l4_q_take(ggml_backend_cuda_context & ctx, ggml_type type_src0, const ggml_tensor * src1, const ggml_tensor * dst,
        int64_t ne10_padded);
// ggml_cuda_try_fuse, at a copy node: the index of the merged run's last node, or -1 = no merged job
int paoai_l4_copy_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
// ggml_cuda_graph_evaluate_and_capture: before and after the node walk; captured = the counts of the graph being captured (else nullptr)
void paoai_l4_eval_begin(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph,
        const std::unordered_map<const ggml_tensor *, int> * precomputed, bool more_streams);
void paoai_l4_eval_end(ggml_backend_cuda_context & ctx, paoai_l4_counts * captured);
// at every launch of a captured graph
void paoai_l4_launched(const paoai_l4_counts & counts);
// ggml_backend_cuda_graph_compute: before capture starts, and after the graph ran (the byte checks' result: one wait)
void paoai_l4_compute_begin(ggml_backend_cuda_context & ctx);
void paoai_l4_compute_end(ggml_backend_cuda_context & ctx);
