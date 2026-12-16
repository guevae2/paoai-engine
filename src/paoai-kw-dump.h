// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT. PaoAI engine (MIT).
// Modified by PaoAI (Mini-spec KW part 2, roadmap § 6l-R.29): paoai_kw_wipe_wait (W-A, switch PAOAI_KW_WIPE_WAIT). PaoAI engine (MIT).
// PaoAI (Mini-spec KW, roadmap § 6l-R.28): the switch PAOAI_KW_TAG (read once), the tag scope llama puts around its decodes,
// synchronizes and cache wipes (the race checker's tags; nothing happens while the switch is unset or the checker is off), and the
// dump the 2-slot tail check (llama-memory-hybrid-idx.cpp) prints before it aborts. The dump is built from plain structs, so a CPU
// test (test_kw_dump) can feed it made-up cells.
#pragma once

#include "ggml-backend.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

// 0 = off (unset or any value atoi reads as 0), 1 = tags + context and label lines, 2 = also the decode and memory-call lines
inline int paoai_kw_level() {
    static const int level = []() {
        const char * env = getenv("PAOAI_KW_TAG");
        return env ? atoi(env) : 0;
    }();
    return level;
}

// sets this thread's tag for the race checker while in scope, then puts the previous one back
struct paoai_kw_tag_scope {
    const char * prev = nullptr;
    bool         on   = false;

    explicit paoai_kw_tag_scope(const char * tag) {
        if (paoai_kw_level() >= 1) {
            on   = true;
            prev = ggml_backend_san_tag(tag);
        }
    }
    ~paoai_kw_tag_scope() {
        if (on) {
            ggml_backend_san_tag(prev);
        }
    }
    paoai_kw_tag_scope(const paoai_kw_tag_scope &) = delete;
    paoai_kw_tag_scope & operator=(const paoai_kw_tag_scope &) = delete;
};

// ---- W-A (Mini-spec KW part 2, roadmap § 6l-R.29, FR-KWF-3): PAOAI_KW_WIPE_WAIT=1 (read once; unset or 0 = off) makes a cache wait
// once for every job on each device that holds one of its buffers, before it fills cache memory with zero (the backend's
// "paoai_device_sync", which also tells the race checker; a device without it, e.g. a CPU cache, is skipped)
inline bool paoai_kw_wipe_wait_on() {
    static const bool on = []() {
        const char * env = getenv("PAOAI_KW_WIPE_WAIT");
        return env != nullptr && atoi(env) != 0;
    }();
    return on;
}

// bufs: a cache's (context, buffer) pairs (llama_kv_cache / llama_memory_recurrent ctxs_bufs, llama_memory_hybrid_idx qsa_buffers)
template <typename Bufs>
inline void paoai_kw_wipe_wait(const Bufs & bufs) {
    if (!paoai_kw_wipe_wait_on()) {
        return;
    }
    ggml_backend_dev_t done[8];
    int                n_done = 0;
    for (const auto & entry : bufs) {
        ggml_backend_buffer_t buf = entry.second.get();
        ggml_backend_dev_t    dev = buf ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf)) : nullptr;
        if (dev == nullptr || std::find(done, done + n_done, dev) != done + n_done) {
            continue;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        void *             fn  = reg ? ggml_backend_reg_get_proc_address(reg, "paoai_device_sync") : nullptr;
        if (fn) {
            ((void (*)(ggml_backend_dev_t)) fn)(dev);
        }
        if (n_done < 8) {
            done[n_done++] = dev;
        }
    }
}

// ---- the dump (FR-KW-7)

struct paoai_kw_cell {
    int32_t              slot = -1; // the member's slot in its group (-1 for a group's first cell)
    int32_t              cell = -1;
    int32_t              pos  = -1;
    std::vector<int32_t> seqs; // the cell's sequences, ascending
};

struct paoai_kw_group {
    paoai_kw_cell              first;   // the group's first cell (its sequence set is the group's key)
    std::vector<paoai_kw_cell> members; // its member cells in slot order; empty slots left out
};

struct paoai_kw_dump_info {
    int64_t                     stream        = -1; // the stream's index in the ubatch
    int64_t                     n_stream      = 0;  // streams in the ubatch
    int                         n_seq_present = 0;  // sequences that hold a cell in this stream's cells (all of them, not capped)
    int                         one_seq       = -1; // the grouping's own flag: 1 = cells grouped by block only (one sequence seen)
    int                         ranked        = -1; // the grouping's own flag: 1 = slots come from ranks, not positions
    int32_t                     stream_seq    = -1; // the sequence that picked this stream's cells (its first token's)
    int32_t                     seq           = -1; // the token's sequence
    int64_t                     pos           = -1; // the token's position
    int64_t                     r             = 0;  // block size
    int64_t                     block         = -1; // the tail block
    int64_t                     slot          = -1; // the tail slot
    int32_t                     have          = -1; // the cell already in the slot
    int32_t                     cell_new      = -1; // the cell the check refused
    std::vector<paoai_kw_group> groups;             // every group of the tail block whose first cell holds seq
};

inline std::string paoai_kw_seqs_text(const std::vector<int32_t> & seqs) {
    if (seqs.empty()) {
        return "-";
    }
    std::string out;
    for (size_t i = 0; i < seqs.size(); ++i) {
        out += (i ? "," : "") + std::to_string(seqs[i]);
    }
    return out;
}

inline std::string paoai_kw_dump_text(const paoai_kw_dump_info & d) {
    // the spec's fields first (§ 6l-R.28 KW-spec 5), then one_seq, ranked and stream_seq (the grouping's own inputs)
    char head[360];
    snprintf(head, sizeof(head),
             "paoai_kw_dump: stream=%lld n_stream=%lld n_seq_present=%d seq=%d pos=%lld r=%lld block=%lld slot=%lld have=%d new=%d"
             " one_seq=%d ranked=%d stream_seq=%d\n",
             (long long) d.stream, (long long) d.n_stream, d.n_seq_present, d.seq, (long long) d.pos, (long long) d.r,
             (long long) d.block, (long long) d.slot, d.have, d.cell_new, d.one_seq, d.ranked, d.stream_seq);
    std::string out = head;
    for (const paoai_kw_group & g : d.groups) {
        // each member as <slot>:<cell>@<pos>[<seqs>] (the slot is where the tail check reads it)
        out += "paoai_kw_dump: group first=" + std::to_string(g.first.cell) + " seqs=" + paoai_kw_seqs_text(g.first.seqs) + " members=";
        for (size_t i = 0; i < g.members.size(); ++i) {
            const paoai_kw_cell & m = g.members[i];
            out += (i ? "," : "") + std::to_string(m.slot) + ":" + std::to_string(m.cell) + "@" + std::to_string(m.pos) + "[" +
                   paoai_kw_seqs_text(m.seqs) + "]";
        }
        if (g.members.empty()) {
            out += "-";
        }
        out += "\n";
    }
    return out;
}

// the tail check's own condition, inverted: true when the slot already holds another cell (the check is about to abort)
inline bool paoai_kw_tail_refused(int32_t have, int32_t cell) {
    return !(have < 0 || have == cell);
}

// gathers the dump from the tail check's state. Cells is anything with seq_pos_min(seq), seq_has(cell, seq) and pos_get(cell)
// (llama_kv_cells in the engine, made-up cells in test_kw_dump); the group arrays are set_input_qsa_scan's own (grp_head[block] →
// grp_next chain, grp_first[g], group_members[g*r + k] = the cell at slot k of group g or -1)
template <typename Cells>
paoai_kw_dump_info paoai_kw_dump_collect(const Cells & cells, int64_t stream, int64_t n_stream, int32_t stream_seq, bool one_seq,
                                         bool ranked, int32_t seq, int64_t pos, int64_t r, int64_t block, int64_t slot, int32_t have,
                                         int32_t cell_new, const std::vector<int32_t> & grp_head, const std::vector<int32_t> & grp_next,
                                         const std::vector<int32_t> & grp_first, const std::vector<int32_t> & group_members,
                                         int max_seq) {
    paoai_kw_dump_info d;
    d.stream     = stream;
    d.n_stream   = n_stream;
    d.stream_seq = stream_seq;
    d.one_seq    = one_seq ? 1 : 0;
    d.ranked     = ranked  ? 1 : 0;
    for (int sq = 0; sq < max_seq; ++sq) {
        if (cells.seq_pos_min(sq) >= 0) {
            d.n_seq_present++;
        }
    }
    d.seq      = seq;
    d.pos      = pos;
    d.r        = r;
    d.block    = block;
    d.slot     = slot;
    d.have     = have;
    d.cell_new = cell_new;
    auto one = [&cells, max_seq](int32_t c, int32_t k_slot) {
        paoai_kw_cell k;
        k.slot = k_slot;
        k.cell = c;
        k.pos  = cells.pos_get((uint32_t) c);
        for (int sq = 0; sq < max_seq; ++sq) {
            if (cells.seq_has((uint32_t) c, sq)) {
                k.seqs.push_back(sq);
            }
        }
        return k;
    };
    for (int32_t g = grp_head[block]; g >= 0; g = grp_next[g]) {
        if (!cells.seq_has((uint32_t) grp_first[g], seq)) {
            continue;
        }
        paoai_kw_group grp;
        grp.first = one(grp_first[g], -1);
        for (int64_t k = 0; k < r; ++k) {
            const int32_t c = group_members[g*r + k];
            if (c >= 0) {
                grp.members.push_back(one(c, (int32_t) k));
            }
        }
        d.groups.push_back(grp);
    }
    return d;
}
