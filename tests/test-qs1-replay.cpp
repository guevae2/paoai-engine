// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// PaoAI QS1 replay pair program (spec QS2-S4.3 scenarios, QS2-S4.4 unit rows). One mode per process: the mode is
// read by the library from LLAMA_RS_REPLAY (set in the environment by the driver). Writes replay.json (the scenarios)
// and prints the unit rows. Built as test-qs1-replay (the d2 CPU build) and, with -DQS1_PIN_ONLY, into the pristine
// pin build (S8: only the scenario path, no internal access). Internal access (U rows) is compiled out under QS1_PIN_ONLY.
#include "llama.h"
#include "ggml.h"

#ifndef QS1_PIN_ONLY
#include "../src/llama-memory-hybrid.h"
#include "../src/llama-memory-recurrent.h"
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <dlfcn.h>
#include <sys/stat.h>
#include <vector>

// ---------- logs: captured lines (levels all) -------------------------------------------------
static std::vector<std::string> g_info_qs1;      // "QS1 replay" lines
static std::vector<std::string> g_rs_size;       // "RS buffer size" lines
static std::vector<int>         g_reused;        // reused= values, in order (graph timing)
static int                      g_warn_rollback = 0;
static bool                     g_echo          = true;

static void log_cb(enum ggml_log_level level, const char * text, void *) {
    const std::string s(text);
    if (s.find("QS1 replay") != std::string::npos) {
        g_info_qs1.push_back(s);
        if (level == GGML_LOG_LEVEL_WARN && s.find("rollback of") != std::string::npos) {
            g_warn_rollback++;
        }
    }
    if (s.find("RS buffer size") != std::string::npos) {
        g_rs_size.push_back(s);
    }
    const size_t p = s.find("reused=");
    if (p != std::string::npos) {
        g_reused.push_back(atoi(s.c_str() + p + 7));
    }
    if (g_echo) {
        fputs(text, stderr);
    }
}

// ---------- SHA-256 (self-checked at start: "abc") --------------------------------------------
static const uint32_t K256[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};

static inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

static std::string sha256_hex(const uint8_t * msg, size_t len) {
    uint32_t h[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    std::vector<uint8_t> m(msg, msg + len);
    m.push_back(0x80);
    while (m.size() % 64 != 56) {
        m.push_back(0);
    }
    const uint64_t bits = (uint64_t) len * 8;
    for (int i = 7; i >= 0; --i) {
        m.push_back((uint8_t) (bits >> (i * 8)));
    }
    for (size_t off = 0; off < m.size(); off += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t) m[off + 4*i] << 24) | ((uint32_t) m[off + 4*i + 1] << 16) |
                   ((uint32_t) m[off + 4*i + 2] << 8) | (uint32_t) m[off + 4*i + 3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
            const uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + S1 + ch + K256[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + mj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    char out[65];
    for (int i = 0; i < 8; ++i) {
        snprintf(out + 8*i, 9, "%08x", h[i]);
    }
    return std::string(out, 64);
}

static bool sha_selftest() {
    const std::string s = "abc";
    return sha256_hex((const uint8_t *) s.data(), s.size()) ==
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
}

// ---------- decode helpers --------------------------------------------------------------------
struct Row { std::string sha; int argmax; };

static int32_t g_n_vocab = 0;

// decode toks at pos0; logits for every row when all_rows, else for the last row only
static bool decode_rows(llama_context * ctx, const std::vector<llama_token> & toks, llama_pos pos0,
                        std::vector<Row> & rows, bool all_rows, int * rc_out = nullptr) {
    llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        b.token[i]    = toks[i];
        b.pos[i]      = pos0 + (llama_pos) i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i]   = (all_rows || i + 1 == toks.size()) ? 1 : 0;
    }
    b.n_tokens = (int32_t) toks.size();
    const int rc = llama_decode(ctx, b);
    llama_batch_free(b);
    if (rc_out) {
        *rc_out = rc;
    }
    rows.clear();
    if (rc != 0) {
        return false;
    }
    for (size_t i = 0; i < toks.size(); ++i) {
        if (!all_rows && i + 1 != toks.size()) {
            continue;
        }
        const float * lg = llama_get_logits_ith(ctx, (int32_t) i);
        Row r;
        r.sha = sha256_hex((const uint8_t *) lg, sizeof(float) * (size_t) g_n_vocab);
        int best = 0;
        for (int32_t v = 1; v < g_n_vocab; ++v) {
            if (lg[v] > lg[best]) {
                best = v;
            }
        }
        r.argmax = best;
        rows.push_back(r);
    }
    return true;
}

static std::vector<llama_token> gen_tokens(uint64_t seed, size_t n) {
    uint64_t s = seed * 0x9E3779B97F4A7C15ULL + 20261118ULL;
    std::vector<llama_token> t(n);
    for (size_t i = 0; i < n; ++i) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        t[i] = (llama_token) (100 + (uint32_t) (s >> 33) % 5000u);
    }
    return t;
}

static llama_context * make_ctx(llama_model * m) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx      = 4096;
    cp.n_batch    = 512;
    cp.n_ubatch   = 512;
    cp.n_seq_max  = 1;
    cp.n_rs_seq   = 4;
    g_info_qs1.clear();
    g_rs_size.clear();
    return llama_init_from_model(m, cp);
}

static bool replay_active() {
    for (const auto & s : g_info_qs1) {
        if (s.find("QS1 replay: active") != std::string::npos) {
            return true;
        }
    }
    return false;
}

static std::vector<uint8_t> save_blob(llama_context * ctx, llama_state_seq_flags flags) {
    const size_t n = llama_state_seq_get_size_ext(ctx, 0, flags);
    std::vector<uint8_t> b(n);
    const size_t w = llama_state_seq_get_data_ext(ctx, b.data(), n, 0, flags);
    b.resize(w);
    return b;
}

static bool restore_blob(llama_context * ctx, const std::vector<uint8_t> & b, llama_state_seq_flags flags) {
    return llama_state_seq_set_data_ext(ctx, b.data(), b.size(), 0, flags) > 0;
}

// ---------- scenario record -------------------------------------------------------------------
struct Rec {
    std::vector<Row>  steps;
    std::vector<int>  seq_rm;      // 1 accepted, 0 refused
    std::vector<std::string> blobs;
    int warn = 0;                  // WARN "rollback of" lines during this record
    std::vector<int> reused;
    std::vector<Row> ref;
    std::vector<llama_pos> P;       // position markers (for the blob readers)
};

struct Sess {
    llama_context * ctx = nullptr;
    llama_pos P = 0;
};

// one pass: decode n tokens, then roll back j of them (seq_rm), record rows and the rm result
static bool do_pass(Sess & s, const std::vector<llama_token> & toks, int j, Rec & rec) {
    std::vector<Row> rows;
    if (!decode_rows(s.ctx, toks, s.P, rows, true)) {
        return false;
    }
    rec.steps.insert(rec.steps.end(), rows.begin(), rows.end());
    const llama_pos end = s.P + (llama_pos) toks.size();
    if (j > 0) {
        const int w0 = g_warn_rollback;
        const bool ok = llama_memory_seq_rm(llama_get_memory(s.ctx), 0, end - j, -1);
        rec.warn += g_warn_rollback - w0;
        rec.seq_rm.push_back(ok ? 1 : 0);
        s.P = ok ? end - j : end;
    } else {
        s.P = end;
    }
    return true;
}

static bool decode_plain(Sess & s, const std::vector<llama_token> & toks) {
    std::vector<Row> rows;
    if (!decode_rows(s.ctx, toks, s.P, rows, false)) {
        return false;
    }
    s.P += (llama_pos) toks.size();
    return true;
}

// ---------- the scenarios (QS2-S4.3 table) ---------------------------------------------------
static bool scen_S1(llama_model * m, Rec & rec) {
    Sess s{ make_ctx(m) };
    if (!s.ctx) return false;
    if (!decode_plain(s, gen_tokens(1, 40))) return false;
    const int js[6] = {0, 3, 1, 4, 2, 0};
    for (int k = 0; k < 6; ++k) {
        if (!do_pass(s, gen_tokens(100 + k, 5), js[k], rec)) return false;
    }
    llama_free(s.ctx);
    return true;
}

// S2: short passes; j = n is compared with a re-decode (prefix + the 5-token pass) because the control reads an
// unwritten plane there (QS2-S4.3). Each case is its own record in the caller (the map key).
static bool scen_S2(llama_model * m, std::map<std::string, Rec> & cases) {
    for (int n = 1; n <= 4; ++n) {
        for (int jj = 0; jj < 3; ++jj) {
            const int j = jj == 0 ? n : (jj == 1 ? n - 1 : 0);
            char key[16];
            snprintf(key, sizeof key, "n%dj%d", n, j);
            Rec & rec = cases[key];
            Sess s{ make_ctx(m) };
            if (!s.ctx) return false;
            if (!decode_plain(s, gen_tokens(2, 40))) return false;
            if (!do_pass(s, gen_tokens(200 + n * 10 + j, n), j, rec)) return false;
            if (!do_pass(s, gen_tokens(300, 5), 0, rec)) return false;
            llama_free(s.ctx);
            if (j == n) {
                // re-decode from the start: the prefix, then the 5-token pass
                Sess r{ make_ctx(m) };
                if (!r.ctx) return false;
                if (!decode_plain(r, gen_tokens(2, 40))) return false;
                std::vector<Row> rows;
                if (!decode_rows(r.ctx, gen_tokens(300, 5), r.P, rows, true)) return false;
                rec.ref = rows;
                llama_free(r.ctx);
            }
        }
    }
    return true;
}

static bool scen_S3(llama_model * m, Rec & rec) {
    Sess s{ make_ctx(m) };
    if (!s.ctx) return false;
    if (!decode_plain(s, gen_tokens(3, 300))) return false;     // no-keep (300 >= 256)
    if (!do_pass(s, gen_tokens(301, 5), 0, rec)) return false;
    if (!do_pass(s, gen_tokens(302, 5), 0, rec)) return false;
    // 260-token chunk (no-keep), then a rollback of 2 right after it: refused in both modes
    std::vector<Row> rows;
    if (!decode_rows(s.ctx, gen_tokens(303, 260), s.P, rows, false)) return false;
    s.P += 260;
    {
        const int w0 = g_warn_rollback;
        const bool ok = llama_memory_seq_rm(llama_get_memory(s.ctx), 0, s.P - 2, -1);
        rec.warn += g_warn_rollback - w0;
        rec.seq_rm.push_back(ok ? 1 : 0);
        if (ok) s.P -= 2;
    }
    for (int k = 0; k < 3; ++k) {
        if (!do_pass(s, gen_tokens(310 + k, 5), 2, rec)) return false;
    }
    llama_free(s.ctx);
    return true;
}

static bool scen_S4(llama_model * m, Rec & rec) {
    Sess s{ make_ctx(m) };
    if (!s.ctx) return false;
    if (!decode_plain(s, gen_tokens(4, 40))) return false;
    const int chunks[6] = {6, 15, 16, 17, 64, 255};
    for (int c : chunks) {
        if (!decode_plain(s, gen_tokens(400 + c, (size_t) c))) return false;
        if (!do_pass(s, gen_tokens(500 + c, 5), 3, rec)) return false;
    }
    llama_free(s.ctx);
    return true;
}

static std::string blob_dir_global;
static std::string blobs_in_global;

static void write_file_bytes(const std::string & path, const std::vector<uint8_t> & b) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) return;
    fwrite(b.data(), 1, b.size(), f);
    fclose(f);
}

static bool read_file_bytes(const std::string & path, std::vector<uint8_t> & b) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    b.resize((size_t) n);
    const size_t r = fread(b.data(), 1, (size_t) n, f);
    fclose(f);
    return r == (size_t) n;
}

// S5 (per j): pass(5, j), save flags 0 and PARTIAL_ONLY, 3 passes, restore flags 0, the same 3 passes (steps2)
static bool scen_S5(llama_model * m, std::map<std::string, Rec> & cases, const std::string & blobs_out) {
    for (int j = 1; j <= 4; ++j) {
        char key[16];
        snprintf(key, sizeof key, "j%d", j);
        Rec & rec = cases[key];
        Sess s{ make_ctx(m) };
        if (!s.ctx) return false;
        if (!decode_plain(s, gen_tokens(5, 40))) return false;
        if (!do_pass(s, gen_tokens(510 + j, 5), j, rec)) return false;
        const std::vector<uint8_t> b0 = save_blob(s.ctx, 0);
        const std::vector<uint8_t> b1 = save_blob(s.ctx, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        rec.blobs.push_back(sha256_hex(b0.data(), b0.size()));
        rec.blobs.push_back(sha256_hex(b1.data(), b1.size()));
        const llama_pos P_saved = s.P;
        rec.P.push_back(P_saved);
        if (!blobs_out.empty()) {
            write_file_bytes(blobs_out + "/blob_j" + std::to_string(j) + "_f0.bin", b0);
            FILE * mf = fopen((blobs_out + "/meta_j" + std::to_string(j) + ".txt").c_str(), "w");
            if (mf) {
                fprintf(mf, "%d\n", (int) P_saved);
                fclose(mf);
            }
        }
        Rec tmp;
        for (int k = 0; k < 3; ++k) {
            if (!do_pass(s, gen_tokens(520 + j * 10 + k, 5), 0, tmp)) return false;
        }
        rec.ref = tmp.steps;               // steps1: the first run of the 3 passes
        if (!restore_blob(s.ctx, b0, 0)) return false;
        s.P = P_saved;
        Rec tmp2;
        for (int k = 0; k < 3; ++k) {
            if (!do_pass(s, gen_tokens(520 + j * 10 + k, 5), 0, tmp2)) return false;
        }
        // steps2 (replayed after the restore) goes into the record's steps; steps1 stays in ref
        rec.steps = tmp2.steps;
        llama_free(s.ctx);
    }
    return true;
}

// S10: load the blobs of another mode (written by S5 of that mode) and run the same 3 passes
static bool scen_S10(llama_model * m, std::map<std::string, Rec> & cases, const std::string & blobs_in) {
    for (int j = 1; j <= 4; ++j) {
        char key[16];
        snprintf(key, sizeof key, "j%d", j);
        Rec & rec = cases[key];
        std::vector<uint8_t> b0;
        if (!read_file_bytes(blobs_in + "/blob_j" + std::to_string(j) + "_f0.bin", b0)) return false;
        FILE * mf = fopen((blobs_in + "/meta_j" + std::to_string(j) + ".txt").c_str(), "r");
        if (!mf) return false;
        int P_saved = 0;
        if (fscanf(mf, "%d", &P_saved) != 1) { fclose(mf); return false; }
        fclose(mf);
        Sess s{ make_ctx(m) };
        if (!s.ctx) return false;
        if (!restore_blob(s.ctx, b0, 0)) return false;
        s.P = (llama_pos) P_saved;
        for (int k = 0; k < 3; ++k) {
            if (!do_pass(s, gen_tokens(520 + j * 10 + k, 5), 0, rec)) return false;
        }
        llama_free(s.ctx);
    }
    return true;
}

// S6: pass(5), save, seq_rm j=2 (control accepts, replay refuses + WARN by design)
static bool scen_S6(llama_model * m, Rec & rec) {
    Sess s{ make_ctx(m) };
    if (!s.ctx) return false;
    if (!decode_plain(s, gen_tokens(6, 40))) return false;
    if (!do_pass(s, gen_tokens(601, 5), 0, rec)) return false;
    const std::vector<uint8_t> b = save_blob(s.ctx, 0);
    rec.blobs.push_back(sha256_hex(b.data(), b.size()));
    const int w0 = g_warn_rollback;
    const bool ok = llama_memory_seq_rm(llama_get_memory(s.ctx), 0, s.P - 2, -1);
    rec.warn += g_warn_rollback - w0;
    rec.seq_rm.push_back(ok ? 1 : 0);
    llama_free(s.ctx);
    return true;
}

// S7: save, advance, restore, seq_rm j=1 (control accepts; replay refuses + WARN, unreachable in the server)
static bool scen_S7(llama_model * m, Rec & rec) {
    Sess s{ make_ctx(m) };
    if (!s.ctx) return false;
    if (!decode_plain(s, gen_tokens(7, 40))) return false;
    if (!do_pass(s, gen_tokens(701, 5), 0, rec)) return false;
    const std::vector<uint8_t> b = save_blob(s.ctx, 0);
    rec.blobs.push_back(sha256_hex(b.data(), b.size()));
    const llama_pos P_saved = s.P;
    if (!do_pass(s, gen_tokens(702, 5), 0, rec)) return false;
    if (!restore_blob(s.ctx, b, 0)) return false;
    s.P = P_saved;
    const int w0 = g_warn_rollback;
    const bool ok = llama_memory_seq_rm(llama_get_memory(s.ctx), 0, s.P - 1, -1);
    rec.warn += g_warn_rollback - w0;
    rec.seq_rm.push_back(ok ? 1 : 0);
    llama_free(s.ctx);
    return true;
}

// ---------- JSON writer (plain text, ASCII) ----------------------------------------------------
static std::string js_rows(const std::vector<Row> & rows) {
    std::string o = "[";
    for (size_t i = 0; i < rows.size(); ++i) {
        if (i) o += ",";
        o += "[\"" + rows[i].sha + "\"," + std::to_string(rows[i].argmax) + "]";
    }
    return o + "]";
}

static std::string js_ints(const std::vector<int> & v) {
    std::string o = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) o += ",";
        o += std::to_string(v[i]);
    }
    return o + "]";
}

static std::string js_strs(const std::vector<std::string> & v) {
    std::string o = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) o += ",";
        o += "\"" + v[i] + "\"";
    }
    return o + "]";
}

static std::string js_rec(const Rec & r) {
    return "{\"steps\":" + js_rows(r.steps) + ",\"seq_rm\":" + js_ints(r.seq_rm) + ",\"blobs\":" + js_strs(r.blobs) +
        ",\"warn\":" + std::to_string(r.warn) + ",\"ref\":" + js_rows(r.ref) + ",\"reused\":" + js_ints(r.reused) +
        ",\"fuse\":[],\"commit_ms\":[]}";
}

static std::string js_map(const std::map<std::string, Rec> & m) {
    std::string o = "{";
    bool first = true;
    for (const auto & kv : m) {
        if (!first) o += ",";
        first = false;
        o += "\"" + kv.first + "\":" + js_rec(kv.second);
    }
    return o + "}";
}

// ---------- unit rows (QS2-S4.4), internal access (not in the pin build) ----------------------
#ifndef QS1_PIN_ONLY
static llama_memory_recurrent * rs_of(llama_context * ctx) {
    auto * hyb = dynamic_cast<llama_memory_hybrid *>(llama_get_memory(ctx));
    return hyb ? hyb->get_mem_recr() : nullptr;
}

static std::vector<int64_t> counts(llama_context * ctx) {
    return rs_of(ctx)->rp_ctrl_now(0);     // {pend, acc, par, dead}
}

static int g_unit_fail = 0;
static void unit_line(const char * id, bool ok, const std::string & detail) {
    printf("%s %s %s\n", id, ok ? "PASS" : "FAIL", detail.c_str());
    if (!ok) g_unit_fail++;
}

static std::string cstr(const std::vector<int64_t> & v) {
    return "(" + std::to_string(v[0]) + "," + std::to_string(v[1]) + "," + std::to_string(v[2]) + "," + std::to_string(v[3]) + ")";
}

static void run_unit(llama_model * m) {
    const std::vector<llama_token> P40 = gen_tokens(90, 40);
    // U1: ctor counts 0
    {
        llama_context * ctx = make_ctx(m);
        const bool active = replay_active();
        const auto c = ctx ? counts(ctx) : std::vector<int64_t>{-1,-1,-1,-1};
        unit_line("U1", ctx && active && c[0] == 0 && c[1] == 0 && c[3] == 0, "ctor counts " + cstr(c));
        if (ctx) llama_free(ctx);
    }
    // U2: keep pass of 5 -> (4, 4, 1 - par)
    {
        llama_context * ctx = make_ctx(m);
        std::vector<Row> rows;
        decode_rows(ctx, P40, 0, rows, false);
        const int64_t par0 = counts(ctx)[2];
        decode_rows(ctx, gen_tokens(91, 5), 40, rows, false);
        const auto c = counts(ctx);
        unit_line("U2", c[0] == 4 && c[1] == 4 && c[2] == 1 - par0, "keep 5 -> " + cstr(c) + " par0 " + std::to_string(par0));
        llama_free(ctx);
    }
    // U3: no-keep pass (300) -> (0, 0, par)
    {
        llama_context * ctx = make_ctx(m);
        std::vector<Row> rows;
        decode_rows(ctx, P40, 0, rows, false);
        decode_rows(ctx, gen_tokens(92, 5), 40, rows, false);
        const auto before = counts(ctx);
        decode_rows(ctx, gen_tokens(93, 300), 45, rows, false);
        const auto c = counts(ctx);
        unit_line("U3", c[0] == 0 && c[1] == 0 && c[2] == before[2], "no-keep 300 -> " + cstr(c));
        llama_free(ctx);
    }
    // U4: seq_rm j = 0..4 after a pass of 5 -> acc = 4 - j
    {
        bool all = true;
        std::string det;
        for (int j = 0; j <= 4; ++j) {
            llama_context * ctx = make_ctx(m);
            std::vector<Row> rows;
            decode_rows(ctx, P40, 0, rows, false);
            decode_rows(ctx, gen_tokens(94, 5), 40, rows, true);
            if (j > 0) {
                llama_memory_seq_rm(llama_get_memory(ctx), 0, 45 - j, -1);
            }
            const auto c = counts(ctx);
            all = all && c[1] == 4 - j;
            det += " j" + std::to_string(j) + "->acc" + std::to_string(c[1]);
            llama_free(ctx);
        }
        unit_line("U4", all, det);
    }
    // U5: a second seq_rm before a pass is refused
    {
        llama_context * ctx = make_ctx(m);
        std::vector<Row> rows;
        decode_rows(ctx, P40, 0, rows, false);
        decode_rows(ctx, gen_tokens(95, 5), 40, rows, true);
        const bool first = llama_memory_seq_rm(llama_get_memory(ctx), 0, 43, -1);   // rollback 2: accepted
        const bool second = llama_memory_seq_rm(llama_get_memory(ctx), 0, 42, -1);  // rollback 1 of the pending: refused
        unit_line("U5", first && !second, std::string("first ") + (first ? "true" : "false") + " second " + (second ? "true" : "false"));
        llama_free(ctx);
    }
    // U6: rm_all (0, max) and a tail-freeing range (0, P) -> counts 0
    {
        llama_context * a = make_ctx(m);
        std::vector<Row> rows;
        decode_rows(a, P40, 0, rows, false);
        decode_rows(a, gen_tokens(96, 5), 40, rows, true);
        llama_memory_seq_rm(llama_get_memory(a), 0, 0, -1);
        const auto ca = counts(a);
        llama_context * b = make_ctx(m);
        decode_rows(b, P40, 0, rows, false);
        decode_rows(b, gen_tokens(96, 5), 40, rows, true);
        llama_memory_seq_rm(llama_get_memory(b), 0, 0, 45);
        const auto cb = counts(b);
        unit_line("U6", ca[0] == 0 && ca[1] == 0 && cb[0] == 0 && cb[1] == 0, "rm_all " + cstr(ca) + " tail " + cstr(cb));
        llama_free(a);
        llama_free(b);
    }
    // U7: clear -> 0
    {
        llama_context * ctx = make_ctx(m);
        std::vector<Row> rows;
        decode_rows(ctx, P40, 0, rows, false);
        decode_rows(ctx, gen_tokens(97, 5), 40, rows, true);
        llama_memory_clear(llama_get_memory(ctx), true);
        const auto c = counts(ctx);
        unit_line("U7", c[0] == 0 && c[1] == 0, "clear " + cstr(c));
        llama_free(ctx);
    }
    // U8: state restore -> 0
    {
        llama_context * ctx = make_ctx(m);
        std::vector<Row> rows;
        decode_rows(ctx, P40, 0, rows, false);
        decode_rows(ctx, gen_tokens(98, 5), 40, rows, true);
        const std::vector<uint8_t> b = save_blob(ctx, 0);
        decode_rows(ctx, gen_tokens(99, 5), 45, rows, true);
        const bool ok = restore_blob(ctx, b, 0);
        const auto c = counts(ctx);
        unit_line("U8", ok && c[0] == 0 && c[1] == 0, "restore " + cstr(c));
        llama_free(ctx);
    }
    // U9: save after a pass (acc 4) -> 0, then seq_rm j=1 refused with the WARN line; save with acc 0 and pend 4 -> 0
    {
        llama_context * ctx = make_ctx(m);
        std::vector<Row> rows;
        decode_rows(ctx, P40, 0, rows, false);
        decode_rows(ctx, gen_tokens(100, 5), 40, rows, true);
        const std::vector<uint8_t> b = save_blob(ctx, 0);
        const auto c1 = counts(ctx);
        const int w0 = g_warn_rollback;
        const bool refused = !llama_memory_seq_rm(llama_get_memory(ctx), 0, 44, -1);
        const int warned = g_warn_rollback - w0;
        llama_free(ctx);
        llama_context * c2c = make_ctx(m);
        decode_rows(c2c, P40, 0, rows, false);
        decode_rows(c2c, gen_tokens(101, 5), 40, rows, true);
        llama_memory_seq_rm(llama_get_memory(c2c), 0, 41, -1);          // j = 4: pend 4, acc 0
        const auto pre = counts(c2c);
        save_blob(c2c, 0);
        const auto post = counts(c2c);
        unit_line("U9", c1[0] == 0 && c1[1] == 0 && refused && warned >= 1 && pre[0] == 4 && pre[1] == 0 && post[0] == 0 && post[1] == 0,
            "save " + cstr(c1) + " refused " + (refused ? "yes" : "no") + " warn " + std::to_string(warned) +
            " | j4 pre " + cstr(pre) + " post " + cstr(post));
        llama_free(c2c);
        (void) b;
    }
    // U11: size-only io leaves counts and par unchanged
    {
        llama_context * ctx = make_ctx(m);
        std::vector<Row> rows;
        decode_rows(ctx, P40, 0, rows, false);
        decode_rows(ctx, gen_tokens(102, 5), 40, rows, true);
        const auto before = counts(ctx);
        llama_state_get_size(ctx);
        const auto after = counts(ctx);
        unit_line("U11", before == after, "size-only " + cstr(before) + " -> " + cstr(after));
        llama_free(ctx);
    }
    // U12: RS buffer size, replay on vs off (in-process: the env is read by each context ctor)
    {
        setenv("LLAMA_RS_REPLAY", "0", 1);
        llama_context * off = make_ctx(m);
        const std::string s_off = g_rs_size.empty() ? "" : g_rs_size.back();
        llama_free(off);
        setenv("LLAMA_RS_REPLAY", "1", 1);
        llama_context * on = make_ctx(m);
        const std::string s_on = g_rs_size.empty() ? "" : g_rs_size.back();
        llama_free(on);
        auto mib = [](const std::string & s) {
            const size_t p = s.find("= ");
            return p == std::string::npos ? -1.0 : atof(s.c_str() + p + 2);
        };
        const double d = mib(s_off) - mib(s_on);
        unit_line("U12", std::fabs(d - 35.24) <= 0.011, "off-on " + std::to_string(d) + " MiB (off " + s_off + " on " + s_on + ")");
    }
    // U13: pass of 2, seq_rm j=3 refused (WARN); counts unchanged; the next pass equals a run without the call
    {
        llama_context * a = make_ctx(m);
        std::vector<Row> ra;
        decode_rows(a, P40, 0, ra, false);
        decode_rows(a, gen_tokens(103, 2), 40, ra, true);
        const auto before = counts(a);
        const int w0 = g_warn_rollback;
        const bool ok = llama_memory_seq_rm(llama_get_memory(a), 0, 39, -1);
        const int warned = g_warn_rollback - w0;
        const auto after = counts(a);
        decode_rows(a, gen_tokens(104, 5), 42, ra, true);
        llama_context * b = make_ctx(m);
        std::vector<Row> rb;
        decode_rows(b, P40, 0, rb, false);
        decode_rows(b, gen_tokens(103, 2), 40, rb, true);
        decode_rows(b, gen_tokens(104, 5), 42, rb, true);
        const bool same = ra.back().sha == rb.back().sha;
        unit_line("U13", !ok && warned >= 1 && before == after && same,
            std::string("refused ") + (ok ? "no" : "yes") + " warn " + std::to_string(warned) + " counts " + cstr(before) + "->" + cstr(after) + " logits " + (same ? "equal" : "differ"));
        llama_free(a);
        llama_free(b);
    }
    // U14: rs_replay_fail -> counts 0, partial seq_rm refused, decode -3; seq_rm(0,-1,-1) and clear() clear rp_dead
    {
        bool all = true;
        std::string det;
        for (int how = 0; how < 2; ++how) {
            llama_context * ctx = make_ctx(m);
            std::vector<Row> rows;
            decode_rows(ctx, P40, 0, rows, false);
            decode_rows(ctx, gen_tokens(105, 5), 40, rows, true);
            rs_of(ctx)->rs_replay_fail();
            const auto c = counts(ctx);
            const bool dead = rs_of(ctx)->rs_replay_is_dead();
            const bool refused = !llama_memory_seq_rm(llama_get_memory(ctx), 0, 44, -1);
            int rc = 0;
            decode_rows(ctx, gen_tokens(106, 5), 45, rows, true, &rc);
            if (how == 0) {
                llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);
            } else {
                llama_memory_clear(llama_get_memory(ctx), true);
            }
            const bool cleared = !rs_of(ctx)->rs_replay_is_dead();
            const bool ok = c[0] == 0 && c[1] == 0 && dead && refused && rc == -3 && cleared;
            all = all && ok;
            det += std::string(how == 0 ? " seq_rm" : " clear") + ": counts " + cstr(c) + " dead " + (dead ? "1" : "0") +
                " refused " + (refused ? "1" : "0") + " decode rc " + std::to_string(rc) + " cleared " + (cleared ? "1" : "0");
            llama_free(ctx);
        }
        unit_line("U14", all, det);
    }
    // U15: no-keep decode right after a keep pass: no crash; the last logits equal the control (mode 0)
    {
        setenv("LLAMA_RS_REPLAY", "1", 1);
        llama_context * on = make_ctx(m);
        std::vector<Row> ro;
        decode_rows(on, P40, 0, ro, false);
        decode_rows(on, gen_tokens(107, 5), 40, ro, true);
        decode_rows(on, gen_tokens(108, 300), 45, ro, false);
        setenv("LLAMA_RS_REPLAY", "0", 1);
        llama_context * off = make_ctx(m);
        std::vector<Row> rf;
        decode_rows(off, P40, 0, rf, false);
        decode_rows(off, gen_tokens(107, 5), 40, rf, true);
        decode_rows(off, gen_tokens(108, 300), 45, rf, false);
        unit_line("U15", !ro.empty() && !rf.empty() && ro.back().sha == rf.back().sha,
            std::string("no-keep after keep: ") + (ro.back().sha == rf.back().sha ? "logits equal" : "logits differ"));
        llama_free(on);
        llama_free(off);
    }
    printf("UNIT %s (%d fail)\n", g_unit_fail == 0 ? "PASS" : "FAIL", g_unit_fail);
}

// ---------- S9 fuse count (QS2-S4.3): its own process, not in `all` -----------------------------
// The counter is looked up at run time (dlsym), so one binary serves the CPU and HIP builds: absent = "n/a cpu".
// Present: GGML_CUDA_DISABLE_GRAPHS must be set and non-zero in the environment (else "graphs on", FAIL).
// Reads the counter around 3 keep passes of 5 tokens (after a 40-token prompt) and one 300-token chunk.
typedef int64_t (*qs1_fuse_fn_t)(void);
static bool scen_S9(llama_model * m, std::string & out) {
    qs1_fuse_fn_t fn = (qs1_fuse_fn_t) dlsym(RTLD_DEFAULT, "ggml_backend_cuda_qs1_fuse_count");
    if (!fn) {
        out = "{\"note\":\"n/a cpu\"}";
        return true;
    }
    const char * dg = getenv("GGML_CUDA_DISABLE_GRAPHS");
    if (!dg || atoi(dg) == 0) {
        fprintf(stderr, "S9 FAIL graphs on: GGML_CUDA_DISABLE_GRAPHS must be set and non-zero\n");
        out = "{\"note\":\"graphs on\"}";
        return false;
    }
    llama_context * ctx = make_ctx(m);
    if (!ctx) {
        return false;
    }
    const int act = replay_active() ? 1 : 0;   // read before any other context is made (make_ctx clears the log)
    int R = 0;
    llama_memory_recurrent * rs = rs_of(ctx);
    if (rs) {
        for (size_t il = 0; il < rs->s_l.size(); ++il) {
            if (rs->s_l[il]) {
                R++;
            }
        }
    }
    Sess s{ ctx };
    Rec scratch;
    std::vector<int64_t> deltas;
    bool ok = decode_plain(s, gen_tokens(9, 40));
    for (int k = 0; ok && k < 3; ++k) {
        const int64_t b = fn();
        ok = do_pass(s, gen_tokens(910 + k, 5), 0, scratch);
        deltas.push_back(fn() - b);
    }
    if (ok) {
        const int64_t b = fn();
        ok = decode_plain(s, gen_tokens(913, 300));
        deltas.push_back(fn() - b);
    }
    llama_free(ctx);
    if (!ok) {
        return false;
    }
    std::string d = "[";
    for (size_t i = 0; i < deltas.size(); ++i) {
        d += (i ? "," : "") + std::to_string((long long) deltas[i]);
    }
    d += "]";
    printf("S9 R=%d replay=%d deltas %s (keep5, keep5, keep5, chunk300)\n", R, act, d.c_str());
    out = "{\"R\":" + std::to_string(R) + ",\"replay\":" + std::to_string(act) + ",\"graphs_env\":\"" + dg +
          "\",\"deltas\":" + d + "}";
    return true;
}
#else
static bool scen_S9(llama_model *, std::string & out) {
    out = "{\"note\":\"n/a cpu\"}";
    return true;
}
#endif

// ---------- main ------------------------------------------------------------------------------
static void usage() {
    fprintf(stderr, "usage: test-qs1-replay --model M [--scenario NAME|all] [--out DIR] [--ngl N] [--load-only] [--unit]\n"
                    "       [--blobs-out DIR] [--blobs-in DIR]\n");
}

int main(int argc, char ** argv) {
    std::string model_path, scenario = "all", out_dir, blobs_out, blobs_in;
    int ngl = 0;
    bool load_only = false, unit = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--scenario" && i + 1 < argc) scenario = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--ngl" && i + 1 < argc) ngl = atoi(argv[++i]);
        else if (a == "--blobs-out" && i + 1 < argc) blobs_out = argv[++i];
        else if (a == "--blobs-in" && i + 1 < argc) blobs_in = argv[++i];
        else if (a == "--load-only") load_only = true;
        else if (a == "--unit") unit = true;
        else { usage(); return 2; }
    }
    if (model_path.empty()) {
        usage();
        return 2;
    }
    if (!sha_selftest()) {
        fprintf(stderr, "sha256 self-test FAILED\n");
        return 3;
    }
    printf("sha256 self-test ok\n");
    llama_log_set(log_cb, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) {
        fprintf(stderr, "model load failed\n");
        return 4;
    }
    g_n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int mode = getenv("LLAMA_RS_REPLAY") ? atoi(getenv("LLAMA_RS_REPLAY")) : 0;
    if (load_only) {
        llama_context * ctx = make_ctx(model);
        printf("load: n_layer %d vocab %d mode %d active %d\n", (int) llama_model_n_layer(model), g_n_vocab, mode,
               replay_active() ? 1 : 0);
#ifndef QS1_PIN_ONLY
        if (ctx) {
            llama_memory_recurrent * rs = rs_of(ctx);
            int n_recr = 0;
            if (rs) {
                for (size_t il = 0; il < rs->s_l.size(); ++il) {
                    if (rs->s_l[il]) n_recr++;
                }
            }
            printf("load: recurrent layers %d\n", n_recr);
        }
#endif
        if (ctx) llama_free(ctx);
        printf("load: nextn %d\n", (int) llama_model_n_layer_nextn(model));
        // S4.1: a 20-token greedy decode, twice, fresh contexts: equal tokens
        std::vector<llama_token> g[2];
        bool gok = true;
        for (int rep = 0; rep < 2 && gok; ++rep) {
            Sess s{ make_ctx(model) };
            gok = s.ctx != nullptr && decode_plain(s, gen_tokens(7, 10));
            std::vector<Row> rows;
            llama_token t = 0;
            for (int k = 0; gok && k < 20; ++k) {
                if (k == 0) {
                    gok = decode_rows(s.ctx, gen_tokens(8, 1), s.P, rows, false);
                } else {
                    gok = decode_rows(s.ctx, { t }, s.P, rows, false);
                }
                if (gok) {
                    s.P += 1;
                    t = (llama_token) rows[0].argmax;
                    g[rep].push_back(t);
                }
            }
            if (s.ctx) llama_free(s.ctx);
        }
        bool same = gok && g[0] == g[1] && g[0].size() == 20;
        printf("greedy20: %s (tokens", same ? "equal" : "DIFFER");
        for (llama_token t : g[0]) printf(" %d", (int) t);
        printf(")\n");
        llama_model_free(model);
        return same ? 0 : 5;
    }
#ifndef QS1_PIN_ONLY
    if (unit) {
        run_unit(model);
        llama_model_free(model);
        return g_unit_fail == 0 ? 0 : 1;
    }
#else
    (void) unit;
#endif
    if (out_dir.empty()) {
        fprintf(stderr, "--out DIR required\n");
        return 2;
    }
    const bool all = scenario == "all";
    auto want = [&](const char * n) { return (all && strcmp(n, "S9") != 0 && strcmp(n, "S10") != 0 && strcmp(n, "S11") != 0) || scenario == n; };
    std::map<std::string, std::string> scen_json;
    bool ok = true;
    if (want("S1")) {
        Rec r;
        ok = ok && scen_S1(model, r);
        scen_json["S1"] = js_rec(r);
    }
    if (ok && want("S2")) {
        std::map<std::string, Rec> c;
        ok = scen_S2(model, c);
        scen_json["S2"] = "{\"cases\":" + js_map(c) + "}";
    }
    if (ok && want("S3")) {
        Rec r;
        ok = scen_S3(model, r);
        scen_json["S3"] = js_rec(r);
    }
    if (ok && want("S4")) {
        Rec r;
        ok = scen_S4(model, r);
        scen_json["S4"] = js_rec(r);
    }
    if (ok && want("S5")) {
        std::map<std::string, Rec> c;
        ok = scen_S5(model, c, blobs_out);
        scen_json["S5"] = "{\"cases\":" + js_map(c) + "}";
    }
    if (ok && want("S6")) {
        Rec r;
        ok = scen_S6(model, r);
        scen_json["S6"] = js_rec(r);
    }
    if (ok && want("S7")) {
        Rec r;
        ok = scen_S7(model, r);
        scen_json["S7"] = js_rec(r);
    }
    if (ok && want("S9")) {
        std::string j;
        ok = scen_S9(model, j);
        scen_json["S9"] = j;
    }
    if (ok && want("S10")) {
        std::map<std::string, Rec> c;
        ok = !blobs_in.empty() && scen_S10(model, c, blobs_in);
        scen_json["S10"] = "{\"cases\":" + js_map(c) + "}";
    }
    if (ok && want("S11")) {
        // reuse sequence (QS2-R4): graph timing on (the driver sets LLAMA_GRAPH_TIMING=1); S1 and S5 again
        g_reused.clear();
        Rec r1, r5;
        std::map<std::string, Rec> c5;
        ok = scen_S1(model, r1);
        std::vector<int> seq1 = g_reused;
        g_reused.clear();
        ok = ok && scen_S5(model, c5, "");
        std::vector<int> seq5 = g_reused;
        Rec rr;
        rr.reused = seq1;
        rr.reused.insert(rr.reused.end(), seq5.begin(), seq5.end());
        scen_json["S11"] = js_rec(rr);
    }
    if (!ok) {
        fprintf(stderr, "scenario failed\n");
        llama_model_free(model);
        return 6;
    }
    const std::string path = out_dir + "/replay.json";
    FILE * f = fopen(path.c_str(), "w");
    if (!f) {
        fprintf(stderr, "cannot write %s\n", path.c_str());
        return 7;
    }
    fprintf(f, "{\"header\":{\"mode\":%d,\"active\":%d,\"model\":\"%s\",\"build\":\"%s\"},\"scenarios\":{",
            mode, replay_active() ? 1 : 0, model_path.c_str(),
#ifdef QS1_PIN_ONLY
            "pin"
#else
            "d2"
#endif
    );
    bool first = true;
    for (const auto & kv : scen_json) {
        fprintf(f, "%s\"%s\":%s", first ? "" : ",", kv.first.c_str(), kv.second.c_str());
        first = false;
    }
    fprintf(f, "}}\n");
    fclose(f);
    printf("WROTE %s\n", path.c_str());
    llama_model_free(model);
    return 0;
}
