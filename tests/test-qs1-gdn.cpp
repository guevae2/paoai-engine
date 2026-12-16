// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// QS1 proof program (spec QS-S4, ggml only). Modes: --cpu-selftest [--config NAME], --plant-flip, --op-names <lib>,
// --gpu-equal [--dumps DIR] [--quick] [--backend cpu|rocm], --gpu-time [--quick] [--layers N] [--backend cpu|rocm],
// --make-fake-dumps DIR (CPU backend, E6 dump format). Every JSON it writes carries the PaoAI header.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifdef GGML_USE_HIP
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <dlfcn.h>
#include <sys/stat.h>
#include <sys/types.h>

static const char * QS1_HEADER = "Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.";

struct Cfg {
    int64_t S;   // S_v = S_k
    int64_t Hk;  // key heads
    int64_t H;   // value heads
    int64_t P;   // bank words (n_rs_seq)
    const char * name;
};

static int64_t word_floats(const Cfg & c) {
    return c.S * c.Hk + c.S * c.H + 2 * c.H;
}

// deterministic generator: splitmix64, uniform in (0,1), Box-Muller normals (no library distributions: pinned values)
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double u01() { return ((double)(next() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
    double normal() {
        const double a = u01(), b = u01();
        return std::sqrt(-2.0 * std::log(a)) * std::cos(6.283185307179586 * b);
    }
};

// one call's logical inputs: q, k [S, Hk, n]; v [S, H, n]; g, beta [H, n] (g is the log gate)
struct Call {
    int64_t n = 0;
    std::vector<float> q, k, v, g, beta;
};

static Call make_call(const Cfg & c, int64_t n, Rng & r) {
    Call x;
    x.n = n;
    x.q.resize((size_t) (c.S * c.Hk * n));
    x.k.resize((size_t) (c.S * c.Hk * n));
    x.v.resize((size_t) (c.S * c.H * n));
    x.g.resize((size_t) (c.H * n));
    x.beta.resize((size_t) (c.H * n));
    for (auto & e : x.q) {
        e = (float) r.normal();
    }
    for (auto & e : x.k) {
        e = (float) r.normal();
    }
    // q and k: L2-normalised per (token, head)
    for (int64_t blk = 0; blk < n * c.Hk; ++blk) {
        for (std::vector<float> * vec : { &x.q, &x.k }) {
            double ss = 0.0;
            for (int64_t i = 0; i < c.S; ++i) {
                ss += (double) (*vec)[(size_t) (blk * c.S + i)] * (*vec)[(size_t) (blk * c.S + i)];
            }
            const float inv = (float) (1.0 / std::sqrt(ss + 1e-12));
            for (int64_t i = 0; i < c.S; ++i) {
                (*vec)[(size_t) (blk * c.S + i)] *= inv;
            }
        }
    }
    for (auto & e : x.v) {
        e = (float) r.normal();
    }
    for (auto & e : x.g) {
        e = (float) (-5.0 * r.u01());   // log gate uniform in [-5, 0]
    }
    for (auto & e : x.beta) {
        e = (float) r.u01();            // beta uniform in (0, 1)
    }
    return x;
}

static std::vector<float> make_state(const Cfg & c, Rng & r) {
    std::vector<float> s((size_t) (c.S * c.S * c.H));
    for (auto & x : s) {
        x = (float) (0.1 * r.normal());
    }
    return s;
}

static std::vector<float> make_junk(size_t n, Rng & r) {
    std::vector<float> j(n);
    for (auto & x : j) {
        x = (float) r.normal();
    }
    return j;
}

// one graph: tensors live in ctx (no_alloc); their host data is written after the backend allocates them
struct Graph {
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    std::vector<std::pair<ggml_tensor *, std::vector<float>>> fsets;
    std::vector<std::pair<ggml_tensor *, std::vector<int32_t>>> isets;
    std::vector<std::pair<ggml_tensor *, std::vector<int64_t>>> i64sets;

    explicit Graph(int nodes = 256) {
        ggml_init_params p = { 64u * 1024u * 1024u, nullptr, true };
        ctx = ggml_init(p);
        gf  = ggml_new_graph_custom(ctx, nodes, false);
    }
    ~Graph() {
        ggml_free(ctx);
    }
};

// a 3-D f32 input [ne0, ne1, ne2] from logical data (index (t * ne1 + h) * ne0 + i); pad > 0 gives a row-padded view
static ggml_tensor * mk3(Graph & g, const std::vector<float> & logical, int64_t ne0, int64_t ne1, int64_t ne2, int64_t pad) {
    if (pad == 0) {
        ggml_tensor * t = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, ne0, ne1, ne2);
        g.fsets.push_back({ t, logical });
        return t;
    }
    const int64_t row = ne0 + pad;
    ggml_tensor * base = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, row * ne1 * ne2);
    std::vector<float> blob((size_t) (row * ne1 * ne2), 0.0f);
    for (int64_t b = 0; b < ne1 * ne2; ++b) {
        for (int64_t i = 0; i < ne0; ++i) {
            blob[(size_t) (b * row + i)] = logical[(size_t) (b * ne0 + i)];
        }
    }
    g.fsets.push_back({ base, blob });
    return ggml_view_3d(g.ctx, base, ne0, ne1, ne2, row * 4, row * ne1 * 4, 0);
}

static ggml_tensor * mk_ctrl(Graph & g, int32_t n_acc, int32_t p) {
    ggml_tensor * t = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I32, 2);
    g.isets.push_back({ t, { n_acc, p } });
    return t;
}

static ggml_backend_t g_be = nullptr;

static std::vector<float> run(Graph & g, ggml_tensor * out) {
    ggml_build_forward_expand(g.gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(g.ctx, g_be);
    for (auto & s : g.fsets) {
        ggml_backend_tensor_set(s.first, s.second.data(), 0, s.second.size() * sizeof(float));
    }
    for (auto & s : g.isets) {
        ggml_backend_tensor_set(s.first, s.second.data(), 0, s.second.size() * sizeof(int32_t));
    }
    const ggml_status st = ggml_backend_graph_compute(g_be, g.gf);
    if (st != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "graph compute failed: %d\n", (int) st);
        std::exit(1);
    }
    std::vector<float> res((size_t) ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    ggml_backend_buffer_free(buf);
    return res;
}

// today's keep op (K = P + 1) from s0: result = attention rows [S*H*n], then slots 0..P of [S, S, H] each
static std::vector<float> keep_run(const Cfg & c, const Call & x, const std::vector<float> & s0, int64_t pad) {
    Graph g;
    ggml_tensor * q   = mk3(g, x.q, c.S, c.Hk, x.n, pad);
    ggml_tensor * k   = mk3(g, x.k, c.S, c.Hk, x.n, pad);
    ggml_tensor * v   = mk3(g, x.v, c.S, c.H, x.n, pad);
    ggml_tensor * gt  = mk3(g, x.g, 1, c.H, x.n, 0);
    ggml_tensor * bt  = mk3(g, x.beta, 1, c.H, x.n, 0);
    ggml_tensor * st  = mk3(g, s0, c.S, c.S, c.H, 0);
    ggml_tensor * out = ggml_gated_delta_net(g.ctx, q, k, v, gt, bt, st, c.P + 1);
    return run(g, out);
}

// the replay op: result = attention rows [S*H*n] | committed state [S*S*H] | new bank row [P*w]
static std::vector<float> rp_run(const Cfg & c, const Call & x, const std::vector<float> & s0,
                                 const std::vector<float> & bank, int32_t n_acc, int32_t p, int64_t pad, int form = 0) {
    Graph g;
    ggml_tensor * q   = mk3(g, x.q, c.S, c.Hk, x.n, pad);
    ggml_tensor * k   = mk3(g, x.k, c.S, c.Hk, x.n, pad);
    ggml_tensor * v   = mk3(g, x.v, c.S, c.H, x.n, pad);
    ggml_tensor * gt  = mk3(g, x.g, 1, c.H, x.n, 0);
    ggml_tensor * bt  = mk3(g, x.beta, 1, c.H, x.n, 0);
    ggml_tensor * st  = mk3(g, s0, c.S, c.S, c.H, 0);
    ggml_tensor * bk  = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, c.P * word_floats(c), 2);
    g.fsets.push_back({ bk, bank });
    ggml_tensor * ct  = mk_ctrl(g, n_acc, p);
    ggml_tensor * out = ggml_gated_delta_net_rp(g.ctx, q, k, v, gt, bt, st, bk, ct, (int) c.P);
    ((int32_t *) out->op_params)[1] = form;
    return run(g, out);
}

// the replay-only op: s0 updated by the first n_acc words of bank row p: result [S*S*H]
static std::vector<float> cm_run(const Cfg & c, const std::vector<float> & s0, const std::vector<float> & bank,
                                 int32_t n_acc, int32_t p) {
    Graph g;
    ggml_tensor * st  = mk3(g, s0, c.S, c.S, c.H, 0);
    ggml_tensor * bk  = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, c.P * word_floats(c), 2);
    g.fsets.push_back({ bk, bank });
    ggml_tensor * ct  = mk_ctrl(g, n_acc, p);
    ggml_tensor * out = ggml_gated_delta_net_cm(g.ctx, st, bk, ct, (int) c.Hk, (int) c.S, (int) c.P, 0);
    return run(g, out);
}

// rp result split: attention rows, committed state, new bank row
static std::vector<float> part(const std::vector<float> & r, size_t off, size_t len) {
    return std::vector<float>(r.begin() + (std::ptrdiff_t) off, r.begin() + (std::ptrdiff_t) (off + len));
}

// the keep result's attention rows (first S*H*n floats)
static std::vector<float> attn_of(const Cfg & c, const std::vector<float> & keep, int64_t n) {
    return part(keep, 0, (size_t) (c.S * c.H * n));
}

// the control's state of slot s (keep op with K = P+1); slot n is the input state (the keep op never writes it)
static std::vector<float> slot_state(const Cfg & c, const std::vector<float> & keep, int64_t n,
                                     const std::vector<float> & s0, int64_t s) {
    if (s == n) {
        return s0;
    }
    return part(keep, (size_t) (c.S * c.H * n + s * c.S * c.S * c.H), (size_t) (c.S * c.S * c.H));
}

static bool same(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// the bank tensor: two rows of P*w floats; the row p is `mine`, the other row is `other`
static std::vector<float> bank_with(const std::vector<float> & mine, const std::vector<float> & other, int64_t p) {
    std::vector<float> row0 = p == 0 ? mine : other;
    const std::vector<float> & row1 = p == 0 ? other : mine;
    row0.insert(row0.end(), row1.begin(), row1.end());
    return row0;
}

struct Tally {
    int64_t chains = 0;
    int64_t chains_equal = 0;
    int64_t compares = 0;
    int64_t compares_equal = 0;
    std::vector<std::string> fails;
};

static bool check(Tally & t, const char * what, const std::vector<float> & a, const std::vector<float> & b) {
    t.compares++;
    const bool ok = same(a, b);
    if (ok) {
        t.compares_equal++;
    } else if (t.fails.size() < 20) {
        t.fails.push_back(what);
    }
    return ok;
}

static void fail_note(Tally & t, const char * what) {
    if (t.fails.size() < 20) {
        t.fails.push_back(what);
    }
}

// the A side of one (seed, nA): control keep op, and rp(A) with n_acc 0 for both start parities
struct ASide {
    Call call;
    std::vector<float> s0;
    std::vector<float> keep;
    std::vector<float> commit[2];   // rp(A) committed state, per p0
    std::vector<float> wrow[2];     // rp(A) new bank row, per p0
    std::vector<float> bank[2];     // the bank a later call reads: row 1-p0 = A's new row, row p0 = junk
};

static ASide prep_A(const Cfg & c, int seed, int64_t nA, Tally & t, int form = 0) {
    ASide A;
    const int64_t m_A = std::min<int64_t>(nA, c.P);
    Rng ra((uint64_t) seed * 1000003ull + (uint64_t) nA * 97ull + 11ull);
    A.call = make_call(c, nA, ra);
    A.s0   = make_state(c, ra);
    A.keep = keep_run(c, A.call, A.s0, 64);   // A's q/k/v are row-padded views (one strided case)
    const size_t bank_len = (size_t) (c.P * word_floats(c));
    for (int p0 = 0; p0 < 2; ++p0) {
        Rng rj((uint64_t) seed * 555ull + (uint64_t) nA * 13ull + (uint64_t) p0 + 5ull);
        std::vector<float> junk = make_junk(2 * bank_len, rj);
        std::vector<float> r = rp_run(c, A.call, A.s0, junk, 0, p0, 64, form);
        A.commit[p0] = part(r, (size_t) (c.S * c.H * nA), (size_t) (c.S * c.S * c.H));
        A.wrow[p0]   = part(r, (size_t) (c.S * c.H * nA + c.S * c.S * c.H), bank_len);
        check(t, "A attention", part(r, 0, (size_t) (c.S * c.H * nA)), attn_of(c, A.keep, nA));
        check(t, "A committed", A.commit[p0], slot_state(c, A.keep, nA, A.s0, m_A));
        A.bank[p0] = bank_with(A.wrow[p0], make_junk(bank_len, rj), 1 - p0);
    }
    return A;
}

// one B / C pair for (A, nB, j) with both start parities: rp(B) from A's committed state (n_acc = m_A - j),
// cm(t) after B, rp(C) from B's committed state. flip != 0 flips one bit of B's committed state (the planted flip).
static void chain_pair(const Cfg & c, int seed, const ASide & A, int64_t nB, int64_t j, int flip, Tally & t) {
    const int64_t nA = A.call.n;
    const int64_t m_A = std::min<int64_t>(nA, c.P);
    const int64_t m_B = std::min<int64_t>(nB, c.P);
    const size_t bank_len = (size_t) (c.P * word_floats(c));

    // B's control: today's keep op from A's slot j (the state after nA - j accepted tokens)
    const std::vector<float> sB0 = slot_state(c, A.keep, nA, A.s0, j);
    Rng rb((uint64_t) seed * 100003ull + (uint64_t) nA * 1009ull + (uint64_t) nB * 17ull + 3ull);
    const Call B = make_call(c, nB, rb);
    const std::vector<float> keepB = keep_run(c, B, sB0, 0);

    for (int p0 = 0; p0 < 2; ++p0) {
        t.chains++;
        const size_t before_fail = t.fails.size();
        const int64_t eq_before = t.compares_equal;
        const int64_t cmp_before = t.compares;

        // rp(B): reads A's bank row 1-p0 (n_acc = m_A - j words), writes row p0
        std::vector<float> rB = rp_run(c, B, A.commit[p0], A.bank[p0], (int32_t) (m_A - j), (int32_t) (1 - p0), 0);
        std::vector<float> B_commit = part(rB, (size_t) (c.S * c.H * nB), (size_t) (c.S * c.S * c.H));
        std::vector<float> B_row    = part(rB, (size_t) (c.S * c.H * nB + c.S * c.S * c.H), bank_len);
        if (flip && p0 == 0) {
            uint32_t bits;
            std::memcpy(&bits, &B_commit[0], 4);
            bits ^= 1u;
            std::memcpy(&B_commit[0], &bits, 4);
        }
        check(t, "B attention", part(rB, 0, (size_t) (c.S * c.H * nB)), attn_of(c, keepB, nB));
        check(t, "B committed", B_commit, slot_state(c, keepB, nB, sB0, m_B));

        // cm(t) after B: s0 = B's committed state, row p0 = B's row, t words replayed, against control slot m_B - t
        const std::vector<float> bankB = bank_with(B_row, make_junk(bank_len, rb), p0);
        for (int64_t tt = 0; tt <= m_B; ++tt) {
            std::vector<float> cm = cm_run(c, B_commit, bankB, (int32_t) tt, p0);
            check(t, "cm", cm, slot_state(c, keepB, nB, sB0, m_B - tt));
        }

        // C: 5 tokens from B's slot jB, rp from B's committed state with n_acc = m_B - jB, row p0
        const int64_t jB = std::min<int64_t>(2, m_B);
        Rng rc((uint64_t) seed * 7919ull + (uint64_t) nB * 31ull + (uint64_t) nA + 7ull);
        const Call C = make_call(c, 5, rc);
        const std::vector<float> sC0 = slot_state(c, keepB, nB, sB0, jB);
        const std::vector<float> keepC = keep_run(c, C, sC0, 0);
        const std::vector<float> rC = rp_run(c, C, B_commit, bankB, (int32_t) (m_B - jB), p0, 0);
        check(t, "C attention", part(rC, 0, (size_t) (c.S * c.H * 5)), attn_of(c, keepC, 5));
        check(t, "C committed", part(rC, (size_t) (c.S * c.H * 5), (size_t) (c.S * c.S * c.H)),
              slot_state(c, keepC, 5, sC0, std::min<int64_t>(5, c.P)));

        if (t.compares_equal - eq_before == t.compares - cmp_before) {
            t.chains_equal++;
        }
        (void) before_fail;
    }
}

static std::vector<int64_t> lens_full() {
    return { 1, 2, 3, 4, 5, 6, 15, 16, 17, 64, 255 };
}

// the spec's chain set: seed 1 with n_A, n_B in lens_full; seeds 2 and 3 with both in 1..6 (1,654 chains with P = 4)
static void run_cfg(const Cfg & c, Tally & t, double & seconds) {
    const auto t0 = std::chrono::steady_clock::now();
    for (int seed = 1; seed <= 3; ++seed) {
        std::vector<int64_t> L = seed == 1 ? lens_full() : std::vector<int64_t>{ 1, 2, 3, 4, 5, 6 };
        for (int64_t nA : L) {
            ASide A = prep_A(c, seed, nA, t);
            const int64_t jmax = std::min<int64_t>(c.P, nA);
            for (int64_t j = 0; j <= jmax; ++j) {
                for (int64_t nB : L) {
                    chain_pair(c, seed, A, nB, j, 0, t);
                }
            }
        }
    }
    seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

static void print_json(const char * mode, const Cfg & c, const Tally & t, double seconds, bool ok) {
    std::printf("{\"header\": \"%s\", \"mode\": \"%s\", \"config\": \"%s\", \"S\": %lld, \"Hk\": %lld, \"H\": %lld, \"P\": %lld, "
                "\"chains\": %lld, \"chains_equal\": %lld, \"compares\": %lld, \"compares_equal\": %lld, \"seconds\": %.1f, \"ok\": %s}\n",
                QS1_HEADER, mode, c.name, (long long) c.S, (long long) c.Hk, (long long) c.H, (long long) c.P,
                (long long) t.chains, (long long) t.chains_equal, (long long) t.compares, (long long) t.compares_equal,
                seconds, ok ? "true" : "false");
    for (const auto & f : t.fails) {
        std::printf("  first fail: %s\n", f.c_str());
    }
}

static int op_names(const char * lib) {
    void * h = dlopen(lib, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 1;
    }
    typedef const char * (*name_fn)(enum ggml_op);
    name_fn fn = (name_fn) dlsym(h, "ggml_op_name");
    if (!fn) {
        std::fprintf(stderr, "ggml_op_name not found in %s\n", lib);
        return 1;
    }
    for (int i = 0; i < 101; ++i) {
        std::printf("%d %s\n", i, fn((enum ggml_op) i));
    }
    return 0;
}

static const char * g_only = nullptr;   // --config NAME: run one configuration only

static int selftest() {
    g_be = ggml_backend_cpu_init();
    int nth = (int) std::thread::hardware_concurrency();
    ggml_backend_cpu_set_n_threads(g_be, nth > 0 ? std::min(nth, 16) : 4);
    const Cfg cfgs[2] = { { 128, 16, 48, 4, "128/16/48" }, { 16, 2, 6, 4, "16/2/6" } };
    bool all_ok = true;
    for (const Cfg & c : cfgs) {
        if (g_only && std::strcmp(g_only, c.name) != 0) {
            continue;
        }
        Tally t;
        double seconds = 0.0;
        run_cfg(c, t, seconds);
        const bool ok = t.chains_equal == t.chains && t.compares_equal == t.compares;
        all_ok = all_ok && ok;
        print_json("cpu-selftest", c, t, seconds, ok);
    }
    ggml_backend_free(g_be);
    return all_ok ? 0 : 1;
}

// a planted 1-bit flip must be caught (exit 3); the unflipped pair must pass first (else exit 1)
static int plant_flip() {
    g_be = ggml_backend_cpu_init();
    const Cfg c = { 16, 2, 6, 4, "16/2/6" };
    Tally clean;
    ASide A = prep_A(c, 1, 4, clean);
    chain_pair(c, 1, A, 3, 1, 0, clean);
    if (clean.compares_equal != clean.compares) {
        std::fprintf(stderr, "clean pair differs: the program itself is wrong\n");
        return 1;
    }
    Tally planted;
    chain_pair(c, 1, A, 3, 1, 1, planted);
    ggml_backend_free(g_be);
    if (planted.compares_equal == planted.compares) {
        std::fprintf(stderr, "planted flip NOT caught\n");
        return 1;
    }
    std::printf("planted flip caught: %lld of %lld compares differ\n",
                (long long) (planted.compares - planted.compares_equal), (long long) planted.compares);
    return 3;
}

// ===================================================================================================================
// GPU modes (spec QS-S4): --gpu-equal, --gpu-time, --make-fake-dumps. The chain runs on either backend. The fusion
// counters and graph captures exist on HIP only: on CPU they are printed as n/a and written as null.
// ===================================================================================================================

static bool g_rocm = false;

#ifdef GGML_USE_HIP
static int64_t fuse_now() { return ggml_backend_cuda_qs1_fuse_count(); }
static void    fuse_reset() { ggml_backend_cuda_qs1_fuse_reset(); }
static int64_t captures_now() { return ggml_backend_cuda_qs1_graph_captures(); }
#else
static int64_t fuse_now() { return -1; }
static void    fuse_reset() {}
static int64_t captures_now() { return -1; }
#endif

static const char * jb(bool b) {
    return b ? "true" : "false";
}

// 1 true, 0 false, -1 null (not checked on this backend)
static std::string jtri(int v) {
    return v < 0 ? std::string("null") : (v ? std::string("true") : std::string("false"));
}

static std::string fmt_ms(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.6f", v);
    return buf;
}

// a strided f32 input: the compacted logical data (index (t * ne1 + h) * ne0 + i) at i + h * s1 + t * s2 floats
static ggml_tensor * mk3s(Graph & g, const std::vector<float> & logical, int64_t ne0, int64_t ne1, int64_t ne2,
                          int64_t s1, int64_t s2) {
    ggml_tensor * base = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, s2 * ne2);
    std::vector<float> blob((size_t) (s2 * ne2), 0.0f);
    for (int64_t t = 0; t < ne2; ++t) {
        for (int64_t h = 0; h < ne1; ++h) {
            for (int64_t i = 0; i < ne0; ++i) {
                blob[(size_t) (t * s2 + h * s1 + i)] = logical[(size_t) ((t * ne1 + h) * ne0 + i)];
            }
        }
    }
    g.fsets.push_back({ base, blob });
    return ggml_view_3d(g.ctx, base, ne0, ne1, ne2, s1 * 4, s2 * 4, 0);
}

static Call slice_call(const Cfg & c, const Call & x, int64_t n) {
    Call y;
    y.n = n;
    y.q.assign(x.q.begin(), x.q.begin() + (std::ptrdiff_t) (c.S * c.Hk * n));
    y.k.assign(x.k.begin(), x.k.begin() + (std::ptrdiff_t) (c.S * c.Hk * n));
    y.v.assign(x.v.begin(), x.v.begin() + (std::ptrdiff_t) (c.S * c.H * n));
    y.g.assign(x.g.begin(), x.g.begin() + (std::ptrdiff_t) (c.H * n));
    y.beta.assign(x.beta.begin(), x.beta.begin() + (std::ptrdiff_t) (c.H * n));
    return y;
}

// the dump header's strides (floats): q and k (sq1 head, sq2 token), v (sv1, sv2), g and beta (sb1, sb2)
struct Strd {
    int64_t sq1 = 0, sq2 = 0, sv1 = 0, sv2 = 0, sb1 = 0, sb2 = 0;
};

// today's keep op (K = P + 1) on strided inputs (the dump read-back)
static std::vector<float> keep_run_s(const Cfg & c, const Call & x, const std::vector<float> & s0, const Strd & sd) {
    Graph g;
    ggml_tensor * q   = mk3s(g, x.q, c.S, c.Hk, x.n, sd.sq1, sd.sq2);
    ggml_tensor * k   = mk3s(g, x.k, c.S, c.Hk, x.n, sd.sq1, sd.sq2);
    ggml_tensor * v   = mk3s(g, x.v, c.S, c.H, x.n, sd.sv1, sd.sv2);
    ggml_tensor * gt  = mk3s(g, x.g, 1, c.H, x.n, sd.sb1, sd.sb2);
    ggml_tensor * bt  = mk3s(g, x.beta, 1, c.H, x.n, sd.sb1, sd.sb2);
    ggml_tensor * st  = mk3(g, s0, c.S, c.S, c.H, 0);
    ggml_tensor * out = ggml_gated_delta_net(g.ctx, q, k, v, gt, bt, st, c.P + 1);
    return run(g, out);
}

// a computed graph kept alive between computes (the replay test and the timing); the buffer is freed with it
struct Live {
    Graph g;
    ggml_backend_buffer_t buf = nullptr;
    explicit Live(int nodes = 256) : g(nodes) {}
    ~Live() {
        if (buf != nullptr) {
            ggml_backend_buffer_free(buf);
        }
    }
    void alloc() {
        buf = ggml_backend_alloc_ctx_tensors(g.ctx, g_be);
        for (auto & s : g.fsets) {
            ggml_backend_tensor_set(s.first, s.second.data(), 0, s.second.size() * sizeof(float));
        }
        for (auto & s : g.isets) {
            ggml_backend_tensor_set(s.first, s.second.data(), 0, s.second.size() * sizeof(int32_t));
        }
        for (auto & s : g.i64sets) {
            ggml_backend_tensor_set(s.first, s.second.data(), 0, s.second.size() * sizeof(int64_t));
        }
    }
};

static void read_t(ggml_tensor * t, std::vector<float> & out) {
    out.resize((size_t) ggml_nelements(t));
    ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
}

// allocate, write the inputs, compute once (the fuse count is read right after this first compute), read the outputs
static std::vector<std::vector<float>> run_multi(Live & L, const std::vector<ggml_tensor *> & outs, int64_t * fused) {
    L.alloc();
    fuse_reset();
    if (ggml_backend_graph_compute(g_be, L.g.gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "graph compute failed\n");
        std::exit(1);
    }
    if (fused != nullptr) {
        *fused = fuse_now();
    }
    std::vector<std::vector<float>> res(outs.size());
    for (size_t i = 0; i < outs.size(); ++i) {
        read_t(outs[i], res[i]);
    }
    return res;
}

struct RpV {
    ggml_tensor * rp = nullptr;     // the rp op: attention | committed | bank row (its tails are written only when unfused)
    ggml_tensor * att = nullptr;    // the attention rows: rp itself (V1, V2) or the scale of its view (V3)
    ggml_tensor * cdst = nullptr;   // the committed state (the cpy destination)
    ggml_tensor * bk = nullptr;     // the bank (the set_rows destination)
    ggml_tensor * ct = nullptr;     // ctrl: [n_acc, p]
    ggml_tensor * idx = nullptr;    // the set_rows index: 1 - p
    int64_t A = 0, D = 0, W = 0;
};

// variant 1 = V1 (rp, cpy, set_rows); 2 = V2 (rp, set_rows, cpy); 3 = V3 (rp, scale of the attention view, cpy, set_rows:
// the scale is a real node between rp and the cpy, so the group must not fuse)
static RpV build_rp_v(Live & L, const Cfg & c, const Call & x, const std::vector<float> & s0, const std::vector<float> & bank,
                      int32_t n_acc, int32_t p, int64_t pad, int form, int variant) {
    Graph & g = L.g;
    RpV r;
    ggml_tensor * q  = mk3(g, x.q, c.S, c.Hk, x.n, pad);
    ggml_tensor * k  = mk3(g, x.k, c.S, c.Hk, x.n, pad);
    ggml_tensor * v  = mk3(g, x.v, c.S, c.H, x.n, pad);
    ggml_tensor * gt = mk3(g, x.g, 1, c.H, x.n, 0);
    ggml_tensor * bt = mk3(g, x.beta, 1, c.H, x.n, 0);
    ggml_tensor * st = mk3(g, s0, c.S, c.S, c.H, 0);
    const int64_t w = word_floats(c);
    r.A = c.S * c.H * x.n;
    r.D = c.S * c.S * c.H;
    r.W = c.P * w;
    r.bk = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, c.P * w, 2);
    g.fsets.push_back({ r.bk, bank });
    r.ct = mk_ctrl(g, n_acc, p);
    r.rp = ggml_gated_delta_net_rp(g.ctx, q, k, v, gt, bt, st, r.bk, r.ct, (int) c.P);
    ((int32_t *) r.rp->op_params)[1] = form;
    // fix1 (review QS-C6): a unique node name per built graph, so a fresh graph never matches a stale CUDA-graph slot
    static unsigned long long rp_name_counter = 0;
    ggml_format_name(r.rp, "qs1-rp-%llu", rp_name_counter++);
    ggml_tensor * cv  = ggml_view_1d(g.ctx, r.rp, r.D, (size_t) (r.A * 4));
    r.cdst = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, r.D);
    ggml_tensor * cpy = ggml_cpy(g.ctx, cv, r.cdst);
    ggml_tensor * sv  = ggml_view_2d(g.ctx, r.rp, r.W, 1, (size_t) (r.W * 4), (size_t) ((r.A + r.D) * 4));
    r.idx = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I64, 1);
    g.i64sets.push_back({ r.idx, { (int64_t) (1 - p) } });
    ggml_tensor * sr  = ggml_set_rows(g.ctx, r.bk, sv, r.idx);
    r.att = r.rp;
    if (variant == 3) {
        ggml_tensor * av = ggml_view_1d(g.ctx, r.rp, r.A, 0);
        r.att = ggml_scale(g.ctx, av, 1.0f);
        ggml_build_forward_expand(g.gf, r.att);
    }
    if (variant == 2) {
        ggml_build_forward_expand(g.gf, sr);
        ggml_build_forward_expand(g.gf, cpy);
    } else {
        ggml_build_forward_expand(g.gf, cpy);
        ggml_build_forward_expand(g.gf, sr);
    }
    return r;
}

// one rp call of a variant on a fresh graph, computed once: attention rows | committed state | the bank row it wrote
static std::vector<float> rp_v_run(const Cfg & c, const Call & x, const std::vector<float> & s0, const std::vector<float> & bank,
                                   int32_t n_acc, int32_t p, int64_t pad, int form, int variant, int64_t * fused) {
    Live L;
    const RpV r = build_rp_v(L, c, x, s0, bank, n_acc, p, pad, form, variant);
    const std::vector<std::vector<float>> o = run_multi(L, { r.att, r.cdst, r.bk }, fused);
    std::vector<float> res(o[0].begin(), o[0].begin() + (std::ptrdiff_t) r.A);
    res.insert(res.end(), o[1].begin(), o[1].end());
    const size_t row = (size_t) (1 - p);
    res.insert(res.end(), o[2].begin() + (std::ptrdiff_t) (row * (size_t) r.W), o[2].begin() + (std::ptrdiff_t) ((row + 1) * (size_t) r.W));
    return res;
}

// the same split as rp_v_run, read from a computed graph (attention | committed | the row 1 - p)
static std::vector<float> pack_rp(const RpV & r, int32_t p) {
    std::vector<float> att, cd, bk;
    read_t(r.att, att);
    read_t(r.cdst, cd);
    read_t(r.bk, bk);
    std::vector<float> res(att.begin(), att.begin() + (std::ptrdiff_t) r.A);
    res.insert(res.end(), cd.begin(), cd.end());
    const size_t row = (size_t) (1 - p);
    res.insert(res.end(), bk.begin() + (std::ptrdiff_t) (row * (size_t) r.W), bk.begin() + (std::ptrdiff_t) ((row + 1) * (size_t) r.W));
    return res;
}

struct FormRes {
    int64_t units = 0;          // (chain, start parity) units
    int64_t units_equal = 0;    // units where every compare, the variant bytes and the fuse counts passed
    bool v_bytes_equal = true;  // V1, V2 and V3 gave the same bytes
    bool fused_ok = true;       // V1 and V2 fused (count 1), V3 did not (count 0), C fused
    bool fused_checked = false; // a fuse count was read (HIP only)
};

// the chain for one (A, nB, j) in one form: per start parity, the variants V1..V3 of rp(B) each match the control and each
// other; rp(C) (V1) and cm(t) follow from V1's B
static void gpu_chain_pair(const Cfg & c, int seed, const ASide & A, int64_t nB, int64_t j, int form, FormRes & fr, Tally & t) {
    const int64_t nA = A.call.n;
    const int64_t m_A = std::min<int64_t>(nA, c.P);
    const int64_t m_B = std::min<int64_t>(nB, c.P);
    const size_t bank_len = (size_t) (c.P * word_floats(c));
    const size_t A_att = (size_t) (c.S * c.H * nB);
    const size_t D = (size_t) (c.S * c.S * c.H);
    const std::vector<float> sB0 = slot_state(c, A.keep, nA, A.s0, j);
    Rng rb((uint64_t) seed * 100003ull + (uint64_t) nA * 1009ull + (uint64_t) nB * 17ull + 3ull);
    const Call B = make_call(c, nB, rb);
    const std::vector<float> keepB = keep_run(c, B, sB0, 0);
    for (int p0 = 0; p0 < 2; ++p0) {
        fr.units++;
        bool all = true;
        std::vector<float> ref;
        for (int v = 1; v <= 3; ++v) {
            int64_t fz = -1;
            const std::vector<float> rB = rp_v_run(c, B, A.commit[p0], A.bank[p0], (int32_t) (m_A - j), (int32_t) (1 - p0), 0,
                                                   form, v, &fz);
            if (fz >= 0) {
                fr.fused_checked = true;
                if (fz != (v == 3 ? 0 : 1)) {
                    fr.fused_ok = false;
                    all = false;
                    fail_note(t, "fuse count of B");
                }
            }
            if (v == 1) {
                ref = rB;
            } else if (!same(rB, ref)) {
                fr.v_bytes_equal = false;
                all = false;
                fail_note(t, "B variant bytes");
            }
            all = check(t, "B attention", part(rB, 0, A_att), attn_of(c, keepB, nB)) && all;
            all = check(t, "B committed", part(rB, A_att, D), slot_state(c, keepB, nB, sB0, m_B)) && all;
        }
        const std::vector<float> B_commit = part(ref, A_att, D);
        const std::vector<float> B_row = part(ref, A_att + D, bank_len);
        const std::vector<float> bankB = bank_with(B_row, make_junk(bank_len, rb), p0);
        for (int64_t tt = 0; tt <= m_B; ++tt) {
            all = check(t, "cm", cm_run(c, B_commit, bankB, (int32_t) tt, p0), slot_state(c, keepB, nB, sB0, m_B - tt)) && all;
        }
        const int64_t jB = std::min<int64_t>(2, m_B);
        Rng rc((uint64_t) seed * 7919ull + (uint64_t) nB * 31ull + (uint64_t) nA + 7ull);
        const Call C = make_call(c, 5, rc);
        const std::vector<float> sC0 = slot_state(c, keepB, nB, sB0, jB);
        const std::vector<float> keepC = keep_run(c, C, sC0, 0);
        int64_t fzc = -1;
        const std::vector<float> rC = rp_v_run(c, C, B_commit, bankB, (int32_t) (m_B - jB), (int32_t) p0, 0, form, 1, &fzc);
        all = check(t, "C attention", part(rC, 0, (size_t) (c.S * c.H * 5)), attn_of(c, keepC, 5)) && all;
        all = check(t, "C committed", part(rC, (size_t) (c.S * c.H * 5), D), slot_state(c, keepC, 5, sC0, std::min<int64_t>(5, c.P))) && all;
        if (fzc >= 0) {
            fr.fused_checked = true;
            if (fzc != 1) {
                fr.fused_ok = false;
                all = false;
                fail_note(t, "fuse count of C");
            }
        }
        if (all) {
            fr.units_equal++;
        }
    }
}

// graph replay (spec QS-S4): the V1 graph computed 4 times (direct, capture, replay, replay) with ctrl and idx changed
// between computes; each compute must equal the unfused V3 graph for the same values. Returns 1 ok, 0 not ok, -1 n/a (CPU).
static int replay_check(const Cfg & c, int form, int64_t n, Tally & t) {
    Rng r((uint64_t) 4242ull + (uint64_t) n * 13ull + (uint64_t) form);
    const Call x = make_call(c, n, r);
    const std::vector<float> s0 = make_state(c, r);
    const std::vector<float> bank = make_junk((size_t) (2 * c.P * word_floats(c)), r);
    Live L1, L3;
    const RpV r1 = build_rp_v(L1, c, x, s0, bank, 0, 0, 0, form, 1);
    const RpV r3 = build_rp_v(L3, c, x, s0, bank, 0, 0, 0, form, 3);
    L1.alloc();
    L3.alloc();
    const int32_t seq[4][2] = { { 1, 0 }, { 3, 1 }, { 0, 1 }, { 4, 0 } };
    bool ok = true;
    int64_t cap_delta = 0;
    // fix1 (review QS-C4): the bank each live compute starts from, and the live V1 result, kept for a fresh-graph compare
    // after the 4 live computes (fresh graphs run only after them, so they cannot disturb the capture count)
    std::vector<std::vector<float>> bank_before(4), live_v1(4);
    for (int k = 0; k < 4; ++k) {
        const std::vector<int32_t> ctv = { seq[k][0], seq[k][1] };
        const std::vector<int64_t> idv = { (int64_t) (1 - seq[k][1]) };
        ggml_backend_tensor_set(r1.ct, ctv.data(), 0, 2 * sizeof(int32_t));
        ggml_backend_tensor_set(r1.idx, idv.data(), 0, sizeof(int64_t));
        ggml_backend_tensor_set(r3.ct, ctv.data(), 0, 2 * sizeof(int32_t));
        ggml_backend_tensor_set(r3.idx, idv.data(), 0, sizeof(int64_t));
        read_t(r1.bk, bank_before[(size_t) k]);
        const int64_t cb = captures_now();
        if (ggml_backend_graph_compute(g_be, L1.g.gf) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "replay compute failed (V1)\n");
            std::exit(1);
        }
        const int64_t ca = captures_now();
        if (cb >= 0) {
            cap_delta += ca - cb;
        }
        if (ggml_backend_graph_compute(g_be, L3.g.gf) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "replay compute failed (V3)\n");
            std::exit(1);
        }
        const std::vector<float> a = pack_rp(r1, seq[k][1]);
        const std::vector<float> b = pack_rp(r3, seq[k][1]);
        ok = check(t, "replay V1 against V3", a, b) && ok;
        live_v1[(size_t) k] = a;
    }
    // each live V1 compute against a FRESH unfused V3 graph on the same inputs, ctrl and starting bank
    std::vector<std::vector<float>> fresh(4);
    for (int k = 0; k < 4; ++k) {
        fresh[(size_t) k] = rp_v_run(c, x, s0, bank_before[(size_t) k], seq[k][0], seq[k][1], 0, form, 3, nullptr);
        ok = check(t, "replay V1 against a fresh V3 graph", live_v1[(size_t) k], fresh[(size_t) k]) && ok;
    }
    // the 4 ctrl values give 4 different results, so a ctrl that is not read each time cannot pass
    if (same(fresh[0], fresh[1]) && same(fresh[1], fresh[2]) && same(fresh[2], fresh[3])) {
        ok = false;
        fail_note(t, "replay: the 4 ctrl values gave one result");
    }
    if (captures_now() < 0) {
        return -1;
    }
    return (ok && cap_delta == 1) ? 1 : 0;
}

// ---- the dump read-back and chain rule (spec QS-S4, --dumps)
struct DumpRec {
    int64_t call = 0;
    int64_t layer = 0;
    int64_t pass = 0;
    int64_t K = 0;
    Cfg c{ 0, 0, 0, 0, "dump" };
    Strd sd;
    Call x;
    std::vector<float> s0;
    std::vector<float> attn;
    std::vector<float> slots;   // min(n, K) blocks of S*S*H floats
};

// reads one dump file (E6 format): 19 int32 header (magic, version, n, H, H_k, S_v, S_k, K, layer, pass, nine strides),
// then q, k, v, g, beta (compacted), s0, the attention rows, the min(n, K) slots. Returns false on any short or bad file.
static bool load_dump(const std::string & path, DumpRec & d) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        return false;
    }
    int32_t h[19];
    if (std::fread(h, sizeof(int32_t), 19, f) != 19 || h[0] != 0x44315351 || h[1] != 1) {
        std::fclose(f);
        return false;
    }
    const int64_t n = h[2], H = h[3], Hk = h[4], Sv = h[5], Sk = h[6], K = h[7];
    if (Sv != Sk || n < 1 || K < 2 || H < 1 || Hk < 1) {
        std::fclose(f);
        return false;
    }
    d.layer = h[8];
    d.pass = h[9];
    d.K = K;
    d.sd.sq1 = h[10];
    d.sd.sq2 = h[11];
    d.sd.sv1 = h[13];
    d.sd.sv2 = h[14];
    d.sd.sb1 = h[16];
    d.sd.sb2 = h[17];
    d.c = Cfg{ Sv, Hk, H, K - 1, "dump" };
    const size_t D = (size_t) (Sv * Sv * H);
    auto rd = [&](size_t cnt, std::vector<float> & out) {
        out.resize(cnt);
        return std::fread(out.data(), sizeof(float), cnt, f) == cnt;
    };
    std::vector<float> q, k, v, g, b;
    const int64_t m = std::min<int64_t>(n, K);
    const bool ok = rd((size_t) (n * Hk * Sk), q) && rd((size_t) (n * Hk * Sk), k) && rd((size_t) (n * H * Sv), v) &&
                    rd((size_t) (n * H), g) && rd((size_t) (n * H), b) && rd(D, d.s0) &&
                    rd((size_t) (Sv * H * n), d.attn) && rd((size_t) (m * (int64_t) D), d.slots);
    std::fclose(f);
    if (!ok) {
        return false;
    }
    d.call = 0;
    d.x.n = n;
    d.x.q = q;
    d.x.k = k;
    d.x.v = v;
    d.x.g = g;
    d.x.beta = b;
    return true;
}

static std::map<std::string, std::string> kv_line(const std::string & line) {
    std::map<std::string, std::string> m;
    std::istringstream is(line);
    std::string tok;
    while (is >> tok) {
        const size_t e = tok.find('=');
        if (e != std::string::npos) {
            m[tok.substr(0, e)] = tok.substr(e + 1);
        }
    }
    return m;
}

struct DumpRes {
    int64_t files = 0;
    int64_t eligible = 0;
    int64_t cases_chained = 0;
    int64_t cases_unchained = 0;
    int64_t chain_fail = 0;
    int64_t unchained_fail = 0;
    bool readback_ok = true;
};

// For every dumped call B: the read-back (today's keep op on the dumped inputs with the dumped strides must equal the
// dumped attention and slots); the chain link (A = the previous dumped call of the same layer; j = the unique slot index
// of A with memcmp(B.s0, A.slot[j]) == 0, slot n_A = A's s0); chained = rp(B) from A's committed state with n_acc
// m_A - j and A's new bank row, in both forms, equal to B's dumped attention and slot 0; unchained = rp(B) from B's own
// s0 with n_acc 0, in both forms, equal to B's dumped attention and slot 0.
static void dumps_rule(const std::string & dir, DumpRes & res, Tally & t) {
    std::ifstream in(dir + "/index.txt");
    if (!in) {
        res.readback_ok = false;
        fail_note(t, "dump index missing");
        return;
    }
    std::map<int64_t, DumpRec> last;
    std::string line;
    while (std::getline(in, line)) {
        const std::map<std::string, std::string> kv = kv_line(line);
        if (kv.count("file") == 0 || kv.at("file") == "none") {
            continue;
        }
        DumpRec e;
        if (!load_dump(dir + "/" + kv.at("file"), e)) {
            res.readback_ok = false;
            fail_note(t, "dump file unreadable");
            continue;
        }
        res.files++;
        const int64_t S = e.c.S, H = e.c.H, P = e.c.P;
        const size_t D = (size_t) (S * S * H);
        const size_t A = (size_t) (S * H * e.x.n);
        const int64_t m = std::min<int64_t>(e.x.n, e.K);
        const std::vector<float> kp = keep_run_s(e.c, e.x, e.s0, e.sd);
        bool rb = same(part(kp, 0, A), e.attn);
        for (int64_t s = 0; s < m; ++s) {
            rb = same(part(kp, A + (size_t) s * D, D), part(e.slots, (size_t) s * D, D)) && rb;
        }
        if (!rb) {
            res.readback_ok = false;
            fail_note(t, "dump read-back");
        }
        auto it = last.find(e.layer);
        int matches = 0;
        int64_t jstar = -1;
        if (it != last.end()) {
            res.eligible++;
            const DumpRec & Ap = it->second;
            const int64_t mA = std::min<int64_t>(Ap.x.n, P);
            for (int64_t jj = 0; jj <= mA; ++jj) {
                const std::vector<float> cand = jj < Ap.x.n ? part(Ap.slots, (size_t) jj * D, D) : Ap.s0;
                if (same(cand, e.s0)) {
                    matches++;
                    jstar = jj;
                }
            }
        }
        const size_t bank_len = (size_t) (P * word_floats(e.c));
        // rp's committed state is the state after n - min(n, P) tokens (keep slot m; the input state when m = n)
        const int64_t mB = std::min<int64_t>(e.x.n, P);
        const std::vector<float> expB = mB >= e.x.n ? e.s0 : part(e.slots, (size_t) mB * D, D);
        bool ok = true;
        if (matches == 1) {
            const DumpRec & Ap = it->second;
            const int64_t mA = std::min<int64_t>(Ap.x.n, P);
            const size_t attA = (size_t) (S * H * Ap.x.n);
            for (int form = 0; form < 2; ++form) {
                Rng rj((uint64_t) (e.layer * 131 + e.pass) * 7ull + 99ull + (uint64_t) form);
                const std::vector<float> rA = rp_run(Ap.c, Ap.x, Ap.s0, make_junk(2 * bank_len, rj), 0, 0, 0, form);
                const std::vector<float> commitA = part(rA, attA, D);
                const std::vector<float> rowA = part(rA, attA + D, bank_len);
                const std::vector<float> bankB = bank_with(rowA, make_junk(bank_len, rj), 1);
                const std::vector<float> rB = rp_run(e.c, e.x, commitA, bankB, (int32_t) (mA - jstar), 1, 0, form);
                ok = same(part(rB, 0, A), e.attn) && same(part(rB, A, D), expB) && ok;
            }
            if (ok) {
                res.cases_chained++;
            } else {
                res.chain_fail++;
                fail_note(t, "dump chained replay");
            }
        } else {
            for (int form = 0; form < 2; ++form) {
                Rng rj((uint64_t) (e.layer * 131 + e.pass) * 7ull + 77ull + (uint64_t) form);
                const std::vector<float> rB = rp_run(e.c, e.x, e.s0, make_junk(2 * bank_len, rj), 0, 0, 0, form);
                ok = same(part(rB, 0, A), e.attn) && same(part(rB, A, D), expB) && ok;
            }
            if (ok) {
                res.cases_unchained++;
            } else {
                res.unchained_fail++;
                fail_note(t, "dump unchained replay");
            }
        }
        last[e.layer] = e;
    }
}

static std::vector<int64_t> lens_seed(int seed) {
    return seed == 1 ? lens_full() : std::vector<int64_t>{ 1, 2, 3, 4, 5, 6 };
}

static int gpu_equal(const char * dumps, bool quick) {
    const Cfg c = { 128, 16, 48, 4, "128/16/48" };
    Tally t;

    // case 0 (QS-A7): AR keep at n = 15 against the tiled keep at n = 16 and 17, for GGML_GDN_TILE_CFG 0..3
    int ctl[4] = { -1, -1, -1, -1 };
    bool ctl_all = true;
    for (int cfg = 0; cfg < 4; ++cfg) {
        Rng r((uint64_t) 9000ull + (uint64_t) cfg);
        const Call x17 = make_call(c, 17, r);
        const std::vector<float> s0 = make_state(c, r);
        const std::vector<float> ar15 = keep_run(c, slice_call(c, x17, 15), s0, 0);
        setenv("GGML_GDN_TILE_CFG", std::to_string(cfg).c_str(), 1);
        const std::vector<float> t16 = keep_run(c, slice_call(c, x17, 16), s0, 0);
        const std::vector<float> t17 = keep_run(c, x17, s0, 0);
        unsetenv("GGML_GDN_TILE_CFG");
        bool ok = same(part(attn_of(c, t16, 16), 0, (size_t) (c.S * c.H * 15)), attn_of(c, ar15, 15));
        for (int64_t i = 0; i < 4; ++i) {
            ok = same(slot_state(c, t16, 16, s0, 1 + i), slot_state(c, ar15, 15, s0, i)) && ok;
        }
        ok = same(slot_state(c, t17, 17, s0, 2), slot_state(c, ar15, 15, s0, 0)) && ok;
        ctl[cfg] = g_rocm ? (ok ? 1 : 0) : -1;
        if (g_rocm && !ok) {
            ctl_all = false;
            fail_note(t, "case 0 control");
        }
    }

    // the chain in both forms, each in V1, V2, V3 (fusion counted on HIP); then the graph replay
    FormRes fr[2];
    int replay[2] = { -1, -1 };
    for (int form = 0; form < 2; ++form) {
        for (int seed = 1; seed <= (quick ? 1 : 3); ++seed) {
            const std::vector<int64_t> L = lens_seed(seed);
            for (int64_t nA : L) {
                const ASide A = prep_A(c, seed, nA, t, form);
                const int64_t jmax = std::min<int64_t>(c.P, nA);
                for (int64_t j = 0; j <= jmax; ++j) {
                    for (int64_t nB : L) {
                        gpu_chain_pair(c, seed, A, nB, j, form, fr[form], t);
                    }
                }
            }
        }
        const int r5 = replay_check(c, form, 5, t);
        const int r17 = replay_check(c, form, 17, t);
        replay[form] = r5 < 0 ? -1 : ((r5 == 1 && r17 == 1) ? 1 : 0);
    }

    // the dump rule (only with --dumps)
    DumpRes dr;
    const bool dumps_run = dumps != nullptr;
    if (dumps_run) {
        dumps_rule(dumps, dr, t);
    }

    bool fused_all = true;
    bool replay_all = true;
    bool units_all = true;
    for (int f = 0; f < 2; ++f) {
        if (fr[f].fused_checked && !fr[f].fused_ok) {
            fused_all = false;
        }
        if (replay[f] == 0) {
            replay_all = false;
        }
        if (fr[f].units_equal != fr[f].units || !fr[f].v_bytes_equal) {
            units_all = false;
        }
    }
    const bool dumps_ok = !dumps_run || (dr.readback_ok && dr.chain_fail == 0 && dr.unchained_fail == 0);
    const bool ok = t.compares_equal == t.compares && ctl_all && fused_all && replay_all && units_all && dumps_ok;

    std::ostringstream js;
    js << "{\"header\": \"" << QS1_HEADER << "\", \"mode\": \"gpu-equal\", \"backend\": \"" << (g_rocm ? "rocm" : "cpu")
       << "\", \"config\": \"" << c.name << "\", \"quick\": " << jb(quick) << ",\n"
       << " \"cases\": " << std::max(fr[0].units, fr[1].units) << ", \"equal\": "
       << std::max(fr[0].units_equal, fr[1].units_equal) << ", \"first_diff\": "
       << (t.fails.empty() ? std::string("null") : "\"" + t.fails[0] + "\"") << ",\n"
       << " \"by_form\": {";
    for (int f = 0; f < 2; ++f) {
        js << (f ? ", " : "") << "\"" << (f ? "true" : "false") << "\": {\"equal\": " << fr[f].units_equal
           << ", \"cases\": " << fr[f].units << ", \"v_bytes_equal\": " << jb(fr[f].v_bytes_equal)
           << ", \"fused_ok\": " << (fr[f].fused_checked ? std::string(jb(fr[f].fused_ok)) : std::string("null"))
           << ", \"replay_ok\": " << jtri(replay[f]) << "}";
    }
    js << "},\n \"control_ar_tiled\": {";
    for (int cfg = 0; cfg < 4; ++cfg) {
        js << (cfg ? ", " : "") << "\"" << cfg << "\": {\"equal\": " << jtri(ctl[cfg]) << "}";
    }
    js << "},\n \"cases_chained\": " << dr.cases_chained << ", \"cases_unchained\": " << dr.cases_unchained
       << ", \"eligible\": " << dr.eligible << ", \"dump_readback_equal\": " << jb(dumps_run && dr.readback_ok)
       << ", \"dumps\": \"" << (dumps_run ? "run" : "not run") << "\", \"dump_files\": " << dr.files
       << ", \"dump_chain_fail\": " << dr.chain_fail << ", \"dump_unchained_fail\": " << dr.unchained_fail
       << ", \"compares\": " << t.compares << ", \"compares_equal\": " << t.compares_equal << "}\n";
    FILE * fo = std::fopen("equal.json", "w");
    if (fo == nullptr) {
        std::fprintf(stderr, "cannot write equal.json\n");
        return 1;
    }
    std::fputs(js.str().c_str(), fo);
    std::fclose(fo);

    std::printf("=== qs1 gpu-equal (%s, %s, quick=%s): compares %lld of %lld equal; %s\n", g_rocm ? "rocm" : "cpu", c.name,
                jb(quick), (long long) t.compares_equal, (long long) t.compares, ok ? "PASS" : "FAIL");
    std::printf("  case 0 control_ar_tiled cfg0..3: %s %s %s %s (only cfg 1 decides)\n", jtri(ctl[0]).c_str(),
                jtri(ctl[1]).c_str(), jtri(ctl[2]).c_str(), jtri(ctl[3]).c_str());
    for (int f = 0; f < 2; ++f) {
        std::printf("  form %d: units %lld of %lld equal; v_bytes_equal %s; fused_ok %s; replay_ok %s\n", f,
                    (long long) fr[f].units_equal, (long long) fr[f].units, jb(fr[f].v_bytes_equal),
                    fr[f].fused_checked ? jb(fr[f].fused_ok) : "n/a on cpu", jtri(replay[f]).c_str());
    }
    if (dumps_run) {
        std::printf("  dumps: files %lld, eligible %lld, chained %lld, unchained %lld, chain_fail %lld, unchained_fail %lld, "
                    "read-back %s\n", (long long) dr.files, (long long) dr.eligible, (long long) dr.cases_chained,
                    (long long) dr.cases_unchained, (long long) dr.chain_fail, (long long) dr.unchained_fail,
                    dr.readback_ok ? "equal" : "DIFF");
    } else {
        std::printf("  dumps: not run (no --dumps)\n");
    }
    for (const auto & f : t.fails) {
        std::printf("  first fail: %s\n", f.c_str());
    }
    std::printf("  wrote equal.json in %s\n", "the current directory");
    return ok ? 0 : 1;
}

// the dumps for the dumps rule without a GPU (E6 format, CPU keep op): 3 layers x 4 passes, n = 5, K = 5, P = 4; every pass
// after the first starts from slot j (1..3) of the previous pass's keep call (a real rollback), so every later call chains
static int make_fake_dumps(const char * dir) {
    g_be = ggml_backend_cpu_init();
    int nth = (int) std::thread::hardware_concurrency();
    ggml_backend_cpu_set_n_threads(g_be, nth > 0 ? std::min(nth, 16) : 4);
    const Cfg c = { 128, 16, 48, 4, "fake" };
    const int64_t n = 5, layers = 3, passes = 4;
    mkdir(dir, 0755);
    const std::string idx_path = std::string(dir) + "/index.txt";
    if (std::ifstream(idx_path).good()) {
        std::fprintf(stderr, "%s exists: refusing to append\n", idx_path.c_str());
        ggml_backend_free(g_be);
        return 2;
    }
    FILE * fi = std::fopen(idx_path.c_str(), "w");
    if (fi == nullptr) {
        std::fprintf(stderr, "cannot write %s\n", idx_path.c_str());
        ggml_backend_free(g_be);
        return 1;
    }
    const size_t A = (size_t) (c.S * c.H * n), D = (size_t) (c.S * c.S * c.H);
    const int64_t row = c.S + 64;   // the padded views of q, k, v: strides in floats
    Rng r(777ull);
    std::vector<std::vector<float>> s0((size_t) layers);
    std::vector<std::vector<float>> prev((size_t) layers);
    for (int64_t l = 0; l < layers; ++l) {
        s0[(size_t) l] = make_state(c, r);
    }
    int written = 0;
    for (int64_t p = 0; p < passes; ++p) {
        for (int64_t l = 0; l < layers; ++l) {
            const int64_t call = p * layers + l;
            if (p > 0) {
                const int64_t jj = 1 + ((p + l) % 3);
                s0[(size_t) l] = part(prev[(size_t) l], A + (size_t) (jj * (int64_t) D), D);
            }
            Rng rr((uint64_t) 1000ull + (uint64_t) call);
            const Call x = make_call(c, n, rr);
            const std::vector<float> keep = keep_run(c, x, s0[(size_t) l], 64);
            prev[(size_t) l] = keep;
            std::fprintf(fi, "call=%lld K=%lld n=%lld s0=%p layer=%lld pass=%lld file=gdn-%lld.bin\n", (long long) call,
                         (long long) (c.P + 1), (long long) n, (const void *) s0[(size_t) l].data(), (long long) l,
                         (long long) p, (long long) call);
            const std::string path = std::string(dir) + "/gdn-" + std::to_string(call) + ".bin";
            FILE * f = std::fopen(path.c_str(), "wb");
            if (f == nullptr) {
                std::fprintf(stderr, "cannot write %s\n", path.c_str());
                std::fclose(fi);
                ggml_backend_free(g_be);
                return 1;
            }
            const int32_t hdr[19] = { 0x44315351, 1, (int32_t) n, (int32_t) c.H, (int32_t) c.Hk, (int32_t) c.S, (int32_t) c.S,
                                      (int32_t) (c.P + 1), (int32_t) l, (int32_t) p, (int32_t) row,
                                      (int32_t) (row * c.Hk), (int32_t) (row * c.Hk * n), (int32_t) row,
                                      (int32_t) (row * c.H), (int32_t) (row * c.H * n), 1, (int32_t) c.H, (int32_t) (c.H * n) };
            std::fwrite(hdr, sizeof(int32_t), 19, f);
            const std::vector<float> * outs[6] = { &x.q, &x.k, &x.v, &x.g, &x.beta, &s0[(size_t) l] };
            for (const std::vector<float> * vec : outs) {
                std::fwrite(vec->data(), sizeof(float), vec->size(), f);
            }
            std::fwrite(keep.data(), sizeof(float), A, f);
            for (int64_t s = 0; s < n; ++s) {
                std::fwrite(keep.data() + A + (size_t) s * D, sizeof(float), D, f);
            }
            std::fclose(f);
            written++;
        }
    }
    std::fclose(fi);
    ggml_backend_free(g_be);
    std::printf("=== qs1 fake dumps: %d files in %s (3 layers x 4 passes, n 5, K 5, P 4, E6 format, CPU keep op)\n",
                written, dir);
    return 0;
}

// the timing graph of one layer: the keep op (kind 0, K = P + 1), the NS op (kind 1, K = 1) or the rp op (kind 2, form,
// n_acc k, fused V1), each followed by its committed-state cpy (and set_rows for rp), then the filler mat-vec of the
// layer's attention rows (src1 [6144, 5]); the filler output is expanded into the graph, so the order is the run order
static void build_time_layer(Live & L, const Cfg & c, int64_t n, ggml_tensor * w, int kind, int form, int64_t k, Rng & r) {
    Graph & g = L.g;
    const Call x = make_call(c, n, r);
    const std::vector<float> s0 = make_state(c, r);
    ggml_tensor * qt = mk3(g, x.q, c.S, c.Hk, n, 0);
    ggml_tensor * kt = mk3(g, x.k, c.S, c.Hk, n, 0);
    ggml_tensor * vt = mk3(g, x.v, c.S, c.H, n, 0);
    ggml_tensor * gt = mk3(g, x.g, 1, c.H, n, 0);
    ggml_tensor * bt = mk3(g, x.beta, 1, c.H, n, 0);
    ggml_tensor * st = mk3(g, s0, c.S, c.S, c.H, 0);
    const int64_t w1 = word_floats(c);
    const int64_t A = c.S * c.H * n, D = c.S * c.S * c.H, W = c.P * w1;
    ggml_tensor * out = nullptr;
    ggml_tensor * sr  = nullptr;
    ggml_tensor * cv  = nullptr;
    ggml_tensor * cd  = nullptr;
    ggml_tensor * cpy = nullptr;
    if (kind == 2) {
        const std::vector<float> bank = make_junk((size_t) (2 * W), r);
        ggml_tensor * bk = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, c.P * w1, 2);
        g.fsets.push_back({ bk, bank });
        ggml_tensor * ct = mk_ctrl(g, (int32_t) k, 0);
        out = ggml_gated_delta_net_rp(g.ctx, qt, kt, vt, gt, bt, st, bk, ct, (int) c.P);
        ((int32_t *) out->op_params)[1] = form;
        cv = ggml_view_1d(g.ctx, out, D, (size_t) (A * 4));
        cd = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, D);
        cpy = ggml_cpy(g.ctx, cv, cd);
        ggml_tensor * sv = ggml_view_2d(g.ctx, out, W, 1, (size_t) (W * 4), (size_t) ((A + D) * 4));
        ggml_tensor * idx = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I64, 1);
        g.i64sets.push_back({ idx, { 1 } });
        sr = ggml_set_rows(g.ctx, bk, sv, idx);
        ggml_build_forward_expand(g.gf, cpy);
        ggml_build_forward_expand(g.gf, sr);
    } else {
        out = ggml_gated_delta_net(g.ctx, qt, kt, vt, gt, bt, st, kind == 0 ? c.P + 1 : 1);
        cv = ggml_view_1d(g.ctx, out, D, (size_t) (A * 4));
        cd = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, D);
        cpy = ggml_cpy(g.ctx, cv, cd);
        ggml_build_forward_expand(g.gf, cpy);
    }
    ggml_tensor * av = ggml_view_2d(g.ctx, out, c.S * c.H, n, (size_t) (c.S * c.H * 4), 0);
    ggml_tensor * fl = ggml_mul_mat(g.ctx, w, av);
    ggml_build_forward_expand(g.gf, fl);
}

static double time_compute(Live & L) {
    const auto t0 = std::chrono::steady_clock::now();
    if (ggml_backend_graph_compute(g_be, L.g.gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "timed graph compute failed\n");
        std::exit(1);
    }
    ggml_backend_synchronize(g_be);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static void stats(std::vector<double> v, double & med, double & p10, double & p90) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    med = (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    p10 = v[(size_t) (0.1 * (double) (n - 1))];
    p90 = v[(size_t) (0.9 * (double) (n - 1))];
}

// 48 layers in one graph (layers = N), each with its own state, planes, bank and a q8_0 filler [6144, 40960] after it.
// Graphs: keep (K = 5 + cpy), NS (K = 1 + cpy), rp at n_acc 0..4 (fused V1) in both forms. 20 warm-ups, then rounds of
// 20 runs per graph in round-robin (10 rounds; 1 with --quick).
static int gpu_time(bool quick, int layers) {
    const Cfg c = { 128, 16, 48, 4, "128/16/48" };
    const int64_t n = 5, wr = 40960, wc = 6144;
    Graph W(64);
    std::vector<ggml_tensor *> wt((size_t) layers);
    for (int l = 0; l < layers; ++l) {
        wt[(size_t) l] = ggml_new_tensor_2d(W.ctx, GGML_TYPE_Q8_0, wc, wr);
    }
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(W.ctx, g_be);
    const size_t nbytes = ggml_nbytes(wt[0]);
    std::vector<uint8_t> blk(nbytes);
    Rng rw(31337ull);
    const ggml_fp16_t sc = ggml_fp32_to_fp16(0.01f);
    for (int l = 0; l < layers; ++l) {
        for (size_t b = 0; b < nbytes; b += 34) {
            std::memcpy(&blk[b], &sc, 2);
            for (size_t i = 0; i < 32; ++i) {
                blk[b + 2 + i] = (uint8_t) (rw.next() & 0xffu);
            }
        }
        ggml_backend_tensor_set(wt[(size_t) l], blk.data(), 0, nbytes);
    }

    struct Spec {
        std::string name;
        int kind;
        int form;
        int64_t k;
    };
    std::vector<Spec> specs = { { "keep", 0, 0, 0 }, { "NS", 1, 0, 0 } };
    for (int f = 0; f < 2; ++f) {
        for (int64_t k = 0; k < 5; ++k) {
            specs.push_back({ "rp_f" + std::to_string(f) + "_n" + std::to_string(k), 2, f, k });
        }
    }
    std::vector<std::unique_ptr<Live>> G;
    for (const Spec & s : specs) {
        G.push_back(std::unique_ptr<Live>(new Live(4096)));
        Live & L = *G.back();
        Rng r(4000ull + (uint64_t) G.size());
        for (int l = 0; l < layers; ++l) {
            build_time_layer(L, c, n, wt[(size_t) l], s.kind, s.form, s.k, r);
        }
        L.alloc();
    }
    const int rounds = quick ? 1 : 10;
    for (auto & L : G) {
        for (int i = 0; i < 20; ++i) {
            time_compute(*L);
        }
    }
    std::vector<std::vector<double>> samples(G.size());
    for (int rd = 0; rd < rounds; ++rd) {
        for (size_t gi = 0; gi < G.size(); ++gi) {
            for (int i = 0; i < 20; ++i) {
                samples[gi].push_back(time_compute(*G[gi]));
            }
        }
    }
    std::vector<double> med(G.size()), p10(G.size()), p90(G.size());
    for (size_t gi = 0; gi < G.size(); ++gi) {
        stats(samples[gi], med[gi], p10[gi], p90[gi]);
    }
    std::ostringstream js;
    js << "{\"header\": \"" << QS1_HEADER << "\", \"mode\": \"gpu-time\", \"backend\": \"" << (g_rocm ? "rocm" : "cpu")
       << "\", \"layers\": " << layers << ", \"quick\": " << jb(quick) << ", \"rounds\": " << rounds
       << ", \"warmups\": 20, \"runs_per_round\": 20, \"filler\": \"q8_0 [6144, 40960]\", \"graphs\": {";
    for (size_t gi = 0; gi < G.size(); ++gi) {
        js << (gi ? ", " : "") << "\"" << specs[gi].name << "\": {\"median_ms\": " << fmt_ms(med[gi]) << ", \"p10_ms\": "
           << fmt_ms(p10[gi]) << ", \"p90_ms\": " << fmt_ms(p90[gi]) << "}";
    }
    js << "}}\n";
    FILE * fo = std::fopen("time.json", "w");
    if (fo == nullptr) {
        std::fprintf(stderr, "cannot write time.json\n");
        return 1;
    }
    std::fputs(js.str().c_str(), fo);
    std::fclose(fo);
    for (size_t gi = 0; gi < G.size(); ++gi) {
        std::printf("  %-10s median %s ms  p10 %s  p90 %s\n", specs[gi].name.c_str(), fmt_ms(med[gi]).c_str(),
                    fmt_ms(p10[gi]).c_str(), fmt_ms(p90[gi]).c_str());
    }
    std::printf("=== qs1 gpu-time (%s, layers %d, rounds %d): wrote time.json\n", g_rocm ? "rocm" : "cpu", layers, rounds);
    ggml_backend_buffer_free(wbuf);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "--op-names") == 0) {
        return op_names(argv[2]);
    }
    bool do_selftest = false, do_flip = false, do_eq = false, do_time = false, quick = false;
    const char * dumps = nullptr;
    const char * fake = nullptr;
    const char * backend = "rocm";
    int layers = 48;
    for (int i = 1; i < argc; ++i) {
        const char * a = argv[i];
        const bool has_next = i + 1 < argc;
        if (std::strcmp(a, "--cpu-selftest") == 0) {
            do_selftest = true;
        } else if (std::strcmp(a, "--config") == 0 && has_next) {
            g_only = argv[++i];
        } else if (std::strcmp(a, "--plant-flip") == 0) {
            do_flip = true;
        } else if (std::strcmp(a, "--gpu-equal") == 0) {
            do_eq = true;
        } else if (std::strcmp(a, "--gpu-time") == 0) {
            do_time = true;
        } else if (std::strcmp(a, "--quick") == 0) {
            quick = true;
        } else if (std::strcmp(a, "--dumps") == 0 && has_next) {
            dumps = argv[++i];
        } else if (std::strcmp(a, "--make-fake-dumps") == 0 && has_next) {
            fake = argv[++i];
        } else if (std::strcmp(a, "--layers") == 0 && has_next) {
            layers = std::atoi(argv[++i]);
        } else if (std::strcmp(a, "--backend") == 0 && has_next) {
            backend = argv[++i];
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", a);
            return 2;
        }
    }
    if (std::strcmp(backend, "cpu") != 0 && std::strcmp(backend, "rocm") != 0) {
        std::fprintf(stderr, "--backend must be cpu or rocm\n");
        return 2;
    }
    if (fake != nullptr) {
        return make_fake_dumps(fake);
    }
    if (do_flip) {
        return plant_flip();
    }
    if (do_selftest) {
        return selftest();
    }
    if (do_eq || do_time) {
        g_rocm = std::strcmp(backend, "rocm") == 0;
        if (g_rocm) {
#ifdef GGML_USE_HIP
            g_be = ggml_backend_cuda_init(0);
#else
            std::fprintf(stderr, "--backend rocm: this build has no HIP backend\n");
            return 2;
#endif
        } else {
            g_be = ggml_backend_cpu_init();
            int nth = (int) std::thread::hardware_concurrency();
            ggml_backend_cpu_set_n_threads(g_be, nth > 0 ? std::min(nth, 16) : 4);
        }
        if (g_be == nullptr) {
            std::fprintf(stderr, "backend init failed\n");
            return 2;
        }
        const int rc = do_eq ? gpu_equal(dumps, quick) : gpu_time(quick, layers);
        ggml_backend_free(g_be);
        return rc;
    }
    std::fprintf(stderr, "usage: test-qs1-gdn --op-names <lib> | --cpu-selftest [--config NAME] | --plant-flip |\n"
                         "       --gpu-equal [--dumps DIR] [--quick] [--backend cpu|rocm] |\n"
                         "       --gpu-time [--quick] [--layers N] [--backend cpu|rocm] | --make-fake-dumps DIR\n");
    return 2;
}
