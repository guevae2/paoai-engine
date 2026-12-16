// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// PaoAI LW2: copy of test-lw2p-fattn.cpp (amend A2-1): the layout guard allows T 1..8; LW2_THREADS sets the CPU thread count (CPU check only).
// LW2P probe program (spec LW2P r2 sec 3 P2), from test-gf1-fattn.cpp: the graph shape of llm_graph_context::build_attn_mha
// (test-gf1-fattn.cpp:2-8) on the K/V views of llama_kv_cache (get_k / get_v), plus the query layouts of the probe:
//   plain : q [D, hq, T] as today (the anchor, arm R0)
//   p30   : F1 pack. q reshaped to [D, 30, hkv, 1] (row r = t + 5 * g), mask [nkv, 5] tiled to [nkv, 30] in the graph,
//           output permuted back to the plain layout [D, hq, T]
//   p15x2 : 8 virtual heads (vh = 2 * h + j / 3 for q head 6 * h + j), 15 rows each (row i = (j % 3) * 5 + t), mask tiled
//           to [nkv, 15], output permuted back to the plain layout
// The f16 cache holds the host-dequantized values of the SAME q8_0 bytes, half(d * q), so every arm computes the same
// function and the plain q8_0 arm (R0) is the one reference. The mask is token-dependent: cell c is hidden for token t
// when (7 * c + t) % 16 == 0 or c > depth + t, with depth = nkv - T.
// Env: TP_CASE="D,hq,hkv,ne1,nkv" (default 256,24,4,5,8448); TP_KV=q8_0|f16; TP_LAYOUT=plain|p30|p15x2;
//      TP_BACKEND=ROCm0|CPU (default ROCm0; CPU is for the layout math check only); TP_ARM=<label> (default <layout>-<kv>);
//      TP_OUT_DIR=<dir> (default .); LW2P_REPEAT=n (graph repeats; the output is the last repeat's).
// Output: a "case" line, an "out arm=... sha256=<hex>" line, the plain-layout f32 output in out-<arm>-<nkv>.f32
// (d fastest, then head, then token), then "done 1 of 1 cases". Exit 0 ok, 1 run failure, 2 usage or backend failure.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h" // PaoAI LW2

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

const int64_t KV_CELLS = 65792;         // LW2P P2: 257 x 256 cells (the cache size of the probe)
const uint64_t LW2P_SEED = 0x4c5732ULL; // one fixed seed: the same q8_0 bytes, q and mask in every arm

// SHA-256 (FIPS 180-4), self-contained, over the whole message in memory.
const uint32_t K256[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

inline uint32_t rotr32(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

std::string sha256_hex(const uint8_t * msg, size_t len) {
    uint32_t h[8] = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
    std::vector<uint8_t> m(msg, msg + len);
    const uint64_t bitlen = (uint64_t) len * 8u;
    m.push_back(0x80);
    while (m.size() % 64 != 56) {
        m.push_back(0);
    }
    for (int i = 7; i >= 0; --i) {
        m.push_back((uint8_t) (bitlen >> (8 * i)));
    }
    for (size_t off = 0; off < m.size(); off += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t) m[off + 4 * i] << 24) | ((uint32_t) m[off + 4 * i + 1] << 16) |
                   ((uint32_t) m[off + 4 * i + 2] << 8) | (uint32_t) m[off + 4 * i + 3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1  = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch  = (e & f) ^ (~e & g);
            const uint32_t t1  = hh + S1 + ch + K256[i] + w[i];
            const uint32_t S0  = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2  = S0 + maj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    std::string out;
    char buf[3];
    for (int i = 0; i < 8; ++i) {
        for (int j = 3; j >= 0; --j) {
            std::snprintf(buf, sizeof(buf), "%02x", (unsigned) ((h[i] >> (8 * j)) & 0xffu));
            out += buf;
        }
    }
    return out;
}

// xorshift64* with a fixed seed: the same bytes on every run of this binary.
struct rng_t {
    uint64_t s;
    explicit rng_t(uint64_t seed) : s(seed ? seed : 1) {}
    uint32_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return (uint32_t) ((s * 2685821657736338717ULL) >> 32);
    }
};

// one q8_0 block = 2 bytes f16 scale + 32 int8 (block_q8_0, 34 bytes); random small scale, random quants
void fill_q8_0(std::vector<uint8_t> & bytes, rng_t & rng) {
    for (size_t off = 0; off + 34 <= bytes.size(); off += 34) {
        const float d = 0.002f + (float) (rng.next() % 1000u) * 0.000018f;
        const ggml_fp16_t hd = ggml_fp32_to_fp16(d);
        std::memcpy(&bytes[off], &hd, sizeof(hd));
        for (int i = 0; i < 32; ++i) {
            bytes[off + 2 + i] = (uint8_t) (int8_t) ((int) (rng.next() % 255u) - 127);
        }
    }
}

// f16 cache = half(d * q) of each element of the same q8_0 bytes (block: 2-byte f16 scale d, then 32 int8 q)
void dequant_q8_0_to_f16(const std::vector<uint8_t> & q8, std::vector<ggml_fp16_t> & f16) {
    const size_t nblk = q8.size() / 34;
    f16.assign(nblk * 32, 0);
    for (size_t b = 0; b < nblk; ++b) {
        ggml_fp16_t hd;
        std::memcpy(&hd, &q8[b * 34], sizeof(hd));
        const float d = ggml_fp16_to_fp32(hd);
        for (int i = 0; i < 32; ++i) {
            const int8_t q = (int8_t) q8[b * 34 + 2 + i];
            f16[b * 32 + i] = ggml_fp32_to_fp16(d * (float) q); // d * q is exact in f32; one rounding to f16
        }
    }
}

struct lw2p_case {
    int64_t     D, hq, hkv, T, nkv;
    std::string kv;     // q8_0 | f16
    std::string layout; // plain | p30 | p15x2
    std::string arm;    // label used in the output file name
};

// Runs one arm. Writes out-<arm>-<nkv>.f32 into outdir; sha_out = sha256 of the plain-layout f32 bytes.
bool run_case(ggml_backend_t be, const lw2p_case & c, int rep, const std::string & outdir, std::string & sha_out, size_t & bytes_out) {
    const int64_t D = c.D, T = c.T, hq = c.hq, hkv = c.hkv, nkv = c.nkv;
    const int64_t gqa = hq / hkv;
    if (D % 32 != 0 || hkv <= 0 || hq % hkv != 0 || T < 1 || nkv < T || nkv > KV_CELLS) {
        std::fprintf(stderr, "FAIL: bad shape D %lld hq %lld hkv %lld T %lld nkv %lld\n", (long long) D, (long long) hq,
                     (long long) hkv, (long long) T, (long long) nkv);
        return false;
    }
    if (c.layout != "plain" && (gqa != 6 || T < 1 || T > 8 || hkv != 4)) { // PaoAI LW2: T 1..8 (amend A2-1)
        std::fprintf(stderr, "FAIL: layout %s needs GQA 6, 1-8 tokens and 4 KV heads (the 27B shape)\n", c.layout.c_str()); // PaoAI LW2
        return false;
    }
    const bool q8 = c.kv == "q8_0";
    const ggml_type kt = q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;

    ggml_init_params ip = { /*.mem_size   =*/ 16u * 1024u * 1024u, /*.mem_buffer =*/ nullptr, /*.no_alloc   =*/ true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        return false;
    }

    const int64_t n_embd_k = D * hkv; // hparams.n_embd_k_gqa
    ggml_tensor * kc   = ggml_new_tensor_2d(ctx, kt, n_embd_k, KV_CELLS);
    ggml_tensor * vc   = ggml_new_tensor_2d(ctx, kt, n_embd_k, KV_CELLS);
    ggml_tensor * q    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, hq, T);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, nkv, T);

    // get_k / get_v views (test-gf1-fattn.cpp:145-149): nb1 = one head, nb2 = one cell, offset 0
    const size_t row_d    = ggml_row_size(kt, D);
    const size_t row_gqa  = ggml_row_size(kt, n_embd_k);
    const size_t row_cell = ggml_row_size(kt, n_embd_k * KV_CELLS);
    ggml_tensor * k  = ggml_view_4d(ctx, kc, D, hkv, nkv, 1, row_d, row_gqa, row_cell, 0);
    ggml_tensor * v  = ggml_view_4d(ctx, vc, D, hkv, nkv, 1, row_d, row_gqa, row_cell, 0);
    ggml_tensor * kp = ggml_permute(ctx, k, 0, 2, 1, 3); // [D, nkv, hkv]
    ggml_tensor * vp = ggml_permute(ctx, v, 0, 2, 1, 3);
    const float kq_scale = 1.0f / std::sqrt((float) D);

    ggml_tensor * qin = nullptr; // the query tensor the flash-attention op reads
    ggml_tensor * msk = nullptr; // its mask
    ggml_tensor * fa  = nullptr; // the flash-attention op
    ggml_tensor * fin = nullptr; // the arm's output, plain layout [D, hq, T] (contiguous)
    if (c.layout == "plain") {
        qin = ggml_permute(ctx, q, 0, 2, 1, 3); // [D, T, hq] (test-gf1-fattn.cpp:152)
        msk = mask;
        fa  = ggml_flash_attn_ext(ctx, qin, kp, vp, msk, kq_scale, 0.0f, 0.0f);
        fin = fa;
    } else if (c.layout == "p30") {
        ggml_tensor * qa = ggml_reshape_4d(ctx, q, D, gqa, hkv, T);           // [D, g, kvh, t]: h = g + gqa * kvh
        ggml_tensor * qr = ggml_cont(ctx, ggml_permute(ctx, qa, 0, 2, 3, 1)); // [D, t, g, kvh]
        qin = ggml_reshape_4d(ctx, qr, D, T * gqa, hkv, 1);                   // [D, 30, hkv, 1]: row r = t + T * g
        msk = ggml_repeat_4d(ctx, mask, nkv, T * gqa, 1, 1);                  // row r has the mask of token r mod T
        fa  = ggml_flash_attn_ext(ctx, qin, kp, vp, msk, kq_scale, 0.0f, 0.0f); // [D, hkv, 30]
        ggml_tensor * fr = ggml_reshape_4d(ctx, fa, D, hkv, T, gqa);          // [D, kvh, t, g]
        fin = ggml_cont(ctx, ggml_permute(ctx, fr, 0, 2, 3, 1));              // [D, g, kvh, t] = plain layout
    } else { // p15x2
        ggml_tensor * qa = ggml_reshape_4d(ctx, q, D, gqa / 2, 2 * hkv, T);   // [D, jm, vh, t]: h = jm + 3 * vh
        ggml_tensor * qr = ggml_cont(ctx, ggml_permute(ctx, qa, 0, 2, 3, 1)); // [D, t, jm, vh]
        qin = ggml_reshape_4d(ctx, qr, D, T * (gqa / 2), 2 * hkv, 1);         // [D, 15, 8, 1]: row i = t + 5 * jm
        msk = ggml_repeat_4d(ctx, mask, nkv, T * (gqa / 2), 1, 1);            // row i has the mask of token i mod 5
        fa  = ggml_flash_attn_ext(ctx, qin, kp, vp, msk, kq_scale, 0.0f, 0.0f); // [D, 2 * hkv, 15]
        ggml_tensor * fr = ggml_reshape_4d(ctx, fa, D, 2 * hkv, T, gqa / 2);  // [D, vh, t, jm]
        fin = ggml_cont(ctx, ggml_permute(ctx, fr, 0, 2, 3, 1));              // [D, jm, vh, t] = plain layout
    }
    ggml_prec_set_acc(fa, GGML_PREC_F32); // as build_attn_mha (llama-graph.cpp:2717)

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, fin);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) {
        std::fprintf(stderr, "FAIL: arm %s: tensor allocation failed\n", c.arm.c_str());
        ggml_free(ctx);
        return false;
    }

    // inputs: the q8_0 bytes of K and V (fixed seeds); the f16 cache is the dequantized copy of those same bytes
    const size_t nblk = (size_t) (n_embd_k * KV_CELLS / 32);
    std::vector<uint8_t> kq8(nblk * 34), vq8(nblk * 34);
    rng_t rk(LW2P_SEED * 4 + 1), rv(LW2P_SEED * 4 + 2), rq(LW2P_SEED * 4 + 3);
    fill_q8_0(kq8, rk);
    fill_q8_0(vq8, rv);
    if (q8) {
        ggml_backend_tensor_set(kc, kq8.data(), 0, kq8.size());
        ggml_backend_tensor_set(vc, vq8.data(), 0, vq8.size());
    } else {
        std::vector<ggml_fp16_t> kf, vf;
        dequant_q8_0_to_f16(kq8, kf);
        dequant_q8_0_to_f16(vq8, vf);
        ggml_backend_tensor_set(kc, kf.data(), 0, kf.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(vc, vf.data(), 0, vf.size() * sizeof(ggml_fp16_t));
    }

    std::vector<float> qf((size_t) (D * hq * T));
    for (float & x : qf) {
        x = (float) ((int) (rq.next() % 2001u) - 1000) * 0.001f;
    }
    ggml_backend_tensor_set(q, qf.data(), 0, qf.size() * sizeof(float));

    // token-dependent mask: cell c hidden for token t when (7c + t) % 16 == 0 or c > depth + t (depth = nkv - T)
    std::vector<ggml_fp16_t> mf((size_t) (nkv * T));
    const ggml_fp16_t f16_visible = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t f16_hidden  = ggml_fp32_to_fp16(-INFINITY);
    const int64_t depth = nkv - T;
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t cell = 0; cell < nkv; ++cell) {
            const bool hide = ((7 * cell + t) % 16 == 0) || (cell > depth + t);
            mf[(size_t) (t * nkv + cell)] = hide ? f16_hidden : f16_visible;
        }
    }
    ggml_backend_tensor_set(mask, mf.data(), 0, mf.size() * sizeof(ggml_fp16_t));

    ggml_status st = GGML_STATUS_SUCCESS;
    for (int r = 0; r < rep && st == GGML_STATUS_SUCCESS; ++r) {
        st = ggml_backend_graph_compute(be, gf);
    }
    if (st != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "FAIL: arm %s: graph compute status %d\n", c.arm.c_str(), (int) st);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }

    std::vector<uint8_t> ob(ggml_nbytes(fin));
    ggml_backend_tensor_get(fin, ob.data(), 0, ob.size());
    const std::string path = outdir + "/out-" + c.arm + "-" + std::to_string((long long) nkv) + ".f32";
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f || std::fwrite(ob.data(), 1, ob.size(), f) != ob.size()) {
        std::fprintf(stderr, "FAIL: cannot write %s\n", path.c_str());
        if (f) std::fclose(f);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }
    std::fclose(f);
    sha_out   = sha256_hex(ob.data(), ob.size());
    bytes_out = ob.size();

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

} // namespace

int main() {
    lw2p_case c;
    c.D = 256; c.hq = 24; c.hkv = 4; c.T = 5; c.nkv = 8448;
    const char * tc = std::getenv("TP_CASE");
    if (tc) {
        long long D = 0, hq = 0, hkv = 0, T = 0, nkv = 0;
        if (std::sscanf(tc, "%lld,%lld,%lld,%lld,%lld", &D, &hq, &hkv, &T, &nkv) != 5) {
            std::fprintf(stderr, "FAIL: TP_CASE must be D,hq,hkv,ne1,nkv\n");
            return 2;
        }
        c.D = D; c.hq = hq; c.hkv = hkv; c.T = T; c.nkv = nkv;
    }
    const char * tkv = std::getenv("TP_KV");
    c.kv = tkv ? tkv : "q8_0";
    const char * tl = std::getenv("TP_LAYOUT");
    c.layout = tl ? tl : "plain";
    const char * tb = std::getenv("TP_BACKEND");
    const std::string backend = tb ? tb : "ROCm0";
    if ((c.kv != "q8_0" && c.kv != "f16") || (c.layout != "plain" && c.layout != "p30" && c.layout != "p15x2") ||
        (backend != "ROCm0" && backend != "CPU")) {
        std::fprintf(stderr, "FAIL: TP_KV must be q8_0|f16, TP_LAYOUT plain|p30|p15x2, TP_BACKEND ROCm0|CPU\n");
        return 2;
    }
    const char * ta = std::getenv("TP_ARM");
    c.arm = ta ? ta : (c.layout + "-" + c.kv);
    const char * tr = std::getenv("LW2P_REPEAT");
    int rep = tr ? std::atoi(tr) : 1;
    if (rep < 1) {
        rep = 1;
    }
    const char * to = std::getenv("TP_OUT_DIR");
    const std::string outdir = to ? to : ".";

    ggml_backend_t be = ggml_backend_init_by_name(backend.c_str(), nullptr);
    if (!be) {
        std::fprintf(stderr, "FAIL: backend %s not found (ggml_backend_init_by_name); no run\n", backend.c_str());
        return 2;
    }
    const char * tth = std::getenv("LW2_THREADS"); // PaoAI LW2: CPU check only (amend A1-1: the T=1 bar is at one thread); unset = default
    if (tth && backend == "CPU") {                 // PaoAI LW2
        ggml_backend_cpu_set_n_threads(be, std::atoi(tth)); // PaoAI LW2
    }                                              // PaoAI LW2
    std::fprintf(stderr, "backend %s · device %s\n", ggml_backend_name(be), ggml_backend_dev_description(ggml_backend_get_device(be)));

    std::string sha;
    size_t bytes = 0;
    if (!run_case(be, c, rep, outdir, sha, bytes)) {
        std::fprintf(stderr, "FAIL: arm %s\n", c.arm.c_str());
        ggml_backend_free(be);
        return 1;
    }
    std::printf("case %s layout %s kv %s D %lld heads %lld/%lld ne1 %lld n_kv %lld repeat %d backend %s\n", c.arm.c_str(),
                c.layout.c_str(), c.kv.c_str(), (long long) c.D, (long long) c.hq, (long long) c.hkv, (long long) c.T,
                (long long) c.nkv, rep, backend.c_str());
    std::printf("out arm=%s layout=%s kv=%s nkv=%lld bytes=%zu sha256=%s\n", c.arm.c_str(), c.layout.c_str(), c.kv.c_str(),
                (long long) c.nkv, bytes, sha.c_str());
    std::printf("done 1 of 1 cases\n");
    std::fflush(stdout);
    ggml_backend_free(be);
    return 0;
}
