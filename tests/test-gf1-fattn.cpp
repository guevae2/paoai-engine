// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// GF1 test program (spec gf1 D5) = the KV1 proof program (spec kv1 C4; ggml + ROCm only) + the tp4 timing hooks. It builds the flash-attention graph the way
// llm_graph_context::build_attn_mha does (src/llama-graph.cpp:2682-2686 permutes, :2707 ggml_flash_attn_ext,
// :2717 ggml_prec_set_acc F32) on K/V views shaped like llama_kv_cache::get_k (src/llama-kv-cache.cpp:1394-1412)
// and get_v (:1414-1440, non-transposed V): q8_0 cache tensors of 32768 cells, view [D, hkv, n_kv, 1] with
// nb1 = row(D) (one head), nb2 = row(D*hkv) (one cell), offset 0. The f16 mask has n_kv cells and ne1 rows (the graph
// builds it unpadded, src/llama-graph.cpp:31-45), 0 for visible cells and -inf for the rest.
// It runs on the ROCm0 device and prints, per case, the sha256 of the f32 output bytes.
// Usage: test-gf1-fattn            (no arguments: KV1's 54 cases in their order, then the GF1 cases; fixed seeds)
//        TP_CASE="D,hq,hkv,ne1,nkv" test-gf1-fattn: that one case only; GF1_REPEAT=n: n graph repeats (timing)
// Output: "case <id> D <D> heads <h>/<hkv> ne1 <n> n_kv <k> sha256 <hex>" per case, then "done <N> cases".
// The baseline and KV1 kernel names per case come from rocprofv3 --kernel-trace, not from this program.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

const int64_t KV_CELLS = 32768; // the cache size of the real run (-c 32768)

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

struct kv1_case {
    std::string id;
    int64_t D;    // head dim (K and V)
    int64_t hq;   // query heads
    int64_t hkv;  // KV heads
    int64_t ne1;  // query columns (tokens in the batch)
    int64_t n_kv; // KV cells in the view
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

// Runs one case. Returns false (and says why on stderr) on any backend or allocation failure.
bool run_case(ggml_backend_t be, const kv1_case & c, uint64_t seed, std::string & sha_out) {
    const int64_t D        = c.D;
    const int64_t n_embd_k = D * c.hkv; // hparams.n_embd_k_gqa
    if (D % 32 != 0 || c.n_kv < c.ne1 || c.n_kv > KV_CELLS) {
        std::fprintf(stderr, "FAIL: case %s has a bad shape\n", c.id.c_str());
        return false;
    }

    ggml_init_params ip = { /*.mem_size   =*/ 4u * 1024u * 1024u, /*.mem_buffer =*/ nullptr, /*.no_alloc   =*/ true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        return false;
    }

    // the cache tensors: [n_embd_gqa, kv_size] q8_0 (llama_kv_cache layers[il].k / .v)
    ggml_tensor * kc   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n_embd_k, KV_CELLS);
    ggml_tensor * vc   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n_embd_k, KV_CELLS);
    ggml_tensor * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, c.hq, c.ne1, 1);
    ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.n_kv, c.ne1, 1, 1);

    // get_k (llama-kv-cache.cpp:1406-1411) and get_v (:1429-1438), ns = 1, s0 = 0
    const size_t row_d    = ggml_row_size(GGML_TYPE_Q8_0, D);
    const size_t row_gqa  = ggml_row_size(GGML_TYPE_Q8_0, n_embd_k);
    const size_t row_cell = ggml_row_size(GGML_TYPE_Q8_0, n_embd_k * KV_CELLS);
    ggml_tensor * k = ggml_view_4d(ctx, kc, D, c.hkv, c.n_kv, 1, row_d, row_gqa, row_cell, 0);
    ggml_tensor * v = ggml_view_4d(ctx, vc, D, c.hkv, c.n_kv, 1, row_d, row_gqa, row_cell, 0);

    // build_attn_mha (llama-graph.cpp:2682-2686, :2707, :2717)
    ggml_tensor * qp = ggml_permute(ctx, q, 0, 2, 1, 3);
    ggml_tensor * kp = ggml_permute(ctx, k, 0, 2, 1, 3);
    ggml_tensor * vp = ggml_permute(ctx, v, 0, 2, 1, 3);
    const float kq_scale = 1.0f / std::sqrt((float) D);
    ggml_tensor * out = ggml_flash_attn_ext(ctx, qp, kp, vp, mask, kq_scale, 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) {
        std::fprintf(stderr, "FAIL: case %s: tensor allocation on ROCm0 failed\n", c.id.c_str());
        ggml_free(ctx);
        return false;
    }

    // inputs: fixed seeds per tensor
    std::vector<uint8_t> kbytes(ggml_nbytes(kc));
    std::vector<uint8_t> vbytes(ggml_nbytes(vc));
    rng_t rk(seed * 4 + 1), rv(seed * 4 + 2), rq(seed * 4 + 3);
    fill_q8_0(kbytes, rk);
    fill_q8_0(vbytes, rv);
    ggml_backend_tensor_set(kc, kbytes.data(), 0, kbytes.size());
    ggml_backend_tensor_set(vc, vbytes.data(), 0, vbytes.size());

    std::vector<float> qf((size_t) (D * c.hq * c.ne1));
    for (float & x : qf) {
        x = (float) ((int) (rq.next() % 2001u) - 1000) * 0.001f;
    }
    ggml_backend_tensor_set(q, qf.data(), 0, qf.size() * sizeof(float));

    // causal-style mask: token t sees cells 0 .. n_kv - ne1 + t; the rest are -inf
    std::vector<ggml_fp16_t> mf((size_t) (c.n_kv * c.ne1));
    const ggml_fp16_t f16_visible = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t f16_hidden  = ggml_fp32_to_fp16(-INFINITY);
    for (int64_t t = 0; t < c.ne1; ++t) {
        for (int64_t cell = 0; cell < c.n_kv; ++cell) {
            mf[(size_t) (t * c.n_kv + cell)] = cell <= c.n_kv - c.ne1 + t ? f16_visible : f16_hidden;
        }
    }
    ggml_backend_tensor_set(mask, mf.data(), 0, mf.size() * sizeof(ggml_fp16_t));

    // PaoAI GF1 (tp4 hook): GF1_REPEAT graph repeats for timing (default 1); the output is that of the last repeat
    static const int rep = getenv("GF1_REPEAT") ? atoi(getenv("GF1_REPEAT")) : 1;
    ggml_status st = GGML_STATUS_SUCCESS;
    for (int r = 0; r < rep && st == GGML_STATUS_SUCCESS; ++r) {
        st = ggml_backend_graph_compute(be, gf);
    }
    if (st != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "FAIL: case %s: graph compute status %d\n", c.id.c_str(), (int) st);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }

    std::vector<uint8_t> ob(ggml_nbytes(out));
    ggml_backend_tensor_get(out, ob.data(), 0, ob.size());
    sha_out = sha256_hex(ob.data(), ob.size());

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

} // namespace

int main() {
    std::vector<kv1_case> cases;

    // TARGET: D 256, 24 query heads / 4 KV heads (gqa 6, the 27B), 3..8 columns, n_kv in {256, 1024, 8448, 10240, 32000}
    const int64_t target_kv[5] = { 256, 1024, 8448, 10240, 32000 };
    for (int64_t ne1 = 3; ne1 <= 8; ++ne1) {
        for (int64_t nkv : target_kv) {
            cases.push_back({ "T-ne" + std::to_string(ne1) + "-kv" + std::to_string(nkv), 256, 24, 4, ne1, nkv });
        }
    }

    // UNCHANGED: must give the same sha with the switch on and off (the kernel or the copy is not touched)
    cases.push_back({ "U-d256-g6-ne1-1-kv1024",  256, 24, 4, 1, 1024 }); // TILE q8 already (ne1 == 1)
    cases.push_back({ "U-d256-g6-ne1-2-kv1024",  256, 24, 4, 2, 1024 }); // VEC (reads q8_0, quantizes Q)
    cases.push_back({ "U-d256-g8-ne1-3-kv1024",  256, 16, 2, 3, 1024 }); // gqa 8: gqa % 4 == 0, never widened
    cases.push_back({ "U-d256-g8-ne1-5-kv1024",  256, 16, 2, 5, 1024 });
    cases.push_back({ "U-d256-g8-ne1-8-kv1024",  256, 16, 2, 8, 1024 });
    cases.push_back({ "U-d128-g8-ne1-1-kv1024",  128, 32, 4, 1, 1024 });
    cases.push_back({ "U-d128-g8-ne1-5-kv1024",  128, 32, 4, 5, 1024 }); // MMA baseline (not TILE)
    cases.push_back({ "U-d128-g8-ne1-8-kv1024",  128, 32, 4, 8, 1024 });
    cases.push_back({ "U-d64-g4-ne1-1-kv1024",    64, 16, 4, 1, 1024 });
    cases.push_back({ "U-d64-g4-ne1-5-kv1024",    64, 16, 4, 5, 1024 }); // MMA baseline (not TILE)
    cases.push_back({ "U-d64-g4-ne1-8-kv1024",    64, 16, 4, 8, 1024 });
    cases.push_back({ "U-d256-g6-ne1-5-kv1000",  256, 24, 4, 5, 1000 }); // 1000 % 256 != 0: gqa_opt off
    // PaoAI KV1-S5 (code review KVC-5): the UNCHANGED guards again above the 6144 cut, and both sides of the cut
    cases.push_back({ "U-d256-g6-ne1-1-kv8448",  256, 24, 4, 1, 8448 });  // TILE q8 already (ne1 == 1)
    cases.push_back({ "U-d256-g6-ne1-2-kv8448",  256, 24, 4, 2, 8448 });  // VEC
    cases.push_back({ "U-d256-g6-ne1-9-kv8448",  256, 24, 4, 9, 8448 });  // above the 8-column limit
    cases.push_back({ "U-d256-g6-ne1-16-kv8448", 256, 24, 4, 16, 8448 });
    cases.push_back({ "U-d256-g8-ne1-3-kv8448",  256, 16, 2, 3, 8448 });  // gqa 8: the <4,8> hazard (KVR-2)
    cases.push_back({ "U-d256-g8-ne1-5-kv8448",  256, 16, 2, 5, 8448 });
    cases.push_back({ "U-d256-g8-ne1-8-kv8448",  256, 16, 2, 8, 8448 });
    cases.push_back({ "U-d128-g8-ne1-5-kv8448",  128, 32, 4, 5, 8448 });
    cases.push_back({ "U-d64-g4-ne1-5-kv8448",    64, 16, 4, 5, 8448 });
    cases.push_back({ "U-d256-g6-ne1-5-kv8000",  256, 24, 4, 5, 8000 });  // 8000 % 256 != 0: gqa_opt off
    cases.push_back({ "E-ne5-kv5888",            256, 24, 4, 5, 5888 });  // last size below the cut: old path
    cases.push_back({ "E-ne5-kv6144",            256, 24, 4, 5, 6144 });  // first size at the cut: new path

    // PaoAI GF1 (spec gf1 D5): n_q 3 and 5 at the cut and above (the exact-width domain: gqa 6, 3 or 5 columns, >= 6144 cells),
    // and one gqa-2 case (8 / 4 heads, n_q 5: KV1's path, never the exact width)
    for (int64_t ne1 : { 3, 5 }) {
        for (int64_t nkv : { 6144, 8448, 10240, 16384, 32000 }) {
            cases.push_back({ "G-ne" + std::to_string(ne1) + "-kv" + std::to_string(nkv), 256, 24, 4, ne1, nkv });
        }
    }
    cases.push_back({ "G-d256-g2-ne5-kv8448", 256, 8, 4, 5, 8448 });

    // PaoAI GF1 (tp4 hook): TP_CASE="D,hq,hkv,ne1,nkv" runs that one case only (one process per case)
    if (const char * tc = getenv("TP_CASE")) {
        long long D = 0, hq = 0, hkv = 0, n1 = 0, nkv = 0;
        if (std::sscanf(tc, "%lld,%lld,%lld,%lld,%lld", &D, &hq, &hkv, &n1, &nkv) != 5) {
            std::fprintf(stderr, "FAIL: TP_CASE must be D,hq,hkv,ne1,nkv\n");
            return 2;
        }
        cases.clear();
        cases.push_back({ std::string("P-") + tc, D, hq, hkv, n1, nkv });
    }

    ggml_backend_t be = ggml_backend_init_by_name("ROCm0", nullptr);
    if (!be) {
        std::fprintf(stderr, "FAIL: ROCm0 device not found (ggml_backend_init_by_name); no run\n");
        return 2;
    }
    std::fprintf(stderr, "backend %s · device %s\n", ggml_backend_name(be), // PaoAI KV1-S5 (KVC-6)
                 ggml_backend_dev_description(ggml_backend_get_device(be)));

    size_t n_ok = 0;
    for (size_t i = 0; i < cases.size(); ++i) {
        const kv1_case & c = cases[i];
        std::string sha;
        const uint64_t seed = 0x4b5631ULL * 1000u + (uint64_t) i; // fixed per case index
        if (!run_case(be, c, seed, sha)) {
            std::fprintf(stderr, "FAIL: case %s\n", c.id.c_str());
            ggml_backend_free(be);
            return 1;
        }
        std::printf("case %s D %lld heads %lld/%lld ne1 %lld n_kv %lld sha256 %s\n", c.id.c_str(), (long long) c.D,
                    (long long) c.hq, (long long) c.hkv, (long long) c.ne1, (long long) c.n_kv, sha.c_str());
        std::fflush(stdout);
        n_ok++;
    }
    std::printf("done %zu of %zu cases\n", n_ok, cases.size()); // PaoAI KV1-S5 (KVC-6)
    ggml_backend_free(be);
    return 0;
}
