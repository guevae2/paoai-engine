// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// Mini-spec FK (roadmap § 6l-E.19.41): P18's turned 4-bit FFN path on the graphics chip. Our own code.
//   FK-F3 k_pfk_words: one thread a group of 32: the input (plain, or SwiGLU of gate and up by the engine's own silu), the 32-wide turn
//         (butterflies h = 1 to 16, then the 32-bit constant 1/sqrt(32): the drift switch's order and roundings), then the switch's
//         rounding (the value of the largest size, the larger value on a size tie; d = m / -8; id = 1 / d; code = min(15, (int)
//         (x * id + 8.5)) - 8 in one rounding, a fused multiply-add as the switch's compiled code), packed as Q4_0 packs (byte j: value j low, value j + 16 high) with the nibbles signed
//         (code + 8 XOR 8). The words live in a cache keyed like F1's f16 copy (the tensor's root, its data, its element count).
//   FK-F4 k_pfk_mm: type 120's product: 128 weight rows x 128 words a block, 8 waves of 64 x 32, 8 groups of 32 a stage; per group two
//         of the chip's 4-bit matrix ops (__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32, both sides signed; first operand the words, so a
//         lane holds one weight row's column of the result), then R32's step for each sum: convert, scale product, fused add.
//   FK-F5 merges (GGML_CUDA_PAO_FK_MERGE, on unless 0): the turn writes only the words when every reader is a type-120 product; the
//         SwiGLU and the turn after it in one kernel, words only.
//   LA commit 1 (Mini-spec LA, roadmap § 6l-E.19.45), the test build only: GGML_CUDA_PAO_FK_VAR picks the product kernel (0 or unset
//         the shipped k_pfk_mm, 1 the copy V0, 2 the copy V2); GGML_CUDA_PAO_FK_VARCHK=1 checks the copy's words against the
//         shipped kernel's on the same input, every 32-bit word, one stderr line a product (eval runs only, graphs off).
#include "paoai-fk.cuh"
#include "unary.cuh"   // ggml_cuda_op_silu_single: the SwiGLU's own silu

#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>

#define PFK_TYPE_Q4T 120   // GGML_TYPE_PAO_Q4T
#define PFK_TYPE_Q4T64 122   // GGML_TYPE_PAO_Q4T64 (K64: W64B, 72 B per 128 numbers)

struct pfk_entry { const ggml_tensor * root; const void * data; size_t n; ggml_cuda_pool_alloc<uint8_t> * buf; };
struct ggml_cuda_pao_fk_context {
    std::vector<pfk_entry> cache[GGML_CUDA_MAX_STREAMS];
    std::vector<const ggml_tensor *> nof32;              // turned tensors whose F32 data this graph never writes
    const ggml_cgraph * readers_of = nullptr;            // the graph the reader map below was built for
    int readers_n = -1;
    const ggml_tensor * readers_first = nullptr;
    std::unordered_map<const ggml_tensor *, std::vector<int>> readers;   // a root -> the nodes that read it (directly or by a view)
};

bool ggml_cuda_pao_fk_on() {
    static const bool v = getenv("GGML_CUDA_PAO_FK") != nullptr && atoi(getenv("GGML_CUDA_PAO_FK")) == 1;
    return v;
}
static bool pfk_merge_on() {
    static const bool v = !getenv("GGML_CUDA_PAO_FK_MERGE") || atoi(getenv("GGML_CUDA_PAO_FK_MERGE")) != 0;
    return v;
}

static ggml_cuda_pao_fk_context & pfk_state(ggml_backend_cuda_context & ctx) {
    if (!ctx.pfk) {
        ctx.pfk = new ggml_cuda_pao_fk_context;
    }
    return *ctx.pfk;
}
static const ggml_tensor * pfk_root(const ggml_tensor * t) { return t->view_src ? t->view_src : t; }
static size_t pfk_words_bytes(size_t n) { return n / 32 * 20; }   // 16 bytes of codes, then (after all codes) a 32-bit scale a group

void ggml_cuda_pao_fk_begin_graph(ggml_backend_cuda_context & ctx) {
    if (!ctx.pfk) return;
    for (auto & c : ctx.pfk->cache) { for (auto & e : c) delete e.buf; c.clear(); }
    ctx.pfk->nof32.clear();
    ctx.pfk->readers_of = nullptr;   // a new graph may reuse the old one's memory with other readers: the map is made again
}
void ggml_cuda_pao_fk_release(ggml_backend_cuda_context & ctx) {
    if (!ctx.pfk) return;
    ggml_cuda_pao_fk_begin_graph(ctx);
    delete ctx.pfk;
    ctx.pfk = nullptr;
}

static uint8_t * pfk_find(ggml_backend_cuda_context & ctx, const ggml_tensor * t, size_t n) {
    if (!ctx.pfk) return nullptr;
    const ggml_tensor * root = pfk_root(t);
    for (auto & c : ctx.pfk->cache) for (auto & e : c) if (e.root == root && e.data == t->data && e.n == n) return e.buf->get();
    return nullptr;
}
static uint8_t * pfk_insert(ggml_backend_cuda_context & ctx, const ggml_tensor * t, size_t n) {
    auto & c = pfk_state(ctx).cache[ctx.curr_stream_no];
    if (c.size() >= 4) { delete c.front().buf; c.erase(c.begin()); }
    auto * buf = new ggml_cuda_pool_alloc<uint8_t>(ctx.pool(), pfk_words_bytes(n));
    c.push_back({pfk_root(t), t->data, n, buf});
    return buf->get();
}

// ---- FK-F3: the words
enum { PFK_IN_PLAIN = 0, PFK_IN_TURN = 1, PFK_IN_SWIGLU_TURN = 2 };

template <int MODE>
static __global__ void k_pfk_words(const float * __restrict__ x, const float * __restrict__ up, float * __restrict__ y,
        uint4 * __restrict__ codes, float * __restrict__ scales, const int64_t ngroups, const int64_t gpr,
        const int64_t sx, const int64_t su) {
    const int64_t q = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= ngroups) {
        return;
    }
    const int64_t row = q / gpr, g = q - row * gpr;   // gpr groups a row; sx, su: the row strides of x and up in floats
    const float4 * xp = (const float4 *) (x + row * sx + g * 32);
    float v[32];
#pragma unroll
    for (int j = 0; j < 8; ++j) { const float4 a = xp[j]; v[4*j] = a.x; v[4*j + 1] = a.y; v[4*j + 2] = a.z; v[4*j + 3] = a.w; }
    if (MODE == PFK_IN_SWIGLU_TURN) {   // unary_gated_op_kernel's value: silu(gate) * up
        const float4 * up4 = (const float4 *) (up + row * su + g * 32);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float4 b = up4[j];
            v[4*j]     = ggml_cuda_op_silu_single(v[4*j])     * b.x;
            v[4*j + 1] = ggml_cuda_op_silu_single(v[4*j + 1]) * b.y;
            v[4*j + 2] = ggml_cuda_op_silu_single(v[4*j + 2]) * b.z;
            v[4*j + 3] = ggml_cuda_op_silu_single(v[4*j + 3]) * b.w;
        }
    }
    if (MODE != PFK_IN_PLAIN) {   // the drift switch's turn: a + b and a - b with a the lower of each pair, h = 1 to 16, then x sc
#pragma unroll
        for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                if ((j & h) == 0) {
                    const float a = v[j], b = v[j + h];
                    v[j]     = __fadd_rn(a, b);
                    v[j + h] = __fsub_rn(a, b);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 32; ++j) v[j] = __fmul_rn(v[j], 0.17677669529663687f);
        if (y) {
            float4 * yp = (float4 *) (y + q * 32);
#pragma unroll
            for (int j = 0; j < 8; ++j) yp[j] = make_float4(v[4*j], v[4*j + 1], v[4*j + 2], v[4*j + 3]);
        }
    }
    float amax = 0.0f, m = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float a = fabsf(v[j]);
        if (a > amax || (a == amax && v[j] > m)) { amax = a; m = v[j]; }
    }
    const float d  = m / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    uint32_t w[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int lo = min(15, (int) __fmaf_rn(v[j],      id, 8.5f));   // FK commit 3: one rounding, as hipcc made it before
        const int hi = min(15, (int) __fmaf_rn(v[j + 16], id, 8.5f));
        w[j / 4] |= (uint32_t) (lo | (hi << 4)) << (8 * (j % 4));
    }
    codes[q]  = make_uint4(w[0] ^ 0x88888888u, w[1] ^ 0x88888888u, w[2] ^ 0x88888888u, w[3] ^ 0x88888888u);
    scales[q] = d;
}

// QW-5 (spec ns4/qw/spec-qw.md): one group of 32 loaded, SwiGLU'd and turned exactly as k_pfk_words does (its text,
// copied; k_pfk_words itself is unchanged). y (when set) gets the turned values, as k_pfk_words writes them.
template <int MODE>
static __device__ __forceinline__ void pfk_w128_group(const float * __restrict__ x, const float * __restrict__ up,
        float * __restrict__ y, const int64_t q, const int64_t gpr, const int64_t sx, const int64_t su, float v[32]) {
    const int64_t row = q / gpr, g = q - row * gpr;   // gpr groups a row; sx, su: the row strides of x and up in floats
    const float4 * xp = (const float4 *) (x + row * sx + g * 32);
#pragma unroll
    for (int j = 0; j < 8; ++j) { const float4 a = xp[j]; v[4*j] = a.x; v[4*j + 1] = a.y; v[4*j + 2] = a.z; v[4*j + 3] = a.w; }
    if (MODE == PFK_IN_SWIGLU_TURN) {   // unary_gated_op_kernel's value: silu(gate) * up
        const float4 * up4 = (const float4 *) (up + row * su + g * 32);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float4 b = up4[j];
            v[4*j]     = ggml_cuda_op_silu_single(v[4*j])     * b.x;
            v[4*j + 1] = ggml_cuda_op_silu_single(v[4*j + 1]) * b.y;
            v[4*j + 2] = ggml_cuda_op_silu_single(v[4*j + 2]) * b.z;
            v[4*j + 3] = ggml_cuda_op_silu_single(v[4*j + 3]) * b.w;
        }
    }
    if (MODE != PFK_IN_PLAIN) {   // the drift switch's turn: a + b and a - b with a the lower of each pair, h = 1 to 16, then x sc
#pragma unroll
        for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                if ((j & h) == 0) {
                    const float a = v[j], b = v[j + h];
                    v[j]     = __fadd_rn(a, b);
                    v[j + h] = __fsub_rn(a, b);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 32; ++j) v[j] = __fmul_rn(v[j], 0.17677669529663687f);
        if (y) {
            float4 * yp = (float4 *) (y + q * 32);
#pragma unroll
            for (int j = 0; j < 8; ++j) yp[j] = make_float4(v[4*j], v[4*j + 1], v[4*j + 2], v[4*j + 3]);
        }
    }
}

// QW-5 / P6-4: the words with ONE scale per NG groups of 32 (NG 4: per 128, QW; NG 2: per 64, round P6): NG consecutive
// groups of one row share the signed largest magnitude (the same tie rule), a quality simulation switch
// (PAOAI_FK_W128=1 or 64), never a speed path. One thread per NG groups; pass 1 finds the NG x 32 numbers' m, pass 2
// turns each group again and writes its codes and the shared scale.
// The host checks n % (32 NG) == 0 and gpr % NG == 0 (every FFN row holds K / 32 groups: 160 or 544).
template <int MODE, int NG>
static __global__ void k_pfk_words128(const float * __restrict__ x, const float * __restrict__ up, float * __restrict__ y,
        uint4 * __restrict__ codes, float * __restrict__ scales, const int64_t ngroups, const int64_t gpr,
        const int64_t sx, const int64_t su) {
    const int64_t q4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (q4 * NG >= ngroups) {
        return;
    }
    float amax = 0.0f, m = 0.0f;
    for (int k = 0; k < NG; ++k) {
        float v[32];
        pfk_w128_group<MODE>(x, up, nullptr, q4 * NG + k, gpr, sx, su, v);
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float a = fabsf(v[j]);
            if (a > amax || (a == amax && v[j] > m)) { amax = a; m = v[j]; }
        }
    }
    const float d  = m / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    for (int k = 0; k < NG; ++k) {
        const int64_t q = q4 * NG + k;
        float v[32];
        pfk_w128_group<MODE>(x, up, y, q, gpr, sx, su, v);
        uint32_t w[4] = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int lo = min(15, (int) __fmaf_rn(v[j],      id, 8.5f));
            const int hi = min(15, (int) __fmaf_rn(v[j + 16], id, 8.5f));
            w[j / 4] |= (uint32_t) (lo | (hi << 4)) << (8 * (j % 4));
        }
        codes[q]  = make_uint4(w[0] ^ 0x88888888u, w[1] ^ 0x88888888u, w[2] ^ 0x88888888u, w[3] ^ 0x88888888u);
        scales[q] = d;
    }
}

// W1 (spec ns4/w1/spec-w1.md r1): the per-64 words in ONE pass, the speed path for PAOAI_FK_W64=1 with PAOAI_FK_WORDS1=1.
// One thread per group of 32 (grid and block as k_pfk_words). The two threads of a pair (groups 2i, 2i+1 = the groups of
// k_pfk_words128<MODE, 2>'s thread i; adjacent lanes of one wave) share their (largest |v|, signed value) by one lane
// exchange. The tie rule picks the lexicographic largest (|v|, v) from (0, 0), which does not depend on the order the
// numbers are seen in (NaN never wins), so codes, scales and y equal k_pfk_words128<MODE, 2>'s byte for byte. Every lane
// takes part in the exchange (no early return before it); a lane past the last group computes and stores nothing. The
// host checks n % 64 == 0 and gpr % 2 == 0 (pfk_words_launch), so a pair is always whole and never crosses a row.
template <int MODE>
static __global__ void k_pfk_words64(const float * __restrict__ x, const float * __restrict__ up, float * __restrict__ y,
        uint4 * __restrict__ codes, float * __restrict__ scales, const int64_t ngroups, const int64_t gpr,
        const int64_t sx, const int64_t su) {
    const int64_t q = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const bool live = q < ngroups;
    float v[32];
    float amax = 0.0f, m = 0.0f;
    if (live) {
        pfk_w128_group<MODE>(x, up, y, q, gpr, sx, su, v);
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float a = fabsf(v[j]);
            if (a > amax || (a == amax && v[j] > m)) { amax = a; m = v[j]; }
        }
    }
    const float pa = __shfl_xor_sync(0xffffffff, amax, 1, WARP_SIZE);   // the partner group's pair (lane ^ 1)
    const float pm = __shfl_xor_sync(0xffffffff, m,    1, WARP_SIZE);
    if (pa > amax || (pa == amax && pm > m)) { amax = pa; m = pm; }    // the same comparator: lexicographic (|v|, v)
    if (!live) {
        return;
    }
    const float d  = m / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    uint32_t w[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int lo = min(15, (int) __fmaf_rn(v[j],      id, 8.5f));
        const int hi = min(15, (int) __fmaf_rn(v[j + 16], id, 8.5f));
        w[j / 4] |= (uint32_t) (lo | (hi << 4)) << (8 * (j % 4));
    }
    codes[q]  = make_uint4(w[0] ^ 0x88888888u, w[1] ^ 0x88888888u, w[2] ^ 0x88888888u, w[3] ^ 0x88888888u);
    scales[q] = d;
}
// end W1 kernel

static bool pfk_w64() {   // K64 (spec-k64.md r1 D2): PAOAI_FK_W64, read once: unset, empty or "0" = off (today); "1" = the W64 kernel
    // for type-122 copies and the per-64 words; anything else = abort
    static const bool v = [] {
        const char * e = getenv("PAOAI_FK_W64");
        if (!e || !e[0] || (e[0] == '0' && !e[1])) return false;
        if (e[0] == '1' && !e[1]) { fprintf(stderr, "PAOAI_FK_W64: on (W64 kernel: weights k per 32 + D per 128, words one scale per 64)\n"); return true; }
        GGML_ABORT("PaoAI K64: PAOAI_FK_W64=%s is not 0 or 1", e);
    }();
    return v;
}

static int pfk_w128() {   // QW-5 / P6-4: PAOAI_FK_W128, read once: unset, empty or "0" = off (today's words); "1" = one
    // scale per 128 (returns 4 groups); "64" = one scale per 64 (returns 2 groups); anything else = abort
    static const int v = [] {
        const char * e = getenv("PAOAI_FK_W128");
        if (pfk_w64()) {   // K64: the W64 kernel's words are one scale per 64 (no second stderr line)
            if (!e || !e[0] || (e[0] == '0' && !e[1]) || (e[0] == '6' && e[1] == '4' && !e[2])) return 2;
            GGML_ABORT("PaoAI K64: PAOAI_FK_W64=1 needs PAOAI_FK_W128 unset, 0 or 64 (got %s)", e);
        }
        if (!e || !e[0] || (e[0] == '0' && !e[1])) return 0;
        if (e[0] == '1' && !e[1]) { fprintf(stderr, "PAOAI_FK_W128: on (words: one scale per 128)\n"); return 4; }
        if (e[0] == '6' && e[1] == '4' && !e[2]) { fprintf(stderr, "PAOAI_FK_W128: on (words: one scale per 64)\n"); return 2; }
        GGML_ABORT("PaoAI QW: PAOAI_FK_W128=%s is not 0, 1 or 64", e);
    }();
    return v;
}

static bool pfk_words1() {   // W1 (spec-w1.md r1 sec 4): PAOAI_FK_WORDS1, read once: unset, empty or "0" = off (the per-64
    // words stay k_pfk_words128<MODE, 2>); "1" = k_pfk_words64 (per-64 only); anything else = abort
    static const bool v = [] {
        const char * e = getenv("PAOAI_FK_WORDS1");
        if (!e || !e[0] || (e[0] == '0' && !e[1])) return false;
        if (e[0] == '1' && !e[1]) { fprintf(stderr, "PAOAI_FK_WORDS1: on (per-64 words in one pass)\n"); return true; }
        GGML_ABORT("PaoAI W1: PAOAI_FK_WORDS1=%s is not 0 or 1", e);
    }();
    return v;
}

static bool pfk_fuse2() {   // W2 (spec-w2.md r0 sec 4): PAOAI_FK_FUSE2, read once: unset, empty or "0" = off (gate, up and the
    // SwiGLU words stay three launches); "1" = k_pfk_ffn_w64 (gate + up + SwiGLU + per-64 words in one kernel); else abort
    static const bool v = [] {
        const char * e = getenv("PAOAI_FK_FUSE2");
        if (!e || !e[0] || (e[0] == '0' && !e[1])) return false;
        if (e[0] == '1' && !e[1]) { fprintf(stderr, "PAOAI_FK_FUSE2: on (gate + up + SwiGLU + words in one kernel)\n"); return true; }
        GGML_ABORT("PaoAI W2: PAOAI_FK_FUSE2=%s is not 0 or 1", e);
    }();
    return v;
}

template <int MODE>
static void pfk_words_launch(cudaStream_t s, const float * x, const float * up, float * y, uint8_t * words, int64_t n, int64_t gpr,
        int64_t sx, int64_t su) {
    const int64_t ng = n / 32;
    uint4 * codes = (uint4 *) words; float * scales = (float *) (words + ng * 16);
    if (const int NG = pfk_w128()) {   // QW-5 / P6-4: the quality simulation of words with one scale per 32 x NG
        if (n % (32 * NG) != 0 || gpr % NG != 0) GGML_ABORT("PaoAI QW: words per %d need n %% %d == 0 and gpr %% %d == 0 (n %lld gpr %lld)",
                                                    32 * NG, 32 * NG, NG, (long long) n, (long long) gpr);
        const int64_t n4 = ng / NG;
        if (pfk_words1()) {   // W1: the per-64 words in one pass (byte-equal to k_pfk_words128<MODE, 2>)
            if (NG != 2) GGML_ABORT("PaoAI W1: PAOAI_FK_WORDS1=1 needs the words per 64 (NG 2), got per %d", 32 * NG);
            k_pfk_words64<MODE><<<(unsigned) ((ng + 255) / 256), 256, 0, s>>>(x, up, y, codes, scales, ng, gpr, sx, su);
        }
        else if (NG == 4) k_pfk_words128<MODE, 4><<<(unsigned) ((n4 + 255) / 256), 256, 0, s>>>(x, up, y, codes, scales, ng, gpr, sx, su);
        else         k_pfk_words128<MODE, 2><<<(unsigned) ((n4 + 255) / 256), 256, 0, s>>>(x, up, y, codes, scales, ng, gpr, sx, su);
    } else {
    if (pfk_words1()) GGML_ABORT("PaoAI W1: PAOAI_FK_WORDS1=1 needs PAOAI_FK_W64=1 (the words per 64); today's words are per 32");
    k_pfk_words<MODE><<<(unsigned) ((ng + 255) / 256), 256, 0, s>>>(x, up, y, codes, scales, ng, gpr, sx, su);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ---- FK-F4: type 120's product
typedef int pfk_i2 __attribute__((ext_vector_type(2)));
typedef int pfk_i8 __attribute__((ext_vector_type(8)));

constexpr int PFK_BM = 128, PFK_BN = 128, PFK_GS = 8, PFK_NT = 256;   // weight rows, words, groups a stage, threads
constexpr int PFK_WTM = 64, PFK_WTN = 32, PFK_TM = PFK_WTM / 16, PFK_TN = PFK_WTN / 16, PFK_WGM = PFK_BM / PFK_WTM;
constexpr int PFK_S2 = PFK_GS * 2 + 1;   // a row's 8-byte steps in LDS (one spare: the 16 rows a fragment reads hit 32 banks)
constexpr int PFK_SD = PFK_GS + 1;       // a row's scales in LDS (one spare, the same reason)
static_assert(PFK_BM * PFK_GS % PFK_NT == 0 && PFK_BN * PFK_GS % PFK_NT == 0, "whole items a thread");
static_assert((PFK_BM / PFK_WTM) * (PFK_BN / PFK_WTN) == PFK_NT / 32, "one wave a wave tile");

static __global__ void __launch_bounds__(PFK_NT) k_pfk_mm(const uint8_t * __restrict__ W, const uint4 * __restrict__ xc,
        const float * __restrict__ xd, float * __restrict__ D, const int M, const int T, const int G) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    NO_DEVICE_CODE;   // the 4-bit matrix op is RDNA3's; ggml_cuda_pao_fk_supported never sends other chips here
#else
    __shared__ __align__(16) uint2 Wq[PFK_BM * PFK_S2];
    __shared__ __align__(16) uint2 Xq[PFK_BN * PFK_S2];
    __shared__ float Wd[PFK_BM * PFK_SD];
    __shared__ float Xd[PFK_BN * PFK_SD];
    const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32, r = lane % 16, hi = lane / 16;
    const int wm = wave % PFK_WGM, wn = wave / PFK_WGM;
    const int m0 = blockIdx.x * PFK_BM, t0 = blockIdx.y * PFK_BN;
    const size_t row_bytes = (size_t) G * 18;
    constexpr int WI = PFK_BM * PFK_GS / PFK_NT, XI = PFK_BN * PFK_GS / PFK_NT;
    float wdr[WI]; uint4 wqr[WI]; float xdr[XI]; uint4 xqr[XI];
    auto load_regs = [&](const int g0) {
#pragma unroll
        for (int i = 0; i < WI; ++i) {
            const int p = tid + i * PFK_NT, row = p / PFK_GS, g = g0 + p % PFK_GS;
            if (m0 + row < M && g < G) {
                const uint16_t * b = (const uint16_t *) (W + (size_t) (m0 + row) * row_bytes + (size_t) g * 18);   // 2-byte aligned
                wdr[i] = __half2float(__ushort_as_half(b[0]));
                wqr[i] = make_uint4((b[1] | ((uint32_t) b[2] << 16)) ^ 0x88888888u, (b[3] | ((uint32_t) b[4] << 16)) ^ 0x88888888u,
                                    (b[5] | ((uint32_t) b[6] << 16)) ^ 0x88888888u, (b[7] | ((uint32_t) b[8] << 16)) ^ 0x88888888u);
            } else { wdr[i] = 0.0f; wqr[i] = make_uint4(0u, 0u, 0u, 0u); }
        }
#pragma unroll
        for (int i = 0; i < XI; ++i) {
            const int p = tid + i * PFK_NT, tok = p / PFK_GS, g = g0 + p % PFK_GS;
            if (t0 + tok < T && g < G) { const size_t q = (size_t) (t0 + tok) * G + g; xdr[i] = xd[q]; xqr[i] = xc[q]; }
            else { xdr[i] = 0.0f; xqr[i] = make_uint4(0u, 0u, 0u, 0u); }
        }
    };
    auto store_lds = [&]() {
#pragma unroll
        for (int i = 0; i < WI; ++i) {
            const int p = tid + i * PFK_NT, row = p / PFK_GS, g = p % PFK_GS;
            Wq[row * PFK_S2 + 2 * g] = make_uint2(wqr[i].x, wqr[i].y); Wq[row * PFK_S2 + 2 * g + 1] = make_uint2(wqr[i].z, wqr[i].w);
            Wd[row * PFK_SD + g] = wdr[i];
        }
#pragma unroll
        for (int i = 0; i < XI; ++i) {
            const int p = tid + i * PFK_NT, tok = p / PFK_GS, g = p % PFK_GS;
            Xq[tok * PFK_S2 + 2 * g] = make_uint2(xqr[i].x, xqr[i].y); Xq[tok * PFK_S2 + 2 * g + 1] = make_uint2(xqr[i].z, xqr[i].w);
            Xd[tok * PFK_SD + g] = xdr[i];
        }
    };
    float f[PFK_TN][PFK_TM][8];
#pragma unroll
    for (int a = 0; a < PFK_TN; ++a)
#pragma unroll
        for (int b = 0; b < PFK_TM; ++b)
#pragma unroll
            for (int e = 0; e < 8; ++e) f[a][b][e] = 0.0f;
    const int nst = (G + PFK_GS - 1) / PFK_GS;
    for (int st = 0; st < nst; ++st) {   // no prefetch into registers across the stage: held over the math it spilled
        load_regs(st * PFK_GS);
        if (st > 0) __syncthreads();   // every wave done with the last stage
        store_lds(); __syncthreads();
#pragma unroll 1
        for (int g = 0; g < PFK_GS; ++g) {   // not unrolled: the unrolled stage held all 8 groups' operands and spilled
            pfk_i2 a[PFK_TN][2], b[PFK_TM][2]; float dx[PFK_TN][8], dw[PFK_TM];
#pragma unroll
            for (int tt = 0; tt < PFK_TN; ++tt) {
                const int tok = wn * PFK_WTN + tt * 16;
#pragma unroll
                for (int h = 0; h < 2; ++h) { const uint2 u = Xq[(tok + r) * PFK_S2 + 2 * g + h]; a[tt][h] = pfk_i2{(int) u.x, (int) u.y}; }
#pragma unroll
                for (int e = 0; e < 8; ++e) dx[tt][e] = Xd[(tok + 2 * e + hi) * PFK_SD + g];
            }
#pragma unroll
            for (int mm = 0; mm < PFK_TM; ++mm) {
                const int row = wm * PFK_WTM + mm * 16 + r;
#pragma unroll
                for (int h = 0; h < 2; ++h) { const uint2 u = Wq[row * PFK_S2 + 2 * g + h]; b[mm][h] = pfk_i2{(int) u.x, (int) u.y}; }
                dw[mm] = Wd[row * PFK_SD + g];
            }
#pragma unroll
            for (int tt = 0; tt < PFK_TN; ++tt)
#pragma unroll
                for (int mm = 0; mm < PFK_TM; ++mm) {
                    pfk_i8 c = {0, 0, 0, 0, 0, 0, 0, 0};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a[tt][0], true, b[mm][0], c, false);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a[tt][1], true, b[mm][1], c, false);
#pragma unroll
                    for (int e = 0; e < 8; ++e) f[tt][mm][e] = fmaf((float) c[e], dx[tt][e] * dw[mm], f[tt][mm][e]);
                }
        }
    }
#pragma unroll
    for (int tt = 0; tt < PFK_TN; ++tt)
#pragma unroll
        for (int mm = 0; mm < PFK_TM; ++mm) {
            const int m = m0 + wm * PFK_WTM + mm * 16 + r;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = t0 + wn * PFK_WTN + tt * 16 + 2 * e + hi;
                if (m < M && t < T) D[(size_t) t * M + m] = f[tt][mm][e];
            }
        }
#endif
}

static __global__ void __launch_bounds__(PFK_NT) k_pfk_mm_v0(const uint8_t * __restrict__ W, const uint4 * __restrict__ xc,
        const float * __restrict__ xd, float * __restrict__ D, const int M, const int T, const int G) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    NO_DEVICE_CODE;   // the 4-bit matrix op is RDNA3's; ggml_cuda_pao_fk_supported never sends other chips here
#else
    __shared__ __align__(16) uint2 Wq[PFK_BM * PFK_S2];
    __shared__ __align__(16) uint2 Xq[PFK_BN * PFK_S2];
    __shared__ float Wd[PFK_BM * PFK_SD];
    __shared__ float Xd[PFK_BN * PFK_SD];
    const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32, r = lane % 16, hi = lane / 16;
    const int wm = wave % PFK_WGM, wn = wave / PFK_WGM;
    const int m0 = blockIdx.x * PFK_BM, t0 = blockIdx.y * PFK_BN;
    const size_t row_bytes = (size_t) G * 18;
    constexpr int WI = PFK_BM * PFK_GS / PFK_NT, XI = PFK_BN * PFK_GS / PFK_NT;
    uint32_t whr[WI]; uint4 wqr[WI]; float xdr[XI]; uint4 xqr[XI];   // KD: raw bytes held; unpacked when written to shared memory
    auto load_regs = [&](const int g0) {   // KD: no branch around the loads (an always-valid address), so all of them go out before one wait
#pragma unroll
        for (int i = 0; i < WI; ++i) {
            const int p = tid + i * PFK_NT, row = p / PFK_GS, g = g0 + p % PFK_GS;
            const bool ok = m0 + row < M && g < G;
            const uint8_t * b = W + (ok ? (size_t) (m0 + row) * row_bytes + (size_t) g * 18 : (size_t) 0);
            whr[i] = *(const uint16_t *) b;
            __builtin_memcpy(&wqr[i], b + 2, 16);
        }
#pragma unroll
        for (int i = 0; i < XI; ++i) {
            const int p = tid + i * PFK_NT, tok = p / PFK_GS, g = g0 + p % PFK_GS;
            const size_t q = t0 + tok < T && g < G ? (size_t) (t0 + tok) * G + g : (size_t) 0;
            xdr[i] = xd[q]; xqr[i] = xc[q];
        }
    };
    auto store_lds = [&](const int g0) {   // KD: the bounds applied here, after the loads landed
#pragma unroll
        for (int i = 0; i < WI; ++i) {
            const int p = tid + i * PFK_NT, row = p / PFK_GS, g = p % PFK_GS;
            const bool ok = m0 + row < M && g0 + g < G;
            const uint4 q = ok ? make_uint4(wqr[i].x ^ 0x88888888u, wqr[i].y ^ 0x88888888u, wqr[i].z ^ 0x88888888u, wqr[i].w ^ 0x88888888u)
                               : make_uint4(0u, 0u, 0u, 0u);
            Wq[row * PFK_S2 + 2 * g] = make_uint2(q.x, q.y); Wq[row * PFK_S2 + 2 * g + 1] = make_uint2(q.z, q.w);
            Wd[row * PFK_SD + g] = ok ? __half2float(__ushort_as_half((uint16_t) whr[i])) : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < XI; ++i) {
            const int p = tid + i * PFK_NT, tok = p / PFK_GS, g = p % PFK_GS;
            const bool ok = t0 + tok < T && g0 + g < G;
            const uint4 q = ok ? xqr[i] : make_uint4(0u, 0u, 0u, 0u);
            Xq[tok * PFK_S2 + 2 * g] = make_uint2(q.x, q.y); Xq[tok * PFK_S2 + 2 * g + 1] = make_uint2(q.z, q.w);
            Xd[tok * PFK_SD + g] = ok ? xdr[i] : 0.0f;
        }
    };
    float f[PFK_TN][PFK_TM][8];
#pragma unroll
    for (int a = 0; a < PFK_TN; ++a)
#pragma unroll
        for (int b = 0; b < PFK_TM; ++b)
#pragma unroll
            for (int e = 0; e < 8; ++e) f[a][b][e] = 0.0f;
    const int nst = (G + PFK_GS - 1) / PFK_GS;
    for (int st = 0; st < nst; ++st) {   // KD V0 (the test build only): no prefetch; the stage's loads all go out before one wait
        load_regs(st * PFK_GS);
        if (st > 0) __syncthreads();   // every wave done with the last stage
        store_lds(st * PFK_GS); __syncthreads();
#pragma unroll 1
        for (int g = 0; g < PFK_GS; ++g) {   // not unrolled: the unrolled stage held all 8 groups' operands and spilled
            pfk_i2 a[PFK_TN][2], b[PFK_TM][2]; float dx[PFK_TN][8], dw[PFK_TM];
#pragma unroll
            for (int tt = 0; tt < PFK_TN; ++tt) {
                const int tok = wn * PFK_WTN + tt * 16;
#pragma unroll
                for (int h = 0; h < 2; ++h) { const uint2 u = Xq[(tok + r) * PFK_S2 + 2 * g + h]; a[tt][h] = pfk_i2{(int) u.x, (int) u.y}; }
#pragma unroll
                for (int e = 0; e < 8; ++e) dx[tt][e] = Xd[(tok + 2 * e + hi) * PFK_SD + g];
            }
#pragma unroll
            for (int mm = 0; mm < PFK_TM; ++mm) {
                const int row = wm * PFK_WTM + mm * 16 + r;
#pragma unroll
                for (int h = 0; h < 2; ++h) { const uint2 u = Wq[row * PFK_S2 + 2 * g + h]; b[mm][h] = pfk_i2{(int) u.x, (int) u.y}; }
                dw[mm] = Wd[row * PFK_SD + g];
            }
#pragma unroll
            for (int tt = 0; tt < PFK_TN; ++tt)
#pragma unroll
                for (int mm = 0; mm < PFK_TM; ++mm) {
                    pfk_i8 c = {0, 0, 0, 0, 0, 0, 0, 0};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a[tt][0], true, b[mm][0], c, false);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a[tt][1], true, b[mm][1], c, false);
#pragma unroll
                    for (int e = 0; e < 8; ++e) f[tt][mm][e] = fmaf((float) c[e], dx[tt][e] * dw[mm], f[tt][mm][e]);
                }
        }
    }
#pragma unroll
    for (int tt = 0; tt < PFK_TN; ++tt)
#pragma unroll
        for (int mm = 0; mm < PFK_TM; ++mm) {
            const int m = m0 + wm * PFK_WTM + mm * 16 + r;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = t0 + wn * PFK_WTN + tt * 16 + 2 * e + hi;
                if (m < M && t < T) D[(size_t) t * M + m] = f[tt][mm][e];
            }
        }
#endif
}

static __global__ void __launch_bounds__(PFK_NT) k_pfk_mm_v2(const uint8_t * __restrict__ W, const uint4 * __restrict__ xc,
        const float * __restrict__ xd, float * __restrict__ D, const int M, const int T, const int G) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    NO_DEVICE_CODE;   // the 4-bit matrix op is RDNA3's; ggml_cuda_pao_fk_supported never sends other chips here
#else
    __shared__ __align__(16) uint2 Wq[PFK_BM * PFK_S2];
    __shared__ __align__(16) uint2 Xq[PFK_BN * PFK_S2];
    __shared__ float Wd[PFK_BM * PFK_SD];
    __shared__ float Xd[PFK_BN * PFK_SD];
    const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32, r = lane % 16, hi = lane / 16;
    const int wm = wave % PFK_WGM, wn = wave / PFK_WGM;
    const int m0 = blockIdx.x * PFK_BM, t0 = blockIdx.y * PFK_BN;
    const size_t row_bytes = (size_t) G * 18;
    constexpr int WI = PFK_BM * PFK_GS / PFK_NT, XI = PFK_BN * PFK_GS / PFK_NT;
    uint32_t whr[WI]; uint4 wqr[WI]; float xdr[XI]; uint4 xqr[XI];   // KD: raw bytes held; unpacked when written to shared memory
    auto load_regs = [&](const int g0) {   // KD: no branch around the loads (an always-valid address), so all of them go out before one wait
#pragma unroll
        for (int i = 0; i < WI; ++i) {
            const int p = tid + i * PFK_NT, row = p / PFK_GS, g = g0 + p % PFK_GS;
            const bool ok = m0 + row < M && g < G;
            const uint8_t * b = W + (ok ? (size_t) (m0 + row) * row_bytes + (size_t) g * 18 : (size_t) 0);
            whr[i] = *(const uint16_t *) b;
            __builtin_memcpy(&wqr[i], b + 2, 16);
        }
#pragma unroll
        for (int i = 0; i < XI; ++i) {
            const int p = tid + i * PFK_NT, tok = p / PFK_GS, g = g0 + p % PFK_GS;
            const size_t q = t0 + tok < T && g < G ? (size_t) (t0 + tok) * G + g : (size_t) 0;
            xdr[i] = xd[q]; xqr[i] = xc[q];
        }
    };
    auto store_lds = [&](const int g0) {   // KD: the bounds applied here, after the loads landed
#pragma unroll
        for (int i = 0; i < WI; ++i) {
            const int p = tid + i * PFK_NT, row = p / PFK_GS, g = p % PFK_GS;
            const bool ok = m0 + row < M && g0 + g < G;
            const uint4 q = ok ? make_uint4(wqr[i].x ^ 0x88888888u, wqr[i].y ^ 0x88888888u, wqr[i].z ^ 0x88888888u, wqr[i].w ^ 0x88888888u)
                               : make_uint4(0u, 0u, 0u, 0u);
            Wq[row * PFK_S2 + 2 * g] = make_uint2(q.x, q.y); Wq[row * PFK_S2 + 2 * g + 1] = make_uint2(q.z, q.w);
            Wd[row * PFK_SD + g] = ok ? __half2float(__ushort_as_half((uint16_t) whr[i])) : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < XI; ++i) {
            const int p = tid + i * PFK_NT, tok = p / PFK_GS, g = p % PFK_GS;
            const bool ok = t0 + tok < T && g0 + g < G;
            const uint4 q = ok ? xqr[i] : make_uint4(0u, 0u, 0u, 0u);
            Xq[tok * PFK_S2 + 2 * g] = make_uint2(q.x, q.y); Xq[tok * PFK_S2 + 2 * g + 1] = make_uint2(q.z, q.w);
            Xd[tok * PFK_SD + g] = ok ? xdr[i] : 0.0f;
        }
    };
    float f[PFK_TN][PFK_TM][8];
#pragma unroll
    for (int a = 0; a < PFK_TN; ++a)
#pragma unroll
        for (int b = 0; b < PFK_TM; ++b)
#pragma unroll
            for (int e = 0; e < 8; ++e) f[a][b][e] = 0.0f;
    const int nst = (G + PFK_GS - 1) / PFK_GS;
    load_regs(0);
    for (int st = 0; st < nst; ++st) {   // KD V2 (the test build only): stage st + 1's loads go out before stage st's math
        if (st > 0) __syncthreads();   // every wave done with the last stage
        store_lds(st * PFK_GS); __syncthreads();
        if (st + 1 < nst) load_regs((st + 1) * PFK_GS);
#pragma unroll 1
        for (int g = 0; g < PFK_GS; ++g) {   // not unrolled: the unrolled stage held all 8 groups' operands and spilled
            pfk_i2 a[PFK_TN][2], b[PFK_TM][2]; float dx[PFK_TN][8], dw[PFK_TM];
#pragma unroll
            for (int tt = 0; tt < PFK_TN; ++tt) {
                const int tok = wn * PFK_WTN + tt * 16;
#pragma unroll
                for (int h = 0; h < 2; ++h) { const uint2 u = Xq[(tok + r) * PFK_S2 + 2 * g + h]; a[tt][h] = pfk_i2{(int) u.x, (int) u.y}; }
#pragma unroll
                for (int e = 0; e < 8; ++e) dx[tt][e] = Xd[(tok + 2 * e + hi) * PFK_SD + g];
            }
#pragma unroll
            for (int mm = 0; mm < PFK_TM; ++mm) {
                const int row = wm * PFK_WTM + mm * 16 + r;
#pragma unroll
                for (int h = 0; h < 2; ++h) { const uint2 u = Wq[row * PFK_S2 + 2 * g + h]; b[mm][h] = pfk_i2{(int) u.x, (int) u.y}; }
                dw[mm] = Wd[row * PFK_SD + g];
            }
#pragma unroll
            for (int tt = 0; tt < PFK_TN; ++tt)
#pragma unroll
                for (int mm = 0; mm < PFK_TM; ++mm) {
                    pfk_i8 c = {0, 0, 0, 0, 0, 0, 0, 0};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a[tt][0], true, b[mm][0], c, false);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a[tt][1], true, b[mm][1], c, false);
#pragma unroll
                    for (int e = 0; e < 8; ++e) f[tt][mm][e] = fmaf((float) c[e], dx[tt][e] * dw[mm], f[tt][mm][e]);
                    __builtin_amdgcn_sched_barrier(0);   // KD V2: one tile's matrix result live at a time
                }
        }
    }
#pragma unroll
    for (int tt = 0; tt < PFK_TN; ++tt)
#pragma unroll
        for (int mm = 0; mm < PFK_TM; ++mm) {
            const int m = m0 + wm * PFK_WTM + mm * 16 + r;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = t0 + wn * PFK_WTN + tt * 16 + 2 * e + hi;
                if (m < M && t < T) D[(size_t) t * M + m] = f[tt][mm][e];
            }
        }
#endif
}

// ---- K64 (spec research/27b-pe/ns4/k64/spec-k64.md r1 D4; design k64/k/w64-design.md): type 122's product. W64B block = 72 B per
// 128 numbers: f16 D, 4 signed k (-63..63), 2 zero bytes, then 4 groups of 16 nibble bytes exactly as type 120's. One weight =
// k_g * fl16(D) / 63; per PAIR of groups: t = k0 * c0 + k1 * c1 (exact in 24 bits), one float step a pair. Tiles as v2; the
// tile loop runs mm outside, tt inside, so a pair's weight operands are loaded once and its word operands once.
constexpr int PFK_W64_BLK = 72;
constexpr int PFK_SB = PFK_GS / 4 + 1;   // a row's 128-blocks in LDS (2 a stage + 1 spare)
static_assert(PFK_GS % 4 == 0, "whole 128-blocks a stage");

template <int SWIZZLE = 0>
static __global__ void __launch_bounds__(PFK_NT) k_pfk_mm_w64(const uint8_t * __restrict__ W, const uint4 * __restrict__ xc,
        const float * __restrict__ xd, float * __restrict__ D, const int M, const int T, const int G) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    NO_DEVICE_CODE;   // the 4-bit matrix op is RDNA3's; ggml_cuda_pao_fk_supported never sends other chips here
#else
    __shared__ __align__(16) uint2 Wq[PFK_BM * PFK_S2];
    __shared__ __align__(16) uint2 Xq[PFK_BN * PFK_S2];
    __shared__ int   Wk[PFK_BM * PFK_SD];
    __shared__ float WD[PFK_BM * PFK_SB];
    __shared__ float Xd[PFK_BN * PFK_SD];
    const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32, r = lane % 16, hi = lane / 16;
    const int wm = wave % PFK_WGM, wn = wave / PFK_WGM;
    uint32_t mb = blockIdx.x, tb = blockIdx.y;
    if constexpr (SWIZZLE > 0) {
        int smb = 0, stb = 0;
        pao_fk_swizzle_coords<SWIZZLE>((int) blockIdx.x, (int) blockIdx.y, (int) gridDim.x, (int) gridDim.y, smb, stb);
        mb = (uint32_t) smb;
        tb = (uint32_t) stb;
    }
    const int m0 = mb * PFK_BM, t0 = tb * PFK_BN;
    const size_t row_bytes = (size_t) (G / 4) * PFK_W64_BLK;
    constexpr int WI = PFK_BM * PFK_GS / PFK_NT, XI = PFK_BN * PFK_GS / PFK_NT;
    uint2 whr[WI]; uint2 wqr[WI][2]; float xdr[XI]; uint4 xqr[XI];
    auto load_regs = [&](const int g0) {   // no branch around the loads (an always-valid, 8-aligned address), as v2
#pragma unroll
        for (int i = 0; i < WI; ++i) {
            const int p = tid + i * PFK_NT, row = p / PFK_GS, g = g0 + p % PFK_GS;
            const bool ok = m0 + row < M && g < G;
            const uint8_t * b = W + (ok ? (size_t) (m0 + row) * row_bytes + (size_t) (g / 4) * PFK_W64_BLK : (size_t) 0);
            whr[i] = *(const uint2 *) b;                                  // D, k0..k3, 0, 0
            const uint2 * q = (const uint2 *) (b + 8 + 16 * (g % 4));    // the group's 16 nibble bytes, two aligned 8-byte loads
            wqr[i][0] = q[0]; wqr[i][1] = q[1];
        }
#pragma unroll
        for (int i = 0; i < XI; ++i) {
            const int p = tid + i * PFK_NT, tok = p / PFK_GS, g = g0 + p % PFK_GS;
            const size_t q = t0 + tok < T && g < G ? (size_t) (t0 + tok) * G + g : (size_t) 0;
            xdr[i] = xd[q]; xqr[i] = xc[q];
        }
    };
    auto store_lds = [&](const int g0) {   // the bounds applied here, after the loads landed
#pragma unroll
        for (int i = 0; i < WI; ++i) {
            const int p = tid + i * PFK_NT, row = p / PFK_GS, g = p % PFK_GS, j = g % 4;
            const bool ok = m0 + row < M && g0 + g < G;
            Wq[row * PFK_S2 + 2 * g]     = ok ? make_uint2(wqr[i][0].x ^ 0x88888888u, wqr[i][0].y ^ 0x88888888u) : make_uint2(0u, 0u);
            Wq[row * PFK_S2 + 2 * g + 1] = ok ? make_uint2(wqr[i][1].x ^ 0x88888888u, wqr[i][1].y ^ 0x88888888u) : make_uint2(0u, 0u);
            const uint32_t kb = j < 2 ? whr[i].x >> (16 + 8 * j) : whr[i].y >> (8 * (j - 2));
            Wk[row * PFK_SD + g] = ok ? (int) (int8_t) (uint8_t) (kb & 0xffu) : 0;   // signed k, sign-extended
            if (j == 0) WD[row * PFK_SB + g / 4] = ok ? __half2float(__ushort_as_half((uint16_t) (whr[i].x & 0xffffu))) : 0.0f;   // fl16(D); the /63 is applied once to the finished sums (K64R-09)
        }
#pragma unroll
        for (int i = 0; i < XI; ++i) {
            const int p = tid + i * PFK_NT, tok = p / PFK_GS, g = p % PFK_GS;
            const bool ok = t0 + tok < T && g0 + g < G;
            const uint4 q = ok ? xqr[i] : make_uint4(0u, 0u, 0u, 0u);
            Xq[tok * PFK_S2 + 2 * g] = make_uint2(q.x, q.y); Xq[tok * PFK_S2 + 2 * g + 1] = make_uint2(q.z, q.w);
            Xd[tok * PFK_SD + g] = ok ? xdr[i] : 0.0f;
        }
    };
    float f[PFK_TN][PFK_TM][8];
#pragma unroll
    for (int a = 0; a < PFK_TN; ++a)
#pragma unroll
        for (int b = 0; b < PFK_TM; ++b)
#pragma unroll
            for (int e = 0; e < 8; ++e) f[a][b][e] = 0.0f;
    const int nst = (G + PFK_GS - 1) / PFK_GS;
    load_regs(0);
    for (int st = 0; st < nst; ++st) {
        if (st > 0) __syncthreads();   // every wave done with the last stage
        store_lds(st * PFK_GS); __syncthreads();
        if (st + 1 < nst) load_regs((st + 1) * PFK_GS);
#pragma unroll 1
        for (int i = 0; i < PFK_GS / 2; ++i) {   // a pair of groups (2i, 2i + 1): one word scale, one 128-block
            const int g = 2 * i;
            pfk_i2 a[PFK_TN][2][2]; float dx[PFK_TN][8];
#pragma unroll
            for (int tt = 0; tt < PFK_TN; ++tt) {
                const int tok = wn * PFK_WTN + tt * 16;
#pragma unroll
                for (int q = 0; q < 2; ++q)
#pragma unroll
                    for (int h = 0; h < 2; ++h) { const uint2 u = Xq[(tok + r) * PFK_S2 + 2 * (g + q) + h]; a[tt][q][h] = pfk_i2{(int) u.x, (int) u.y}; }
#pragma unroll
                for (int e = 0; e < 8; ++e) dx[tt][e] = Xd[(tok + 2 * e + hi) * PFK_SD + g];   // the per-64 scale (groups 2i, 2i + 1 equal)
            }
#pragma unroll
            for (int mm = 0; mm < PFK_TM; ++mm) {
                const int row = wm * PFK_WTM + mm * 16 + r;
                pfk_i2 b[2][2];
#pragma unroll
                for (int q = 0; q < 2; ++q)
#pragma unroll
                    for (int h = 0; h < 2; ++h) { const uint2 u = Wq[row * PFK_S2 + 2 * (g + q) + h]; b[q][h] = pfk_i2{(int) u.x, (int) u.y}; }
                const int k0 = Wk[row * PFK_SD + g], k1 = Wk[row * PFK_SD + g + 1];
                const float dd = WD[row * PFK_SB + g / 4];
#pragma unroll
                for (int tt = 0; tt < PFK_TN; ++tt) {
                    pfk_i8 c = {0, 0, 0, 0, 0, 0, 0, 0};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a[tt][0][0], true, b[0][0], c, false);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a[tt][0][1], true, b[0][1], c, false);
                    int tv[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) tv[e] = __mul24(c[e], k0);
                    c = pfk_i8{0, 0, 0, 0, 0, 0, 0, 0};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a[tt][1][0], true, b[1][0], c, false);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a[tt][1][1], true, b[1][1], c, false);
#pragma unroll
                    for (int e = 0; e < 8; ++e) tv[e] = __mul24(c[e], k1) + tv[e];
#pragma unroll
                    for (int e = 0; e < 8; ++e) f[tt][mm][e] = fmaf((float) tv[e], dx[tt][e] * dd, f[tt][mm][e]);
                    __builtin_amdgcn_sched_barrier(0);   // one tile's matrix result live at a time
                }
            }
        }
    }
#pragma unroll
    for (int tt = 0; tt < PFK_TN; ++tt)
#pragma unroll
        for (int mm = 0; mm < PFK_TM; ++mm) {
            const int m = m0 + wm * PFK_WTM + mm * 16 + r;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int tt_ = t0 + wn * PFK_WTN + tt * 16 + 2 * e + hi;
                if (m < M && tt_ < T) D[(size_t) tt_ * M + m] = f[tt][mm][e] * (1.0f / 63.0f);
            }
        }
#endif
}
// ---- end K64 kernel

// ---- W2 (spec research/27b-pe/ns4/w2/spec-w2.md r0 sec 4): gate + up + SwiGLU + words, one kernel
// W2: a lane swap inside a row of 16 lanes (DPP row_xmask: lane r reads lane r ^ H), no shared-memory round trip
template <int H> static __device__ __forceinline__ float pfk_x16f(const float x) {
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x160 + H, 0xF, 0xF, false));
}
template <int H> static __device__ __forceinline__ uint32_t pfk_x16u(const uint32_t x) {
    return (uint32_t) __builtin_amdgcn_update_dpp(0, (int) x, 0x160 + H, 0xF, 0xF, false);
}
// one turn stage h = H for j = r (a0) and j = r + 16 (a1) against j ^ H: the lower index is a (k_pfk_words' order)
template <int H> static __device__ __forceinline__ void pfk_turn16(float & a0, float & a1, const int r) {
    const float p0 = pfk_x16f<H>(a0), p1 = pfk_x16f<H>(a1);
    if ((r & H) == 0) { a0 = __fadd_rn(a0, p0); a1 = __fadd_rn(a1, p1); }
    else              { a0 = __fsub_rn(p0, a0); a1 = __fsub_rn(p1, a1); }
}
template <int H> static __device__ __forceinline__ void pfk_max16(float & x, float & m) {   // the (|v|, v) rule against lane r ^ H
    const float px = pfk_x16f<H>(x), pm = pfk_x16f<H>(m);
    if (px > x || (px == x && pm > m)) { x = px; m = pm; }
}

template <int SWIZZLE = 0>
static __global__ void __launch_bounds__(PFK_NT) k_pfk_ffn_w64(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu,
        const uint4 * __restrict__ xc, const float * __restrict__ xd, uint4 * __restrict__ codes, float * __restrict__ scales,
        const int M, const int T, const int G) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    NO_DEVICE_CODE;   // the 4-bit matrix op is RDNA3's; ggml_cuda_pao_fk_supported never sends other chips here
#else
    __shared__ __align__(16) uint2 Wq[PFK_BM * PFK_S2];
    __shared__ __align__(16) uint2 Xq[PFK_BN * PFK_S2];
    __shared__ int   Wk[PFK_BM * PFK_SD];
    __shared__ float WD[PFK_BM * PFK_SB];
    __shared__ float Xd[PFK_BN * PFK_SD];
    __shared__ float Pa[PFK_WGM][PFK_BN], Pm[PFK_WGM][PFK_BN];   // W2: the 64-pair partner's (largest |v|, signed value) a token
    const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32, r = lane % 16, hi = lane / 16;
    const int wm = wave % PFK_WGM, wn = wave / PFK_WGM;
    uint32_t mb = blockIdx.x, tb = blockIdx.y;
    if constexpr (SWIZZLE > 0) {
        int smb = 0, stb = 0;
        pao_fk_swizzle_coords<SWIZZLE>((int) blockIdx.x, (int) blockIdx.y, (int) gridDim.x, (int) gridDim.y, smb, stb);
        mb = (uint32_t) smb;
        tb = (uint32_t) stb;
    }
    const int f0 = mb * 64, t0 = tb * PFK_BN;   // W2: a block = 64 features of gate AND up
    // W2: tile row rho -> (tensor, feature): fragment (rho >> 4) & 3 < 2 = gate, else up, of feature f0 + 32 (rho >> 6) +
    // 16 ((rho >> 4) & 1) + (rho & 15); the inner loop reads LDS by the tile row only, so it is not changed
    auto wfeat = [&](const int rho) { return f0 + (rho >> 6) * 32 + ((rho >> 4) & 1) * 16 + (rho & 15); };
    const size_t row_bytes = (size_t) (G / 4) * PFK_W64_BLK;
    constexpr int WI = PFK_BM * PFK_GS / PFK_NT, XI = PFK_BN * PFK_GS / PFK_NT;
    uint2 whr[WI]; uint2 wqr[WI][2]; float xdr[XI]; uint4 xqr[XI];
    auto load_regs = [&](const int g0) {   // no branch around the loads (an always-valid, 8-aligned address), as v2
#pragma unroll
        for (int i = 0; i < WI; ++i) {
            const int p = tid + i * PFK_NT, row = p / PFK_GS, g = g0 + p % PFK_GS, feat = wfeat(row);
            const bool ok = feat < M && g < G;
            const uintptr_t wb = ((row >> 4) & 2) ? (uintptr_t) Wu : (uintptr_t) Wg;   // fragments 2, 3 = up
            const uint8_t * b = (const uint8_t *) wb + (ok ? (size_t) feat * row_bytes + (size_t) (g / 4) * PFK_W64_BLK : (size_t) 0);
            whr[i] = *(const uint2 *) b;                                  // D, k0..k3, 0, 0
            const uint2 * q = (const uint2 *) (b + 8 + 16 * (g % 4));    // the group's 16 nibble bytes, two aligned 8-byte loads
            wqr[i][0] = q[0]; wqr[i][1] = q[1];
        }
#pragma unroll
        for (int i = 0; i < XI; ++i) {
            const int p = tid + i * PFK_NT, tok = p / PFK_GS, g = g0 + p % PFK_GS;
            const size_t q = t0 + tok < T && g < G ? (size_t) (t0 + tok) * G + g : (size_t) 0;
            xdr[i] = xd[q]; xqr[i] = xc[q];
        }
    };
    auto store_lds = [&](const int g0) {   // the bounds applied here, after the loads landed
#pragma unroll
        for (int i = 0; i < WI; ++i) {
            const int p = tid + i * PFK_NT, row = p / PFK_GS, g = p % PFK_GS, j = g % 4;
            const bool ok = wfeat(row) < M && g0 + g < G;
            Wq[row * PFK_S2 + 2 * g]     = ok ? make_uint2(wqr[i][0].x ^ 0x88888888u, wqr[i][0].y ^ 0x88888888u) : make_uint2(0u, 0u);
            Wq[row * PFK_S2 + 2 * g + 1] = ok ? make_uint2(wqr[i][1].x ^ 0x88888888u, wqr[i][1].y ^ 0x88888888u) : make_uint2(0u, 0u);
            const uint32_t kb = j < 2 ? whr[i].x >> (16 + 8 * j) : whr[i].y >> (8 * (j - 2));
            Wk[row * PFK_SD + g] = ok ? (int) (int8_t) (uint8_t) (kb & 0xffu) : 0;   // signed k, sign-extended
            if (j == 0) WD[row * PFK_SB + g / 4] = ok ? __half2float(__ushort_as_half((uint16_t) (whr[i].x & 0xffffu))) : 0.0f;   // fl16(D); the /63 is applied once to the finished sums (K64R-09)
        }
#pragma unroll
        for (int i = 0; i < XI; ++i) {
            const int p = tid + i * PFK_NT, tok = p / PFK_GS, g = p % PFK_GS;
            const bool ok = t0 + tok < T && g0 + g < G;
            const uint4 q = ok ? xqr[i] : make_uint4(0u, 0u, 0u, 0u);
            Xq[tok * PFK_S2 + 2 * g] = make_uint2(q.x, q.y); Xq[tok * PFK_S2 + 2 * g + 1] = make_uint2(q.z, q.w);
            Xd[tok * PFK_SD + g] = ok ? xdr[i] : 0.0f;
        }
    };
    float f[PFK_TN][PFK_TM][8];
#pragma unroll
    for (int a = 0; a < PFK_TN; ++a)
#pragma unroll
        for (int b = 0; b < PFK_TM; ++b)
#pragma unroll
            for (int e = 0; e < 8; ++e) f[a][b][e] = 0.0f;
    const int nst = (G + PFK_GS - 1) / PFK_GS;
    load_regs(0);
    for (int st = 0; st < nst; ++st) {
        if (st > 0) __syncthreads();   // every wave done with the last stage
        store_lds(st * PFK_GS); __syncthreads();
        if (st + 1 < nst) load_regs((st + 1) * PFK_GS);
#pragma unroll 1
        for (int i = 0; i < PFK_GS / 2; ++i) {   // a pair of groups (2i, 2i + 1): one word scale, one 128-block
            const int g = 2 * i;
            pfk_i2 a[PFK_TN][2][2]; float dx[PFK_TN][8];
#pragma unroll
            for (int tt = 0; tt < PFK_TN; ++tt) {
                const int tok = wn * PFK_WTN + tt * 16;
#pragma unroll
                for (int q = 0; q < 2; ++q)
#pragma unroll
                    for (int h = 0; h < 2; ++h) { const uint2 u = Xq[(tok + r) * PFK_S2 + 2 * (g + q) + h]; a[tt][q][h] = pfk_i2{(int) u.x, (int) u.y}; }
#pragma unroll
                for (int e = 0; e < 8; ++e) dx[tt][e] = Xd[(tok + 2 * e + hi) * PFK_SD + g];   // the per-64 scale (groups 2i, 2i + 1 equal)
            }
#pragma unroll
            for (int mm = 0; mm < PFK_TM; ++mm) {
                const int row = wm * PFK_WTM + mm * 16 + r;
                pfk_i2 b[2][2];
#pragma unroll
                for (int q = 0; q < 2; ++q)
#pragma unroll
                    for (int h = 0; h < 2; ++h) { const uint2 u = Wq[row * PFK_S2 + 2 * (g + q) + h]; b[q][h] = pfk_i2{(int) u.x, (int) u.y}; }
                const int k0 = Wk[row * PFK_SD + g], k1 = Wk[row * PFK_SD + g + 1];
                const float dd = WD[row * PFK_SB + g / 4];
#pragma unroll
                for (int tt = 0; tt < PFK_TN; ++tt) {
                    pfk_i8 c = {0, 0, 0, 0, 0, 0, 0, 0};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a[tt][0][0], true, b[0][0], c, false);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a[tt][0][1], true, b[0][1], c, false);
                    int tv[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) tv[e] = __mul24(c[e], k0);
                    c = pfk_i8{0, 0, 0, 0, 0, 0, 0, 0};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a[tt][1][0], true, b[1][0], c, false);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a[tt][1][1], true, b[1][1], c, false);
#pragma unroll
                    for (int e = 0; e < 8; ++e) tv[e] = __mul24(c[e], k1) + tv[e];
#pragma unroll
                    for (int e = 0; e < 8; ++e) f[tt][mm][e] = fmaf((float) tv[e], dx[tt][e] * dd, f[tt][mm][e]);
                    __builtin_amdgcn_sched_barrier(0);   // one tile's matrix result live at a time
                }
            }
        }
    }
    // W2 last step (spec-w2.md r0 sec 4): no F32. Per lane and token: g, u as k_pfk_mm_w64 stores them (f * (1/63)); the
    // SwiGLU value by the engine's silu; the 32-wide turn in k_pfk_words' order (h = 1, 2, 4, 8 across the 16 lanes of a
    // half-wave, a = the lower index; h = 16 inside the lane), x 1/sqrt(32); the per-64 (largest |v|, signed value) by the
    // lexicographic rule over the lane, the 16 lanes and the partner row-wave (wm ^ 1); codes and scale as k_pfk_words64.
    float v0[PFK_TN][8], v1[PFK_TN][8], am[PFK_TN][8], mv[PFK_TN][8];
#pragma unroll
    for (int tt = 0; tt < PFK_TN; ++tt)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float a0 = ggml_cuda_op_silu_single(f[tt][0][e] * (1.0f / 63.0f)) * (f[tt][2][e] * (1.0f / 63.0f));
            float a1 = ggml_cuda_op_silu_single(f[tt][1][e] * (1.0f / 63.0f)) * (f[tt][3][e] * (1.0f / 63.0f));
            pfk_turn16<1>(a0, a1, r); pfk_turn16<2>(a0, a1, r); pfk_turn16<4>(a0, a1, r); pfk_turn16<8>(a0, a1, r);
            const float b0 = __fadd_rn(a0, a1), b1 = __fsub_rn(a0, a1);   // h = 16: j = r (a) and j = r + 16 (b)
            a0 = __fmul_rn(b0, 0.17677669529663687f);
            a1 = __fmul_rn(b1, 0.17677669529663687f);
            float x = 0.0f, m = 0.0f;
            { const float t = fabsf(a0); if (t > x || (t == x && a0 > m)) { x = t; m = a0; } }
            { const float t = fabsf(a1); if (t > x || (t == x && a1 > m)) { x = t; m = a1; } }
            pfk_max16<1>(x, m); pfk_max16<2>(x, m); pfk_max16<4>(x, m); pfk_max16<8>(x, m);   // the 16 lanes of this half-wave
            v0[tt][e] = a0; v1[tt][e] = a1; am[tt][e] = x; mv[tt][e] = m;
            if (r == 0) { const int tl = wn * PFK_WTN + tt * 16 + 2 * e + hi; Pa[wm][tl] = x; Pm[wm][tl] = m; }
        }
    __syncthreads();   // every thread (no token bound before it): the partner row-wave's pairs are in Pa / Pm
#pragma unroll
    for (int tt = 0; tt < PFK_TN; ++tt)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int tl = wn * PFK_WTN + tt * 16 + 2 * e + hi, t = t0 + tl;
            float x = am[tt][e], m = mv[tt][e];
            const float px = Pa[wm ^ 1][tl], pm = Pm[wm ^ 1][tl];
            if (px > x || (px == x && pm > m)) { x = px; m = pm; }
            const float d  = m / -8.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            const int lo = min(15, (int) __fmaf_rn(v0[tt][e], id, 8.5f));
            const int hc = min(15, (int) __fmaf_rn(v1[tt][e], id, 8.5f));
            uint32_t w = ((uint32_t) (lo | (hc << 4)) ^ 0x88u) << (8 * (r % 4));   // byte r of the group's 16-byte word
            w |= pfk_x16u<1>(w);
            w |= pfk_x16u<2>(w);   // lanes 4k .. 4k + 3: word k
            const uint32_t w1 = pfk_x16u<4>(w), w2 = pfk_x16u<8>(w), w3 = pfk_x16u<12>(w);
            if (r == 0 && t < T) {
                const int64_t q = (int64_t) t * (M / 32) + 2 * mb + wm;
                codes[q]  = make_uint4(w, w1, w2, w3);
                scales[q] = d;
            }
        }
#endif
}

int ggml_cuda_pao_fk_swizzle() {
    static const int v = [] {
        const char * e = getenv("PAOAI_FK_SWIZZLE");
        if (!e || !e[0] || (e[0] == '0' && !e[1])) return 0;
        if (e[0] >= '1' && e[0] <= '3' && !e[1]) {
            const int sw = e[0] - '0';
            fprintf(stderr, "PAOAI_FK_SWIZZLE=%d: workgroup-bijective swizzle (M_GRP=%d)\n",
                    sw, sw == 1 ? 1 : (sw == 2 ? 2 : 4));
            return sw;
        }
        GGML_ABORT("PaoAI P4-L1: PAOAI_FK_SWIZZLE=%s is not 0, 1, 2 or 3", e);
    }();
    return v;
}

void ggml_cuda_pao_fk_mm_w64_swizzle(cudaStream_t s, const uint8_t * W, const uint4 * xc, const float * xd,
        float * D, const int M, const int T, const int G, const int swizzle) {
    GGML_ASSERT(swizzle >= 0 && swizzle <= 3);
    const dim3 grid((unsigned) ((M + PFK_BM - 1) / PFK_BM), (unsigned) ((T + PFK_BN - 1) / PFK_BN));
    const int sw = (grid.x <= 1 || grid.y <= 1) ? 0 : swizzle;
    switch (sw) {
        case 1:  k_pfk_mm_w64<1><<<grid, PFK_NT, 0, s>>>(W, xc, xd, D, M, T, G); break;
        case 2:  k_pfk_mm_w64<2><<<grid, PFK_NT, 0, s>>>(W, xc, xd, D, M, T, G); break;
        case 3:  k_pfk_mm_w64<3><<<grid, PFK_NT, 0, s>>>(W, xc, xd, D, M, T, G); break;
        default: k_pfk_mm_w64<0><<<grid, PFK_NT, 0, s>>>(W, xc, xd, D, M, T, G); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_pao_fk_ffn_w64_swizzle(cudaStream_t s, const uint8_t * Wg, const uint8_t * Wu, const uint8_t * xw,
        const int64_t nx, uint8_t * words, const int M, const int T, const int G, const int swizzle) {
    GGML_ASSERT(swizzle >= 0 && swizzle <= 3);
    const int64_t ng = (int64_t) T * M / 32;
    const dim3 grid((unsigned) (M / 64), (unsigned) ((T + PFK_BN - 1) / PFK_BN));
    const int sw = (grid.x <= 1 || grid.y <= 1) ? 0 : swizzle;
    const uint4 * xc = (const uint4 *) xw;
    const float * xd = (const float *) (xw + (size_t) nx / 32 * 16);
    uint4 * codes = (uint4 *) words;
    float * scales = (float *) (words + (size_t) ng * 16);
    switch (sw) {
        case 1:  k_pfk_ffn_w64<1><<<grid, PFK_NT, 0, s>>>(Wg, Wu, xc, xd, codes, scales, M, T, G); break;
        case 2:  k_pfk_ffn_w64<2><<<grid, PFK_NT, 0, s>>>(Wg, Wu, xc, xd, codes, scales, M, T, G); break;
        case 3:  k_pfk_ffn_w64<3><<<grid, PFK_NT, 0, s>>>(Wg, Wu, xc, xd, codes, scales, M, T, G); break;
        default: k_pfk_ffn_w64<0><<<grid, PFK_NT, 0, s>>>(Wg, Wu, xc, xd, codes, scales, M, T, G); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

// W2: one launch for gate + up + SwiGLU + the per-64 words (spec-w2.md r0 sec 4). xw = the input's words (codes, then scales)
static void pfk_ffn_launch(cudaStream_t s, const uint8_t * Wg, const uint8_t * Wu, const uint8_t * xw, const int64_t nx,
        uint8_t * words, const int M, const int T, const int G) {
    const int lds_pack = ggml_cuda_pao_fk_lds_pack();
    const int sched    = ggml_cuda_pao_fk_sched();
    const int dd_hoist = ggml_cuda_pao_fk_dd_hoist();
    if ((lds_pack | sched | dd_hoist) != 0) {
        ggml_cuda_pao_fk_ffn_w64_p6(s, Wg, Wu, xw, nx, words, M, T, G,
                                    ggml_cuda_pao_fk_swizzle(), lds_pack, sched, dd_hoist);
        return;
    }
    ggml_cuda_pao_fk_ffn_w64_swizzle(s, Wg, Wu, xw, nx, words, M, T, G, ggml_cuda_pao_fk_swizzle());
}
// end W2 kernel

// ---- P6 (spec-phase6-ffn-kernel.md r1): faster FFN inner-loop math (default 0) ----
int ggml_cuda_pao_fk_lds_pack() {
    static const int v = [] {
        const char * e = getenv("PAOAI_FK_LDS_PACK");
        if (!e || !e[0] || (e[0] == '0' && !e[1])) return 0;
        if (e[0] == '1' && !e[1]) {
            fprintf(stderr, "PAOAI_FK_LDS_PACK=1: packed LDS (Wk i8 + Xd dedup + Pa/Pm union)\n");
            return 1;
        }
        GGML_ABORT("PaoAI P6-L1: PAOAI_FK_LDS_PACK=%s is not 0 or 1", e);
    }();
    return v;
}

int ggml_cuda_pao_fk_sched() {
    static const int v = [] {
        const char * e = getenv("PAOAI_FK_SCHED");
        if (!e || !e[0] || (e[0] == '0' && !e[1])) return 0;
        if ((e[0] == '1' || e[0] == '2') && !e[1]) {
            const int sv = e[0] - '0';
            fprintf(stderr, "PAOAI_FK_SCHED=%d: %s\n",
                    sv, sv == 1 ? "2-tile WMMA/VALU interleave" : "PFK_GS=4 half-stage (<=24KiB, 8w/SIMD)");
            return sv;
        }
        GGML_ABORT("PaoAI P6-L2: PAOAI_FK_SCHED=%s is not 0, 1 or 2", e);
    }();
    return v;
}

int ggml_cuda_pao_fk_dd_hoist() {
    static const int v = [] {
        const char * e = getenv("PAOAI_FK_DD_HOIST");
        if (!e || !e[0] || (e[0] == '0' && !e[1])) return 0;
        if (e[0] == '1' && !e[1]) {
            fprintf(stderr, "PAOAI_FK_DD_HOIST=1: hoisted 128-blk dd scale multiply\n");
            return 1;
        }
        GGML_ABORT("PaoAI P6-L3: PAOAI_FK_DD_HOIST=%s is not 0 or 1", e);
    }();
    return v;
}

#if !defined(__HIP_DEVICE_COMPILE__) || defined(RDNA3)
template <int GS, int WI, int XI, bool PACK_LDS, bool IS_FFN>
static __device__ __forceinline__ void pfk_p6_load_regs(
        const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu,
        const uint4 * __restrict__ xc, const float * __restrict__ xd,
        const int tid, const int m0_or_f0, const int t0, const int M, const int T, const int G,
        const size_t row_bytes, const int g0,
        uint32_t (&whr)[WI], uint2 (&wqr)[WI][2], float (&xdr)[XI], uint4 (&xqr)[XI]) {
    const int j_tid = tid & 3;
    const size_t h_off = (j_tid < 2) ? (size_t) 0 : (size_t) 4;
#pragma unroll
    for (int i = 0; i < WI; ++i) {
        const int p = tid + i * PFK_NT, row = p / GS, g = g0 + p % GS;
        const int feat = IS_FFN ? (m0_or_f0 + (row >> 6) * 32 + ((row >> 4) & 1) * 16 + (row & 15)) : (m0_or_f0 + row);
        const bool ok = feat < M && g < G;
        const uintptr_t wb = IS_FFN ? (((row >> 4) & 2) ? (uintptr_t) Wu : (uintptr_t) Wg) : (uintptr_t) Wg;
        const uint8_t * b = (const uint8_t *) wb + (ok ? (size_t) feat * row_bytes + (size_t) (g / 4) * PFK_W64_BLK : (size_t) 0);
        whr[i] = *(const uint32_t *) (b + (ok ? h_off : (size_t) 0));
        const uint2 * q = (const uint2 *) (b + 8 + 16 * (g % 4));
        wqr[i][0] = q[0];
        wqr[i][1] = q[1];
    }
#pragma unroll
    for (int i = 0; i < XI; ++i) {
        const int p = tid + i * PFK_NT, tok = p / GS, g = g0 + p % GS;
        const size_t q = t0 + tok < T && g < G ? (size_t) (t0 + tok) * G + g : (size_t) 0;
        xdr[i] = xd[q];
        xqr[i] = xc[q];
    }
}

template <int GS, int S2, int SB, int WK_STRIDE, int XD_STRIDE, int WI, int XI, bool PACK_LDS, bool IS_FFN, typename WkT>
static __device__ __forceinline__ void pfk_p6_store_lds(
        const int tid, const int m0_or_f0, const int t0, const int M, const int T, const int G, const int g0,
        const uint32_t (&whr)[WI], const uint2 (&wqr)[WI][2], const float (&xdr)[XI], const uint4 (&xqr)[XI],
        uint2 * __restrict__ Wq, uint2 * __restrict__ Xq, WkT * __restrict__ Wk,
        float * __restrict__ WD, float * __restrict__ Xd) {
#pragma unroll
    for (int i = 0; i < WI; ++i) {
        const int p = tid + i * PFK_NT, row = p / GS, g = p % GS, j = g % 4;
        const int feat = IS_FFN ? (m0_or_f0 + (row >> 6) * 32 + ((row >> 4) & 1) * 16 + (row & 15)) : (m0_or_f0 + row);
        const bool ok = feat < M && g0 + g < G;
        Wq[row * S2 + 2 * g]     = ok ? make_uint2(wqr[i][0].x ^ 0x88888888u, wqr[i][0].y ^ 0x88888888u) : make_uint2(0u, 0u);
        Wq[row * S2 + 2 * g + 1] = ok ? make_uint2(wqr[i][1].x ^ 0x88888888u, wqr[i][1].y ^ 0x88888888u) : make_uint2(0u, 0u);
        const uint32_t kb = ((j & 1) == 0) ? ((j == 0) ? (whr[i] >> 16) : whr[i]) : ((j == 1) ? (whr[i] >> 24) : (whr[i] >> 8));
        Wk[row * WK_STRIDE + g] = ok ? (WkT) (int8_t) (uint8_t) (kb & 0xffu) : (WkT) 0;
        if (j == 0) {
            WD[row * SB + g / 4] = ok ? __half2float(__ushort_as_half((uint16_t) (whr[i] & 0xffffu))) : 0.0f;
        }
    }
#pragma unroll
    for (int i = 0; i < XI; ++i) {
        const int p = tid + i * PFK_NT, tok = p / GS, g = p % GS;
        const bool ok = t0 + tok < T && g0 + g < G;
        const uint4 q = ok ? xqr[i] : make_uint4(0u, 0u, 0u, 0u);
        Xq[tok * S2 + 2 * g]     = make_uint2(q.x, q.y);
        Xq[tok * S2 + 2 * g + 1] = make_uint2(q.z, q.w);
        if constexpr (PACK_LDS) {
            if ((g & 1) == 0) {
                Xd[tok * XD_STRIDE + (g >> 1)] = ok ? xdr[i] : 0.0f;
            }
        } else {
            Xd[tok * XD_STRIDE + g] = ok ? xdr[i] : 0.0f;
        }
    }
}

template <int GS, int S2, int SB, int WK_STRIDE, int XD_STRIDE, bool PACK_LDS, int SCHED, int DD_HOIST, typename WkT>
static __device__ __forceinline__ void pfk_p6_math_loop(
        const uint2 * __restrict__ Wq, const uint2 * __restrict__ Xq,
        const WkT * __restrict__ Wk, const float * __restrict__ WD, const float * __restrict__ Xd,
        const int wm, const int wn, const int r, const int hi,
        float (&f)[PFK_TN][PFK_TM][8]) {
    if constexpr (DD_HOIST == 0) {
#pragma unroll 1
        for (int i = 0; i < GS / 2; ++i) {
            const int g = 2 * i;
            const int xd_g = PACK_LDS ? i : g;
            pfk_i2 a[PFK_TN][2][2];
            float dx[PFK_TN][8];
#pragma unroll
            for (int tt = 0; tt < PFK_TN; ++tt) {
                const int tok = wn * PFK_WTN + tt * 16;
#pragma unroll
                for (int q = 0; q < 2; ++q) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint2 u = Xq[(tok + r) * S2 + 2 * (g + q) + h];
                        a[tt][q][h] = pfk_i2{(int) u.x, (int) u.y};
                    }
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    dx[tt][e] = Xd[(tok + 2 * e + hi) * XD_STRIDE + xd_g];
                }
            }
#pragma unroll
            for (int mm = 0; mm < PFK_TM; ++mm) {
                const int row = wm * PFK_WTM + mm * 16 + r;
                pfk_i2 b[2][2];
#pragma unroll
                for (int q = 0; q < 2; ++q) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint2 u = Wq[row * S2 + 2 * (g + q) + h];
                        b[q][h] = pfk_i2{(int) u.x, (int) u.y};
                    }
                }
                const int k0 = (int) Wk[row * WK_STRIDE + g];
                const int k1 = (int) Wk[row * WK_STRIDE + g + 1];
                const float dd = WD[row * SB + g / 4];
                if constexpr (SCHED == 1) {
                    pfk_i8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
                    c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a[0][0][0], true, b[0][0], c0, false);
                    c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a[0][0][1], true, b[0][1], c0, false);
                    pfk_i8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a[1][0][0], true, b[0][0], c1, false);
                    c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a[1][0][1], true, b[0][1], c1, false);
                    int tv0[8], tv1[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        tv0[e] = __mul24(c0[e], k0);
                        tv1[e] = __mul24(c1[e], k0);
                    }
                    c0 = pfk_i8{0, 0, 0, 0, 0, 0, 0, 0};
                    c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a[0][1][0], true, b[1][0], c0, false);
                    c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a[0][1][1], true, b[1][1], c0, false);
                    c1 = pfk_i8{0, 0, 0, 0, 0, 0, 0, 0};
                    c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a[1][1][0], true, b[1][0], c1, false);
                    c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a[1][1][1], true, b[1][1], c1, false);
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        tv0[e] = __mul24(c0[e], k1) + tv0[e];
                        tv1[e] = __mul24(c1[e], k1) + tv1[e];
                    }
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        f[0][mm][e] = fmaf((float) tv0[e], dx[0][e] * dd, f[0][mm][e]);
                        f[1][mm][e] = fmaf((float) tv1[e], dx[1][e] * dd, f[1][mm][e]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                } else {
#pragma unroll
                    for (int tt = 0; tt < PFK_TN; ++tt) {
                        pfk_i8 c = {0, 0, 0, 0, 0, 0, 0, 0};
                        c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a[tt][0][0], true, b[0][0], c, false);
                        c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a[tt][0][1], true, b[0][1], c, false);
                        int tv[8];
#pragma unroll
                        for (int e = 0; e < 8; ++e) tv[e] = __mul24(c[e], k0);
                        c = pfk_i8{0, 0, 0, 0, 0, 0, 0, 0};
                        c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a[tt][1][0], true, b[1][0], c, false);
                        c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a[tt][1][1], true, b[1][1], c, false);
#pragma unroll
                        for (int e = 0; e < 8; ++e) tv[e] = __mul24(c[e], k1) + tv[e];
#pragma unroll
                        for (int e = 0; e < 8; ++e) f[tt][mm][e] = fmaf((float) tv[e], dx[tt][e] * dd, f[tt][mm][e]);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
        }
    } else {
        // P6-L3 (DD_HOIST == 1): hoist shared 128-blk WD[row * SB + p] across pairs g0 = 4p, g1 = 4p + 2.
        // Loop tt outside mm and preload dx0/dx1 (plus a0/a1 when SCHED != 2) once per tt; for SCHED == 2, stream a_tmp on demand.
#pragma unroll 1
        for (int p = 0; p < GS / 4; ++p) {
            const int g0 = 4 * p;
            const int g1 = 4 * p + 2;
            const int xd_g0 = PACK_LDS ? (2 * p) : g0;
            const int xd_g1 = PACK_LDS ? (2 * p + 1) : g1;
#pragma unroll
            for (int tt = 0; tt < PFK_TN; ++tt) {
                const int tok = wn * PFK_WTN + tt * 16;
                float dx0[8], dx1[8];
                if constexpr (SCHED != 2) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        dx0[e] = Xd[(tok + 2 * e + hi) * XD_STRIDE + xd_g0];
                        dx1[e] = Xd[(tok + 2 * e + hi) * XD_STRIDE + xd_g1];
                    }
                }
                pfk_i2 a0[(SCHED == 2) ? 1 : 2][2];
                if constexpr (SCHED != 2) {
#pragma unroll
                    for (int q = 0; q < 2; ++q) {
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const uint2 u0 = Xq[(tok + r) * S2 + 2 * (g0 + q) + h];
                            a0[q][h] = pfk_i2{(int) u0.x, (int) u0.y};
                        }
                    }
                }
#pragma unroll
                for (int mm = 0; mm < PFK_TM; ++mm) {
                    const int row = wm * PFK_WTM + mm * 16 + r;
                    pfk_i2 a_tmp[2], b[2];
                    if constexpr (SCHED == 2) {
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const uint2 u0 = Xq[(tok + r) * S2 + 2 * g0 + h];
                            a_tmp[h] = pfk_i2{(int) u0.x, (int) u0.y};
                        }
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint2 u0 = Wq[row * S2 + 2 * g0 + h];
                        b[h] = pfk_i2{(int) u0.x, (int) u0.y};
                    }
                    pfk_i8 c = {0, 0, 0, 0, 0, 0, 0, 0};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, (SCHED == 2) ? a_tmp[0] : a0[0][0], true, b[0], c, false);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, (SCHED == 2) ? a_tmp[1] : a0[0][1], true, b[1], c, false);
                    const int k0 = (int) Wk[row * WK_STRIDE + g0];
                    int tv[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) tv[e] = __mul24(c[e], k0);
                    if constexpr (SCHED == 2) {
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const uint2 u0 = Xq[(tok + r) * S2 + 2 * (g0 + 1) + h];
                            a_tmp[h] = pfk_i2{(int) u0.x, (int) u0.y};
                        }
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint2 u0 = Wq[row * S2 + 2 * (g0 + 1) + h];
                        b[h] = pfk_i2{(int) u0.x, (int) u0.y};
                    }
                    c = pfk_i8{0, 0, 0, 0, 0, 0, 0, 0};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, (SCHED == 2) ? a_tmp[0] : a0[(SCHED == 2) ? 0 : 1][0], true, b[0], c, false);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, (SCHED == 2) ? a_tmp[1] : a0[(SCHED == 2) ? 0 : 1][1], true, b[1], c, false);
                    if constexpr (SCHED == 2) __builtin_amdgcn_sched_barrier(0);
                    const int k1 = (int) Wk[row * WK_STRIDE + g0 + 1];
                    float sub[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        tv[e] = __mul24(c[e], k1) + tv[e];
                        const float d0v = (SCHED == 2) ? Xd[(tok + 2 * e + hi) * XD_STRIDE + xd_g0] : dx0[e];
                        sub[e] = (float) tv[e] * d0v;
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint2 u1 = Xq[(tok + r) * S2 + 2 * g1 + h];
                        const uint2 uw = Wq[row * S2 + 2 * g1 + h];
                        a_tmp[h] = pfk_i2{(int) u1.x, (int) u1.y};
                        b[h]  = pfk_i2{(int) uw.x, (int) uw.y};
                    }
                    c = pfk_i8{0, 0, 0, 0, 0, 0, 0, 0};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a_tmp[0], true, b[0], c, false);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a_tmp[1], true, b[1], c, false);
                    const int k2 = (int) Wk[row * WK_STRIDE + g1];
#pragma unroll
                    for (int e = 0; e < 8; ++e) tv[e] = __mul24(c[e], k2);
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint2 u1 = Xq[(tok + r) * S2 + 2 * (g1 + 1) + h];
                        const uint2 uw = Wq[row * S2 + 2 * (g1 + 1) + h];
                        a_tmp[h] = pfk_i2{(int) u1.x, (int) u1.y};
                        b[h]  = pfk_i2{(int) uw.x, (int) uw.y};
                    }
                    c = pfk_i8{0, 0, 0, 0, 0, 0, 0, 0};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a_tmp[0], true, b[0], c, false);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a_tmp[1], true, b[1], c, false);
                    const int k3 = (int) Wk[row * WK_STRIDE + g1 + 1];
                    const float dd = WD[row * SB + p];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        tv[e] = __mul24(c[e], k3) + tv[e];
                        const float d1v = (SCHED == 2) ? Xd[(tok + 2 * e + hi) * XD_STRIDE + xd_g1] : dx1[e];
                        sub[e] = fmaf((float) tv[e], d1v, sub[e]);
                        f[tt][mm][e] = fmaf(sub[e], dd, f[tt][mm][e]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }
}

template <int LDS_PACK, int SCHED, int DD_HOIST>
static __device__ __forceinline__ void pfk_mm_w64_p6_body(
        const uint8_t * __restrict__ W, const uint4 * __restrict__ xc,
        const float * __restrict__ xd, float * __restrict__ D,
        const int M, const int T, const int G, const int swizzle) {
    constexpr int GS = (SCHED == 2) ? 4 : 8;
    constexpr bool PACK_LDS = (LDS_PACK == 1) || (SCHED == 2);
    constexpr int S2 = GS * 2 + 1;
    constexpr int SB = GS / 4 + 1;
    constexpr int WK_STRIDE = PACK_LDS ? ((GS == 8) ? 12 : 8) : (GS + 1);
    constexpr int XD_STRIDE = PACK_LDS ? (GS / 2 + 1) : (GS + 1);
    using WkT = typename std::conditional<PACK_LDS, int8_t, int>::type;

    __shared__ __align__(16) uint2 Wq[PFK_BM * S2];
    __shared__ __align__(16) uint2 Xq[PFK_BN * S2];
    __shared__ WkT   Wk[PFK_BM * WK_STRIDE];
    __shared__ float WD[PFK_BM * SB];
    __shared__ float Xd[PFK_BN * XD_STRIDE];

    const int tid = threadIdx.x, lane = tid % 32, r = lane % 16, hi = lane / 16;
    const int wave = __builtin_amdgcn_readfirstlane(tid / 32);
    const int wm = wave % PFK_WGM, wn = wave / PFK_WGM;
    int mb = (int) blockIdx.x, tb = (int) blockIdx.y;
    if (swizzle > 0) {
        pao_fk_swizzle_coords_rt(swizzle, (int) blockIdx.x, (int) blockIdx.y, (int) gridDim.x, (int) gridDim.y, mb, tb);
    }
    const int m0 = mb * PFK_BM, t0 = tb * PFK_BN;
    const size_t row_bytes = (size_t) (G / 4) * PFK_W64_BLK;
    constexpr int WI = PFK_BM * GS / PFK_NT, XI = PFK_BN * GS / PFK_NT;
    uint32_t whr[WI]; uint2 wqr[WI][2]; float xdr[XI]; uint4 xqr[XI];
    float f[PFK_TN][PFK_TM][8];
#pragma unroll
    for (int a = 0; a < PFK_TN; ++a)
#pragma unroll
        for (int b = 0; b < PFK_TM; ++b)
#pragma unroll
            for (int e = 0; e < 8; ++e) f[a][b][e] = 0.0f;
    const int nst = (G + GS - 1) / GS;
    constexpr bool PREFETCH_STAGE = (DD_HOIST == 0);
    if constexpr (PREFETCH_STAGE) {
        pfk_p6_load_regs<GS, WI, XI, PACK_LDS, false>(W, nullptr, xc, xd, tid, m0, t0, M, T, G, row_bytes, 0, whr, wqr, xdr, xqr);
    }
    for (int st = 0; st < nst; ++st) {
        if (st > 0) __syncthreads();
        if constexpr (!PREFETCH_STAGE) {
            pfk_p6_load_regs<GS, WI, XI, PACK_LDS, false>(W, nullptr, xc, xd, tid, m0, t0, M, T, G, row_bytes, st * GS, whr, wqr, xdr, xqr);
        }
        pfk_p6_store_lds<GS, S2, SB, WK_STRIDE, XD_STRIDE, WI, XI, PACK_LDS, false, WkT>(
            tid, m0, t0, M, T, G, st * GS, whr, wqr, xdr, xqr, Wq, Xq, Wk, WD, Xd);
        __syncthreads();
        if constexpr (PREFETCH_STAGE) {
            if (st + 1 < nst) {
                pfk_p6_load_regs<GS, WI, XI, PACK_LDS, false>(W, nullptr, xc, xd, tid, m0, t0, M, T, G, row_bytes, (st + 1) * GS, whr, wqr, xdr, xqr);
            }
        }
        pfk_p6_math_loop<GS, S2, SB, WK_STRIDE, XD_STRIDE, PACK_LDS, SCHED, DD_HOIST, WkT>(
            Wq, Xq, Wk, WD, Xd, wm, wn, r, hi, f);
    }
#pragma unroll
    for (int tt = 0; tt < PFK_TN; ++tt)
#pragma unroll
        for (int mm = 0; mm < PFK_TM; ++mm) {
            const int m = m0 + wm * PFK_WTM + mm * 16 + r;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int tt_ = t0 + wn * PFK_WTN + tt * 16 + 2 * e + hi;
                if (m < M && tt_ < T) D[(size_t) tt_ * M + m] = f[tt][mm][e] * (1.0f / 63.0f);
            }
        }
}

template <int LDS_PACK, int SCHED, int DD_HOIST>
static __device__ __forceinline__ void pfk_ffn_w64_p6_body(
        const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu,
        const uint4 * __restrict__ xc, const float * __restrict__ xd,
        uint4 * __restrict__ codes, float * __restrict__ scales,
        const int M, const int T, const int G, const int swizzle) {
    constexpr int GS = (SCHED == 2) ? 4 : 8;
    constexpr bool PACK_LDS = (LDS_PACK == 1) || (SCHED == 2);
    constexpr int S2 = GS * 2 + 1;
    constexpr int SB = GS / 4 + 1;
    constexpr int WK_STRIDE = PACK_LDS ? ((GS == 8) ? 12 : 8) : (GS + 1);
    constexpr int XD_STRIDE = PACK_LDS ? (GS / 2 + 1) : (GS + 1);
    using WkT = typename std::conditional<PACK_LDS, int8_t, int>::type;

    __shared__ union {
        __align__(16) uint2 Wq[PFK_BM * S2];
        struct {
            float Pa[PFK_WGM][PFK_BN];
            float Pm[PFK_WGM][PFK_BN];
        } ep;
    } wq_ep;
    __shared__ __align__(16) uint2 Xq[PFK_BN * S2];
    __shared__ WkT   Wk[PFK_BM * WK_STRIDE];
    __shared__ float WD[PFK_BM * SB];
    __shared__ float Xd[PFK_BN * XD_STRIDE];
    struct EpSepFull { float Pa[PFK_WGM][PFK_BN]; float Pm[PFK_WGM][PFK_BN]; };
    struct EpSepNone {};
    __shared__ typename std::conditional<PACK_LDS, EpSepNone, EpSepFull>::type ep_sep;

    const int tid = threadIdx.x, lane = tid % 32, r = lane % 16, hi = lane / 16;
    const int wave = __builtin_amdgcn_readfirstlane(tid / 32);
    const int wm = wave % PFK_WGM, wn = wave / PFK_WGM;
    int mb = (int) blockIdx.x, tb = (int) blockIdx.y;
    if (swizzle > 0) {
        pao_fk_swizzle_coords_rt(swizzle, (int) blockIdx.x, (int) blockIdx.y, (int) gridDim.x, (int) gridDim.y, mb, tb);
    }
    const int f0 = mb * 64, t0 = tb * PFK_BN;
    const size_t row_bytes = (size_t) (G / 4) * PFK_W64_BLK;
    constexpr int WI = PFK_BM * GS / PFK_NT, XI = PFK_BN * GS / PFK_NT;
    uint32_t whr[WI]; uint2 wqr[WI][2]; float xdr[XI]; uint4 xqr[XI];
    float f[PFK_TN][PFK_TM][8];
#pragma unroll
    for (int a = 0; a < PFK_TN; ++a)
#pragma unroll
        for (int b = 0; b < PFK_TM; ++b)
#pragma unroll
            for (int e = 0; e < 8; ++e) f[a][b][e] = 0.0f;
    const int nst = (G + GS - 1) / GS;
    constexpr bool PREFETCH_STAGE = (DD_HOIST == 0);
    if constexpr (PREFETCH_STAGE) {
        pfk_p6_load_regs<GS, WI, XI, PACK_LDS, true>(Wg, Wu, xc, xd, tid, f0, t0, M, T, G, row_bytes, 0, whr, wqr, xdr, xqr);
    }
    for (int st = 0; st < nst; ++st) {
        if constexpr (!PREFETCH_STAGE) {
            pfk_p6_load_regs<GS, WI, XI, PACK_LDS, true>(Wg, Wu, xc, xd, tid, f0, t0, M, T, G, row_bytes, st * GS, whr, wqr, xdr, xqr);
        }
        if (st > 0) __syncthreads();
        pfk_p6_store_lds<GS, S2, SB, WK_STRIDE, XD_STRIDE, WI, XI, PACK_LDS, true, WkT>(
            tid, f0, t0, M, T, G, st * GS, whr, wqr, xdr, xqr, wq_ep.Wq, Xq, Wk, WD, Xd);
        __syncthreads();
        if constexpr (PREFETCH_STAGE) {
            if (st + 1 < nst) {
                pfk_p6_load_regs<GS, WI, XI, PACK_LDS, true>(Wg, Wu, xc, xd, tid, f0, t0, M, T, G, row_bytes, (st + 1) * GS, whr, wqr, xdr, xqr);
            }
        }
        pfk_p6_math_loop<GS, S2, SB, WK_STRIDE, XD_STRIDE, PACK_LDS, SCHED, DD_HOIST, WkT>(
            wq_ep.Wq, Xq, Wk, WD, Xd, wm, wn, r, hi, f);
    }
    // Mandatory barrier before epilogue writes Pa/Pm over aliased Wq union (`M3`).
    if constexpr (PACK_LDS) {
        __syncthreads();
    }
    float (* Pa)[PFK_BN] = nullptr;
    float (* Pm)[PFK_BN] = nullptr;
    if constexpr (PACK_LDS) {
        Pa = wq_ep.ep.Pa;
        Pm = wq_ep.ep.Pm;
    } else {
        Pa = ep_sep.Pa;
        Pm = ep_sep.Pm;
    }
    float v0[PFK_TN][8], v1[PFK_TN][8];
#pragma unroll
    for (int tt = 0; tt < PFK_TN; ++tt)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float a0 = ggml_cuda_op_silu_single(f[tt][0][e] * (1.0f / 63.0f)) * (f[tt][2][e] * (1.0f / 63.0f));
            float a1 = ggml_cuda_op_silu_single(f[tt][1][e] * (1.0f / 63.0f)) * (f[tt][3][e] * (1.0f / 63.0f));
            pfk_turn16<1>(a0, a1, r); pfk_turn16<2>(a0, a1, r); pfk_turn16<4>(a0, a1, r); pfk_turn16<8>(a0, a1, r);
            const float b0 = __fadd_rn(a0, a1), b1 = __fsub_rn(a0, a1);
            a0 = __fmul_rn(b0, 0.17677669529663687f);
            a1 = __fmul_rn(b1, 0.17677669529663687f);
            float x = 0.0f, m = 0.0f;
            { const float t = fabsf(a0); if (t > x || (t == x && a0 > m)) { x = t; m = a0; } }
            { const float t = fabsf(a1); if (t > x || (t == x && a1 > m)) { x = t; m = a1; } }
            pfk_max16<1>(x, m); pfk_max16<2>(x, m); pfk_max16<4>(x, m); pfk_max16<8>(x, m);
            v0[tt][e] = a0; v1[tt][e] = a1;
            if (r == 0) { const int tl = wn * PFK_WTN + tt * 16 + 2 * e + hi; Pa[wm][tl] = x; Pm[wm][tl] = m; }
        }
    __syncthreads();
#pragma unroll
    for (int tt = 0; tt < PFK_TN; ++tt)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int tl = wn * PFK_WTN + tt * 16 + 2 * e + hi, t = t0 + tl;
            float x = Pa[wm][tl], m = Pm[wm][tl];
            const float px = Pa[wm ^ 1][tl], pm = Pm[wm ^ 1][tl];
            if (px > x || (px == x && pm > m)) { x = px; m = pm; }
            const float d  = m / -8.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            const int lo = min(15, (int) __fmaf_rn(v0[tt][e], id, 8.5f));
            const int hc = min(15, (int) __fmaf_rn(v1[tt][e], id, 8.5f));
            uint32_t w = ((uint32_t) (lo | (hc << 4)) ^ 0x88u) << (8 * (r % 4));
            w |= pfk_x16u<1>(w);
            w |= pfk_x16u<2>(w);
            const uint32_t w1 = pfk_x16u<4>(w), w2 = pfk_x16u<8>(w), w3 = pfk_x16u<12>(w);
            if (r == 0 && t < T) {
                const int64_t q = (int64_t) t * (M / 32) + 2 * mb + wm;
                codes[q]  = make_uint4(w, w1, w2, w3);
                scales[q] = d;
            }
        }
}
#endif

#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
#define PFK_P6_MM_BODY(LP, SC, DH) NO_DEVICE_CODE
#define PFK_P6_FFN_BODY(LP, SC, DH) NO_DEVICE_CODE
#else
#define PFK_P6_MM_BODY(LP, SC, DH) pfk_mm_w64_p6_body<LP, SC, DH>(W, xc, xd, D, M, T, G, swizzle)
#define PFK_P6_FFN_BODY(LP, SC, DH) pfk_ffn_w64_p6_body<LP, SC, DH>(Wg, Wu, xc, xd, codes, scales, M, T, G, swizzle)
#endif

#define PFK_P6_DEFINE_KERNELS(LP, SC, DH, MIN_WAVES) \
static __global__ void __launch_bounds__(PFK_NT, MIN_WAVES) \
k_pfk_mm_w64_p6_##LP##_##SC##_##DH(const uint8_t * __restrict__ W, const uint4 * __restrict__ xc, \
        const float * __restrict__ xd, float * __restrict__ D, const int M, const int T, const int G, const int swizzle) { \
    PFK_P6_MM_BODY(LP, SC, DH); \
} \
static __global__ void __launch_bounds__(PFK_NT, MIN_WAVES) \
k_pfk_ffn_w64_p6_##LP##_##SC##_##DH(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu, \
        const uint4 * __restrict__ xc, const float * __restrict__ xd, uint4 * __restrict__ codes, float * __restrict__ scales, \
        const int M, const int T, const int G, const int swizzle) { \
    PFK_P6_FFN_BODY(LP, SC, DH); \
}

// Launch bounds min-waves-per-SIMD:
// - SCHED == 2: 8 waves/SIMD (4 WGs/WGP, VGPR <= 192, LDS = 22,016 B <= 24,576 B)
// - LDS_PACK == 1 (SCHED != 2): 6 waves/SIMD (3 WGs/WGP, VGPR <= 240, LDS = 40,448 B <= 40,960 B)
// - LDS_PACK == 0 (SCHED != 2): 4 waves/SIMD (default min=1, LDS = 45,568/47,616 B)
PFK_P6_DEFINE_KERNELS(1, 0, 0, 6)
PFK_P6_DEFINE_KERNELS(0, 1, 0, 1)
PFK_P6_DEFINE_KERNELS(1, 1, 0, 6)
PFK_P6_DEFINE_KERNELS(0, 2, 0, 8)
PFK_P6_DEFINE_KERNELS(1, 2, 0, 8)
PFK_P6_DEFINE_KERNELS(0, 0, 1, 1)
PFK_P6_DEFINE_KERNELS(1, 0, 1, 6)
PFK_P6_DEFINE_KERNELS(0, 1, 1, 1)
PFK_P6_DEFINE_KERNELS(1, 1, 1, 6)
PFK_P6_DEFINE_KERNELS(0, 2, 1, 8)
PFK_P6_DEFINE_KERNELS(1, 2, 1, 8)

void ggml_cuda_pao_fk_mm_w64_p6(cudaStream_t s, const uint8_t * W, const uint4 * xc, const float * xd,
        float * D, const int M, const int T, const int G, const int swizzle,
        const int lds_pack, const int sched, const int dd_hoist) {
    GGML_ASSERT(swizzle >= 0 && swizzle <= 3);
    GGML_ASSERT(lds_pack >= 0 && lds_pack <= 1);
    GGML_ASSERT(sched >= 0 && sched <= 2);
    GGML_ASSERT(dd_hoist >= 0 && dd_hoist <= 1);
    GGML_ASSERT(G > 0 && G % 4 == 0);
    if ((lds_pack | sched | dd_hoist) == 0) {
        ggml_cuda_pao_fk_mm_w64_swizzle(s, W, xc, xd, D, M, T, G, swizzle);
        return;
    }
    const dim3 grid((unsigned) ((M + PFK_BM - 1) / PFK_BM), (unsigned) ((T + PFK_BN - 1) / PFK_BN));
    const int sw = (grid.x <= 1 || grid.y <= 1) ? 0 : swizzle;
    const int key = (lds_pack << 4) | (sched << 1) | dd_hoist;
    switch (key) {
        case (1 << 4) | (0 << 1) | 0: k_pfk_mm_w64_p6_1_0_0<<<grid, PFK_NT, 0, s>>>(W, xc, xd, D, M, T, G, sw); break;
        case (0 << 4) | (1 << 1) | 0: k_pfk_mm_w64_p6_0_1_0<<<grid, PFK_NT, 0, s>>>(W, xc, xd, D, M, T, G, sw); break;
        case (1 << 4) | (1 << 1) | 0: k_pfk_mm_w64_p6_1_1_0<<<grid, PFK_NT, 0, s>>>(W, xc, xd, D, M, T, G, sw); break;
        case (0 << 4) | (2 << 1) | 0: k_pfk_mm_w64_p6_0_2_0<<<grid, PFK_NT, 0, s>>>(W, xc, xd, D, M, T, G, sw); break;
        case (1 << 4) | (2 << 1) | 0: k_pfk_mm_w64_p6_1_2_0<<<grid, PFK_NT, 0, s>>>(W, xc, xd, D, M, T, G, sw); break;
        case (0 << 4) | (0 << 1) | 1: k_pfk_mm_w64_p6_0_0_1<<<grid, PFK_NT, 0, s>>>(W, xc, xd, D, M, T, G, sw); break;
        case (1 << 4) | (0 << 1) | 1: k_pfk_mm_w64_p6_1_0_1<<<grid, PFK_NT, 0, s>>>(W, xc, xd, D, M, T, G, sw); break;
        case (0 << 4) | (1 << 1) | 1: k_pfk_mm_w64_p6_0_1_1<<<grid, PFK_NT, 0, s>>>(W, xc, xd, D, M, T, G, sw); break;
        case (1 << 4) | (1 << 1) | 1: k_pfk_mm_w64_p6_1_1_1<<<grid, PFK_NT, 0, s>>>(W, xc, xd, D, M, T, G, sw); break;
        case (0 << 4) | (2 << 1) | 1: k_pfk_mm_w64_p6_0_2_1<<<grid, PFK_NT, 0, s>>>(W, xc, xd, D, M, T, G, sw); break;
        case (1 << 4) | (2 << 1) | 1: k_pfk_mm_w64_p6_1_2_1<<<grid, PFK_NT, 0, s>>>(W, xc, xd, D, M, T, G, sw); break;
        default: GGML_ABORT("PaoAI P6: unreachable mm dispatch key=%d", key);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_pao_fk_ffn_w64_p6(cudaStream_t s, const uint8_t * Wg, const uint8_t * Wu, const uint8_t * xw,
        const int64_t nx, uint8_t * words, const int M, const int T, const int G, const int swizzle,
        const int lds_pack, const int sched, const int dd_hoist) {
    GGML_ASSERT(swizzle >= 0 && swizzle <= 3);
    GGML_ASSERT(lds_pack >= 0 && lds_pack <= 1);
    GGML_ASSERT(sched >= 0 && sched <= 2);
    GGML_ASSERT(dd_hoist >= 0 && dd_hoist <= 1);
    GGML_ASSERT(G > 0 && G % 4 == 0);
    if ((lds_pack | sched | dd_hoist) == 0) {
        ggml_cuda_pao_fk_ffn_w64_swizzle(s, Wg, Wu, xw, nx, words, M, T, G, swizzle);
        return;
    }
    const int64_t ng = (int64_t) T * M / 32;
    const dim3 grid((unsigned) (M / 64), (unsigned) ((T + PFK_BN - 1) / PFK_BN));
    const int sw = (grid.x <= 1 || grid.y <= 1) ? 0 : swizzle;
    const uint4 * xc = (const uint4 *) xw;
    const float * xd = (const float *) (xw + (size_t) nx / 32 * 16);
    uint4 * codes = (uint4 *) words;
    float * scales = (float *) (words + (size_t) ng * 16);
    const int key = (lds_pack << 4) | (sched << 1) | dd_hoist;
    switch (key) {
        case (1 << 4) | (0 << 1) | 0: k_pfk_ffn_w64_p6_1_0_0<<<grid, PFK_NT, 0, s>>>(Wg, Wu, xc, xd, codes, scales, M, T, G, sw); break;
        case (0 << 4) | (1 << 1) | 0: k_pfk_ffn_w64_p6_0_1_0<<<grid, PFK_NT, 0, s>>>(Wg, Wu, xc, xd, codes, scales, M, T, G, sw); break;
        case (1 << 4) | (1 << 1) | 0: k_pfk_ffn_w64_p6_1_1_0<<<grid, PFK_NT, 0, s>>>(Wg, Wu, xc, xd, codes, scales, M, T, G, sw); break;
        case (0 << 4) | (2 << 1) | 0: k_pfk_ffn_w64_p6_0_2_0<<<grid, PFK_NT, 0, s>>>(Wg, Wu, xc, xd, codes, scales, M, T, G, sw); break;
        case (1 << 4) | (2 << 1) | 0: k_pfk_ffn_w64_p6_1_2_0<<<grid, PFK_NT, 0, s>>>(Wg, Wu, xc, xd, codes, scales, M, T, G, sw); break;
        case (0 << 4) | (0 << 1) | 1: k_pfk_ffn_w64_p6_0_0_1<<<grid, PFK_NT, 0, s>>>(Wg, Wu, xc, xd, codes, scales, M, T, G, sw); break;
        case (1 << 4) | (0 << 1) | 1: k_pfk_ffn_w64_p6_1_0_1<<<grid, PFK_NT, 0, s>>>(Wg, Wu, xc, xd, codes, scales, M, T, G, sw); break;
        case (0 << 4) | (1 << 1) | 1: k_pfk_ffn_w64_p6_0_1_1<<<grid, PFK_NT, 0, s>>>(Wg, Wu, xc, xd, codes, scales, M, T, G, sw); break;
        case (1 << 4) | (1 << 1) | 1: k_pfk_ffn_w64_p6_1_1_1<<<grid, PFK_NT, 0, s>>>(Wg, Wu, xc, xd, codes, scales, M, T, G, sw); break;
        case (0 << 4) | (2 << 1) | 1: k_pfk_ffn_w64_p6_0_2_1<<<grid, PFK_NT, 0, s>>>(Wg, Wu, xc, xd, codes, scales, M, T, G, sw); break;
        case (1 << 4) | (2 << 1) | 1: k_pfk_ffn_w64_p6_1_2_1<<<grid, PFK_NT, 0, s>>>(Wg, Wu, xc, xd, codes, scales, M, T, G, sw); break;
        default: GGML_ABORT("PaoAI P6: unreachable ffn dispatch key=%d", key);
    }
    CUDA_CHECK(cudaGetLastError());
}
// ---- end P6 ----

// ---- LA commit 1: the test switch, the copies' launch and the words check (Mini-spec LA); LN commit 1: V2 by default (Mini-spec LN)
static int pfk_var() {   // GGML_CUDA_PAO_FK_VAR, read once: unset or empty = 2 (V2, kept by Mini-spec LM), 0 = the shipped kernel, 1 = V0
    static const int v = [] {
        const char * e = getenv("GGML_CUDA_PAO_FK_VAR");
        if (!e || !e[0]) return 2;
        if ((e[0] == '0' || e[0] == '1' || e[0] == '2') && !e[1]) return e[0] - '0';
        GGML_ABORT("PaoAI LA: GGML_CUDA_PAO_FK_VAR=%s is not 0, 1 or 2", e);
    }();
    return v;
}

static bool pfk_varchk() {   // GGML_CUDA_PAO_FK_VARCHK, read once
    static const bool c = getenv("GGML_CUDA_PAO_FK_VARCHK") != nullptr;
    return c;
}

static __global__ void k_pfk_cmp(const uint32_t * __restrict__ a, const uint32_t * __restrict__ b, const size_t n,
        unsigned long long * __restrict__ nd) {   // the words that differ, counted
    unsigned long long c = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) c += a[i] != b[i];
    if (c) atomicAdd(nd, c);
}

static void pfk_var_mm(ggml_backend_cuda_context & ctx, const dim3 grid, const uint8_t * W, const uint4 * xc, const float * xd,
        float * D, const int M, const int T, const int G) {
    cudaStream_t s = ctx.stream(); const int v = pfk_var();
    if (v == 1) k_pfk_mm_v0<<<grid, PFK_NT, 0, s>>>(W, xc, xd, D, M, T, G);
    else        k_pfk_mm_v2<<<grid, PFK_NT, 0, s>>>(W, xc, xd, D, M, T, G);
    CUDA_CHECK(cudaGetLastError());
    if (!pfk_varchk()) return;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(s, &cs));
    if (cs != cudaStreamCaptureStatusNone) GGML_ABORT("PaoAI LA: the words check cannot run in a graph capture (GGML_CUDA_DISABLE_GRAPHS=1)");
    const size_t nw = (size_t) M * T;
    ggml_cuda_pool_alloc<float> ref(ctx.pool(), nw);
    ggml_cuda_pool_alloc<unsigned long long> cnt(ctx.pool(), 1);
    k_pfk_mm<<<grid, PFK_NT, 0, s>>>(W, xc, xd, ref.get(), M, T, G);   // the shipped kernel, the same inputs
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemsetAsync(cnt.get(), 0, sizeof(unsigned long long), s));
    k_pfk_cmp<<<256, 256, 0, s>>>((const uint32_t *) D, (const uint32_t *) ref.get(), nw, cnt.get());
    CUDA_CHECK(cudaGetLastError());
    unsigned long long nd = 0;
    CUDA_CHECK(cudaMemcpyAsync(&nd, cnt.get(), sizeof(nd), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    fprintf(stderr, "PAOAI_FK_VARCHK var=%d m=%d t=%d g=%d words=%zu differ=%llu\n", v, M, T, G, nw, nd);
}

bool ggml_cuda_pao_fk_supported(int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if ((src0->type != PFK_TYPE_Q4T && src0->type != PFK_TYPE_Q4T64) || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;   // K64: 122 too
    if (!GGML_CUDA_CC_IS_RDNA3(cc)) return false;   // RDNA3 and RDNA3.5 (gfx11): the 4-bit matrix op
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    const int64_t K = src0->ne[0], M = src0->ne[1], T = src1->ne[1] * src1->ne[2] * src1->ne[3];
    return K % (src0->type == PFK_TYPE_Q4T64 ? 128 : 32) == 0 && src1->ne[0] == K && dst->ne[0] == M && ggml_nrows(dst) == T && M <= INT32_MAX && T <= INT32_MAX / 2 && T >= 1;
}

void ggml_cuda_pao_fk_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int64_t K = src0->ne[0], M = src0->ne[1], n = ggml_nelements(src1), T = n / K, G = K / 32;
    const bool w64t = src0->type == PFK_TYPE_Q4T64;   // K64 (spec-k64.md r1 D2): the tensor's type and the switch must agree
    if (w64t && !pfk_w64()) GGML_ABORT("PaoAI K64: %s is type 122 (W64) but PAOAI_FK_W64 is not 1", src0->name);
    if (!w64t && pfk_w64()) GGML_ABORT("PaoAI K64: PAOAI_FK_W64=1 but %s is type 120 (a W32 or today's file); use the W64 file", src0->name);
    if (pfk_w128() && K % (32 * pfk_w128()) != 0) GGML_ABORT("PaoAI QW: words per %d need K %% %d == 0 (%s K %lld)", 32 * pfk_w128(), 32 * pfk_w128(), src0->name, (long long) K);
    cudaStream_t s = ctx.stream();
    uint8_t * words = pfk_find(ctx, src1, (size_t) n);
    if (!words) {   // FK-4 (b): the words from the input's F32
        if (ctx.pfk) for (const ggml_tensor * t : ctx.pfk->nof32) {
            if (t == pfk_root(src1)) GGML_ABORT("PaoAI FK: no 4-bit words of %s, and its F32 data was never written", src1->name);
        }
        words = pfk_insert(ctx, src1, (size_t) n);
        pfk_words_launch<PFK_IN_PLAIN>(s, (const float *) src1->data, nullptr, nullptr, words, n, G, K, 0);
    }
    const dim3 grid((unsigned) ((M + PFK_BM - 1) / PFK_BM), (unsigned) ((T + PFK_BN - 1) / PFK_BN));
    if (w64t) {   // K64: the W64 kernel only (no VAR / VARCHK path)
        if (pfk_var() != 2 || pfk_varchk()) GGML_ABORT("PaoAI K64: the W64 kernel has no GGML_CUDA_PAO_FK_VAR=%d or VARCHK path (%s)", pfk_var(), src0->name);
        if (G % 4 != 0) GGML_ABORT("PaoAI K64: %s has K %lld, not a multiple of 128", src0->name, (long long) K);
        const int lds_pack = ggml_cuda_pao_fk_lds_pack();
        const int sched    = ggml_cuda_pao_fk_sched();
        const int dd_hoist = ggml_cuda_pao_fk_dd_hoist();
        if ((lds_pack | sched | dd_hoist) != 0) {
            ggml_cuda_pao_fk_mm_w64_p6(s, (const uint8_t *) src0->data, (const uint4 *) words,
                (const float *) (words + (size_t) n / 32 * 16), (float *) dst->data, (int) M, (int) T, (int) G,
                ggml_cuda_pao_fk_swizzle(), lds_pack, sched, dd_hoist);
            return;
        }
        ggml_cuda_pao_fk_mm_w64_swizzle(s, (const uint8_t *) src0->data, (const uint4 *) words,
            (const float *) (words + (size_t) n / 32 * 16), (float *) dst->data, (int) M, (int) T, (int) G,
            ggml_cuda_pao_fk_swizzle());
        return;
    }
    if (pfk_var() != 0) {   // LA commit 1: a copy instead of the shipped kernel; LN commit 1: V2 unless GGML_CUDA_PAO_FK_VAR=0
        pfk_var_mm(ctx, grid, (const uint8_t *) src0->data, (const uint4 *) words, (const float *) (words + (size_t) n / 32 * 16),
            (float *) dst->data, (int) M, (int) T, (int) G);
        return;
    }
    k_pfk_mm<<<grid, PFK_NT, 0, s>>>((const uint8_t *) src0->data, (const uint4 *) words, (const float *) (words + (size_t) n / 32 * 16),
        (float *) dst->data, (int) M, (int) T, (int) G);
    CUDA_CHECK(cudaGetLastError());
}

static bool pfk_is_turn(const ggml_tensor * node) {
    if (node->op != GGML_OP_MUL_MAT || ggml_get_op_params_i32(node, 1) != GGML_HINT_SRC0_IS_HADAMARD) return false;
    const ggml_tensor * a = node->src[0], * b = node->src[1];
    return a->type == GGML_TYPE_F32 && a->ne[0] == 32 && a->ne[1] == 32 && b->type == GGML_TYPE_F32 && b->ne[0] == 32 &&
           node->type == GGML_TYPE_F32 && ggml_is_contiguous(b) && ggml_is_contiguous(node) && ggml_are_same_shape(b, node);
}

bool ggml_cuda_pao_fk_turn(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_UNUSED(src0);
    if (!ggml_cuda_pao_fk_on() || !pfk_is_turn(dst)) return false;
    const int64_t n = ggml_nelements(src1);
    uint8_t * words = pfk_insert(ctx, dst, (size_t) n);
    // QWR-E1: no ne0 % 128 test here: a turn node's input has ne0 == 32 by pfk_is_turn(); the rows' K % 128 is tested per consumer in ggml_cuda_pao_fk_mul_mat, n % 128 in pfk_words_launch
    pfk_words_launch<PFK_IN_TURN>(ctx.stream(), (const float *) src1->data, nullptr, (float *) dst->data, words, n, n / 32, 0, 0);
    return true;
}

// ---- FK-F5: the merges
static bool pfk_is_view(const ggml_tensor * t) {
    return t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_NONE;
}
static const std::vector<int> & pfk_readers(ggml_cuda_pao_fk_context & st, const ggml_cgraph * cg, const ggml_tensor * root) {
    if (st.readers_of != cg || st.readers_n != cg->n_nodes || st.readers_first != (cg->n_nodes ? cg->nodes[0] : nullptr)) {
        st.readers.clear();
        for (int j = 0; j < cg->n_nodes; ++j) {
            const ggml_tensor * t = cg->nodes[j];
            for (int k = 0; k < GGML_MAX_SRC; ++k) {
                if (t->src[k]) { auto & v = st.readers[pfk_root(t->src[k])]; if (v.empty() || v.back() != j) v.push_back(j); }
            }
        }
        st.readers_of = cg; st.readers_n = cg->n_nodes; st.readers_first = cg->n_nodes ? cg->nodes[0] : nullptr;
    }
    static const std::vector<int> none;
    auto it = st.readers.find(root);
    return it == st.readers.end() ? none : it->second;
}
// every reader of t (by any view) after node i is a view or a type-120 product this chip takes, at least one product, t no output
static bool pfk_only_fk_readers(ggml_backend_cuda_context & ctx, const ggml_cgraph * cg, int i, const ggml_tensor * t) {
    if (t->flags & GGML_TENSOR_FLAG_OUTPUT) return false;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    int prods = 0;
    for (int j : pfk_readers(pfk_state(ctx), cg, t)) {
        const ggml_tensor * u = cg->nodes[j];
        if (j <= i) return false;
        if (pfk_is_view(u)) continue;
        if (u->op == GGML_OP_MUL_MAT && (u->src[0]->type == PFK_TYPE_Q4T || u->src[0]->type == PFK_TYPE_Q4T64) && pfk_root(u->src[1]) == t && u->src[0] != t &&
                ggml_cuda_pao_fk_supported(cc, u->src[0], u->src[1], u)) { ++prods; continue; }
        return false;
    }
    return prods > 0;
}

// W2 (spec-w2.md r0 sec 4): gate MUL_MAT, up MUL_MAT (the same input words), GLU(gate, up), views, the turn -> one launch;
// any test failing returns 0 (today's path: the two products, then the SwiGLU + turn merge)
static int pfk_try_ffn(ggml_backend_cuda_context & ctx, const ggml_cgraph * cg, int i) {
    if (i + 3 >= cg->n_nodes) return 0;
    ggml_tensor * n0 = cg->nodes[i], * n1 = cg->nodes[i + 1], * glu = cg->nodes[i + 2];
    auto prod = [](const ggml_tensor * t) { return t->op == GGML_OP_MUL_MAT && t->src[0] && t->src[1] && t->src[0]->type == PFK_TYPE_Q4T64 && !pfk_is_turn(t); };
    if (!prod(n0) || !prod(n1) || n0 == n1) return 0;
    if (pfk_root(n0->src[1]) != pfk_root(n1->src[1]) || n0->src[1]->data != n1->src[1]->data || !ggml_are_same_shape(n0->src[1], n1->src[1])) return 0;
    if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || !glu->src[1] || ggml_get_op_params_i32(glu, 1) != 0 ||
            glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu)) return 0;
    ggml_tensor * gate = glu->src[0], * up = glu->src[1];
    if (!((gate == n0 && up == n1) || (gate == n1 && up == n0))) return 0;
    int j = i + 3;
    while (j < cg->n_nodes && j <= i + 7 && pfk_is_view(cg->nodes[j]) && pfk_root(cg->nodes[j]) == glu) ++j;
    if (j >= cg->n_nodes || j > i + 7) return 0;
    ggml_tensor * turn = cg->nodes[j];
    if (!pfk_is_turn(turn) || pfk_root(turn->src[1]) != glu || turn->src[1]->data != glu->data) return 0;
    for (const ggml_tensor * t : { (const ggml_tensor *) gate, (const ggml_tensor *) up, (const ggml_tensor *) glu, (const ggml_tensor *) turn }) {
        if (t->flags & GGML_TENSOR_FLAG_OUTPUT) return 0;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_pao_fk_supported(cc, gate->src[0], gate->src[1], gate) || !ggml_cuda_pao_fk_supported(cc, up->src[0], up->src[1], up)) return 0;
    const int64_t K = gate->src[0]->ne[0], M = gate->src[0]->ne[1], nx = ggml_nelements(gate->src[1]), T = nx / K;
    if (up->src[0]->ne[0] != K || up->src[0]->ne[1] != M || up->src[0]->nb[1] != gate->src[0]->nb[1] || M % 64 != 0 || K % 128 != 0 ||
            T < 1 || T > INT32_MAX / 2 || M > INT32_MAX || gate->ne[0] != M || up->ne[0] != M || glu->ne[0] != M ||
            ggml_nrows(gate) != T || ggml_nrows(up) != T || ggml_nrows(glu) != T || ggml_nelements(turn) != T * M) return 0;
    auto & st = pfk_state(ctx);
    for (const ggml_tensor * p : { (const ggml_tensor *) gate, (const ggml_tensor *) up }) {   // read by the GLU only
        for (int k : pfk_readers(st, cg, p)) if (k != i + 2) return 0;
    }
    for (int k : pfk_readers(st, cg, glu)) {   // the GLU: read only by its views and this turn
        if (k <= i + 2 || (k != j && !pfk_is_view(cg->nodes[k]))) return 0;
    }
    if (!pfk_only_fk_readers(ctx, cg, j, turn)) return 0;
    if (!pfk_w64() || !pfk_words1()) GGML_ABORT("PaoAI W2: PAOAI_FK_FUSE2=1 needs PAOAI_FK_W64=1 and PAOAI_FK_WORDS1=1 (the checkpoint)");
    const uint8_t * xw = pfk_find(ctx, gate->src[1], (size_t) nx);
    if (!xw) return 0;   // the input's words are not made yet: today's path makes them
    uint8_t * words = pfk_insert(ctx, turn, (size_t) (T * M));
    pfk_ffn_launch(ctx.stream(), (const uint8_t *) gate->src[0]->data, (const uint8_t *) up->src[0]->data, xw, nx, words, (int) M, (int) T,
        (int) (K / 32));
    st.nof32.push_back(gate); st.nof32.push_back(up); st.nof32.push_back(glu); st.nof32.push_back(turn);
    return j - i;
}

int ggml_cuda_pao_fk_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_pao_fk_on() || !pfk_merge_on()) return 0;
    ggml_tensor * node = cgraph->nodes[i];
    if (pfk_fuse2() && node->op == GGML_OP_MUL_MAT && !pfk_is_turn(node)) {   // W2: gate + up + SwiGLU + turn, one kernel
        const int taken = pfk_try_ffn(ctx, cgraph, i);
        if (taken != 0) return taken;
    }
    // the turn alone: words only when only type-120 products read it
    if (pfk_is_turn(node)) {
        if (!pfk_only_fk_readers(ctx, cgraph, i, node)) return 0;
        const int64_t n = ggml_nelements(node);
        uint8_t * words = pfk_insert(ctx, node, (size_t) n);
        pfk_words_launch<PFK_IN_TURN>(ctx.stream(), (const float *) node->src[1]->data, nullptr, nullptr, words, n, n / 32, 0, 0);
        pfk_state(ctx).nof32.push_back(node);
        return -1;
    }
    // the SwiGLU, then views of it, then the turn: one kernel, words only
    if (node->op == GGML_OP_GLU && ggml_get_glu_op(node) == GGML_GLU_OP_SWIGLU && node->src[1] && ggml_get_op_params_i32(node, 1) == 0 &&
            node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) && node->ne[0] % 32 == 0) {
        const ggml_tensor * g = node->src[0], * u = node->src[1];
        if (g->type != GGML_TYPE_F32 || u->type != GGML_TYPE_F32 || g->nb[0] != sizeof(float) || u->nb[0] != sizeof(float) ||
                !ggml_is_contiguous_1(g) || !ggml_is_contiguous_1(u) || g->ne[0] != node->ne[0] || u->ne[0] != node->ne[0] ||
                ggml_nrows(g) != ggml_nrows(node) || ggml_nrows(u) != ggml_nrows(node) || g->ne[2] * g->ne[3] != 1 || u->ne[2] * u->ne[3] != 1 ||
                g->nb[1] % 16 != 0 || u->nb[1] % 16 != 0 || ((uintptr_t) g->data % 16) != 0 || ((uintptr_t) u->data % 16) != 0) return 0;
        int j = i + 1;
        while (j < cgraph->n_nodes && j <= i + 4 && pfk_is_view(cgraph->nodes[j]) && pfk_root(cgraph->nodes[j]) == node) ++j;
        if (j >= cgraph->n_nodes || j > i + 4) return 0;
        ggml_tensor * turn = cgraph->nodes[j];
        if (!pfk_is_turn(turn) || pfk_root(turn->src[1]) != node || turn->src[1]->data != node->data) return 0;
        if (node->flags & GGML_TENSOR_FLAG_OUTPUT) return 0;
        for (int k : pfk_readers(pfk_state(ctx), cgraph, node)) {   // the SwiGLU: read only by its views and this turn
            if (k <= i || (k != j && !pfk_is_view(cgraph->nodes[k]))) return 0;
        }
        if (!pfk_only_fk_readers(ctx, cgraph, j, turn)) return 0;
        const int64_t n = ggml_nelements(turn);
        uint8_t * words = pfk_insert(ctx, turn, (size_t) n);
        pfk_words_launch<PFK_IN_SWIGLU_TURN>(ctx.stream(), (const float *) g->data, (const float *) u->data, nullptr, words, n,
            node->ne[0] / 32, (int64_t) (g->nb[1] / sizeof(float)), (int64_t) (u->nb[1] / sizeof(float)));
        pfk_state(ctx).nof32.push_back(node);
        pfk_state(ctx).nof32.push_back(turn);
        return j - i;
    }
    return 0;
}

bool ggml_cuda_pao_fk_words64_active() {
    return ggml_cuda_pao_fk_on() && pfk_merge_on() && pfk_w64() && pfk_w128() == 2 && pfk_words1();
}

int ggml_cuda_pao_fk_match_turn_after(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int j2, const ggml_tensor * mul) {
    if (!cgraph || !mul || j2 < 0 || j2 + 1 >= cgraph->n_nodes) {
        return 0;
    }
    if (mul->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return 0;
    }
    int j3 = j2 + 1;
    while (j3 < cgraph->n_nodes && j3 <= j2 + 4 && pfk_is_view(cgraph->nodes[j3]) && pfk_root(cgraph->nodes[j3]) == mul) {
        if (cgraph->nodes[j3]->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return 0;
        }
        ++j3;
    }
    if (j3 >= cgraph->n_nodes || j3 > j2 + 4) {
        return 0;
    }
    const ggml_tensor * turn = cgraph->nodes[j3];
    if (!pfk_is_turn(turn) || pfk_root(turn->src[1]) != mul || turn->src[1]->data != mul->data ||
            ggml_nelements(turn) != ggml_nelements(mul)) {
        return 0;
    }
    for (int k : pfk_readers(pfk_state(ctx), cgraph, mul)) {
        if (k <= j2 || (k != j3 && (!pfk_is_view(cgraph->nodes[k]) || (cgraph->nodes[k]->flags & GGML_TENSOR_FLAG_OUTPUT)))) {
            return 0;
        }
    }
    if (!pfk_only_fk_readers(ctx, cgraph, j3, turn)) {
        return 0;
    }
    return j3;
}

uint8_t * ggml_cuda_pao_fk_commit_turn_words(ggml_backend_cuda_context & ctx, const ggml_tensor * mul, const ggml_tensor * turn) {
    uint8_t * words = pfk_insert(ctx, turn, (size_t) ggml_nelements(turn));
    auto & st = pfk_state(ctx);
    st.nof32.push_back(mul);
    st.nof32.push_back(turn);
    return words;
}

size_t ggml_cuda_pao_fk_nof32_count(const ggml_backend_cuda_context & ctx) {
    return ctx.pfk ? ctx.pfk->nof32.size() : 0;
}

const uint8_t * ggml_cuda_pao_fk_find_words(const ggml_backend_cuda_context & ctx, const ggml_tensor * t, size_t n) {
    return pfk_find(const_cast<ggml_backend_cuda_context &>(ctx), t, n);
}
