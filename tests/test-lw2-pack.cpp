// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// LW2 pack test (spec LW2 r2 sec 3A.3): the pack of src/llama-pao-lw2.h against today's flash attention on the same tensors.
// CPU backend only (ggml_backend_init_by_name("CPU")); nothing here runs on a GPU. Shape: D 256, H 24 query heads, Hkv 4
// (gqa 6, S = 2), f16 K and V, f16 causal mask with random -inf holes, q as the permuted view build_attn_mha passes.
// The pack is called directly (llama_pao_lw2_fattn: no env needed). The env switch is checked through llama_pao_lw2_on and
// llama_pao_lw2_ok: they must equal (PAOAI_LW2_PACK == "1"), because the switch is read once per process.
// Bars (LW2S-4): max|diff| == 0 for T 2..8 at every n_kv, and for T=1 at n_kv 256 (one-chunk path, same order per row);
// T=1 at n_kv 2048 and 8192 (CPU split-KV path, ggml-cpu ops.cpp:9316): NMSE <= 1e-12, max|diff| printed.
// Gate cases: llama_pao_lw2_shape_ok (the shape gate, no env) on valid tensors with one field changed per case.
// Env: LW2_THREADS (default 4; the CPU thread count, printed). Output: one line per check, then "done P of N checks".
// Exit 0 if every check passes, 1 if any fails, 2 on a setup failure.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include "../src/llama-pao-lw2.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

const int64_t D_HEAD = 256;
const int64_t N_HEAD = 24;
const int64_t N_KV_HEAD = 4;

int g_pass  = 0;
int g_total = 0;

void report(const std::string & name, bool ok, const std::string & detail) {
    g_total++;
    if (ok) {
        g_pass++;
    }
    std::printf("%s %s %s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.c_str());
}

// xorshift64* with a fixed seed: the same bytes on every run of this binary
struct rng_t {
    uint64_t s;
    explicit rng_t(uint64_t seed) : s(seed ? seed : 1) {}
    uint32_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return (uint32_t) ((s * 2685821657736338717ULL) >> 32);
    }
    float unit() { // in [-1, 1)
        return (float) ((double) next() / 2147483648.0 - 1.0);
    }
};

// ---- gate cases -------------------------------------------------------------------------------------------------------

struct gate_set {
    ggml_tensor * q;
    ggml_tensor * k;
    ggml_tensor * v;
    ggml_tensor * mask;
};

// valid tensors for a T-token batch: q [D, T, H, 1] (the permuted view's shape), K/V [D, n_kv, Hkv], mask [n_kv, T]
gate_set make_set(ggml_context * ctx, int64_t T, int64_t H, int64_t Hkv, int64_t nkv, ggml_type kt, ggml_type vt, ggml_type mt) {
    gate_set s;
    s.q    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D_HEAD, T, H);
    s.k    = ggml_new_tensor_3d(ctx, kt, D_HEAD, nkv, Hkv);
    s.v    = ggml_new_tensor_3d(ctx, vt, D_HEAD, nkv, Hkv);
    s.mask = ggml_new_tensor_2d(ctx, mt, nkv, T);
    return s;
}

void gate_check(const std::string & name, bool expect, const gate_set & s, int64_t n_stream,
                const ggml_tensor * sinks, const ggml_tensor * v_mla, const ggml_tensor * top_k, float max_bias) {
    const bool got = llama_pao_lw2_shape_ok(s.q, s.k, s.v, s.mask, sinks, v_mla, top_k, n_stream, max_bias);
    report("gate " + name, got == expect, std::string("expect ") + (expect ? "true" : "false") + " got " + (got ? "true" : "false"));
}

// ---- numeric cases ----------------------------------------------------------------------------------------------------

struct cmp_t {
    double max_abs = 0.0;
    double nmse    = 0.0;
    bool   finite  = true;
};

// one (T, n_kv) pair: plain flash attention vs the pack, both after the same reshape_2d, computed on the CPU backend
bool run_pair(ggml_backend_t be, int64_t T, int64_t nkv, cmp_t & out, std::string & err) {
    const int64_t D = D_HEAD, H = N_HEAD, Hkv = N_KV_HEAD;
    ggml_init_params ip = { /*.mem_size   =*/ 64u * 1024u * 1024u, /*.mem_buffer =*/ nullptr, /*.no_alloc   =*/ true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        err = "ggml_init failed";
        return false;
    }

    // K/V cache: cells of D * Hkv f16 values (the layout of the KV cache), viewed as [D, n_kv, Hkv, 1] as build_attn_mha does
    ggml_tensor * kc = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, D * Hkv, nkv);
    ggml_tensor * vc = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, D * Hkv, nkv);
    const size_t row_d    = ggml_row_size(GGML_TYPE_F16, D);
    const size_t row_cell = ggml_row_size(GGML_TYPE_F16, D * Hkv);
    ggml_tensor * k  = ggml_view_4d(ctx, kc, D, Hkv, nkv, 1, row_d, row_cell, row_cell * nkv, 0);
    ggml_tensor * v  = ggml_view_4d(ctx, vc, D, Hkv, nkv, 1, row_d, row_cell, row_cell * nkv, 0);
    ggml_tensor * kp = ggml_permute(ctx, k, 0, 2, 1, 3); // [D, n_kv, Hkv, 1]
    ggml_tensor * vp = ggml_permute(ctx, v, 0, 2, 1, 3);

    // q: the gated Qcur layout [2D, H, T] viewed as [D, H, T] (one gate row per head), then permuted to [D, T, H, 1]
    ggml_tensor * qbuf = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2 * D, H, T);
    ggml_tensor * qv   = ggml_view_4d(ctx, qbuf, D, H, T, 1, qbuf->nb[1], qbuf->nb[2], qbuf->nb[2] * T, 0);
    ggml_tensor * q    = ggml_permute(ctx, qv, 0, 2, 1, 3);

    ggml_tensor * mask  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, nkv, T);
    const float   scale = 1.0f / std::sqrt((float) D);

    // plain: today's call (llama-graph.cpp build_attn_mha flash branch), then the reshape_2d
    ggml_tensor * fa_p  = ggml_flash_attn_ext(ctx, q, kp, vp, mask, scale, 0.0f, 0.0f);
    ggml_prec_set_acc(fa_p, GGML_PREC_F32);
    ggml_tensor * out_p = ggml_reshape_2d(ctx, fa_p, D * H, T);

    // pack: the header's path, then the same reshape_2d
    ggml_tensor * fa_k  = nullptr;
    ggml_tensor * out_k = llama_pao_lw2_fattn(ctx, q, kp, vp, mask, scale, 0.0f, 0.0f, 0, &fa_k);
    ggml_tensor * out_kk = ggml_reshape_2d(ctx, out_k, D * H, T);

    ggml_cgraph * gp = ggml_new_graph(ctx);
    ggml_build_forward_expand(gp, out_p);
    ggml_cgraph * gk = ggml_new_graph(ctx);
    ggml_build_forward_expand(gk, out_kk);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) {
        err = "tensor allocation failed";
        ggml_free(ctx);
        return false;
    }

    // inputs (fixed seeds per (T, n_kv) so every run sees the same numbers)
    rng_t rk(0x4c5732ULL * 16 + 1 + (uint64_t) nkv), rv(0x4c5732ULL * 16 + 2 + (uint64_t) nkv);
    rng_t rq(0x4c5732ULL * 16 + 3 + (uint64_t) T), rm(0x4c5732ULL * 16 + 4 + (uint64_t) T * 7 + (uint64_t) nkv);
    std::vector<ggml_fp16_t> kf((size_t) (D * Hkv * nkv)), vf((size_t) (D * Hkv * nkv));
    for (auto & x : kf) x = ggml_fp32_to_fp16(0.5f * rk.unit());
    for (auto & x : vf) x = ggml_fp32_to_fp16(0.5f * rv.unit());
    ggml_backend_tensor_set(kc, kf.data(), 0, kf.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(vc, vf.data(), 0, vf.size() * sizeof(ggml_fp16_t));

    std::vector<float> qf((size_t) (2 * D * H * T));
    for (auto & x : qf) x = rq.unit();
    ggml_backend_tensor_set(qbuf, qf.data(), 0, qf.size() * sizeof(float));

    // causal mask: token t sees cells 0 .. depth + t (depth = n_kv - T); random -inf holes, never on the token's own cell
    std::vector<ggml_fp16_t> mf((size_t) (nkv * T));
    const ggml_fp16_t vis = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t hid = ggml_fp32_to_fp16(-INFINITY);
    const int64_t depth = nkv - T;
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t c = 0; c < nkv; ++c) {
            bool hide = c > depth + t;
            if (!hide && c != depth + t && (rm.next() % 8u) == 0u) {
                hide = true;
            }
            mf[(size_t) (t * nkv + c)] = hide ? hid : vis;
        }
    }
    ggml_backend_tensor_set(mask, mf.data(), 0, mf.size() * sizeof(ggml_fp16_t));

    if (ggml_backend_graph_compute(be, gp) != GGML_STATUS_SUCCESS || ggml_backend_graph_compute(be, gk) != GGML_STATUS_SUCCESS) {
        err = "graph compute failed";
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }

    const size_t n = (size_t) (D * H * T);
    std::vector<float> a(n), b(n);
    ggml_backend_tensor_get(out_p, a.data(), 0, n * sizeof(float));
    ggml_backend_tensor_get(out_kk, b.data(), 0, n * sizeof(float));

    double sum_d2 = 0.0, sum_r2 = 0.0;
    out = cmp_t();
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            out.finite = false;
        }
        const double d = (double) a[i] - (double) b[i];
        const double ad = std::fabs(d);
        if (ad > out.max_abs) {
            out.max_abs = ad;
        }
        sum_d2 += d * d;
        sum_r2 += (double) a[i] * (double) a[i];
    }
    out.nmse = sum_r2 > 0.0 ? sum_d2 / sum_r2 : sum_d2;

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

} // namespace

int main() {
    const char * tenv = std::getenv("LW2_THREADS");
    int n_threads = tenv ? std::atoi(tenv) : 4;
    if (n_threads < 1) {
        n_threads = 4;
    }
    const char * penv = std::getenv("PAOAI_LW2_PACK");
    const bool expect_on = penv != nullptr && std::strcmp(penv, "1") == 0;
    std::printf("LW2 pack CPU test: PAOAI_LW2_PACK=%s, threads=%d, D %lld, H %lld, Hkv %lld (gqa %lld, S 2)\n",
                penv ? penv : "(unset)", n_threads, (long long) D_HEAD, (long long) N_HEAD, (long long) N_KV_HEAD,
                (long long) (N_HEAD / N_KV_HEAD));

    ggml_backend_t be = ggml_backend_init_by_name("CPU", nullptr);
    if (!be) {
        std::fprintf(stderr, "FAIL: CPU backend not found (ggml_backend_init_by_name); no run\n");
        return 2;
    }
    ggml_backend_cpu_set_n_threads(be, n_threads);
    std::printf("backend %s, device %s, threads %d\n", ggml_backend_name(be),
                ggml_backend_dev_description(ggml_backend_get_device(be)), n_threads);

    // ---- gate cases (shape gate, no env) -------------------------------------------------------------------------
    {
        ggml_init_params ip = { /*.mem_size   =*/ 32u * 1024u * 1024u, /*.mem_buffer =*/ nullptr, /*.no_alloc   =*/ true };
        ggml_context * ctx = ggml_init(ip);
        if (!ctx) {
            std::fprintf(stderr, "FAIL: ggml_init for the gate cases\n");
            ggml_backend_free(be);
            return 2;
        }
        const int64_t nkv = 2048;
        const ggml_type F16 = GGML_TYPE_F16;
        const ggml_type F32 = GGML_TYPE_F32;

        for (int64_t T : { 1, 2, 3, 5, 8 }) {
            gate_set s = make_set(ctx, T, N_HEAD, N_KV_HEAD, nkv, F16, F16, F16);
            gate_check("T=" + std::to_string(T) + " valid f16 K/V, f16 mask", true, s, 1, nullptr, nullptr, nullptr, 0.0f);
        }
        {   gate_set s = make_set(ctx, 5, N_HEAD, 8, nkv, F16, F16, F16); // gqa 3 is odd: shape false
            gate_check("gqa 3 (odd, H 24 Hkv 8)", false, s, 1, nullptr, nullptr, nullptr, 0.0f); }
        {   gate_set s = make_set(ctx, 5, 8, N_KV_HEAD, nkv, F16, F16, F16); // gqa 2: the smallest even gqa
            gate_check("gqa 2 (boundary, H 8 Hkv 4)", true, s, 1, nullptr, nullptr, nullptr, 0.0f); }
        {   gate_set s = make_set(ctx, 5, 22, N_KV_HEAD, nkv, F16, F16, F16); // H % Hkv != 0
            gate_check("H 22 not a multiple of Hkv 4", false, s, 1, nullptr, nullptr, nullptr, 0.0f); }
        {   gate_set s = make_set(ctx, 5, N_KV_HEAD, N_KV_HEAD, nkv, F16, F16, F16); // gqa 1
            gate_check("gqa 1 (H 4 Hkv 4)", false, s, 1, nullptr, nullptr, nullptr, 0.0f); }
        {   gate_set s = make_set(ctx, 5, N_HEAD, N_KV_HEAD, nkv, F16, F16, F16);
            s.q->ne[1] = 0; s.mask->ne[1] = 0; // T 0: set after building, so ggml never sees a zero-size tensor
            gate_check("T=0", false, s, 1, nullptr, nullptr, nullptr, 0.0f); }
        {   gate_set s = make_set(ctx, 9, N_HEAD, N_KV_HEAD, nkv, F16, F16, F16);
            gate_check("T=9", false, s, 1, nullptr, nullptr, nullptr, 0.0f); }
        {   gate_set s = make_set(ctx, 5, N_HEAD, N_KV_HEAD, nkv, GGML_TYPE_Q8_0, F16, F16);
            gate_check("K q8_0", false, s, 1, nullptr, nullptr, nullptr, 0.0f); }
        {   gate_set s = make_set(ctx, 5, N_HEAD, N_KV_HEAD, nkv, F16, GGML_TYPE_Q8_0, F16);
            gate_check("V q8_0", false, s, 1, nullptr, nullptr, nullptr, 0.0f); }
        {   gate_set s = make_set(ctx, 5, N_HEAD, N_KV_HEAD, nkv, F32, F16, F16);
            gate_check("K f32 (not f16)", false, s, 1, nullptr, nullptr, nullptr, 0.0f); }
        {   gate_set s = make_set(ctx, 5, N_HEAD, N_KV_HEAD, nkv, F16, F16, F32);
            gate_check("mask f32 (not f16)", false, s, 1, nullptr, nullptr, nullptr, 0.0f); }
        {   gate_set s = make_set(ctx, 5, N_HEAD, N_KV_HEAD, nkv, F16, F16, F16);
            ggml_tensor * sinks = ggml_new_tensor_1d(ctx, F32, N_HEAD);
            gate_check("sinks set", false, s, 1, sinks, nullptr, nullptr, 0.0f); }
        {   gate_set s = make_set(ctx, 5, N_HEAD, N_KV_HEAD, nkv, F16, F16, F16);
            ggml_tensor * vm = ggml_new_tensor_2d(ctx, F32, D_HEAD, D_HEAD);
            gate_check("v_mla set", false, s, 1, nullptr, vm, nullptr, 0.0f); }
        {   gate_set s = make_set(ctx, 5, N_HEAD, N_KV_HEAD, nkv, F16, F16, F16);
            ggml_tensor * tk = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, nkv, 5);
            gate_check("top_k set", false, s, 1, nullptr, nullptr, tk, 0.0f); }
        {   gate_set s = make_set(ctx, 5, N_HEAD, N_KV_HEAD, nkv, F16, F16, F16);
            gate_check("2 streams", false, s, 2, nullptr, nullptr, nullptr, 0.0f); }
        {   gate_set s = make_set(ctx, 5, N_HEAD, N_KV_HEAD, nkv, F16, F16, F16);
            gate_check("max_bias 0.5", false, s, 1, nullptr, nullptr, nullptr, 0.5f); }
        {   gate_set s = make_set(ctx, 5, N_HEAD, N_KV_HEAD, nkv, F16, F16, F16);
            s.mask->ne[1] = 4; // mask rows != T
            gate_check("mask ne[1] != T (4 vs 5)", false, s, 1, nullptr, nullptr, nullptr, 0.0f); }
        {   gate_set s = make_set(ctx, 5, N_HEAD, N_KV_HEAD, nkv, F16, F16, F16);
            s.q->ne[3] = 2; // q with a 4th dim
            gate_check("q ne[3] = 2", false, s, 1, nullptr, nullptr, nullptr, 0.0f); }
        {   gate_set s = make_set(ctx, 5, N_HEAD, N_KV_HEAD, nkv, F16, F16, F16);
            s.mask->ne[2] = 2; // mask with a 3rd dim
            gate_check("mask ne[2] = 2", false, s, 1, nullptr, nullptr, nullptr, 0.0f); }

        // the switch: read once from the env; the gate is off when the env is not exactly "1"
        gate_set s = make_set(ctx, 5, N_HEAD, N_KV_HEAD, nkv, F16, F16, F16);
        const bool sw = llama_pao_lw2_on();
        report("switch == env (PAOAI_LW2_PACK == \"1\")", sw == expect_on,
               std::string("switch ") + (sw ? "on" : "off") + ", env expects " + (expect_on ? "on" : "off"));
        const bool ok = llama_pao_lw2_ok(s.q, s.k, s.v, s.mask, nullptr, nullptr, nullptr, 1, 0.0f);
        report("ok (switch and gate) == env, valid T=5", ok == expect_on,
               std::string("ok ") + (ok ? "true" : "false") + ", env expects " + (expect_on ? "on" : "off"));
        ggml_free(ctx);
    }

    // ---- numeric cases: pack vs plain, CPU ----------------------------------------------------------------------------
    const int64_t T_list[]   = { 1, 2, 3, 5, 8 };
    const int64_t NKV_list[] = { 256, 2048, 8192 };
    for (int64_t nkv : NKV_list) {
        for (int64_t T : T_list) {
            cmp_t c;
            std::string err;
            const bool exact = (T >= 2) || (nkv == 256);
            const std::string name = "T=" + std::to_string(T) + " n_kv=" + std::to_string(nkv) + " pack vs plain";
            if (!run_pair(be, T, nkv, c, err)) {
                report(name, false, "error: " + err);
                continue;
            }
            char line[256];
            std::snprintf(line, sizeof(line), "max|diff|=%.3e NMSE=%.3e finite=%s bar=%s", c.max_abs, c.nmse,
                          c.finite ? "yes" : "no", exact ? "max|diff| == 0" : "NMSE <= 1e-12");
            const bool pass = c.finite && (exact ? (c.max_abs == 0.0) : (c.nmse <= 1e-12));
            report(name, pass, line);
        }
    }

    // diagnostic rows (an addition to the spec bars, labelled diag): the T=1 pairs at n_kv 2048 and 8192 with ONE CPU thread.
    // One thread gives the split-KV path one chunk, so today's kernel runs the same accumulation order as the pack. A pass
    // shows the pack's T=1 math equals today's kernel, and the T=1 difference above comes from the chunking of the split path.
    ggml_backend_cpu_set_n_threads(be, 1);
    for (int64_t nkv : { 2048, 8192 }) {
        cmp_t c;
        std::string err;
        const std::string name = "diag 1 thread T=1 n_kv=" + std::to_string(nkv) + " pack vs plain";
        if (!run_pair(be, 1, nkv, c, err)) {
            report(name, false, "error: " + err);
            continue;
        }
        char line[256];
        std::snprintf(line, sizeof(line), "max|diff|=%.3e NMSE=%.3e finite=%s bar=max|diff| == 0 (diag, not a spec bar)",
                      c.max_abs, c.nmse, c.finite ? "yes" : "no");
        report(name, c.finite && c.max_abs == 0.0, line);
    }
    ggml_backend_cpu_set_n_threads(be, n_threads);

    std::printf("done %d of %d checks\n", g_pass, g_total);
    std::fflush(stdout);
    ggml_backend_free(be);
    return (g_total > 0 && g_pass == g_total) ? 0 : 1;
}
