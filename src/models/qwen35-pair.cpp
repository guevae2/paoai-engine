// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
//
// E3 part B: piece-group graph for the Qwen3.5 dense builder (PAOAI_PAIR=1).
// One ubatch of T words (513..2048) is cut into P = ceil(T/512) pieces of 512 rows (the last one shorter). Each piece
// runs every op on exactly the rows a -ub 512 run gives it; the graph is built unit by unit in paoai-order.h order
// (N, QKV, G, S1, S2, O, F0 per piece per layer). The recurrent state and the conv tail chain piece p-1 -> p inside the
// graph; only the last piece writes them to the cache. Attention pieces write their own K/V rows (views of the ubatch
// idx input) and read n_kv_p cells, the n_kv a -ub 512 ubatch ending at the same cell sees.

#include "models.h"
#include "llama-memory-recurrent.h"
#include "llama-kv-cache.h"
#include "llama-impl.h"
#include "llama-pao-fk.h"
#include "paoai-order.h"
#include "paoai-order-p7.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <vector>

// the PaoAI PAIR lines go straight to stderr, as the PaoAI NPU lines do: LLAMA_LOG_INFO puts "0.07.899.905 I " in front of them
// in llama-perplexity, and read_e3.py needs lines that start with "PaoAI PAIR: "
#define PAO_PAIR_LOG(...) do { fprintf(stderr, __VA_ARGS__); fflush(stderr); } while (0)

static std::atomic<uint64_t> g_pao_pair_n{0};
static std::atomic<uint64_t> g_pao_single_n{0};

// printed by the llama_context destructor (read_e3.py RE_PAIR_END)
void llama_pao_pair_end_line();
void llama_pao_pair_end_line() {
    const char * env = getenv("PAOAI_PAIR");
    if (env && strcmp(env, "1") == 0) {
        // one line per context that computed graphs, counts since the last line (llama-perplexity first builds a memory-fit
        // context that computes nothing; read_e3.py needs exactly one end line)
        const unsigned long long np = g_pao_pair_n.exchange(0);
        const unsigned long long ns = g_pao_single_n.exchange(0);
        if (np + ns > 0) {
            PAO_PAIR_LOG("PaoAI PAIR: end pairs %llu single %llu\n", np, ns);
        }
    }
}

// per-piece RoPE ids: 4 x rows I32 (section-major, as llm_graph_input_pos lays out the whole ubatch)
class llm_graph_input_pao_pos : public llm_graph_input_i {
public:
    explicit llm_graph_input_pao_pos(int64_t n_pos_per_embd) : n_pos_per_embd(n_pos_per_embd) {}

    void set_input(const llama_ubatch * ubatch) override {
        GGML_ASSERT(ubatch->pos);
        for (size_t p = 0; p < pos.size(); ++p) {
            const int64_t r = rows[p];
            const int64_t o = off[p];
            std::vector<int32_t> buf(r * n_pos_per_embd, 0);
            if (ubatch->token && n_pos_per_embd == 4) {
                for (int64_t i = 0; i < r; ++i) {
                    buf[i]         = ubatch->pos[o + i];
                    buf[i + r]     = ubatch->pos[o + i];
                    buf[i + 2 * r] = ubatch->pos[o + i];
                    buf[i + 3 * r] = 0;
                }
            } else {
                for (int64_t k = 0; k < n_pos_per_embd; ++k) {
                    for (int64_t i = 0; i < r; ++i) {
                        buf[k * r + i] = ubatch->pos[k * ubatch->n_tokens + o + i];
                    }
                }
            }
            ggml_backend_tensor_set(pos[p], buf.data(), 0, ggml_nbytes(pos[p]));
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        GGML_UNUSED(params);
        return false;
    }

    std::vector<ggml_tensor *> pos;
    std::vector<int64_t>       rows;
    std::vector<int64_t>       off;
    const int64_t              n_pos_per_embd;
};

[[noreturn]] static void pao_pair_stop(int n_layer, int P) {
    PAO_PAIR_LOG("PaoAI PAIR: STOP pair_order layers %d P %d\n", n_layer, P);
    fflush(stdout);
    fflush(stderr);
    _exit(4);
}

static bool pao_pair_unified_on() {
    static const bool v = [] {
        const char * e = getenv("PAOAI_NPU_UNIFIED");
        return e && e[0] == '1' && !e[1];
    }();
    return v;
}

bool llama_model_qwen35::graph::pair_try(ggml_tensor * inpL, llm_graph_input_mem_hybrid * inp) {
    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);
    static const char * env = getenv("PAOAI_PAIR");
    if (!env) {
        return false;
    }
    if (strcmp(env, "1") != 0) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) {
            PAO_PAIR_LOG("PaoAI PAIR: ignored value %s\n", env);
        }
        return false;
    }

    const int64_t T = n_tokens;
    // count computed graphs only (interface section 3): never a reserve build, singles only with 16 or more words
    const bool counted = !inp->get_attn()->mctx->paoai_reserve();
    if (T < 513 || T > 2048) {
        if (counted && T >= 16) {
            g_pao_single_n++;
        }
        return false;
    }
    const int P  = (int) ((T + 511) / 512);
    const int NL = (int) n_layer;

    llm_graph_input_rs      * inp_rs   = inp->get_recr();
    llm_graph_input_attn_kv * inp_attn = inp->get_attn();
    const auto * mctx_kv = inp_attn->mctx;
    const auto * mctx_rs = inp_rs->mctx;

    // guard
    const bool pair_unified = pao_pair_unified_on();
    const char * why = nullptr;
    uint32_t h0 = 0;
    if (llama_rs_keep_snapshots(cparams, ubatch.n_seq_tokens)) {
        why = "keep";
    } else if (inp_rs->rp_on && !pair_unified) {
        why = "replay";
    } else if (cparams.embeddings_nextn_masked || (cparams.embeddings_nextn && !pair_unified)) {
        why = "nextn";
    } else {
        for (bool b : cparams.embeddings_layer_inp) {
            if (b) { why = "layerinp"; break; }
        }
    }
    if (!why) {
        int il_a = -1;
        for (int il = 0; il < NL; ++il) {
            if (!hparams.is_recr(il)) { il_a = il; break; }
        }
        if (il_a >= 0) {
            ggml_tensor * vv = mctx_kv->get_v(ctx0, il_a);
            if (vv->nb[1] > vv->nb[2]) {
                why = "vtrans";
            }
        }
    }
    if (!why) {
        if (ubatch.n_seqs != 1 || ubatch.n_seqs_unq != 1 || ubatch.n_seq_tokens != (uint32_t) T || !mctx_kv->paoai_run(h0)) {
            why = "cells";
        }
    }
    if (why) {
        static std::atomic<uint32_t> said{0};
        const uint32_t bit = why[0] == 'k' ? 1u : why[0] == 'r' ? 2u : why[0] == 'n' ? 4u : why[0] == 'v' ? 8u : why[0] == 'c' ? 16u : 32u;
        if (!(said.fetch_or(bit) & bit)) {
            PAO_PAIR_LOG("PaoAI PAIR: off reason %s\n", why);
        }
        if (counted) {
            g_pao_single_n++;
        }
        return false;
    }

    static const bool use_p7_order = [] {
        const char * e = getenv("PAOAI_PAIR_ORDER");
        if (!e || !e[0] || strcmp(e, "0") == 0 || strcmp(e, "e3") == 0) {
            return false;
        }
        if (strcmp(e, "p7") == 0) {
            PAO_PAIR_LOG("PAOAI_PAIR_ORDER=p7: post-P6 calibrated P=4 order\n");
            return true;
        }
        GGML_ABORT("PaoAI P7-L2: PAOAI_PAIR_ORDER=%s is not 0, e3 or p7", e);
    }();

    const paoai_order_tab * tab = nullptr;
    if (use_p7_order && NL == paoai_order_p7_tab.n_layer && P == paoai_order_p7_tab.n_piece) {
        tab = &paoai_order_p7_tab;
    } else {
        for (int i = 0; i < paoai_order_n_tabs; ++i) {
            if (paoai_order_tabs[i].n_layer == NL && paoai_order_tabs[i].n_piece == P) {
                tab = &paoai_order_tabs[i];
                break;
            }
        }
    }
    if (!tab) {
        pao_pair_stop(NL, P);
    }

    {
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) {
            PAO_PAIR_LOG("PaoAI PAIR: on ffn_chunks 1 pieces %d\n", P);
        }
    }
    if (pair_unified && (inp_rs->rp_on || cparams.embeddings_nextn)) {
        static std::atomic<bool> said_uni{false};
        if (!said_uni.exchange(true)) {
            PAO_PAIR_LOG("PaoAI PAIR: unified server mode active (rp_on=%d nextn=%d)\n",
                    inp_rs->rp_on ? 1 : 0, cparams.embeddings_nextn ? 1 : 0);
        }
    }
    if (counted) {
        g_pao_pair_n++;
    }

    const char * denv = getenv("PAOAI_PAIR_DUMP");
    const bool   dump = denv && strcmp(denv, "1") == 0;

    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // linear-layer sizes
    const int64_t d_inner     = hparams.ssm_d_inner;
    const int64_t head_k_dim  = hparams.ssm_d_state;
    const int64_t num_k_heads = hparams.ssm_n_group;
    const int64_t num_v_heads = hparams.ssm_dt_rank;
    const int64_t head_v_dim  = num_v_heads > 0 ? d_inner / num_v_heads : 0;
    const int64_t n_seqs      = 1;

    // pieces
    std::vector<int64_t> p_off(P), p_rows(P);
    for (int p = 0; p < P; ++p) {
        p_off[p]  = 512 * (int64_t) p;
        p_rows[p] = std::min<int64_t>(512, T - p_off[p]);
    }

    // per-piece RoPE ids
    auto pos_in = std::make_unique<llm_graph_input_pao_pos>((int64_t) hparams.n_pos_per_embd());
    for (int p = 0; p < P; ++p) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, p_rows[p] * (int64_t) hparams.n_pos_per_embd());
        ggml_set_input(t);
        pos_in->pos.push_back(t);
        pos_in->rows.push_back(p_rows[p]);
        pos_in->off.push_back(p_off[p]);
    }
    auto * pos_inp = (llm_graph_input_pao_pos *) res->add_input(std::move(pos_in));

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    struct carry {
        int           layer = 0;        // the layer whose input x is
        ggml_tensor * x     = nullptr;  // layer input rows (residual)
        ggml_tensor * xn    = nullptr;  // attn_norm(x)
        ggml_tensor * qkv_mixed = nullptr;
        ggml_tensor * z     = nullptr;
        ggml_tensor * q     = nullptr;  // Qcur_full (attention)
        ggml_tensor * k     = nullptr;
        ggml_tensor * v     = nullptr;
        ggml_tensor * gate  = nullptr;  // attention gate
        ggml_tensor * s1    = nullptr;
        ggml_tensor * s2    = nullptr;
        ggml_tensor * o     = nullptr;
    };
    std::vector<carry> pc(P);
    for (int p = 0; p < P; ++p) {
        pc[p].x = ggml_view_2d(ctx0, inpL, inpL->ne[0], p_rows[p], inpL->nb[1], p_off[p] * inpL->nb[1]);
    }
    std::vector<ggml_tensor *> conv_carry(NL, nullptr);
    std::vector<ggml_tensor *> state_carry(NL, nullptr);
    std::vector<int>           s1_next(NL, 0);

    auto need = [&](bool ok) {
        if (!ok) {
            pao_pair_stop(NL, P);
        }
    };

    static const char * uname[7] = { "N", "QKV", "G", "S1", "S2", "O", "F0" };

    for (int iu = 0; iu < tab->n_units; ++iu) {
        const paoai_unit & U = tab->u[iu];
        const int p  = U.piece;
        const int il = U.layer;
        need(p < P && il < NL && U.kind <= PAO_U_F0);
        carry & c = pc[p];
        need(c.layer == il);

        const int64_t rows = p_rows[p];
        const int64_t off  = p_off[p];
        const bool    recr = hparams.is_recr(il);
        const auto &  L    = model.layers[il];

        const int n0 = ggml_graph_n_nodes(gf);

        switch (U.kind) {
            case PAO_U_N: {
                if (il == 0) {
                    c.xn = build_norm(c.x, L.attn_norm, nullptr, LLM_NORM_RMS, il);
                    cb(c.xn, "attn_norm", il);
                    ggml_build_forward_expand(gf, c.xn);
                }
                need(c.xn != nullptr);
            } break;

            case PAO_U_QKV: {
                need(c.xn != nullptr);
                if (recr) {
                    ggml_tensor * qkv_mixed = build_lora_mm(L.wqkv, c.xn, L.wqkv_s);
                    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], rows, n_seqs);
                    cb(qkv_mixed, "linear_attn_qkv_mixed", il);
                    c.qkv_mixed = qkv_mixed;
                    ggml_build_forward_expand(gf, qkv_mixed);
                } else {
                    ggml_tensor * Qf, * Kc, * Vc;
                    if (L.wqkv) {
                        // fused path of build_qkv (reshape = false), with this piece's rows
                        const int64_t n_embd_q = n_embd_head * 2 * n_head;
                        const int64_t n_embd_k = n_embd_head * n_head_kv;
                        ggml_tensor * qkv = build_lora_mm(L.wqkv, c.xn, L.wqkv_s);
                        cb(qkv, "wqkv", il);
                        if (L.wqkv_b) {
                            qkv = ggml_add(ctx0, qkv, L.wqkv_b);
                            cb(qkv, "wqkv_b", il);
                        } else if (L.wq_b && L.wk_b && L.wv_b) {
                            ggml_tensor * qkv_b = ggml_concat(ctx0, ggml_concat(ctx0, L.wq_b, L.wk_b, 0), L.wv_b, 0);
                            qkv = ggml_add(ctx0, qkv, qkv_b);
                            cb(qkv, "wqkv_b", il);
                        }
                        Qf = ggml_view_2d(ctx0, qkv, n_embd_q, rows, qkv->nb[1], 0);
                        Kc = ggml_view_2d(ctx0, qkv, n_embd_k, rows, qkv->nb[1], ggml_row_size(qkv->type, n_embd_q));
                        Vc = ggml_view_2d(ctx0, qkv, n_embd_head * n_head_kv, rows, qkv->nb[1],
                                ggml_row_size(qkv->type, n_embd_q + n_embd_k));
                        Qf = ggml_cont(ctx0, Qf);
                        Kc = ggml_cont(ctx0, Kc);
                        Vc = ggml_cont(ctx0, Vc);
                    } else {
                        // separate path: build_qkv does not use n_tokens when reshape = false
                        auto qkv = build_qkv(L, c.xn,
                                n_embd_head * 2, n_head,
                                n_embd_head,     n_head_kv,
                                n_embd_head,     n_head_kv,
                                il, false);
                        Qf = qkv.q;
                        Kc = qkv.k;
                        Vc = qkv.v;
                    }
                    cb(Qf, "Qcur_full", il);
                    cb(Kc, "Kcur", il);
                    cb(Vc, "Vcur", il);
                    c.q = Qf;
                    c.k = Kc;
                    c.v = Vc;
                    ggml_build_forward_expand(gf, Qf);
                    ggml_build_forward_expand(gf, Kc);
                    ggml_build_forward_expand(gf, Vc);
                }
            } break;

            case PAO_U_G: {
                need(recr && c.xn != nullptr);
                ggml_tensor * z = build_lora_mm(L.wqkv_gate, c.xn, L.wqkv_gate_s);
                cb(z, "z", il);
                c.z = z;
                ggml_build_forward_expand(gf, z);
            } break;

            case PAO_U_S1: {
                need(s1_next[il] == p);
                s1_next[il]++;
                const bool last = (p == P - 1);
                if (recr) {
                    need(c.qkv_mixed != nullptr);
                    ggml_tensor * beta = build_lora_mm(L.ssm_beta, c.xn, L.ssm_beta_s);
                    beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, rows, n_seqs);
                    cb(beta, "beta", il);
                    beta = ggml_sigmoid(ctx0, beta);
                    cb(beta, "beta_sigmoid", il);

                    ggml_tensor * alpha = build_lora_mm(L.ssm_alpha, c.xn, L.ssm_alpha_s);
                    alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, rows, n_seqs);
                    cb(alpha, "alpha", il);
                    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, L.ssm_dt);
                    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
                    cb(alpha_softplus, "a_softplus", il);
                    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, L.ssm_a);
                    cb(gate, "gate", il);
                    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, rows, n_seqs);

                    ggml_tensor * conv_states_all = mctx_rs->get_r_l(il);
                    ggml_tensor * ssm_states_all  = mctx_rs->get_s_l(il);
                    const auto    kv_head         = mctx_rs->get_head();
                    const auto    mem_size        = mctx_rs->get_size();

                    ggml_tensor * conv_kernel      = L.ssm_conv1d;
                    const int64_t conv_kernel_size = conv_kernel->ne[0];
                    const int64_t conv_channels    = d_inner + 2 * hparams.ssm_n_group * hparams.ssm_d_state;

                    // conv input: piece 0 reads the cache, piece p > 0 takes the last K-1 columns of piece p-1
                    ggml_tensor * conv_states;
                    if (p == 0) {
                        conv_states = build_rs(inp_rs, conv_states_all, hparams.n_embd_r(), n_seqs);
                        cb(conv_states, "conv_states", il);
                        conv_states = ggml_reshape_3d(ctx0, conv_states, conv_kernel_size - 1, conv_channels, n_seqs);
                        cb(conv_states, "conv_states_reshaped", il);
                    } else {
                        ggml_tensor * prev = conv_carry[il];
                        need(prev != nullptr);
                        const int64_t s_idx = prev->ne[0] - (conv_kernel_size - 1);
                        conv_states = ggml_view_3d(ctx0, prev, conv_kernel_size - 1, conv_channels, n_seqs,
                                prev->nb[1], prev->nb[2], ggml_row_size(prev->type, s_idx));
                        conv_states = ggml_cont(ctx0, conv_states);
                        cb(conv_states, "conv_states_reshaped", il);
                    }
                    ggml_tensor * qkv_t = ggml_transpose(ctx0, c.qkv_mixed);
                    cb(qkv_t, "qkv_mixed_transposed", il);
                    ggml_tensor * conv_input = ggml_concat(ctx0, conv_states, qkv_t, 0);
                    cb(conv_input, "conv_input", il);
                    conv_carry[il] = conv_input;

                    if (last) {
                        const int64_t row_count = (conv_kernel_size - 1) * conv_channels;
                        const size_t  row_size  = ggml_row_size(conv_states_all->type, row_count);
                        const int64_t s_idx     = conv_input->ne[0] - (conv_kernel_size - 1);
                        ggml_tensor * conv_state_last = ggml_view_3d(ctx0, conv_input,
                                conv_kernel_size - 1, conv_channels, n_seqs,
                                conv_input->nb[1], conv_input->nb[2], ggml_row_size(conv_input->type, s_idx));
                        cb(conv_state_last, "conv_state_last", il);
                        ggml_tensor * conv_state_update = ggml_view_2d(ctx0, conv_states_all,
                                row_count, n_seqs, conv_states_all->nb[1], (0 * mem_size + kv_head) * row_size);
                        cb(conv_state_update, "conv_state_update", il);
                        ggml_build_forward_expand(gf, ggml_cpy(ctx0, conv_state_last, conv_state_update));
                    }

                    ggml_tensor * state;
                    if (p == 0) {
                        state = inp_rs->rp_on
                            ? build_rs_replay(inp_rs, ssm_states_all, hparams.n_embd_s(), n_seqs)
                            : build_rs(inp_rs, ssm_states_all, hparams.n_embd_s(), n_seqs);
                        state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
                        if (inp_rs->rp_on) {
                            state = ggml_gated_delta_net_cm(ctx0, state, mctx_rs->get_bank_l(il), inp_rs->rp_ctrl,
                                    (int) hparams.ssm_n_group, (int) hparams.ssm_d_state, (int) cparams.n_rs_seq, cparams.rs_replay_form);
                        }
                        cb(state, "state_predelta", il);
                    } else {
                        state = state_carry[il];
                        need(state != nullptr);
                    }

                    ggml_tensor * conv_out = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
                    cb(conv_out, "conv_output_raw", il);
                    ggml_tensor * conv_qkv_mix = ggml_silu(ctx0, conv_out);
                    cb(conv_qkv_mix, "conv_output_silu", il);

                    const int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
                    const int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, qkv_dim);

                    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, rows, n_seqs,
                            ggml_row_size(conv_qkv_mix->type, head_k_dim), nb1_qkv, nb1_qkv * rows, 0);
                    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, rows, n_seqs,
                            ggml_row_size(conv_qkv_mix->type, head_k_dim), nb1_qkv, nb1_qkv * rows,
                            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));
                    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, rows, n_seqs,
                            ggml_row_size(conv_qkv_mix->type, head_v_dim), nb1_qkv, nb1_qkv * rows,
                            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));
                    cb(q_conv, "q_conv", il);
                    cb(k_conv, "k_conv", il);
                    cb(v_conv, "v_conv", il);

                    const float eps_norm = hparams.f_norm_rms_eps;
                    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
                    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

                    if (num_k_heads != num_v_heads && (!cparams.fused_gdn_ar || !cparams.fused_gdn_ch)) {
                        GGML_ASSERT(num_v_heads % num_k_heads == 0);
                        q_conv = ggml_repeat_4d(ctx0, q_conv, head_k_dim, num_v_heads, rows, n_seqs);
                        k_conv = ggml_repeat_4d(ctx0, k_conv, head_k_dim, num_v_heads, rows, n_seqs);
                    }
                    cb(q_conv, "q_conv_predelta", il);
                    cb(k_conv, "k_conv_predelta", il);
                    cb(v_conv, "v_conv_predelta", il);

                    auto attn_out = build_delta_net(q_conv, k_conv, v_conv, gate, beta, state, il);
                    ggml_tensor * output    = attn_out.first;
                    ggml_tensor * new_state = attn_out.second;
                    cb(output, "attn_output", il);
                    cb(new_state, "new_state", il);
                    state_carry[il] = new_state;

                    if (last) {
                        ggml_build_forward_expand(gf,
                                ggml_cpy(ctx0, new_state,
                                    ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs, ssm_states_all->nb[1],
                                        kv_head * hparams.n_embd_s() * ggml_element_size(ssm_states_all))));
                    }
                    c.s1 = output;
                    ggml_build_forward_expand(gf, output);
                } else {
                    need(c.q && c.k && c.v);
                    ggml_tensor * Qf = c.q;
                    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qf, n_embd_head, n_head, rows,
                            ggml_element_size(Qf) * n_embd_head * 2,
                            ggml_element_size(Qf) * n_embd_head * 2 * n_head, 0);
                    cb(Qcur, "Qcur_reshaped", il);
                    Qcur = build_norm(Qcur, L.attn_q_norm, nullptr, LLM_NORM_RMS, il);
                    cb(Qcur, "Qcur_normed", il);

                    ggml_tensor * Kcur = ggml_reshape_3d(ctx0, c.k, n_embd_head, n_head_kv, rows);
                    Kcur = build_norm(Kcur, L.attn_k_norm, nullptr, LLM_NORM_RMS, il);
                    cb(Kcur, "Kcur_normed", il);

                    ggml_tensor * gate = ggml_view_3d(ctx0, Qf, n_embd_head, n_head, rows,
                            ggml_element_size(Qf) * n_embd_head * 2,
                            ggml_element_size(Qf) * n_embd_head * 2 * n_head,
                            ggml_element_size(Qf) * n_embd_head);
                    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, rows);
                    cb(gate, "gate_reshaped", il);
                    c.gate = gate;

                    ggml_tensor * Vcur = ggml_reshape_3d(ctx0, c.v, n_embd_head, n_head_kv, rows);

                    ggml_tensor * ppos = pos_inp->pos[p];
                    Qcur = ggml_rope_multi(ctx0, Qcur, ppos, nullptr,
                            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                            ext_factor, attn_factor, beta_fast, beta_slow);
                    Kcur = ggml_rope_multi(ctx0, Kcur, ppos, nullptr,
                            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                            ext_factor, attn_factor, beta_fast, beta_slow);
                    cb(Qcur, "Qcur", il);
                    cb(Kcur, "Kcur", il);
                    cb(Vcur, "Vcur", il);

                    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

                    // build_attn with this piece's idx rows, mask rows and n_kv_p cells
                    if (inp_attn->self_k_rot) {
                        Qcur = llama_mul_mat_hadamard(ctx0, Qcur, inp_attn->self_k_rot);
                        Kcur = llama_mul_mat_hadamard(ctx0, Kcur, inp_attn->self_k_rot);
                    }
                    if (inp_attn->self_v_rot) {
                        Vcur = llama_mul_mat_hadamard(ctx0, Vcur, inp_attn->self_v_rot);
                    }
                    ggml_build_forward_expand(gf, Qcur);
                    ggml_build_forward_expand(gf, Vcur);
                    ggml_build_forward_expand(gf, Kcur);

                    ggml_tensor * k_idxs = inp_attn->get_k_idxs();
                    ggml_tensor * v_idxs = inp_attn->get_v_idxs();
                    need(k_idxs->ne[0] == T && v_idxs->ne[0] == T);
                    ggml_tensor * k_idx_p = ggml_view_1d(ctx0, k_idxs, rows, off * ggml_element_size(k_idxs));
                    ggml_tensor * v_idx_p = ggml_view_1d(ctx0, v_idxs, rows, off * ggml_element_size(v_idxs));
                    ggml_build_forward_expand(gf, mctx_kv->cpy_k(ctx0, Kcur, k_idx_p, il));
                    ggml_build_forward_expand(gf, mctx_kv->cpy_v(ctx0, Vcur, v_idx_p, il));

                    const int64_t n_kv_p = mctx_kv->paoai_n_kv_at(h0 + (uint32_t) (off + rows));
                    ggml_tensor * kq_mask = inp_attn->get_kq_mask();
                    need(kq_mask->ne[0] >= n_kv_p && kq_mask->ne[1] >= off + rows);
                    ggml_tensor * mask_p = ggml_view_4d(ctx0, kq_mask, n_kv_p, rows, 1, 1,
                            kq_mask->nb[1], kq_mask->nb[2], kq_mask->nb[3], off * kq_mask->nb[1]);
                    if (!ggml_is_contiguous(mask_p)) {
                        mask_p = ggml_cont(ctx0, mask_p); // flash-attn needs a solid mask block
                    }

                    ggml_tensor * kf = mctx_kv->get_k(ctx0, il);
                    ggml_tensor * vf = mctx_kv->get_v(ctx0, il);
                    need(kf->ne[2] >= n_kv_p && vf->ne[2] >= n_kv_p);
                    ggml_tensor * k_p = ggml_view_4d(ctx0, kf, kf->ne[0], kf->ne[1], n_kv_p, kf->ne[3], kf->nb[1], kf->nb[2], kf->nb[3], 0);
                    ggml_tensor * v_p = ggml_view_4d(ctx0, vf, vf->ne[0], vf->ne[1], n_kv_p, vf->ne[3], vf->nb[1], vf->nb[2], vf->nb[3], 0);

                    ggml_tensor * cur = build_attn_mha(Qcur, k_p, v_p, nullptr, mask_p, nullptr, nullptr, 0, kq_scale, il);
                    cb(cur, "kqv_out", il);
                    if (inp_attn->self_v_rot) {
                        cur = llama_mul_mat_hadamard(ctx0, cur, inp_attn->self_v_rot);
                    }
                    cb(cur, "attn_pregate", il);
                    c.s1 = cur;
                    ggml_build_forward_expand(gf, cur);
                }
            } break;

            case PAO_U_S2: {
                need(c.s1 != nullptr);
                if (recr) {
                    need(c.z != nullptr);
                    ggml_tensor * z_2d = ggml_reshape_4d(ctx0, c.z, head_v_dim, num_v_heads, rows, n_seqs);
                    ggml_tensor * attn_out_norm = build_norm_gated(c.s1, L.ssm_norm, z_2d, il);
                    ggml_tensor * final_output = ggml_reshape_3d(ctx0, attn_out_norm, head_v_dim * num_v_heads, rows, n_seqs);
                    cb(final_output, "final_output", il);
                    c.s2 = final_output;
                } else {
                    need(c.gate != nullptr);
                    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, c.gate);
                    cb(gate_sigmoid, "gate_sigmoid", il);
                    ggml_tensor * cur = ggml_mul(ctx0, c.s1, gate_sigmoid);
                    cb(cur, "attn_gated", il);
                    c.s2 = cur;
                }
                ggml_build_forward_expand(gf, c.s2);
            } break;

            case PAO_U_O: {
                need(c.s2 != nullptr);
                ggml_tensor * cur;
                if (recr) {
                    cur = build_lora_mm(L.ssm_out, c.s2, L.ssm_out_s);
                    cb(cur, "linear_attn_out", il);
                    cur = ggml_reshape_2d(ctx0, cur, n_embd, rows);
                } else {
                    cur = build_lora_mm(L.wo, c.s2, L.wo_s);
                    cb(cur, "attn_output", il);
                }
                c.o = cur;
                ggml_build_forward_expand(gf, cur);
            } break;

            case PAO_U_F0: {
                need(c.o != nullptr);
                ggml_tensor * cur = ggml_add(ctx0, c.o, c.x);
                cb(cur, "attn_residual", il);
                ggml_tensor * ffn_residual = cur;
                ggml_tensor * attn_post_norm = build_norm(cur, L.attn_post_norm, nullptr, LLM_NORM_RMS, il);
                cb(attn_post_norm, "attn_post_norm", il);
                cur = build_layer_ffn(attn_post_norm, il);
                cb(cur, "ffn_out", il);
                cur = ggml_add(ctx0, cur, ffn_residual);
                cb(cur, "post_ffn", il);
                cur = build_cvec(cur, il);
                cb(cur, "l_out", il);
                ggml_build_forward_expand(gf, cur);

                carry next;
                next.layer = il + 1;
                next.x     = cur;
                if (il + 1 < NL) {
                    next.xn = build_norm(cur, model.layers[il + 1].attn_norm, nullptr, LLM_NORM_RMS, il + 1);
                    cb(next.xn, "attn_norm", il + 1);
                    ggml_build_forward_expand(gf, next.xn);
                }
                c = next;
            } break;

            default:
                need(false);
        }

        if (dump) {
            const int n1 = ggml_graph_n_nodes(gf);
            if (n1 > n0) {
                PAO_PAIR_LOG("PaoAI PAIR: L %d %c.%s first %d last %d\n", il, 'A' + p, uname[U.kind], n0, n1 - 1);
            } else {
                PAO_PAIR_LOG("PaoAI PAIR: L %d %c.%s first -1 last -1\n", il, 'A' + p, uname[U.kind]);
            }
        }
    }

    for (int p = 0; p < P; ++p) {
        need(pc[p].layer == NL && pc[p].x != nullptr);
    }

    // tail: output norm on the joined rows (row-wise, same bytes); vocab head per piece with the output rows a -ub 512
    // ubatch would have (a 1-row head takes the mat-vec path, so one joined head is not byte-exact)
    ggml_tensor * cur = pc[0].x;
    for (int p = 1; p < P; ++p) {
        cur = ggml_concat(ctx0, cur, pc[p].x, 1);
    }
    cb(cur, "pair_join", -1);

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    std::vector<int64_t> n_out_p(P, 0);
    int64_t n_out_sum = 0;
    for (int p = 0; p < P; ++p) {
        if (ubatch.output) {
            for (int64_t i = 0; i < p_rows[p]; ++i) {
                n_out_p[p] += ubatch.output[p_off[p] + i] ? 1 : 0;
            }
        } else {
            n_out_p[p] = (n_outputs == T) ? p_rows[p] : (p == P - 1 ? n_outputs : 0);
        }
        n_out_sum += n_out_p[p];
    }
    need(n_out_sum == n_outputs);
    need(inp_out_ids == nullptr || inp_out_ids->ne[0] == n_outputs);

    ggml_tensor * embd   = nullptr;
    ggml_tensor * logits = nullptr;
    int64_t o0 = 0;
    for (int p = 0; p < P; ++p) {
        if (n_out_p[p] == 0) {
            continue;
        }
        ggml_tensor * x;
        if (!cparams.embeddings_nextn_masked && inp_out_ids) {
            ggml_tensor * ids = ggml_view_1d(ctx0, inp_out_ids, n_out_p[p], o0 * ggml_element_size(inp_out_ids));
            x = ggml_get_rows(ctx0, cur, ids);
        } else {
            x = ggml_view_2d(ctx0, cur, cur->ne[0], p_rows[p], cur->nb[1], p_off[p] * cur->nb[1]);
        }
        o0 += n_out_p[p];
        ggml_tensor * lg = build_lora_mm(model.output, x, model.output_s);
        embd   = embd   ? ggml_concat(ctx0, embd,   x,  1) : x;
        logits = logits ? ggml_concat(ctx0, logits, lg, 1) : lg;
    }
    if (logits == nullptr && n_out_sum == 0 && inp_out_ids) {
        // no output row in this ubatch (S1b: the first words of a chunk are not scored): the stock tail, zero rows through the head
        embd   = ggml_get_rows(ctx0, cur, inp_out_ids);
        logits = build_lora_mm(model.output, embd, model.output_s);
    }
    need(logits != nullptr);
    cb(embd, "result_norm", -1);
    res->t_embd = embd;
    cb(logits, "result_output", -1);
    res->t_logits = logits;

    ggml_build_forward_expand(gf, logits);
    if (cparams.embeddings_nextn && res->t_h_nextn) {
        ggml_build_forward_expand(gf, res->t_h_nextn);
    }

    return true;
}
