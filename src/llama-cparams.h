#pragma once

#include "llama.h"

#include <cstdint>
#include <cstdlib>
#include <vector>

#define LLAMA_MAX_SEQ 256

// rollback snapshots only serve partial rollbacks after small (draft-verify) ubatches; a big prompt ubatch writes the final state
// only, so the chunked GDN prefill can run. LLAMA_RS_SNAP_MIN = minimum tokens per seq that skip them (default 256, 0 = never)
inline uint32_t llama_rs_snap_min_env() {
    const char * e = std::getenv("LLAMA_RS_SNAP_MIN");
    return e ? (uint32_t) std::atoi(e) : 256u;
}

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    uint32_t rs_snap_min;     // ubatches with at least this many tokens per seq skip the snapshots (0 = never skip)
    bool     rs_replay = false;   // replay mode active (QS2-S2.1) // PaoAI QS1
    int32_t  rs_replay_form = 0;  // replay ops form (0 = AR statements) // PaoAI QS1
    uint32_t n_outputs_max;   // max outputs supported by the context
    uint32_t n_outputs_max_per_seq;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    int32_t  nextn_layer_offset = 0;

    int32_t  mtp_draft_vocab = 0; // MTP draft vocabulary subset in use by this context (0 = full vocabulary)

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool embeddings_nextn;        // also extract the hidden state before the final output norm
    bool embeddings_nextn_masked; // extract for only rows where batch.logits != 0
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_gdn_ar;       // use fused gated delta net (autoregressive)
    bool fused_gdn_ch;       // use fused gated delta net (chunked)
    bool auto_fgdn;
    bool fused_lid;          // use fused lightning indexer
    bool auto_flid;
    bool fused_dsv4_hc_pre;
    bool fused_dsv4_hc_comb;
    bool fused_dsv4_hc_post;
    bool auto_fhc;
    bool no_perf;
    bool warmup;             // TODO: remove [TAG_LLAMA_GRAPH_NO_WARMUP]
    bool op_offload;
    bool kv_unified;
    bool pipeline_parallel;

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer

    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    llama_context * ctx_other;

    struct llama_mtp_h_stage * mtp_h_stage = nullptr; // R2h C: set for MTP contexts, read by the helper graph input
};

// whether a ubatch with n_seq_tokens tokens per sequence writes the recurrent rollback snapshots
inline bool llama_rs_keep_snapshots(const llama_cparams & cparams, uint32_t n_seq_tokens) {
    return cparams.n_rs_seq > 0 && !(cparams.rs_snap_min > 0 && n_seq_tokens >= cparams.rs_snap_min);
}
