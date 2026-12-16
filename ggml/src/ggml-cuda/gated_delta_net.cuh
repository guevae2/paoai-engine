#include "common.cuh"
#include "ggml.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_cuda_gated_delta_net_fused_cache {
    float * data;        // rollback slot 0
    int64_t slot_stride; // between rollback slots (0 when K==1)
};

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// QS1 (spec QS-S3 E5): the fused rp op writes the committed state to commit and the new bank row to row 1 - ctrl[1] of bank // PaoAI QS1
struct ggml_cuda_qs1_rp_fused { // PaoAI QS1
    float * commit; // PaoAI QS1
    float * bank; // PaoAI QS1
}; // PaoAI QS1
void ggml_cuda_op_gated_delta_net_rp_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_qs1_rp_fused fused); // PaoAI QS1
void ggml_cuda_op_gated_delta_net_rp(ggml_backend_cuda_context & ctx, ggml_tensor * dst); // PaoAI QS1
void ggml_cuda_op_gated_delta_net_cm(ggml_backend_cuda_context & ctx, ggml_tensor * dst); // PaoAI QS1

// Chunked prefill (RDNA3.5): the q/k L2 norms that precede GATED_DELTA_NET (RMS_NORM(x, eps/n) -> SCALE(1/sqrt(n)),
// i.e. x * mul * rsqrt(sum(x^2) + eps) per 128-row) are folded into the chunk kernels. ggml_cuda_gdn_chunk_eligible
// is the exact dispatch condition of the chunked path for this GDN node with these q/k tensors; set_qk_norm registers
// the raw q/k views for the next evaluation of that node (consumed by it).
bool ggml_cuda_gdn_chunk_eligible(const ggml_tensor * gdn, const ggml_tensor * q, const ggml_tensor * k);
void ggml_cuda_gdn_set_qk_norm(const ggml_tensor * gdn, const ggml_tensor * q_raw, const ggml_tensor * k_raw, float eps, float mul);
// chunked prefill: the gated RMS norm of the output (RMS_NORM -> MUL(w) -> MUL(sigmoid/silu(z))) written by the scan kernel
// straight into out (+ optional BF16/F16 copy out16); z / out laid out like the GDN output rows [S_v, H, T]
void ggml_cuda_gdn_set_out_norm(const ggml_tensor * gdn, const float * w, const float * z, float * out, uint16_t * out16, float eps,
        const uint16_t * z16 = nullptr, unsigned * zflag = nullptr, unsigned zbit = 0, const void * zdefer_d = nullptr,
        bool silu = false, bool out16_is_f16 = false, size_t z_wait_bytes = 0);
// chunked prefill: the causal conv + SiLU producing q/k/v is computed by the chunk kernels from the raw conv input
// x [T, C] (or deferred bf16 x16), history st [C, 3] and taps cw [C, 4]; qc/kc/vc = channel of element 0 of each view
void ggml_cuda_gdn_set_conv(const ggml_tensor * gdn, const float * x, const float * st, const float * cw,
        int64_t C, int64_t qc, int64_t kc, int64_t vc,
        const uint16_t * x16 = nullptr, unsigned * xflag = nullptr, unsigned xbit = 0, const void * xdefer_d = nullptr);
// ggml_cuda_gdn_chunk_eligible with the q/k views registered by set_qk_norm (if any)
bool ggml_cuda_gdn_chunk_eligible_node(const ggml_tensor * gdn);

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_cuda_try_gdn_cache_fusion)
void ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              ggml_cuda_gated_delta_net_fused_cache cache);

// Fused Qwen3.5 Gated DeltaNet decode step (see ggml_cuda_try_gdn_decode_fusion). All strides in elements.
struct ggml_cuda_gdn_decode_args {
    // conv: conv_state_in [d_conv-1, C] (contiguous, per channel), qkv [C] with stride, conv_w [d_conv, C]
    const float * conv_state_in;
    const float * qkv;
    int64_t       qkv_stride;
    const float * conv_w;
    float         conv_bias;      // 0.0f (ssm_conv adds a runtime zero when there is no bias)
    float *       conv_state_out; // [d_conv-1, C] (contiguous) cache row
    // gate / beta
    const float * alpha;          // [H_v]
    const float * dt_bias;        // [H_v]
    const float * ssm_a;          // [H_v]
    const float * beta;           // [H_v]
    float         eps_l2;
    // recurrence
    const float *   state_cache;      // [S*S*H_v, n_slots] cache, row = state_ids[0] (transposed per head: [col][row])
    const int32_t * state_ids;
    int64_t         state_row_stride;
    float *       state_out;      // [S, S, H_v] cache row
    float         scale;          // 1/sqrt(S)
    // gated rms norm
    const float * norm_w;         // [S]
    const ggml_tensor * norm_w_tensor = nullptr;
    float         eps_rms;
    float *       out;            // [S, H_v]
    float *       attn_out;       // [S, H_v] pre-norm scratch (set by the host)
    int64_t       S, H_k, H_v, d_conv;
};

void ggml_cuda_op_gdn_decode_fused(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_decode_args & args);
// first kernel only: writes the pre-norm attention output [S, H_v] to attn_scratch (the gated norm is applied by the consumer)
void ggml_cuda_op_gdn_decode_fused_prenorm(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_decode_args & args, float * attn_scratch);

// Phase TG-2 (TG2-L1/L2): Fused Qwen3.5 GDN speculative verify step (n_tokens = 2..16, n_seqs = 1, S == 128).
// Supports both GGML_OP_GATED_DELTA_NET_RP (LLAMA_RS_REPLAY=1) and GGML_OP_GATED_DELTA_NET.
struct ggml_cuda_gdn_verify_args {
    // conv
    const float * conv_state_in;       // [3, C] contiguous
    const float * qkv;                 // [C, n_tokens] (transposed view concat->src[1])
    int64_t       qkv_stride_tok;      // stride between tokens in floats (= C)
    const float * conv_w;              // [4, C] contiguous
    float         conv_bias;           // 0.0f
    int           n_conv_snaps;        // 1..17
    int           conv_snap_s_idx[17]; // start frame index in [0..n_tokens] matching delta-net-base.cpp
    float *       conv_snap_ptrs[17];  // [3, C] cache row pointers
    // Q/K norm (build_gdn_l2_norm = RMS_NORM(eps_qk) -> SCALE(qk_scale), or L2_NORM)
    bool          use_rms_mean;
    float         eps_qk;
    float         qk_scale;
    // alpha / beta
    const float * alpha;               // [H_v, n_tokens]
    int64_t       alpha_stride_t;      // elements
    const float * dt_bias;             // [H_v]
    const float * ssm_a;               // [H_v]
    const float * beta;                // [H_v, n_tokens]
    int64_t       beta_stride_t;       // elements
    // state cache
    const float *   state_cache;       // [S*S*H_v, n_slots]
    const int32_t * state_ids;
    int64_t         state_row_stride;
    // RP mode
    bool            is_rp;
    const float *   rp_bank_in;
    const int32_t * rp_ctrl;
    float *         rp_commit_out;
    float *         rp_bank_out;
    int             rp_P;
    int             rp_bank_flip;
    int             rp_form;
    // plain (non-RP) mode
    float *         plain_state_out;
    int64_t         plain_slot_stride;
    int             plain_K;
    // output norm + z gate
    float         scale;               // 1/sqrt(S)
    const float * norm_w;              // [S]
    float         eps_rms;
    const float * z_in;                // optional [S, H_v, n_tokens] (pre-SiLU)
    float *       out;                 // [S, H_v, n_tokens]
    int64_t       S, H_k, H_v, d_conv, n_tokens;
    // TG2-L2 switches
    bool          nt_store;
    const void *  prefetch_ptr;
    size_t        prefetch_bytes;
    // P17 (BUG-3 Bit 1): Qwen4 sigmoid(z) + strided z + Q8_1 / MMQ<D4> producer dual-write
    int64_t       z_stride_t     = 0;
    bool          z_is_sigmoid   = false;
    const ggml_tensor * out_tensor = nullptr;
    void *        out_q8         = nullptr;
    void *        out_mmq        = nullptr;
};

void ggml_cuda_op_gdn_verify_fused(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_verify_args & args);
