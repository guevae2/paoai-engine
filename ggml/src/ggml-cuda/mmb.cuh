#pragma once
#include "common.cuh"
// Quantized-weight BF16 WMMA GEMM on gfx1151, from 512 tokens up.
// Off unless the backend context opts in (ggml_backend_cuda_set_mmb_enabled).
bool ggml_cuda_mmb_supported_mm  (ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
bool ggml_cuda_mmb_supported_mmid(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst);
void ggml_cuda_mul_mat_mmb   (ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
bool ggml_cuda_pao_35b_p4_enabled();
bool ggml_cuda_mul_mat_mmb_split2(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst0, ggml_tensor * dst1, int split_m);
// PaoAI (Mini-spec FU, roadmap § 6l-E.19.6): a ROCmFP4 matrix through the fused kernel with f16 math. Its check reads
// ctx.rocmfp4_fused only and is called by ggml_cuda_mul_mat's dispatch alone (never by the BF16 marks and fusions)
bool ggml_cuda_mmb_rf4_supported(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
void ggml_cuda_mul_mat_mmb_rf4(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
// PaoAI (Phase TG-1, spec-tg1-wide-verify-pd.md): default-off skinny BN=16 WMMA kernel for T in [PAOAI_SKINNY_MIN_T, PAOAI_SKINNY_MAX_T] (default 9..16)
bool ggml_cuda_mmb_rf4_skinny_active(int64_t T, int * mode_out = nullptr);
// PaoAI (Mini-spec JY, roadmap § 6l-E.19.23): a producer's own f16 copy of t for the F1 matrix that reads t next
// (GGML_CUDA_ROCMFP4_IN16, read once; on unless 0); f32_skipped = t's F32 data is never written
uint16_t * ggml_cuda_rf4_f16_produce(ggml_backend_cuda_context & ctx, const ggml_tensor * t, size_t n, bool f32_skipped);
bool ggml_cuda_rf4_in16();
// qwen4exp QSA indexer scorer: F32 GEMM + relu + 4-head sum (+ compact visibility) in one kernel, dst [M, T/4]
bool ggml_cuda_mmb_idx_score_supported(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * mm, int heads);
void ggml_cuda_mmb_idx_score(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const int32_t * tails, const int32_t * starts);
// PaoAI Phase P20 (PP-9): W_f16 once-per-layer cache + 30 MB MALL-resident sub-strip u16 idx_score + fused topk_u16_expand_512
int  ggml_cuda_pao_35b_p20_idx_mask();
// PaoAI Phase P21B (TG-5): Wave32 fused T=4..64 decode/verify idx_score (Bit 1) + F16 qsa_keys (Bit 2)
int  ggml_cuda_pao_35b_p21_idx_tg_mask();
void ggml_cuda_pao_p20_idx_score_topk_expand(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * score_scratch,
        int w_max_M,
        const int32_t * tails, const int32_t * starts,
        const char * cells, size_t cell_row_bytes,
        const char * tail, size_t tail_row_bytes,
        char * out_ptr, size_t out_row_bytes);
void ggml_cuda_mul_mat_id_mmb(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst);
void ggml_cuda_mmb_begin_graph(ggml_backend_cuda_context & ctx);
// producers that can emit a BF16 copy of an F32 output register it here; returns the BF16 buffer to fill (n elements)
uint16_t * ggml_cuda_mmb_cache_produce(ggml_backend_cuda_context & ctx, const ggml_tensor * t, size_t n);
uint16_t * ggml_cuda_mmb_cache_reserve(ggml_backend_cuda_context & ctx, const ggml_tensor * t, size_t n);
// BF16 copy of tensor t if one is cached for the current graph (consumers may read it instead of the F32 data)
const uint16_t * ggml_cuda_mmb_cache_lookup(ggml_backend_cuda_context & ctx, const ggml_tensor * t);
// producer slots (pinned until the next producer of the same kind): 0 = HC normalized stream xn, 1 = HC gate
uint16_t * ggml_cuda_mmb_slot_reserve(ggml_backend_cuda_context & ctx, int slot, const ggml_tensor * t, size_t n);
void ggml_cuda_mmb_marks_clear(ggml_backend_cuda_context & ctx);
size_t ggml_cuda_mmb_marks_count(ggml_backend_cuda_context & ctx);
void ggml_cuda_mmb_mark_bf16_only(ggml_backend_cuda_context & ctx, const ggml_tensor * t);
bool ggml_cuda_mmb_is_bf16_only(ggml_backend_cuda_context & ctx, const ggml_tensor * t);
int  ggml_cuda_pao_35b_moe_pp_v2_mode();
bool ggml_cuda_pao_35b_p8b_moe_q6q8_on();
int  ggml_cuda_pao_35b_p12_fuse_mask();
int  ggml_cuda_pao_35b_p13_fuse_mask();
void ggml_cuda_mmb_mark_fp16_only(ggml_backend_cuda_context & ctx, const ggml_tensor * t);
bool ggml_cuda_mmb_is_fp16_only(ggml_backend_cuda_context & ctx, const ggml_tensor * t);
bool ggml_cuda_mmb_gatemix();
// two F32-weight GEMMs (M1 + M2 <= 128 rows) on the same F32 activations in one pass (qwen4exp ssm_beta + ssm_alpha)
bool ggml_cuda_mmb_f32_dual(ggml_backend_cuda_context & ctx, const ggml_tensor * w1, const ggml_tensor * w2, const ggml_tensor * x, ggml_tensor * d1, ggml_tensor * d2);
// P4-L2 (spec-phase4-1000tps.md r1 Sec 2.2): PAOAI_MMB_V2=0..1 (default 0) dual RF4 (type 101) GEMM + inline F32->F16
bool ggml_cuda_mmb_v2_on();
bool ggml_cuda_mmb_rf4_dual(ggml_backend_cuda_context & ctx, const ggml_tensor * w1, const ggml_tensor * w2, const ggml_tensor * x, ggml_tensor * d1, ggml_tensor * d2);
int  ggml_cuda_pao_mmb_rf4_dual_match(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
bool ggml_cuda_mmb_down16();
bool ggml_cuda_mmb_res16();
bool ggml_cuda_mmb_blk16();
bool ggml_cuda_hc_gate_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * lo, const ggml_tensor * xn, ggml_tensor * dst, int hc, float scale, float bias);
bool ggml_cuda_mmb_supported_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gw, const ggml_tensor * uw, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * glu);
void ggml_cuda_mul_mat_id_mmb_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gw, const ggml_tensor * uw, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * glu);
void ggml_cuda_mmb_shadow_prepare(ggml_backend_cuda_context & ctx, const ggml_tensor * w);
void ggml_cuda_mmb_release_all(ggml_backend_cuda_context & ctx);
