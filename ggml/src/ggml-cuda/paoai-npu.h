// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// E2 parts C + D (spec-e2.md r1 section 3; interface-e2.md r1 sections 3 and 4): the NPU path for the 27B's 7 dense
// kinds, behind PAOAI_NPU=1. Own code. This header has no ggml and no HIP types, so the same core file builds in the
// engine (hipcc) and on the desk (g++ with the E1 D6 CPU shim and a fake NPU).
//
// The engine side is paoai-npu-hook.cuh: one line in ggml_cuda_mul_mat_mmb_rf4 (mmb.cu, right after the f16 copy xh is
// made) and one line at the start of the CUDA backend context teardown (ggml-cuda.cu).
//
// pao_npu_take_core(c): 1 = the call was taken (dst's T rows are written on c->stream, in stream order), 0 = not taken
// (the GPU path runs as today). Not taken = PAOAI_NPU is not exactly "1", or the tensor name matches none of the 7
// kinds (counted as other_rf4). A NAMED kind with any problem never falls back: one "PaoAI NPU: STOP ..." line, then
// _exit(3) (timeout) or _exit(4) (everything else), with no device teardown.
//
// E3 part C (spec-e3.md section C, interface-e3.md section 4): PAOAI_NPU_ASYNC=1 makes a taken call return with its dst
// PENDING (packed and queued for the NPU worker thread, not yet written). Two more engine lines keep the graph correct:
// before every graph node, pao_npu_before_core() with the byte ranges the node (and the fusion window after it) reads
// or writes; it waits for every pending job whose dst overlaps a range and enqueues that job's unpack on the stream.
// After the node loop, pao_npu_drain_core() does the same for every job left. pao_npu_pending() is the cheap first
// test (always 0 in sync mode).
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PaoNpuCall {
    const char *name;    // src0->name, e.g. "blk.3.attn_qkv.weight"
    int type;            // src0->type: 100 or 101 (ggml_cuda_mmb_rf4_supported lets only these in)
    const void *w;       // src0->data: N rows of K ROCmFP4 weights (device memory); the slot key
    int K, M, T;         // K = src0->ne[0]; M = src0->ne[1] (the NPU's N); T = token rows of xh and dst
    const void *xh;      // the f16 activation copy: T rows of K halves (device memory); never src1->data
    float *dst;          // dst->data: T rows of M floats (device memory)
    void *stream;        // ctx.stream() (hipStream_t)
    const void *owner;   // &ctx: the end line prints only from the context whose call initialised the hook
    unsigned long long xgen;   // E4 I5: generation of xh's cache16 entry (mmb.cu); 0 = unknown, the hook never shares
                               // a packed A for it. Same entry + same tile = the same f16 bytes (the GPU path's rule).
    const void *tag;     // PaoAI (PH1 C1): the dst tensor (ggml_tensor *), kept with the job for the defer decision; never read here
    const float *xf32;   // P2-L3: F32 activation input (device memory) when is_f32 != 0; nullptr otherwise
    int is_f32;          // P2-L3: 1 = direct F32 -> E1 pack without convert_f32_f16_cont; 0 = legacy F16 xh path
} PaoNpuCall;

int pao_npu_enabled(void);                     // PAOAI_NPU is exactly "1" (read once)
int pao_npu_unified_mode(void);                // PAOAI_NPU_UNIFIED is exactly "1" (read once; prefill NPU, decode GPU+graphs)
int pao_npu_unified_min_t(void);               // minimum token rows in unified mode (512 for inkling2, else PAO_NPU_UNIFIED_MIN_T)
#define PAO_NPU_UNIFIED_MIN_T 128
int pao_npu_will_take_kind(const char *name);  // P2-L3: 1 if PAOAI_NPU=1 and name matches one of the 7 NPU kinds
int pao_npu_pack_f32_supported(void);          // P2-L3: 1 if PAOAI_P2_PACK_F32=1, NPU on, and async+glue
int pao_npu_take_core(const PaoNpuCall *c);    // see above
void pao_npu_end_core(const void *owner);      // the end line (once, owner context only); no-op otherwise

// E3 part C (async mode only; all three are 0 / no-ops in sync mode)
int pao_npu_pending(void);                                                     // jobs whose unpack is not enqueued
void pao_npu_before_core(const void *const *ptr, const size_t *bytes, int n);  // wait + unpack overlapping jobs
void pao_npu_drain_core(void);                                                 // wait + unpack every job (graph end)
#define PAO_NPU_WIN_DEFAULT 4   // E3 live1: look-ahead when PAOAI_NPU_WIN is unset (longest fused span seen = 4)
int pao_npu_hits_core(const void *const *ptr, const size_t *bytes, int n);    // E3 live1: pending jobs overlapping (no wait)
void pao_npu_span_note(int nodes_to_skip);                                     // E3 live1: longest fused span seen

// PaoAI (PH1, spec-ph1.md r1 section 3): PAOAI_NPU_DEFER=1 lets ONE reader read a pending dst straight from the NPU's
// bf16 C part (widen at load: bits << 16, the same bytes the unpack writes), so that job's unpack kernel is never
// enqueued. Unset or "0" = today's engine (every function below is a no-op / returns 0). Async + glue only.
// Classes: 1 qkv (the transposed concat), 2 z (attn_gate: the silu gated norm), 3 O (ssm_out, attn_out: addnorm16).
// PAOAI_NPU_DEFER_KINDS bit mask: 1 qkv, 2 z, 4 O (default 7). PAOAI_NPU_DEFER_POISON=1: fill a deferred dst with 0xFF.
typedef struct PaoNpuDefer {
    const uint16_t *c16;   // the slot's C part: valid rows of N bf16, row stride N (device memory)
    unsigned *flag;        // device pointer of the slot's C flag word (sticky); readers OR bit into it on a NaN/Inf
    unsigned bit;          // BIT_OUT
    const void *tag;       // the dst tensor the job wrote (ggml_tensor *)
    const void *stream;    // the job's stream (hipStream_t): a reader on any other stream takes today's unpack (PH1R-06)
    int N, valid, cls, site, reader;
} PaoNpuDefer;
int  pao_npu_defer_mode(void);                                   // 0 = off; else the kinds mask (async + glue on only)
int  pao_npu_defer_undecided(const void **tag, int *cls, int *single, int max);   // inflight jobs not yet decided
void pao_npu_defer_decide(const void *tag, int yes, int site, int reader);       // the hook's decision for one job
int  pao_npu_defer_live(const void **d, int *cls, int *site, int *reader, int max);  // live table entries
int  pao_npu_defer_get(const void *d, PaoNpuDefer *e);           // 1 = a live entry whose dst data is exactly d
void pao_npu_defer_done(const void *d);                          // the reader's kernel is enqueued: free the C part
void pao_npu_defer_materialize(const void *d);                   // enqueue today's unpack now, free the C part

#ifdef __cplusplus
}
#endif
