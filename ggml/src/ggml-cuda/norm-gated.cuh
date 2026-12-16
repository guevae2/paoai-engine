#pragma once
#include "common.cuh"
struct ggml_cuda_norm_gated_match {
    const ggml_tensor * x;
    const ggml_tensor * w;
    const ggml_tensor * z;
    ggml_tensor * dst;
    float eps;
    int pre = -1;
    bool staged = false;
    uint16_t * dst16 = nullptr;   // optional BF16 copy of dst for the MMB GEMM that reads it next
    bool silu = false;        // PaoAI (Mini-spec JY): the gate is silu(z) (the 27B's GDN gated norm), else sigmoid(z)
    bool dst16_f16 = false;   // PaoAI (Mini-spec JY): dst16 is F1's f16 input copy, not the BF16 one
    bool store_f32 = true;    // PaoAI (Mini-spec JY): false = dst carries the 16-bit-only mark and is never written as F32
    const uint16_t * z16 = nullptr;   // PaoAI (PH1 C4): z read as bf16 from the NPU's C part (silu gate only); null = z as F32
    unsigned * zflag = nullptr;       // PaoAI (PH1 C4): the slot's C flag word; zbit is set in it on a NaN/Inf bf16
    unsigned zbit = 0;
};
int  ggml_cuda_norm_gated_match_at(const ggml_cgraph * cgraph, int i, ggml_cuda_norm_gated_match & m);
void ggml_cuda_op_norm_gated(ggml_backend_cuda_context & ctx, const ggml_cuda_norm_gated_match & m);
int  ggml_cuda_norm_rows_match_at(const ggml_cgraph * cgraph, int i, ggml_cuda_norm_gated_match & m);
