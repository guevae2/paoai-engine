#pragma once
#include "common.cuh"
bool ggml_cuda_flash_attn_ext_qsa_prefill_supported_dev(int device, const ggml_tensor * dst);
bool ggml_cuda_flash_attn_ext_qsa_prefill_supported(ggml_backend_cuda_context & ctx, const ggml_tensor * dst);
void ggml_cuda_flash_attn_ext_qsa_prefill(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_flash_attn_ext_qsa_prefill_v2_ready(const ggml_tensor * dst);
void ggml_cuda_flash_attn_ext_qsa_prefill_gated(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate, float * out_f32, uint16_t * out_bf16, bool fuse_fwht64 = false);
