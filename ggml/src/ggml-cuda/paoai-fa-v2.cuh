#pragma once
// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// Stage P3-B: PAOAI_FA_V2=1 GQA-6 RDNA3.5 D256 Flash-Attention (Q8_0 & F16 KV).

#include "common.cuh"

#if defined(GGML_USE_HIP)
bool ggml_cuda_paoai_fa_v2_on();
bool ggml_cuda_paoai_fa_v2_supported(int device, const ggml_tensor * dst);
void ggml_cuda_flash_attn_ext_paoai_v2(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
#endif
