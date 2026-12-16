#pragma once

#include "common.cuh"

bool ggml_cuda_should_use_nvfp4_wmma_moe(
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * ids,
    const ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion,
    int cc);

void ggml_cuda_mul_mat_nvfp4_wmma_moe(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * ids,
    ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion,
    const half * src1_f16_pre = nullptr,
    half * dst_f16_out = nullptr,
    float * dst_reduced_out = nullptr,
    const float * router_w = nullptr);

bool ggml_cuda_should_use_q8_wmma_moe(
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * ids,
    const ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion,
    int cc);

void ggml_cuda_mul_mat_q8_wmma_moe(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * ids,
    ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion,
    const half * src1_f16_pre = nullptr,
    half * dst_f16_out = nullptr,
    float * dst_reduced_out = nullptr,
    const float * router_w = nullptr);

struct paoai_situ_params {
    float s0, b0, s1, b1, s2, b2, s3, b3;
};

void ggml_cuda_mul_mat_wmma_moe_gateup_situ_down(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * gu_src0,
    const ggml_tensor * gu_src1,
    const ggml_tensor * ids,
    ggml_tensor * gu_dst,
    const ggml_cuda_mm_fusion_args_host * gu_fusion,
    bool gu_is_nvfp4,
    const paoai_situ_params & situ_p,
    const ggml_tensor * dn_src0,
    const ggml_tensor * dn_src1_shape,
    ggml_tensor * dn_dst,
    const ggml_cuda_mm_fusion_args_host * dn_fusion,
    bool dn_is_nvfp4,
    half * dn_f16_out = nullptr,
    float * dn_reduced_out = nullptr,
    const float * router_w = nullptr);

int ggml_cuda_q8_dense_wmma_mode();

bool ggml_cuda_q8_dense_wmma_will_handle(
        const ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * dst);

bool ggml_cuda_mul_mat_q8_dense_wmma(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor * dst);
