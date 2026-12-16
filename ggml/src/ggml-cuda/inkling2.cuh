#pragma once

#include "common.cuh"

// fused op chains of the Inkling 2 graph

// largest conv width and stack depth the fused kernels handle
#define GGML_CUDA_SHORT_CONV_MAX_K   8
#define GGML_CUDA_DEPTH_MIX_MAX_ROWS 16

// the most tokens the fused loop controller handles, larger batches use the matrix multiplications
#define GGML_CUDA_LOOP_CTRL_MAX_TOKENS 8

// situ(g, u) = (s1*tanh(s0*g + b0) + b1)*sigmoid(g)*(s3*tanh(s2*u + b2) + b3), with s and b of the four SCALE nodes
void ggml_cuda_op_situ(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        const float * s, const float * b, ggml_tensor * dst);
void ggml_cuda_op_situ_to_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        const float * s, const float * b, half * dst_f16, const ggml_tensor * dst_shape);

// causal short conv: x = [past; cur^T], y = conv(x, w) (+ input-dependent taps per head), dst = s*(cur + y) + b (+ res)
// the K - 1 columns of x that end at token Ts - 1 - slot are the conv state of slot, for the last kw slots (kw = 1 without rollback)
// each thread does `run` tokens of a sequence in order, run == Ts lets dst be cur
struct ggml_cuda_short_conv_args {
    const float * past;    // [K - 1, C, S], strides in elements
    int64_t       past_s1;
    int64_t       past_s2;
    const float * cur;     // [C, Ts*S], contiguous
    const float * w;       // [K, C], contiguous
    const float * dyn;     // [K*H, Ts*S] taps or nullptr
    int64_t       dyn_s1;
    int           n_heads;
    const float * res;     // [C, Ts*S], contiguous, or nullptr
    float       * dst;     // [C, Ts*S], contiguous
    float       * state;    // [K - 1, slot, C, S], strides in elements
    int64_t       state_slot_s;
    int64_t       state_ch_s;
    int64_t       state_seq_s;
    int           kw;
    int           run;
    int           C;
    int           K;
    int           Ts;
    int           S;
    float         scale;
    float         bias;
};

void ggml_cuda_op_short_conv(ggml_backend_cuda_context & ctx, const ggml_cuda_short_conv_args & args);

// depth mix: states = [stack; rms_norm(cur)], p = softmax(scale*(states . query)), dst = p . states, written as [Q, n, T]
// norm_cur false: cur is already normalized
void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
        bool norm_cur, float eps, const ggml_tensor * query, float scale, ggml_tensor * dst);

// loop controller: gate = w_down . [rms_norm(cur); rms_norm(msg)], dst = cur - tanh(w_forget . gate)*cur + tanh(w_gain . gate)*msg
int ggml_cuda_t218_loop_ctrl_f16_mode();
void ggml_cuda_op_loop_ctrl(ggml_backend_cuda_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg, float eps,
        const ggml_tensor * w_down, const ggml_tensor * w_gain, const ggml_tensor * w_forget, ggml_tensor * gate, ggml_tensor * dst);
bool ggml_cuda_try_op_loop_ctrl_norm(ggml_backend_cuda_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg, float eps,
        const ggml_tensor * w_down, const ggml_tensor * w_gain, const ggml_tensor * w_forget,
        const ggml_tensor * norm_w, float norm_eps, ggml_tensor * dst_norm);

// prefill loop controller fused prenorm ([cur, msg] -> [rms_norm(cur); rms_norm(msg)]) and epilogue
void ggml_cuda_op_loop_ctrl_prenorm(ggml_backend_cuda_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg,
        float eps, ggml_tensor * dst);
void ggml_cuda_op_loop_ctrl_epilogue(ggml_backend_cuda_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg,
        const ggml_tensor * forget, const ggml_tensor * gain, ggml_tensor * dst);

// exact F32 2D matmul for K=16 (src0: [16, M], src1: [16, N] -> dst: [M, N])
void ggml_cuda_mul_mat_k16_f32(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// exact F32 2D matmul for K=16 with zero-padded extra row M_dst = M_src + 1 (fuses PAD(0,1,0,0) into k16 GEMM)
void ggml_cuda_mul_mat_k16_f32_pad1(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// exact F32 inputs -> F16 output 2D matmul for K=16 with zero-padded extra row M_dst = M_src + 1
void ggml_cuda_mul_mat_k16_f16_pad1(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// fused F32xF32->F32 RDNA3.5 WMMA matmul (src0_16: [K, M] BF16/FP16, src1_f32: [K, N] -> dst_f32: [M, N])
void ggml_cuda_mul_mat_f32_wmma_rdna3(ggml_backend_cuda_context & ctx,
        const void * src0_16, const float * src1_f32, float * dst_f32,
        int64_t M, int64_t N, int64_t K, int64_t ld_b, int64_t ld_d, bool use_fp16);

void ggml_cuda_op_loop_ctrl_prenorm_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg,
        float eps, half * dst_f16, int64_t dst_s1);
void ggml_cuda_mul_mat_f32_wmma_f16io_rdna3(ggml_backend_cuda_context & ctx,
        const void * src0_16, const half * src1_f16, half * dst_f16,
        int64_t M, int64_t N, int64_t K, int64_t ld_b, int64_t ld_d);
void ggml_cuda_op_loop_ctrl_epilogue_f16gate(ggml_backend_cuda_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg,
        const half * forget_f16, const half * gain_f16, ggml_tensor * dst);
const void * ggml_cuda_t218_get_f16_weight(ggml_backend_cuda_context & ctx, const ggml_tensor * src0);
