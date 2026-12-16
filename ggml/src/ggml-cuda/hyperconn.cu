#include "hyperconn.cuh"
#include "mmb.cuh"
#include "mmvf.cuh"
#include "mmq.cuh"
#include "ggml-backend-impl.h"

// Explicitly rounded mul/add: keeps the fused kernels from being contracted into FMAs so that
// the results match the separate MUL and ADD kernels of the unfused graph bit for bit.
#if defined(__HIP_PLATFORM_AMD__)
static __device__ __forceinline__ float hc_mul_rn(const float a, const float b) {
    float result;
    asm("v_mul_f32_e32 %0, %1, %2" : "=v"(result) : "v"(a), "v"(b));
    return result;
}

static __device__ __forceinline__ float hc_add_rn(const float a, const float b) {
    float result;
    asm("v_add_f32_e32 %0, %1, %2" : "=v"(result) : "v"(a), "v"(b));
    return result;
}
#else
static __device__ __forceinline__ float hc_mul_rn(const float a, const float b) {
    return __fmul_rn(a, b);
}

static __device__ __forceinline__ float hc_add_rn(const float a, const float b) {
    return __fadd_rn(a, b);
}
#endif

// same expression as op_sigmoid in unary.cu
static __device__ __forceinline__ float hc_sigmoid(const float x) {
    return 1.0f / (1.0f + expf(-x));
}

// mixed[e,t] = scale * ( ((xn*sig)[0] + (xn*sig)[1]) + ... ) + bias, streams summed in order 0..hc-1
static __global__ void hc_mix_reduce_f32(
        const float * __restrict__ xn, const float * __restrict__ gate, float * __restrict__ dst,
        const int64_t n_embd, const int64_t n_tokens, const int hc, const float scale, const float bias) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= n_embd * n_tokens) {
        return;
    }

    const int64_t t = index / n_embd;
    const int64_t e = index - t * n_embd;
    const int64_t hc_dim = n_embd * hc;
    const int64_t base = t * hc_dim + e;

    float acc = hc_mul_rn(xn[base], hc_sigmoid(gate[base]));
    for (int c = 1; c < hc; ++c) {
        const int64_t i = base + int64_t(c) * n_embd;
        acc = hc_add_rn(acc, hc_mul_rn(xn[i], hc_sigmoid(gate[i])));
    }

    // identical expression to scale_f32 in scale.cu
    dst[index] = scale * acc + bias;
}

// out[e,c,t] = residual[e,c,t] + block_out[e,t] * ( s2 * sigmoid(s1 * inject[c,t] + b1) + b2 )
static __global__ void hc_combine_f32(
        const float * __restrict__ residual, const float * __restrict__ block_out, const float * __restrict__ inject,
        float * __restrict__ dst, const int64_t n_embd, const int hc, const int64_t n_tokens,
        const float s1, const float b1, const float s2, const float b2) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t hc_dim = n_embd * hc;
    if (index >= hc_dim * n_tokens) {
        return;
    }

    const int64_t t   = index / hc_dim;
    const int64_t rem = index - t * hc_dim;
    const int64_t c   = rem / n_embd;
    const int64_t e   = rem - c * n_embd;

    // identical expressions to scale_f32 (scale.cu) and op_sigmoid (unary.cu)
    const float x1 = s1 * inject[t * hc + c] + b1;
    const float x2 = hc_sigmoid(x1);
    const float w  = s2 * x2 + b2;

    const float m = hc_mul_rn(block_out[t * n_embd + e], w);
    dst[index] = hc_add_rn(residual[index], m);
}


static __global__ void hc_mix_reduce_f32_hc4_parallel(
        const float * __restrict__ xn, const float * __restrict__ gate, float * __restrict__ dst,
        const int64_t n_embd, const int64_t n_tokens, const float scale, const float bias) {
    const int lane = threadIdx.x % 32;
    const int stream = threadIdx.x / 32;
    const int64_t index = int64_t(blockIdx.x) * 32 + lane;
    const int64_t count = n_embd * n_tokens;
    __shared__ float products[4][32];
    float value = 0.0f;
    if (index < count) {
        const int64_t token = index / n_embd;
        const int64_t embd = index - token * n_embd;
        const int64_t offset = token * (4 * n_embd) + stream * n_embd + embd;
        value = hc_mul_rn(xn[offset], hc_sigmoid(gate[offset]));
    }
    products[stream][lane] = value;
    __syncthreads();
    if (stream == 0 && index < count) {
        float sum = products[0][lane];
        sum = hc_add_rn(sum, products[1][lane]);
        sum = hc_add_rn(sum, products[2][lane]);
        sum = hc_add_rn(sum, products[3][lane]);
        dst[index] = scale * sum + bias;
    }
}

__device__ __forceinline__ float hc_bf2f32(const uint16_t h) { return __uint_as_float(((uint32_t) h) << 16); }
__device__ __forceinline__ uint16_t hc_f2bf32(const float f) { uint32_t u = __float_as_uint(f); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }

// same reduction as hc_mix_reduce_f32, reading BF16 copies of xn and gate (16-bit HC intermediates)
static __global__ void hc_mix_reduce_bf16(
        const uint16_t * __restrict__ xn, const uint16_t * __restrict__ gate, float * __restrict__ dst,
        const int64_t n_embd, const int64_t n_tokens, const int hc, const float scale, const float bias) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= n_embd * n_tokens) return;
    const int64_t t = index / n_embd, e = index - t * n_embd, base = t * (int64_t) n_embd * hc + e;
    float acc = hc_mul_rn(hc_bf2f32(xn[base]), hc_sigmoid(hc_bf2f32(gate[base])));
    for (int c = 1; c < hc; ++c) { const int64_t i = base + int64_t(c) * n_embd; acc = hc_add_rn(acc, hc_mul_rn(hc_bf2f32(xn[i]), hc_sigmoid(hc_bf2f32(gate[i])))); }
    dst[index] = scale * acc + bias;
}

static bool hc_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b0 = (const char *) b->data;
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}


// PaoAI Phase P10: zero-cost FP barrier preventing LLVM from contracting producer mul into warp_reduce_sum (bit-exact with quantize_q8_1)
static __device__ __forceinline__ float pao_p10_fp_barrier(float v) {
#if defined(__HIP_PLATFORM_AMD__)
    asm volatile("" : "+v"(v));
#endif
    return v;
}

// PaoAI Phase P10 (TG-1 Bit 1): hc_mix_reduce_f32_hc4_parallel + bit-exact warp Q8_1 dual-write
static __global__ void __launch_bounds__(128, 4) pao_p17_hc_mix_reduce_f32_hc4_q8_mmq_kernel(
        const float * __restrict__ xn, const float * __restrict__ gate,
        float * __restrict__ dst, block_q8_1 * __restrict__ out_q8, block_q8_1_mmq * __restrict__ out_mmq,
        const int n_embd, const int n_tokens, const float scale, const float bias) {
    const int lane   = threadIdx.x & 31;
    const int stream = threadIdx.x >> 5;
    const int q32    = blockIdx.x;
    const int tok    = blockIdx.y;
    const int embd   = (q32 << 5) + lane;
    const int64_t offset = (int64_t) tok * (4 * n_embd) + (int64_t) stream * n_embd + embd;
    __shared__ float products[4][32];
    products[stream][lane] = hc_mul_rn(xn[offset], hc_sigmoid(gate[offset]));
    __syncthreads();
    if (stream == 0) {
        float sum = products[0][lane];
        sum = hc_add_rn(sum, products[1][lane]);
        sum = hc_add_rn(sum, products[2][lane]);
        sum = hc_add_rn(sum, products[3][lane]);
        const float val = scale * sum + bias;
        dst[(int64_t) tok * n_embd + embd] = val;

        const float vq   = pao_p10_fp_barrier(val);
        const float amax = warp_reduce_max<QK8_1>(fabsf(vq));
        if (out_q8 != nullptr) {
            const float wsum  = warp_reduce_sum<QK8_1>(vq);
            const float  d    = amax / 127.0f;
            const uint32_t q0 = (uint8_t) (amax == 0.0f ? 0 : (int8_t) roundf(vq / d));
            const uint32_t q1 = __shfl_down_sync(0xFFFFFFFFFFFFFFFFULL, q0, 1, 32);
            const uint32_t q2 = __shfl_down_sync(0xFFFFFFFFFFFFFFFFULL, q0, 2, 32);
            const uint32_t q3 = __shfl_down_sync(0xFFFFFFFFFFFFFFFFULL, q0, 3, 32);
            const int64_t qb  = (int64_t) tok * (int64_t) gridDim.x + q32;
            if ((lane & 3) == 0) {
                ((uint32_t *) out_q8[qb].qs)[lane >> 2] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            }
            if (lane == 0) {
                out_q8[qb].ds = make_half2(d, wsum);
            }
        }
        if (out_mmq != nullptr) {
            const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
            const uint32_t m0 = (uint8_t) (amax == 0.0f ? 0 : (int8_t) roundf(vq * d_inv));
            const uint32_t m1 = __shfl_down_sync(0xFFFFFFFFFFFFFFFFULL, m0, 1, 32);
            const uint32_t m2 = __shfl_down_sync(0xFFFFFFFFFFFFFFFFULL, m0, 2, 32);
            const uint32_t m3 = __shfl_down_sync(0xFFFFFFFFFFFFFFFFULL, m0, 3, 32);
            const float d_m   = amax == 0.0f ? 0.0f : 1.0f / d_inv;
            const int kb      = q32 >> 2;
            const int sub     = q32 & 3;
            const int64_t ib  = (int64_t) kb * n_tokens + tok;
            if ((lane & 3) == 0) {
                ((uint32_t *) out_mmq[ib].qs)[(sub << 3) + (lane >> 2)] = m0 | (m1 << 8) | (m2 << 16) | (m3 << 24);
            }
            if (lane == 0) {
                out_mmq[ib].d4[sub] = d_m;
            }
        }
    }
}

static __global__ void __launch_bounds__(128, 4) pao_p10_hc_mix_reduce_f32_hc4_q8_kernel(
        const float * __restrict__ xn, const float * __restrict__ gate,
        float * __restrict__ dst, block_q8_1 * __restrict__ out_q8,
        const int64_t n_embd, const int64_t n_tokens, const float scale, const float bias) {
    const int lane   = threadIdx.x & 31;
    const int stream = threadIdx.x >> 5;
    const int64_t index = int64_t(blockIdx.x) * 32 + lane;
    const int64_t count = n_embd * n_tokens;
    __shared__ float products[4][32];
    float value = 0.0f;
    if (index < count) {
        const int64_t token  = index / n_embd;
        const int64_t embd   = index - token * n_embd;
        const int64_t offset = token * (4 * n_embd) + stream * n_embd + embd;
        value = hc_mul_rn(xn[offset], hc_sigmoid(gate[offset]));
    }
    products[stream][lane] = value;
    __syncthreads();
    if (stream == 0) {
        float val = 0.0f;
        if (index < count) {
            float sum = products[0][lane];
            sum = hc_add_rn(sum, products[1][lane]);
            sum = hc_add_rn(sum, products[2][lane]);
            sum = hc_add_rn(sum, products[3][lane]);
            val = scale * sum + bias;
            dst[index] = val;
        }
        const float vq = pao_p10_fp_barrier(val);
        float amax = warp_reduce_max<QK8_1>(fabsf(vq));
        float wsum = warp_reduce_sum<QK8_1>(vq);
        const float  d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(vq / d);
        out_q8[blockIdx.x].qs[lane] = q;
        if (lane == 0) {
            out_q8[blockIdx.x].ds = make_half2(d, wsum);
        }
    }
}

void ggml_cuda_op_hc_mix_reduce(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_mix_args & args) {
    const ggml_tensor * xn   = args.xn;
    const ggml_tensor * gate = args.gate;
    ggml_tensor *       dst  = args.dst;

    GGML_ASSERT(xn->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(xn) && ggml_is_contiguous(gate) && ggml_is_contiguous(dst));
    GGML_ASSERT(args.hc > 0);

    const int64_t n_embd   = dst->ne[0];
    const int64_t n_tokens = ggml_nrows(dst);
    GGML_ASSERT(xn->ne[0] == n_embd * args.hc && ggml_nrows(xn) == n_tokens);
    GGML_ASSERT(ggml_are_same_shape(xn, gate));

    // The graph allocator may reuse the buffer of the (elided) sigmoid/mul intermediates, which can
    // coincide with the gate matmul output. Every thread reads hc strided elements, so an aliased
    // output has to be staged -- unless (single token) the output lands on a whole stream of the
    // aliased input: element e of the output then overwrites element e of that stream, which only
    // the same thread reads (after it has finished reading).
    auto stream_aligned_alias = [&](const ggml_tensor * in) {
        if (!hc_ranges_overlap(dst, in)) {
            return true;
        }
        if (n_tokens != 1) {
            return false;
        }
        const ptrdiff_t off = (const char *) dst->data - (const char *) in->data;
        return off >= 0 && off % (n_embd * (ptrdiff_t) sizeof(float)) == 0 &&
            off + (ptrdiff_t) ggml_nbytes(dst) <= (ptrdiff_t) ggml_nbytes(in);
    };
    const bool stage = !stream_aligned_alias(xn) || !stream_aligned_alias(gate);

    ggml_cuda_pool_alloc<float> staged(ctx.pool());
    float * out = stage ? staged.alloc(n_embd * n_tokens) : (float *) dst->data;

    const int64_t n_items = n_embd * n_tokens;
    const uint16_t * xn16 = ggml_cuda_mmb_cache_lookup(ctx, xn);
    const uint16_t * g16  = ggml_cuda_mmb_cache_lookup(ctx, gate);
    if (xn16 && g16) {
        const int threads = 256; const int blocks = (int) ((n_items + threads - 1) / threads);
        const ggml_cuda_kernel_launch_params launch_params(blocks, threads, 0, ctx.stream());
        ggml_cuda_kernel_launch(hc_mix_reduce_bf16, launch_params, xn16, g16, out, n_embd, n_tokens, args.hc, args.scale, args.bias);
    } else if (args.hc == 4 && n_tokens <= 32) {
        const int blocks = (int) ((n_items + 31) / 32);
        block_q8_1 * out_q8 = nullptr;
        block_q8_1_mmq * out_mmq = nullptr;
        const bool p17_mmq_on = (ggml_cuda_pao_p17_bug3_mask() & 4) != 0;
        if ((ggml_cuda_pao_p10_tg_fuse_mask() & 1) != 0 && !stage && n_tokens >= 2 &&
                n_tokens <= (p17_mmq_on ? 16 : 8) &&
                (n_embd % MATRIX_ROW_PADDING) == 0 && args.born_after > 0 && ctx.l4.q_on) {
            out_q8 = (block_q8_1 *) paoai_l4_q_offer(ctx, dst, n_embd, n_tokens, n_embd, args.born_after);
            if (p17_mmq_on && n_tokens >= 9 && (n_embd % QK8_1_MMQ) == 0) {
                out_mmq = (block_q8_1_mmq *) paoai_l4_mmq_offer(ctx, dst, n_embd, n_tokens, n_embd, 0 /*MMQ_Q8_1_DS_LAYOUT_D4*/, args.born_after);
            }
        }
        if (out_mmq != nullptr) {
            const dim3 grid2d((unsigned) (n_embd >> 5), (unsigned) n_tokens, 1);
            const ggml_cuda_kernel_launch_params launch_params(grid2d, 128, 0, ctx.stream());
            ggml_cuda_kernel_launch(pao_p17_hc_mix_reduce_f32_hc4_q8_mmq_kernel, launch_params,
                (const float *) xn->data, (const float *) gate->data, out, out_q8, out_mmq, (int) n_embd, (int) n_tokens, args.scale, args.bias);
        } else if (out_q8 != nullptr) {
            const ggml_cuda_kernel_launch_params launch_params(blocks, 128, 0, ctx.stream());
            ggml_cuda_kernel_launch(pao_p10_hc_mix_reduce_f32_hc4_q8_kernel, launch_params,
                (const float *) xn->data, (const float *) gate->data, out, out_q8, n_embd, n_tokens, args.scale, args.bias);
        } else {
            // one wave per stream, the same in-order sum: bit-identical to the serial kernel with more blocks in flight for decode
            const ggml_cuda_kernel_launch_params launch_params(blocks, 128, 0, ctx.stream());
            ggml_cuda_kernel_launch(hc_mix_reduce_f32_hc4_parallel, launch_params,
                (const float *) xn->data, (const float *) gate->data, out, n_embd, n_tokens, args.scale, args.bias);
        }
    } else {
        const int threads = 256;
        const int blocks = (int) ((n_items + threads - 1) / threads);
        const ggml_cuda_kernel_launch_params launch_params(blocks, threads, 0, ctx.stream());
        ggml_cuda_kernel_launch(hc_mix_reduce_f32, launch_params,
            (const float *) xn->data, (const float *) gate->data, out, n_embd, n_tokens, args.hc, args.scale, args.bias);
    }

    if (stage) {
        CUDA_CHECK(cudaMemcpyAsync(dst->data, out, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, ctx.stream()));
    }
}

void ggml_cuda_op_hc_combine(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_combine_args & args) {
    const ggml_tensor * residual  = args.residual;
    const ggml_tensor * block_out = args.block_out;
    const ggml_tensor * inject    = args.inject;
    ggml_tensor *       dst       = args.dst;

    GGML_ASSERT(residual->type == GGML_TYPE_F32 && block_out->type == GGML_TYPE_F32 &&
                inject->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(residual) && ggml_is_contiguous(block_out) &&
                ggml_is_contiguous(inject) && ggml_is_contiguous(dst));

    const int64_t n_embd   = dst->ne[0];
    const int64_t hc       = dst->ne[1];
    const int64_t n_tokens = dst->ne[2] * dst->ne[3];
    GGML_ASSERT(ggml_are_same_shape(residual, dst));
    GGML_ASSERT(ggml_nelements(block_out) == n_embd * n_tokens);
    GGML_ASSERT(ggml_nelements(inject) == hc * n_tokens);

    // residual may be the in-place source of the add (same address, same layout): each thread then
    // reads and writes its own element only. Any other overlap needs staging.
    const bool residual_inplace = residual->data == dst->data && ggml_are_same_layout(residual, dst);
    const bool stage = (!residual_inplace && hc_ranges_overlap(dst, residual)) ||
                       hc_ranges_overlap(dst, block_out) || hc_ranges_overlap(dst, inject);

    ggml_cuda_pool_alloc<float> staged(ctx.pool());
    float * out = stage ? staged.alloc(ggml_nelements(dst)) : (float *) dst->data;

    const int64_t n_items = ggml_nelements(dst);
    const int     threads = 256;
    const int     blocks  = (int) ((n_items + threads - 1) / threads);
    const ggml_cuda_kernel_launch_params launch_params(blocks, threads, 0, ctx.stream());
    ggml_cuda_kernel_launch(hc_combine_f32, launch_params,
        (const float *) residual->data, (const float *) block_out->data, (const float *) inject->data, out,
        n_embd, (int) hc, n_tokens, args.s1, args.b1, args.s2, args.b2);

    if (stage) {
        CUDA_CHECK(cudaMemcpyAsync(dst->data, out, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, ctx.stream()));
    }
}

// ---------------------------------------------------------------------------------------------------------
// combine + grouped rms norm, one token: block per stream, 1024 threads (the rms_norm_f32<1024> layout)
//   w        = s2 * sigmoid(s1 * inject[c] + b1) + b2
//   res[e,c] = residual[e,c] + block_out[e] * w
//   xn[e,c]  = rms_norm(res[:,c]) * gamma[e,c]

#define HC_CN_BLOCK   1024
#define HC_CN_MAX_EMB 3072

static __global__ void __launch_bounds__(HC_CN_BLOCK, 1) hc_combine_norm_f32(
        const float * __restrict__ inject, const float * __restrict__ residual,
        const float * __restrict__ block_out, const float * __restrict__ gamma,
        float * __restrict__ out_res, float * __restrict__ out_xn,
        const int n_embd, const float s1, const float b1, const float s2, const float b2, const float eps) {
    __shared__ float s_sum[32];

    const int c   = blockIdx.x;   // stream
    const int t   = blockIdx.y;   // token
    const int hc  = gridDim.x;
    const int tid = threadIdx.x;

    // identical expressions to scale_f32 / op_sigmoid / scale_f32
    const float x1 = s1 * inject[(int64_t) t * hc + c] + b1;
    const float x2 = hc_sigmoid(x1);
    const float w  = s2 * x2 + b2;

    const int64_t row = (int64_t) t * hc + c;
    const float * res = residual + row * n_embd;
    float *       dst = out_res  + row * n_embd;
    block_out += (int64_t) t * n_embd;
    float xs[3];
    float tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int col = tid + k * HC_CN_BLOCK;
        xs[k] = 0.0f;
        if (col < n_embd) {
            const float m  = hc_mul_rn(block_out[col], w);
            const float xi = hc_add_rn(res[col], m);
            dst[col] = xi;
            xs[k]    = xi;
            tmp += xi * xi;
        }
    }

    tmp = block_reduce<block_reduce_method::SUM, HC_CN_BLOCK>(tmp, s_sum);

    const float mean  = tmp / n_embd;
    const float scale = rsqrtf(mean + eps);

    const float * g  = gamma  + (int64_t) c * n_embd;
    float *       xn = out_xn + row * n_embd;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int col = tid + k * HC_CN_BLOCK;
        if (col < n_embd) {
            xn[col] = scale * xs[k] * g[col];
        }
    }
}

// Read all residual, block and injection values before writing aliased outputs.
// Gamma must remain disjoint from both outputs.
#define HC_CN_SINGLE_MAX_HC 4

static __global__ void __launch_bounds__(HC_CN_BLOCK, 1) hc_combine_norm_single_f32(
        const float * inject, const float * residual, const float * block_out, const float * __restrict__ gamma,
        float * out_res, float * out_xn,
        const int n_embd, const int hc, const float s1, const float b1, const float s2, const float b2, const float eps) {
    __shared__ float s_sum[HC_CN_SINGLE_MAX_HC][32];

    const int t       = blockIdx.x;   // token
    const int tid     = threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;

    // 1. every input element of the token into registers
    float w[HC_CN_SINGLE_MAX_HC];
#pragma unroll
    for (int c = 0; c < HC_CN_SINGLE_MAX_HC; ++c) {
        w[c] = 0.0f;
        if (c < hc) {
            // identical expressions to scale_f32 / op_sigmoid / scale_f32
            const float x1 = s1 * inject[(int64_t) t * hc + c] + b1;
            const float x2 = hc_sigmoid(x1);
            w[c] = s2 * x2 + b2;
        }
    }

    block_out += (int64_t) t * n_embd;
    float xs[HC_CN_SINGLE_MAX_HC][3];
    float tmp[HC_CN_SINGLE_MAX_HC];
#pragma unroll
    for (int c = 0; c < HC_CN_SINGLE_MAX_HC; ++c) {
        tmp[c] = 0.0f;
    }
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int col = tid + k * HC_CN_BLOCK;
        const float bo = col < n_embd ? block_out[col] : 0.0f;
#pragma unroll
        for (int c = 0; c < HC_CN_SINGLE_MAX_HC; ++c) {
            xs[c][k] = 0.0f;
            if (c < hc && col < n_embd) {
                const float m  = hc_mul_rn(bo, w[c]);
                const float xi = hc_add_rn(residual[((int64_t) t * hc + c) * n_embd + col], m);
                xs[c][k] = xi;
                tmp[c] += xi * xi;
            }
        }
    }
    __syncthreads(); // all loads of the block have completed before the first store

    // 2. per-stream block sums, same reduction tree as block_reduce<SUM, 1024> for each stream
#pragma unroll
    for (int c = 0; c < HC_CN_SINGLE_MAX_HC; ++c) {
        tmp[c] = warp_reduce_sum(tmp[c]);
    }
    if (lane_id == 0) {
#pragma unroll
        for (int c = 0; c < HC_CN_SINGLE_MAX_HC; ++c) {
            s_sum[c][warp_id] = tmp[c];
        }
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < HC_CN_SINGLE_MAX_HC; ++c) {
        tmp[c] = lane_id < HC_CN_BLOCK / WARP_SIZE ? s_sum[c][lane_id] : 0.0f;
        tmp[c] = warp_reduce_sum(tmp[c]);
    }

    // Finish residual writes before an overlapping normalized output replaces them.
#pragma unroll
    for (int c = 0; c < HC_CN_SINGLE_MAX_HC; ++c) {
        if (c < hc) {
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int col = tid + k * HC_CN_BLOCK;
                if (col < n_embd) {
                    out_res[((int64_t) t * hc + c) * n_embd + col] = xs[c][k];
                }
            }
        }
    }
    __syncthreads();

#pragma unroll
    for (int c = 0; c < HC_CN_SINGLE_MAX_HC; ++c) {
        if (c < hc) {
            const float mean  = tmp[c] / n_embd;
            const float scale = rsqrtf(mean + eps);
            const int64_t row = (int64_t) t * hc + c;
            float *       xn  = out_xn  + row * n_embd;
            const float * g   = gamma   + (int64_t) c * n_embd;
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int col = tid + k * HC_CN_BLOCK;
                if (col < n_embd) {
                    xn[col]  = scale * xs[c][k] * g[col];
                }
            }
        }
    }
}

#define HC_CN_BLOCK2 256
#define HC_INJ_HC    4   // streams (and inject outputs) the fused combine + inject kernel handles
__device__ __forceinline__ float hc_lo(const uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float hc_hi(const uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ uint32_t hc_pack2(const float a, const float b) {
    return (uint32_t) hc_f2bf32(a) | ((uint32_t) hc_f2bf32(b) << 16);
}

// One (token, stream) row of the combine + norm; with INJECT it also accumulates the row's share of the next mix's inject projection.
template <bool INJECT>
static __device__ __forceinline__ void hc_combine_norm_row_b256(
        const int c, const int t, const int hc, float * s_sum,
        const float * inject, const float * residual,
        const float * block_out, const float * gamma,
        float * out_res, float * out_xn, uint16_t * out_xn_bf16, const bool store_xn_f32,
        const uint16_t * res_in_bf16, uint16_t * res_out_bf16, const uint16_t * blk_in_bf16,
        const int n_embd, const float s1, const float b1, const float s2, const float b2, const float eps,
        const float * w_inj, float * inj) {
    const int tid = threadIdx.x;
    const float x1 = s1 * inject[(int64_t) t * hc + c] + b1;
    const float x2 = hc_sigmoid(x1);
    const float w  = s2 * x2 + b2;
    const int64_t row = (int64_t) t * hc + c;
    const float *    res   = residual + row * n_embd;
    const uint16_t * res16 = res_in_bf16  ? res_in_bf16  + row * n_embd : nullptr;
    float *          dst   = out_res      + row * n_embd;
    uint16_t *       dst16 = res_out_bf16 ? res_out_bf16 + row * n_embd : nullptr;
    const float *    blk   = block_out + (int64_t) t * n_embd;
    const uint16_t * blk16 = blk_in_bf16 ? blk_in_bf16 + (int64_t) t * n_embd : nullptr;
    constexpr int KP = (HC_CN_MAX_EMB / 2 + HC_CN_BLOCK2 - 1) / HC_CN_BLOCK2;
    float xs[2 * KP];
    float tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < KP; ++k) {
        const int col = (tid + k * HC_CN_BLOCK2) * 2;
        xs[2 * k] = 0.0f; xs[2 * k + 1] = 0.0f;
        if (col + 1 < n_embd) {
            float r0, r1, m0, m1;
            if (res16) { const uint32_t u = *(const uint32_t *)(res16 + col); r0 = hc_lo(u); r1 = hc_hi(u); }
            else       { const float2   v = *(const float2 *)(res + col);     r0 = v.x;      r1 = v.y; }
            if (blk16) { const uint32_t u = *(const uint32_t *)(blk16 + col); m0 = hc_lo(u); m1 = hc_hi(u); }
            else       { const float2   v = *(const float2 *)(blk + col);     m0 = v.x;      m1 = v.y; }
            const float a0 = hc_add_rn(r0, hc_mul_rn(m0, w));
            const float a1 = hc_add_rn(r1, hc_mul_rn(m1, w));
            if (dst16) *(uint32_t *)(dst16 + col) = hc_pack2(a0, a1);
            else       *(float2 *)(dst + col)     = make_float2(a0, a1);
            xs[2 * k] = a0; xs[2 * k + 1] = a1;
            tmp += a0 * a0 + a1 * a1;
        } else if (col < n_embd) {
            const float r0 = res16 ? hc_bf2f32(res16[col]) : res[col];
            const float m0 = blk16 ? hc_bf2f32(blk16[col]) : blk[col];
            const float a0 = hc_add_rn(r0, hc_mul_rn(m0, w));
            if (dst16) dst16[col] = hc_f2bf32(a0); else dst[col] = a0;
            xs[2 * k] = a0;
            tmp += a0 * a0;
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, HC_CN_BLOCK2>(tmp, s_sum);
    const float mean  = tmp / n_embd;
    const float scale = rsqrtf(mean + eps);
    const float * g  = gamma  + (int64_t) c * n_embd;
    float *       xn = out_xn + row * n_embd;
    uint16_t *    xh = out_xn_bf16 ? out_xn_bf16 + row * n_embd : nullptr;
#pragma unroll
    for (int k = 0; k < KP; ++k) {
        const int col = (tid + k * HC_CN_BLOCK2) * 2;
        if (col + 1 < n_embd) {
            const float2 gv = *(const float2 *)(g + col);
            const float v0 = scale * xs[2 * k] * gv.x, v1 = scale * xs[2 * k + 1] * gv.y;
            if (store_xn_f32) *(float2 *)(xn + col) = make_float2(v0, v1);
            if (xh) *(uint32_t *)(xh + col) = hc_pack2(v0, v1);
            if constexpr (INJECT) {
#pragma unroll
                for (int r = 0; r < HC_INJ_HC; ++r) {
                    const float2 wv = *(const float2 *)(w_inj + (int64_t) r * hc * n_embd + (int64_t) c * n_embd + col);
                    inj[r] += wv.x * v0 + wv.y * v1;
                }
            }
        } else if (col < n_embd) {
            const float v0 = scale * xs[2 * k] * g[col];
            if (store_xn_f32) xn[col] = v0;
            if (xh) xh[col] = hc_f2bf32(v0);
            if constexpr (INJECT) {
#pragma unroll
                for (int r = 0; r < HC_INJ_HC; ++r) {
                    inj[r] += w_inj[(int64_t) r * hc * n_embd + (int64_t) c * n_embd + col] * v0;
                }
            }
        }
    }
}

static __global__ void __launch_bounds__(HC_CN_BLOCK2, 4) hc_combine_norm_f32_b256(
        const float * inject, const float * residual,
        const float * block_out, const float * gamma,
        float * out_res, float * out_xn, uint16_t * out_xn_bf16, const bool store_xn_f32,
        const uint16_t * res_in_bf16, uint16_t * res_out_bf16, const uint16_t * blk_in_bf16,
        const int n_embd, const float s1, const float b1, const float s2, const float b2, const float eps) {
    __shared__ float s_sum[32];
    hc_combine_norm_row_b256<false>(blockIdx.x, blockIdx.y, gridDim.x, s_sum, inject, residual, block_out, gamma,
        out_res, out_xn, out_xn_bf16, store_xn_f32, res_in_bf16, res_out_bf16, blk_in_bf16,
        n_embd, s1, b1, s2, b2, eps, nullptr, nullptr);
}

// One block per token over all HC_INJ_HC streams: the rows of hc_combine_norm_f32_b256 plus the next mix's inject projection.
static __global__ void __launch_bounds__(HC_CN_BLOCK2, 2) hc_combine_norm_inject_f32_b256(
        const float * inject, const float * residual,
        const float * block_out, const float * gamma,
        float * out_res, float * out_xn, uint16_t * out_xn_bf16, const bool store_xn_f32,
        const uint16_t * res_in_bf16, uint16_t * res_out_bf16, const uint16_t * blk_in_bf16,
        const int n_embd, const float s1, const float b1, const float s2, const float b2, const float eps,
        const float * w_inj, float * out_inj) {
    __shared__ float s_sum[HC_INJ_HC][32];
    __shared__ float s_inj[HC_INJ_HC][HC_CN_BLOCK2 / WARP_SIZE];
    const int t = blockIdx.x;
    float inj[HC_INJ_HC] = {};
#pragma unroll
    for (int c = 0; c < HC_INJ_HC; ++c) {
        hc_combine_norm_row_b256<true>(c, t, HC_INJ_HC, s_sum[c], inject, residual, block_out, gamma,
            out_res, out_xn, out_xn_bf16, store_xn_f32, res_in_bf16, res_out_bf16, blk_in_bf16,
            n_embd, s1, b1, s2, b2, eps, w_inj, inj);
    }
    const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
#pragma unroll
    for (int r = 0; r < HC_INJ_HC; ++r) {
        const float v = warp_reduce_sum(inj[r]);
        if (lane == 0) {
            s_inj[r][warp] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x < HC_INJ_HC) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < HC_CN_BLOCK2 / WARP_SIZE; ++w) {
            sum += s_inj[threadIdx.x][w];
        }
        out_inj[(int64_t) t * HC_INJ_HC + threadIdx.x] = sum;
    }
}


// ============================================================================
// PaoAI Phase P4 (Qwen4-35B-A3B v2): pao_p4_hc_combine_norm_2048_hc4
//   - 1 block per token (dim3(T)), 256 threads x 8 elems = 2048 exact (0 loops!)
//   - Reads block_out[t] ONCE (not 4x!), templated BF16/F32 (0 runtime branches)
//   - 128-bit uint4/float4 loads & stores + standard __syncthreads() across all 4 streams
// ============================================================================
template <bool RES_IN16, bool RES_OUT16, bool BLK_IN16, bool XN_F32>
static __global__ void __launch_bounds__(256, 2)
pao_p4_hc_combine_norm_2048_hc4(
        const float * __restrict__ inject,
        const void  * __restrict__ residual_v,
        const void  * __restrict__ block_out_v,
        const float * __restrict__ gamma,
        void        * __restrict__ out_res_v,
        float       * __restrict__ out_xn_f32,
        uint16_t    * __restrict__ out_xn_bf16,
        const float s1, const float b1, const float s2, const float b2, const float eps) {
    constexpr int E = 2048, HC = 4;
    __shared__ float s_sum[HC][8];
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col  = tid * 8;

    const float4 inj4 = *(const float4 *)(inject + (int64_t)t * HC);
    const float w0 = s2 * hc_sigmoid(s1 * inj4.x + b1) + b2;
    const float w1 = s2 * hc_sigmoid(s1 * inj4.y + b1) + b2;
    const float w2 = s2 * hc_sigmoid(s1 * inj4.z + b1) + b2;
    const float w3 = s2 * hc_sigmoid(s1 * inj4.w + b1) + b2;

    float b[8];
    if constexpr (BLK_IN16) {
        const uint4 bu = *(const uint4 *)((const uint16_t *)block_out_v + (int64_t)t * E + col);
        b[0] = hc_lo(bu.x); b[1] = hc_hi(bu.x); b[2] = hc_lo(bu.y); b[3] = hc_hi(bu.y);
        b[4] = hc_lo(bu.z); b[5] = hc_hi(bu.z); b[6] = hc_lo(bu.w); b[7] = hc_hi(bu.w);
    } else {
        const float * bp = (const float *)block_out_v + (int64_t)t * E + col;
        const float4 b0 = *(const float4 *)(bp);
        const float4 b1_ = *(const float4 *)(bp + 4);
        b[0] = b0.x; b[1] = b0.y; b[2] = b0.z; b[3] = b0.w;
        b[4] = b1_.x; b[5] = b1_.y; b[6] = b1_.z; b[7] = b1_.w;
    }

    const int64_t row0 = (int64_t)t * HC;
    uint4 r16_0, r16_1, r16_2, r16_3;
    float4 rf0a, rf0b, rf1a, rf1b, rf2a, rf2b, rf3a, rf3b;
    if constexpr (RES_IN16) {
        const uint16_t * rp = (const uint16_t *)residual_v + row0 * E + col;
        r16_0 = *(const uint4 *)(rp + 0 * E);
        r16_1 = *(const uint4 *)(rp + 1 * E);
        r16_2 = *(const uint4 *)(rp + 2 * E);
        r16_3 = *(const uint4 *)(rp + 3 * E);
    } else {
        const float * rp = (const float *)residual_v + row0 * E + col;
        rf0a = *(const float4 *)(rp + 0 * E);     rf0b = *(const float4 *)(rp + 0 * E + 4);
        rf1a = *(const float4 *)(rp + 1 * E);     rf1b = *(const float4 *)(rp + 1 * E + 4);
        rf2a = *(const float4 *)(rp + 2 * E);     rf2b = *(const float4 *)(rp + 2 * E + 4);
        rf3a = *(const float4 *)(rp + 3 * E);     rf3b = *(const float4 *)(rp + 3 * E + 4);
    }

    auto proc_stream = [&](const int c, const float wc,
                           const uint4 r16, const float4 rfa, const float4 rfb,
                           float out_a[8], float & sq_sum) {
        float r[8];
        if constexpr (RES_IN16) {
            r[0] = hc_lo(r16.x); r[1] = hc_hi(r16.x); r[2] = hc_lo(r16.y); r[3] = hc_hi(r16.y);
            r[4] = hc_lo(r16.z); r[5] = hc_hi(r16.z); r[6] = hc_lo(r16.w); r[7] = hc_hi(r16.w);
        } else {
            r[0] = rfa.x; r[1] = rfa.y; r[2] = rfa.z; r[3] = rfa.w;
            r[4] = rfb.x; r[5] = rfb.y; r[6] = rfb.z; r[7] = rfb.w;
        }
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float a = hc_add_rn(r[k], hc_mul_rn(b[k], wc));
            out_a[k] = a;
            s += a * a;
        }
        sq_sum = s;
        if constexpr (RES_OUT16) {
            uint4 d16;
            d16.x = hc_pack2(out_a[0], out_a[1]);
            d16.y = hc_pack2(out_a[2], out_a[3]);
            d16.z = hc_pack2(out_a[4], out_a[5]);
            d16.w = hc_pack2(out_a[6], out_a[7]);
            *(uint4 *)((uint16_t *)out_res_v + (row0 + c) * E + col) = d16;
        } else {
            float * dp = (float *)out_res_v + (row0 + c) * E + col;
            *(float4 *)(dp)     = make_float4(out_a[0], out_a[1], out_a[2], out_a[3]);
            *(float4 *)(dp + 4) = make_float4(out_a[4], out_a[5], out_a[6], out_a[7]);
        }
    };

    float a0[8], a1[8], a2[8], a3[8];
    float sq0, sq1, sq2, sq3;
    proc_stream(0, w0, r16_0, rf0a, rf0b, a0, sq0);
    proc_stream(1, w1, r16_1, rf1a, rf1b, a1, sq1);
    proc_stream(2, w2, r16_2, rf2a, rf2b, a2, sq2);
    proc_stream(3, w3, r16_3, rf3a, rf3b, a3, sq3);

    sq0 = warp_reduce_sum(sq0);
    sq1 = warp_reduce_sum(sq1);
    sq2 = warp_reduce_sum(sq2);
    sq3 = warp_reduce_sum(sq3);
    if (lane == 0) {
        s_sum[0][warp] = sq0;
        s_sum[1][warp] = sq1;
        s_sum[2][warp] = sq2;
        s_sum[3][warp] = sq3;
    }
    __syncthreads();

    auto total8 = [&](const int c) -> float {
        return ((s_sum[c][0] + s_sum[c][1]) + (s_sum[c][2] + s_sum[c][3])) +
               ((s_sum[c][4] + s_sum[c][5]) + (s_sum[c][6] + s_sum[c][7]));
    };
    const float sc0 = rsqrtf(total8(0) * (1.0f / 2048.0f) + eps);
    const float sc1 = rsqrtf(total8(1) * (1.0f / 2048.0f) + eps);
    const float sc2 = rsqrtf(total8(2) * (1.0f / 2048.0f) + eps);
    const float sc3 = rsqrtf(total8(3) * (1.0f / 2048.0f) + eps);

    auto store_xn = [&](const int c, const float sc, const float a[8]) {
        const float * gp = gamma + (int64_t)c * E + col;
        const float4 ga = *(const float4 *)(gp);
        const float4 gb = *(const float4 *)(gp + 4);
        const float v0 = sc * a[0] * ga.x, v1 = sc * a[1] * ga.y, v2 = sc * a[2] * ga.z, v3 = sc * a[3] * ga.w;
        const float v4 = sc * a[4] * gb.x, v5 = sc * a[5] * gb.y, v6 = sc * a[6] * gb.z, v7 = sc * a[7] * gb.w;
        if constexpr (XN_F32) {
            float * xp = out_xn_f32 + (row0 + c) * E + col;
            *(float4 *)(xp)     = make_float4(v0, v1, v2, v3);
            *(float4 *)(xp + 4) = make_float4(v4, v5, v6, v7);
        }
        if (out_xn_bf16) {
            uint4 xh;
            xh.x = hc_pack2(v0, v1);
            xh.y = hc_pack2(v2, v3);
            xh.z = hc_pack2(v4, v5);
            xh.w = hc_pack2(v6, v7);
            *(uint4 *)(out_xn_bf16 + (row0 + c) * E + col) = xh;
        }
    };

    store_xn(0, sc0, a0);
    store_xn(1, sc1, a1);
    store_xn(2, sc2, a2);
    store_xn(3, sc3, a3);
}

bool ggml_cuda_hc_combine_norm_supported(const ggml_cuda_hc_combine_norm_args & a, const int warp_size) {
    const int64_t n_embd = a.out_res->ne[0];
    const int64_t hc     = a.out_res->ne[1];
    return warp_size == 32 && n_embd >= 1024 && n_embd <= HC_CN_MAX_EMB && hc >= 1 && hc <= 16 &&
        ggml_nelements(a.gamma) == n_embd * hc;
}


// PaoAI Phase P10 (TG-1 Bit 2): fused lo_inject split (+ optional scale+silu + Q8_1 dual-write)
static __global__ void __launch_bounds__(256, 4) pao_p17_hc_split_silu_mmq_kernel(
        const float * __restrict__ lo_inject,
        float * __restrict__ lo_out,
        float * __restrict__ inject_out,
        block_q8_1_mmq * __restrict__ lo_mmq,
        const int n_lo, const int n_inj, const int pad_mmq_blocks,
        const int do_silu, const float scale, const float bias) {
    const int t      = blockIdx.x;
    const int n_tok  = gridDim.x;
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int stride = n_lo + n_inj;
    const float * src = lo_inject + (int64_t) t * stride;

    if (inject_out != nullptr && tid < n_inj) {
        inject_out[(int64_t) t * n_inj + tid] = src[n_lo + tid];
    }

    float y = 0.0f;
    if (tid < n_lo) {
        const float x = src[tid];
        if (do_silu) {
            const float xs = scale * x + bias;
            y = xs / (1.0f + expf(-xs));
        } else {
            y = x;
        }
        y = pao_p10_fp_barrier(y);
        lo_out[(int64_t) t * n_lo + tid] = y;
    }

    const int valid_w = n_lo >> 5;
    if (warp < valid_w) {
        const float yq    = pao_p10_fp_barrier(y);
        const float amax  = warp_reduce_max<QK8_1>(fabsf(yq));
        const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
        const uint32_t m0 = (uint8_t) (amax == 0.0f ? 0 : (int8_t) roundf(yq * d_inv));
        const uint32_t m1 = __shfl_down_sync(0xFFFFFFFFFFFFFFFFULL, m0, 1, 32);
        const uint32_t m2 = __shfl_down_sync(0xFFFFFFFFFFFFFFFFULL, m0, 2, 32);
        const uint32_t m3 = __shfl_down_sync(0xFFFFFFFFFFFFFFFFULL, m0, 3, 32);
        const float d_m   = amax == 0.0f ? 0.0f : 1.0f / d_inv;
        const int kb      = warp >> 2;
        const int sub     = warp & 3;
        const int64_t ib  = (int64_t) kb * n_tok + t;
        if ((lane & 3) == 0) {
            ((uint32_t *) lo_mmq[ib].qs)[(sub << 3) + (lane >> 2)] = m0 | (m1 << 8) | (m2 << 16) | (m3 << 24);
        }
        if (lane == 0) {
            lo_mmq[ib].d4[sub] = d_m;
        }
    }
    const int valid_kb = (n_lo + QK8_1_MMQ - 1) / QK8_1_MMQ;
    for (int kb = valid_kb; kb < pad_mmq_blocks; ++kb) {
        const int64_t ib = (int64_t) kb * n_tok + t;
        if (tid < 32) {
            ((uint32_t *) lo_mmq[ib].qs)[tid] = 0u;
        }
        if (tid < 4) {
            lo_mmq[ib].d4[tid] = 0.0f;
        }
    }
}

static __global__ void __launch_bounds__(256, 4) pao_p10_hc_split_silu_q8_kernel(
        const float * __restrict__ lo_inject,
        float * __restrict__ lo_out,
        float * __restrict__ inject_out,
        block_q8_1 * __restrict__ lo_q8,
        const int n_lo, const int n_inj, const int pad_blocks,
        const int do_silu, const float scale, const float bias) {
    const int t      = blockIdx.x;
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int stride = n_lo + n_inj;
    const float * src = lo_inject + (int64_t) t * stride;

    if (inject_out != nullptr && tid < n_inj) {
        inject_out[(int64_t) t * n_inj + tid] = src[n_lo + tid];
    }

    float y = 0.0f;
    if (tid < n_lo) {
        const float x = src[tid];
        if (do_silu) {
            const float xs = scale * x + bias;
            y = xs / (1.0f + expf(-xs));
        } else {
            y = x;
        }
        y = pao_p10_fp_barrier(y);
        lo_out[(int64_t) t * n_lo + tid] = y;
    }

    if (lo_q8 != nullptr) {
        const int valid_blocks = n_lo >> 5;
        block_q8_1 * qrow = lo_q8 + (int64_t) t * pad_blocks;
        if (warp < valid_blocks) {
            const float yq = pao_p10_fp_barrier(y);
            float amax = warp_reduce_max<QK8_1>(fabsf(yq));
            float wsum = warp_reduce_sum<QK8_1>(yq);
            const float  d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(yq / d);
            qrow[warp].qs[lane] = q;
            if (lane == 0) {
                qrow[warp].ds = make_half2(d, wsum);
            }
        }
        for (int b = valid_blocks + warp; b < pad_blocks; b += 8) {
            qrow[b].qs[lane] = 0;
            if (lane == 0) {
                qrow[b].ds = make_half2(0.0f, 0.0f);
            }
        }
    }
}

void ggml_cuda_op_pao_p10_hc_split_silu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * lo_inject,
        ggml_tensor * lo_out,
        ggml_tensor * inject_out,
        int n_lo, int n_inj, int n_tokens,
        bool do_silu, float scale, float bias,
        int born_after) {
    GGML_ASSERT(n_lo > 0 && n_lo <= 256 && (n_lo % QK8_1) == 0 && n_inj > 0 && n_inj <= 256);
    const int64_t ne10_padded = GGML_PAD((int64_t) n_lo, MATRIX_ROW_PADDING);
    const dim3 grid((unsigned) n_tokens, 1, 1);
    if (do_silu && (ggml_cuda_pao_p17_bug3_mask() & 4) != 0 && n_tokens >= 9 && n_tokens <= 16 &&
            (n_lo % QK8_1_MMQ) == 0 && born_after > 0 && ctx.l4.q_on) {
        block_q8_1_mmq * lo_mmq = (block_q8_1_mmq *) paoai_l4_mmq_offer(
            ctx, lo_out, n_lo, n_tokens, ne10_padded, 0 /*MMQ_Q8_1_DS_LAYOUT_D4*/, born_after);
        if (lo_mmq != nullptr) {
            pao_p17_hc_split_silu_mmq_kernel<<<grid, 256, 0, ctx.stream()>>>(
                (const float *) lo_inject->data,
                (float *) lo_out->data,
                inject_out ? (float *) inject_out->data : nullptr,
                lo_mmq,
                n_lo, n_inj, (int) (ne10_padded / QK8_1_MMQ),
                1, scale, bias);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    block_q8_1 * lo_q8 = nullptr;
    if (do_silu && n_tokens >= 2 && n_tokens <= 8 && born_after > 0 && ctx.l4.q_on) {
        lo_q8 = (block_q8_1 *) paoai_l4_q_offer(ctx, lo_out, n_lo, n_tokens, ne10_padded, born_after);
    }
    pao_p10_hc_split_silu_q8_kernel<<<grid, 256, 0, ctx.stream()>>>(
        (const float *) lo_inject->data,
        (float *) lo_out->data,
        inject_out ? (float *) inject_out->data : nullptr,
        lo_q8,
        n_lo, n_inj, (int) (ne10_padded / QK8_1),
        do_silu ? 1 : 0, scale, bias);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_hc_combine_norm(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_combine_norm_args & a) {
    const int64_t n_embd   = a.out_res->ne[0];
    const int64_t hc       = a.out_res->ne[1];
    const int64_t n_tokens = a.out_res->ne[2] * a.out_res->ne[3];

    GGML_ASSERT(a.out_res->ne[3] == 1);
    GGML_ASSERT(ggml_are_same_shape(a.out_res, a.out_xn) && ggml_are_same_shape(a.out_res, a.residual));
    GGML_ASSERT(ggml_nelements(a.block_out) == n_embd * n_tokens && ggml_nelements(a.gamma) == n_embd * hc &&
                ggml_nelements(a.inject) == hc * n_tokens);

    if (a.single_block) {
        GGML_ASSERT(hc <= HC_CN_SINGLE_MAX_HC);
        GGML_ASSERT(a.store_xn_f32 && !a.out_xn_bf16 && !a.res_in_bf16 && !a.res_out_bf16 && !a.blk_in_bf16);
        const ggml_cuda_kernel_launch_params launch_params(dim3((int) n_tokens, 1, 1), HC_CN_BLOCK, 0, ctx.stream());
        ggml_cuda_kernel_launch(hc_combine_norm_single_f32, launch_params,
            (const float *) a.inject->data, (const float *) a.residual->data,
            (const float *) a.block_out->data, (const float *) a.gamma->data,
            (float *) a.out_res->data, (float *) a.out_xn->data,
            (int) n_embd, (int) hc, a.s1, a.b1, a.s2, a.b2, a.eps);
        return;
    }

    if (a.out_inject) {
        GGML_ASSERT(hc == HC_INJ_HC && a.w_inject && ggml_nelements(a.out_inject) == hc * n_tokens &&
                    a.w_inject->ne[0] == n_embd * hc && a.w_inject->ne[1] == hc);
        const ggml_cuda_kernel_launch_params lpi(dim3((int) n_tokens, 1, 1), HC_CN_BLOCK2, 0, ctx.stream());
        ggml_cuda_kernel_launch(hc_combine_norm_inject_f32_b256, lpi,
            (const float *) a.inject->data, (const float *) a.residual->data,
            (const float *) a.block_out->data, (const float *) a.gamma->data,
            (float *) a.out_res->data, (float *) a.out_xn->data, a.out_xn_bf16, a.store_xn_f32,
            a.res_in_bf16, a.res_out_bf16, a.blk_in_bf16,
            (int) n_embd, a.s1, a.b1, a.s2, a.b2, a.eps,
            (const float *) a.w_inject->data, (float *) a.out_inject->data);
        return;
    }

    if (ggml_cuda_pao_35b_p4_enabled() && n_embd == 2048 && hc == 4 && n_tokens >= 512) {
        const bool ri = (a.res_in_bf16 != nullptr);
        const bool ro = (a.res_out_bf16 != nullptr);
        const bool bi = (a.blk_in_bf16 != nullptr);
        const bool xf = a.store_xn_f32;
        const void * r_ptr = ri ? (const void *) a.res_in_bf16  : (const void *) a.residual->data;
        const void * b_ptr = bi ? (const void *) a.blk_in_bf16  : (const void *) a.block_out->data;
        void       * o_ptr = ro ? (void *)       a.res_out_bf16 : (void *)       a.out_res->data;
        const dim3 grid_p4((int) n_tokens, 1, 1);
        cudaStream_t st = ctx.stream();
#define LAUNCH_HC_V2(RI, RO, BI, XF)         pao_p4_hc_combine_norm_2048_hc4<RI, RO, BI, XF><<<grid_p4, 256, 0, st>>>(             (const float *) a.inject->data, r_ptr, b_ptr, (const float *) a.gamma->data,             o_ptr, (float *) a.out_xn->data, a.out_xn_bf16, a.s1, a.b1, a.s2, a.b2, a.eps)
        const int k = (ri ? 1 : 0) | (ro ? 2 : 0) | (bi ? 4 : 0) | (xf ? 8 : 0);
        switch (k) {
            case  7: LAUNCH_HC_V2(true,  true,  true,  false); break;
            case  3: LAUNCH_HC_V2(true,  true,  false, false); break;
            case  6: LAUNCH_HC_V2(false, true,  true,  false); break;
            case  2: LAUNCH_HC_V2(false, true,  false, false); break;
            case  5: LAUNCH_HC_V2(true,  false, true,  false); break;
            case  1: LAUNCH_HC_V2(true,  false, false, false); break;
            case  4: LAUNCH_HC_V2(false, false, true,  false); break;
            case  0: LAUNCH_HC_V2(false, false, false, false); break;
            case 15: LAUNCH_HC_V2(true,  true,  true,  true ); break;
            case 11: LAUNCH_HC_V2(true,  true,  false, true ); break;
            case 14: LAUNCH_HC_V2(false, true,  true,  true ); break;
            case 10: LAUNCH_HC_V2(false, true,  false, true ); break;
            case 13: LAUNCH_HC_V2(true,  false, true,  true ); break;
            case  9: LAUNCH_HC_V2(true,  false, false, true ); break;
            case 12: LAUNCH_HC_V2(false, false, true,  true ); break;
            default: LAUNCH_HC_V2(false, false, false, true ); break;
        }
#undef LAUNCH_HC_V2
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // 256 threads x 2 packed elements per iteration (the shipped layout); the BF16 options ride on this kernel
    const ggml_cuda_kernel_launch_params lp2(dim3((int) hc, (int) n_tokens, 1), HC_CN_BLOCK2, 0, ctx.stream());
    ggml_cuda_kernel_launch(hc_combine_norm_f32_b256, lp2,
        (const float *) a.inject->data, (const float *) a.residual->data,
        (const float *) a.block_out->data, (const float *) a.gamma->data,
        (float *) a.out_res->data, (float *) a.out_xn->data, a.out_xn_bf16, a.store_xn_f32,
        a.res_in_bf16, a.res_out_bf16, a.blk_in_bf16,
        (int) n_embd, a.s1, a.b1, a.s2, a.b2, a.eps);
}
