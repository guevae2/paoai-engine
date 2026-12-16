// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// PaoAI (Mini-spec MG, roadmap § 6l-E.19.39): M1's and M2's kernels and the three settings. Our own lines, written from the kernels each merge replaces
// (rms_norm_f32 and convert_f32_f16_cont for M1; fwht_cuda<64> and unary_gated_op_kernel<op_sigmoid> for M2): the same expressions
// in the same order, so the numbers they write are the same.
#include "paoai-mg.cuh"
#include "ggml-impl.h"
#include <cstdlib>

static bool pao_mg_setting(const char * name) {
    const char * v = getenv(name);
    return v != nullptr && atoi(v) != 0;
}

bool ggml_cuda_pao_mg_on(int m) {
    static const bool on[3] = { pao_mg_setting("GGML_CUDA_PAO_ADDNORM16"), pao_mg_setting("GGML_CUDA_PAO_ATTNOUT16"),
                                pao_mg_setting("GGML_CUDA_PAO_QPATH") };
    static const bool logged = [] {
        GGML_LOG_INFO("pao_mg: M1 add+norm %s (GGML_CUDA_PAO_ADDNORM16), M2 attention output %s (GGML_CUDA_PAO_ATTNOUT16), "
                      "M3 query path %s (GGML_CUDA_PAO_QPATH)\n", on[0] ? "on" : "off", on[1] ? "on" : "off", on[2] ? "on" : "off");
        return true;
    }();
    GGML_UNUSED(logged);
    return m >= 1 && m <= 3 && on[m - 1];
}

// ---- M1: one block of BLOCK threads per row; each thread keeps its columns (tid, tid + BLOCK, ...) in registers between the passes
template <int BLOCK, int PER_THREAD>
static __global__ void pao_addnorm16_kernel(const float * a, const float * b, float * sum, const float * w, float * out32,
        half * out16, const int ncols, const float eps) {
    ggml_cuda_pdl_lc();
    const int64_t base = (int64_t) blockIdx.x * ncols;
    const int     tid  = threadIdx.x;

    float kept[PER_THREAD];
    float acc = 0.0f;   // this thread's part of the sum of squares, over its columns in rising order

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int k = 0; k < PER_THREAD; ++k) {
        const int col = tid + k * BLOCK;
        kept[k] = 0.0f;
        if (col < ncols) {
            const float s = a[base + col] + b[base + col];
            sum[base + col] = s;
            kept[k] = s;
            acc += s * s;
        }
    }

    extern __shared__ float pao_part[];
    acc = block_reduce<block_reduce_method::SUM, BLOCK>(acc, pao_part);

    const float mean  = acc / ncols;
    const float scale = rsqrtf(mean + eps);

#pragma unroll
    for (int k = 0; k < PER_THREAD; ++k) {
        const int col = tid + k * BLOCK;
        if (col < ncols) {
            const float v = scale * kept[k] * w[col];
            if (out32) {
                out32[base + col] = v;
            }
            if (out16) {
                out16[base + col] = v;   // round to nearest even
            }
        }
    }
}

void ggml_cuda_pao_addnorm16(ggml_backend_cuda_context & ctx, const float * a, const float * b, float * sum, const float * w,
        float * out32, half * out16, int ncols, int64_t nrows, float eps) {
    GGML_ASSERT(ncols >= 1024 && ncols <= 8 * 1024 && nrows > 0 && nrows <= INT32_MAX);
    const dim3 grid((unsigned) nrows), block(1024);
    const ggml_cuda_kernel_launch_params lp(grid, block, 32 * sizeof(float), ctx.stream());
    ggml_cuda_kernel_launch(pao_addnorm16_kernel<1024, 8>, lp, a, b, sum, w, out32, out16, ncols, eps);
}

// ---- PH1 C3: pao_addnorm16_kernel with one operand read as bf16 from the NPU's C part (SIDE 0 = a, 1 = b). Every other line is
// pao_addnorm16_kernel's; the operand is widened at load (bits << 16) and the sum keeps the operand order a + b
template <int BLOCK, int PER_THREAD, int SIDE>
static __global__ void pao_addnorm16_c16_kernel(const uint16_t * c16, const float * o, float * sum, const float * w, float * out32,
        half * out16, const int ncols, const float eps, unsigned * flag, const unsigned bit) {
    ggml_cuda_pdl_lc();
    const int64_t base = (int64_t) blockIdx.x * ncols;
    const int     tid  = threadIdx.x;

    float kept[PER_THREAD];
    float acc = 0.0f;   // this thread's part of the sum of squares, over its columns in rising order
    bool  bad = false;  // PH1: a NaN/Inf bf16 in this thread's C columns (the unpack's test)

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int k = 0; k < PER_THREAD; ++k) {
        const int col = tid + k * BLOCK;
        kept[k] = 0.0f;
        if (col < ncols) {
            const uint16_t u = c16[base + col];
            bad |= (u & 0x7f80) == 0x7f80;
            const float c = __uint_as_float((uint32_t) u << 16);
            const float s = SIDE == 0 ? c + o[base + col] : o[base + col] + c;
            sum[base + col] = s;
            kept[k] = s;
            acc += s * s;
        }
    }

    extern __shared__ float pao_part[];
    acc = block_reduce<block_reduce_method::SUM, BLOCK>(acc, pao_part);

    const float mean  = acc / ncols;
    const float scale = rsqrtf(mean + eps);

#pragma unroll
    for (int k = 0; k < PER_THREAD; ++k) {
        const int col = tid + k * BLOCK;
        if (col < ncols) {
            const float v = scale * kept[k] * w[col];
            if (out32) {
                out32[base + col] = v;
            }
            if (out16) {
                out16[base + col] = v;   // round to nearest even
            }
        }
    }
    if (bad) {
        atomicOr_system(flag, bit);
    }
}

void ggml_cuda_pao_addnorm16_c16(ggml_backend_cuda_context & ctx, const uint16_t * c16, int side, const float * o, float * sum,
        const float * w, float * out32, half * out16, int ncols, int64_t nrows, float eps, unsigned * flag, unsigned bit) {
    GGML_ASSERT(ncols >= 1024 && ncols <= 8 * 1024 && nrows > 0 && nrows <= INT32_MAX && (side == 0 || side == 1) && c16 && flag);
    const dim3 grid((unsigned) nrows), block(1024);
    const ggml_cuda_kernel_launch_params lp(grid, block, 32 * sizeof(float), ctx.stream());
    if (side == 0) {
        ggml_cuda_kernel_launch(pao_addnorm16_c16_kernel<1024, 8, 0>, lp, c16, o, sum, w, out32, out16, ncols, eps, flag, bit);
    } else {
        ggml_cuda_kernel_launch(pao_addnorm16_c16_kernel<1024, 8, 1>, lp, c16, o, sum, w, out32, out16, ncols, eps, flag, bit);
    }
}

// ---- P4-L3 (spec-phase4-1000tps.md r1 Sec 2.3): fused addnorm16[_c16] -> k_pfk_words64 via bank-conflict-free stride-33 LDS
bool ggml_cuda_pao_addnorm_words_on() {
    static const bool v = [] {
        const char * e = getenv("PAOAI_P4_ADDNORM_WORDS");
        if (!e || !e[0] || (e[0] == '0' && !e[1])) return false;
        if (e[0] == '1' && !e[1]) {
            GGML_LOG_INFO("PAOAI_P4_ADDNORM_WORDS=1: fused addnorm16 -> k_pfk_words64\n");
            return true;
        }
        GGML_ABORT("PaoAI P4-L3: PAOAI_P4_ADDNORM_WORDS=%s is not 0 or 1", e);
    }();
    return v;
}

template <int BLOCK, int PER_THREAD>
static __device__ __forceinline__ void pao_addnorm16_words64_epilogue(
        const float (&kept)[PER_THREAD], float acc, const float * w,
        uint4 * codes, float * scales, const int ncols, const float eps, float * smem) {
    static_assert(WARP_SIZE == 32, "P4-L3 requires 32-lane waves");
    float * pao_part = smem;
    float * s_v      = smem + 32;
    const int tid    = threadIdx.x;

    acc = block_reduce<block_reduce_method::SUM, BLOCK>(acc, pao_part);
    const float mean  = acc / ncols;
    const float scale = rsqrtf(mean + eps);

#pragma unroll
    for (int k = 0; k < PER_THREAD; ++k) {
        const int col = tid + k * BLOCK;
        if (col < ncols) {
            const float v = scale * kept[k] * w[col];
            s_v[(col >> 5) * 33 + (col & 31)] = v;
        }
    }
    __syncthreads();

    const int ng_row         = ncols / 32;
    const int active_threads = (ng_row + 31) & ~31;
    if (tid >= active_threads) {
        return;
    }

    const bool live = tid < ng_row;
    float v[32];
    float amax = 0.0f, m = 0.0f;
    if (live) {
        const float * sv = s_v + tid * 33;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            v[j] = sv[j];
        }
#pragma unroll
        for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                if ((j & h) == 0) {
                    const float va = v[j], vb = v[j + h];
                    v[j]     = __fadd_rn(va, vb);
                    v[j + h] = __fsub_rn(va, vb);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            v[j] = __fmul_rn(v[j], 0.17677669529663687f);
        }
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float a = fabsf(v[j]);
            if (a > amax || (a == amax && v[j] > m)) {
                amax = a;
                m    = v[j];
            }
        }
    }

    const float pa = __shfl_xor_sync(0xffffffff, amax, 1, 32);
    const float pm = __shfl_xor_sync(0xffffffff, m,    1, 32);
    if (pa > amax || (pa == amax && pm > m)) {
        amax = pa;
        m    = pm;
    }
    if (!live) {
        return;
    }

    const float d  = m / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    uint32_t qw[4] = { 0u, 0u, 0u, 0u };
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int lo = min(15, (int) __fmaf_rn(v[j],      id, 8.5f));
        const int hi = min(15, (int) __fmaf_rn(v[j + 16], id, 8.5f));
        qw[j / 4] |= (uint32_t) (lo | (hi << 4)) << (8 * (j % 4));
    }
    const int64_t q = (int64_t) blockIdx.x * ng_row + tid;
    codes[q]  = make_uint4(qw[0] ^ 0x88888888u, qw[1] ^ 0x88888888u, qw[2] ^ 0x88888888u, qw[3] ^ 0x88888888u);
    scales[q] = d;
}

template <int BLOCK, int PER_THREAD>
static __global__ void pao_addnorm16_words64_kernel(const float * a, const float * b, float * sum, const float * w,
        uint4 * codes, float * scales, const int ncols, const float eps) {
    ggml_cuda_pdl_lc();
    const int64_t base = (int64_t) blockIdx.x * ncols;
    const int     tid  = threadIdx.x;

    float kept[PER_THREAD];
    float acc = 0.0f;

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int k = 0; k < PER_THREAD; ++k) {
        const int col = tid + k * BLOCK;
        kept[k] = 0.0f;
        if (col < ncols) {
            const float s = a[base + col] + b[base + col];
            sum[base + col] = s;
            kept[k] = s;
            acc += s * s;
        }
    }

    extern __shared__ float smem[];
    pao_addnorm16_words64_epilogue<BLOCK, PER_THREAD>(kept, acc, w, codes, scales, ncols, eps, smem);
}

template <int BLOCK, int PER_THREAD, int SIDE>
static __global__ void pao_addnorm16_c16_words64_kernel(const uint16_t * c16, const float * o, float * sum, const float * w,
        uint4 * codes, float * scales, const int ncols, const float eps, unsigned * flag, const unsigned bit) {
    ggml_cuda_pdl_lc();
    const int64_t base = (int64_t) blockIdx.x * ncols;
    const int     tid  = threadIdx.x;

    float kept[PER_THREAD];
    float acc = 0.0f;
    bool  bad = false;

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int k = 0; k < PER_THREAD; ++k) {
        const int col = tid + k * BLOCK;
        kept[k] = 0.0f;
        if (col < ncols) {
            const uint16_t u = c16[base + col];
            bad |= (u & 0x7f80) == 0x7f80;
            const float c = __uint_as_float((uint32_t) u << 16);
            const float s = SIDE == 0 ? c + o[base + col] : o[base + col] + c;
            sum[base + col] = s;
            kept[k] = s;
            acc += s * s;
        }
    }
    if (bad) {
        atomicOr_system(flag, bit);
    }

    extern __shared__ float smem[];
    pao_addnorm16_words64_epilogue<BLOCK, PER_THREAD>(kept, acc, w, codes, scales, ncols, eps, smem);
}

template <typename KernelPtr>
static void pao_raise_words64_shmem(int device, KernelPtr fn) {
    const int max_bytes = (32 + (8192 / 32) * 33) * (int) sizeof(float);
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void *>(fn),
        cudaFuncAttributeMaxDynamicSharedMemorySize, max_bytes));
}

void ggml_cuda_pao_addnorm16_words64(ggml_backend_cuda_context & ctx, const float * a, const float * b, float * sum,
        const float * w, uint8_t * words, int ncols, int64_t nrows, float eps) {
    GGML_ASSERT(ncols >= 1024 && ncols <= 8192 && (ncols % 64) == 0 && nrows > 0 && nrows <= INT32_MAX && words);
    const int ng_row = ncols / 32;
    const int64_t ng_total = nrows * ng_row;
    uint4 * codes  = (uint4 *) words;
    float * scales = (float *) (words + (size_t) ng_total * 16);
    const size_t smem_bytes = (size_t) (32 + ng_row * 33) * sizeof(float);
    static bool raised[GGML_CUDA_MAX_DEVICES] = {};
    if (!raised[ctx.device]) {
        pao_raise_words64_shmem(ctx.device, pao_addnorm16_words64_kernel<1024, 8>);
        raised[ctx.device] = true;
    }
    const dim3 grid((unsigned) nrows), block(1024);
    const ggml_cuda_kernel_launch_params lp(grid, block, smem_bytes, ctx.stream());
    ggml_cuda_kernel_launch(pao_addnorm16_words64_kernel<1024, 8>, lp, a, b, sum, w, codes, scales, ncols, eps);
}

void ggml_cuda_pao_addnorm16_c16_words64(ggml_backend_cuda_context & ctx, const uint16_t * c16, int side, const float * o,
        float * sum, const float * w, uint8_t * words, int ncols, int64_t nrows, float eps, unsigned * flag, unsigned bit) {
    GGML_ASSERT(ncols >= 1024 && ncols <= 8192 && (ncols % 64) == 0 && nrows > 0 && nrows <= INT32_MAX &&
                (side == 0 || side == 1) && c16 && flag && words);
    const int ng_row = ncols / 32;
    const int64_t ng_total = nrows * ng_row;
    uint4 * codes  = (uint4 *) words;
    float * scales = (float *) (words + (size_t) ng_total * 16);
    const size_t smem_bytes = (size_t) (32 + ng_row * 33) * sizeof(float);
    const dim3 grid((unsigned) nrows), block(1024);
    const ggml_cuda_kernel_launch_params lp(grid, block, smem_bytes, ctx.stream());
    if (side == 0) {
        static bool raised0[GGML_CUDA_MAX_DEVICES] = {};
        if (!raised0[ctx.device]) {
            pao_raise_words64_shmem(ctx.device, pao_addnorm16_c16_words64_kernel<1024, 8, 0>);
            raised0[ctx.device] = true;
        }
        ggml_cuda_kernel_launch(pao_addnorm16_c16_words64_kernel<1024, 8, 0>, lp, c16, o, sum, w, codes, scales, ncols, eps, flag, bit);
    } else {
        static bool raised1[GGML_CUDA_MAX_DEVICES] = {};
        if (!raised1[ctx.device]) {
            pao_raise_words64_shmem(ctx.device, pao_addnorm16_c16_words64_kernel<1024, 8, 1>);
            raised1[ctx.device] = true;
        }
        ggml_cuda_kernel_launch(pao_addnorm16_c16_words64_kernel<1024, 8, 1>, lp, c16, o, sum, w, codes, scales, ncols, eps, flag, bit);
    }
}

// ---- M2: one wave of 32 lanes per row of 64, four rows per block; lane l holds the row's numbers l and l + 32
static __device__ __forceinline__ float pao_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __global__ void __launch_bounds__(128, 1) pao_attnout16_kernel(const float * fa, const float * gate, float * out32,
        half * out16, const int64_t rows, const int64_t n, const int64_t o0, const float scale) {
    static_assert(ggml_cuda_get_physical_warp_size() == 32, "M2 is written for waves of 32");
    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= rows) {
        return;
    }
    const int lane = threadIdx.x;

    float t[2];
    ggml_cuda_pdl_sync();
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        t[q] = fa[r * 64 + q * 32 + lane] * scale;
    }
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const float mine  = t[q];
            const float other = __shfl_xor_sync(0xFFFFFFFF, mine, h, 32);
            t[q] = (lane & h) == 0 ? mine + other : other - mine;
        }
    }
    {
        const float lo = t[0];
        const float hi = t[1];
        t[0] = lo + hi;
        t[1] = lo - hi;
    }
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int64_t e  = r * 64 + q * 32 + lane;
        const int64_t gi = (e / n) * o0 + (e % n);
        const float   v  = (float) (pao_sigmoid((float) gate[gi]) * (float) t[q]);
        if (out32) {
            out32[e] = v;
        }
        if (out16) {
            out16[e] = v;   // round to nearest even
        }
    }
}

void ggml_cuda_pao_attnout16(ggml_backend_cuda_context & ctx, const float * fa, const float * gate, float * out32, half * out16,
        int64_t nelem, int64_t n, int64_t o0, float scale) {
    GGML_ASSERT(nelem % 64 == 0 && n % 64 == 0 && n > 0);
    const int64_t rows = nelem / 64;
    const dim3 grid((unsigned) ((rows + 3) / 4)), block(32, 4);
    const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
    ggml_cuda_kernel_launch(pao_attnout16_kernel, lp, fa, gate, out32, out16, rows, n, o0, scale);
}
