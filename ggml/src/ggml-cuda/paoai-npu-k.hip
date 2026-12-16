// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// E2 part D: the NaN/Inf check of the hook's input (xh, f16) and output (C, bf16). Own code. One 32-bit flag word in
// device memory; a bad value ORs `bit` into it. The hook reads the word after the stream sync it already does.
//   kind 0: IEEE half, bad when the exponent bits are all ones (0x7c00);  kind 1: bf16, bad when (x & 0x7f80) == 0x7f80.
#include <hip/hip_runtime.h>
#include <stdint.h>
// E4 I5 stage A (2026-11-27): the fused glue kernels below (own code). pao_npu_naninf above them is unchanged.
#include <hip/hip_fp16.h>
#include "e1_gpu_core.h"

namespace {
__global__ void pao_npu_naninf_kernel(const uint16_t *__restrict__ p, int64_t n, int kind, unsigned bit,
                                      unsigned *flag) {
    const uint16_t mask = kind == 0 ? (uint16_t) 0x7c00 : (uint16_t) 0x7f80;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    bool bad = false;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) bad |= (p[i] & mask) == mask;
    if (bad) atomicOr(flag, bit);
}
}  // namespace

extern "C" hipError_t pao_npu_naninf(const uint16_t *p, int64_t n, int kind, unsigned bit, unsigned *flag,
                                     hipStream_t s) {
    if (!p || !flag || n < 0 || (kind != 0 && kind != 1) || !bit) return hipErrorInvalidValue;
    if (n == 0) return hipSuccess;
    const int tpb = 256;
    int64_t blocks = (n + (int64_t) tpb * 8 - 1) / ((int64_t) tpb * 8);
    if (blocks > 1024) blocks = 1024;
    hipLaunchKernelGGL(pao_npu_naninf_kernel, dim3((unsigned) blocks), dim3(tpb), 0, s, p, n, kind, bit, flag);
    return hipGetLastError();
}


// ---------------------------------------------------------------------------------------------------------------------
// E4 I5 stage A (plan ns4/e4/plan-i5.md r1, builder rules ns4/e4/builder-points-i5.md). Own code.
//   pao_npu_pack_chk  : the NaN/Inf check of xh fused into the E1 pack. Same sub-tile walk and the same e1_subtile /
//                       e1_a_subtile_offset as e1_pack_a_f16 (so A is byte-identical); each thread also tests the RAW f16
//                       bits (h & 0x7c00) == 0x7c00 of the values it loads, rows < m_valid only (rows >= m_valid are
//                       zero-filled and never tested, as the old check covered valid * K elements). A thread that saw a
//                       bad value ORs `bit` into *flag with a system-scope atomic (the flag word may be host-mapped).
//   pao_npu_unpack_chk: the NaN/Inf check of C fused into the E1 unpack, for the async call shape (col0 0, ncols N,
//                       ldd N). bf16 -> f32 by the integer shift only (the bits e1_bf16_to_f32 makes, stored as bits);
//                       raw bf16 test (u & 0x7f80) == 0x7f80; rows < m_valid only. 8 elements per thread with 16-byte
//                       loads and stores when C, dst and N allow it (N % 8 == 0, both pointers 16-byte aligned), else one
//                       element per thread. Per-thread atomics fire only on a bad value (none in a good run), so no
//                       block reduction is needed (the desk shim runs threads one by one and has no __syncthreads).
namespace {
struct alignas(16) pao_u16x8 { uint16_t v[8]; };
struct alignas(16) pao_u32x4 { uint32_t v[4]; };

__global__ void pao_npu_pack_chk_kernel(const uint16_t *__restrict__ X, int64_t ldx, int m_valid, int M, int K,
                                        uint8_t *__restrict__ A, unsigned bit, unsigned *flag) {
    const int KB = K / 8;
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // kb fastest, as e1_pack_a_kernel
    if (id >= (int64_t) (M / 8) * KB) return;
    const int rb = (int) (id / KB), kb = (int) (id % KB);
    bool bad = false;
    auto load8 = [&](int w, float v[8]) {
        const int row = rb * 8 + w;
        if (row >= m_valid) {
            for (int j = 0; j < 8; ++j) v[j] = 0.0f;
            return;
        }
        const uint16_t *p = X + (int64_t) row * ldx + (int64_t) kb * 8;
        for (int j = 0; j < 8; ++j) {
            const uint16_t h = p[j];
            bad |= (h & 0x7c00) == 0x7c00;
            v[j] = __half2float(__ushort_as_half(h));
        }
    };
    e1_subtile(load8, A + e1_a_subtile_offset(rb, kb, M, K));
    if (bad) atomicOr_system(flag, bit);
}

__global__ void pao_npu_pack_chk_f32_kernel(const float *__restrict__ X, int64_t ldx, int m_valid, int M, int K,
                                            uint8_t *__restrict__ A, unsigned bit, unsigned *flag) {
    const int KB = K / 8;
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (int64_t) (M / 8) * KB) return;
    const int rb = (int) (id / KB), kb = (int) (id % KB);
    bool bad = false;
    auto load8 = [&](int w, float v[8]) {
        const int row = rb * 8 + w;
        if (row >= m_valid) {
            for (int j = 0; j < 8; ++j) v[j] = 0.0f;
            return;
        }
        const float *p = X + (int64_t) row * ldx + (int64_t) kb * 8;
        for (int j = 0; j < 8; ++j) {
            const uint16_t h = __half_as_ushort(__float2half_rn(p[j]));
            bad |= (h & 0x7c00) == 0x7c00;
            v[j] = __half2float(__ushort_as_half(h));
        }
    };
    e1_subtile(load8, A + e1_a_subtile_offset(rb, kb, M, K));
    if (bad) atomicOr_system(flag, bit);
}

__global__ void pao_npu_unpack_chk_vec_kernel(const uint16_t *__restrict__ C, int64_t n8, unsigned bit,
                                              unsigned *flag, float *__restrict__ dst) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n8) return;
    const pao_u16x8 in = ((const pao_u16x8 *) C)[id];
    pao_u32x4 lo, hi;
    bool bad = false;
    for (int j = 0; j < 4; ++j) {
        lo.v[j] = (uint32_t) in.v[j] << 16;
        hi.v[j] = (uint32_t) in.v[j + 4] << 16;
        bad |= (in.v[j] & 0x7f80) == 0x7f80;
        bad |= (in.v[j + 4] & 0x7f80) == 0x7f80;
    }
    pao_u32x4 *d = (pao_u32x4 *) dst + 2 * id;
    d[0] = lo;
    d[1] = hi;
    if (bad) atomicOr_system(flag, bit);
}

__global__ void pao_npu_unpack_chk_one_kernel(const uint16_t *__restrict__ C, int64_t n, unsigned bit, unsigned *flag,
                                              float *__restrict__ dst) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    const uint16_t u = C[id];
    ((uint32_t *) dst)[id] = (uint32_t) u << 16;
    if ((u & 0x7f80) == 0x7f80) atomicOr_system(flag, bit);
}

__global__ void pao_npu_unpack_chk_stride_vec_kernel(const uint16_t *__restrict__ C, int n8_pad, int n8_dst, int m_valid,
                                                     unsigned bit, unsigned *flag, float *__restrict__ dst) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) m_valid * n8_dst;
    if (id >= total) return;
    const int64_t r = id / n8_dst;
    const int64_t c8 = id % n8_dst;
    const pao_u16x8 in = ((const pao_u16x8 *) C)[r * n8_pad + c8];
    pao_u32x4 lo, hi;
    bool bad = false;
    for (int j = 0; j < 4; ++j) {
        lo.v[j] = (uint32_t) in.v[j] << 16;
        hi.v[j] = (uint32_t) in.v[j + 4] << 16;
        bad |= (in.v[j] & 0x7f80) == 0x7f80;
        bad |= (in.v[j + 4] & 0x7f80) == 0x7f80;
    }
    pao_u32x4 *d = (pao_u32x4 *) dst + 2 * id;
    d[0] = lo;
    d[1] = hi;
    if (bad) atomicOr_system(flag, bit);
}

__global__ void pao_npu_unpack_chk_stride_one_kernel(const uint16_t *__restrict__ C, int N_pad, int N_dst, int m_valid,
                                                     unsigned bit, unsigned *flag, float *__restrict__ dst) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) m_valid * N_dst;
    if (id >= total) return;
    const int64_t r = id / N_dst;
    const int64_t c = id % N_dst;
    const uint16_t u = C[r * N_pad + c];
    ((uint32_t *) dst)[id] = (uint32_t) u << 16;
    if ((u & 0x7f80) == 0x7f80) atomicOr_system(flag, bit);
}
}  // namespace

// X: T rows of K f16 values (row stride ldx), rows [0, m_valid) read; A: the E1 A stream for M rows. flag: device
// pointer of the slot's A flag word. Same argument rules as e1_pack_a_f16 plus flag and bit.
extern "C" hipError_t pao_npu_pack_chk(const uint16_t *X, int64_t ldx, int m_valid, int M, int K, uint8_t *A,
                                       unsigned bit, unsigned *flag, hipStream_t s) {
    if (!X || !A || !flag || !bit || M <= 0 || M % 512 != 0 || K <= 0 || K % 64 != 0 || m_valid < 0 || m_valid > M ||
        ldx < K || ((uintptr_t) A % 4) != 0)
        return hipErrorInvalidValue;
    const int64_t n = (int64_t) (M / 8) * (K / 8);
    const int tpb = 256;
    hipLaunchKernelGGL(pao_npu_pack_chk_kernel, dim3((unsigned) ((n + tpb - 1) / tpb)), dim3(tpb), 0, s, X, ldx, m_valid,
                       M, K, A, bit, flag);
    return hipGetLastError();
}

extern "C" hipError_t pao_npu_pack_chk_f32(const float *X, int64_t ldx, int m_valid, int M, int K, uint8_t *A,
                                           unsigned bit, unsigned *flag, hipStream_t s) {
    if (!X || !A || !flag || !bit || M <= 0 || M % 512 != 0 || K <= 0 || K % 64 != 0 || m_valid < 0 || m_valid > M ||
        ldx < K || ((uintptr_t) A % 4) != 0)
        return hipErrorInvalidValue;
    const int64_t n = (int64_t) (M / 8) * (K / 8);
    const int tpb = 256;
    hipLaunchKernelGGL(pao_npu_pack_chk_f32_kernel, dim3((unsigned) ((n + tpb - 1) / tpb)), dim3(tpb), 0, s, X, ldx,
                       m_valid, M, K, A, bit, flag);
    return hipGetLastError();
}

// C: M rows of N bf16 (the NPU output); dst: rows [0, m_valid) of N floats, row stride N (the async call: col0 0,
// ncols N, ldd N). flag: device pointer of the slot's C flag word (sticky). *vec_used = 1 when the 16-byte path ran.
extern "C" hipError_t pao_npu_unpack_chk(const uint16_t *C, int M, int N, int m_valid, float *dst, unsigned bit,
                                         unsigned *flag, int *vec_used, hipStream_t s) {
    if (!C || !dst || !flag || !bit || M <= 0 || N <= 0 || m_valid < 0 || m_valid > M) return hipErrorInvalidValue;
    if (vec_used) *vec_used = 0;
    if (m_valid == 0) return hipSuccess;
    const int64_t n = (int64_t) m_valid * N;
    const int tpb = 256;
    if (N % 8 == 0 && ((uintptr_t) C % 16) == 0 && ((uintptr_t) dst % 16) == 0) {
        const int64_t n8 = n / 8;
        hipLaunchKernelGGL(pao_npu_unpack_chk_vec_kernel, dim3((unsigned) ((n8 + tpb - 1) / tpb)), dim3(tpb), 0, s, C, n8,
                           bit, flag, dst);
        if (vec_used) *vec_used = 1;
    } else {
        hipLaunchKernelGGL(pao_npu_unpack_chk_one_kernel, dim3((unsigned) ((n + tpb - 1) / tpb)), dim3(tpb), 0, s, C, n,
                           bit, flag, dst);
    }
    return hipGetLastError();
}

extern "C" hipError_t pao_npu_unpack_chk_stride(const uint16_t *C, int M, int N_pad, int N_dst, int m_valid, float *dst,
                                                unsigned bit, unsigned *flag, int *vec_used, hipStream_t s) {
    if (N_dst == N_pad) {
        return pao_npu_unpack_chk(C, M, N_pad, m_valid, dst, bit, flag, vec_used, s);
    }
    if (!C || !dst || !flag || !bit || M <= 0 || N_pad <= 0 || N_dst <= 0 || N_dst > N_pad || m_valid < 0 || m_valid > M)
        return hipErrorInvalidValue;
    if (vec_used) *vec_used = 0;
    if (m_valid == 0) return hipSuccess;
    const int tpb = 256;
    if (N_dst % 8 == 0 && N_pad % 8 == 0 && ((uintptr_t) C % 16) == 0 && ((uintptr_t) dst % 16) == 0) {
        const int n8_dst = N_dst / 8, n8_pad = N_pad / 8;
        const int64_t total8 = (int64_t) m_valid * n8_dst;
        hipLaunchKernelGGL(pao_npu_unpack_chk_stride_vec_kernel, dim3((unsigned) ((total8 + tpb - 1) / tpb)), dim3(tpb),
                           0, s, C, n8_pad, n8_dst, m_valid, bit, flag, dst);
        if (vec_used) *vec_used = 1;
    } else {
        const int64_t total = (int64_t) m_valid * N_dst;
        hipLaunchKernelGGL(pao_npu_unpack_chk_stride_one_kernel, dim3((unsigned) ((total + tpb - 1) / tpb)), dim3(tpb),
                           0, s, C, N_pad, N_dst, m_valid, bit, flag, dst);
    }
    return hipGetLastError();
}
