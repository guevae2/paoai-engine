// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// E1 GPU helpers, kernels (spec-e1.md section 3.3). Own code; the arithmetic lives in e1_gpu_core.h (shared with the
// desk test). One thread = one 72-byte A sub-tile (8 rows x one 8-value K block); one thread = one C element.
#include "e1_gpu.h"
#include "e1_gpu_core.h"

namespace {

template <typename T> __device__ inline float e1_ld(const T *p);
template <> __device__ inline float e1_ld<__half>(const __half *p) { return __half2float(*p); }
template <> __device__ inline float e1_ld<float>(const float *p) { return *p; }

template <typename T>
__global__ void e1_pack_a_kernel(const T *__restrict__ X, int64_t ldx, int m_valid, int M, int K,
                                 uint8_t *__restrict__ A) {
    const int KB = K / 8;
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // kb fastest: neighbours read one row run
    if (id >= (int64_t) (M / 8) * KB) return;
    const int rb = (int) (id / KB), kb = (int) (id % KB);
    auto load8 = [&](int w, float v[8]) {
        const int row = rb * 8 + w;
        if (row >= m_valid) {
            for (int j = 0; j < 8; ++j) v[j] = 0.0f;
            return;
        }
        const T *p = X + (int64_t) row * ldx + (int64_t) kb * 8;
        for (int j = 0; j < 8; ++j) v[j] = e1_ld<T>(p + j);
    };
    e1_subtile(load8, A + e1_a_subtile_offset(rb, kb, M, K));
}

__global__ void e1_unpack_c_kernel(const uint16_t *__restrict__ C, int N, int m_valid, int col0, int ncols,
                                   float *__restrict__ dst, int64_t ldd) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (int64_t) m_valid * ncols) return;
    const int m = (int) (id / ncols), n = (int) (id % ncols);
    dst[(int64_t) m * ldd + n] = e1_bf16_to_f32(C[(int64_t) m * N + col0 + n]);
}

bool pack_args_ok(const void *X, int64_t ldx, int m_valid, int M, int K, const uint8_t *A) {
    return X && A && M > 0 && M % 512 == 0 && K > 0 && K % 64 == 0 && m_valid >= 0 && m_valid <= M && ldx >= K &&
           ((uintptr_t) A % 4) == 0;
}

template <typename T>
hipError_t pack_launch(const T *X, int64_t ldx, int m_valid, int M, int K, uint8_t *A, hipStream_t s) {
    if (!pack_args_ok(X, ldx, m_valid, M, K, A)) return hipErrorInvalidValue;
    const int64_t n = (int64_t) (M / 8) * (K / 8);
    const int tpb = 256;
    hipLaunchKernelGGL(e1_pack_a_kernel<T>, dim3((unsigned) ((n + tpb - 1) / tpb)), dim3(tpb), 0, s, X, ldx, m_valid,
                       M, K, A);
    return hipGetLastError();
}

}  // namespace

extern "C" hipError_t e1_pack_a_f16(const __half *X, int64_t ldx, int m_valid, int M, int K, uint8_t *A,
                                    hipStream_t s) {
    return pack_launch<__half>(X, ldx, m_valid, M, K, A, s);
}

extern "C" hipError_t e1_pack_a_f32(const float *X, int64_t ldx, int m_valid, int M, int K, uint8_t *A,
                                    hipStream_t s) {
    return pack_launch<float>(X, ldx, m_valid, M, K, A, s);
}

extern "C" hipError_t e1_unpack_c(const uint16_t *C, int M, int N, int m_valid, int col0, int ncols, float *dst,
                                  int64_t ldd, hipStream_t s) {
    if (!C || !dst || M <= 0 || N <= 0 || m_valid < 0 || m_valid > M || col0 < 0 || ncols <= 0 ||
        (int64_t) col0 + ncols > N || ldd < ncols)
        return hipErrorInvalidValue;
    if (m_valid == 0) return hipSuccess;
    const int64_t n = (int64_t) m_valid * ncols;
    const int tpb = 256;
    hipLaunchKernelGGL(e1_unpack_c_kernel, dim3((unsigned) ((n + tpb - 1) / tpb)), dim3(tpb), 0, s, C, N, m_valid,
                       col0, ncols, dst, ldd);
    return hipGetLastError();
}
