// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// E1 weight converter, GPU entry (spec-e1.md section 3.4). Own code. One thread = one 72-byte B sub-tile.
// e1_conv_b: up to 3 ROCmFP4 tensors (device pointers to their row 0, rows back to back) -> the XF B stream for the
// fused N range, written into B (device pointer, 4-byte aligned, N * K * 9 / 8 bytes). Returns hipErrorInvalidValue on
// bad arguments (nothing launched). Asynchronous on s.
#include <hip/hip_runtime.h>
#include "e1_conv_core.h"
#include "e1_conv.h"

namespace {
__global__ void e1_conv_kernel(E1ConvArgs a, uint8_t *__restrict__ B) {
    const int KB = a.K / 8;
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (int64_t) (a.N / 8) * KB) return;
    e1_conv_subtile(a, (int) (id / KB), (int) (id % KB), B);
}
}  // namespace

extern "C" hipError_t e1_conv_b(const E1ConvArgs *args, uint8_t *B, hipStream_t s) {
    if (!args || !B || ((uintptr_t) B % 4) != 0 || !e1_conv_args_ok(*args)) return hipErrorInvalidValue;
    const int64_t n = (int64_t) (args->N / 8) * (args->K / 8);
    const int tpb = 256;
    hipLaunchKernelGGL(e1_conv_kernel, dim3((unsigned) ((n + tpb - 1) / tpb)), dim3(tpb), 0, s, *args, B);
    return hipGetLastError();
}
