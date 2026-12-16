// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// E1 weight converter, public API (spec-e1.md section 3.4). Own code.
#pragma once
#include <hip/hip_runtime.h>
#include "e1_conv_core.h"

#ifdef __cplusplus
extern "C" {
#endif
hipError_t e1_conv_b(const E1ConvArgs *args, uint8_t *B, hipStream_t s);
#ifdef __cplusplus
}
#endif
