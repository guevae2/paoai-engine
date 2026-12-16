#pragma once

// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// Phase TG-2 (TG2-L3a): Deterministic, zero-atomic, hipGraph-safe sketched MTP draft head
// with exact ROCmFP4 / ROCmFP4_FAST top-candidate rescoring.
// Controlled by PAOAI_SKETCH_HEAD:
//   0 (default, unset): off (exact unmodified mul_mat path)
//   1: 1-bit sign + per-128 fp16 magnitude sketch -> exact top-4/128 (3.125%) RF4 rescore
//   2: 2-bit 4-level {-3,-1,+1,+3} + per-64 fp16 sketch -> exact top-4/128 RF4 rescore
// Optional PAOAI_SKETCH_HEAD_TOPK (default 4, range 2..8): candidates selected per 128-row block.
// Optional PAOAI_SKETCH_HEAD_ALL=1: enable for unit tests regardless of tensor name prefix.

#include "common.cuh"
#include "vecdotq.cuh"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <type_traits>
#include <unordered_map>

static inline int paoai_sketch_head_mode() {
    static const int v = []() -> int {
        const char * e = getenv("PAOAI_SKETCH_HEAD");
        if (e == nullptr || e[0] == '\0') {
            return 0;
        }
        int r = atoi(e);
        if (r < 0 || r > 2) {
            GGML_ABORT("PAOAI_SKETCH_HEAD must be 0, 1, or 2 (got '%s')", e);
        }
        return r;
    }();
    return v;
}

static inline int paoai_sketch_head_topk() {
    static const int v = []() -> int {
        const char * e = getenv("PAOAI_SKETCH_HEAD_TOPK");
        if (e == nullptr || e[0] == '\0') {
            return 4;
        }
        int r = atoi(e);
        if (r < 2 || r > 8) {
            GGML_ABORT("PAOAI_SKETCH_HEAD_TOPK must be in 2..8 (got '%s')", e);
        }
        return r;
    }();
    return v;
}

static inline bool paoai_sketch_head_all_on() {
    static const bool v = []() -> bool {
        const char * e = getenv("PAOAI_SKETCH_HEAD_ALL");
        return e != nullptr && strcmp(e, "1") == 0;
    }();
    return v;
}

// Transposed 32-row-coalesced sketch layout:
// Row blocks rb = row / 32, lane = row % 32.
// Mode 1 (group size 128 = 4 words of 32 bits):
//   bits[(rb * G128 + g) * 4 * 32 + w * 32 + lane] -> uint32_t (bit b = 1 iff w < 0)
//   scales[(rb * G128 + g) * 32 + lane]           -> half (mean |w| across 128 elements)
// Mode 2 (group size 64 = 4 words of 16x2-bit codes):
//   bits[(rb * G64 + g) * 4 * 32 + w * 32 + lane]  -> uint32_t (2-bit code c in {0,1,2,3} -> (2*c - 3))
//   scales[(rb * G64 + g) * 32 + lane]             -> half ((max |w|) / 3.0f, or step scale for {-3,-1,1,3})

template <ggml_type WTYPE, int MODE>
__global__ void paoai_sketch_build_cuda(
        const void * __restrict__ src0,
        uint32_t * __restrict__ bits_out,
        half * __restrict__ scales_out,
        const int64_t K,
        const int64_t N,
        const size_t  nb1) {
    constexpr int GRP = (MODE == 1) ? 128 : 64;
    const int64_t G   = K / GRP;
    const int row     = blockIdx.x * blockDim.x + threadIdx.x;
    const int rb      = row / 32;
    const int lane    = row % 32;
    if (row >= N) {
        return;
    }

    const uint8_t * row_ptr = (const uint8_t *) src0 + (size_t) row * nb1;

    for (int64_t g = 0; g < G; ++g) {
        const size_t s_idx  = ((size_t) rb * G + g) * 32 + lane;
        const size_t b_base = (((size_t) rb * G + g) * 4) * 32 + lane;
        const int64_t blk0  = g * (GRP / 32);

        if constexpr (MODE == 1) {
            float abs_sum = 0.0f;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint32_t mask = 0;
                if constexpr (WTYPE == GGML_TYPE_Q4_0_ROCMFP4_FAST) {
                    const block_rocmfp4_fast_cuda * blk = (const block_rocmfp4_fast_cuda *) row_ptr + blk0 + b;
                    const float d = rocmfp4_scale_decode(blk->e);
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t byte = blk->qs[i];
                        const float v0 = d * (float) kvalues_rocmfp4[byte & 0x0F];
                        const float v1 = d * (float) kvalues_rocmfp4[byte >> 4];
                        if (v0 < 0.0f) mask |= (1u << i);
                        if (v1 < 0.0f) mask |= (1u << (i + 16));
                        abs_sum += fabsf(v0) + fabsf(v1);
                    }
                } else {
                    const block_rocmfp4_cuda * blk = (const block_rocmfp4_cuda *) row_ptr + blk0 + b;
                    const float d0 = rocmfp4_scale_decode(blk->e[0]);
                    const float d1 = rocmfp4_scale_decode(blk->e[1]);
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t byte = blk->qs[i];
                        const float v0 = d0 * (float) kvalues_rocmfp4[byte & 0x0F];
                        const float v1 = d1 * (float) kvalues_rocmfp4[byte >> 4];
                        if (v0 < 0.0f) mask |= (1u << i);
                        if (v1 < 0.0f) mask |= (1u << (i + 16));
                        abs_sum += fabsf(v0) + fabsf(v1);
                    }
                }
                bits_out[b_base + (size_t) b * 32] = mask;
            }
            scales_out[s_idx] = __float2half(abs_sum * (1.0f / 128.0f));
        } else {
            float wvals[64];
            float abs_sum = 0.0f;
            float abs_max = 0.0f;
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                if constexpr (WTYPE == GGML_TYPE_Q4_0_ROCMFP4_FAST) {
                    const block_rocmfp4_fast_cuda * blk = (const block_rocmfp4_fast_cuda *) row_ptr + blk0 + b;
                    const float d = rocmfp4_scale_decode(blk->e);
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t byte = blk->qs[i];
                        const float v0 = d * (float) kvalues_rocmfp4[byte & 0x0F];
                        const float v1 = d * (float) kvalues_rocmfp4[byte >> 4];
                        wvals[b * 32 + i]      = v0;
                        wvals[b * 32 + i + 16] = v1;
                        const float av0 = fabsf(v0);
                        const float av1 = fabsf(v1);
                        abs_sum += av0 + av1;
                        abs_max = fmaxf(abs_max, fmaxf(av0, av1));
                    }
                } else {
                    const block_rocmfp4_cuda * blk = (const block_rocmfp4_cuda *) row_ptr + blk0 + b;
                    const float d0 = rocmfp4_scale_decode(blk->e[0]);
                    const float d1 = rocmfp4_scale_decode(blk->e[1]);
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t byte = blk->qs[i];
                        const float v0 = d0 * (float) kvalues_rocmfp4[byte & 0x0F];
                        const float v1 = d1 * (float) kvalues_rocmfp4[byte >> 4];
                        wvals[b * 32 + i]      = v0;
                        wvals[b * 32 + i + 16] = v1;
                        const float av0 = fabsf(v0);
                        const float av1 = fabsf(v1);
                        abs_sum += av0 + av1;
                        abs_max = fmaxf(abs_max, fmaxf(av0, av1));
                    }
                }
            }
            // 2-bit symmetric Lloyd-Max on Gaussian weights: levels {-3, -1, +1, +3} * step_s
            // Approximate optimal step_s ~ 0.453 * rms (or ~ 0.568 * mean_abs, clipped cleanly against abs_max/3.5).
            const float step_s = fmaxf(abs_sum * (0.568f / 64.0f), abs_max * 0.25f);
            const float inv_2s = (step_s > 0.0f) ? (1.0f / (2.0f * step_s)) : 0.0f;
            scales_out[s_idx] = __float2half(step_s);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t mask = 0;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const float x = wvals[w * 16 + k];
                    uint32_t code;
                    if (x < 0.0f) {
                        code = (-x * inv_2s > 1.0f) ? 0u : 1u; // -3 or -1
                    } else {
                        code = (x * inv_2s > 1.0f) ? 3u : 2u;  // +3 or +1
                    }
                    mask |= (code << (2 * k));
                }
                bits_out[b_base + (size_t) w * 32] = mask;
            }
        }
    }
}

template <int MODE, int TOPK>
__global__ void __launch_bounds__(128, 1)
paoai_sketch_pass1_cuda(
        const uint32_t * __restrict__ bits_in,
        const half * __restrict__ scales_in,
        const float * __restrict__ y_in,
        float * __restrict__ dst,
        int32_t * __restrict__ cand_ids,
        const int64_t K,
        const int64_t N) {
    constexpr int GRP = (MODE == 1) ? 128 : 64;
    const int64_t G   = K / GRP;

    extern __shared__ float sh_mem[];
    // Store y in float32 in LDS for zero bank conflicts on uniform lane reads
    float * sh_y = sh_mem; // [K] floats (<= 20 KB for K=5120)
    float * sh_scores = sh_mem + K; // [128] floats (512 B)

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31

    for (int i = tid; i < (int) K; i += 128) {
        sh_y[i] = y_in[i];
    }
    __syncthreads();

    const int row = blockIdx.x * 128 + tid;
    const int rb  = row >> 5;
    float acc = 0.0f;

    if (row < N) {
        const size_t s_base = (size_t) rb * G * 32 + lane;
        const size_t b_base = (size_t) rb * G * 4 * 32 + lane;
        for (int64_t g = 0; g < G; ++g) {
            const float s = __half2float(scales_in[s_base + g * 32]);
            const float * yg = sh_y + g * GRP;
            float gsum = 0.0f;
            const size_t boff = b_base + g * 4 * 32;
            if constexpr (MODE == 1) {
                const uint32_t w0 = bits_in[boff + 0 * 32];
                const uint32_t w1 = bits_in[boff + 1 * 32];
                const uint32_t w2 = bits_in[boff + 2 * 32];
                const uint32_t w3 = bits_in[boff + 3 * 32];
#pragma unroll
                for (int bit = 0; bit < 32; ++bit) {
                    gsum += __uint_as_float(__float_as_uint(yg[0 + bit])  ^ ((w0 >> bit) << 31));
                    gsum += __uint_as_float(__float_as_uint(yg[32 + bit]) ^ ((w1 >> bit) << 31));
                    gsum += __uint_as_float(__float_as_uint(yg[64 + bit]) ^ ((w2 >> bit) << 31));
                    gsum += __uint_as_float(__float_as_uint(yg[96 + bit]) ^ ((w3 >> bit) << 31));
                }
            } else {
                const uint32_t w0 = bits_in[boff + 0 * 32];
                const uint32_t w1 = bits_in[boff + 1 * 32];
                const uint32_t w2 = bits_in[boff + 2 * 32];
                const uint32_t w3 = bits_in[boff + 3 * 32];
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const float c0 = (float) ((int) ((w0 >> (2 * k)) & 3u) * 2 - 3);
                    const float c1 = (float) ((int) ((w1 >> (2 * k)) & 3u) * 2 - 3);
                    const float c2 = (float) ((int) ((w2 >> (2 * k)) & 3u) * 2 - 3);
                    const float c3 = (float) ((int) ((w3 >> (2 * k)) & 3u) * 2 - 3);
                    gsum = fmaf(c0, yg[0 + k],  gsum);
                    gsum = fmaf(c1, yg[16 + k], gsum);
                    gsum = fmaf(c2, yg[32 + k], gsum);
                    gsum = fmaf(c3, yg[48 + k], gsum);
                }
            }
            acc = fmaf(s, gsum, acc);
        }
        sh_scores[tid] = acc;
        dst[row] = -INFINITY;
    } else {
        sh_scores[tid] = -INFINITY;
    }
    __syncthreads();

    // Deterministic top-TOPK selection across the 128 block scores (warp 0 reduces using warp_size=32).
    // Strictly single-winner tie-break by smaller row index (strict > when comparing higher index).
    if (warp == 0) {
        float s0 = sh_scores[lane];
        float s1 = sh_scores[lane + 32];
        float s2 = sh_scores[lane + 64];
        float s3 = sh_scores[lane + 96];
        int i0 = lane;
        int i1 = lane + 32;
        int i2 = lane + 64;
        int i3 = lane + 96;

        for (int k = 0; k < TOPK; ++k) {
            float best_s = s0;
            int   best_i = i0;
            if (s1 > best_s) { best_s = s1; best_i = i1; }
            if (s2 > best_s) { best_s = s2; best_i = i2; }
            if (s3 > best_s) { best_s = s3; best_i = i3; }

#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float os = __shfl_xor_sync(0xffffffff, best_s, off, 32);
                const int   oi = __shfl_xor_sync(0xffffffff, best_i, off, 32);
                if (os > best_s || (os == best_s && oi < best_i)) {
                    best_s = os;
                    best_i = oi;
                }
            }

            if (lane == 0) {
                const int global_row = blockIdx.x * 128 + best_i;
                cand_ids[blockIdx.x * TOPK + k] = (global_row < N) ? global_row : (int) (N - 1);
            }
            if (best_i == i0) s0 = -INFINITY;
            if (best_i == i1) s1 = -INFINITY;
            if (best_i == i2) s2 = -INFINITY;
            if (best_i == i3) s3 = -INFINITY;
        }
    }
}

template <ggml_type WTYPE, int NWARPS = 4>
__global__ void __launch_bounds__(NWARPS * 32, 1)
paoai_sketch_rescore_rf4_cuda(
        const void * __restrict__ vx,
        const float * __restrict__ y,
        const int32_t * __restrict__ cand_ids,
        float * __restrict__ dst,
        const int64_t ncols_x,
        const int64_t nrows_x,
        const uint32_t stride_row_x,
        const int n_cand) {
    constexpr int qk = 32;
    constexpr int qi = 8;
    constexpr int vdr = VDR_ROCMFP4_Q8_1_MMVQ; // 2
    constexpr int blocks_per_iter = vdr * 32 / qi; // 8

    extern __shared__ char sketch_q8_smem[];
    block_q8_1 * y_q8 = (block_q8_1 *) sketch_q8_smem;

    const int lane = threadIdx.x;
    const int tid  = 32 * threadIdx.y + lane;
    const int nby  = (int) (ncols_x / QK8_1);

    for (int i = tid; i < 4 * nby; i += NWARPS * 32) {
        const int ib  = i >> 2;
        const int sub = i & 3;
        const float4 * yv = (const float4 *) (y + ib * QK8_1 + sub * 8);
        const float4 v0 = yv[0];
        const float4 v1 = yv[1];
        const float v[8] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w };

        float amax = fabsf(v[0]);
#pragma unroll
        for (int k = 1; k < 8; ++k) {
            amax = fmaxf(amax, fabsf(v[k]));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1, 32));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2, 32));

        const float d = amax / 127.0f;
        int q[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int8_t qk8 = amax == 0.0f ? 0 : (int8_t) roundf(v[k] / d);
            q[k] = (int) qk8 & 0xff;
        }
        int * qs = (int *) y_q8[ib].qs;
        qs[2 * sub + 0] = q[0] | (q[1] << 8) | (q[2] << 16) | (q[3] << 24);
        qs[2 * sub + 1] = q[4] | (q[5] << 8) | (q[6] << 16) | (q[7] << 24);
        if (sub == 0) {
            y_q8[ib].ds = make_half2(d, 0.0f);
        }
    }
    __syncthreads();

    const int cid = blockIdx.x * NWARPS + threadIdx.y;
    if (cid >= n_cand) {
        return;
    }
    const int row = cand_ids[cid];
    if (row < 0 || row >= nrows_x) {
        return;
    }

    const int blocks_per_row_x = (int) (ncols_x / qk);
    const int kbx_offset = row * (int) stride_row_x;
    const int kqs  = vdr * (lane % (qi / vdr));
    const int kbx0 = lane / (qi / vdr);

    float tmp = 0.0f;
    for (int kbx = kbx0; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        if constexpr (WTYPE == GGML_TYPE_Q4_0_ROCMFP4_FAST) {
            tmp += vec_dot_rocmfp4_fast_q8_1(vx, &y_q8[kbx], kbx_offset + kbx, kqs);
        } else {
            tmp += vec_dot_rocmfp4_q8_1(vx, &y_q8[kbx], kbx_offset + kbx, kqs);
        }
    }
    tmp = warp_reduce_sum<32>(tmp);
    if (lane == 0) {
        dst[row] = tmp;
    }
}

struct paoai_sketch_entry {
    uint32_t * bits_d     = nullptr;
    half *     scales_d   = nullptr;
    int32_t *  cand_ids_d = nullptr;
    int64_t    K          = 0;
    int64_t    N          = 0;
    size_t     nb1        = 0;
    int        mode       = 0;
    int        topk       = 4;
    ggml_type  type       = GGML_TYPE_COUNT;

    ~paoai_sketch_entry() {
        if (bits_d)     { auto err_ = cudaFree(bits_d); (void) err_; }
        if (scales_d)   { auto err_ = cudaFree(scales_d); (void) err_; }
        if (cand_ids_d) { auto err_ = cudaFree(cand_ids_d); (void) err_; }
    }
};

struct paoai_sketch_key {
    const void * ptr;
    int64_t      K;
    int64_t      N;
    int          mode;
    int          topk;
    bool operator==(const paoai_sketch_key & o) const {
        return ptr == o.ptr && K == o.K && N == o.N && mode == o.mode && topk == o.topk;
    }
};

struct paoai_sketch_key_hash {
    size_t operator()(const paoai_sketch_key & k) const {
        size_t h = (size_t) k.ptr;
        h ^= (size_t) k.K * 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= (size_t) k.N * 0xbf58476d1ce4e5b9ull + (h << 6) + (h >> 2);
        h ^= (size_t) ((k.mode << 4) | k.topk);
        return h;
    }
};

static inline std::unordered_map<paoai_sketch_key, std::unique_ptr<paoai_sketch_entry>, paoai_sketch_key_hash> & paoai_sketch_cache() {
    static std::unordered_map<paoai_sketch_key, std::unique_ptr<paoai_sketch_entry>, paoai_sketch_key_hash> m;
    return m;
}

static inline std::mutex & paoai_sketch_mtx() {
    static std::mutex mtx;
    return mtx;
}

static inline bool paoai_try_sketch_head_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int mode = paoai_sketch_head_mode();
    if (mode <= 0) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_AMD(ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    if (!src0 || !src1 || dst->src[2] != nullptr) {
        return false;
    }
    if (src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        src0->ne[2] != 1 || src0->ne[3] != 1 ||
        src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q4_0_ROCMFP4_FAST && src0->type != GGML_TYPE_Q4_0_ROCMFP4) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    if (K < 128 || K % 128 != 0 || N < 16384 || K > 8192) {
        return false;
    }
    const bool name_ok = paoai_sketch_head_all_on() ||
        (src0->name[0] != '\0' && strncmp(src0->name, "mtp_draft_head_", 15) == 0);
    if (!name_ok) {
        return false;
    }

    const int topk = paoai_sketch_head_topk();
    const paoai_sketch_key key{ src0->data, K, N, mode, topk };
    paoai_sketch_entry * entry = nullptr;
    {
        std::lock_guard<std::mutex> lk(paoai_sketch_mtx());
        auto & cache = paoai_sketch_cache();
        auto it = cache.find(key);
        if (it != cache.end()) {
            entry = it->second.get();
        } else {
            cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(ctx.stream(), &cap_status) == cudaSuccess &&
                    cap_status != cudaStreamCaptureStatusNone) {
                return false;
            }
            auto e = std::make_unique<paoai_sketch_entry>();
            e->K = K;
            e->N = N;
            e->nb1 = src0->nb[1];
            e->mode = mode;
            e->topk = topk;
            e->type = src0->type;

            const int64_t n_rb   = (N + 31) / 32;
            const int64_t grp    = (mode == 1) ? 128 : 64;
            const int64_t G      = K / grp;
            const int64_t n_blks = (N + 127) / 128;
            const size_t bits_bytes   = (size_t) n_rb * G * 4 * 32 * sizeof(uint32_t);
            const size_t scales_bytes = (size_t) n_rb * G * 32 * sizeof(half);
            const size_t cand_bytes   = (size_t) n_blks * topk * sizeof(int32_t);

            CUDA_CHECK(cudaMalloc(&e->bits_d, bits_bytes));
            CUDA_CHECK(cudaMalloc(&e->scales_d, scales_bytes));
            CUDA_CHECK(cudaMalloc(&e->cand_ids_d, cand_bytes));

            const dim3 bgrid((unsigned) ((N + 255) / 256), 1, 1);
            const dim3 bblock(256, 1, 1);
            if (src0->type == GGML_TYPE_Q4_0_ROCMFP4_FAST) {
                if (mode == 1) {
                    paoai_sketch_build_cuda<GGML_TYPE_Q4_0_ROCMFP4_FAST, 1><<<bgrid, bblock, 0, ctx.stream()>>>(
                        src0->data, e->bits_d, e->scales_d, K, N, src0->nb[1]);
                } else {
                    paoai_sketch_build_cuda<GGML_TYPE_Q4_0_ROCMFP4_FAST, 2><<<bgrid, bblock, 0, ctx.stream()>>>(
                        src0->data, e->bits_d, e->scales_d, K, N, src0->nb[1]);
                }
            } else {
                if (mode == 1) {
                    paoai_sketch_build_cuda<GGML_TYPE_Q4_0_ROCMFP4, 1><<<bgrid, bblock, 0, ctx.stream()>>>(
                        src0->data, e->bits_d, e->scales_d, K, N, src0->nb[1]);
                } else {
                    paoai_sketch_build_cuda<GGML_TYPE_Q4_0_ROCMFP4, 2><<<bgrid, bblock, 0, ctx.stream()>>>(
                        src0->data, e->bits_d, e->scales_d, K, N, src0->nb[1]);
                }
            }
            CUDA_CHECK(cudaGetLastError());
            fprintf(stderr, "PaoAI SKETCH_HEAD: built mode=%d topk=%d type=%s K=%lld N=%lld (sketch=%.2f MiB)\n",
                    mode, topk, ggml_type_name(src0->type), (long long) K, (long long) N,
                    (double) (bits_bytes + scales_bytes) / 1048576.0);
            entry = e.get();
            cache.emplace(key, std::move(e));
        }
    }

    const int n_blks = (int) ((N + 127) / 128);
    const int n_cand = n_blks * topk;
    const size_t sh_p1 = (size_t) (K + 128) * sizeof(float);
    const dim3 p1_grid((unsigned) n_blks, 1, 1);
    const dim3 p1_block(128, 1, 1);

    auto launch_p1 = [&](auto mode_tag, auto topk_tag) {
        constexpr int M  = decltype(mode_tag)::value;
        constexpr int TK = decltype(topk_tag)::value;
        paoai_sketch_pass1_cuda<M, TK><<<p1_grid, p1_block, sh_p1, ctx.stream()>>>(
            entry->bits_d, entry->scales_d, (const float *) src1->data, (float *) dst->data, entry->cand_ids_d, K, N);
    };
    auto dispatch_topk = [&](auto mode_tag) {
        switch (topk) {
            case 2: launch_p1(mode_tag, std::integral_constant<int, 2>{}); break;
            case 3: launch_p1(mode_tag, std::integral_constant<int, 3>{}); break;
            case 4: launch_p1(mode_tag, std::integral_constant<int, 4>{}); break;
            case 5: launch_p1(mode_tag, std::integral_constant<int, 5>{}); break;
            case 6: launch_p1(mode_tag, std::integral_constant<int, 6>{}); break;
            case 7: launch_p1(mode_tag, std::integral_constant<int, 7>{}); break;
            case 8: launch_p1(mode_tag, std::integral_constant<int, 8>{}); break;
            default: launch_p1(mode_tag, std::integral_constant<int, 4>{}); break;
        }
    };
    if (mode == 1) dispatch_topk(std::integral_constant<int, 1>{});
    else           dispatch_topk(std::integral_constant<int, 2>{});

    const int nwarps = 4;
    const dim3 p2_grid((unsigned) ((n_cand + nwarps - 1) / nwarps), 1, 1);
    const dim3 p2_block(32, nwarps, 1);
    const size_t sh_p2 = (size_t) (K / QK8_1) * sizeof(block_q8_1);
    const uint32_t stride_row_x = (uint32_t) (src0->nb[1] / ggml_type_size(src0->type));

    if (src0->type == GGML_TYPE_Q4_0_ROCMFP4_FAST) {
        paoai_sketch_rescore_rf4_cuda<GGML_TYPE_Q4_0_ROCMFP4_FAST, nwarps><<<p2_grid, p2_block, sh_p2, ctx.stream()>>>(
            src0->data, (const float *) src1->data, entry->cand_ids_d, (float *) dst->data, K, N, stride_row_x, n_cand);
    } else {
        paoai_sketch_rescore_rf4_cuda<GGML_TYPE_Q4_0_ROCMFP4, nwarps><<<p2_grid, p2_block, sh_p2, ctx.stream()>>>(
            src0->data, (const float *) src1->data, entry->cand_ids_d, (float *) dst->data, K, N, stride_row_x, n_cand);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
