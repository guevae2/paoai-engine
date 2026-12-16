#pragma once
#include "ggml-common.h"

typedef short qd_half16 __attribute__((ext_vector_type(16)));
typedef float qd_float8 __attribute__((ext_vector_type(8)));
typedef _Float16 qd_f16x2 __attribute__((ext_vector_type(2)));

static __device__ __forceinline__ void qd_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

static __device__ __forceinline__ qd_half16 qd_dequant_q8_16(const char * qs_ptr, const _Float16 d) {
    uint32_t w0, w1, w2, w3;
    memcpy(&w0, qs_ptr + 0,  4);
    memcpy(&w1, qs_ptr + 4,  4);
    memcpy(&w2, qs_ptr + 8,  4);
    memcpy(&w3, qs_ptr + 12, 4);
    const qd_f16x2 dv = { d, d };
    uint32_t out[8];
    auto cvt4 = [&](uint32_t w, uint32_t & o0, uint32_t & o1) {
        const int8_t b0 = (int8_t) (w & 0xffu);
        const int8_t b1 = (int8_t) ((w >> 8) & 0xffu);
        const int8_t b2 = (int8_t) ((w >> 16) & 0xffu);
        const int8_t b3 = (int8_t) ((w >> 24) & 0xffu);
        const qd_f16x2 h01 = (qd_f16x2){ (_Float16) b0, (_Float16) b1 } * dv;
        const qd_f16x2 h23 = (qd_f16x2){ (_Float16) b2, (_Float16) b3 } * dv;
        o0 = __builtin_bit_cast(uint32_t, h01);
        o1 = __builtin_bit_cast(uint32_t, h23);
    };
    cvt4(w0, out[0], out[1]);
    cvt4(w1, out[2], out[3]);
    cvt4(w2, out[4], out[5]);
    cvt4(w3, out[6], out[7]);
    return __builtin_bit_cast(qd_half16, out);
}

template<int GQA, bool IS_Q8 = false, bool FAST_V2 = false, bool DENSE = false>
static __global__ __launch_bounds__(256) void qsa_decode_wmma_partial(
        const char * q, const char * k, const char * v, const char * mask, const char * ids,
        size_t q1, size_t q2, size_t k1, size_t k2, size_t v1, size_t v2, size_t m1, size_t i1,
        int nk, int ns, int nh, int splits, int chunk, float scale, float * partial) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    NO_DEVICE_CODE;
#else
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, r = lane & 15, hi = lane >> 4;
    const int kvh = blockIdx.x, query = blockIdx.y, split = blockIdx.z;
    const int * ir = DENSE ? nullptr : (const int *) (ids + query*i1);
    const half * mr = mask ? (const half *) (mask + query*m1) : nullptr;
    union QdShared {
        uint16_t query_stage[8][16][32];
        float4   scores[8][64];
        uint16_t v_stage[8][16][34];
    };
    __shared__ __align__(16) QdShared shared;
    __shared__ __align__(16) uint16_t probabilities[16][16];
    __shared__ float alpha_s[16];
    auto sync_lds = [&]() {
        if constexpr (FAST_V2 || IS_Q8) { qd_lds_barrier(); }
        else { __syncthreads(); }
    };
    auto fast_exp2 = [&](float x) -> float {
        if constexpr (FAST_V2 || IS_Q8) { return __builtin_amdgcn_exp2f(x); }
        else { return exp2f(x); }
    };

    qd_half16 qf[2];
    const _Float16 hs = (_Float16) scale;
    for (int j = lane; j < 16*32; j += 32) {
        const int head = j/32, d = j%32;
        const float value = head < GQA ? *(const float *) (q + (size_t)query*q1 + (size_t)(kvh*GQA+head)*q2 + (w*32+d)*4) : 0.0f;
        shared.query_stage[w][head][d] = __builtin_bit_cast(uint16_t, (_Float16)value*hs);
    }
    sync_lds();
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const uint16_t * src = &shared.query_stage[w][r][t*16];
        qf[t] = __builtin_bit_cast(qd_half16, (uint4[2]){*(const uint4 *)src, *(const uint4 *)(src+8)});
    }
    sync_lds();
    qd_float8 output[2] = {};
    float maximum = -INFINITY, normalizer = 0.0f;
    const int begin = split*chunk, end = min(ns, begin+chunk);
    for (int start = begin; start < end; start += 16) {
        int keys[16];
        bool any_valid = false;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            int key = start+j < end ? (DENSE ? (start+j) : ir[start+j]) : -1;
            if (key < 0 || key >= nk || (mr && __half2float(mr[key]) == -INFINITY)) { key = -1; }
            else { any_valid = true; }
            keys[j] = key;
        }
        if constexpr (DENSE) {
            if (!any_valid) { continue; }
        }
        qd_float8 scores = {};
        if constexpr (IS_Q8) {
            const int key = keys[r];
            qd_half16 kf0 = {}, kf1 = {};
            if (key >= 0 && key < nk) {
                const char * bp = k + (size_t)key*k1 + (size_t)kvh*k2 + (size_t)w * sizeof(block_q8_0);
                uint16_t db; memcpy(&db, bp, 2);
                const _Float16 d = __builtin_bit_cast(_Float16, db);
                kf0 = qd_dequant_q8_16(bp + 2,      d);
                kf1 = qd_dequant_q8_16(bp + 2 + 16, d);
            }
            scores = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf0, qf[0], scores);
            scores = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf1, qf[1], scores);
        } else {
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                qd_half16 kf = {};
                const int key = keys[r];
                if (key >= 0 && key < nk) {
                    const uint16_t * src = (const uint16_t *) (k + (size_t)key*k1 + (size_t)kvh*k2) + 32*w+16*t;
                    kf = __builtin_bit_cast(qd_half16, (uint4[2]){*(const uint4 *)src, *(const uint4 *)(src+8)});
                }
                scores = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qf[t], scores);
            }
        }
        shared.scores[w][lane*2]   = make_float4(scores[0],scores[1],scores[2],scores[3]);
        shared.scores[w][lane*2+1] = make_float4(scores[4],scores[5],scores[6],scores[7]);
        sync_lds();
        if (w == 0) {
            float score[8] = {};
#pragma unroll
            for (int w2 = 0; w2 < 8; ++w2) {
                const float4 a = shared.scores[w2][lane*2], b = shared.scores[w2][lane*2+1];
                score[0] += a.x; score[1] += a.y; score[2] += a.z; score[3] += a.w;
                score[4] += b.x; score[5] += b.y; score[6] += b.z; score[7] += b.w;
            }
            float local = -INFINITY;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int key = keys[2*e+hi];
                if (key < 0) { score[e] = -INFINITY; }
                else if (mr) { score[e] += __half2float(mr[key]); }
                local = fmaxf(local,score[e]);
            }
            local = fmaxf(local,__shfl_xor(local,16));
            const float next = fmaxf(maximum,local);
            const float alpha = next == -INFINITY ? 1.0f : fast_exp2((maximum-next)*1.4426950408889634f);
            float sum = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float p = next == -INFINITY ? 0.0f : fast_exp2((score[e]-next)*1.4426950408889634f);
                sum += p;
                probabilities[r][2*e+hi] = __builtin_bit_cast(uint16_t,(_Float16)p);
            }
            sum += __shfl_xor(sum,16);
            normalizer = normalizer*alpha+sum;
            maximum = next;
            if (hi == 0) { alpha_s[r] = alpha; }
        }
        sync_lds();
        const float alpha = alpha_s[r];
        const qd_half16 pf = __builtin_bit_cast(qd_half16, (uint4[2]){
            *(const uint4 *)&probabilities[r][0], *(const uint4 *)&probabilities[r][8]});
        if constexpr (IS_Q8) {
            const int key = keys[r];
            qd_half16 vr = {};
            if (key >= 0 && key < nk) {
                const char * bp = v + (size_t)key*v1 + (size_t)kvh*v2 + (size_t)w * sizeof(block_q8_0);
                uint16_t db; memcpy(&db, bp, 2);
                const _Float16 d = __builtin_bit_cast(_Float16, db);
                vr = qd_dequant_q8_16(bp + 2 + 16*hi, d);
            }
            uint4 vr4[2];
            memcpy(vr4, &vr, 32);
            *reinterpret_cast<uint4 *>(&shared.v_stage[w][r][16*hi + 0]) = vr4[0];
            *reinterpret_cast<uint4 *>(&shared.v_stage[w][r][16*hi + 8]) = vr4[1];
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint16_t values[16];
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    values[j] = shared.v_stage[w][j][16*t + r];
                }
                const qd_half16 vf = __builtin_bit_cast(qd_half16, values);
#pragma unroll
                for (int e = 0; e < 8; ++e) { output[t][e] *= alpha; }
                output[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf, pf, output[t]);
            }
        } else {
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint16_t values[16];
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int key = keys[j];
                    values[j] = key >= 0 && key < nk ? *((const uint16_t *)(v+(size_t)key*v1+(size_t)kvh*v2)+32*w+16*t+r) : 0;
                }
                const qd_half16 vf = __builtin_bit_cast(qd_half16,values);
#pragma unroll
                for (int e = 0; e < 8; ++e) { output[t][e] *= alpha; }
                output[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf,pf,output[t]);
            }
        }
        sync_lds();
    }
    if (r < GQA) {
        float * dst = partial + ((size_t(query)*nh+kvh*GQA+r)*splits+split)*258;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
#pragma unroll
            for (int e = 0; e < 8; ++e) { dst[32*w+16*t+2*e+hi] = output[t][e]; }
        }
        if (w == 0 && hi == 0) { dst[256] = maximum; dst[257] = normalizer; }
    }
#endif
}
