#include "qsa-decode.cuh"
#if defined(GGML_USE_HIP)
#include "qsa-decode-wmma.cuh"
#include <cstdlib>

static inline int pao_35b_qsa_v2_mode() {
    static const int v = getenv("PAOAI_35B_QSA_V2") ? atoi(getenv("PAOAI_35B_QSA_V2")) : 1;
    return v;
}

// PaoAI Phase P16 (BUG-5): zero-scratch FP32-accumulator WMMA dense FA for D=256 GQA=8 T=2..16 (F16 & Q8_0 KV).
// Eliminates SCR=148B MMA_F16 (PM4 fallback=scratch), Q8_0 T=2 vec kcp=0x040a (fallback=encoder),
// 20x Q8_0->F16 KV copies, and FP16 VKQ accumulation drift from fattn-tile.
static inline bool pao_35b_p16_fa_pm4_on() {
    static const bool on = []() {
        const char * e = getenv("PAOAI_35B_P16_FA_PM4");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0; // sealed default ON (=0 rollback)
    }();
    return on;
}

template<bool IS_Q8 = false, bool DENSE = false>
static __global__ __launch_bounds__(128) void qsa_decode_partial(
        const char * q, const char * k, const char * v, const char * mask, const char * ids,
        size_t q1, size_t q2, size_t k1, size_t k2, size_t v1, size_t v2, size_t m1, size_t i1,
        int nk, int ns, int nh, int gqa, int splits, int chunk, float scale, float * partial) {
    const int head = blockIdx.x, query = blockIdx.y, split = blockIdx.z;
    const int kv_head = head / gqa;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float * qr = (const float *) (q + query*q1 + head*q2);
    const half * mr = mask ? (const half *) (mask + query*m1) : nullptr;
    const int * ir = DENSE ? nullptr : (const int *) (ids + query*i1);
    float qv[8], acc[8] = {};
#pragma unroll
    for (int d = 0; d < 8; ++d) { qv[d] = qr[lane + d*32]; }
    float mx = -INFINITY, sum = 0.0f;
    const int begin = split*chunk, end = min(ns, begin + chunk);
    for (int i = begin + warp; i < end; i += 4) {
        const int key = DENSE ? i : ir[i];
        if (key < 0 || key >= nk) { continue; }
        const float bias = mr ? __half2float(mr[key]) : 0.0f;
        if (bias == -INFINITY) { continue; }
        float dot = 0.0f;
        if constexpr (IS_Q8) {
            const char * kr = k + (size_t)key*k1 + (size_t)kv_head*k2;
            const char * vr = v + (size_t)key*v1 + (size_t)kv_head*v2;
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const char * bpk = kr + (size_t)d * sizeof(block_q8_0);
                uint16_t db; memcpy(&db, bpk, 2);
                const float dk = (float) __builtin_bit_cast(_Float16, db);
                const float kv = dk * (float) ((const int8_t *)(bpk + 2))[lane];
                dot = fmaf(qv[d], kv, dot);
            }
#pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) { dot += __shfl_xor_sync(0xffffffff, dot, delta, 32); }
            const float score = dot*scale + bias;
            const float next = fmaxf(mx, score);
            const float alpha = expf(mx - next), weight = expf(score - next);
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const char * bpv = vr + (size_t)d * sizeof(block_q8_0);
                uint16_t db; memcpy(&db, bpv, 2);
                const float dv = (float) __builtin_bit_cast(_Float16, db);
                const float vv = dv * (float) ((const int8_t *)(bpv + 2))[lane];
                acc[d] = acc[d]*alpha + weight*vv;
            }
            sum = sum*alpha + weight;
            mx = next;
        } else {
            const half * kr = (const half *) (k + key*k1 + kv_head*k2);
            const half * vr = (const half *) (v + key*v1 + kv_head*v2);
#pragma unroll
            for (int d = 0; d < 8; ++d) { dot = fmaf(qv[d], __half2float(kr[lane + d*32]), dot); }
#pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) { dot += __shfl_xor_sync(0xffffffff, dot, delta, 32); }
            const float score = dot*scale + bias;
            const float next = fmaxf(mx, score);
            const float alpha = expf(mx - next), weight = expf(score - next);
#pragma unroll
            for (int d = 0; d < 8; ++d) { acc[d] = acc[d]*alpha + weight*__half2float(vr[lane + d*32]); }
            sum = sum*alpha + weight;
            mx = next;
        }
    }
    __shared__ float values[4][256];
    __shared__ float maxima[4], sums[4];
#pragma unroll
    for (int d = 0; d < 8; ++d) { values[warp][lane + d*32] = acc[d]; }
    if (lane == 0) { maxima[warp] = mx; sums[warp] = sum; }
    __syncthreads();
    float maximum = -INFINITY;
#pragma unroll
    for (int w = 0; w < 4; ++w) { maximum = fmaxf(maximum, maxima[w]); }
    float factors[4], total = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        factors[w] = sums[w] > 0.0f ? expf(maxima[w] - maximum) : 0.0f;
        total += factors[w]*sums[w];
    }
    float * dst = partial + ((size_t(query)*nh + head)*splits + split)*258;
    for (int d = threadIdx.x; d < 256; d += 128) {
        float value = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) { value += values[w][d]*factors[w]; }
        dst[d] = value;
    }
    if (threadIdx.x == 0) { dst[256] = maximum; dst[257] = total; }
}

static __global__ __launch_bounds__(256) void qsa_decode_merge(
        const float * partial, float * out, int splits) {
    const int row = blockIdx.x, d = threadIdx.x;
    const float * src = partial + size_t(row)*splits*258;
    float maximum = -INFINITY;
    for (int s = 0; s < splits; ++s) { maximum = fmaxf(maximum, src[s*258 + 256]); }
    float sum = 0.0f, value = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float count = src[s*258 + 257];
        const float factor = count > 0.0f ? expf(src[s*258 + 256] - maximum) : 0.0f;
        value += src[s*258 + d]*factor;
        sum += count*factor;
    }
    out[size_t(row)*256 + d] = sum > 0.0f ? value/sum : 0.0f;
}

bool ggml_cuda_flash_attn_ext_qsa_decode_supported_dev(int device, const ggml_tensor * dst) {
    if (!GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[device].cc)) { return false; }
    const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * m = dst->src[3], * ids = dst->src[5];
    if (!q || !k || !v || dst->src[4] || dst->src[6] || dst->src[7] || ggml_get_op_params_i32(dst, 4) != 0) { return false; }
    const bool dense = (ids == nullptr);
    if (dense && !pao_35b_p16_fa_pm4_on()) { return false; }
    float bias, cap;
    memcpy(&bias, (const char *) dst->op_params + 4, 4);
    memcpy(&cap, (const char *) dst->op_params + 8, 4);
    const bool is_f16 = (k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 && k->nb[0] == 2 && v->nb[0] == 2);
    const bool is_q8  = (pao_35b_qsa_v2_mode() != 0 && k->type == GGML_TYPE_Q8_0 && v->type == GGML_TYPE_Q8_0 &&
                         k->nb[0] == sizeof(block_q8_0) && v->nb[0] == sizeof(block_q8_0));
    if (bias != 0.0f || cap != 0.0f || q->type != GGML_TYPE_F32 || (!is_f16 && !is_q8) ||
        dst->type != GGML_TYPE_F32 ||
        q->ne[0] != 256 || k->ne[0] != 256 || v->ne[0] != 256 ||
        k->ne[1] < 1 || k->ne[1] > 1048576 || v->ne[1] != k->ne[1] ||
        k->ne[2] < 1 || q->ne[2] % k->ne[2] || v->ne[2] != k->ne[2] ||
        q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 ||
        q->nb[0] != 4 || !ggml_is_contiguous(dst)) { return false; }
    if (dense) {
        // Strictly dense 0-2560 context small-batch T=2..16 GQA=8 (leaving T=1 and prefill T>=17 untouched)
        if (q->ne[1] < 2 || q->ne[1] > 16 || k->ne[1] > 2560 ||
            (q->ne[2] / k->ne[2]) != 8 || dst->ne[0] != 256 || dst->ne[1] != q->ne[2] ||
            dst->ne[2] != q->ne[1] || dst->ne[3] != 1) { return false; }
        if (is_f16 && (k->nb[1] % 16 != 0 || k->nb[2] % 16 != 0)) { return false; }
    } else {
        if (q->ne[1] < 1 || q->ne[1] > QSA_DECODE_MAX_QUERIES ||
            ids->type != GGML_TYPE_I32 || ids->nb[0] != 4 ||
            ids->ne[0] < 1 || ids->ne[0] > 2560 || ids->ne[1] < q->ne[1] || ids->ne[2] != 1 || ids->ne[3] != 1) { return false; }
    }
    return !m || (m->type == GGML_TYPE_F16 && m->nb[0] == 2 && m->ne[0] >= k->ne[1] &&
                  m->ne[1] >= q->ne[1] && m->ne[2] == 1 && m->ne[3] == 1);
}

bool ggml_cuda_flash_attn_ext_qsa_decode_supported(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    return ggml_cuda_flash_attn_ext_qsa_decode_supported_dev(ctx.device, dst);
}

static __global__ void qsa_decode_unique_ids(const char * input, size_t stride, int * output, int count, int keys) {
    __shared__ int seen[8192];
    const int tid=threadIdx.x, row=blockIdx.x;
    for (int i=tid;i<8192;i+=blockDim.x) seen[i]=-1;
    __syncthreads();
    const auto * src=reinterpret_cast<const int *>(input+size_t(row)*stride);
    int * dst=output+size_t(row)*count;
    for (int j=tid;j<count;j+=blockDim.x) {
        const int key=src[j];
        dst[j]=-1;
        if (key<0 || key>=keys) continue;
        unsigned slot=(unsigned(key)*2654435761u)&8191u;
        while (true) {
            const int old=atomicCAS(seen+slot,-1,key);
            if (old==-1) { dst[j]=key; break; }
            if (old==key) break;
            slot=(slot+1)&8191u;
        }
    }
}

void ggml_cuda_flash_attn_ext_qsa_decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * m = dst->src[3], * ids = dst->src[5];
    const bool dense   = (ids == nullptr);
    const bool is_q8   = (k->type == GGML_TYPE_Q8_0);
    const bool fast_v2 = (pao_35b_qsa_v2_mode() != 0);
    const int ns = dense ? (int) k->ne[1] : (int) ids->ne[0];
    const int nq = (int) q->ne[1], nh = (int) q->ne[2];
    ggml_cuda_pool_alloc<int> unique_ids(ctx.pool());
    if (!dense) {
        unique_ids.alloc(size_t(ns)*nq);
        qsa_decode_unique_ids<<<nq,256,0,ctx.stream()>>>((const char *)ids->data,ids->nb[1],unique_ids.get(),ns,k->ne[1]);
    }
    const int gqa = (int) (q->ne[2] / k->ne[2]);
    const bool wmma = (gqa == 12 || gqa == 8) && q->ne[2] == gqa*k->ne[2] &&
        (is_q8 || (k->nb[1]%16 == 0 && k->nb[2]%16 == 0 && uintptr_t(k->data)%16 == 0));
    const int step = wmma ? 64 : 128;
    int chunk = step;
    if (nq > 8) {
        const int target = std::max(1, (8*((ns + step - 1)/step) + nq - 1)/nq);
        chunk = ((ns + target - 1)/target + 15)/16*16;
    }
    const int splits = (ns + chunk - 1)/chunk;
    float scale;
    memcpy(&scale, dst->op_params, sizeof(scale));
    ggml_cuda_pool_alloc<float> partial(ctx.pool(), size_t(nq)*nh*splits*258);
    if (dense) {
        if (wmma) {
            if (is_q8) {
                qsa_decode_wmma_partial<8, true, true, true><<<dim3(k->ne[2], nq, splits), 256, 0, ctx.stream()>>>(
                    (const char *) q->data, (const char *) k->data, (const char *) v->data,
                    m ? (const char *) m->data : nullptr, nullptr,
                    q->nb[1], q->nb[2], k->nb[1], k->nb[2], v->nb[1], v->nb[2], m ? m->nb[1] : 0, 0,
                    k->ne[1], ns, nh, splits, chunk, scale, partial.get());
            } else {
                qsa_decode_wmma_partial<8, false, true, true><<<dim3(k->ne[2], nq, splits), 256, 0, ctx.stream()>>>(
                    (const char *) q->data, (const char *) k->data, (const char *) v->data,
                    m ? (const char *) m->data : nullptr, nullptr,
                    q->nb[1], q->nb[2], k->nb[1], k->nb[2], v->nb[1], v->nb[2], m ? m->nb[1] : 0, 0,
                    k->ne[1], ns, nh, splits, chunk, scale, partial.get());
            }
        } else if (is_q8) {
            qsa_decode_partial<true, true><<<dim3(nh, nq, splits), 128, 0, ctx.stream()>>>(
                (const char *) q->data, (const char *) k->data, (const char *) v->data,
                m ? (const char *) m->data : nullptr, nullptr,
                q->nb[1], q->nb[2], k->nb[1], k->nb[2], v->nb[1], v->nb[2], m ? m->nb[1] : 0, 0,
                k->ne[1], ns, nh, nh/k->ne[2], splits, chunk, scale, partial.get());
        } else {
            qsa_decode_partial<false, true><<<dim3(nh, nq, splits), 128, 0, ctx.stream()>>>(
                (const char *) q->data, (const char *) k->data, (const char *) v->data,
                m ? (const char *) m->data : nullptr, nullptr,
                q->nb[1], q->nb[2], k->nb[1], k->nb[2], v->nb[1], v->nb[2], m ? m->nb[1] : 0, 0,
                k->ne[1], ns, nh, nh/k->ne[2], splits, chunk, scale, partial.get());
        }
    } else if (wmma) {
        if (is_q8) {
            if (gqa == 8) {
                qsa_decode_wmma_partial<8, true, true, false><<<dim3(k->ne[2], nq, splits), 256, 0, ctx.stream()>>>(
                    (const char *) q->data, (const char *) k->data, (const char *) v->data,
                    m ? (const char *) m->data : nullptr, (const char *) unique_ids.get(),
                    q->nb[1], q->nb[2], k->nb[1], k->nb[2], v->nb[1], v->nb[2], m ? m->nb[1] : 0, size_t(ns)*sizeof(int),
                    k->ne[1], ns, nh, splits, chunk, scale, partial.get());
            } else {
                qsa_decode_wmma_partial<12, true, true, false><<<dim3(k->ne[2], nq, splits), 256, 0, ctx.stream()>>>(
                    (const char *) q->data, (const char *) k->data, (const char *) v->data,
                    m ? (const char *) m->data : nullptr, (const char *) unique_ids.get(),
                    q->nb[1], q->nb[2], k->nb[1], k->nb[2], v->nb[1], v->nb[2], m ? m->nb[1] : 0, size_t(ns)*sizeof(int),
                    k->ne[1], ns, nh, splits, chunk, scale, partial.get());
            }
        } else if (fast_v2) {
            if (gqa == 8) {
                qsa_decode_wmma_partial<8, false, true, false><<<dim3(k->ne[2], nq, splits), 256, 0, ctx.stream()>>>(
                    (const char *) q->data, (const char *) k->data, (const char *) v->data,
                    m ? (const char *) m->data : nullptr, (const char *) unique_ids.get(),
                    q->nb[1], q->nb[2], k->nb[1], k->nb[2], v->nb[1], v->nb[2], m ? m->nb[1] : 0, size_t(ns)*sizeof(int),
                    k->ne[1], ns, nh, splits, chunk, scale, partial.get());
            } else {
                qsa_decode_wmma_partial<12, false, true, false><<<dim3(k->ne[2], nq, splits), 256, 0, ctx.stream()>>>(
                    (const char *) q->data, (const char *) k->data, (const char *) v->data,
                    m ? (const char *) m->data : nullptr, (const char *) unique_ids.get(),
                    q->nb[1], q->nb[2], k->nb[1], k->nb[2], v->nb[1], v->nb[2], m ? m->nb[1] : 0, size_t(ns)*sizeof(int),
                    k->ne[1], ns, nh, splits, chunk, scale, partial.get());
            }
        } else {
            if (gqa == 8) {
                qsa_decode_wmma_partial<8, false, false, false><<<dim3(k->ne[2], nq, splits), 256, 0, ctx.stream()>>>(
                    (const char *) q->data, (const char *) k->data, (const char *) v->data,
                    m ? (const char *) m->data : nullptr, (const char *) unique_ids.get(),
                    q->nb[1], q->nb[2], k->nb[1], k->nb[2], v->nb[1], v->nb[2], m ? m->nb[1] : 0, size_t(ns)*sizeof(int),
                    k->ne[1], ns, nh, splits, chunk, scale, partial.get());
            } else {
                qsa_decode_wmma_partial<12, false, false, false><<<dim3(k->ne[2], nq, splits), 256, 0, ctx.stream()>>>(
                    (const char *) q->data, (const char *) k->data, (const char *) v->data,
                    m ? (const char *) m->data : nullptr, (const char *) unique_ids.get(),
                    q->nb[1], q->nb[2], k->nb[1], k->nb[2], v->nb[1], v->nb[2], m ? m->nb[1] : 0, size_t(ns)*sizeof(int),
                    k->ne[1], ns, nh, splits, chunk, scale, partial.get());
            }
        }
    } else if (is_q8) {
        qsa_decode_partial<true, false><<<dim3(nh, nq, splits), 128, 0, ctx.stream()>>>(
            (const char *) q->data, (const char *) k->data, (const char *) v->data,
            m ? (const char *) m->data : nullptr, (const char *) unique_ids.get(),
            q->nb[1], q->nb[2], k->nb[1], k->nb[2], v->nb[1], v->nb[2], m ? m->nb[1] : 0, size_t(ns)*sizeof(int),
            k->ne[1], ns, nh, nh/k->ne[2], splits, chunk, scale, partial.get());
    } else {
        qsa_decode_partial<false, false><<<dim3(nh, nq, splits), 128, 0, ctx.stream()>>>(
            (const char *) q->data, (const char *) k->data, (const char *) v->data,
            m ? (const char *) m->data : nullptr, (const char *) unique_ids.get(),
            q->nb[1], q->nb[2], k->nb[1], k->nb[2], v->nb[1], v->nb[2], m ? m->nb[1] : 0, size_t(ns)*sizeof(int),
            k->ne[1], ns, nh, nh/k->ne[2], splits, chunk, scale, partial.get());
    }
    qsa_decode_merge<<<nq*nh, 256, 0, ctx.stream()>>>(partial.get(), (float *) dst->data, splits);
    CUDA_CHECK(cudaGetLastError());
}

#endif
