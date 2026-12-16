#include "qsa-prefill.cuh"
#if defined(GGML_USE_HIP)
#include "common.cuh"
#include "qsa-prefill.cuh"
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <cstring>
#include "ggml-common.h"

typedef short v16s __attribute__((ext_vector_type(16)));
typedef float v8f  __attribute__((ext_vector_type(8)));

#define QSA3_L2E 1.4426950408889634f
#define QSA3_G 4

static __device__ __forceinline__ uint16_t qsa3_f2h(const float f) { return __builtin_bit_cast(uint16_t, (_Float16) f); }
static __device__ __forceinline__ float qsa3_h2f(const uint16_t h) { return (float) __builtin_bit_cast(_Float16, h); }

// union builder, kernel A: per query row, check that the (validity-transformed) row is non-decreasing; if not, rank-sort it into srow[q] and set sflag[q]. Sentinel 0x7FFFFFFF for invalid (-1 / >= nk) entries.
#define QSA3_SENT 0x7FFFFFFF
__global__ __launch_bounds__(256) void qsa3_rows_kernel(
        const int * __restrict__ ids, const size_t i1, const int ns, const int nk, int * __restrict__ srow, int * __restrict__ sflag,
        const char * mask, size_t m1, const int np2) {
    extern __shared__ int ent[];
    __shared__ int unsorted;
    const int q = blockIdx.x, tid = threadIdx.x;
    const int * row = reinterpret_cast<const int *>(reinterpret_cast<const char *>(ids) + (size_t) q * i1);
    if (tid == 0) { unsorted = 0; }
    __syncthreads();
    // without a mask the row itself is the visibility record: the graph only lists cells the query may see
    // and writes -1 elsewhere (complete-block selection with tails)
    const auto * mq = mask ? reinterpret_cast<const uint16_t *>(mask + (size_t) q * m1) : nullptr;
    for (int j = tid; j < ns; j += 256) {
        const int key = row[j];
        const bool valid = key >= 0 && key < nk;
        const bool visible = valid && (!mq || mq[key] != 0xfc00u);
        ent[j] = visible ? key : QSA3_SENT;
        if (valid && !visible) { atomicOr(&unsorted, 1); }
    }
    __syncthreads();
    for (int j = tid; j + 1 < ns; j += 256) {
        if (ent[j] > ent[j+1]) { atomicOr(&unsorted, 1); }
    }
    __syncthreads();
    if (unsorted) {
        int * dst = srow + (size_t) q * ns;
        if (np2 == 0) {
            for (int j = tid; j < ns; j += 256) {
                const int e = ent[j];
                int rank = 0;
                for (int k = 0; k < ns; ++k) { const int f = ent[k]; rank += (f < e) || (f == e && k < j); }
                dst[rank] = e;
            }
        } else {
            // bitonic sort of the row padded to np2 with the sentinel (sorts last): O(n log^2 n) instead of the O(n^2)
            // rank sort; equal entries are equal values, so the sorted row is the same as the rank sort's
            for (int j = ns + tid; j < np2; j += 256) { ent[j] = QSA3_SENT; }
            __syncthreads();
            for (int k = 2; k <= np2; k <<= 1) {
                for (int jj = k >> 1; jj > 0; jj >>= 1) {
                    for (int i = tid; i < np2; i += 256) {
                        const int ixj = i ^ jj;
                        if (ixj > i) {
                            const int a = ent[i], b = ent[ixj];
                            const bool asc = (i & k) == 0;
                            if ((a > b) == asc) { ent[i] = b; ent[ixj] = a; }
                        }
                    }
                    __syncthreads();
                }
            }
            for (int j = tid; j < ns; j += 256) { dst[j] = ent[j]; }
        }
    }
    if (tid == 0) { sflag[q] = unsorted; }
}

// kernel B: one workgroup (128 lanes) per group of 4 queries. Lane = key sub-range; the range boundaries are the quantiles of the first non-empty row (block aligned), so the work per lane is balanced for the real (sorted, similar) rows. Each lane merges the 4 sorted rows inside its range: pass 1 counts, block-wide prefix sum, pass 2 writes.
#define QSA3_MERGE_LANES 128
static __device__ __forceinline__ int qsa3_get(const int * __restrict__ p, const int j, const int nk, const bool raw) {
    const int key = p[j];
    return raw ? ((key >= 0 && key < nk) ? key : QSA3_SENT) : key;
}
__global__ __launch_bounds__(QSA3_MERGE_LANES) void qsa3_merge_kernel(
        const int * __restrict__ ids, const size_t i1, const int n_q, const int ns, const int nk,
        const int * __restrict__ srow, const int * __restrict__ sflag,
        uint32_t * __restrict__ ublk, uint16_t * __restrict__ umask, int * __restrict__ ucount, const int cap) {
    extern __shared__ int rows_s[];
    __shared__ int scan_s[QSA3_MERGE_LANES];
    const int lane = threadIdx.x;
    const int g = blockIdx.x;
#pragma unroll
    for (int qi = 0; qi < QSA3_G; ++qi) {
        const int q = QSA3_G * g + qi;
        int * dst = rows_s + qi * ns;
        if (q < n_q) {
            const bool rw = sflag[q] == 0;
            const int * src = rw ? reinterpret_cast<const int *>(reinterpret_cast<const char *>(ids) + (size_t) q * i1) : srow + (size_t) q * ns;
            for (int j = lane; j < ns; j += QSA3_MERGE_LANES) { dst[j] = qsa3_get(src, j, nk, rw); }
        } else {
            for (int j = lane; j < ns; j += QSA3_MERGE_LANES) { dst[j] = QSA3_SENT; }
        }
    }
    __syncthreads();
    const int * rp[QSA3_G]; bool raw[QSA3_G]; int cnt[QSA3_G];
#pragma unroll
    for (int qi = 0; qi < QSA3_G; ++qi) {
        raw[qi] = false; rp[qi] = rows_s + qi * ns;
        int a = 0, b = ns;
        while (a < b) { const int mid = (a + b) >> 1; if (rp[qi][mid] < QSA3_SENT) { a = mid + 1; } else { b = mid; } }
        cnt[qi] = a;
    }
    int kmax = -1, ref = -1;
#pragma unroll
    for (int qi = 0; qi < QSA3_G; ++qi) {
        if (cnt[qi] > 0) { kmax = max(kmax, qsa3_get(rp[qi], cnt[qi] - 1, nk, raw[qi])); if (ref < 0) { ref = qi; } }
    }
    uint32_t * ob = ublk + (size_t) g * cap;
    uint16_t * om = umask + (size_t) g * cap;
    if (kmax < 0) { if (lane == 0) { ucount[g] = 0; } return; }
    const int rc = cnt[ref];
    const int lo = lane == 0 ? 0 : (qsa3_get(rp[ref], (int) (((long long) rc * lane) / QSA3_MERGE_LANES), nk, raw[ref]) & ~3);
    const int hi = lane == QSA3_MERGE_LANES - 1 ? ((kmax + 4) & ~3)
                 : (qsa3_get(rp[ref], (int) (((long long) rc * (lane + 1)) / QSA3_MERGE_LANES), nk, raw[ref]) & ~3);
    int p[QSA3_G], pe[QSA3_G];
#pragma unroll
    for (int qi = 0; qi < QSA3_G; ++qi) {
        int a = 0, b = cnt[qi];
        while (a < b) { const int mid = (a + b) >> 1; if (qsa3_get(rp[qi], mid, nk, raw[qi]) < lo) { a = mid + 1; } else { b = mid; } }
        p[qi] = a; b = cnt[qi];
        while (a < b) { const int mid = (a + b) >> 1; if (qsa3_get(rp[qi], mid, nk, raw[qi]) < hi) { a = mid + 1; } else { b = mid; } }
        pe[qi] = a;
    }
    int n = 0;
    {
        int pp[QSA3_G]; int head[QSA3_G];
#pragma unroll
        for (int qi = 0; qi < QSA3_G; ++qi) { pp[qi] = p[qi]; head[qi] = pp[qi] < pe[qi] ? qsa3_get(rp[qi], pp[qi], nk, raw[qi]) : QSA3_SENT; }
        while (true) {
            int b = QSA3_SENT;
#pragma unroll
            for (int qi = 0; qi < QSA3_G; ++qi) { b = min(b, head[qi]); }
            if (b == QSA3_SENT) { break; }
            b >>= 2;
#pragma unroll
            for (int qi = 0; qi < QSA3_G; ++qi) {
                if (head[qi] != QSA3_SENT && (head[qi] >> 2) == b) {
                    const int * rr = rp[qi];
                    int pn = pp[qi];
                    if ((head[qi] & 3) == 0 && pn + 3 < pe[qi] && rr[pn+3] == head[qi] + 3 && rr[pn+1] == head[qi] + 1 && rr[pn+2] == head[qi] + 2) { pn += 4; }
                    else { do { ++pn; } while (pn < pe[qi] && (rr[pn] >> 2) == b); }
                    pp[qi] = pn; head[qi] = pn < pe[qi] ? rr[pn] : QSA3_SENT;
                }
            }
            ++n;
        }
    }
    scan_s[lane] = n;
    __syncthreads();
    for (int off = 1; off < QSA3_MERGE_LANES; off <<= 1) {
        const int v = lane >= off ? scan_s[lane - off] : 0;
        __syncthreads();
        scan_s[lane] += v;
        __syncthreads();
    }
    const int total = scan_s[QSA3_MERGE_LANES - 1];
    int o = scan_s[lane] - n;
    {
        int head[QSA3_G];
#pragma unroll
        for (int qi = 0; qi < QSA3_G; ++qi) { head[qi] = p[qi] < pe[qi] ? qsa3_get(rp[qi], p[qi], nk, raw[qi]) : QSA3_SENT; }
        while (true) {
            int b = QSA3_SENT;
#pragma unroll
            for (int qi = 0; qi < QSA3_G; ++qi) { b = min(b, head[qi]); }
            if (b == QSA3_SENT) { break; }
            b >>= 2;
            uint32_t mk = 0;
#pragma unroll
            for (int qi = 0; qi < QSA3_G; ++qi) {
                if (head[qi] != QSA3_SENT && (head[qi] >> 2) == b) {
                    const int * rr = rp[qi];
                    int pn = p[qi];
                    if ((head[qi] & 3) == 0 && pn + 3 < pe[qi] && rr[pn+3] == head[qi] + 3 && rr[pn+1] == head[qi] + 1 && rr[pn+2] == head[qi] + 2) { mk |= 0xFu << (4*qi); pn += 4; }
                    else { do { mk |= 1u << (4*qi + (rr[pn] & 3)); ++pn; } while (pn < pe[qi] && (rr[pn] >> 2) == b); }
                    p[qi] = pn; head[qi] = pn < pe[qi] ? rr[pn] : QSA3_SENT;
                }
            }
            ob[o] = (uint32_t) b; om[o] = (uint16_t) mk; ++o;
        }
    }
    if (lane == QSA3_MERGE_LANES - 1) {
        int t = total;
        while (t & 3) { ob[t] = 0xFFFFFFFFu; om[t] = 0; ++t; }
        ucount[g] = t;
    }
}

struct qsa3_layout {
    size_t q1, q2, o1, o2, m1;
    size_t knb1, vnb1, knb2, vnb2;   // raw f16 cache strides (DIRECT reads only)
    int nk, n_q, gqa, cap;
    float scale;
};

template<bool DIRECT, int GQA> __global__ __launch_bounds__(256) void qsa3_attn_kernel(
        const float * __restrict__ q, const uint16_t * __restrict__ pk, const uint16_t * __restrict__ pv,
        const uint16_t * __restrict__ mask, const uint32_t * __restrict__ ublk, const uint16_t * __restrict__ umask,
        const int * __restrict__ ucount, float * __restrict__ out, const qsa3_layout s) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    NO_DEVICE_CODE;
#else
    constexpr int NROWS  = QSA3_G * GQA;
    constexpr int NTILES = NROWS / 16;
    static_assert(NROWS == 32 || NROWS == 48, "QSA prefill supports GQA=8 (32 rows) or GQA=12 (48 rows)");
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, r = lane & 15, hi = lane >> 4;
    const int g = blockIdx.x, kvh = blockIdx.y;
    __shared__ float4 part[NTILES][8][64];
    __shared__ uint4  ptile[NTILES][32];
    __shared__ float  alpha_s[NROWS];
    __shared__ float  l_s[NROWS];

    const size_t nblk = (size_t) s.nk / 4;
    const uint16_t * pkg = nullptr;
    const uint16_t * pvg = nullptr;
    const char * kbase = nullptr;
    const char * vbase = nullptr;
    if constexpr (DIRECT) {
        kbase = reinterpret_cast<const char *>(pk) + (size_t) kvh * s.knb2;
        vbase = reinterpret_cast<const char *>(pv) + (size_t) kvh * s.vnb2;
    } else {
        pkg = pk + (size_t) kvh * nblk * 1024;
        pvg = pv + (size_t) kvh * nblk * 1024;
    }
    const uint32_t * gblk = ublk + (size_t) g * s.cap;
    const uint16_t * gmsk = umask + (size_t) g * s.cap;
    const int nchunks = ucount[g] >> 2;

    v16s qf[NTILES][2];
    {
        uint16_t * stage = reinterpret_cast<uint16_t *>(&part[0][0][0]) + w * (NROWS * 32);
        const _Float16 hs = (_Float16) s.scale;
#pragma unroll
        for (int c = 0; c < NROWS / 4; ++c) {
            const int row = 4*c + (lane >> 3), dq = 4 * (lane & 7);
            const int qi = row / GQA, h = row - GQA*qi;
            const int query = QSA3_G * g + qi;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (query < s.n_q) {
                v = *reinterpret_cast<const float4 *>(reinterpret_cast<const char *>(q) + (size_t) query * s.q1 + (size_t) (kvh * s.gqa + h) * s.q2 + (size_t) (32*w + dq) * 4);
            }
            const uint16_t h0 = __builtin_bit_cast(uint16_t, (_Float16) v.x * hs), h1 = __builtin_bit_cast(uint16_t, (_Float16) v.y * hs);
            const uint16_t h2 = __builtin_bit_cast(uint16_t, (_Float16) v.z * hs), h3 = __builtin_bit_cast(uint16_t, (_Float16) v.w * hs);
            *reinterpret_cast<uint2 *>(stage + row * 32 + dq) = make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16), (uint32_t) h2 | ((uint32_t) h3 << 16));
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < NTILES; ++i)
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const uint16_t * src = stage + (16*i + r) * 32 + 16*t;
                qf[i][t] = __builtin_bit_cast(v16s, (uint4[2]){*reinterpret_cast<const uint4 *>(src), *reinterpret_cast<const uint4 *>(src + 8)});
            }
        __syncthreads();
    }
    v8f O[NTILES][2];
#pragma unroll
    for (int i = 0; i < NTILES; ++i)
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int e = 0; e < 8; ++e) { O[i][t][e] = 0.f; }
    float m = -INFINITY, l = 0.f;
    const int own_row = 16*w + r, own_qi = own_row / GQA;
    const int own_query = QSA3_G * g + own_qi;
    const uint16_t * maskq = (mask && w < NTILES && own_query < s.n_q)
        ? reinterpret_cast<const uint16_t *>(reinterpret_cast<const char *>(mask) + (size_t) own_query * s.m1) : nullptr;

    auto load_desc = [&](const int c, uint4 & bb, uint32_t & m01, uint32_t & m23) {
        bb = *reinterpret_cast<const uint4 *>(gblk + 4*c);
        const uint2 mm = *reinterpret_cast<const uint2 *>(gmsk + 4*c);
        m01 = mm.x; m23 = mm.y;
    };
    auto blk_of = [&](const uint4 bb, const int j) -> int {
        const uint32_t v = j == 0 ? bb.x : j == 1 ? bb.y : j == 2 ? bb.z : bb.w;
        return v == 0xFFFFFFFFu ? 0 : (int) v;
    };
    auto load_k = [&](const uint4 bb, const uint32_t m01, const uint32_t m23, v16s * kf) {
        const int j = r >> 2;
        const uint32_t mk = ((j < 2 ? m01 : m23) >> (16 * (j & 1))) & 0xffffu;
        if (((mk >> (r & 3)) & 0x1111u) == 0) {
            kf[0] = v16s{};
            kf[1] = v16s{};
            return;
        }
        const int kb = blk_of(bb, j);
        if constexpr (DIRECT) {
            // the packed 16-half chunk at (key, w, t) is dims (2w+t)*16 .. +15 of that key's row
            const int key = 4*kb + (r & 3);
            const char * p = kbase + (size_t)key * s.knb1 + (size_t)((2*w) * 16) * 2;
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const char * q = p + (size_t)t * 32;
                kf[t] = __builtin_bit_cast(v16s, (uint4[2]){*reinterpret_cast<const uint4 *>(q), *reinterpret_cast<const uint4 *>(q + 16)});
            }
        } else {
            const uint16_t * krow = pkg + (size_t) kb * 1024 + (r & 3) * 16 + w * 128;
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const uint4 lo  = *reinterpret_cast<const uint4 *>(krow + t*64);
                const uint4 hi4 = *reinterpret_cast<const uint4 *>(krow + t*64 + 8);
                kf[t] = __builtin_bit_cast(v16s, (uint4[2]){lo, hi4});
            }
        }
    };

    auto mask_values = [&](uint2 v, uint32_t mk) {
        uint32_t lo = 0, hi = 0;
        if (mk & 0x1111u) lo |= 0x0000ffffu;
        if (mk & 0x2222u) lo |= 0xffff0000u;
        if (mk & 0x4444u) hi |= 0x0000ffffu;
        if (mk & 0x8888u) hi |= 0xffff0000u;
        return make_uint2(v.x & lo, v.y & hi);
    };

    uint4 bb = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
    uint32_t m01 = 0, m23 = 0;
    v16s kf[2];
    if (nchunks > 0) { load_desc(0, bb, m01, m23); load_k(bb, m01, m23, kf); }

    for (int c = 0; c < nchunks; ++c) {
        v8f sc[NTILES];
#pragma unroll
        for (int i = 0; i < NTILES; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e) { sc[i][e] = 0.f; }
#pragma unroll
            for (int t = 0; t < 2; ++t) { sc[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf[t], qf[i][t], sc[i]); }
        }
        v16s vf[2];
        {
            const int kb0 = blk_of(bb, 0), kb1 = blk_of(bb, 1), kb2 = blk_of(bb, 2), kb3 = blk_of(bb, 3);
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int d = 32*w + 16*t + r;
                if constexpr (DIRECT) {
                    // the packed uint2 holds the four keys of block kb at dim d; gather them from the rows
                    const char * col = vbase + (size_t)d * 2;
                    auto kv4 = [&](const int kb) -> uint2 {
                        const char * b = col + (size_t)(4*kb) * s.vnb1;
                        const uint32_t a0 = *reinterpret_cast<const uint16_t *>(b);
                        const uint32_t a1 = *reinterpret_cast<const uint16_t *>(b + s.vnb1);
                        const uint32_t a2 = *reinterpret_cast<const uint16_t *>(b + 2*s.vnb1);
                        const uint32_t a3 = *reinterpret_cast<const uint16_t *>(b + 3*s.vnb1);
                        return make_uint2(a0 | (a1 << 16), a2 | (a3 << 16));
                    };
                    vf[t] = __builtin_bit_cast(v16s, (uint2[4]){
                        mask_values(kv4(kb0), m01 & 0xffffu), mask_values(kv4(kb1), m01 >> 16),
                        mask_values(kv4(kb2), m23 & 0xffffu), mask_values(kv4(kb3), m23 >> 16)});
                } else {
                    const uint2 v0 = mask_values(*reinterpret_cast<const uint2 *>(pvg + (size_t) kb0 * 1024 + d * 4), m01 & 0xffffu);
                    const uint2 v1 = mask_values(*reinterpret_cast<const uint2 *>(pvg + (size_t) kb1 * 1024 + d * 4), m01 >> 16);
                    const uint2 v2 = mask_values(*reinterpret_cast<const uint2 *>(pvg + (size_t) kb2 * 1024 + d * 4), m23 & 0xffffu);
                    const uint2 v3 = mask_values(*reinterpret_cast<const uint2 *>(pvg + (size_t) kb3 * 1024 + d * 4), m23 >> 16);
                    vf[t] = __builtin_bit_cast(v16s, (uint2[4]){v0, v1, v2, v3});
                }
            }
        }
        uint4 nbb = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
        uint32_t nm01 = 0, nm23 = 0;
        v16s kfn[2];
        if (c + 1 < nchunks) { load_desc(c + 1, nbb, nm01, nm23); load_k(nbb, nm01, nm23, kfn); }
        else { kfn[0] = kf[0]; kfn[1] = kf[1]; }
#pragma unroll
        for (int i = 0; i < NTILES; ++i) {
            if (i != w) {
                part[i][w][lane*2+0] = make_float4(sc[i][0], sc[i][1], sc[i][2], sc[i][3]);
                part[i][w][lane*2+1] = make_float4(sc[i][4], sc[i][5], sc[i][6], sc[i][7]);
            }
        }
        __syncthreads();
        if (w < NTILES) {
            float scf[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) { scf[e] = 0.f; }
#pragma unroll
            for (int w2 = 0; w2 < 8; ++w2) {
                if (w2 == w) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) { scf[e] += sc[w][e]; }
                } else {
                    const float4 a = part[w][w2][lane*2+0], b = part[w][w2][lane*2+1];
                    scf[0] += a.x; scf[1] += a.y; scf[2] += a.z; scf[3] += a.w; scf[4] += b.x; scf[5] += b.y; scf[6] += b.z; scf[7] += b.w;
                }
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int j = e >> 1, cc = 2*(e & 1) + hi;
                const uint32_t mk = ((j < 2 ? m01 : m23) >> (16 * (j & 1))) & 0xFFFFu;
                const bool kv = (mk >> (own_qi * 4 + cc)) & 1u;
                if (maskq && kv) { scf[e] += qsa3_h2f(maskq[4 * blk_of(bb, j) + cc]); }
                if (!kv) { scf[e] = -INFINITY; }
            }
            float mloc = scf[0];
#pragma unroll
            for (int e = 1; e < 8; ++e) { mloc = fmaxf(mloc, scf[e]); }
            mloc = fmaxf(mloc, __shfl_xor(mloc, 16));
            const float mnew  = fmaxf(m, mloc);
            const float alpha = mnew == -INFINITY ? 1.f : exp2f((m - mnew) * QSA3_L2E);
            float p[8], ls = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) { p[e] = mnew == -INFINITY ? 0.f : exp2f((scf[e] - mnew) * QSA3_L2E); ls += p[e]; }
            ls += __shfl_xor(ls, 16);
            l = l * alpha + ls;
            m = mnew;
            uint32_t pp[4], po[4];
#pragma unroll
            for (int e2 = 0; e2 < 4; ++e2) {
                pp[e2] = (uint32_t) qsa3_f2h(p[2*e2]) | ((uint32_t) qsa3_f2h(p[2*e2+1]) << 16);
                po[e2] = (uint32_t) __shfl_xor((int) pp[e2], 16);
            }
            uint16_t ph[16];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint16_t mine  = (e & 1) ? (uint16_t) (pp[e>>1] >> 16) : (uint16_t) (pp[e>>1] & 0xffffu);
                const uint16_t other = (e & 1) ? (uint16_t) (po[e>>1] >> 16) : (uint16_t) (po[e>>1] & 0xffffu);
                ph[2*e]   = hi ? other : mine;
                ph[2*e+1] = hi ? mine  : other;
            }
            if (hi == 0) {
                ptile[w][r*2+0] = make_uint4((uint32_t) ph[0] | ((uint32_t) ph[1] << 16), (uint32_t) ph[2] | ((uint32_t) ph[3] << 16),
                                             (uint32_t) ph[4] | ((uint32_t) ph[5] << 16), (uint32_t) ph[6] | ((uint32_t) ph[7] << 16));
                ptile[w][r*2+1] = make_uint4((uint32_t) ph[8] | ((uint32_t) ph[9] << 16), (uint32_t) ph[10] | ((uint32_t) ph[11] << 16),
                                             (uint32_t) ph[12] | ((uint32_t) ph[13] << 16), (uint32_t) ph[14] | ((uint32_t) ph[15] << 16));
                alpha_s[own_row] = alpha;
            }
        }
        __syncthreads();
        float al[NTILES];
        bool any_rescale = false;
#pragma unroll
        for (int i = 0; i < NTILES; ++i) { al[i] = alpha_s[16*i + r]; any_rescale = any_rescale || (al[i] != 1.f); }
        if (__ballot(any_rescale)) {
#pragma unroll
            for (int i = 0; i < NTILES; ++i)
#pragma unroll
                for (int t = 0; t < 2; ++t)
#pragma unroll
                    for (int e = 0; e < 8; ++e) { O[i][t][e] *= al[i]; }
        }
#pragma unroll
        for (int i = 0; i < NTILES; ++i) {
            const v16s pf = __builtin_bit_cast(v16s, (uint4[2]){ptile[i][r*2+0], ptile[i][r*2+1]});
#pragma unroll
            for (int t = 0; t < 2; ++t) { O[i][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf[t], pf, O[i][t]); }
        }
        kf[0] = kfn[0]; kf[1] = kfn[1];
        bb = nbb; m01 = nm01; m23 = nm23;
    }

    if (w < NTILES && hi == 0) { l_s[own_row] = l; }
    __syncthreads();
    float * ostage = reinterpret_cast<float *>(&part[0][0][0]) + w * (16 * 32);
#pragma unroll
    for (int i = 0; i < NTILES; ++i) {
        const float li = l_s[16*i + r];
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int e = 0; e < 8; ++e) { ostage[r * 32 + 16*t + 2*e + hi] = li > 0.f ? O[i][t][e] / li : 0.f; }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int rr = 4*c + (lane >> 3), dq = 4 * (lane & 7);
            const int row = 16*i + rr, qi = row / GQA, h = row - GQA*qi;
            const int query = QSA3_G * g + qi;
            if (query < s.n_q) {
                float * dst = reinterpret_cast<float *>(reinterpret_cast<char *>(out) + (size_t) query * s.o2 + (size_t) (kvh * s.gqa + h) * s.o1) + 32*w + dq;
                *reinterpret_cast<float4 *>(dst) = *reinterpret_cast<const float4 *>(ostage + rr * 32 + dq);
            }
        }
        __syncthreads();
    }
#endif
}


// ============================================================================
// Phase P5 Final (PAOAI_35B_QSA_V2, default=1, =0 exact P4 rollback):
//   - Async-overlap G=4 BK=16 8-warp Split-D (V=189, S=45, SCR=0, GL0=0, FLT=0, PRIO=2)
//   - Compacted O(1)-fast-path rows_pack + zero-flat-load LDS-specialized merge4
//   - Direct Q8_0 KV dequant-pack (pack_k_q8 + 0-barrier wave32 LDS pack_v_q8)
// ============================================================================
typedef _Float16 p5_f16x2 __attribute__((ext_vector_type(2)));

static inline int pao_35b_qsa_prefill_v2_on() {
    static const int v = getenv("PAOAI_35B_QSA_V2") ? atoi(getenv("PAOAI_35B_QSA_V2")) : 1;
    return v;
}

static __device__ __forceinline__ void p5_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

static __device__ __forceinline__ void p5_dequant_q8_32(const char * bp, uint4 & out0, uint4 & out1, uint4 & out2, uint4 & out3) {
    uint16_t db; memcpy(&db, bp, 2);
    const _Float16 d = __builtin_bit_cast(_Float16, db);
    const p5_f16x2 dv = { d, d };
    auto dq8 = [&](const char * p) -> uint4 {
        uint32_t w0, w1;
        memcpy(&w0, p,     4);
        memcpy(&w1, p + 4, 4);
        const p5_f16x2 h0 = (p5_f16x2){ (_Float16)(int8_t)(w0 & 0xffu),       (_Float16)(int8_t)((w0 >> 8) & 0xffu)  } * dv;
        const p5_f16x2 h1 = (p5_f16x2){ (_Float16)(int8_t)((w0 >> 16) & 0xffu), (_Float16)(int8_t)((w0 >> 24) & 0xffu) } * dv;
        const p5_f16x2 h2 = (p5_f16x2){ (_Float16)(int8_t)(w1 & 0xffu),       (_Float16)(int8_t)((w1 >> 8) & 0xffu)  } * dv;
        const p5_f16x2 h3 = (p5_f16x2){ (_Float16)(int8_t)((w1 >> 16) & 0xffu), (_Float16)(int8_t)((w1 >> 24) & 0xffu) } * dv;
        return make_uint4(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1),
                          __builtin_bit_cast(uint32_t, h2), __builtin_bit_cast(uint32_t, h3));
    };
    out0 = dq8(bp + 2 + 0);
    out1 = dq8(bp + 2 + 8);
    out2 = dq8(bp + 2 + 16);
    out3 = dq8(bp + 2 + 24);
}

__global__ __launch_bounds__(256) void pao_p22_qsa_mark_active_kernel(
        const uint32_t * __restrict__ ublk, const int * __restrict__ ucount,
        const int cap, const uint32_t ng_head, uint32_t * __restrict__ active_bits) {
    const int g = blockIdx.x;
    const int cnt = ucount[g];
    const uint32_t * __restrict__ gblk = ublk + (size_t) g * cap;
    if (g == 0 && threadIdx.x == 0) {
        // Always pack block 0 because blk_of() maps 0xFFFFFFFF padding to block 0 (prevents uninit NaN)
        atomicOr(&active_bits[0], 1u);
    }
    for (int i = threadIdx.x; i < cnt; i += 256) {
        const uint32_t kb = gblk[i];
        if (kb < ng_head) {
            const uint32_t w = kb >> 5;
            const uint32_t bit = 1u << (kb & 31u);
            if ((active_bits[w] & bit) == 0u) {
                atomicOr(&active_bits[w], bit);
            }
        }
    }
}

__global__ __launch_bounds__(256) void pao_p5_qsa_pack_k_q8(
        const char * __restrict__ src, uint16_t * __restrict__ dst,
        const size_t nb1, const size_t nb2, const uint32_t nk, const uint32_t ng_head,
        const uint32_t * __restrict__ active_bits = nullptr) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t blk_d = tid & 7u;
    const uint32_t key   = blockIdx.x * 32u + (tid >> 3);
    if (key >= nk) return;
    if (active_bits) {
        const uint32_t kb = key >> 2;
        if (((active_bits[kb >> 5] >> (kb & 31u)) & 1u) == 0u) return;
    }
    const uint32_t head  = blockIdx.y;
    const char * bp = src + (size_t) head * nb2 + (size_t) key * nb1 + (size_t) blk_d * sizeof(block_q8_0);
    uint4 u0, u1, u2, u3;
    p5_dequant_q8_32(bp, u0, u1, u2, u3);
    const size_t group = (size_t) head * ng_head + (key >> 2);
    uint16_t * out = dst + group * 1024 + (size_t) blk_d * 128 + (key & 3u) * 16;
    *reinterpret_cast<uint4 *>(out + 0)  = u0;
    *reinterpret_cast<uint4 *>(out + 8)  = u1;
    *reinterpret_cast<uint4 *>(out + 64) = u2;
    *reinterpret_cast<uint4 *>(out + 72) = u3;
}

__global__ __launch_bounds__(256) void pao_p5_qsa_pack_v_q8(
        const char * __restrict__ src, uint16_t * __restrict__ dst,
        const size_t nb1, const size_t nb2, const uint32_t ng_head,
        const uint32_t * __restrict__ active_bits = nullptr) {
    __shared__ __align__(16) uint16_t vbuf[8][4][256];
    const uint32_t tid   = threadIdx.x;
    const uint32_t g_loc = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t group_in_head = blockIdx.x * 8u + g_loc;
    if (group_in_head >= ng_head) return;
    if (active_bits && (((active_bits[group_in_head >> 5] >> (group_in_head & 31u)) & 1u) == 0u)) return;
    const uint32_t head  = blockIdx.y;
    const uint32_t key0  = group_in_head * 4u;
    const uint32_t k4    = lane >> 3;
    const uint32_t blk_d = lane & 7u;
    const char * bp = src + (size_t) head * nb2 + (size_t) (key0 + k4) * nb1 + (size_t) blk_d * sizeof(block_q8_0);
    uint4 u0, u1, u2, u3;
    p5_dequant_q8_32(bp, u0, u1, u2, u3);
    uint16_t * row = &vbuf[g_loc][k4][blk_d * 32u];
    *reinterpret_cast<uint4 *>(row + 0)  = u0;
    *reinterpret_cast<uint4 *>(row + 8)  = u1;
    *reinterpret_cast<uint4 *>(row + 16) = u2;
    *reinterpret_cast<uint4 *>(row + 24) = u3;
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    const size_t group = (size_t) head * ng_head + group_in_head;
    ushort4 * out = reinterpret_cast<ushort4 *>(dst + group * 1024);
#pragma unroll
    for (uint32_t c = 0; c < 8; ++c) {
        const uint32_t d = c * 32u + lane;
        out[d] = make_ushort4(vbuf[g_loc][0][d], vbuf[g_loc][1][d], vbuf[g_loc][2][d], vbuf[g_loc][3][d]);
    }
}

__global__ __launch_bounds__(256) void pao_p5_qsa_rows_pack_kernel(
        const int * __restrict__ ids, const size_t i1, const int ns, const int nk,
        uint32_t * __restrict__ crow, int * __restrict__ ccnt,
        const char * mask, size_t m1, const int np2) {
    extern __shared__ int ent[];
    __shared__ int unsorted;
    __shared__ int not_aligned;
    __shared__ int wsum[8];
    const int q = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int * row = reinterpret_cast<const int *>(reinterpret_cast<const char *>(ids) + (size_t) q * i1);
    if (tid == 0) { unsorted = 0; not_aligned = 0; }
    p5_lds_barrier();
    const auto * mq = mask ? reinterpret_cast<const uint16_t *>(mask + (size_t) q * m1) : nullptr;
    for (int j = tid; j < ns; j += 256) {
        const int key = row[j];
        const bool valid = key >= 0 && key < nk;
        const bool visible = valid && (!mq || mq[key] != 0xfc00u);
        ent[j] = visible ? key : QSA3_SENT;
    }
    p5_lds_barrier();
    int bad = 0;
    for (int j = tid; j + 1 < ns; j += 256) {
        if (ent[j] > ent[j + 1]) { bad = 1; }
    }
    if (__ballot(bad)) { if (lane == 0) atomicOr(&unsorted, 1); }
    p5_lds_barrier();
    if (unsorted) {
        if (np2 == 0) {
            for (int j = tid; j < ns; j += 256) {
                const int e = ent[j];
                int rank = 0;
                for (int k = 0; k < ns; ++k) { const int f = ent[k]; rank += (f < e) || (f == e && k < j); }
                crow[(size_t) q * ns + rank] = (uint32_t) e;
            }
            p5_lds_barrier();
            for (int j = tid; j < ns; j += 256) { ent[j] = (int) crow[(size_t) q * ns + j]; }
            p5_lds_barrier();
        } else {
            for (int j = ns + tid; j < np2; j += 256) { ent[j] = QSA3_SENT; }
            p5_lds_barrier();
            for (int k = 2; k <= np2; k <<= 1) {
                for (int jj = k >> 1; jj > 0; jj >>= 1) {
                    for (int i = tid; i < np2; i += 256) {
                        const int ixj = i ^ jj;
                        if (ixj > i) {
                            const int a = ent[i], b = ent[ixj];
                            const bool asc = (i & k) == 0;
                            if ((a > b) == asc) { ent[i] = b; ent[ixj] = a; }
                        }
                    }
                    p5_lds_barrier();
                }
            }
        }
    }
    int lo = 0, hi = ns;
    while (lo < hi) { const int mid = (lo + hi) >> 1; if (ent[mid] < QSA3_SENT) lo = mid + 1; else hi = mid; }
    const int nval = lo;
    uint32_t * dst = crow + (size_t) q * ns;
    if (nval == 0) { if (tid == 0) ccnt[q] = 0; return; }

    const int nblk4 = nval >> 2;
    const int ntail = nval & 3;
    int na = 0;
    for (int bi = tid; bi < nblk4; bi += 256) {
        const int k0 = ent[4 * bi + 0];
        const int k1 = ent[4 * bi + 1];
        const int k2 = ent[4 * bi + 2];
        const int k3 = ent[4 * bi + 3];
        const int b0 = k0 >> 2;
        bool ok = ((k0 & 3) == 0) && (k1 == k0 + 1) && (k2 == k0 + 2) && (k3 == k0 + 3);
        if (ok && bi > 0) { ok = ((ent[4 * bi - 1] >> 2) < b0); }
        if (!ok) na = 1;
    }
    if (tid == 0 && ntail > 0 && nblk4 > 0) {
        if ((ent[4 * nblk4] >> 2) <= (ent[4 * nblk4 - 1] >> 2)) na = 1;
    }
    if (__ballot(na)) { if (lane == 0) atomicOr(&not_aligned, 1); }
    p5_lds_barrier();
    if (!not_aligned) {
        for (int bi = tid; bi < nblk4; bi += 256) {
            dst[bi] = ((uint32_t)(ent[4 * bi] >> 2) << 4) | 0xFu;
        }
        if (tid == 0) {
            int out_n = nblk4;
            if (ntail > 0) {
                int cur_b = ent[4 * nblk4] >> 2;
                uint32_t cur_m = 1u << (ent[4 * nblk4] & 3);
                for (int t = 1; t < ntail; ++t) {
                    const int kt = ent[4 * nblk4 + t];
                    const int bt = kt >> 2;
                    if (bt == cur_b) { cur_m |= 1u << (kt & 3); }
                    else { dst[out_n++] = ((uint32_t) cur_b << 4) | cur_m; cur_b = bt; cur_m = 1u << (kt & 3); }
                }
                dst[out_n++] = ((uint32_t) cur_b << 4) | cur_m;
            }
            ccnt[q] = out_n;
        }
        return;
    }

    int base_out = 0;
    for (int s0 = 0; s0 < nval; s0 += 256) {
        const int j = s0 + tid;
        uint32_t packed = 0;
        int is_head = 0;
        if (j < nval) {
            const int k0 = ent[j];
            const int b0 = k0 >> 2;
            if (j == 0 || (ent[j - 1] >> 2) != b0) {
                is_head = 1;
                uint32_t m4 = 1u << (k0 & 3);
                int jj = j + 1;
                while (jj < nval && (ent[jj] >> 2) == b0) { m4 |= 1u << (ent[jj] & 3); ++jj; }
                packed = ((uint32_t) b0 << 4) | m4;
            }
        }
        const uint32_t bmask = (uint32_t) __ballot(is_head);
        const int w_off = __popc(bmask & ((1u << lane) - 1u));
        const int w_tot = __popc(bmask);
        if (lane == 0) { wsum[warp] = w_tot; }
        p5_lds_barrier();
        int g_off = 0, chunk_tot = 0;
#pragma unroll
        for (int ww = 0; ww < 8; ++ww) {
            if (ww < warp) g_off += wsum[ww];
            chunk_tot += wsum[ww];
        }
        if (is_head) { dst[base_out + g_off + w_off] = packed; }
        base_out += chunk_tot;
        p5_lds_barrier();
    }
    if (tid == 0) { ccnt[q] = base_out; }
}

__global__ __launch_bounds__(128) void pao_p5_qsa_merge4_packed_kernel(
        const uint32_t * __restrict__ crow, const int * __restrict__ ccnt,
        const int n_q, const int ns,
        uint32_t * __restrict__ ublk, uint16_t * __restrict__ umask, int * __restrict__ ucount, const int cap) {
    __shared__ uint32_t s_rows[4096];
    __shared__ int wsum[4];
    __shared__ int r_off[5];
    const int lane = threadIdx.x, wlane = lane & 31, warp = lane >> 5;
    const int g = blockIdx.x;
    if (lane == 0) {
        int off = 0;
        for (int qi = 0; qi < 4; ++qi) {
            const int q = 4 * g + qi;
            r_off[qi] = off;
            off += (q < n_q) ? ccnt[q] : 0;
        }
        r_off[4] = off;
    }
    p5_lds_barrier();
    const bool use_lds = (r_off[4] <= 4096);
    int cnt[4], ro[4];
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        ro[qi] = r_off[qi];
        cnt[qi] = r_off[qi + 1] - ro[qi];
    }
    if (use_lds) {
#pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            const int q = 4 * g + qi;
            if (cnt[qi] > 0) {
                const uint32_t * src = crow + (size_t) q * ns;
                uint32_t * dst = s_rows + ro[qi];
                for (int j = lane; j < cnt[qi]; j += 128) { dst[j] = src[j]; }
            }
        }
        p5_lds_barrier();
    }

    auto run_merge = [&](auto get_elem) {
        int kmax = -1, ref = -1;
#pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            if (cnt[qi] > 0) {
                const int last_b = (int) (get_elem(qi, cnt[qi] - 1) >> 4);
                if (last_b > kmax) kmax = last_b;
                if (ref < 0) ref = qi;
            }
        }
        uint32_t * ob = ublk + (size_t) g * cap;
        uint16_t * om = umask + (size_t) g * cap;
        if (kmax < 0) { if (lane == 0) ucount[g] = 0; return; }
        const int rc = cnt[ref];
        const int lo = lane == 0 ? 0 : (int) (get_elem(ref, (int)(((long long) rc * lane) / 128)) >> 4);
        const int hi = lane == 127 ? (kmax + 1) : (int) (get_elem(ref, (int)(((long long) rc * (lane + 1)) / 128)) >> 4);
        int p[4], pe[4];
#pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            int a = 0, b = cnt[qi];
            while (a < b) { const int mid = (a + b) >> 1; if ((int)(get_elem(qi, mid) >> 4) < lo) a = mid + 1; else b = mid; }
            p[qi] = a; b = cnt[qi];
            while (a < b) { const int mid = (a + b) >> 1; if ((int)(get_elem(qi, mid) >> 4) < hi) a = mid + 1; else b = mid; }
            pe[qi] = a;
        }
        int n = 0;
        {
            int pp[4]; uint32_t head[4];
#pragma unroll
            for (int qi = 0; qi < 4; ++qi) { pp[qi] = p[qi]; head[qi] = pp[qi] < pe[qi] ? (get_elem(qi, pp[qi]) >> 4) : 0x7FFFFFFFu; }
            while (true) {
                uint32_t b = min(min(head[0], head[1]), min(head[2], head[3]));
                if (b == 0x7FFFFFFFu) break;
#pragma unroll
                for (int qi = 0; qi < 4; ++qi) {
                    if (head[qi] == b) {
                        int pn = pp[qi] + 1; pp[qi] = pn;
                        head[qi] = pn < pe[qi] ? (get_elem(qi, pn) >> 4) : 0x7FFFFFFFu;
                    }
                }
                ++n;
            }
        }
        int v = n;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int prev = __shfl_up(v, off);
            if (wlane >= off) v += prev;
        }
        if (wlane == 31) wsum[warp] = v;
        p5_lds_barrier();
        int w_base = 0, total = 0;
#pragma unroll
        for (int ww = 0; ww < 4; ++ww) {
            if (ww < warp) w_base += wsum[ww];
            total += wsum[ww];
        }
        int o = w_base + v - n;
        {
            uint32_t head[4];
#pragma unroll
            for (int qi = 0; qi < 4; ++qi) { head[qi] = p[qi] < pe[qi] ? get_elem(qi, p[qi]) : 0xFFFFFFFFu; }
            while (true) {
                uint32_t b = 0x7FFFFFFFu;
#pragma unroll
                for (int qi = 0; qi < 4; ++qi) {
                    const uint32_t hb = head[qi] == 0xFFFFFFFFu ? 0x7FFFFFFFu : (head[qi] >> 4);
                    b = min(b, hb);
                }
                if (b == 0x7FFFFFFFu) break;
                uint32_t mk = 0;
#pragma unroll
                for (int qi = 0; qi < 4; ++qi) {
                    if (head[qi] != 0xFFFFFFFFu && (head[qi] >> 4) == b) {
                        mk |= (head[qi] & 0xFu) << (4 * qi);
                        int pn = p[qi] + 1; p[qi] = pn;
                        head[qi] = pn < pe[qi] ? get_elem(qi, pn) : 0xFFFFFFFFu;
                    }
                }
                ob[o] = b; om[o] = (uint16_t) mk; ++o;
            }
        }
        if (lane == 127) {
            int t = total;
            while (t & 3) { ob[t] = 0xFFFFFFFFu; om[t] = 0; ++t; }
            ucount[g] = t;
        }
    };

    if (use_lds) {
        run_merge([&](int qi, int idx) -> uint32_t { return s_rows[ro[qi] + idx]; });
    } else {
        run_merge([&](int qi, int idx) -> uint32_t { return crow[(size_t)(4 * g + qi) * ns + idx]; });
    }
}

static __device__ __forceinline__ uint16_t pao_p13_f2bf_rne(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

template<int GQA, bool HAS_MASK, bool FUSED_GATE = false, bool FUSED_FWHT64 = false>
__global__ __launch_bounds__(256) void pao_p5_qsa_g4_packed_kernel(
        const float * __restrict__ q, const uint16_t * __restrict__ pk, const uint16_t * __restrict__ pv,
        const uint16_t * __restrict__ mask, const uint32_t * __restrict__ ublk, const uint16_t * __restrict__ umask,
        const int * __restrict__ ucount, float * __restrict__ out, const qsa3_layout s,
        const char * __restrict__ gate_base = nullptr, const size_t gate_nb1 = 0, const size_t gate_nb2 = 0,
        uint16_t * __restrict__ out16 = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(RDNA3)
    NO_DEVICE_CODE;
#else
    constexpr int NROWS  = QSA3_G * GQA;
    constexpr int NTILES = NROWS / 16;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, r = lane & 15, hi = lane >> 4;
    const int g = blockIdx.x, kvh = blockIdx.y;
    __shared__ float4 part[NTILES][8][64];
    __shared__ uint4  ptile[NTILES][32];
    __shared__ float  alpha_s[NROWS];
    __shared__ float  l_s[NROWS];

    const size_t nblk = (size_t) s.nk / 4;
    const uint16_t * pkg = pk + (size_t) kvh * nblk * 1024;
    const uint16_t * pvg = pv + (size_t) kvh * nblk * 1024;
    const uint32_t * gblk = ublk + (size_t) g * s.cap;
    const uint16_t * gmsk = umask + (size_t) g * s.cap;
    const int nchunks = ucount[g] >> 2;

    v16s qf[NTILES][2];
    {
        uint16_t * stage = reinterpret_cast<uint16_t *>(&part[0][0][0]) + w * (NROWS * 32);
        const _Float16 hs = (_Float16) s.scale;
#pragma unroll
        for (int c = 0; c < NROWS / 4; ++c) {
            const int row = 4*c + (lane >> 3), dq = 4 * (lane & 7);
            const int qi = row / GQA, h = row - GQA*qi;
            const int query = QSA3_G * g + qi;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (query < s.n_q) {
                v = *reinterpret_cast<const float4 *>(reinterpret_cast<const char *>(q) + (size_t) query * s.q1 + (size_t) (kvh * s.gqa + h) * s.q2 + (size_t) (32*w + dq) * 4);
            }
            const uint16_t h0 = __builtin_bit_cast(uint16_t, (_Float16) v.x * hs), h1 = __builtin_bit_cast(uint16_t, (_Float16) v.y * hs);
            const uint16_t h2 = __builtin_bit_cast(uint16_t, (_Float16) v.z * hs), h3 = __builtin_bit_cast(uint16_t, (_Float16) v.w * hs);
            *reinterpret_cast<uint2 *>(stage + row * 32 + dq) = make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16), (uint32_t) h2 | ((uint32_t) h3 << 16));
        }
        p5_lds_barrier();
#pragma unroll
        for (int i = 0; i < NTILES; ++i)
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const uint16_t * src = stage + (16*i + r) * 32 + 16*t;
                qf[i][t] = __builtin_bit_cast(v16s, (uint4[2]){*reinterpret_cast<const uint4 *>(src), *reinterpret_cast<const uint4 *>(src + 8)});
            }
        p5_lds_barrier();
    }
    v8f O[NTILES][2];
#pragma unroll
    for (int i = 0; i < NTILES; ++i)
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int e = 0; e < 8; ++e) { O[i][t][e] = 0.f; }
    float m = -INFINITY, l = 0.f;
    const int own_row = 16*w + r, own_qi = own_row / GQA;
    const int own_query = QSA3_G * g + own_qi;
    const uint16_t * maskq = (HAS_MASK && mask && w < NTILES && own_query < s.n_q)
        ? reinterpret_cast<const uint16_t *>(reinterpret_cast<const char *>(mask) + (size_t) own_query * s.m1) : nullptr;

    auto load_desc = [&](const int c, uint4 & bb, uint32_t & m01, uint32_t & m23) {
        bb = *reinterpret_cast<const uint4 *>(gblk + 4*c);
        const uint2 mm = *reinterpret_cast<const uint2 *>(gmsk + 4*c);
        m01 = mm.x; m23 = mm.y;
    };
    auto blk_of = [&](const uint4 bb, const int j) -> int {
        const uint32_t v = j == 0 ? bb.x : j == 1 ? bb.y : j == 2 ? bb.z : bb.w;
        return v == 0xFFFFFFFFu ? 0 : (int) v;
    };
    auto load_k_raw = [&](const uint4 bb, uint4 & k0, uint4 & k1, uint4 & k2, uint4 & k3) {
        const int j = r >> 2;
        const int kb = blk_of(bb, j);
        const uint16_t * krow = pkg + (size_t) kb * 1024 + (r & 3) * 16 + w * 128;
        k0 = *reinterpret_cast<const uint4 *>(krow + 0);
        k1 = *reinterpret_cast<const uint4 *>(krow + 8);
        k2 = *reinterpret_cast<const uint4 *>(krow + 64);
        k3 = *reinterpret_cast<const uint4 *>(krow + 72);
    };
    auto mask_values = [&](uint2 v, uint32_t mk) {
        uint32_t lo = 0, hi = 0;
        if (mk & 0x1111u) lo |= 0x0000ffffu;
        if (mk & 0x2222u) lo |= 0xffff0000u;
        if (mk & 0x4444u) hi |= 0x0000ffffu;
        if (mk & 0x8888u) hi |= 0xffff0000u;
        return make_uint2(v.x & lo, v.y & hi);
    };

    uint4 bb = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
    uint32_t m01 = 0, m23 = 0;
    uint4 rk0 = {}, rk1 = {}, rk2 = {}, rk3 = {};
    if (nchunks > 0) {
        load_desc(0, bb, m01, m23);
        load_k_raw(bb, rk0, rk1, rk2, rk3);
    }

    for (int c = 0; c < nchunks; ++c) {
        v8f sc[NTILES];
        {
            const v16s k0 = __builtin_bit_cast(v16s, (uint4[2]){rk0, rk1});
            const v16s k1 = __builtin_bit_cast(v16s, (uint4[2]){rk2, rk3});
#pragma unroll
            for (int i = 0; i < NTILES; ++i) {
                sc[i] = {};
                sc[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(k0, qf[i][0], sc[i]);
                sc[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(k1, qf[i][1], sc[i]);
            }
        }

        // Async V[c] loads (deferred mask_values until after Barrier #2 + O*=alpha!)
        uint2 rv[2][4];
        {
            const int kb0 = blk_of(bb, 0), kb1 = blk_of(bb, 1), kb2 = blk_of(bb, 2), kb3 = blk_of(bb, 3);
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int d = 32*w + 16*t + r;
                rv[t][0] = *reinterpret_cast<const uint2 *>(pvg + (size_t) kb0 * 1024 + d * 4);
                rv[t][1] = *reinterpret_cast<const uint2 *>(pvg + (size_t) kb1 * 1024 + d * 4);
                rv[t][2] = *reinterpret_cast<const uint2 *>(pvg + (size_t) kb2 * 1024 + d * 4);
                rv[t][3] = *reinterpret_cast<const uint2 *>(pvg + (size_t) kb3 * 1024 + d * 4);
            }
        }

#pragma unroll
        for (int i = 0; i < NTILES; ++i) {
            if (i != w) {
                part[i][w][lane*2+0] = make_float4(sc[i][0], sc[i][1], sc[i][2], sc[i][3]);
                part[i][w][lane*2+1] = make_float4(sc[i][4], sc[i][5], sc[i][6], sc[i][7]);
            }
        }

        uint4 nbb = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
        uint32_t nm01 = 0, nm23 = 0;
        if (c + 1 < nchunks) {
            load_desc(c + 1, nbb, nm01, nm23);
            load_k_raw(nbb, rk0, rk1, rk2, rk3);
        }

        // Barrier #1: ONLY waits lgkmcnt(0); all 12 global loads (V[c]+K[c+1]) overlap Softmax!
        p5_lds_barrier();

        if (w < NTILES) {
            __builtin_amdgcn_s_setprio(1);
            float scf[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) { scf[e] = sc[w][e]; }
#pragma unroll
            for (int w2 = 0; w2 < 8; ++w2) {
                if (w2 != w) {
                    const float4 a = part[w][w2][lane*2+0], b = part[w][w2][lane*2+1];
                    scf[0] += a.x; scf[1] += a.y; scf[2] += a.z; scf[3] += a.w; scf[4] += b.x; scf[5] += b.y; scf[6] += b.z; scf[7] += b.w;
                }
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int j = e >> 1, cc = 2*(e & 1) + hi;
                const uint32_t mk = ((j < 2 ? m01 : m23) >> (16 * (j & 1))) & 0xFFFFu;
                const bool kv = (mk >> (own_qi * 4 + cc)) & 1u;
                if constexpr (HAS_MASK) {
                    if (maskq && kv) { scf[e] += qsa3_h2f(maskq[4 * blk_of(bb, j) + cc]); }
                }
                if (!kv) { scf[e] = -INFINITY; }
            }
            float mloc = scf[0];
#pragma unroll
            for (int e = 1; e < 8; ++e) { mloc = fmaxf(mloc, scf[e]); }
            mloc = fmaxf(mloc, __shfl_xor(mloc, 16));
            const float mnew  = fmaxf(m, mloc);
            const float alpha = mnew == -INFINITY ? 1.f : __builtin_amdgcn_exp2f((m - mnew) * QSA3_L2E);
            float p[8], ls = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) { p[e] = mnew == -INFINITY ? 0.f : __builtin_amdgcn_exp2f((scf[e] - mnew) * QSA3_L2E); ls += p[e]; }
            ls += __shfl_xor(ls, 16);
            l = l * alpha + ls;
            m = mnew;
            uint32_t pp[4], po[4];
#pragma unroll
            for (int e2 = 0; e2 < 4; ++e2) {
                pp[e2] = (uint32_t) qsa3_f2h(p[2*e2]) | ((uint32_t) qsa3_f2h(p[2*e2+1]) << 16);
                po[e2] = (uint32_t) __shfl_xor((int) pp[e2], 16);
            }
            uint16_t ph[16];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint16_t mine  = (e & 1) ? (uint16_t) (pp[e>>1] >> 16) : (uint16_t) (pp[e>>1] & 0xffffu);
                const uint16_t other = (e & 1) ? (uint16_t) (po[e>>1] >> 16) : (uint16_t) (po[e>>1] & 0xffffu);
                ph[2*e]   = hi ? other : mine;
                ph[2*e+1] = hi ? mine  : other;
            }
            if (hi == 0) {
                ptile[w][r*2+0] = make_uint4((uint32_t) ph[0] | ((uint32_t) ph[1] << 16), (uint32_t) ph[2] | ((uint32_t) ph[3] << 16),
                                             (uint32_t) ph[4] | ((uint32_t) ph[5] << 16), (uint32_t) ph[6] | ((uint32_t) ph[7] << 16));
                ptile[w][r*2+1] = make_uint4((uint32_t) ph[8] | ((uint32_t) ph[9] << 16), (uint32_t) ph[10] | ((uint32_t) ph[11] << 16),
                                             (uint32_t) ph[12] | ((uint32_t) ph[13] << 16), (uint32_t) ph[14] | ((uint32_t) ph[15] << 16));
                alpha_s[own_row] = alpha;
            }
            __builtin_amdgcn_s_setprio(0);
        }
        p5_lds_barrier();

        float al[NTILES];
        bool any_rescale = false;
#pragma unroll
        for (int i = 0; i < NTILES; ++i) { al[i] = alpha_s[16*i + r]; any_rescale = any_rescale || (al[i] != 1.f); }
        if (__ballot(any_rescale)) {
#pragma unroll
            for (int i = 0; i < NTILES; ++i)
#pragma unroll
                for (int t = 0; t < 2; ++t)
#pragma unroll
                    for (int e = 0; e < 8; ++e) { O[i][t][e] *= al[i]; }
        }

        v16s vf[2];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const uint2 v0 = mask_values(rv[t][0], m01 & 0xffffu);
            const uint2 v1 = mask_values(rv[t][1], m01 >> 16);
            const uint2 v2 = mask_values(rv[t][2], m23 & 0xffffu);
            const uint2 v3 = mask_values(rv[t][3], m23 >> 16);
            vf[t] = __builtin_bit_cast(v16s, (uint2[4]){v0, v1, v2, v3});
        }
#pragma unroll
        for (int i = 0; i < NTILES; ++i) {
            const v16s pf = __builtin_bit_cast(v16s, (uint4[2]){ptile[i][r*2+0], ptile[i][r*2+1]});
#pragma unroll
            for (int t = 0; t < 2; ++t) { O[i][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf[t], pf, O[i][t]); }
        }
        bb = nbb; m01 = nm01; m23 = nm23;
    }

    if (w < NTILES && hi == 0) { l_s[own_row] = l; }
    p5_lds_barrier();
    float * ostage = reinterpret_cast<float *>(&part[0][0][0]) + w * (16 * 32);
#pragma unroll
    for (int i = 0; i < NTILES; ++i) {
        const float li = l_s[16*i + r];
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int e = 0; e < 8; ++e) { ostage[r * 32 + 16*t + 2*e + hi] = li > 0.f ? O[i][t][e] / li : 0.f; }
        p5_lds_barrier();
        if constexpr (FUSED_GATE && FUSED_FWHT64) {
            float * ostage_all = reinterpret_cast<float *>(&part[0][0][0]);
            const int blk = w >> 1;
            const int r_base = (w & 1) * 8;
#pragma unroll
            for (int dr = 0; dr < 8; ++dr) {
                const int rr = r_base + dr;
                const int row = 16 * i + rr, qi = row / GQA, h = row - GQA * qi;
                const int query = QSA3_G * g + qi;
                if (query < s.n_q) {
                    float r0 = ostage_all[(2 * blk + 0) * 512 + rr * 32 + lane] * 0.125f;
                    float r1 = ostage_all[(2 * blk + 1) * 512 + rr * 32 + lane] * 0.125f;
#pragma unroll
                    for (int hb = 1; hb < 32; hb <<= 1) {
                        const float t0 = __shfl_xor(r0, hb, 32);
                        const float t1 = __shfl_xor(r1, hb, 32);
                        r0 = (lane & hb) == 0 ? (r0 + t0) : (t0 - r0);
                        r1 = (lane & hb) == 0 ? (r1 + t1) : (t1 - r1);
                    }
                    const float x0 = r0 + r1;
                    const float x1 = r0 - r1;
                    const size_t head = (size_t) (kvh * s.gqa + h);
                    const float * gp = reinterpret_cast<const float *>(gate_base + (size_t) query * gate_nb2 + head * gate_nb1) + 64 * blk;
                    const float v0 = (1.0f / (1.0f + expf(-gp[lane])))      * x0;
                    const float v1 = (1.0f / (1.0f + expf(-gp[32 + lane]))) * x1;
                    if (out != nullptr) {
                        float * dst = reinterpret_cast<float *>(reinterpret_cast<char *>(out) + (size_t) query * s.o2 + head * s.o1) + 64 * blk;
                        dst[lane]      = v0;
                        dst[32 + lane] = v1;
                    }
                    if (out16 != nullptr) {
                        uint16_t * d16 = out16 + (size_t) query * (s.o2 >> 2) + head * (s.o1 >> 2) + 64 * blk;
                        d16[lane]      = pao_p13_f2bf_rne(v0);
                        d16[32 + lane] = pao_p13_f2bf_rne(v1);
                    }
                }
            }
        } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int rr = 4*c + (lane >> 3), dq = 4 * (lane & 7);
            const int row = 16*i + rr, qi = row / GQA, h = row - GQA*qi;
            const int query = QSA3_G * g + qi;
            if (query < s.n_q) {
                const size_t head = (size_t) (kvh * s.gqa + h);
                const size_t dcol = (size_t) (32*w + dq);
                if constexpr (FUSED_GATE) {
                    const float4 ov = *reinterpret_cast<const float4 *>(ostage + rr * 32 + dq);
                    float4 gv = *reinterpret_cast<const float4 *>(gate_base + (size_t) query * gate_nb2 + head * gate_nb1 + dcol * sizeof(float));
                                        const float v0 = (1.0f / (1.0f + expf(-gv.x))) * ov.x;
                    const float v1 = (1.0f / (1.0f + expf(-gv.y))) * ov.y;
                    const float v2 = (1.0f / (1.0f + expf(-gv.z))) * ov.z;
                    const float v3 = (1.0f / (1.0f + expf(-gv.w))) * ov.w;
                    if (out != nullptr) {
                        float * dst = reinterpret_cast<float *>(reinterpret_cast<char *>(out) + (size_t) query * s.o2 + head * s.o1) + dcol;
                        *reinterpret_cast<float4 *>(dst) = make_float4(v0, v1, v2, v3);
                    }
                    if (out16 != nullptr) {
                        uint16_t * d16 = out16 + (size_t) query * (s.o2 >> 2) + head * (s.o1 >> 2) + dcol;
                        *reinterpret_cast<ushort4 *>(d16) = make_ushort4(
                            pao_p13_f2bf_rne(v0), pao_p13_f2bf_rne(v1), pao_p13_f2bf_rne(v2), pao_p13_f2bf_rne(v3));
                    }
                } else {
                    float * dst = reinterpret_cast<float *>(reinterpret_cast<char *>(out) + (size_t) query * s.o2 + head * s.o1) + dcol;
                    *reinterpret_cast<float4 *>(dst) = *reinterpret_cast<const float4 *>(ostage + rr * 32 + dq);
                }
            }
        }
        }
        p5_lds_barrier();
    }
#endif
}

bool ggml_cuda_flash_attn_ext_qsa_prefill_supported_dev(int device, const ggml_tensor * dst) {
    const auto * q=dst->src[0], * k=dst->src[1], * v=dst->src[2], * m=dst->src[3], * ids=dst->src[5];
    if (!q || !k || !v || !ids || dst->src[4] || ggml_get_op_params_i32(dst, 4) != 0 ||
            !GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[device].cc)) return false;
    float bias, softcap; memcpy(&bias, (const char *) dst->op_params+4, 4); memcpy(&softcap, (const char *) dst->op_params+8, 4);
    if (m && (m->type!=GGML_TYPE_F16 || m->nb[0]!=2 || m->ne[0]<k->ne[1] || m->ne[1]<q->ne[1] || m->ne[2]!=1 || m->ne[3]!=1)) return false;
    const bool is_f16 = (k->type==GGML_TYPE_F16 && v->type==GGML_TYPE_F16 && k->nb[0]==2 && v->nb[0]==2);
    const bool is_q8  = (pao_35b_qsa_prefill_v2_on() != 0 && k->type==GGML_TYPE_Q8_0 && v->type==GGML_TYPE_Q8_0 &&
                         k->nb[0]==sizeof(block_q8_0) && v->nb[0]==sizeof(block_q8_0) &&
                         q->ne[2]==8*k->ne[2]);
    return bias==0 && softcap==0 && q->type==GGML_TYPE_F32 && (is_f16 || is_q8) &&
        dst->type==GGML_TYPE_F32 && ids->type==GGML_TYPE_I32 &&
        q->ne[0]==256 && k->ne[0]==256 && v->ne[0]==256 && q->ne[1]>=128 && q->ne[1]<=INT_MAX &&
        k->ne[1]>0 && k->ne[1]<=1048576 && k->ne[1]%4==0 && v->ne[1]==k->ne[1] &&
        k->ne[2]>0 && k->ne[2]<=65535 && (q->ne[2]==12*k->ne[2] || q->ne[2]==8*k->ne[2]) && v->ne[2]==k->ne[2] &&
        q->ne[3]==1 && k->ne[3]==1 && v->ne[3]==1 && ggml_nelements(k)/4<=INT_MAX &&
        q->nb[0]==4 && ids->nb[0]==4 &&
        q->nb[1]%16==0 && q->nb[2]%16==0 && uintptr_t(q->data)%16==0 &&
        (is_q8 || (k->nb[1]%16==0 && k->nb[2]%16==0 && uintptr_t(k->data)%16==0)) &&
        ids->nb[1]%4==0 && uintptr_t(ids->data)%4==0 && ids->ne[0]>0 && ids->ne[0]<=2560 &&
        ids->ne[1]>=q->ne[1] && ids->ne[2]==1 && ids->ne[3]==1 && ggml_is_contiguous(dst);
}

bool ggml_cuda_flash_attn_ext_qsa_prefill_supported(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    return ggml_cuda_flash_attn_ext_qsa_prefill_supported_dev(ctx.device, dst);
}

static __global__ void qsa_pack_k(const char * src, uint16_t * dst, size_t nb1, size_t nb2, int nk, uint32_t count) {
    const uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const uint32_t d=(i%32)*8, key=(i/32)%nk, head=i/(uint32_t(nk)*32);
    const size_t group=size_t(head)*(nk/4)+key/4;
    const auto * in=reinterpret_cast<const uint4 *>(src+size_t(head)*nb2+size_t(key)*nb1+d*2);
    auto * out=reinterpret_cast<uint4 *>(dst+group*1024+(d/16)*64+(key%4)*16+d%16);
    *out=*in;
}

static __global__ void qsa_pack_v(const char * src, uint16_t * dst, size_t nb1, size_t nb2, int nk, uint32_t count) {
    const uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const uint32_t d=i%256, group=i/256, head=group/(nk/4), key=(group%(nk/4))*4;
    const char * in=src+size_t(head)*nb2+size_t(key)*nb1+d*2;
    *reinterpret_cast<ushort4 *>(dst+size_t(group)*1024+d*4)=make_ushort4(
        *reinterpret_cast<const uint16_t *>(in), *reinterpret_cast<const uint16_t *>(in+nb1),
        *reinterpret_cast<const uint16_t *>(in+2*nb1), *reinterpret_cast<const uint16_t *>(in+3*nb1));
}

static int pao_35b_p22_longctx_mask() {
    static const int m = []() {
        const char * e = getenv("PAOAI_35B_P22_LONGCTX");
        return (e && e[0]) ? atoi(e) : 7; // sealed default ON (LEAK-2 + PP-11 + sparse pack/ctkd); =0 exact P21 rollback
    }();
    return m;
}

// PaoAI Phase P22 (LEAK-2): single reusable per-device packed_k/v workspace replacing ggml_cuda_pool_leg
// Eliminates the 21x (+36.1 GiB) 1.05x-ramp GTT pool leak across 8K->1M prefill!
struct p22_qsa_pack_ws {
    std::mutex   mu;
    uint16_t   * ptr = nullptr;
    size_t       cap_elems = 0;
    cudaStream_t last_stream = nullptr;
    // Intentionally leak on process exit (reclaimed by OS/ROCr) — avoids calling hipFree after ROCr static teardown.
};
static p22_qsa_pack_ws g_p22_qsa_pack_ws[GGML_CUDA_MAX_DEVICES];

static uint16_t * p22_qsa_pack_acquire(ggml_backend_cuda_context & ctx, size_t need_elems) {
    auto & ws = g_p22_qsa_pack_ws[ctx.device];
    std::lock_guard<std::mutex> lk(ws.mu);
    cudaStream_t st = ctx.stream();
    if (ws.last_stream && ws.last_stream != st) {
        CUDA_CHECK(cudaStreamSynchronize(ws.last_stream));
    }
    if (need_elems > ws.cap_elems) {
#ifdef USE_CUDA_GRAPH
        ctx.invalidate_cuda_graphs();
#endif
        if (ws.ptr) {
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaFree(ws.ptr));
            ws.ptr = nullptr;
            ws.cap_elems = 0;
        }
        // Exact + 16 MiB slack (rounded to 4096 elems) avoids 1.5x overshoot at 1M (<= 2.02 GiB total!)
        const size_t slack = (size_t) 8ull << 20; // 8M uint16 = 16 MiB
        const size_t alloc_elems = ((need_elems + slack) + 4095ull) & ~4095ull;
        CUDA_CHECK(cudaMalloc(&ws.ptr, alloc_elems * sizeof(uint16_t)));
        ws.cap_elems = alloc_elems;
    }
    ws.last_stream = st;
    return ws.ptr;
}

bool ggml_cuda_flash_attn_ext_qsa_prefill_v2_ready(const ggml_tensor * dst) {
    if (pao_35b_qsa_prefill_v2_on() == 0 || !dst || !dst->src[0] || !dst->src[1]) return false;
    return dst->src[0]->ne[2] == 8 * dst->src[1]->ne[2];
}

static void ggml_cuda_flash_attn_ext_qsa_prefill_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate, float * out_f32, uint16_t * out_bf16, bool fuse_fwht64 = false) {
    const auto * q=dst->src[0], * k=dst->src[1], * v=dst->src[2], * m=dst->src[3], * ids=dst->src[5];
    float scale; memcpy(&scale, dst->op_params, 4);
    const int n_q = (int) q->ne[1], ns = (int) ids->ne[0], nk = (int) k->ne[1];
    const int gqa = (int) (q->ne[2] / k->ne[2]);
    const bool is_q8 = (k->type == GGML_TYPE_Q8_0);

    if (pao_35b_qsa_prefill_v2_on() != 0 && gqa == 8) {
        const int ngroups = (n_q + QSA3_G - 1) / QSA3_G;
        const int cap = (QSA3_G * ns + 3) & ~3;

        int np2 = 1; while (np2 < ns) np2 <<= 1;
        if ((size_t) np2 * sizeof(int) > 60 * 1024) np2 = 0;

        ggml_cuda_pool_alloc<uint32_t> crow(ctx.pool(), (size_t) n_q * ns);
        ggml_cuda_pool_alloc<int>      ccnt(ctx.pool(), (size_t) n_q);
        {
            const ggml_cuda_kernel_launch_params lp(dim3(n_q), dim3(256), (size_t)(np2 ? np2 : ns) * sizeof(int), ctx.stream());
            ggml_cuda_kernel_launch(pao_p5_qsa_rows_pack_kernel, lp,
                (const int *)ids->data, ids->nb[1], ns, nk, crow.get(), ccnt.get(),
                m ? (const char *)m->data : nullptr, m ? m->nb[1] : 0, np2);
            CUDA_CHECK(cudaGetLastError());
        }

        ggml_cuda_pool_alloc<uint32_t> ublk(ctx.pool(), (size_t) ngroups * cap);
        ggml_cuda_pool_alloc<uint16_t> umask(ctx.pool(), (size_t) ngroups * cap);
        ggml_cuda_pool_alloc<int>      ucount(ctx.pool(), (size_t) ngroups);
        {
            const ggml_cuda_kernel_launch_params lp(dim3(ngroups), dim3(128), 0, ctx.stream());
            ggml_cuda_kernel_launch(pao_p5_qsa_merge4_packed_kernel, lp,
                crow.get(), ccnt.get(), n_q, ns, ublk.get(), umask.get(), ucount.get(), cap);
            CUDA_CHECK(cudaGetLastError());
        }

        const int p22_m = pao_35b_p22_longctx_mask();
        const size_t k_elems = (size_t) ggml_nelements(k);
        const size_t v_elems = (size_t) ggml_nelements(v);
        const size_t k_elems_aligned = (k_elems + 15ull) & ~15ull;
        ggml_cuda_pool_alloc<uint16_t> packed_k_pool(ctx.pool(), (p22_m & 1) ? 0 : k_elems);
        ggml_cuda_pool_alloc<uint16_t> packed_v_pool(ctx.pool(), (p22_m & 1) ? 0 : v_elems);
        uint16_t * pk_ptr = nullptr;
        uint16_t * pv_ptr = nullptr;
        if (p22_m & 1) {
            uint16_t * base_ws = p22_qsa_pack_acquire(ctx, k_elems_aligned + v_elems);
            pk_ptr = base_ws;
            pv_ptr = base_ws + k_elems_aligned;
        } else {
            pk_ptr = packed_k_pool.get();
            pv_ptr = packed_v_pool.get();
        }
        const uint32_t ng_head = (uint32_t) (nk / 4);
        const uint32_t n_kvh   = (uint32_t) k->ne[2];
        const bool use_sparse_pack = is_q8 && ((p22_m & 4) != 0) && (nk >= 131072) && (ng_head > 0);
        const size_t bitset_words = use_sparse_pack ? (size_t) ((ng_head + 31u) / 32u) : 0;
        ggml_cuda_pool_alloc<uint32_t> active_bits_pool(ctx.pool(), bitset_words);
        const uint32_t * active_bits_ptr = nullptr;
        if (use_sparse_pack) {
            CUDA_CHECK(cudaMemsetAsync(active_bits_pool.get(), 0, bitset_words * sizeof(uint32_t), ctx.stream()));
            pao_p22_qsa_mark_active_kernel<<<ngroups, 256, 0, ctx.stream()>>>(
                ublk.get(), ucount.get(), cap, ng_head, active_bits_pool.get());
            active_bits_ptr = active_bits_pool.get();
        }
        if (is_q8) {
            pao_p5_qsa_pack_k_q8<<<dim3((nk + 31u) / 32u, n_kvh), 256, 0, ctx.stream()>>>(
                (const char *)k->data, pk_ptr, k->nb[1], k->nb[2], (uint32_t)nk, ng_head, active_bits_ptr);
            pao_p5_qsa_pack_v_q8<<<dim3((ng_head + 7u) / 8u, n_kvh), 256, 0, ctx.stream()>>>(
                (const char *)v->data, pv_ptr, v->nb[1], v->nb[2], ng_head, active_bits_ptr);
            CUDA_CHECK(cudaGetLastError());
        } else {
            const int64_t nk_vec = ggml_nelements(k) / 8;
            const int64_t nv_vec = ggml_nelements(v) / 4;
            qsa_pack_k<<<(int)((nk_vec + 255) / 256), 256, 0, ctx.stream()>>>(
                (const char *)k->data, pk_ptr, k->nb[1], k->nb[2], nk, nk_vec);
            qsa_pack_v<<<(int)((nv_vec + 255) / 256), 256, 0, ctx.stream()>>>(
                (const char *)v->data, pv_ptr, v->nb[1], v->nb[2], nk, nv_vec);
            CUDA_CHECK(cudaGetLastError());
        }

        qsa3_layout layout{q->nb[1], q->nb[2], dst->nb[1], dst->nb[2], m ? m->nb[1] : 0,
                           k->nb[1], v->nb[1], k->nb[2], v->nb[2], nk, n_q, gqa, cap, scale};
        const ggml_cuda_kernel_launch_params launch(dim3(ngroups, k->ne[2]), dim3(256), 0, ctx.stream());
        if (gate != nullptr) {
            if (fuse_fwht64) {
                if (m) {
                    ggml_cuda_kernel_launch(pao_p5_qsa_g4_packed_kernel<8, true, true, true>, launch,
                        (const float *)q->data, pk_ptr, pv_ptr, (const uint16_t *)m->data,
                        ublk.get(), umask.get(), ucount.get(), out_f32, layout,
                        (const char *)gate->data, gate->nb[1], gate->nb[2], out_bf16);
                } else {
                    ggml_cuda_kernel_launch(pao_p5_qsa_g4_packed_kernel<8, false, true, true>, launch,
                        (const float *)q->data, pk_ptr, pv_ptr, nullptr,
                        ublk.get(), umask.get(), ucount.get(), out_f32, layout,
                        (const char *)gate->data, gate->nb[1], gate->nb[2], out_bf16);
                }
            } else if (m) {
                ggml_cuda_kernel_launch(pao_p5_qsa_g4_packed_kernel<8, true, true, false>, launch,
                    (const float *)q->data, pk_ptr, pv_ptr, (const uint16_t *)m->data,
                    ublk.get(), umask.get(), ucount.get(), out_f32, layout,
                    (const char *)gate->data, gate->nb[1], gate->nb[2], out_bf16);
            } else {
                ggml_cuda_kernel_launch(pao_p5_qsa_g4_packed_kernel<8, false, true, false>, launch,
                    (const float *)q->data, pk_ptr, pv_ptr, nullptr,
                    ublk.get(), umask.get(), ucount.get(), out_f32, layout,
                    (const char *)gate->data, gate->nb[1], gate->nb[2], out_bf16);
            }
        } else if (m) {
            ggml_cuda_kernel_launch(pao_p5_qsa_g4_packed_kernel<8, true, false>, launch,
                (const float *)q->data, pk_ptr, pv_ptr, (const uint16_t *)m->data,
                ublk.get(), umask.get(), ucount.get(), (float *)dst->data, layout,
                (const char *)nullptr, (size_t)0, (size_t)0, (uint16_t *)nullptr);
        } else {
            ggml_cuda_kernel_launch(pao_p5_qsa_g4_packed_kernel<8, false, false>, launch,
                (const float *)q->data, pk_ptr, pv_ptr, nullptr,
                ublk.get(), umask.get(), ucount.get(), (float *)dst->data, layout,
                (const char *)nullptr, (size_t)0, (size_t)0, (uint16_t *)nullptr);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    // QSA_DIRECT: -1/auto picks direct f16 reads when the attention is small against the cache
    // (the pack is O(n_kv) per ubatch), 0 always packs, 1 always reads direct. Both paths are bit-identical.
    static const int qsa_direct_cfg = getenv("QSA_DIRECT") ? atoi(getenv("QSA_DIRECT")) : -1;
    const bool qsa_direct = qsa_direct_cfg == 1 || (qsa_direct_cfg < 0 && (size_t) n_q * 32 < (size_t) nk);
    ggml_cuda_pool_alloc<uint16_t> packed_k(ctx.pool(), qsa_direct ? 0 : ggml_nelements(k));
    ggml_cuda_pool_alloc<uint16_t> packed_v(ctx.pool(), qsa_direct ? 0 : ggml_nelements(v));
    if (!qsa_direct) {
        const uint32_t count_k=ggml_nelements(k)/8, count_v=ggml_nelements(v)/4;
        qsa_pack_k<<<(count_k+255)/256,256,0,ctx.stream()>>>((const char *)k->data,packed_k.get(),k->nb[1],k->nb[2],nk,count_k);
        qsa_pack_v<<<(count_v+255)/256,256,0,ctx.stream()>>>((const char *)v->data,packed_v.get(),v->nb[1],v->nb[2],nk,count_v);
        CUDA_CHECK(cudaGetLastError());
    }
    const int ngroups = (n_q + QSA3_G - 1) / QSA3_G;
    const int cap = (QSA3_G * ns + 3) & ~3;
    ggml_cuda_pool_alloc<uint32_t> ublk(ctx.pool(), (size_t) ngroups * cap);
    ggml_cuda_pool_alloc<uint16_t> umask(ctx.pool(), (size_t) ngroups * cap);
    ggml_cuda_pool_alloc<int>      ucount(ctx.pool(), (size_t) ngroups);
    ggml_cuda_pool_alloc<int>      srow(ctx.pool(), (size_t) n_q * ns);
    ggml_cuda_pool_alloc<int>      sflag(ctx.pool(), (size_t) n_q);
    {
        // bitonic row sort over the next power of two (GGML_QSA_RANKSORT=1: the O(n^2) rank sort)
        static const bool ranksort = getenv("GGML_QSA_RANKSORT") && atoi(getenv("GGML_QSA_RANKSORT")) != 0;
        int np2 = 1; while (np2 < ns) np2 <<= 1;
        if (ranksort || (size_t) np2 * sizeof(int) > 60 * 1024) np2 = 0;
        const ggml_cuda_kernel_launch_params launch(dim3(n_q), dim3(256), (size_t) (np2 ? np2 : ns) * sizeof(int), ctx.stream());
        ggml_cuda_kernel_launch(qsa3_rows_kernel, launch, (const int *) ids->data, ids->nb[1], ns, nk, srow.get(), sflag.get(), m ? (const char *)m->data : nullptr, m ? m->nb[1] : 0, np2);
        CUDA_CHECK(cudaGetLastError());
        const ggml_cuda_kernel_launch_params launch2(dim3(ngroups), dim3(QSA3_MERGE_LANES), (size_t) QSA3_G * ns * sizeof(int), ctx.stream());
        ggml_cuda_kernel_launch(qsa3_merge_kernel, launch2, (const int *) ids->data, ids->nb[1], n_q, ns, nk,
                                (const int *) srow.get(), (const int *) sflag.get(), ublk.get(), umask.get(), ucount.get(), cap);
        CUDA_CHECK(cudaGetLastError());
    }
    qsa3_layout layout{q->nb[1], q->nb[2], dst->nb[1], dst->nb[2], m ? m->nb[1] : 0,
                       k->nb[1], v->nb[1], k->nb[2], v->nb[2], nk, n_q, gqa, cap, scale};
    const ggml_cuda_kernel_launch_params launch(dim3(ngroups, k->ne[2]), dim3(256), 0, ctx.stream());
    if (gqa == 8) {
        if (qsa_direct) {
            ggml_cuda_kernel_launch(qsa3_attn_kernel<true, 8>, launch, (const float *) q->data, (const uint16_t *) k->data, (const uint16_t *) v->data,
                                    m ? (const uint16_t *) m->data : nullptr, (const uint32_t *) ublk.get(), (const uint16_t *) umask.get(),
                                    (const int *) ucount.get(), (float *) dst->data, layout);
        } else {
            ggml_cuda_kernel_launch(qsa3_attn_kernel<false, 8>, launch, (const float *) q->data, packed_k.get(), packed_v.get(),
                                    m ? (const uint16_t *) m->data : nullptr, (const uint32_t *) ublk.get(), (const uint16_t *) umask.get(),
                                    (const int *) ucount.get(), (float *) dst->data, layout);
        }
    } else {
        if (qsa_direct) {
            ggml_cuda_kernel_launch(qsa3_attn_kernel<true, 12>, launch, (const float *) q->data, (const uint16_t *) k->data, (const uint16_t *) v->data,
                                    m ? (const uint16_t *) m->data : nullptr, (const uint32_t *) ublk.get(), (const uint16_t *) umask.get(),
                                    (const int *) ucount.get(), (float *) dst->data, layout);
        } else {
            ggml_cuda_kernel_launch(qsa3_attn_kernel<false, 12>, launch, (const float *) q->data, packed_k.get(), packed_v.get(),
                                    m ? (const uint16_t *) m->data : nullptr, (const uint32_t *) ublk.get(), (const uint16_t *) umask.get(),
                                    (const int *) ucount.get(), (float *) dst->data, layout);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

#endif

void ggml_cuda_flash_attn_ext_qsa_prefill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_flash_attn_ext_qsa_prefill_impl(ctx, dst, nullptr, (float *) dst->data, nullptr);
}

void ggml_cuda_flash_attn_ext_qsa_prefill_gated(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate, float * out_f32, uint16_t * out_bf16, bool fuse_fwht64) {
    GGML_ASSERT(gate != nullptr && ggml_cuda_flash_attn_ext_qsa_prefill_v2_ready(dst));
    ggml_cuda_flash_attn_ext_qsa_prefill_impl(ctx, dst, gate, out_f32, out_bf16, fuse_fwht64);
}
