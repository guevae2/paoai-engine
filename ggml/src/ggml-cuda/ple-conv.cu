#include "ple-conv.cuh"
#include "conv-tail.cuh"
#include "unary.cuh"
#include <cmath>

#if defined(__HIP_PLATFORM_AMD__)
// the unfused graph multiplies in one kernel and adds in another: keep the two roundings apart
static __device__ __forceinline__ float ple_mul_rn(const float a, const float b) { float r; asm("v_mul_f32_e32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b)); return r; }
static __device__ __forceinline__ float ple_add_rn(const float a, const float b) { float r; asm("v_add_f32_e32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b)); return r; }
#else
static __device__ __forceinline__ float ple_mul_rn(const float a, const float b) { return __fmul_rn(a, b); }
static __device__ __forceinline__ float ple_add_rn(const float a, const float b) { return __fadd_rn(a, b); }
#endif

// columns [tail_from, T+H) of every channel row of the concat: what the history copies read
static __global__ void ple_concat_tail(const float * __restrict__ state, const float * __restrict__ x, float * __restrict__ out,
                                       const int C, const int T, const int H, const int tail_from, const int row_stride) {
    const int ncols = T + H - tail_from;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t) C * ncols) {
        return;
    }
    const int c = (int) (idx / ncols), j = tail_from + (int) (idx % ncols);
    out[(size_t) c * row_stride + j] = (j < H) ? state[c * H + j] : x[(size_t) (j - H) * C + c];
}

static __device__ __forceinline__ float ple_weight(const half w) { return __half2float(w); }
static __device__ __forceinline__ float ple_weight(const float w) { return w; }

template <int K, int DIL, int TT, typename TW>
static __global__ void __launch_bounds__(256) ple_conv_kernel(const float * __restrict__ state, const float * __restrict__ x,
        const TW * __restrict__ w, float * __restrict__ y, const int C, const int T) {
    constexpr int H = (K - 1) * DIL, WIN = H + 1;
    const int c = blockIdx.x * 256 + threadIdx.x, t0 = blockIdx.y * TT;
    if (c >= C) {
        return;
    }
    float wr[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
        wr[k] = ple_weight(w[c * K + k]);
    }
    float win[WIN];
    auto ld = [&](int jp) -> float {
        return (jp < H) ? state[c * H + jp] : ((jp - H) < T ? x[(size_t) (jp - H) * C + c] : 0.0f);
    };
#pragma unroll
    for (int k = 0; k < WIN; ++k) {
        win[k] = ld(t0 + k);
    }
    const int tend = min(T, t0 + TT);
    for (int t = t0; t < tend; ++t) {
        float s = ple_mul_rn(win[0], wr[0]);
#pragma unroll
        for (int k = 1; k < K; ++k) {
            s = ple_add_rn(s, ple_mul_rn(win[k * DIL], wr[k]));
        }
        y[(size_t) t * C + c] = ggml_cuda_op_silu_single(s);
#pragma unroll
        for (int k = 0; k < WIN - 1; ++k) {
            win[k] = win[k + 1];
        }
        win[WIN - 1] = ld(t + WIN);
    }
}

// tap k: CONT(TRANSPOSE(VIEW of the concat at column k*dil, [T, C]))
static int ple_tap_index(const ggml_tensor * t, const ggml_tensor * cc, int64_t C, int64_t T, int64_t dil, int K) {
    if (t->op != GGML_OP_CONT || !t->src[0] || t->src[0]->op != GGML_OP_TRANSPOSE || t->type != GGML_TYPE_F32 ||
        t->ne[0] != C || t->ne[1] != T || t->ne[2] != 1 || t->ne[3] != 1 || !ggml_is_contiguous(t)) {
        return -1;
    }
    const ggml_tensor * v = t->src[0]->src[0];
    if (!v || v->op != GGML_OP_VIEW || v->view_src != cc || v->ne[0] != T || v->ne[1] != C || v->ne[2] != 1 ||
        v->nb[1] != cc->nb[1] || v->view_offs % (dil * sizeof(float)) != 0) {
        return -1;
    }
    const int64_t k = (int64_t) (v->view_offs / (dil * sizeof(float)));
    return (k >= 0 && k < K) ? (int) k : -1;
}

// the weight operand of a tap MUL: reshape <- CONT <- VIEW of column k of the [K, C] weight, behind a cast(F32) when it is F16
static const ggml_tensor * ple_weight_root(const ggml_tensor * wk, int64_t C, int k) {
    if (wk->type != GGML_TYPE_F32 || ggml_nelements(wk) != C) {
        return nullptr;
    }
    const bool cast = wk->op == GGML_OP_CPY;
    const ggml_tensor * src = cast ? wk->src[0] : wk;
    while (src && (src->op == GGML_OP_RESHAPE || src->op == GGML_OP_VIEW)) {
        src = src->src[0];
    }
    if (!src || src->op != GGML_OP_CONT) {
        return nullptr;
    }
    const ggml_tensor * wv = src->src[0];
    if (!wv || wv->op != GGML_OP_VIEW || !wv->view_src) {
        return nullptr;
    }
    const ggml_tensor * W = wv->view_src;
    if ((cast ? W->type != GGML_TYPE_F16 : W->type != GGML_TYPE_F32) || W->ne[1] != C || W->ne[2] != 1 || W->ne[3] != 1 ||
        !ggml_is_contiguous(W) || wv->ne[0] != 1 || wv->ne[1] != C || wv->nb[1] != W->nb[1] ||
        wv->view_offs != (size_t) k * ggml_element_size(W)) {
        return nullptr;
    }
    return W;
}

static bool ple_conv_check(const ggml_cgraph * cgraph, int i, ggml_cuda_ple_conv_match & m) {
    if (i < 0 || i + 2 >= cgraph->n_nodes) {
        return ggml_cuda_conv_reject("ple_conv", "check 1", i);
    }
    const ggml_tensor * cc = cgraph->nodes[i];
    if (cc->op != GGML_OP_CONCAT || cc->type != GGML_TYPE_F32 || ggml_get_op_params_i32(cc, 0) != 0 ||
        (cc->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_cuda_conv_next_is_noop(cgraph, i)) {
        return ggml_cuda_conv_reject("ple_conv", "check 2", i);
    }
    const ggml_tensor * st = cc->src[0];
    const ggml_tensor * tr = cc->src[1];
    if (!st || !tr || st->type != GGML_TYPE_F32 || tr->type != GGML_TYPE_F32 || tr->op != GGML_OP_TRANSPOSE || !tr->view_src) {
        return ggml_cuda_conv_reject("ple_conv", "check 3", i);
    }
    int64_t C = 0, T = 0;
    const ggml_tensor * x = ggml_cuda_conv_activation(tr, C, T);
    if (!x) {
        return ggml_cuda_conv_reject("ple_conv", "check 4", i);
    }
    constexpr int K = 4, DIL = 3, H = (K - 1) * DIL;
    if (st->ne[0] != H || st->ne[1] != C || st->ne[2] != 1 || st->ne[3] != 1 || !ggml_is_contiguous(st)) {
        return ggml_cuda_conv_reject("ple_conv", "check 5", i);
    }
    if (tr->ne[0] != T || tr->ne[1] != C || tr->ne[2] != 1 || tr->view_offs != 0) {
        return ggml_cuda_conv_reject("ple_conv", "check 6", i);
    }
    if (cc->ne[0] != T + H || cc->ne[1] != C || cc->ne[2] != 1 || cc->ne[3] != 1 || !ggml_is_contiguous(cc) || T < 256 || C % 256 != 0) {
        return ggml_cuda_conv_reject("ple_conv", "check 7", i);
    }

    // Every later reader of the concat must be a tail reader or one of the four taps. Between the first tap and the
    // SiLU every node must belong to the chain, because the direct kernel replaces all of them.
    int64_t tail_from = T + H;
    int first_tap = -1, silu = -1;
    int n_taps = 0;
    const ggml_tensor * tap_out[K] = { nullptr, nullptr, nullptr, nullptr }; // latest value of tap k: CONT, then its MUL
    const ggml_tensor * W = nullptr;
    const ggml_tensor * chain = nullptr;                                      // running ADD chain (starts at tap 0's MUL)
    for (int n = i + 1; n < cgraph->n_nodes; ++n) {
        const ggml_tensor * t = cgraph->nodes[n];
        const bool reads_cc = ggml_cuda_reads(t, cc);
        if (silu >= 0) {
            if (reads_cc && !ggml_cuda_conv_tail_reader(t, cc, H, tail_from)) {
                return ggml_cuda_conv_reject("ple_conv", "check 8", n);
            }
            continue;
        }
        if (reads_cc) {
            const int k = ple_tap_index(t, cc, C, T, DIL, K);
            if (k >= 0) {
                if (tap_out[k] != nullptr) {
                    return ggml_cuda_conv_reject("ple_conv", "check 9", n);
                }
                if (first_tap < 0) {
                    first_tap = n;
                }
                tap_out[k] = t;
                ++n_taps;
                continue;
            }
            if (t->op == GGML_OP_VIEW || t->op == GGML_OP_TRANSPOSE) {
                // a tap view or its transpose (no-ops), or a tail view
                if (t->op == GGML_OP_VIEW && ggml_cuda_conv_tail_view_col(t, cc, H) >= 0) {
                    tail_from = std::min(tail_from, ggml_cuda_conv_tail_view_col(t, cc, H));
                    continue;
                }
                if (t->op == GGML_OP_VIEW && t->ne[0] == T && t->ne[1] == C && t->nb[1] == cc->nb[1] && t->view_offs % (DIL * sizeof(float)) == 0 && (int64_t) (t->view_offs / (DIL * sizeof(float))) < K) {
                    continue;
                }
                if (t->op == GGML_OP_TRANSPOSE && t->src[0] && t->src[0]->op == GGML_OP_VIEW && t->src[0]->view_src == cc && t->src[0]->ne[0] == T) {
                    continue;
                }
                return ggml_cuda_conv_reject("ple_conv", "check 10", n);
            }
            if (first_tap >= 0) {
                return false; // a tail CONT/CPY inside the chain window would be skipped with it
            }
            if (!ggml_cuda_conv_tail_reader(t, cc, H, tail_from)) {
                return ggml_cuda_conv_reject("ple_conv", "check 11", n);
            }
            continue;
        }
        if (first_tap < 0) {
            continue; // unrelated work before the chain is computed normally
        }
        // inside the chain window: only the chain's own nodes
        if (t->op == GGML_OP_MUL) {
            const ggml_tensor * a = t->src[0];
            const ggml_tensor * b = t->src[1];
            int k = -1;
            for (int q = 0; q < K; ++q) {
                if (tap_out[q] && tap_out[q]->op == GGML_OP_CONT && (tap_out[q] == a || tap_out[q] == b)) {
                    k = q;
                }
            }
            if (k < 0 || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[0] != C || t->ne[1] != T || t->ne[2] != 1) {
                return ggml_cuda_conv_reject("ple_conv", "check 12", n);
            }
            const ggml_tensor * Wk = ple_weight_root(tap_out[k] == a ? b : a, C, k);
            if (!Wk || (W && W != Wk)) {
                return ggml_cuda_conv_reject("ple_conv", "check 13", n);
            }
            W = Wk;
            tap_out[k] = t;
            if (k == 0) {
                chain = t;
            }
            continue;
        }
        if (t->op == GGML_OP_ADD) {
            if (!chain || t->src[0] != chain || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
                return ggml_cuda_conv_reject("ple_conv", "check 14", n);
            }
            int k = -1;
            for (int q = 1; q < K; ++q) {
                if (tap_out[q] && tap_out[q]->op == GGML_OP_MUL && tap_out[q] == t->src[1]) {
                    k = q;
                }
            }
            if (k < 0) {
                return ggml_cuda_conv_reject("ple_conv", "check 15", n);
            }
            tap_out[k] = t; // consumed
            chain = t;
            continue;
        }
        if (t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SILU && chain && t->src[0] == chain) {
            if (n_taps != K || !W || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[0] != C || t->ne[1] != T) {
                return ggml_cuda_conv_reject("ple_conv", "check 16", n);
            }
            silu = n;
            continue;
        }
        if (t->op == GGML_OP_CONT || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_CPY) {
            // weight column plumbing: must not read the concat (checked above) and must lead to a tap MUL
            continue;
        }
        return ggml_cuda_conv_reject("ple_conv", "check 17", n);
    }
    if (silu < 0 || first_tap < 0 || n_taps != K || !W) {
        return ggml_cuda_conv_reject("ple_conv", "check 18", i);
    }
    // chain intermediates feed only the chain: the direct kernel never produces them
    for (int n = first_tap; n < silu; ++n) {
        const ggml_tensor * t = cgraph->nodes[n];
        if (t->op == GGML_OP_CONT || t->op == GGML_OP_MUL || t->op == GGML_OP_ADD || t->op == GGML_OP_CPY) {
            if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_cuda_conv_readers(cgraph, n + 1, t, nullptr) != 1) {
                return ggml_cuda_conv_reject("ple_conv", "chain intermediate has another reader", n);
            }
        }
    }
    m.concat_idx = i; m.first_tap_idx = first_tap; m.silu_idx = silu;
    m.x = x; m.state = st; m.concat = cc; m.w = W; m.out = cgraph->nodes[silu];
    m.C = C; m.T = T; m.H = H; m.K = K; m.dil = DIL; m.tail_from = std::max<int64_t>(0, tail_from);
    return true;
}

bool ggml_cuda_ple_conv_match_at_concat(const ggml_cgraph * cgraph, int i, ggml_cuda_ple_conv_match & m) {
    return ple_conv_check(cgraph, i, m);
}

bool ggml_cuda_ple_conv_match_at_tap(const ggml_cgraph * cgraph, int i, ggml_cuda_ple_conv_match & m) {
    const ggml_tensor * t = cgraph->nodes[i];
    if (t->op != GGML_OP_CONT || !t->src[0] || t->src[0]->op != GGML_OP_TRANSPOSE || !t->src[0]->src[0] ||
        t->src[0]->src[0]->op != GGML_OP_VIEW || !t->src[0]->src[0]->view_src) {
        return false;
    }
    const ggml_tensor * cc = t->src[0]->src[0]->view_src;
    if (cc->op != GGML_OP_CONCAT) {
        return false;
    }
    for (int c = i - 1; c >= 0; --c) {
        if (cgraph->nodes[c] == cc) {
            return ple_conv_check(cgraph, c, m) && m.first_tap_idx == i;
        }
    }
    return false;
}

void ggml_cuda_ple_conv_write_tail(ggml_backend_cuda_context & ctx, const ggml_cuda_ple_conv_match & m) {
    const int ncols = (int) (m.T + m.H - m.tail_from);
    if (ncols <= 0) {
        return;
    }
    const int64_t n = m.C * ncols;
    ple_concat_tail<<<(unsigned) ((n + 255) / 256), 256, 0, ctx.stream()>>>((const float *) m.state->data, (const float *) m.x->data,
        (float *) m.concat->data, (int) m.C, (int) m.T, (int) m.H, (int) m.tail_from, (int) (m.concat->nb[1] / sizeof(float)));
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_ple_conv_direct(ggml_backend_cuda_context & ctx, const ggml_cuda_ple_conv_match & m) {
    constexpr int TT = 128;
    GGML_ASSERT(m.K == 4 && m.dil == 3);
    dim3 grid((unsigned) (m.C / 256), (unsigned) ((m.T + TT - 1) / TT));
    if (m.w->type == GGML_TYPE_F16) {
        ple_conv_kernel<4, 3, TT, half><<<grid, 256, 0, ctx.stream()>>>((const float *) m.state->data, (const float *) m.x->data,
            (const half *) m.w->data, (float *) m.out->data, (int) m.C, (int) m.T);
    } else {
        ple_conv_kernel<4, 3, TT, float><<<grid, 256, 0, ctx.stream()>>>((const float *) m.state->data, (const float *) m.x->data,
            (const float *) m.w->data, (float *) m.out->data, (int) m.C, (int) m.T);
    }
    CUDA_CHECK(cudaGetLastError());
}

// PaoAI Phase P13 (Bit 2): single-pass PLE grouped_norm(key) + grouped_norm(hidden) + dot/signed-sqrt/sigmoid gate
// + value*gate + grouped_norm(conv). 1024 threads/WG per (hc_stream, token) (32 waves/CU = full wave occupancy!),
// 2 elems/thread (tid, tid+1024) matching stock rms_norm_f32<1024> reduction order bit-for-bit, 0 spills, 128 B LDS.
static __device__ __forceinline__ void pao_p13_lds_barrier() {
#if defined(__HIP_PLATFORM_AMD__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

template <bool WRITE_GATED>
static __global__ void __launch_bounds__(1024, 1) pao_p13_ple_gate_norm_2048_kernel(
        const float * __restrict__ key,
        const float * __restrict__ hidden,
        const float * __restrict__ value,
        const float * __restrict__ w_key,
        const float * __restrict__ w_qry,
        const float * __restrict__ w_conv,
        float * __restrict__ gate_out,
        float * __restrict__ gated_out,
        float * __restrict__ norm_out,
        const int hc,
        const int T,
        const float eps,
        const float inv_sqrt_d) {
    __shared__ float sm[32];
    __shared__ float sm_res[4];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = (int) blockIdx.x;
    const int t    = (int) blockIdx.y;
    if (h >= hc || t >= T) return;

    const size_t row_off = ((size_t) t * (size_t) hc + (size_t) h) * 2048u;
    const size_t w_off   = (size_t) h * 2048u;
    const size_t v_off   = (size_t) t * 2048u;
    const int c0 = tid;
    const int c1 = tid + 1024;

    auto block_sum = [&](float v, int slot) -> float {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off, 32);
        }
        if (lane == 0) sm[warp] = v;
        pao_p13_lds_barrier();
        if (warp == 0) {
            float tot = sm[lane];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                tot += __shfl_xor_sync(0xffffffffu, tot, off, 32);
            }
            if (lane == 0) sm_res[slot] = tot;
        }
        pao_p13_lds_barrier();
        return sm_res[slot];
    };

    float k0 = key[row_off + c0];
    float k1 = key[row_off + c1];
    const float ksq = block_sum(ple_add_rn(ple_mul_rn(k0, k0), ple_mul_rn(k1, k1)), 0);
    const float sk  = rsqrtf(ksq / 2048.0f + eps);
    k0 = ple_mul_rn(ple_mul_rn(sk, k0), w_key[w_off + c0]);
    k1 = ple_mul_rn(ple_mul_rn(sk, k1), w_key[w_off + c1]);

    float q0 = hidden[row_off + c0];
    float q1 = hidden[row_off + c1];
    const float qsq = block_sum(ple_add_rn(ple_mul_rn(q0, q0), ple_mul_rn(q1, q1)), 1);
    const float sq  = rsqrtf(qsq / 2048.0f + eps);
    q0 = ple_mul_rn(ple_mul_rn(sq, q0), w_qry[w_off + c0]);
    q1 = ple_mul_rn(ple_mul_rn(sq, q1), w_qry[w_off + c1]);

    const float dot = block_sum(ple_add_rn(ple_mul_rn(k0, q0), ple_mul_rn(k1, q1)), 2);
    const float s   = dot * inv_sqrt_d;
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    const float g   = 1.0f / (1.0f + expf(-(sgn * mag)));
    if (tid == 0 && gate_out != nullptr) {
        gate_out[(size_t) t * (size_t) hc + (size_t) h] = g;
    }

    const float g0 = ple_mul_rn(value[v_off + c0], g);
    const float g1 = ple_mul_rn(value[v_off + c1], g);
    if constexpr (WRITE_GATED) {
        gated_out[row_off + c0] = g0;
        gated_out[row_off + c1] = g1;
    }

    const float gsq = block_sum(ple_add_rn(ple_mul_rn(g0, g0), ple_mul_rn(g1, g1)), 3);
    const float sc  = rsqrtf(gsq / 2048.0f + eps);
    norm_out[row_off + c0] = ple_mul_rn(ple_mul_rn(sc, g0), w_conv[w_off + c0]);
    norm_out[row_off + c1] = ple_mul_rn(ple_mul_rn(sc, g1), w_conv[w_off + c1]);
}

// PaoAI Phase P13 (Bit 3): PLE dilated causal conv + SiLU + ResAdd3 (hidden + (gated + silu(conv)))
// ADD_MODE=1 reads gated directly; ADD_MODE=2 computes value*gate_scalar on the fly (eliminates 256 MiB gated R+W!)
template <int K, int DIL, int TT, typename TW, int ADD_MODE>
static __global__ void __launch_bounds__(256) pao_p13_ple_conv_add3_kernel(
        const float * __restrict__ state,
        const float * __restrict__ x,
        const TW * __restrict__ w,
        const float * __restrict__ hidden,
        const float * __restrict__ gated,
        const float * __restrict__ value,
        const float * __restrict__ gate_scalar,
        float * __restrict__ y,
        const int C,
        const int T,
        const int hc) {
    constexpr int H = (K - 1) * DIL, WIN = H + 1;
    const int c = blockIdx.x * 256 + threadIdx.x, t0 = blockIdx.y * TT;
    if (c >= C) return;
    float wr[K];
#pragma unroll
    for (int k = 0; k < K; ++k) wr[k] = ple_weight(w[c * K + k]);
    float win[WIN];
    auto ld = [&](int jp) -> float {
        return (jp < H) ? state[c * H + jp] : ((jp - H) < T ? x[(size_t) (jp - H) * C + c] : 0.0f);
    };
#pragma unroll
    for (int k = 0; k < WIN; ++k) win[k] = ld(t0 + k);
    const int tend = min(T, t0 + TT);
    const int h_idx = c >> 11;      // n_embd = 2048
    const int e_idx = c & 2047;
    for (int t = t0; t < tend; ++t) {
        float s = ple_mul_rn(win[0], wr[0]);
#pragma unroll
        for (int k = 1; k < K; ++k) s = ple_add_rn(s, ple_mul_rn(win[k * DIL], wr[k]));
        const float cv = ggml_cuda_op_silu_single(s);
        const size_t idx = (size_t) t * (size_t) C + (size_t) c;
        const float gv = (ADD_MODE == 2)
            ? ple_mul_rn(value[(size_t) t * 2048u + (size_t) e_idx], gate_scalar[(size_t) t * (size_t) hc + (size_t) h_idx])
            : gated[idx];
        y[idx] = ple_add_rn(hidden[idx], ple_add_rn(gv, cv));
#pragma unroll
        for (int k = 0; k < WIN - 1; ++k) win[k] = win[k + 1];
        win[WIN - 1] = ld(t + WIN);
    }
}

static const ggml_tensor * ple_strip_reshape(const ggml_tensor * t) {
    while (t && t->op == GGML_OP_RESHAPE && t->src[0]) t = t->src[0];
    return t;
}

bool ggml_cuda_ple_gate_norm_match_at(const ggml_cgraph * cgraph, int i, ggml_cuda_ple_gate_norm_match & m) {
    // Match starting at either REPEAT(value) (DFS order in build_ple: repeat precedes rms_norm(key)) or RMS_NORM(key).
    if (i < 0 || i + 15 >= cgraph->n_nodes) return false;
    auto skip_views = [&](int idx) -> int {
        while (idx < cgraph->n_nodes && (cgraph->nodes[idx]->op == GGML_OP_VIEW || cgraph->nodes[idx]->op == GGML_OP_RESHAPE)) ++idx;
        return idx;
    };
    const ggml_tensor * rep_t = nullptr;
    int rki = i;
    if (cgraph->nodes[i]->op == GGML_OP_REPEAT) {
        const ggml_tensor * rt = cgraph->nodes[i];
        if (rt->type != GGML_TYPE_F32 || rt->ne[0] != 2048 || rt->ne[1] != 4 || rt->ne[2] < 256 || rt->ne[3] != 1) return false;
        if (!rt->src[0] || rt->src[0]->ne[0] != 2048 || rt->src[0]->ne[1] != 1 || rt->src[0]->ne[2] != rt->ne[2]) return false;
        rep_t = rt;
        rki = skip_views(i + 1);
        if (rki >= cgraph->n_nodes) return false;
    }
    const ggml_tensor * rk = cgraph->nodes[rki];
    if (rk->op != GGML_OP_RMS_NORM || rk->type != GGML_TYPE_F32 || rk->ne[0] != 2048 || rk->ne[1] != 4 || rk->ne[2] < 256 || rk->ne[3] != 1) return false;
    if (rep_t && !ggml_are_same_shape(rep_t, rk)) return false;

    int p = skip_views(rki + 1);
    if (p >= cgraph->n_nodes) return false;
    const ggml_tensor * mk = cgraph->nodes[p];
    if (mk->op != GGML_OP_MUL || (mk->src[0] != rk && mk->src[1] != rk)) return false;
    const ggml_tensor * wk = (mk->src[0] == rk) ? mk->src[1] : mk->src[0];
    if (!wk || wk->type != GGML_TYPE_F32 || !ggml_is_contiguous(wk) || wk->ne[0] != 2048 || wk->ne[1] != 4) return false;

    p = skip_views(p + 1);
    if (p >= cgraph->n_nodes) return false;
    const ggml_tensor * rq = cgraph->nodes[p];
    if (rq->op != GGML_OP_RMS_NORM || rq->type != GGML_TYPE_F32 || !ggml_are_same_shape(rq, rk)) return false;
    p = skip_views(p + 1);
    if (p >= cgraph->n_nodes) return false;
    const ggml_tensor * mq = cgraph->nodes[p];
    if (mq->op != GGML_OP_MUL || (mq->src[0] != rq && mq->src[1] != rq)) return false;
    const ggml_tensor * wq = (mq->src[0] == rq) ? mq->src[1] : mq->src[0];
    if (!wq || wq->type != GGML_TYPE_F32 || !ggml_is_contiguous(wq) || wq->ne[0] != 2048 || wq->ne[1] != 4) return false;

    p = skip_views(p + 1);
    if (p >= cgraph->n_nodes) return false;
    const ggml_tensor * kq = cgraph->nodes[p];
    if (kq->op != GGML_OP_MUL || !((kq->src[0] == mk && kq->src[1] == mq) || (kq->src[0] == mq && kq->src[1] == mk))) return false;

    p = skip_views(p + 1);
    if (p >= cgraph->n_nodes) return false;
    const ggml_tensor * sr = cgraph->nodes[p];
    if (sr->op != GGML_OP_SUM_ROWS || sr->src[0] != kq) return false;

    p = skip_views(p + 1);
    if (p >= cgraph->n_nodes) return false;
    const ggml_tensor * sc = cgraph->nodes[p];
    if (sc->op != GGML_OP_SCALE || sc->src[0] != sr) return false;
    const float sc_val = ggml_get_op_params_f32(sc, 0);
    if (ggml_get_op_params_f32(sc, 1) != 0.0f) return false;

    // Next: sgn(sc) & abs(sc)->clamp->sqrt (either DFS branch order!) -> mul(sgn, mag) -> sigmoid(gate) -> mul(rep_t, gate) -> rms_norm -> mul(w_conv)
    const ggml_tensor * sgn_t = nullptr;
    const ggml_tensor * abs_t = nullptr;
    const ggml_tensor * clp_t = nullptr;
    const ggml_tensor * sqt_t = nullptr;
    const ggml_tensor * sm_t  = nullptr;
    const ggml_tensor * sig_t = nullptr;
    const ggml_tensor * gtd_t = nullptr;
    const ggml_tensor * rnc_t = nullptr;
    const ggml_tensor * mnc_t = nullptr;
    int mnc_idx = -1;
    for (int n = p + 1; n < cgraph->n_nodes && n <= p + 22; ++n) {
        const ggml_tensor * t = cgraph->nodes[n];
        if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) continue;
        if (!sgn_t && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SGN && t->src[0] == sc) { sgn_t = t; continue; }
        if (!abs_t && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_ABS && t->src[0] == sc) { abs_t = t; continue; }
        if (abs_t && !clp_t && t->op == GGML_OP_CLAMP && t->src[0] == abs_t) {
            if (fabsf(ggml_get_op_params_f32(t, 0) - 1e-6f) > 1e-9f || !std::isinf(ggml_get_op_params_f32(t, 1))) return false;
            clp_t = t; continue;
        }
        if (clp_t && !sqt_t && t->op == GGML_OP_SQRT && t->src[0] == clp_t) { sqt_t = t; continue; }
        if (sgn_t && sqt_t && !sm_t && t->op == GGML_OP_MUL &&
                ((t->src[0] == sgn_t && t->src[1] == sqt_t) || (t->src[0] == sqt_t && t->src[1] == sgn_t))) { sm_t = t; continue; }
        if (sm_t && !sig_t && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SIGMOID && t->src[0] == sm_t) { sig_t = t; continue; }
        if (!rep_t && t->op == GGML_OP_REPEAT && t->type == GGML_TYPE_F32 && ggml_are_same_shape(t, rk) &&
                t->src[0] && t->src[0]->ne[0] == 2048 && t->src[0]->ne[1] == 1 && t->src[0]->ne[2] == rk->ne[2]) { rep_t = t; continue; }
        if (sig_t && !gtd_t && t->op == GGML_OP_MUL && (t->src[0] == sig_t || t->src[1] == sig_t)) {
            const ggml_tensor * other = (t->src[0] == sig_t) ? t->src[1] : t->src[0];
            if (!rep_t && other && other->op == GGML_OP_REPEAT && other->type == GGML_TYPE_F32 && ggml_are_same_shape(other, rk) &&
                    other->src[0] && other->src[0]->ne[0] == 2048 && other->src[0]->ne[1] == 1 && other->src[0]->ne[2] == rk->ne[2]) {
                rep_t = other;
            }
            if (rep_t && other == rep_t) { gtd_t = t; continue; }
        }
        if (gtd_t && !rnc_t && t->op == GGML_OP_RMS_NORM && ple_strip_reshape(t->src[0]) == gtd_t && ggml_are_same_shape(t, rk)) { rnc_t = t; continue; }
        if (rnc_t && !mnc_t && t->op == GGML_OP_MUL && (t->src[0] == rnc_t || t->src[1] == rnc_t)) {
            mnc_t = t; mnc_idx = n; break;
        }
        return false; // unknown intervening node!
    }
    if (!mnc_t || mnc_idx < 0 || !rep_t) return false;
    const ggml_tensor * wc = (mnc_t->src[0] == rnc_t) ? mnc_t->src[1] : mnc_t->src[0];
    if (!wc || wc->type != GGML_TYPE_F32 || !ggml_is_contiguous(wc) || wc->ne[0] != 2048 || wc->ne[1] != 4) return false;

    float eps_k = 0.f, eps_q = 0.f, eps_c = 0.f;
    memcpy(&eps_k, rk->op_params, 4); memcpy(&eps_q, rq->op_params, 4); memcpy(&eps_c, rnc_t->op_params, 4);
    if (eps_k != eps_q || eps_k != eps_c) return false;

    const ggml_tensor * key_in = ple_strip_reshape(rk->src[0]);
    const ggml_tensor * hid_in = ple_strip_reshape(rq->src[0]);
    const ggml_tensor * val_in = ple_strip_reshape(rep_t->src[0]);
    if (!key_in || !hid_in || !val_in || key_in->type != GGML_TYPE_F32 || hid_in->type != GGML_TYPE_F32 || val_in->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(key_in) || !ggml_is_contiguous(hid_in) || !ggml_is_contiguous(val_in) || !ggml_is_contiguous(mnc_t) || !ggml_is_contiguous(gtd_t)) return false;

    // Verify no internal intermediate (except sig_t, gtd_t, mnc_t) is read after mnc_idx!
    for (int n = i; n < mnc_idx; ++n) {
        const ggml_tensor * t = cgraph->nodes[n];
        if (t == sig_t || t == gtd_t || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) continue;
        if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
        for (int k = mnc_idx + 1; k < cgraph->n_nodes; ++k) {
            if (ggml_cuda_reads(cgraph->nodes[k], t)) return false;
        }
    }

    m.end_idx   = mnc_idx;
    m.key       = key_in;
    m.hidden    = hid_in;
    m.value     = val_in;
    m.w_key     = wk;
    m.w_qry     = wq;
    m.w_conv    = wc;
    m.gate_out  = const_cast<ggml_tensor *>(sig_t);
    m.gated_out = const_cast<ggml_tensor *>(gtd_t);
    m.norm_out  = const_cast<ggml_tensor *>(mnc_t);
    m.eps       = eps_k;
    m.scale     = sc_val;
    m.n_embd    = rk->ne[0];
    m.hc        = rk->ne[1];
    m.T         = rk->ne[2];
    return true;
}

void ggml_cuda_op_ple_gate_norm(ggml_backend_cuda_context & ctx, const ggml_cuda_ple_gate_norm_match & m, bool write_gated) {
    const dim3 grid((unsigned) m.hc, (unsigned) m.T, 1);
    if (write_gated) {
        pao_p13_ple_gate_norm_2048_kernel<true><<<grid, 1024, 0, ctx.stream()>>>(
            (const float *) m.key->data, (const float *) m.hidden->data, (const float *) m.value->data,
            (const float *) m.w_key->data, (const float *) m.w_qry->data, (const float *) m.w_conv->data,
            (float *) m.gate_out->data, (float *) m.gated_out->data, (float *) m.norm_out->data,
            (int) m.hc, (int) m.T, m.eps, m.scale);
    } else {
        pao_p13_ple_gate_norm_2048_kernel<false><<<grid, 1024, 0, ctx.stream()>>>(
            (const float *) m.key->data, (const float *) m.hidden->data, (const float *) m.value->data,
            (const float *) m.w_key->data, (const float *) m.w_qry->data, (const float *) m.w_conv->data,
            (float *) m.gate_out->data, nullptr, (float *) m.norm_out->data,
            (int) m.hc, (int) m.T, m.eps, m.scale);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_ple_conv_direct_add3(ggml_backend_cuda_context & ctx, const ggml_cuda_ple_conv_match & m,
        const ggml_tensor * hidden, const ggml_tensor * gated,
        const ggml_tensor * value, const ggml_tensor * gate_scalar, ggml_tensor * out_res) {
    GGML_ASSERT(m.K == 4 && m.dil == 3 && m.C == 8192);
    constexpr int TT = 128;
    const dim3 grid((unsigned) (m.C / 256), (unsigned) ((m.T + TT - 1) / TT), 1);
    const bool use_vg = (value != nullptr && gate_scalar != nullptr);
    if (m.w->type == GGML_TYPE_F16) {
        if (use_vg) {
            pao_p13_ple_conv_add3_kernel<4, 3, TT, half, 2><<<grid, 256, 0, ctx.stream()>>>(
                (const float *) m.state->data, (const float *) m.x->data, (const half *) m.w->data,
                (const float *) hidden->data, nullptr, (const float *) value->data, (const float *) gate_scalar->data,
                (float *) out_res->data, (int) m.C, (int) m.T, 4);
        } else {
            pao_p13_ple_conv_add3_kernel<4, 3, TT, half, 1><<<grid, 256, 0, ctx.stream()>>>(
                (const float *) m.state->data, (const float *) m.x->data, (const half *) m.w->data,
                (const float *) hidden->data, (const float *) gated->data, nullptr, nullptr,
                (float *) out_res->data, (int) m.C, (int) m.T, 4);
        }
    } else {
        if (use_vg) {
            pao_p13_ple_conv_add3_kernel<4, 3, TT, float, 2><<<grid, 256, 0, ctx.stream()>>>(
                (const float *) m.state->data, (const float *) m.x->data, (const float *) m.w->data,
                (const float *) hidden->data, nullptr, (const float *) value->data, (const float *) gate_scalar->data,
                (float *) out_res->data, (int) m.C, (int) m.T, 4);
        } else {
            pao_p13_ple_conv_add3_kernel<4, 3, TT, float, 1><<<grid, 256, 0, ctx.stream()>>>(
                (const float *) m.state->data, (const float *) m.x->data, (const float *) m.w->data,
                (const float *) hidden->data, (const float *) gated->data, nullptr, nullptr,
                (float *) out_res->data, (int) m.C, (int) m.T, 4);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}
