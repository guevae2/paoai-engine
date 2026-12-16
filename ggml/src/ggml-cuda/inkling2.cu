#include "inkling2.cuh"

#include <cstdint>
#include <cstdlib>
#include <mutex>

// the fused kernels keep the operation order of the unfused graph where it is cheap to do so,
// __fmul_rn/__fadd_rn stop the compiler from contracting a separate MUL and ADD into one FMA

static __device__ __forceinline__ float situ_eval(
        const float g, const float u,
        const float s0, const float b0, const float s1, const float b1,
        const float s2, const float b2, const float s3, const float b3) {
    const float act = s1*tanhf(s0*g + b0) + b1;
    const float sig = 1.0f/(1.0f + expf(-g));
    const float lin = s3*tanhf(s2*u + b2) + b3;
    return __fmul_rn(__fmul_rn(act, sig), lin);
}

template <typename dst_t>
static __global__ void situ_scalar_kernel(
        const float * gate, const float * up, dst_t * dst, const int ne0, const int ne1, const int ne2, const int64_t nrows,
        const int64_t g_s1, const int64_t g_s2, const int64_t g_s3, const int64_t u_s1, const int64_t u_s2, const int64_t u_s3,
        const float s0, const float b0, const float s1, const float b1, const float s2, const float b2, const float s3, const float b3) {
    ggml_cuda_pdl_lc();
    const int i0 = blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (i0 >= ne0) {
        return;
    }

    for (int64_t row = blockIdx.y; row < nrows; row += gridDim.y) {
        const int64_t i1 = row % ne1;
        const int64_t i2 = (row / ne1) % ne2;
        const int64_t i3 = row / ((int64_t) ne1*ne2);

        const float g = gate[i3*g_s3 + i2*g_s2 + i1*g_s1 + i0];
        const float u = up  [i3*u_s3 + i2*u_s2 + i1*u_s1 + i0];
        const float v = situ_eval(g, u, s0, b0, s1, b1, s2, b2, s3, b3);
        if constexpr (std::is_same_v<dst_t, half>) {
            dst[row*ne0 + i0] = __float2half_rn(v);
        } else {
            dst[row*ne0 + i0] = v;
        }
    }
}

template <typename dst_t>
static __global__ void situ_vec4_kernel(
        const float * gate, const float * up, dst_t * dst, const int ne0_4, const int ne1, const int ne2,
        const int64_t g_s1_4, const int64_t g_s2_4, const int64_t u_s1_4, const int64_t u_s2_4,
        const float s0, const float b0, const float s1, const float b1, const float s2, const float b2, const float s3, const float b3) {
    ggml_cuda_pdl_lc();
    const int i0_4 = blockIdx.x*blockDim.x + threadIdx.x;
    ggml_cuda_pdl_sync();
    if (i0_4 >= ne0_4) {
        return;
    }

    const int64_t i1  = blockIdx.y;
    for (int64_t i2 = blockIdx.z; i2 < ne2; i2 += gridDim.z) {
        const float4 gv = reinterpret_cast<const float4 *>(gate)[i2*g_s2_4 + i1*g_s1_4 + i0_4];
        const float4 uv = reinterpret_cast<const float4 *>(up)  [i2*u_s2_4 + i1*u_s1_4 + i0_4];
        const float y0 = situ_eval(gv.x, uv.x, s0, b0, s1, b1, s2, b2, s3, b3);
        const float y1 = situ_eval(gv.y, uv.y, s0, b0, s1, b1, s2, b2, s3, b3);
        const float y2 = situ_eval(gv.z, uv.z, s0, b0, s1, b1, s2, b2, s3, b3);
        const float y3 = situ_eval(gv.w, uv.w, s0, b0, s1, b1, s2, b2, s3, b3);
        const int64_t out_idx = (i2*ne1 + i1)*ne0_4 + i0_4;
        if constexpr (std::is_same_v<dst_t, half>) {
            const half2 lo = __float22half2_rn(make_float2(y0, y1));
            const half2 hi = __float22half2_rn(make_float2(y2, y3));
            uint2 pack;
            pack.x = *reinterpret_cast<const unsigned int *>(&lo);
            pack.y = *reinterpret_cast<const unsigned int *>(&hi);
            reinterpret_cast<uint2 *>(dst)[out_idx] = pack;
        } else {
            reinterpret_cast<float4 *>(dst)[out_idx] = make_float4(y0, y1, y2, y3);
        }
    }
}

template <typename dst_t>
static void ggml_cuda_op_situ_impl(
        ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        const float * s, const float * b, dst_t * dst_data, const ggml_tensor * dst_shape) {
    GGML_ASSERT(gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32);
    GGML_ASSERT(gate->nb[0] == sizeof(float) && up->nb[0] == sizeof(float) && ggml_is_contiguous(dst_shape));
    GGML_ASSERT(ggml_are_same_shape(gate, up) && ggml_are_same_shape(gate, dst_shape));

    const int64_t ne0   = gate->ne[0];
    const int64_t ne1   = gate->ne[1];
    const int64_t ne2   = gate->ne[2];
    const int64_t ne3   = gate->ne[3];
    const int64_t g_s1  = (int64_t) (gate->nb[1]/sizeof(float));
    const int64_t g_s2  = (int64_t) (gate->nb[2]/sizeof(float));
    const int64_t g_s3  = (int64_t) (gate->nb[3]/sizeof(float));
    const int64_t u_s1  = (int64_t) (up->nb[1]/sizeof(float));
    const int64_t u_s2  = (int64_t) (up->nb[2]/sizeof(float));
    const int64_t u_s3  = (int64_t) (up->nb[3]/sizeof(float));

    const bool vec4_ok = (ne3 == 1) && (ne0 % 4 == 0) &&
        (g_s1 % 4 == 0) && (g_s2 % 4 == 0) && (u_s1 % 4 == 0) && (u_s2 % 4 == 0) &&
        ne1 <= 65535 &&
        (((uintptr_t) gate->data | (uintptr_t) up->data | (uintptr_t) dst_data) & 15u) == 0u;

    const int block_size = 256;
    if (vec4_ok) {
        const int64_t ne0_4 = ne0 / 4;
        const dim3 grid((ne0_4 + block_size - 1)/block_size, (unsigned int) ne1, (unsigned int) std::min<int64_t>(ne2, 65535));
        const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
        ggml_cuda_kernel_launch(situ_vec4_kernel<dst_t>, params,
                (const float *) gate->data, (const float *) up->data, dst_data, (int) ne0_4, (int) ne1, (int) ne2,
                g_s1 / 4, g_s2 / 4, u_s1 / 4, u_s2 / 4,
                s[0], b[0], s[1], b[1], s[2], b[2], s[3], b[3]);
        return;
    }

    const int64_t nrows = ggml_nrows(gate);
    const dim3 grid((ne0 + block_size - 1)/block_size, std::min<int64_t>(nrows, 65535), 1);
    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(situ_scalar_kernel<dst_t>, params,
            (const float *) gate->data, (const float *) up->data, dst_data, (int) ne0, (int) ne1, (int) ne2, nrows,
            g_s1, g_s2, g_s3, u_s1, u_s2, u_s3,
            s[0], b[0], s[1], b[1], s[2], b[2], s[3], b[3]);
}

void ggml_cuda_op_situ(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        const float * s, const float * b, ggml_tensor * dst) {
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    ggml_cuda_op_situ_impl<float>(ctx, gate, up, s, b, (float *) dst->data, dst);
}

void ggml_cuda_op_situ_to_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        const float * s, const float * b, half * dst_f16, const ggml_tensor * dst_shape) {
    ggml_cuda_op_situ_impl<half>(ctx, gate, up, s, b, dst_f16, dst_shape);
}

// one thread per (channel, run of tokens of one sequence). the last K columns of x stay in registers, right-aligned in
// M = GGML_CUDA_SHORT_CONV_MAX_K slots with zero weights in front, so K needs no template and the sums keep their order.
// a thread reads cur at a token before it writes dst there and never again, so dst may be cur itself when a thread has
// the whole sequence
template <bool has_dyn, bool has_res>
static __global__ void short_conv_f32(const ggml_cuda_short_conv_args a) {
    ggml_cuda_pdl_lc();
    constexpr int M = GGML_CUDA_SHORT_CONV_MAX_K;

    const int K  = a.K;
    const int K1 = K - 1;
    const int c  = blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (c >= a.C) {
        return;
    }

    float w[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        w[m] = m >= M - K ? a.w[c*K + m - (M - K)] : 0.0f;
    }

    const int n_runs = (a.Ts + a.run - 1)/a.run;
    for (int r = blockIdx.y; r < a.S*n_runs; r += gridDim.y) {
        const int s  = r / n_runs;
        const int t0 = (r - s*n_runs)*a.run;
        const int t1 = min(t0 + a.run, a.Ts);

        const float * pc = a.past + c*a.past_s1 + s*a.past_s2;
        const float * xc = a.cur + (int64_t) s*a.Ts*a.C + c;

        // x[M - K + k] is column ts + k of [past; cur^T]
        float x[M];
#pragma unroll
        for (int m = 0; m < M - 1; ++m) {
            const int j = t0 + m - (M - K);
            x[m] = j < 0 ? 0.0f : j < K1 ? pc[j] : xc[(int64_t) (j - K1)*a.C];
        }

        for (int ts = t0; ts < t1; ++ts) {
            const int64_t t = (int64_t) s*a.Ts + ts;

            x[M - 1] = xc[(int64_t) ts*a.C];

            float y = 0.0f;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                y += x[m]*w[m];
            }

            if constexpr (has_dyn) {
                const float * d = a.dyn + t*a.dyn_s1 + (c / (a.C / a.n_heads))*K;
#pragma unroll
                for (int lag = 0; lag < M; ++lag) {
                    if (lag < K) {
                        y = __fadd_rn(y, __fmul_rn(x[M - 1 - lag], d[lag]));
                    }
                }
            }

            float o = a.scale*__fadd_rn(x[M - 1], y) + a.bias;
            if constexpr (has_res) {
                o = __fadd_rn(a.res[t*a.C + c], o);
            }
            a.dst[t*a.C + c] = o;

#pragma unroll
            for (int m = 0; m < M - 1; ++m) {
                x[m] = x[m + 1];
            }

            // x now holds the K - 1 columns that end at token ts: the conv state of slot Ts - 1 - ts, if it is kept
            if (ts >= a.Ts - a.kw) {
                float * st = a.state + (a.Ts - 1 - ts)*a.state_slot_s + c*a.state_ch_s + s*a.state_seq_s;
#pragma unroll
                for (int m = 0; m < M - 1; ++m) {
                    if (m >= M - K) {
                        st[m - (M - K)] = x[m];
                    }
                }
            }
        }
    }
}

void ggml_cuda_op_short_conv(ggml_backend_cuda_context & ctx, const ggml_cuda_short_conv_args & a) {
    GGML_ASSERT(a.K >= 2 && a.K <= GGML_CUDA_SHORT_CONV_MAX_K);

    const int  block_size = 128;
    const int  n_runs     = (a.Ts + a.run - 1)/a.run;
    const dim3 grid((a.C + block_size - 1)/block_size, std::min(a.S*n_runs, 65535), 1);

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    if (a.dyn) {
        if (a.res) {
            ggml_cuda_kernel_launch(short_conv_f32<true, true>, params, a);
        } else {
            ggml_cuda_kernel_launch(short_conv_f32<true, false>, params, a);
        }
    } else {
        if (a.res) {
            ggml_cuda_kernel_launch(short_conv_f32<false, true>, params, a);
        } else {
            ggml_cuda_kernel_launch(short_conv_f32<false, false>, params, a);
        }
    }
}

// ggml_cuda_memcpy_1 is not used here: its __restrict__ pointers give read-only loads, which are not safe with PDL
template <int VEC>
static __device__ __forceinline__ void depth_mix_load(float (&v)[VEC], const float * x) {
    static_assert(VEC == 1 || VEC == 4, "depth_mix: VEC must be 1 or 4");
    if constexpr (VEC == 4) {
        const float4 x4 = *(const float4 *) x;
        v[0] = x4.x;
        v[1] = x4.y;
        v[2] = x4.z;
        v[3] = x4.w;
    } else {
        v[0] = x[0];
    }
}

// the VEC elements are stride apart, they take one access only when they are adjacent
template <int VEC>
static __device__ __forceinline__ void depth_mix_store(float * x, const float (&v)[VEC], const int stride) {
    static_assert(VEC == 1 || VEC == 4, "depth_mix: VEC must be 1 or 4");
    if constexpr (VEC == 4) {
        if (stride == 1) {
            *(float4 *) x = make_float4(v[0], v[1], v[2], v[3]);
            return;
        }
    }
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
        x[j*stride] = v[j];
    }
}

// one block per (part of n, query, token): dot products of the B stack rows and of cur with the query, softmax over the B + 1 rows, weighted sum over the part of n
// the norm of cur is a scale of its dot product
// every part computes the same dot products in the same order, so the result does not depend on n_parts
// a thread takes VEC adjacent elements per access, VEC = 4 needs n % 4 == 0 and 16 byte aligned rows
template <int block_size, int VEC>
static __global__ void depth_mix_f32(
        const float * stack, const float * cur, const float * query, float * dst, const int n, const int B, const int Q,
        const int64_t stack_s1, const int64_t stack_s2, const int64_t cur_s1, const int64_t query_s1,
        const bool norm_cur, const float eps, const float scale) {
    ggml_cuda_pdl_lc();
    constexpr int MAX = GGML_CUDA_DEPTH_MIX_MAX_ROWS;
    constexpr int NW  = block_size/WARP_SIZE;

    const int q    = blockIdx.y;
    const int t    = blockIdx.z;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    const float * qv = query + q*query_s1;
    const float * st = stack + t*stack_s2;
    const float * xc = cur   + t*cur_s1;

    // [0, B): the stack rows, MAX: cur, MAX + 1: the sum of squares of cur
    float acc[MAX + 2];
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        acc[r] = 0.0f;
    }

    ggml_cuda_pdl_sync();

    for (int i = tid*VEC; i < n; i += block_size*VEC) {
        float qi[VEC];
        depth_mix_load(qi, qv + i);
#pragma unroll
        for (int r = 0; r < MAX; ++r) {
            if (r < B) {
                float si[VEC];
                depth_mix_load(si, st + r*stack_s1 + i);
#pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    acc[r] += si[j]*qi[j];
                }
            }
        }
        float xi[VEC];
        depth_mix_load(xi, xc + i);
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
            acc[MAX]     += xi[j]*qi[j];
            acc[MAX + 1] += xi[j]*xi[j];
        }
    }

    __shared__ float s_acc[NW][MAX + 2];
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        if (r < B || r >= MAX) {
            acc[r] = warp_reduce_sum(acc[r]);
            if (lane == 0) {
                s_acc[warp][r] = acc[r];
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        if (r < B || r >= MAX) {
            acc[r] = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                acc[r] += s_acc[w][r];
            }
        }
    }

    const float sc = norm_cur ? rsqrtf(acc[MAX + 1]/n + eps) : 1.0f;

    float mx = scale*(sc*acc[MAX]);
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        if (r < B) {
            acc[r] = scale*acc[r];
            mx = fmaxf(mx, acc[r]);
        }
    }

    float p_cur = expf(scale*(sc*acc[MAX]) - mx);
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        if (r < B) {
            acc[r] = expf(acc[r] - mx);
            sum += acc[r];
        }
    }
    sum += p_cur;

    const float inv = 1.0f/sum;
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        acc[r] *= inv;
    }
    p_cur *= inv*sc;

    for (int i = (blockIdx.x*block_size + tid)*VEC; i < n; i += gridDim.x*block_size*VEC) {
        float o[VEC] = {0.0f};
#pragma unroll
        for (int r = 0; r < MAX; ++r) {
            if (r < B) {
                float si[VEC];
                depth_mix_load(si, st + r*stack_s1 + i);
#pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    o[j] += acc[r]*si[j];
                }
            }
        }
        float xi[VEC];
        depth_mix_load(xi, xc + i);
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
            o[j] += p_cur*xi[j];
        }

        // dst is [n, Q, T]
        depth_mix_store(dst + ((int64_t) t*Q + q)*n + i, o, 1);
    }
}

template <int block_size, int VEC, int MQ>
static __global__ void depth_mix_f32_mq(
        const float * stack, const float * cur, const float * query, float * dst, const int n, const int B,
        const int64_t stack_s1, const int64_t stack_s2, const int64_t cur_s1, const int64_t query_s1,
        const bool norm_cur, const float eps, const float scale) {
    ggml_cuda_pdl_lc();
    constexpr int MAX = GGML_CUDA_DEPTH_MIX_MAX_ROWS;
    constexpr int NW  = block_size/WARP_SIZE;

    const int t    = blockIdx.z;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    const float * st = stack + t*stack_s2;
    const float * xc = cur   + t*cur_s1;

    float acc[MQ][MAX];
    float acc_cur[MQ];
    float acc_ss = 0.0f;
#pragma unroll
    for (int q = 0; q < MQ; ++q) {
        acc_cur[q] = 0.0f;
#pragma unroll
        for (int r = 0; r < MAX; ++r) {
            acc[q][r] = 0.0f;
        }
    }

    ggml_cuda_pdl_sync();

    for (int i = tid*VEC; i < n; i += block_size*VEC) {
        float qi[MQ][VEC];
#pragma unroll
        for (int q = 0; q < MQ; ++q) {
            depth_mix_load(qi[q], query + q*query_s1 + i);
        }
#pragma unroll
        for (int r = 0; r < MAX; ++r) {
            if (r < B) {
                float si[VEC];
                depth_mix_load(si, st + r*stack_s1 + i);
#pragma unroll
                for (int q = 0; q < MQ; ++q) {
#pragma unroll
                    for (int j = 0; j < VEC; ++j) {
                        acc[q][r] += si[j]*qi[q][j];
                    }
                }
            }
        }
        float xi[VEC];
        depth_mix_load(xi, xc + i);
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
            acc_ss += xi[j]*xi[j];
        }
#pragma unroll
        for (int q = 0; q < MQ; ++q) {
#pragma unroll
            for (int j = 0; j < VEC; ++j) {
                acc_cur[q] += xi[j]*qi[q][j];
            }
        }
    }

    __shared__ float s_acc[NW][MAX + 1];
    __shared__ float s_w[MQ][MAX + 1];

    acc_ss = warp_reduce_sum(acc_ss);
    if (lane == 0) {
        s_acc[warp][0] = acc_ss;
    }
    __syncthreads();
    float tot_ss = 0.0f;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
        tot_ss += s_acc[w][0];
    }
    const float sc = norm_cur ? rsqrtf(tot_ss/n + eps) : 1.0f;
    __syncthreads();

#pragma unroll
    for (int q = 0; q < MQ; ++q) {
#pragma unroll
        for (int r = 0; r < MAX; ++r) {
            if (r < B) {
                const float v = warp_reduce_sum(acc[q][r]);
                if (lane == 0) {
                    s_acc[warp][r] = v;
                }
            }
        }
        const float vc = warp_reduce_sum(acc_cur[q]);
        if (lane == 0) {
            s_acc[warp][MAX] = vc;
        }
        __syncthreads();

        if (tid == 0) {
            float w_row[MAX];
            float w_cur = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                w_cur += s_acc[w][MAX];
            }
            w_cur = scale*(sc*w_cur);
            float mx = w_cur;
#pragma unroll
            for (int r = 0; r < MAX; ++r) {
                if (r < B) {
                    float s = 0.0f;
#pragma unroll
                    for (int w = 0; w < NW; ++w) {
                        s += s_acc[w][r];
                    }
                    w_row[r] = scale*s;
                    mx = fmaxf(mx, w_row[r]);
                }
            }
            float p_cur = expf(w_cur - mx);
            float sum = p_cur;
#pragma unroll
            for (int r = 0; r < MAX; ++r) {
                if (r < B) {
                    w_row[r] = expf(w_row[r] - mx);
                    sum += w_row[r];
                }
            }
            const float inv = 1.0f/sum;
#pragma unroll
            for (int r = 0; r < MAX; ++r) {
                if (r < B) {
                    s_w[q][r] = w_row[r]*inv;
                }
            }
            s_w[q][MAX] = p_cur*inv*sc;
        }
        __syncthreads();
    }

    for (int i = (blockIdx.x*block_size + tid)*VEC; i < n; i += gridDim.x*block_size*VEC) {
        float o[MQ][VEC];
#pragma unroll
        for (int q = 0; q < MQ; ++q) {
#pragma unroll
            for (int j = 0; j < VEC; ++j) {
                o[q][j] = 0.0f;
            }
        }
#pragma unroll
        for (int r = 0; r < MAX; ++r) {
            if (r < B) {
                float si[VEC];
                depth_mix_load(si, st + r*stack_s1 + i);
#pragma unroll
                for (int q = 0; q < MQ; ++q) {
                    const float wq = s_w[q][r];
#pragma unroll
                    for (int j = 0; j < VEC; ++j) {
                        o[q][j] += wq*si[j];
                    }
                }
            }
        }
        float xi[VEC];
        depth_mix_load(xi, xc + i);
#pragma unroll
        for (int q = 0; q < MQ; ++q) {
            const float wc = s_w[q][MAX];
#pragma unroll
            for (int j = 0; j < VEC; ++j) {
                o[q][j] += wc*xi[j];
            }
            depth_mix_store(dst + ((int64_t) t*MQ + q)*n + i, o[q], 1);
        }
    }
}

void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
        bool norm_cur, float eps, const ggml_tensor * query, float scale, ggml_tensor * dst) {
    const int64_t n = cur->ne[0];
    const int64_t B = stack->ne[1];
    const int64_t T = stack->ne[2];
    const int64_t Q = query->ne[1];

    GGML_ASSERT(B >= 1 && B <= GGML_CUDA_DEPTH_MIX_MAX_ROWS);
    GGML_ASSERT(stack->nb[0] == sizeof(float) && cur->nb[0] == sizeof(float) && query->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(dst) && dst->ne[0] == n && dst->ne[1] == Q && dst->ne[2] == T);
    GGML_ASSERT(T <= 65535 && Q <= 65535);

    const int block_size = 192;

    // 16 byte accesses: n, the row strides and the base addresses must be multiples of 4 floats
    const bool use_vec4 = n % 4 == 0 && (stack->nb[1] | stack->nb[2] | cur->nb[2] | query->nb[1]) % 16 == 0 &&
        ((uintptr_t) stack->data | (uintptr_t) cur->data | (uintptr_t) query->data | (uintptr_t) dst->data) % 16 == 0;

    static const int mq_enable = []() {
        const char * v = std::getenv("PAOAI_DEPTH_MIX_MQ");
        return v ? std::atoi(v) : 1;
    }();

    const int64_t per_block = block_size*(use_vec4 ? 4 : 1);
    const int     nsm       = ggml_cuda_info().devices[ctx.device].nsm;

    if (mq_enable > 0 && (Q == 3 || Q == 4)) {
        const int64_t n_parts = std::max<int64_t>(1, std::min<int64_t>((n + per_block - 1)/per_block, nsm/T));
        const dim3 grid(n_parts, 1, T);
        const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
        if (Q == 3) {
            auto kernel = use_vec4 ? depth_mix_f32_mq<block_size, 4, 3> : depth_mix_f32_mq<block_size, 1, 3>;
            ggml_cuda_kernel_launch(kernel, params,
                    (const float *) stack->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data,
                    (int) n, (int) B,
                    (int64_t) (stack->nb[1]/sizeof(float)), (int64_t) (stack->nb[2]/sizeof(float)),
                    (int64_t) (cur->nb[2]/sizeof(float)), (int64_t) (query->nb[1]/sizeof(float)),
                    norm_cur, eps, scale);
        } else {
            auto kernel = use_vec4 ? depth_mix_f32_mq<block_size, 4, 4> : depth_mix_f32_mq<block_size, 1, 4>;
            ggml_cuda_kernel_launch(kernel, params,
                    (const float *) stack->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data,
                    (int) n, (int) B,
                    (int64_t) (stack->nb[1]/sizeof(float)), (int64_t) (stack->nb[2]/sizeof(float)),
                    (int64_t) (cur->nb[2]/sizeof(float)), (int64_t) (query->nb[1]/sizeof(float)),
                    norm_cur, eps, scale);
        }
        return;
    }

    auto kernel = use_vec4 ? depth_mix_f32<block_size, 4> : depth_mix_f32<block_size, 1>;
    const int64_t n_parts = std::max<int64_t>(1, std::min<int64_t>((n + per_block - 1)/per_block, nsm/(Q*T)));
    const dim3    grid(n_parts, Q, T);

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(kernel, params,
            (const float *) stack->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data,
            (int) n, (int) B, (int) Q,
            (int64_t) (stack->nb[1]/sizeof(float)), (int64_t) (stack->nb[2]/sizeof(float)),
            (int64_t) (cur->nb[2]/sizeof(float)), (int64_t) (query->nb[1]/sizeof(float)),
            norm_cur, eps, scale);
}

// one block per (rank row, token): the sums of squares of cur and msg and their dot products with the two halves of the row
template <int block_size>
static __global__ void loop_ctrl_down_f32(
        const float * cur, const float * msg, const float * w, float * gate, const int n,
        const int64_t cur_s1, const int64_t msg_s1, const int64_t w_s1, const int64_t gate_s1, const float eps) {
    ggml_cuda_pdl_lc();
    const int r   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;

    const float * xc = cur + t*cur_s1;
    const float * xm = msg + t*msg_s1;
    const float * wr = w   + r*w_s1;

    ggml_cuda_pdl_sync();

    float2 ss = make_float2(0.0f, 0.0f);
    float2 dd = make_float2(0.0f, 0.0f);
    for (int i = tid; i < n; i += block_size) {
        const float c = xc[i];
        const float m = xm[i];
        ss.x += c*c;
        ss.y += m*m;
        dd.x += wr[i]*c;
        dd.y += wr[n + i]*m;
    }

    __shared__ float2 s_ss[32];
    __shared__ float2 s_dd[32];
    ss = block_reduce<block_reduce_method::SUM, block_size>(ss, s_ss);
    dd = block_reduce<block_reduce_method::SUM, block_size>(dd, s_dd);

    if (tid == 0) {
        gate[t*gate_s1 + r] = rsqrtf(ss.x/n + eps)*dd.x + rsqrtf(ss.y/n + eps)*dd.y;
    }
}

// one warp per (output channel, token): the gain and forget dot products over the rank and the combine
static __global__ void loop_ctrl_up_f32(
        const float * cur, const float * msg, const float * gate, const float * wg, const float * wf, float * dst,
        const int n, const int rank, const int64_t cur_s1, const int64_t msg_s1, const int64_t gate_s1,
        const int64_t wg_s1, const int64_t wf_s1, const int64_t dst_s1) {
    ggml_cuda_pdl_lc();
    const int i    = blockIdx.x*blockDim.y + threadIdx.y;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x;

    ggml_cuda_pdl_sync();
    if (i >= n) {
        return;
    }

    const float * gt = gate + t*gate_s1;

    float g = 0.0f;
    float f = 0.0f;
    for (int k = lane; k < rank; k += WARP_SIZE) {
        const float x = gt[k];
        g += wg[i*wg_s1 + k]*x;
        f += wf[i*wf_s1 + k]*x;
    }
    g = warp_reduce_sum(g);
    f = warp_reduce_sum(f);

    if (lane == 0) {
        const float c = cur[t*cur_s1 + i];
        const float m = msg[t*msg_s1 + i];
        const float a = __fsub_rn(c, __fmul_rn(tanhf(f), c));
        dst[t*dst_s1 + i] = __fadd_rn(a, __fmul_rn(tanhf(g), m));
    }
}

// L6: float4 + multi-token weight reuse for loop_ctrl_down_f32 (grid=(rank), block=(128))
template <int MAX_T>
static __global__ void loop_ctrl_down_f32_vec4(
        const float * __restrict__ cur, const float * __restrict__ msg, const float * __restrict__ w, float * __restrict__ gate,
        const int n, const int T, const int64_t cur_s1, const int64_t msg_s1, const int64_t w_s1, const int64_t gate_s1, const float eps) {
    ggml_cuda_pdl_lc();
    const int r   = blockIdx.x;
    const int tid = threadIdx.x;
    const float * wr = w + r * w_s1;
    ggml_cuda_pdl_sync();

    float2 ss[MAX_T];
    float2 dd[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        ss[t] = make_float2(0.0f, 0.0f);
        dd[t] = make_float2(0.0f, 0.0f);
    }

    const int n4 = n >> 2;
    const float4 * wr4c = (const float4 *) wr;
    const float4 * wr4m = (const float4 *) (wr + n);
    for (int i4 = tid; i4 < n4; i4 += 128) {
        const float4 w0 = wr4c[i4];
        const float4 w1 = wr4m[i4];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < T) {
                const float4 c4 = ((const float4 *) (cur + t * cur_s1))[i4];
                const float4 m4 = ((const float4 *) (msg + t * msg_s1))[i4];
                ss[t].x += c4.x * c4.x + c4.y * c4.y + c4.z * c4.z + c4.w * c4.w;
                ss[t].y += m4.x * m4.x + m4.y * m4.y + m4.z * m4.z + m4.w * m4.w;
                dd[t].x += w0.x * c4.x + w0.y * c4.y + w0.z * c4.z + w0.w * c4.w;
                dd[t].y += w1.x * m4.x + w1.y * m4.y + w1.z * m4.z + w1.w * m4.w;
            }
        }
    }

    __shared__ float4 s_red[MAX_T][4]; // {ss.x, ss.y, dd.x, dd.y} per warp (128/32 = 4 warps on RDNA)
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
            const float sx = warp_reduce_sum(ss[t].x);
            const float sy = warp_reduce_sum(ss[t].y);
            const float dx = warp_reduce_sum(dd[t].x);
            const float dy = warp_reduce_sum(dd[t].y);
            if (lane == 0) {
                s_red[t][warp] = make_float4(sx, sy, dx, dy);
            }
        }
    }
    __syncthreads();

    if (tid < T) {
        float sx = 0.0f, sy = 0.0f, dx = 0.0f, dy = 0.0f;
#pragma unroll
        for (int widx = 0; widx < 4; ++widx) {
            const float4 v = s_red[tid][widx];
            sx += v.x;
            sy += v.y;
            dx += v.z;
            dy += v.w;
        }
        gate[tid * gate_s1 + r] = rsqrtf(sx / n + eps) * dx + rsqrtf(sy / n + eps) * dy;
    }
}

// L6: float4 + multi-token weight reuse for loop_ctrl_up_f32 (block=128 -> 32 rows/block, 4 threads/row)
template <int MAX_T>
static __global__ void loop_ctrl_up_f32_vec4(
        const float * __restrict__ cur, const float * __restrict__ msg, const float * __restrict__ gate,
        const float * __restrict__ wg, const float * __restrict__ wf, float * __restrict__ dst,
        const int n, const int rank, const int T, const int64_t cur_s1, const int64_t msg_s1, const int64_t gate_s1,
        const int64_t wg_s1, const int64_t wf_s1, const int64_t dst_s1) {
    ggml_cuda_pdl_lc();
    const int tid = threadIdx.x;
    const int row_local = tid >> 2; // 0..31
    const int sub       = tid & 3;  // 0..3
    const int i         = blockIdx.x * 32 + row_local;

    __shared__ float4 s_gate4[MAX_T][16]; // up to rank=64 (16 x float4)
    const int rank4 = rank >> 2;
    const int tot4  = T * rank4;
    for (int idx = tid; idx < tot4; idx += 128) {
        const int t = idx / rank4;
        const int k4 = idx - t * rank4;
        const float * gp = gate + t * gate_s1 + (k4 << 2);
        s_gate4[t][k4] = make_float4(gp[0], gp[1], gp[2], gp[3]);
    }
    ggml_cuda_pdl_sync();
    __syncthreads();

    if (i >= n) {
        return;
    }

    float g[MAX_T];
    float f[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        g[t] = 0.0f;
        f[t] = 0.0f;
    }

    const float4 * wgp = (const float4 *) (wg + i * wg_s1);
    const float4 * wfp = (const float4 *) (wf + i * wf_s1);
    for (int k4 = sub; k4 < rank4; k4 += 4) {
        const float4 wg4 = wgp[k4];
        const float4 wf4 = wfp[k4];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < T) {
                const float4 x = s_gate4[t][k4];
                g[t] += wg4.x * x.x + wg4.y * x.y + wg4.z * x.z + wg4.w * x.w;
                f[t] += wf4.x * x.x + wf4.y * x.y + wf4.z * x.z + wf4.w * x.w;
            }
        }
    }

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
            g[t] += ggml_cuda_shfl_xor(g[t], 2, 4);
            f[t] += ggml_cuda_shfl_xor(f[t], 2, 4);
            g[t] += ggml_cuda_shfl_xor(g[t], 1, 4);
            f[t] += ggml_cuda_shfl_xor(f[t], 1, 4);
            if (sub == 0) {
                const float c = cur[t * cur_s1 + i];
                const float m = msg[t * msg_s1 + i];
                const float a = __fsub_rn(c, __fmul_rn(tanhf(f[t]), c));
                dst[t * dst_s1 + i] = __fadd_rn(a, __fmul_rn(tanhf(g[t]), m));
            }
        }
    }
}


// ============================================================================
// L11.15: Cached F16 loop_ctrl + single-launch 40-CTA down+up(+rms_norm)
// ============================================================================
int ggml_cuda_t218_loop_ctrl_f16_mode() {
    static const int mode = []() {
        const char * v = std::getenv("PAOAI_T218_LOOP_CTRL_F16");
        return v != nullptr ? std::atoi(v) : 4;
    }();
    return mode;
}

// Mode 1: 2-launch F16 vec8 (8 halfs = 16 B) loop_ctrl_down
template <int MAX_T, bool EXACT_T>
static __global__ __launch_bounds__(96, 4) void loop_ctrl_down_f16_vec8(
        const float * __restrict__ cur, const float * __restrict__ msg,
        const half * __restrict__ w16, float * __restrict__ gate,
        const int n, const int T, const int64_t cur_s1, const int64_t msg_s1,
        const int64_t w_s1, const int64_t gate_s1, const float eps) {
    const int r   = blockIdx.x;
    const int tid = threadIdx.x;
    const half * wr = w16 + r * w_s1;

    float2 ss[MAX_T];
    float2 dd[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        ss[t] = make_float2(0.0f, 0.0f);
        dd[t] = make_float2(0.0f, 0.0f);
    }

    const int n8 = n >> 3;
    const uint4 * wr8c = reinterpret_cast<const uint4 *>(wr);
    const uint4 * wr8m = reinterpret_cast<const uint4 *>(wr + n);
    for (int i8 = tid; i8 < n8; i8 += 96) {
        const uint4 wc_u = wr8c[i8];
        const uint4 wm_u = wr8m[i8];
        half2 hwc[4], hwm[4];
        memcpy(hwc, &wc_u, 16);
        memcpy(hwm, &wm_u, 16);
        const float2 wc0 = __half22float2(hwc[0]);
        const float2 wc1 = __half22float2(hwc[1]);
        const float2 wc2 = __half22float2(hwc[2]);
        const float2 wc3 = __half22float2(hwc[3]);
        const float2 wm0 = __half22float2(hwm[0]);
        const float2 wm1 = __half22float2(hwm[1]);
        const float2 wm2 = __half22float2(hwm[2]);
        const float2 wm3 = __half22float2(hwm[3]);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_T || t < T) {
                const float4 * cp = reinterpret_cast<const float4 *>(cur + t * cur_s1);
                const float4 * mp = reinterpret_cast<const float4 *>(msg + t * msg_s1);
                const float4 c0 = cp[2 * i8];
                const float4 c1 = cp[2 * i8 + 1];
                const float4 m0 = mp[2 * i8];
                const float4 m1 = mp[2 * i8 + 1];
                ss[t].x += c0.x*c0.x + c0.y*c0.y + c0.z*c0.z + c0.w*c0.w
                         + c1.x*c1.x + c1.y*c1.y + c1.z*c1.z + c1.w*c1.w;
                ss[t].y += m0.x*m0.x + m0.y*m0.y + m0.z*m0.z + m0.w*m0.w
                         + m1.x*m1.x + m1.y*m1.y + m1.z*m1.z + m1.w*m1.w;
                dd[t].x += wc0.x*c0.x + wc0.y*c0.y + wc1.x*c0.z + wc1.y*c0.w
                         + wc2.x*c1.x + wc2.y*c1.y + wc3.x*c1.z + wc3.y*c1.w;
                dd[t].y += wm0.x*m0.x + wm0.y*m0.y + wm1.x*m0.z + wm1.y*m0.w
                         + wm2.x*m1.x + wm2.y*m1.y + wm3.x*m1.z + wm3.y*m1.w;
            }
        }
    }

    __shared__ float4 s_red[MAX_T][3];
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (EXACT_T || t < T) {
            const float sx = warp_reduce_sum(ss[t].x);
            const float sy = warp_reduce_sum(ss[t].y);
            const float dx = warp_reduce_sum(dd[t].x);
            const float dy = warp_reduce_sum(dd[t].y);
            if (lane == 0) {
                s_red[t][warp] = make_float4(sx, sy, dx, dy);
            }
        }
    }
    __syncthreads();

    if (tid < (EXACT_T ? MAX_T : T)) {
        const float4 v0 = s_red[tid][0];
        const float4 v1 = s_red[tid][1];
        const float4 v2 = s_red[tid][2];
        const float sx = v0.x + v1.x + v2.x;
        const float sy = v0.y + v1.y + v2.y;
        const float dx = v0.z + v1.z + v2.z;
        const float dy = v0.w + v1.w + v2.w;
        gate[tid * gate_s1 + r] = rsqrtf(sx / n + eps) * dx + rsqrtf(sy / n + eps) * dy;
    }
}

// Mode 1: 2-launch F16 vec8 loop_ctrl_up (block=64 -> 16 rows/CTA, 4 threads/row)
template <int MAX_T, bool EXACT_T>
static __global__ __launch_bounds__(64, 4) void loop_ctrl_up_f16_vec8(
        const float * __restrict__ cur, const float * __restrict__ msg, const float * __restrict__ gate,
        const half * __restrict__ wg16, const half * __restrict__ wf16, float * __restrict__ dst,
        const int n, const int rank, const int T, const int64_t cur_s1, const int64_t msg_s1,
        const int64_t gate_s1, const int64_t wg_s1, const int64_t wf_s1, const int64_t dst_s1) {
    const int tid = threadIdx.x;
    const int row_local = tid >> 2; // 0..15
    const int sub       = tid & 3;  // 0..3
    const int i         = blockIdx.x * 16 + row_local;

    __shared__ float4 s_gate4[MAX_T][16];
    const int rank4 = rank >> 2;
    const int tot4  = (EXACT_T ? MAX_T : T) * rank4;
    for (int idx = tid; idx < tot4; idx += 64) {
        const int t  = idx / rank4;
        const int k4 = idx - t * rank4;
        const float * gp = gate + t * gate_s1 + (k4 << 2);
        s_gate4[t][k4] = make_float4(gp[0], gp[1], gp[2], gp[3]);
    }
    __syncthreads();

    if (i >= n) {
        return;
    }

    float g[MAX_T];
    float f[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        g[t] = 0.0f;
        f[t] = 0.0f;
    }

    const int rank8 = rank >> 3;
    const uint4 * wgp = reinterpret_cast<const uint4 *>(wg16 + i * wg_s1);
    const uint4 * wfp = reinterpret_cast<const uint4 *>(wf16 + i * wf_s1);
    for (int k8 = sub; k8 < rank8; k8 += 4) {
        const uint4 wg_u = wgp[k8];
        const uint4 wf_u = wfp[k8];
        half2 hwg[4], hwf[4];
        memcpy(hwg, &wg_u, 16);
        memcpy(hwf, &wf_u, 16);
        const float2 wg0 = __half22float2(hwg[0]);
        const float2 wg1 = __half22float2(hwg[1]);
        const float2 wg2 = __half22float2(hwg[2]);
        const float2 wg3 = __half22float2(hwg[3]);
        const float2 wf0 = __half22float2(hwf[0]);
        const float2 wf1 = __half22float2(hwf[1]);
        const float2 wf2 = __half22float2(hwf[2]);
        const float2 wf3 = __half22float2(hwf[3]);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_T || t < T) {
                const float4 x0 = s_gate4[t][2 * k8];
                const float4 x1 = s_gate4[t][2 * k8 + 1];
                g[t] += wg0.x*x0.x + wg0.y*x0.y + wg1.x*x0.z + wg1.y*x0.w
                      + wg2.x*x1.x + wg2.y*x1.y + wg3.x*x1.z + wg3.y*x1.w;
                f[t] += wf0.x*x0.x + wf0.y*x0.y + wf1.x*x0.z + wf1.y*x0.w
                      + wf2.x*x1.x + wf2.y*x1.y + wf3.x*x1.z + wf3.y*x1.w;
            }
        }
    }

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (EXACT_T || t < T) {
            g[t] += ggml_cuda_shfl_xor(g[t], 2, 4);
            f[t] += ggml_cuda_shfl_xor(f[t], 2, 4);
            g[t] += ggml_cuda_shfl_xor(g[t], 1, 4);
            f[t] += ggml_cuda_shfl_xor(f[t], 1, 4);
            if (sub == 0) {
                const float c  = cur[t * cur_s1 + i];
                const float m  = msg[t * msg_s1 + i];
                const float a  = __fsub_rn(c, __fmul_rn(tanhf(f[t]), c));
                dst[t * dst_s1 + i] = __fadd_rn(a, __fmul_rn(tanhf(g[t]), m));
            }
        }
    }
}

#if defined(GGML_USE_HIP)
// Persistent per-device scratch for single-launch 40-CTA loop_ctrl (Modes 2 & 3)
struct t218_lc_slot {
    float ss_cm[8][2];
    float dd_cm[8][2][64];
    float ss_dst[8];
};

struct t218_lc_scratch {
    unsigned long long bar_down;
    unsigned long long bar_norm;
    t218_lc_slot       slots[2];
};

static t218_lc_scratch * t218_get_lc_scratch(int device, cudaStream_t stream) {
    static std::mutex mu;
    static t218_lc_scratch * per_dev[GGML_CUDA_MAX_DEVICES] = { nullptr };
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return nullptr;
    }
    if (per_dev[device] != nullptr) {
        return per_dev[device];
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(mu);
    if (per_dev[device] != nullptr) {
        return per_dev[device];
    }
    t218_lc_scratch * p = nullptr;
    if (cudaMalloc(&p, sizeof(t218_lc_scratch)) != cudaSuccess || !p) {
        (void) cudaGetLastError();
        return nullptr;
    }
    CUDA_CHECK(cudaMemset(p, 0, sizeof(t218_lc_scratch)));
    per_dev[device] = p;
    return p;
}

static __device__ __forceinline__ float t218_agent_load_f32(const float * addr) {
    return __hip_atomic_load(addr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

static __device__ __forceinline__ void t218_agent_store_f32(float * addr, float v) {
    __hip_atomic_store(addr, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

static __device__ __forceinline__ void t218_grid_barrier_40(unsigned long long * bar, bool wrote_global) {
    if (wrote_global) {
        __threadfence();
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned long long ticket = __hip_atomic_fetch_add(bar, 1ULL, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        const unsigned long long target = ((ticket / 40ULL) + 1ULL) * 40ULL;
        while (__hip_atomic_load(bar, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < target) {
            __builtin_amdgcn_s_sleep(0);
        }
    }
    __syncthreads();
}

// Mode 2 (FUSE_NORM=false, WRITE_Q8=false), Mode 3 (FUSE_NORM=true, WRITE_Q8=false),
// Mode 4 (FUSE_NORM=true, WRITE_Q8=true -> dual-writes block_q8_1 directly into ctx.q8_1_cache).
// Single-launch 40-CTA (2 CTAs/WGP = 1 CTA/CU on gfx1151) fused F16 down + up (+ rms_norm + Q8_1)
template <int MAX_T, bool EXACT_T, bool FUSE_NORM, bool WRITE_Q8>
static __global__ __launch_bounds__(256, 2) void loop_ctrl_fused_f16_40cta(
        const float * __restrict__ cur, const float * __restrict__ msg,
        const half * __restrict__ wd16, const half * __restrict__ wg16, const half * __restrict__ wf16,
        const float * __restrict__ norm_w, float * __restrict__ dst, block_q8_1 * __restrict__ dst_q8,
        t218_lc_scratch * __restrict__ scratch,
        const int n, const int n_blocks_padded, const int T, const int64_t cur_s1, const int64_t msg_s1,
        const int64_t wd_s1, const int64_t wg_s1, const int64_t wf_s1, const int64_t dst_s1,
        const float eps, const float norm_eps) {
    const int bid  = blockIdx.x;  // 0..39
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int nT   = EXACT_T ? MAX_T : T;

    // Determine double-buffered slot from monotonic bar_down (exact multiple of 40 at kernel entry)
    __shared__ int s_slot;
    if (tid == 0) {
        const unsigned long long base = __hip_atomic_load(&scratch->bar_down, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        s_slot = (int) ((base / 40ULL) & 1ULL);
    }
    __syncthreads();
    const int cur_slot = s_slot;
    t218_lc_slot * sl  = &scratch->slots[cur_slot];

    // Spread next_slot zeroing across all 40 CTAs (1048/40 = 27 floats/CTA -> 1 store on tid < 27)
    bool wrote_p1 = false;
    {
        float * nptr = reinterpret_cast<float *>(&scratch->slots[cur_slot ^ 1]);
        constexpr int nfloats = (int) (sizeof(t218_lc_slot) / sizeof(float));
        constexpr int chunk   = (nfloats + 39) / 40; // 27
        if (tid < chunk) {
            const int idx = bid * chunk + tid;
            if (idx < nfloats) {
                t218_agent_store_f32(nptr + idx, 0.0f);
                wrote_p1 = true;
            }
        }
    }

    // ---------------- Phase 1: down (8 rank-groups x 5 K-slices = 40 CTAs) ----------------
    const int rg = bid & 7;      // 0..7 -> rank rows [rg*8 .. rg*8+7]
    const int ks = bid >> 3;     // 0..4 -> K-slice
    const int r  = rg * 8 + warp;

    const int n8     = n >> 3;
    const int k8_beg = (ks * n8) / 5;
    const int k8_end = ((ks + 1) * n8) / 5;

    float dd_c[MAX_T];
    float dd_m[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        dd_c[t] = 0.0f;
        dd_m[t] = 0.0f;
    }
    // Distribute ss_c/ss_m 1-to-1 across rank-groups rg == t (warp == 0) -> scalar VGPRs, zero straggler!
    const bool do_ss = (warp == 0 && rg < nT);
    float ss_c = 0.0f;
    float ss_m = 0.0f;

    const half * wr = wd16 + r * wd_s1;
    const uint4 * wr8c = reinterpret_cast<const uint4 *>(wr);
    const uint4 * wr8m = reinterpret_cast<const uint4 *>(wr + n);

    for (int i8 = k8_beg + lane; i8 < k8_end; i8 += 32) {
        const uint4 wc_u = wr8c[i8];
        const uint4 wm_u = wr8m[i8];
        half2 hwc[4], hwm[4];
        memcpy(hwc, &wc_u, 16);
        memcpy(hwm, &wm_u, 16);
        const float2 wc0 = __half22float2(hwc[0]);
        const float2 wc1 = __half22float2(hwc[1]);
        const float2 wc2 = __half22float2(hwc[2]);
        const float2 wc3 = __half22float2(hwc[3]);
        const float2 wm0 = __half22float2(hwm[0]);
        const float2 wm1 = __half22float2(hwm[1]);
        const float2 wm2 = __half22float2(hwm[2]);
        const float2 wm3 = __half22float2(hwm[3]);
        if constexpr (MAX_T == 1) {
            const float4 * cp = reinterpret_cast<const float4 *>(cur);
            const float4 * mp = reinterpret_cast<const float4 *>(msg);
            const float4 c0 = cp[2 * i8];
            const float4 c1 = cp[2 * i8 + 1];
            const float4 m0 = mp[2 * i8];
            const float4 m1 = mp[2 * i8 + 1];
            dd_c[0] += wc0.x*c0.x + wc0.y*c0.y + wc1.x*c0.z + wc1.y*c0.w
                     + wc2.x*c1.x + wc2.y*c1.y + wc3.x*c1.z + wc3.y*c1.w;
            dd_m[0] += wm0.x*m0.x + wm0.y*m0.y + wm1.x*m0.z + wm1.y*m0.w
                     + wm2.x*m1.x + wm2.y*m1.y + wm3.x*m1.z + wm3.y*m1.w;
            if (do_ss) {
                ss_c += c0.x*c0.x + c0.y*c0.y + c0.z*c0.z + c0.w*c0.w
                      + c1.x*c1.x + c1.y*c1.y + c1.z*c1.z + c1.w*c1.w;
                ss_m += m0.x*m0.x + m0.y*m0.y + m0.z*m0.z + m0.w*m0.w
                      + m1.x*m1.x + m1.y*m1.y + m1.z*m1.z + m1.w*m1.w;
            }
        } else {
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_T || t < T) {
                    const float4 * cp = reinterpret_cast<const float4 *>(cur + t * cur_s1);
                    const float4 * mp = reinterpret_cast<const float4 *>(msg + t * msg_s1);
                    const float4 c0 = cp[2 * i8];
                    const float4 c1 = cp[2 * i8 + 1];
                    const float4 m0 = mp[2 * i8];
                    const float4 m1 = mp[2 * i8 + 1];
                    dd_c[t] += wc0.x*c0.x + wc0.y*c0.y + wc1.x*c0.z + wc1.y*c0.w
                             + wc2.x*c1.x + wc2.y*c1.y + wc3.x*c1.z + wc3.y*c1.w;
                    dd_m[t] += wm0.x*m0.x + wm0.y*m0.y + wm1.x*m0.z + wm1.y*m0.w
                             + wm2.x*m1.x + wm2.y*m1.y + wm3.x*m1.z + wm3.y*m1.w;
                    if (do_ss && t == rg) {
                        ss_c += c0.x*c0.x + c0.y*c0.y + c0.z*c0.z + c0.w*c0.w
                              + c1.x*c1.x + c1.y*c1.y + c1.z*c1.z + c1.w*c1.w;
                        ss_m += m0.x*m0.x + m0.y*m0.y + m0.z*m0.z + m0.w*m0.w
                              + m1.x*m1.x + m1.y*m1.y + m1.z*m1.z + m1.w*m1.w;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (EXACT_T || t < T) {
            const float dc = warp_reduce_sum(dd_c[t]);
            const float dm = warp_reduce_sum(dd_m[t]);
            if (lane == 0) {
                unsafeAtomicAdd(&sl->dd_cm[t][0][r], dc);
                unsafeAtomicAdd(&sl->dd_cm[t][1][r], dm);
                wrote_p1 = true;
            }
        }
    }
    if (do_ss) {
        const float sc = warp_reduce_sum(ss_c);
        const float sm = warp_reduce_sum(ss_m);
        if (lane == 0) {
            unsafeAtomicAdd(&sl->ss_cm[rg][0], sc);
            unsafeAtomicAdd(&sl->ss_cm[rg][1], sm);
            wrote_p1 = true;
        }
    }

    // Barrier 1: flush Phase-1 atomics & next_slot zeroing to coherent L2
    t218_grid_barrier_40(&scratch->bar_down, wrote_p1);

    // ---------------- Phase 2: build s_gate in LDS & compute up ----------------
    __shared__ float s_inv_cm[MAX_T][2];
    __shared__ float s_gate[MAX_T][64];
    if (tid < nT * 2) {
        const int t = tid >> 1;
        const int s = tid & 1;
        const float v = t218_agent_load_f32(&sl->ss_cm[t][s]);
        s_inv_cm[t][s] = rsqrtf(v / n + eps);
    }
    __syncthreads();

    for (int idx = tid; idx < nT * 64; idx += 256) {
        const int t  = idx >> 6;
        const int rk = idx & 63;
        const float dc = t218_agent_load_f32(&sl->dd_cm[t][0][rk]);
        const float dm = t218_agent_load_f32(&sl->dd_cm[t][1][rk]);
        s_gate[t][rk] = s_inv_cm[t][0] * dc + s_inv_cm[t][1] * dm;
    }
    __syncthreads();

    // Row partition:
    // - WRITE_Q8=true: QK8_1-aligned blocks (32 CTAs x 64 rows = 2 blocks, 8 CTAs x 32 rows = 1 block + 1 pad block)
    // - WRITE_Q8=false: balanced (bid*n)/40 .. ((bid+1)*n)/40 (58 or 57 rows/CTA)
    int row_beg, row_end, blk_beg = 0, n_my_blks = 0;
    if constexpr (WRITE_Q8) {
        const int n_blocks = n >> 5;       // 72 for n=2304
        const int extra    = n_blocks - 40; // 32 for n=2304
        if (bid < extra) {
            blk_beg   = bid * 2;
            n_my_blks = 2;
        } else {
            blk_beg   = extra + bid;
            n_my_blks = 1;
        }
        row_beg = blk_beg << 5;
        row_end = row_beg + (n_my_blks << 5);
    } else {
        row_beg = (bid * n) / 40;
        row_end = ((bid + 1) * n) / 40;
    }

    const int row_local = tid >> 2; // 0..63
    const int sub       = tid & 3;  // 0..3
    const int i         = row_beg + row_local;
    const bool active   = (i < row_end);

    float g[MAX_T];
    float f[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        g[t] = 0.0f;
        f[t] = 0.0f;
    }

    if (active) {
        const uint4 * wgp = reinterpret_cast<const uint4 *>(wg16 + i * wg_s1);
        const uint4 * wfp = reinterpret_cast<const uint4 *>(wf16 + i * wf_s1);
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int k8 = sub + iter * 4;
            const uint4 wg_u = wgp[k8];
            const uint4 wf_u = wfp[k8];
            half2 hwg[4], hwf[4];
            memcpy(hwg, &wg_u, 16);
            memcpy(hwf, &wf_u, 16);
            const float2 wg0 = __half22float2(hwg[0]);
            const float2 wg1 = __half22float2(hwg[1]);
            const float2 wg2 = __half22float2(hwg[2]);
            const float2 wg3 = __half22float2(hwg[3]);
            const float2 wf0 = __half22float2(hwf[0]);
            const float2 wf1 = __half22float2(hwf[1]);
            const float2 wf2 = __half22float2(hwf[2]);
            const float2 wf3 = __half22float2(hwf[3]);
            const int base_k = k8 << 3;
            if constexpr (MAX_T == 1) {
                const float * gt = &s_gate[0][base_k];
                g[0] += wg0.x*gt[0] + wg0.y*gt[1] + wg1.x*gt[2] + wg1.y*gt[3]
                      + wg2.x*gt[4] + wg2.y*gt[5] + wg3.x*gt[6] + wg3.y*gt[7];
                f[0] += wf0.x*gt[0] + wf0.y*gt[1] + wf1.x*gt[2] + wf1.y*gt[3]
                      + wf2.x*gt[4] + wf2.y*gt[5] + wf3.x*gt[6] + wf3.y*gt[7];
            } else {
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (EXACT_T || t < T) {
                        const float * gt = &s_gate[t][base_k];
                        g[t] += wg0.x*gt[0] + wg0.y*gt[1] + wg1.x*gt[2] + wg1.y*gt[3]
                              + wg2.x*gt[4] + wg2.y*gt[5] + wg3.x*gt[6] + wg3.y*gt[7];
                        f[t] += wf0.x*gt[0] + wf0.y*gt[1] + wf1.x*gt[2] + wf1.y*gt[3]
                              + wf2.x*gt[4] + wf2.y*gt[5] + wf3.x*gt[6] + wf3.y*gt[7];
                    }
                }
            }
        }
    }

    // Reuse g[t] to hold combined val[t] (saves MAX_T VGPRs!)
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (EXACT_T || t < T) {
            g[t] += ggml_cuda_shfl_xor(g[t], 2, 4);
            f[t] += ggml_cuda_shfl_xor(f[t], 2, 4);
            g[t] += ggml_cuda_shfl_xor(g[t], 1, 4);
            f[t] += ggml_cuda_shfl_xor(f[t], 1, 4);
            if (active && sub == 0) {
                const float c  = cur[t * cur_s1 + i];
                const float m  = msg[t * msg_s1 + i];
                const float a  = __fsub_rn(c, __fmul_rn(tanhf(f[t]), c));
                g[t] = __fadd_rn(a, __fmul_rn(tanhf(g[t]), m));
                if constexpr (!FUSE_NORM) {
                    dst[t * dst_s1 + i] = g[t];
                }
            }
        }
    }

    if constexpr (FUSE_NORM) {
        // ---------------- Phase 3: fused RMS_NORM + MUL(norm_w) (+ optional Q8_1 dual-write) ----------------
        __shared__ float s_wsum[MAX_T][8];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_T || t < T) {
                const float sq = (active && sub == 0) ? (g[t] * g[t]) : 0.0f;
                const float ws = warp_reduce_sum(sq);
                if (lane == 0) {
                    s_wsum[t][warp] = ws;
                }
            }
        }
        __syncthreads();

        bool wrote_p2 = false;
        if (tid < nT) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                tot += s_wsum[tid][w];
            }
            unsafeAtomicAdd(&sl->ss_dst[tid], tot);
            wrote_p2 = true;
        }

        // Barrier 2: all 40 CTAs complete ss_dst reduction (and all cur/msg reads are done!)
        t218_grid_barrier_40(&scratch->bar_norm, wrote_p2);

        __shared__ float s_inv_dst[MAX_T];
        if (tid < nT) {
            const float ss_tot = t218_agent_load_f32(&sl->ss_dst[tid]);
            s_inv_dst[tid] = rsqrtf(ss_tot / n + norm_eps);
        }
        __syncthreads();

        const float nw = (active && sub == 0) ? norm_w[i] : 0.0f;

        if constexpr (!WRITE_Q8) {
            if (active && sub == 0) {
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (EXACT_T || t < T) {
                        dst[t * dst_s1 + i] = g[t] * s_inv_dst[t] * nw;
                    }
                }
            }
        } else {
            // Dual-write F32 dst + Q8_1 block_q8_1 into ctx.q8_1_cache with ONE single __syncthreads() across all tokens!
            // Reuse s_gate[MAX_T][64] (already dead after Phase 2!) -> ZERO extra LDS bytes!
            const int n_blocks = n >> 5;
            const int extra    = n_blocks - 40;
            const int pad_blk  = (bid >= extra) ? (n_blocks + (bid - extra)) : -1;
            const bool do_pad  = (pad_blk >= 0 && pad_blk < n_blocks_padded);

            if (active && sub == 0) {
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (EXACT_T || t < T) {
                        const float y = g[t] * s_inv_dst[t] * nw;
                        dst[t * dst_s1 + i] = y;
                        s_gate[t][row_local] = y;
                    }
                }
            }
            __syncthreads();

            // 8 warps quantize up to 2*nT blocks in parallel (e.g. T=6 -> 12 blocks across 8 warps = 1.5 blocks/warp!)
            const int tot_qblks = nT * 2;
            for (int qb = warp; qb < tot_qblks; qb += 8) {
                const int t   = qb >> 1;
                const int sub_blk = qb & 1;
                if (sub_blk < n_my_blks) {
                    const float xi = s_gate[t][(sub_blk << 5) + lane];
                    const float amax = warp_reduce_max<32>(fabsf(xi));
                    const float d = amax / 127.0f;
                    const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
                    const int sum = warp_reduce_sum<32, true>((int) q);
                    block_q8_1 * out_blk = dst_q8 + t * n_blocks_padded + blk_beg + sub_blk;
                    out_blk->qs[lane] = q;
                    if (lane == 0) {
                        out_blk->ds = make_half2(d, d * sum);
                    }
                } else if (do_pad) {
                    block_q8_1 * out_blk = dst_q8 + t * n_blocks_padded + pad_blk;
                    out_blk->qs[lane] = 0;
                    if (lane == 0) {
                        out_blk->ds = make_half2(0.0f, 0.0f);
                    }
                }
            }
        }
    }
}
#endif // defined(GGML_USE_HIP)

static bool t218_launch_loop_ctrl_f16(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * cur, const ggml_tensor * msg, float eps,
        const ggml_tensor * w_down, const ggml_tensor * w_gain, const ggml_tensor * w_forget,
        ggml_tensor * gate, const ggml_tensor * norm_w, float norm_eps, ggml_tensor * dst,
        int mode) {
    const int64_t n    = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = w_down->ne[1];

    if (mode <= 0 || T > GGML_CUDA_LOOP_CTRL_MAX_TOKENS || (n % 8) != 0 || (rank % 8) != 0 || rank > 64) {
        return false;
    }
    const int64_t cur_s1 = cur->nb[1] / sizeof(float);
    const int64_t msg_s1 = msg->nb[1] / sizeof(float);
    const int64_t dst_s1 = dst->nb[1] / sizeof(float);
    if ((((uintptr_t) cur->data | (uintptr_t) msg->data) & 15) != 0 || ((cur_s1 | msg_s1) & 3) != 0) {
        return false;
    }
    const half * wd16 = (const half *) ggml_cuda_t218_get_f16_weight(ctx, w_down);
    const half * wg16 = (const half *) ggml_cuda_t218_get_f16_weight(ctx, w_gain);
    const half * wf16 = (const half *) ggml_cuda_t218_get_f16_weight(ctx, w_forget);
    if (!wd16 || !wg16 || !wf16) {
        return false;
    }
    if ((((uintptr_t) wd16 | (uintptr_t) wg16 | (uintptr_t) wf16) & 15) != 0) {
        return false;
    }

    const int64_t wd_s1 = 2 * n;
    const int64_t wg_s1 = rank;
    const int64_t wf_s1 = rank;
    cudaStream_t stream = ctx.stream();

#if defined(GGML_USE_HIP)
    const int cc  = ggml_cuda_info().devices[ctx.device].cc;
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const bool can_40cta = (mode >= 2) && GGML_CUDA_CC_IS_RDNA3(cc) && (nsm >= 20) &&
        (rank == 64) && ((n % 16) == 0) && (n <= 2560);
    if (can_40cta) {
        t218_lc_scratch * scratch = t218_get_lc_scratch(ctx.device, stream);
        if (scratch != nullptr) {
            const bool fuse_norm = (mode >= 3 && norm_w != nullptr);
            const float * nw_ptr = fuse_norm ? (const float *) norm_w->data : nullptr;

            block_q8_1 * dst_q8 = nullptr;
            const int64_t ne10_padded = GGML_PAD(n, MATRIX_ROW_PADDING);
            const int n_blocks = (int) (n / QK8_1);
            const int n_blocks_padded = (int) (ne10_padded / QK8_1);
            if (fuse_norm && mode >= 4 && (n % QK8_1) == 0 && n_blocks > 40 && n_blocks <= 80 &&
                    (n_blocks_padded - n_blocks) <= (80 - n_blocks)) {
                dst_q8 = (block_q8_1 *) ctx.q8_1_cache_reserve_for_producer(dst, ne10_padded);
            }

            const ggml_cuda_kernel_launch_params params(dim3(40, 1, 1), dim3(256, 1, 1), 0, stream);
            auto launch_40 = [&](auto tag_fuse, auto tag_q8) {
                constexpr bool FN = decltype(tag_fuse)::value;
                constexpr bool WQ = decltype(tag_q8)::value;
                if (T == 1) {
                    ggml_cuda_kernel_launch(loop_ctrl_fused_f16_40cta<1, true, FN, WQ>, params,
                        (const float *) cur->data, (const float *) msg->data, wd16, wg16, wf16, nw_ptr, (float *) dst->data, dst_q8,
                        scratch, (int) n, n_blocks_padded, (int) T, cur_s1, msg_s1, wd_s1, wg_s1, wf_s1, dst_s1, eps, norm_eps);
                } else if (T == 4) {
                    ggml_cuda_kernel_launch(loop_ctrl_fused_f16_40cta<4, true, FN, WQ>, params,
                        (const float *) cur->data, (const float *) msg->data, wd16, wg16, wf16, nw_ptr, (float *) dst->data, dst_q8,
                        scratch, (int) n, n_blocks_padded, (int) T, cur_s1, msg_s1, wd_s1, wg_s1, wf_s1, dst_s1, eps, norm_eps);
                } else if (T == 6) {
                    ggml_cuda_kernel_launch(loop_ctrl_fused_f16_40cta<6, true, FN, WQ>, params,
                        (const float *) cur->data, (const float *) msg->data, wd16, wg16, wf16, nw_ptr, (float *) dst->data, dst_q8,
                        scratch, (int) n, n_blocks_padded, (int) T, cur_s1, msg_s1, wd_s1, wg_s1, wf_s1, dst_s1, eps, norm_eps);
                } else if (T < 4) {
                    ggml_cuda_kernel_launch(loop_ctrl_fused_f16_40cta<4, false, FN, WQ>, params,
                        (const float *) cur->data, (const float *) msg->data, wd16, wg16, wf16, nw_ptr, (float *) dst->data, dst_q8,
                        scratch, (int) n, n_blocks_padded, (int) T, cur_s1, msg_s1, wd_s1, wg_s1, wf_s1, dst_s1, eps, norm_eps);
                } else {
                    ggml_cuda_kernel_launch(loop_ctrl_fused_f16_40cta<8, false, FN, WQ>, params,
                        (const float *) cur->data, (const float *) msg->data, wd16, wg16, wf16, nw_ptr, (float *) dst->data, dst_q8,
                        scratch, (int) n, n_blocks_padded, (int) T, cur_s1, msg_s1, wd_s1, wg_s1, wf_s1, dst_s1, eps, norm_eps);
                }
            };
            if (fuse_norm) {
                if (dst_q8 != nullptr) {
                    launch_40(std::true_type{}, std::true_type{});
                } else {
                    launch_40(std::true_type{}, std::false_type{});
                }
                return true;
            }
            if (norm_w == nullptr) {
                launch_40(std::false_type{}, std::false_type{});
                return true;
            }
            return false;
        }
    }
#endif

    // Mode 1 (or fallback when 40-CTA guard doesn't hold, only valid when norm_w == nullptr)
    if (norm_w != nullptr || gate == nullptr) {
        return false;
    }
    const int64_t gate_s1 = gate->nb[1] / sizeof(float);
    const ggml_cuda_kernel_launch_params p_down(dim3((unsigned int) rank, 1, 1), dim3(96, 1, 1), 0, stream);
    const ggml_cuda_kernel_launch_params p_up(dim3((unsigned int) ((n + 15) / 16), 1, 1), dim3(64, 1, 1), 0, stream);
    auto launch_2 = [&](auto max_t_c, auto exact_c) {
        constexpr int MT = decltype(max_t_c)::value;
        constexpr bool EX = decltype(exact_c)::value;
        ggml_cuda_kernel_launch(loop_ctrl_down_f16_vec8<MT, EX>, p_down,
            (const float *) cur->data, (const float *) msg->data, wd16, (float *) gate->data,
            (int) n, (int) T, cur_s1, msg_s1, wd_s1, gate_s1, eps);
        ggml_cuda_kernel_launch(loop_ctrl_up_f16_vec8<MT, EX>, p_up,
            (const float *) cur->data, (const float *) msg->data, (const float *) gate->data,
            wg16, wf16, (float *) dst->data,
            (int) n, (int) rank, (int) T, cur_s1, msg_s1, gate_s1, wg_s1, wf_s1, dst_s1);
    };
    if (T == 1) {
        launch_2(std::integral_constant<int, 1>{}, std::true_type{});
    } else if (T == 4) {
        launch_2(std::integral_constant<int, 4>{}, std::true_type{});
    } else if (T == 6) {
        launch_2(std::integral_constant<int, 6>{}, std::true_type{});
    } else if (T < 4) {
        launch_2(std::integral_constant<int, 4>{}, std::false_type{});
    } else {
        launch_2(std::integral_constant<int, 8>{}, std::false_type{});
    }
    return true;
}

bool ggml_cuda_try_op_loop_ctrl_norm(ggml_backend_cuda_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg, float eps,
        const ggml_tensor * w_down, const ggml_tensor * w_gain, const ggml_tensor * w_forget,
        const ggml_tensor * norm_w, float norm_eps, ggml_tensor * dst_norm) {
    const int mode = ggml_cuda_t218_loop_ctrl_f16_mode();
    if (mode < 3 || norm_w == nullptr) {
        return false;
    }
    return t218_launch_loop_ctrl_f16(ctx, cur, msg, eps, w_down, w_gain, w_forget, nullptr, norm_w, norm_eps, dst_norm, mode);
}

void ggml_cuda_op_loop_ctrl(ggml_backend_cuda_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg, float eps,
        const ggml_tensor * w_down, const ggml_tensor * w_gain, const ggml_tensor * w_forget, ggml_tensor * gate, ggml_tensor * dst) {
    const int f16_mode = ggml_cuda_t218_loop_ctrl_f16_mode();
    if (f16_mode > 0 && t218_launch_loop_ctrl_f16(ctx, cur, msg, eps, w_down, w_gain, w_forget, gate, nullptr, 0.0f, dst, f16_mode)) {
        return;
    }
    const int64_t n    = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = w_down->ne[1];

    GGML_ASSERT(cur->nb[0] == sizeof(float) && msg->nb[0] == sizeof(float) && gate->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
    GGML_ASSERT(w_down->ne[0] == 2*n && w_gain->ne[0] == rank && w_forget->ne[0] == rank && w_gain->ne[1] == n && w_forget->ne[1] == n);
    GGML_ASSERT(T <= GGML_CUDA_LOOP_CTRL_MAX_TOKENS);

    static const bool t218_loop_ctrl_vec4 = []() {
        const char * v = std::getenv("PAOAI_T218_LOOP_CTRL_VEC4");
        return v == nullptr || std::atoi(v) != 0;
    }();

    const int64_t cur_s1  = cur->nb[1]      / sizeof(float);
    const int64_t msg_s1  = msg->nb[1]      / sizeof(float);
    const int64_t w_s1    = w_down->nb[1]   / sizeof(float);
    const int64_t gate_s1 = gate->nb[1]     / sizeof(float);
    const int64_t wg_s1   = w_gain->nb[1]   / sizeof(float);
    const int64_t wf_s1   = w_forget->nb[1] / sizeof(float);
    const int64_t dst_s1  = dst->nb[1]      / sizeof(float);

    const bool aligned_down = t218_loop_ctrl_vec4 && (n % 4 == 0) &&
        (((uintptr_t) cur->data | (uintptr_t) msg->data | (uintptr_t) w_down->data) & 15) == 0 &&
        ((cur_s1 | msg_s1 | w_s1) & 3) == 0;
    const bool aligned_up = t218_loop_ctrl_vec4 && (rank % 4 == 0) && (rank <= 64) &&
        (((uintptr_t) w_gain->data | (uintptr_t) w_forget->data) & 15) == 0 &&
        ((wg_s1 | wf_s1) & 3) == 0;

    cudaStream_t stream = ctx.stream();

    if (aligned_down) {
        const ggml_cuda_kernel_launch_params params(dim3((unsigned int) rank, 1, 1), dim3(128, 1, 1), 0, stream);
        if (T == 1) {
            ggml_cuda_kernel_launch(loop_ctrl_down_f32_vec4<1>, params,
                (const float *) cur->data, (const float *) msg->data, (const float *) w_down->data, (float *) gate->data,
                (int) n, (int) T, cur_s1, msg_s1, w_s1, gate_s1, eps);
        } else if (T <= 4) {
            ggml_cuda_kernel_launch(loop_ctrl_down_f32_vec4<4>, params,
                (const float *) cur->data, (const float *) msg->data, (const float *) w_down->data, (float *) gate->data,
                (int) n, (int) T, cur_s1, msg_s1, w_s1, gate_s1, eps);
        } else {
            ggml_cuda_kernel_launch(loop_ctrl_down_f32_vec4<8>, params,
                (const float *) cur->data, (const float *) msg->data, (const float *) w_down->data, (float *) gate->data,
                (int) n, (int) T, cur_s1, msg_s1, w_s1, gate_s1, eps);
        }
    } else {
        const int block_size = 256;
        const ggml_cuda_kernel_launch_params params(dim3(rank, T, 1), dim3(block_size, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(loop_ctrl_down_f32<block_size>, params,
                (const float *) cur->data, (const float *) msg->data, (const float *) w_down->data, (float *) gate->data, (int) n,
                cur_s1, msg_s1, w_s1, gate_s1, eps);
    }

    if (aligned_up) {
        const ggml_cuda_kernel_launch_params params(dim3((unsigned int) ((n + 31) / 32), 1, 1), dim3(128, 1, 1), 0, stream);
        if (T == 1) {
            ggml_cuda_kernel_launch(loop_ctrl_up_f32_vec4<1>, params,
                (const float *) cur->data, (const float *) msg->data, (const float *) gate->data,
                (const float *) w_gain->data, (const float *) w_forget->data, (float *) dst->data,
                (int) n, (int) rank, (int) T, cur_s1, msg_s1, gate_s1, wg_s1, wf_s1, dst_s1);
        } else if (T <= 4) {
            ggml_cuda_kernel_launch(loop_ctrl_up_f32_vec4<4>, params,
                (const float *) cur->data, (const float *) msg->data, (const float *) gate->data,
                (const float *) w_gain->data, (const float *) w_forget->data, (float *) dst->data,
                (int) n, (int) rank, (int) T, cur_s1, msg_s1, gate_s1, wg_s1, wf_s1, dst_s1);
        } else {
            ggml_cuda_kernel_launch(loop_ctrl_up_f32_vec4<8>, params,
                (const float *) cur->data, (const float *) msg->data, (const float *) gate->data,
                (const float *) w_gain->data, (const float *) w_forget->data, (float *) dst->data,
                (int) n, (int) rank, (int) T, cur_s1, msg_s1, gate_s1, wg_s1, wf_s1, dst_s1);
        }
    } else {
        const int rows_per_block = 8;
        const ggml_cuda_kernel_launch_params params(dim3((n + rows_per_block - 1)/rows_per_block, T, 1), dim3(WARP_SIZE, rows_per_block, 1), 0, stream);
        ggml_cuda_kernel_launch(loop_ctrl_up_f32, params,
                (const float *) cur->data, (const float *) msg->data, (const float *) gate->data,
                (const float *) w_gain->data, (const float *) w_forget->data, (float *) dst->data, (int) n, (int) rank,
                cur_s1, msg_s1, gate_s1, wg_s1, wf_s1, dst_s1);
    }
}

template <int block_size, bool vec4>
static __global__ void loop_ctrl_prenorm_f32_kernel(
        const float * __restrict__ cur, const float * __restrict__ msg, float * __restrict__ dst,
        const int n, const int64_t cur_s1, const int64_t msg_s1, const int64_t dst_s1, const float eps) {
    const int t    = blockIdx.x;
    const int side = blockIdx.y; // 0 = cur, 1 = msg
    const int tid  = threadIdx.x;

    const float * src = side == 0 ? (cur + t * cur_s1) : (msg + t * msg_s1);
    float *       out = dst + t * dst_s1 + side * n;

    float ss = 0.0f;
    if constexpr (vec4) {
        const int n4 = n >> 2;
        const float4 * s4 = (const float4 *) src;
        for (int i = tid; i < n4; i += block_size) {
            const float4 v = s4[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int i = tid; i < n; i += block_size) {
            const float v = src[i];
            ss += v * v;
        }
    }

    __shared__ float s_ss[8]; // 256/32 = 8 warps on RDNA
    ss = warp_reduce_sum(ss);
    if ((tid & 31) == 0) {
        s_ss[tid >> 5] = ss;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < block_size / 32; ++w) {
            tot += s_ss[w];
        }
        s_ss[0] = rsqrtf(tot / n + eps);
    }
    __syncthreads();
    const float inv = s_ss[0];

    if constexpr (vec4) {
        const int n4 = n >> 2;
        const float4 * s4 = (const float4 *) src;
        float4 *       d4 = (float4 *) out;
        for (int i = tid; i < n4; i += block_size) {
            const float4 v = s4[i];
            d4[i] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        }
    } else {
        for (int i = tid; i < n; i += block_size) {
            out[i] = src[i] * inv;
        }
    }
}

void ggml_cuda_op_loop_ctrl_prenorm(ggml_backend_cuda_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg,
        float eps, ggml_tensor * dst) {
    const int64_t n = cur->ne[0];
    const int64_t T = cur->ne[1];
    const int64_t cur_s1 = cur->nb[1] / sizeof(float);
    const int64_t msg_s1 = msg->nb[1] / sizeof(float);
    const int64_t dst_s1 = dst->nb[1] / sizeof(float);

    const bool use_vec4 = (n % 4 == 0) &&
        (((uintptr_t) cur->data | (uintptr_t) msg->data | (uintptr_t) dst->data) & 15) == 0 &&
        ((cur_s1 | msg_s1 | dst_s1) & 3) == 0;

    const ggml_cuda_kernel_launch_params params(dim3((unsigned int) T, 2, 1), dim3(256, 1, 1), 0, ctx.stream());
    if (use_vec4) {
        ggml_cuda_kernel_launch(loop_ctrl_prenorm_f32_kernel<256, true>, params,
                (const float *) cur->data, (const float *) msg->data, (float *) dst->data,
                (int) n, cur_s1, msg_s1, dst_s1, eps);
    } else {
        ggml_cuda_kernel_launch(loop_ctrl_prenorm_f32_kernel<256, false>, params,
                (const float *) cur->data, (const float *) msg->data, (float *) dst->data,
                (int) n, cur_s1, msg_s1, dst_s1, eps);
    }
}

static __global__ void loop_ctrl_epilogue_f32_vec4_kernel(
        const float4 * __restrict__ cur, const float4 * __restrict__ msg,
        const float4 * __restrict__ forget, const float4 * __restrict__ gain,
        float4 * __restrict__ dst, const int64_t total4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total4) {
        return;
    }
    const float4 c = cur[i];
    const float4 m = msg[i];
    const float4 f = forget[i];
    const float4 g = gain[i];
    float4 o;
    o.x = __fadd_rn(__fsub_rn(c.x, __fmul_rn(tanhf(f.x), c.x)), __fmul_rn(tanhf(g.x), m.x));
    o.y = __fadd_rn(__fsub_rn(c.y, __fmul_rn(tanhf(f.y), c.y)), __fmul_rn(tanhf(g.y), m.y));
    o.z = __fadd_rn(__fsub_rn(c.z, __fmul_rn(tanhf(f.z), c.z)), __fmul_rn(tanhf(g.z), m.z));
    o.w = __fadd_rn(__fsub_rn(c.w, __fmul_rn(tanhf(f.w), c.w)), __fmul_rn(tanhf(g.w), m.w));
    dst[i] = o;
}

static __global__ void loop_ctrl_epilogue_f32_scalar_kernel(
        const float * __restrict__ cur, const float * __restrict__ msg,
        const float * __restrict__ forget, const float * __restrict__ gain,
        float * __restrict__ dst, const int64_t n, const int64_t total,
        const int64_t cur_s1, const int64_t msg_s1, const int64_t f_s1, const int64_t g_s1, const int64_t dst_s1) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int64_t t = idx / n;
    const int64_t j = idx - t * n;
    const float c = cur[t * cur_s1 + j];
    const float m = msg[t * msg_s1 + j];
    const float f = forget[t * f_s1 + j];
    const float g = gain[t * g_s1 + j];
    dst[t * dst_s1 + j] = __fadd_rn(__fsub_rn(c, __fmul_rn(tanhf(f), c)), __fmul_rn(tanhf(g), m));
}

void ggml_cuda_op_loop_ctrl_epilogue(ggml_backend_cuda_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg,
        const ggml_tensor * forget, const ggml_tensor * gain, ggml_tensor * dst) {
    const int64_t n = cur->ne[0];
    const int64_t T = cur->ne[1];
    const int64_t total = n * T;
    const bool all_contig = ggml_is_contiguous(cur) && ggml_is_contiguous(msg) &&
        ggml_is_contiguous(forget) && ggml_is_contiguous(gain) && ggml_is_contiguous(dst);
    const bool aligned4 = all_contig && (total % 4 == 0) &&
        (((uintptr_t) cur->data | (uintptr_t) msg->data | (uintptr_t) forget->data | (uintptr_t) gain->data | (uintptr_t) dst->data) & 15) == 0;

    if (aligned4) {
        const int64_t total4 = total >> 2;
        const ggml_cuda_kernel_launch_params params(dim3((unsigned int) ((total4 + 255) / 256), 1, 1), dim3(256, 1, 1), 0, ctx.stream());
        ggml_cuda_kernel_launch(loop_ctrl_epilogue_f32_vec4_kernel, params,
                (const float4 *) cur->data, (const float4 *) msg->data,
                (const float4 *) forget->data, (const float4 *) gain->data,
                (float4 *) dst->data, total4);
    } else {
        const ggml_cuda_kernel_launch_params params(dim3((unsigned int) ((total + 255) / 256), 1, 1), dim3(256, 1, 1), 0, ctx.stream());
        ggml_cuda_kernel_launch(loop_ctrl_epilogue_f32_scalar_kernel, params,
                (const float *) cur->data, (const float *) msg->data,
                (const float *) forget->data, (const float *) gain->data,
                (float *) dst->data, n, total,
                (int64_t) (cur->nb[1] / sizeof(float)), (int64_t) (msg->nb[1] / sizeof(float)),
                (int64_t) (forget->nb[1] / sizeof(float)), (int64_t) (gain->nb[1] / sizeof(float)),
                (int64_t) (dst->nb[1] / sizeof(float)));
    }
}

template <typename dst_t>
static __global__ void mul_mat_k16_kernel(
        const float * __restrict__ src0,
        const float * __restrict__ src1,
        dst_t * __restrict__ dst,
        const int64_t M_src,
        const int64_t M_dst,
        const int64_t N,
        const int64_t ld_a,
        const int64_t ld_b,
        const int64_t ld_d) {
    // s_A/s_B padded stride 17 eliminates 16-way LDS bank conflicts on gfx1151
    __shared__ float s_A[64][17];
    __shared__ float s_B[64][17];

    const int tx  = threadIdx.x;
    const int ty  = threadIdx.y;
    const int tid = ty * 32 + tx;

    const int load_row = tid >> 2;        // 0..63
    const int load_k0  = (tid & 3) << 2;  // 0, 4, 8, 12

    const int64_t m_a = (int64_t) blockIdx.x * 64 + load_row;
    if (m_a < M_src) {
        const float * pa = src0 + m_a * ld_a + load_k0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s_A[load_row][load_k0 + j] = pa[j];
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s_A[load_row][load_k0 + j] = 0.0f;
        }
    }

    const int64_t n_b = (int64_t) blockIdx.y * 64 + load_row;
    if (n_b < N) {
        const float * pb = src1 + n_b * ld_b + load_k0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s_B[load_row][load_k0 + j] = pb[j];
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s_B[load_row][load_k0 + j] = 0.0f;
        }
    }

    __syncthreads();

    float acc[2][8] = {{0.0f}};
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const float a0 = s_A[tx     ][k];
        const float a1 = s_A[tx + 32][k];
#pragma unroll
        for (int in = 0; in < 8; ++in) {
            const float b = s_B[ty + 8 * in][k];
            acc[0][in] = fmaf(a0, b, acc[0][in]);
            acc[1][in] = fmaf(a1, b, acc[1][in]);
        }
    }

    const int64_t m0 = (int64_t) blockIdx.x * 64 + tx;
    const int64_t m1 = m0 + 32;
#pragma unroll
    for (int in = 0; in < 8; ++in) {
        const int64_t n = (int64_t) blockIdx.y * 64 + ty + 8 * in;
        if (n < N) {
            if constexpr (std::is_same_v<dst_t, half>) {
                if (m0 < M_dst) dst[n * ld_d + m0] = __float2half_rn(acc[0][in]);
                if (m1 < M_dst) dst[n * ld_d + m1] = __float2half_rn(acc[1][in]);
            } else {
                if (m0 < M_dst) dst[n * ld_d + m0] = acc[0][in];
                if (m1 < M_dst) dst[n * ld_d + m1] = acc[1][in];
            }
        }
    }
}

void ggml_cuda_mul_mat_k16_f32(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int64_t M    = src0->ne[1];
    const int64_t N    = src1->ne[1];
    const int64_t ld_a = src0->nb[1] / sizeof(float);
    const int64_t ld_b = src1->nb[1] / sizeof(float);
    const int64_t ld_d = dst->nb[1]  / sizeof(float);

    GGML_ASSERT(src0->ne[0] == 16 && src1->ne[0] == 16);
    GGML_ASSERT(src0->nb[0] == sizeof(float) && src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));

    const dim3 grid((unsigned int) ((M + 63) / 64), (unsigned int) ((N + 63) / 64), 1);
    const dim3 block(32, 8, 1);
    const ggml_cuda_kernel_launch_params params(grid, block, 0, ctx.stream());
    ggml_cuda_kernel_launch(mul_mat_k16_kernel<float>, params,
            (const float *) src0->data, (const float *) src1->data, (float *) dst->data,
            M, M, N, ld_a, ld_b, ld_d);
}

void ggml_cuda_mul_mat_k16_f32_pad1(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int64_t M_src = src0->ne[1];
    const int64_t M_dst = dst->ne[0];
    const int64_t N     = src1->ne[1];
    const int64_t ld_a  = src0->nb[1] / sizeof(float);
    const int64_t ld_b  = src1->nb[1] / sizeof(float);
    const int64_t ld_d  = dst->nb[1]  / sizeof(float);

    GGML_ASSERT(src0->ne[0] == 16 && src1->ne[0] == 16);
    GGML_ASSERT(M_dst == M_src + 1);
    GGML_ASSERT(src0->nb[0] == sizeof(float) && src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));

    const dim3 grid((unsigned int) ((M_dst + 63) / 64), (unsigned int) ((N + 63) / 64), 1);
    const dim3 block(32, 8, 1);
    const ggml_cuda_kernel_launch_params params(grid, block, 0, ctx.stream());
    ggml_cuda_kernel_launch(mul_mat_k16_kernel<float>, params,
            (const float *) src0->data, (const float *) src1->data, (float *) dst->data,
            M_src, M_dst, N, ld_a, ld_b, ld_d);
}

void ggml_cuda_mul_mat_k16_f16_pad1(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int64_t M_src = src0->ne[1];
    const int64_t M_dst = dst->ne[0];
    const int64_t N     = src1->ne[1];
    const int64_t ld_a  = src0->nb[1] / sizeof(float);
    const int64_t ld_b  = src1->nb[1] / sizeof(float);
    const int64_t ld_d  = dst->nb[1]  / sizeof(half);

    GGML_ASSERT(src0->ne[0] == 16 && src1->ne[0] == 16);
    GGML_ASSERT(M_dst == M_src + 1);
    GGML_ASSERT(src0->nb[0] == sizeof(float) && src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(half));

    const dim3 grid((unsigned int) ((M_dst + 63) / 64), (unsigned int) ((N + 63) / 64), 1);
    const dim3 block(32, 8, 1);
    const ggml_cuda_kernel_launch_params params(grid, block, 0, ctx.stream());
    ggml_cuda_kernel_launch(mul_mat_k16_kernel<half>, params,
            (const float *) src0->data, (const float *) src1->data, (half *) dst->data,
            M_src, M_dst, N, ld_a, ld_b, ld_d);
}


static __device__ __forceinline__ uint16_t t218_f32_to_bf16_rne(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return (uint16_t) ((u >> 16) | 0x0040u);
    }
    const uint32_t rb = 0x00007fffu + ((u >> 16) & 1u);
    return (uint16_t) ((u + rb) >> 16);
}

static __device__ __forceinline__ uint16_t t218_f32_to_fp16_rn(float f) {
    const __half h = __float2half_rn(f);
    return __half_as_ushort(h);
}

template <bool USE_FP16>
__launch_bounds__(128, 4)
static __global__ void mul_mat_f32_wmma_64x32x32_kernel(
        const uint16_t * __restrict__ src0_16,
        const float    * __restrict__ src1_f32,
        float          * __restrict__ dst_f32,
        const int64_t M, const int64_t N, const int64_t K,
        const int64_t ld_b, const int64_t ld_d) {
#if defined(AMD_WMMA_256B_AVAILABLE)
    constexpr int SA_STRIDE = 40;
    constexpr int SB_STRIDE = 40;
    __shared__ uint16_t sA[64][SA_STRIDE];
    __shared__ uint16_t sB[32][SB_STRIDE];

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int warp_m  = warp_id & 1;
    const int warp_n  = warp_id >> 1;

    const int64_t bm = (int64_t) blockIdx.x * 64;
    const int64_t bn = (int64_t) blockIdx.y * 32;

    using floatx8_t = __attribute__((ext_vector_type(8))) float;
    using bf16x16_t = __attribute__((ext_vector_type(16))) short;
    using halfx16_t = __attribute__((ext_vector_type(16))) _Float16;

    floatx8_t acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    floatx8_t acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int ra_sub = tid >> 2;
    const int ca_sub = (tid & 3) * 8;
    const int rb_sub = tid >> 3;
    const int cb_sub = (tid & 7) * 4;

    for (int64_t k0 = 0; k0 < K; k0 += 32) {
        // Load sA[64][32]: 2 uint4 (8 uint16) loads per thread
#pragma unroll
        for (int r_off = 0; r_off < 64; r_off += 32) {
            const int r = r_off + ra_sub;
            const int64_t m = bm + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (m < M) {
                v = *reinterpret_cast<const uint4 *>(src0_16 + m * K + k0 + ca_sub);
            }
            *reinterpret_cast<uint4 *>(&sA[r][ca_sub]) = v;
        }

        // Load sB[32][32] from F32 src1, convert F32 -> BF16/FP16 in registers
#pragma unroll
        for (int r_off = 0; r_off < 32; r_off += 16) {
            const int rn = r_off + rb_sub;
            const int64_t n = bn + rn;
            uint2 v2 = make_uint2(0, 0);
            if (n < N) {
                const float4 f4 = *reinterpret_cast<const float4 *>(src1_f32 + n * ld_b + k0 + cb_sub);
                const uint16_t c0 = USE_FP16 ? t218_f32_to_fp16_rn(f4.x) : t218_f32_to_bf16_rne(f4.x);
                const uint16_t c1 = USE_FP16 ? t218_f32_to_fp16_rn(f4.y) : t218_f32_to_bf16_rne(f4.y);
                const uint16_t c2 = USE_FP16 ? t218_f32_to_fp16_rn(f4.z) : t218_f32_to_bf16_rne(f4.z);
                const uint16_t c3 = USE_FP16 ? t218_f32_to_fp16_rn(f4.w) : t218_f32_to_bf16_rne(f4.w);
                v2.x = (uint32_t) c0 | ((uint32_t) c1 << 16);
                v2.y = (uint32_t) c2 | ((uint32_t) c3 << 16);
            }
            *reinterpret_cast<uint2 *>(&sB[rn][cb_sub]) = v2;
        }

        __syncthreads();

        const int lane_i = lane & 15;
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            union {
                uint4     u4[2];
                bf16x16_t bf;
                halfx16_t hf;
            } ub, ua0, ua1;

            ub.u4[0]  = *reinterpret_cast<const uint4 *>(&sB[warp_n * 16 + lane_i][kk]);
            ub.u4[1]  = *reinterpret_cast<const uint4 *>(&sB[warp_n * 16 + lane_i][kk + 8]);
            ua0.u4[0] = *reinterpret_cast<const uint4 *>(&sA[warp_m * 32 + lane_i][kk]);
            ua0.u4[1] = *reinterpret_cast<const uint4 *>(&sA[warp_m * 32 + lane_i][kk + 8]);
            ua1.u4[0] = *reinterpret_cast<const uint4 *>(&sA[warp_m * 32 + 16 + lane_i][kk]);
            ua1.u4[1] = *reinterpret_cast<const uint4 *>(&sA[warp_m * 32 + 16 + lane_i][kk + 8]);

            if constexpr (!USE_FP16) {
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ub.bf, ua0.bf, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ub.bf, ua1.bf, acc1);
            } else {
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ub.hf, ua0.hf, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ub.hf, ua1.hf, acc1);
            }
        }

        __syncthreads();
    }

    const int m_lane = lane & 15;
    const int n_half = lane >> 4;
    const int64_t m0 = bm + warp_m * 32 + m_lane;
    const int64_t m1 = m0 + 16;
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        const int64_t n = bn + warp_n * 16 + 2 * l + n_half;
        if (n < N) {
            if (m0 < M) dst_f32[n * ld_d + m0] = acc0[l];
            if (m1 < M) dst_f32[n * ld_d + m1] = acc1[l];
        }
    }
#else
    GGML_UNUSED_VARS(src0_16, src1_f32, dst_f32, M, N, K, ld_b, ld_d);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_256B_AVAILABLE)
}

void ggml_cuda_mul_mat_f32_wmma_rdna3(ggml_backend_cuda_context & ctx,
        const void * src0_16, const float * src1_f32, float * dst_f32,
        int64_t M, int64_t N, int64_t K, int64_t ld_b, int64_t ld_d, bool use_fp16) {
    GGML_ASSERT((K % 32) == 0);
    const dim3 grid((unsigned int) ((M + 63) / 64), (unsigned int) ((N + 31) / 32), 1);
    const dim3 block(128, 1, 1);
    const ggml_cuda_kernel_launch_params params(grid, block, 0, ctx.stream());
    if (use_fp16) {
        ggml_cuda_kernel_launch(mul_mat_f32_wmma_64x32x32_kernel<true>, params,
                (const uint16_t *) src0_16, src1_f32, dst_f32, M, N, K, ld_b, ld_d);
    } else {
        ggml_cuda_kernel_launch(mul_mat_f32_wmma_64x32x32_kernel<false>, params,
                (const uint16_t *) src0_16, src1_f32, dst_f32, M, N, K, ld_b, ld_d);
    }
}

// ============================================================================
// L10C: F16 loop_ctrl prefill pipeline (prenorm_f16, wmma_f16io, epilogue_f16gate)
// ============================================================================
template <int block_size, bool vec4>
static __global__ void loop_ctrl_prenorm_f16_kernel(
        const float * __restrict__ cur, const float * __restrict__ msg, half * __restrict__ dst,
        const int n, const int64_t cur_s1, const int64_t msg_s1, const int64_t dst_s1, const float eps) {
    const int t    = blockIdx.x;
    const int side = blockIdx.y;
    const int tid  = threadIdx.x;

    const float * src = side == 0 ? (cur + t * cur_s1) : (msg + t * msg_s1);
    half *        out = dst + t * dst_s1 + side * n;

    float ss = 0.0f;
    if constexpr (vec4) {
        const int n4 = n >> 2;
        const float4 * s4 = (const float4 *) src;
        for (int i = tid; i < n4; i += block_size) {
            const float4 v = s4[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int i = tid; i < n; i += block_size) {
            const float v = src[i];
            ss += v * v;
        }
    }

    __shared__ float s_ss[8];
    ss = warp_reduce_sum(ss);
    if ((tid & 31) == 0) {
        s_ss[tid >> 5] = ss;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < block_size / 32; ++w) {
            tot += s_ss[w];
        }
        s_ss[0] = rsqrtf(tot / n + eps);
    }
    __syncthreads();
    const float inv = s_ss[0];

    if constexpr (vec4) {
        const int n4 = n >> 2;
        const float4 * s4 = (const float4 *) src;
        uint2 *        d4 = (uint2 *) out;
        for (int i = tid; i < n4; i += block_size) {
            const float4 v = s4[i];
            const half2 h0 = make_half2(v.x * inv, v.y * inv);
            const half2 h1 = make_half2(v.z * inv, v.w * inv);
            uint2 u;
            memcpy(&u.x, &h0, 4);
            memcpy(&u.y, &h1, 4);
            d4[i] = u;
        }
    } else {
        for (int i = tid; i < n; i += block_size) {
            out[i] = __float2half(src[i] * inv);
        }
    }
}

void ggml_cuda_op_loop_ctrl_prenorm_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg,
        float eps, half * dst_f16, int64_t dst_s1) {
    const int64_t n = cur->ne[0];
    const int64_t T = cur->ne[1];
    const int64_t cur_s1 = cur->nb[1] / sizeof(float);
    const int64_t msg_s1 = msg->nb[1] / sizeof(float);

    const bool use_vec4 = (n % 4 == 0) &&
        (((uintptr_t) cur->data | (uintptr_t) msg->data) & 15) == 0 &&
        (((uintptr_t) dst_f16) & 7) == 0 &&
        ((cur_s1 | msg_s1 | dst_s1) & 3) == 0;

    const ggml_cuda_kernel_launch_params params(dim3((unsigned int) T, 2, 1), dim3(256, 1, 1), 0, ctx.stream());
    if (use_vec4) {
        ggml_cuda_kernel_launch(loop_ctrl_prenorm_f16_kernel<256, true>, params,
                (const float *) cur->data, (const float *) msg->data, dst_f16,
                (int) n, cur_s1, msg_s1, dst_s1, eps);
    } else {
        ggml_cuda_kernel_launch(loop_ctrl_prenorm_f16_kernel<256, false>, params,
                (const float *) cur->data, (const float *) msg->data, dst_f16,
                (int) n, cur_s1, msg_s1, dst_s1, eps);
    }
}

static __global__ void mul_mat_f32_wmma_64x32x32_f16io_kernel(
        const uint16_t * __restrict__ src0_16,
        const half * __restrict__ src1_f16,
        half * __restrict__ dst_f16,
        const int64_t M,
        const int64_t N,
        const int64_t K,
        const int64_t ld_b,
        const int64_t ld_d) {
#if defined(AMD_WMMA_256B_AVAILABLE)
    __shared__ uint16_t sA[64][36];
    __shared__ uint16_t sB[32][36];

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int warp_m  = warp_id & 1;
    const int warp_n  = warp_id >> 1;

    const int64_t bm = (int64_t) blockIdx.x * 64;
    const int64_t bn = (int64_t) blockIdx.y * 32;

    using floatx8_t = __attribute__((ext_vector_type(8))) float;
    using halfx16_t = __attribute__((ext_vector_type(16))) _Float16;

    floatx8_t acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    floatx8_t acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int ra_sub = tid >> 2;
    const int ca_sub = (tid & 3) * 8;
    const int rb_sub = tid >> 3;
    const int cb_sub = (tid & 7) * 4;

    for (int64_t k0 = 0; k0 < K; k0 += 32) {
#pragma unroll
        for (int r_off = 0; r_off < 64; r_off += 32) {
            const int r = r_off + ra_sub;
            const int64_t m = bm + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (m < M) {
                v = *reinterpret_cast<const uint4 *>(src0_16 + m * K + k0 + ca_sub);
            }
            *reinterpret_cast<uint4 *>(&sA[r][ca_sub]) = v;
        }
#pragma unroll
        for (int r_off = 0; r_off < 32; r_off += 16) {
            const int rn = r_off + rb_sub;
            const int64_t n = bn + rn;
            uint2 v2 = make_uint2(0, 0);
            if (n < N) {
                v2 = *reinterpret_cast<const uint2 *>(src1_f16 + n * ld_b + k0 + cb_sub);
            }
            *reinterpret_cast<uint2 *>(&sB[rn][cb_sub]) = v2;
        }
        __syncthreads();

        const int lane_i = lane & 15;
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            union { uint4 u4[2]; halfx16_t hf; } ub, ua0, ua1;
            ub.u4[0]  = *reinterpret_cast<const uint4 *>(&sB[warp_n * 16 + lane_i][kk]);
            ub.u4[1]  = *reinterpret_cast<const uint4 *>(&sB[warp_n * 16 + lane_i][kk + 8]);
            ua0.u4[0] = *reinterpret_cast<const uint4 *>(&sA[warp_m * 32 + lane_i][kk]);
            ua0.u4[1] = *reinterpret_cast<const uint4 *>(&sA[warp_m * 32 + lane_i][kk + 8]);
            ua1.u4[0] = *reinterpret_cast<const uint4 *>(&sA[warp_m * 32 + 16 + lane_i][kk]);
            ua1.u4[1] = *reinterpret_cast<const uint4 *>(&sA[warp_m * 32 + 16 + lane_i][kk + 8]);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ub.hf, ua0.hf, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ub.hf, ua1.hf, acc1);
        }
        __syncthreads();
    }

    const int m_lane = lane & 15;
    const int n_half = lane >> 4;
    const int64_t m0 = bm + warp_m * 32 + m_lane;
    const int64_t m1 = m0 + 16;
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        const int64_t n = bn + warp_n * 16 + 2 * l + n_half;
        if (n < N) {
            if (m0 < M) dst_f16[n * ld_d + m0] = __float2half(acc0[l]);
            if (m1 < M) dst_f16[n * ld_d + m1] = __float2half(acc1[l]);
        }
    }
#else
    GGML_UNUSED_VARS(src0_16, src1_f16, dst_f16, M, N, K, ld_b, ld_d);
    NO_DEVICE_CODE;
#endif
}

void ggml_cuda_mul_mat_f32_wmma_f16io_rdna3(ggml_backend_cuda_context & ctx,
        const void * src0_16, const half * src1_f16, half * dst_f16,
        int64_t M, int64_t N, int64_t K, int64_t ld_b, int64_t ld_d) {
    GGML_ASSERT((K % 32) == 0);
    const dim3 grid((unsigned int) ((M + 63) / 64), (unsigned int) ((N + 31) / 32), 1);
    const dim3 block(128, 1, 1);
    const ggml_cuda_kernel_launch_params params(grid, block, 0, ctx.stream());
    ggml_cuda_kernel_launch(mul_mat_f32_wmma_64x32x32_f16io_kernel, params,
            (const uint16_t *) src0_16, src1_f16, dst_f16, M, N, K, ld_b, ld_d);
}

static __global__ void loop_ctrl_epilogue_f16gate_vec4_kernel(
        const float4 * __restrict__ cur, const float4 * __restrict__ msg,
        const uint2 * __restrict__ forget, const uint2 * __restrict__ gain,
        float4 * __restrict__ dst, const int64_t total4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total4) {
        return;
    }
    const float4 c = cur[i];
    const float4 m = msg[i];
    const uint2 fu = forget[i];
    const uint2 gu = gain[i];
    half2 fh0, fh1, gh0, gh1;
    memcpy(&fh0, &fu.x, 4); memcpy(&fh1, &fu.y, 4);
    memcpy(&gh0, &gu.x, 4); memcpy(&gh1, &gu.y, 4);
    const float2 f0 = __half22float2(fh0);
    const float2 f1 = __half22float2(fh1);
    const float2 g0 = __half22float2(gh0);
    const float2 g1 = __half22float2(gh1);
    float4 o;
    o.x = __fadd_rn(__fsub_rn(c.x, __fmul_rn(tanhf(f0.x), c.x)), __fmul_rn(tanhf(g0.x), m.x));
    o.y = __fadd_rn(__fsub_rn(c.y, __fmul_rn(tanhf(f0.y), c.y)), __fmul_rn(tanhf(g0.y), m.y));
    o.z = __fadd_rn(__fsub_rn(c.z, __fmul_rn(tanhf(f1.x), c.z)), __fmul_rn(tanhf(g1.x), m.z));
    o.w = __fadd_rn(__fsub_rn(c.w, __fmul_rn(tanhf(f1.y), c.w)), __fmul_rn(tanhf(g1.y), m.w));
    dst[i] = o;
}

void ggml_cuda_op_loop_ctrl_epilogue_f16gate(ggml_backend_cuda_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg,
        const half * forget_f16, const half * gain_f16, ggml_tensor * dst) {
    const int64_t total = cur->ne[0] * cur->ne[1];
    GGML_ASSERT(total % 4 == 0);
    const int64_t total4 = total >> 2;
    const ggml_cuda_kernel_launch_params params(dim3((unsigned int) ((total4 + 255) / 256), 1, 1), dim3(256, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(loop_ctrl_epilogue_f16gate_vec4_kernel, params,
            (const float4 *) cur->data, (const float4 *) msg->data,
            (const uint2 *) forget_f16, (const uint2 *) gain_f16,
            (float4 *) dst->data, total4);
}
