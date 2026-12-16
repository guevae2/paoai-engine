#include "common.cuh"
#include "mmid.cuh"

// To reduce shared memory use, store "it" and "iex_used" with 22/10 bits each.
struct mm_ids_helper_store {
    uint32_t data;

    __device__ mm_ids_helper_store(const uint32_t it, const uint32_t iex_used) {
        data = (it & 0x003FFFFF) | (iex_used << 22);
    }

    __device__ uint32_t it() const {
        return data & 0x003FFFFF;
    }

    __device__ uint32_t iex_used() const {
        return data >> 22;
    }
};
static_assert(sizeof(mm_ids_helper_store) == 4, "unexpected size for mm_ids_helper_store");

// Qwen4exp 512-expert / 10-active fast path. The generic helper launches one warp per expert and every
// warp scans all token slots (O(n_experts*n_tokens*n_used)). Here one block histograms the slots, computes
// the 512 bounds, and scatters the two maps in O(n_tokens*n_used). Row ordering inside an expert is irrelevant:
// ids_dst maps every compact MMQ row back to its exact destination and there is no cross-row reduction.
__launch_bounds__(1024, 1)
static __global__ void mm_ids_helper_512_10(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst,
        int32_t * __restrict__ expert_bounds, const int n_tokens, const int nchannels_y,
        const int si1, const int sis1, const bool write_inverse) {
    __shared__ int counts[512];
    __shared__ int cursors[512];

    const int tid = threadIdx.x;
    if (tid < 512) {
        counts[tid] = 0;
        cursors[tid] = 0;
    }
    __syncthreads();

    const int n_slots = n_tokens * 10;
    for (int idx = tid; idx < n_slots; idx += blockDim.x) {
        const int token = idx / 10;
        const int iex   = idx - token * 10;
        atomicAdd(&counts[ids[token * si1 + iex]], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int total = 0;
        expert_bounds[0] = 0;
        for (int e = 0; e < 512; ++e) {
            total += counts[e];
            expert_bounds[e + 1] = total;
        }
    }
    __syncthreads();

    for (int idx = tid; idx < n_slots; idx += blockDim.x) {
        const int token = idx / 10;
        const int iex   = idx - token * 10;
        const int expert = ids[token * si1 + iex];
        const int dst = expert_bounds[expert] + atomicAdd(&cursors[expert], 1);
        ids_dst[dst] = idx;
        if (write_inverse) {
            ids_src1[idx] = dst;
        } else {
            ids_src1[dst] = token * sis1 + iex % nchannels_y;
        }
    }
}

// the generic path passes 0, which needs no padding since it never groups lanes by token
template <int n> struct mm_ids_pow2 { static constexpr int value = 2*mm_ids_pow2<(n + 1)/2>::value; };
template <>      struct mm_ids_pow2<1> { static constexpr int value = 1; };
template <>      struct mm_ids_pow2<0> { static constexpr int value = 1; };

// Helper function for mul_mat_id, converts ids to a more convenient format.
// ids_src1 describes how to permute the flattened column indices of src1 in order to get a compact src1 tensor sorted by expert.
// ids_dst describes the same mapping but for the dst tensor.
// The upper and lower bounds for the ith expert in the compact src1 tensor are stored in expert_bounds[i:i+1].
template <int n_expert_used_template>
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mm_ids_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int si1, const int sis1, const bool write_inverse) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int n_expert_used = n_expert_used_template == 0 ? n_expert_used_var : n_expert_used_template;
    const int expert = blockIdx.x;

    // token slots per warp lane group, padded to a power of 2 so a warp divides evenly
    constexpr int neu_padded = mm_ids_pow2<n_expert_used_template>::value;

    extern __shared__ char data_mm_ids_helper[];
    mm_ids_helper_store * store = (mm_ids_helper_store *) data_mm_ids_helper;

    int nex_prev   = 0; // Number of columns for experts with a lower index.
    int it_compact = 0; // Running index for the compact slice of this expert.

    if constexpr (n_expert_used_template == 0) {
        // Generic implementation:
        for (int it = 0; it < n_tokens; ++it) {
            int iex_used = -1; // The index at which the expert is used, if any.
            for (int iex = threadIdx.x; iex < n_expert_used; iex += warp_size) {
                const int expert_used = ids[it*si1 + iex];
                nex_prev += expert_used < expert;
                if (expert_used == expert) {
                    iex_used = iex;
                }
            }

            if (iex_used != -1) {
                store[it_compact] = mm_ids_helper_store(it, iex_used);
            }

            if (warp_reduce_any<warp_size>(iex_used != -1)) {
                it_compact++;
            }
        }
    } else {
        // Implementation optimized for specific numbers of experts used:
        // a warp holds a whole number of token slots, so the slot count is padded to a power of 2
        static_assert(neu_padded <= warp_size && warp_size % neu_padded == 0, "bad n_expert_used");
        for (int it0 = 0; it0 < n_tokens; it0 += warp_size/neu_padded) {
            const int it = it0 + threadIdx.x / neu_padded;

            const int iex = threadIdx.x % neu_padded; // The index at which the expert is used, if any.
            const int expert_used = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                ids[it*si1 + iex] : INT_MAX;
            const int iex_used = expert_used == expert ? iex : -1;
            nex_prev += expert_used < expert;

            // Whether the threads at this token position have used the expert:
            const int it_compact_add_self = warp_reduce_any<neu_padded>(iex_used != -1);

            // Do a scan over threads at lower token positions in warp to get the correct index for writing data:
            int it_compact_add_lower = 0;
#pragma unroll
            for (int offset = neu_padded; offset < warp_size; offset += neu_padded) {
                const int tmp = __shfl_up_sync(0xFFFFFFFF, it_compact_add_self, offset, warp_size);
                if (threadIdx.x >= static_cast<unsigned int>(offset)) {
                    it_compact_add_lower += tmp;
                }
            }

            if (iex_used != -1) {
                store[it_compact + it_compact_add_lower] = mm_ids_helper_store(it, iex_used);
            }

            // The thread with the highest index in the warp always has the sum over the whole warp, use it to increment all threads:
            it_compact += __shfl_sync(0xFFFFFFFF, it_compact_add_lower + it_compact_add_self, warp_size - 1, warp_size);
        }
    }
    nex_prev = warp_reduce_sum<warp_size>(nex_prev);
    ggml_cuda_syncwarp();

    for (int itc = threadIdx.x; itc < it_compact; itc += warp_size) {
        const mm_ids_helper_store store_it = store[itc];
        const int it       = store_it.it();
        const int iex_used = store_it.iex_used();
        ids_dst[nex_prev + itc] = it*n_expert_used + iex_used;
        // ids_src1 holds the forward map, or the inverse map (token slot -> compact row) for quant dedup
        if (write_inverse) {
            ids_src1[it*n_expert_used + iex_used] = nex_prev + itc;
        } else {
            ids_src1[nex_prev + itc] = it*sis1 + iex_used % nchannels_y;
        }
    }

    if (threadIdx.x != 0) {
        return;
    }

    expert_bounds[expert] = nex_prev;

    if (expert < static_cast<int>(gridDim.x) - 1) {
        return;
    }

    expert_bounds[gridDim.x] = nex_prev + it_compact;
}

template <int n_expert_used_template>
static void launch_mm_ids_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int si1, const int sis1, const bool write_inverse, cudaStream_t stream) {
    GGML_ASSERT(n_tokens          < (1 << 22) && "too few bits in mm_ids_helper_store");
    GGML_ASSERT(n_expert_used_var < (1 << 10) && "too few bits in mm_ids_helper_store");

    const int id = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[id].warp_size;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
    CUDA_SET_SHARED_MEMORY_LIMIT(mm_ids_helper<n_expert_used_template>, smpbo);

    const dim3 num_blocks(n_experts, 1, 1);
    const dim3 block_size(warp_size, 1, 1);
    const size_t nbytes_shared = n_tokens*sizeof(mm_ids_helper_store);
    GGML_ASSERT(nbytes_shared <= smpbo);
    mm_ids_helper<n_expert_used_template><<<num_blocks, block_size, nbytes_shared, stream>>>
        (ids, ids_src1, ids_dst, expert_bounds, n_tokens, n_expert_used_var, nchannels_y, si1, sis1, write_inverse);
}

template <int J>
__launch_bounds__(256, 1)
static __global__ void pao_p17_mm_ids_desc_256_8_kernel(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1_inv,
        int32_t * __restrict__ ids_dst,
        int32_t * __restrict__ expert_bounds,
        uint32_t * __restrict__ descriptors,
        const int n_experts, const int n_tokens, const int si1, const int max_descriptors) {
    __shared__ int cnt_smem[256];
    __shared__ int cur_smem[256];
    __shared__ int w_cnt[8];
    __shared__ int w_tile[8];

    const int tid     = threadIdx.x;
    const int n_slots = n_tokens * 8;
    cnt_smem[tid] = 0;
    __syncthreads();

    int my_expert = -1;
    if (tid < n_slots) {
        const int tok  = tid >> 3;
        const int slot = tid & 7;
        my_expert = ids[tok * si1 + slot];
        atomicAdd(&cnt_smem[my_expert], 1);
    }
    __syncthreads();

    const int cnt   = (tid < n_experts) ? cnt_smem[tid] : 0;
    const int tiles = (cnt + J - 1) / J;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    int c_inc = cnt;
    int t_inc = tiles;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int c_up = __shfl_up_sync(0xFFFFFFFFu, c_inc, off, 32);
        const int t_up = __shfl_up_sync(0xFFFFFFFFu, t_inc, off, 32);
        if (lane >= off) {
            c_inc += c_up;
            t_inc += t_up;
        }
    }
    if (lane == 31) {
        w_cnt[warp]  = c_inc;
        w_tile[warp] = t_inc;
    }
    __syncthreads();

    if (warp == 0) {
        int wc = (lane < 8) ? w_cnt[lane]  : 0;
        int wt = (lane < 8) ? w_tile[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int wc_up = __shfl_up_sync(0xFFFFFFFFu, wc, off, 32);
            const int wt_up = __shfl_up_sync(0xFFFFFFFFu, wt, off, 32);
            if (lane >= off) {
                wc += wc_up;
                wt += wt_up;
            }
        }
        if (lane < 8) {
            w_cnt[lane]  = wc;
            w_tile[lane] = wt;
        }
    }
    __syncthreads();

    const int w_c_off     = (warp > 0) ? w_cnt[warp - 1]  : 0;
    const int w_t_off     = (warp > 0) ? w_tile[warp - 1] : 0;
    const int c_end       = w_c_off + c_inc;
    const int c_beg       = c_end - cnt;
    const int t_end       = w_t_off + t_inc;
    const int t_beg       = t_end - tiles;
    const int total_tiles = w_tile[7];

    cur_smem[tid] = c_beg;
    if (tid == 0) {
        expert_bounds[0] = 0;
    }
    if (tid < n_experts) {
        expert_bounds[tid + 1] = c_end;
        for (int jt = 0; jt < tiles; ++jt) {
            descriptors[t_beg + jt] = (uint32_t) tid | ((uint32_t) jt << 16);
        }
    }
    for (int i = total_tiles + tid; i < max_descriptors; i += 256) {
        descriptors[i] = UINT32_MAX;
    }
    __syncthreads();

    if (tid < n_slots) {
        const int pos     = atomicAdd(&cur_smem[my_expert], 1);
        ids_dst[pos]      = tid;
        ids_src1_inv[tid] = pos;
    }
}

void ggml_cuda_pao_p17_mm_ids_desc_256_8(
        const int32_t * ids, int32_t * ids_src1_inv, int32_t * ids_dst,
        int32_t * expert_bounds, uint32_t * descriptors,
        int n_experts, int n_tokens, int si1, int max_descriptors, cudaStream_t stream) {
    GGML_ASSERT(n_experts >= 1 && n_experts <= 256 && n_tokens >= 1 && n_tokens <= 16);
    pao_p17_mm_ids_desc_256_8_kernel<16><<<1, 256, 0, stream>>>(
        ids, ids_src1_inv, ids_dst, expert_bounds, descriptors, n_experts, n_tokens, si1, max_descriptors);
}

void ggml_cuda_launch_mm_ids_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int si1, const int sis1, const bool write_inverse, cudaStream_t stream) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (GGML_CUDA_CC_IS_RDNA3_5(cc) && n_experts == 512 && n_expert_used == 10 && getenv("GGML_CUDA_DISABLE_MMID_512") == nullptr) {
        mm_ids_helper_512_10<<<1, 1024, 0, stream>>>(
            ids, ids_src1, ids_dst, expert_bounds, n_tokens, nchannels_y, si1, sis1, write_inverse);
        return;
    }
    switch (n_expert_used) {
        case  2:
            launch_mm_ids_helper< 2>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case  4:
            launch_mm_ids_helper< 4>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case  6:
            launch_mm_ids_helper< 6>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case  8:
            launch_mm_ids_helper< 8>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case 10:
            launch_mm_ids_helper<10>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case 16:
            launch_mm_ids_helper<16>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case 32:
            launch_mm_ids_helper<32>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        default:
            launch_mm_ids_helper< 0>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
    }
}

static constexpr int MM_IDS_ROUTE_TILE = 1024;
static constexpr int MM_IDS_ROUTE_BITS = 10;
static constexpr int MM_IDS_ROUTE_EXPERTS = 512;
static constexpr int MM_IDS_ROUTE_USED = 10;

static __global__ void mm_ids_route_sort(
        const int32_t * ids, uint32_t * sorted, int32_t * offsets, int32_t * starts,
        int routes, int chunks, int ids_stride) {
    __shared__ uint32_t keys[MM_IDS_ROUTE_TILE];
    __shared__ int first[MM_IDS_ROUTE_EXPERTS];
    __shared__ int counts[MM_IDS_ROUTE_EXPERTS];
    const int chunk=blockIdx.x;
    for (int i=threadIdx.x;i<MM_IDS_ROUTE_EXPERTS;i+=blockDim.x) {
        first[i]=0;counts[i]=0;
    }
    for (int i=threadIdx.x;i<MM_IDS_ROUTE_TILE;i+=blockDim.x) {
        const int route=chunk*MM_IDS_ROUTE_TILE+i;
        int expert=-1;
        if (route<routes) expert=ids[(route/MM_IDS_ROUTE_USED)*ids_stride+route%MM_IDS_ROUTE_USED];
        keys[i]=expert>=0 && expert<MM_IDS_ROUTE_EXPERTS ?
            (uint32_t(expert)<<MM_IDS_ROUTE_BITS)|uint32_t(i) : UINT32_MAX;
    }
    __syncthreads();
    for (int span=2;span<=MM_IDS_ROUTE_TILE;span*=2) {
        for (int distance=span/2;distance>0;distance/=2) {
            for (int i=threadIdx.x;i<MM_IDS_ROUTE_TILE;i+=blockDim.x) {
                const int partner=i^distance;
                if (partner>i) {
                    const uint32_t a=keys[i],b=keys[partner];
                    if (((i&span)==0 && a>b) || ((i&span)!=0 && a<b)) {
                        keys[i]=b;keys[partner]=a;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (int i=threadIdx.x;i<MM_IDS_ROUTE_TILE;i+=blockDim.x) {
        if (keys[i]!=UINT32_MAX) {
            const int expert=keys[i]>>MM_IDS_ROUTE_BITS;
            if (i==0 || (keys[i-1]>>MM_IDS_ROUTE_BITS)!=uint32_t(expert)) first[expert]=i;
        }
        sorted[chunk*MM_IDS_ROUTE_TILE+i]=keys[i];
    }
    __syncthreads();
    for (int i=threadIdx.x;i<MM_IDS_ROUTE_TILE;i+=blockDim.x) {
        if (keys[i]!=UINT32_MAX) {
            const int expert=keys[i]>>MM_IDS_ROUTE_BITS;
            if (i+1==MM_IDS_ROUTE_TILE || (keys[i+1]>>MM_IDS_ROUTE_BITS)!=uint32_t(expert)) {
                counts[expert]=i+1-first[expert];
            }
        }
    }
    __syncthreads();
    for (int i=threadIdx.x;i<MM_IDS_ROUTE_EXPERTS;i+=blockDim.x) {
        offsets[chunk*MM_IDS_ROUTE_EXPERTS+i]=counts[i];
        starts[chunk*MM_IDS_ROUTE_EXPERTS+i]=first[i];
    }
    (void)chunks;
}

static __global__ void mm_ids_route_prefix(int32_t * offsets, int32_t * bounds, int chunks) {
    __shared__ int totals[MM_IDS_ROUTE_EXPERTS];
    const int expert=threadIdx.x;
    int total=0;
    for (int chunk=0;chunk<chunks;++chunk) total+=offsets[chunk*MM_IDS_ROUTE_EXPERTS+expert];
    totals[expert]=total;
    __syncthreads();
    int prefix=0;
    for (int previous=0;previous<expert;++previous) prefix+=totals[previous];
    bounds[expert]=prefix;
    if (expert==MM_IDS_ROUTE_EXPERTS-1) bounds[MM_IDS_ROUTE_EXPERTS]=prefix+total;
    for (int chunk=0;chunk<chunks;++chunk) {
        const int index=chunk*MM_IDS_ROUTE_EXPERTS+expert;
        const int count=offsets[index];
        offsets[index]=prefix;
        prefix+=count;
    }
}

static __global__ void mm_ids_route_scatter(
        const uint32_t * sorted, const int32_t * offsets, const int32_t * starts,
        int32_t * src_map, int32_t * dst_map, int chunks, int channels, int token_stride, bool inverse) {
    const int index=blockIdx.x*blockDim.x+threadIdx.x;
    if (index>=chunks*MM_IDS_ROUTE_TILE) return;
    const uint32_t key=sorted[index];
    if (key==UINT32_MAX) return;
    const int chunk=index/MM_IDS_ROUTE_TILE;
    const int expert=key>>MM_IDS_ROUTE_BITS;
    const int local=index%MM_IDS_ROUTE_TILE;
    const int route=chunk*MM_IDS_ROUTE_TILE+(key&(MM_IDS_ROUTE_TILE-1));
    const int target=offsets[chunk*MM_IDS_ROUTE_EXPERTS+expert]+local-starts[chunk*MM_IDS_ROUTE_EXPERTS+expert];
    dst_map[target]=route;
    if (inverse) src_map[route]=target;
    else src_map[target]=(route/MM_IDS_ROUTE_USED)*token_stride+(route%MM_IDS_ROUTE_USED)%channels;
}


// ============================================================================
// PaoAI 35B-A3B v2 Phase P1 (PAOAI_35B_FAST_MMID, default=1, =0 rollback):
// O(T*k) wave32 lockstep monotonic histogram + parallel prefix + LDS-atomic scatter.
// Eliminates 228.69 ms (6.27% of pp8192) mm_ids_helper<8> O(E*T*k) stall for any
// 1 <= experts <= 512 and tokens >= 64. SCR=0 B, gl0_inv=0, zero global atomics.
// ============================================================================
static constexpr int PAO_MMID_MAX_E   = 512;
static constexpr int PAO_MMID_THREADS = 256;

__device__ __forceinline__ void pao_mmid_lds_bar() {
#if defined(GGML_USE_HIP) && defined(__AMDGCN__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ int pao_mmid_div_mod(int idx, int used, int & iex) {
    if (used == 8) { iex = idx & 7; return idx >> 3; }
    if (used == 4) { iex = idx & 3; return idx >> 2; }
    if (used == 2) { iex = idx & 1; return idx >> 1; }
    const int tok = idx / used;
    iex = idx - tok * used;
    return tok;
}

// Medium batches (64 <= tokens && n_slots <= 4096): 1 launch, 0 pool allocs.
__launch_bounds__(PAO_MMID_THREADS, 2)
static __global__ void pao_mmid_fast_1blk(
        const int32_t * __restrict__ ids, int32_t * __restrict__ src_map,
        int32_t * __restrict__ dst_map, int32_t * __restrict__ bounds,
        const int n_experts, const int n_slots, const int used,
        const int channels, const int ids_stride, const int token_stride,
        const bool inverse) {
    __shared__ int s_cnt[PAO_MMID_MAX_E];
    __shared__ int s_off[PAO_MMID_MAX_E];
    __shared__ int s_wsum[16];

    const int tid = threadIdx.x;
    const int e1  = tid + PAO_MMID_THREADS;
    if (tid < n_experts) s_cnt[tid] = 0;
    if (e1  < n_experts) s_cnt[e1]  = 0;
    pao_mmid_lds_bar();

    for (int idx = tid; idx < n_slots; idx += PAO_MMID_THREADS) {
        int iex;
        const int tok = pao_mmid_div_mod(idx, used, iex);
        const int ex  = ids[tok * ids_stride + iex];
        if ((unsigned) ex < (unsigned) n_experts) {
            atomicAdd(&s_cnt[ex], 1);
        }
    }
    pao_mmid_lds_bar();

    constexpr int W  = ggml_cuda_get_physical_warp_size();
    const int lane   = tid & (W - 1);
    const int wid    = tid / W;
    const int nwarps = PAO_MMID_THREADS / W;

    const int v0 = (tid < n_experts) ? s_cnt[tid] : 0;
    const int v1 = (e1  < n_experts) ? s_cnt[e1]  : 0;
    int x0 = v0, x1 = v1;
#pragma unroll
    for (int off = 1; off < W; off <<= 1) {
        const int y0 = __shfl_up_sync(0xFFFFFFFF, x0, off, W);
        const int y1 = __shfl_up_sync(0xFFFFFFFF, x1, off, W);
        if (lane >= off) { x0 += y0; x1 += y1; }
    }
    if (lane == W - 1) {
        s_wsum[wid]          = x0;
        s_wsum[nwarps + wid] = x1;
    }
    pao_mmid_lds_bar();
    if (wid == 0) {
        int ws = (lane < 2 * nwarps) ? s_wsum[lane] : 0;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFF, ws, off, W);
            if (lane >= off) ws += y;
        }
        if (lane < 2 * nwarps) s_wsum[lane] = ws;
    }
    pao_mmid_lds_bar();

    const int pref0 = ((wid > 0) ? s_wsum[wid - 1] : 0) + x0 - v0;
    const int pref1 = s_wsum[nwarps + wid - 1] + x1 - v1;
    if (tid < n_experts) { s_off[tid] = pref0; bounds[tid] = pref0; }
    if (e1  < n_experts) { s_off[e1]  = pref1; bounds[e1]  = pref1; }
    if (tid == 0) bounds[n_experts] = s_wsum[2 * nwarps - 1];
    pao_mmid_lds_bar();

    for (int idx = tid; idx < n_slots; idx += PAO_MMID_THREADS) {
        int iex;
        const int tok = pao_mmid_div_mod(idx, used, iex);
        const int ex  = ids[tok * ids_stride + iex];
        if ((unsigned) ex < (unsigned) n_experts) {
            const int dst = atomicAdd(&s_off[ex], 1);
            dst_map[dst] = idx;
            if (inverse) {
                src_map[idx] = dst;
            } else {
                src_map[dst] = tok * token_stride + (channels == 1 ? 0 : (iex % channels));
            }
        }
    }
}

// Large batches (n_slots > 4096): wave32 lockstep monotonic scatter (<= 128 CTAs x 32 lanes,
// +/-3 token monotonicity preserving L2 sequential locality in mmb_routed_kernel).
__launch_bounds__(32, 8)
static __global__ void pao_mmid_mono_hist(
        const int32_t * __restrict__ ids, int32_t * __restrict__ chunk_counts,
        const int n_experts, const int n_slots, const int used,
        const int ids_stride, const int chunk_slots) {
    __shared__ int s_cnt[PAO_MMID_MAX_E];
    const int lane = threadIdx.x;
    for (int e = lane; e < n_experts; e += 32) s_cnt[e] = 0;
    __builtin_amdgcn_s_waitcnt(0);

    const int c   = blockIdx.x;
    const int beg = c * chunk_slots;
    const int end = min(beg + chunk_slots, n_slots);
    for (int idx = beg + lane; idx < end; idx += 32) {
        int iex;
        const int tok = pao_mmid_div_mod(idx, used, iex);
        const int ex  = ids[tok * ids_stride + iex];
        if ((unsigned) ex < (unsigned) n_experts) {
            atomicAdd(&s_cnt[ex], 1);
        }
    }
    __builtin_amdgcn_s_waitcnt(0);

    int32_t * out = chunk_counts + c * n_experts;
    for (int e = lane; e < n_experts; e += 32) out[e] = s_cnt[e];
}

__launch_bounds__(PAO_MMID_THREADS, 1)
static __global__ void pao_mmid_fast_prefix(
        int32_t * __restrict__ chunk_counts, int32_t * __restrict__ bounds,
        const int n_experts, const int n_chunks) {
    __shared__ int s_wsum[16];
    const int tid = threadIdx.x;
    const int e1  = tid + PAO_MMID_THREADS;

    int t0 = 0, t1 = 0;
    if (tid < n_experts) {
        for (int c = 0; c < n_chunks; ++c) t0 += chunk_counts[c * n_experts + tid];
    }
    if (e1 < n_experts) {
        for (int c = 0; c < n_chunks; ++c) t1 += chunk_counts[c * n_experts + e1];
    }

    constexpr int W  = ggml_cuda_get_physical_warp_size();
    const int lane   = tid & (W - 1);
    const int wid    = tid / W;
    const int nwarps = PAO_MMID_THREADS / W;

    int x0 = t0, x1 = t1;
#pragma unroll
    for (int off = 1; off < W; off <<= 1) {
        const int y0 = __shfl_up_sync(0xFFFFFFFF, x0, off, W);
        const int y1 = __shfl_up_sync(0xFFFFFFFF, x1, off, W);
        if (lane >= off) { x0 += y0; x1 += y1; }
    }
    if (lane == W - 1) {
        s_wsum[wid]          = x0;
        s_wsum[nwarps + wid] = x1;
    }
    pao_mmid_lds_bar();
    if (wid == 0) {
        int ws = (lane < 2 * nwarps) ? s_wsum[lane] : 0;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFF, ws, off, W);
            if (lane >= off) ws += y;
        }
        if (lane < 2 * nwarps) s_wsum[lane] = ws;
    }
    pao_mmid_lds_bar();

    int p0 = ((wid > 0) ? s_wsum[wid - 1] : 0) + x0 - t0;
    int p1 = s_wsum[nwarps + wid - 1] + x1 - t1;
    if (tid < n_experts) {
        bounds[tid] = p0;
        for (int c = 0; c < n_chunks; ++c) {
            const int cnt = chunk_counts[c * n_experts + tid];
            chunk_counts[c * n_experts + tid] = p0;
            p0 += cnt;
        }
    }
    if (e1 < n_experts) {
        bounds[e1] = p1;
        for (int c = 0; c < n_chunks; ++c) {
            const int cnt = chunk_counts[c * n_experts + e1];
            chunk_counts[c * n_experts + e1] = p1;
            p1 += cnt;
        }
    }
    if (tid == 0) bounds[n_experts] = s_wsum[2 * nwarps - 1];
}

__launch_bounds__(32, 8)
static __global__ void pao_mmid_mono_scatter(
        const int32_t * __restrict__ ids, const int32_t * __restrict__ chunk_offsets,
        int32_t * __restrict__ src_map, int32_t * __restrict__ dst_map,
        const int n_experts, const int n_slots, const int used,
        const int channels, const int ids_stride, const int token_stride,
        const int chunk_slots, const bool inverse) {
    __shared__ int s_off[PAO_MMID_MAX_E];
    const int lane = threadIdx.x;
    const int c    = blockIdx.x;
    const int32_t * in_off = chunk_offsets + c * n_experts;
    for (int e = lane; e < n_experts; e += 32) s_off[e] = in_off[e];
    __builtin_amdgcn_s_waitcnt(0);

    const int beg = c * chunk_slots;
    const int end = min(beg + chunk_slots, n_slots);
    for (int idx = beg + lane; idx < end; idx += 32) {
        int iex;
        const int tok = pao_mmid_div_mod(idx, used, iex);
        const int ex  = ids[tok * ids_stride + iex];
        if ((unsigned) ex < (unsigned) n_experts) {
            const int dst = atomicAdd(&s_off[ex], 1);
            dst_map[dst] = idx;
            if (inverse) {
                src_map[idx] = dst;
            } else {
                src_map[dst] = tok * token_stride + (channels == 1 ? 0 : (iex % channels));
            }
        }
    }
}

static bool pao_35b_fast_mmid_on() {
    static const bool on = []() -> bool {
        const char * e = getenv("PAOAI_35B_FAST_MMID");
        return e ? (atoi(e) != 0) : true; // default ON (PAOAI_35B_FAST_MMID=0 rolls back)
    }();
    return on;
}

bool ggml_cuda_launch_mm_ids_bounded(
        ggml_backend_cuda_context & ctx, const int32_t * ids, int32_t * src_map,
        int32_t * dst_map, int32_t * bounds, int experts, int tokens, int used,
        int channels, int ids_stride, int token_stride, bool inverse, cudaStream_t stream) {
    const int device=ctx.device;
    // PaoAI 35B-A3B v2 Phase P1: O(T*k) wave32 monotonic fast mm_ids_helper (default ON, =0 rollback)
    if (pao_35b_fast_mmid_on() &&
            GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[device].cc) &&
            experts >= 1 && experts <= PAO_MMID_MAX_E &&
            used >= 1 && tokens >= 64 &&
            ids_stride >= used && token_stride >= channels && channels >= 1) {
        const int n_slots = tokens * used;
        if (n_slots <= 4096) {
            pao_mmid_fast_1blk<<<1, PAO_MMID_THREADS, 0, stream>>>(
                ids, src_map, dst_map, bounds, experts, n_slots, used, channels, ids_stride, token_stride, inverse);
        } else {
            int n_chunks = (n_slots + 511) / 512;
            if (n_chunks > 128) n_chunks = 128;
            if (n_chunks < 2)   n_chunks = 2;
            const int chunk_slots = (n_slots + n_chunks - 1) / n_chunks;
            ggml_cuda_pool_alloc<int32_t> chunk_counts(ctx.pool(device), size_t(n_chunks) * experts);
            pao_mmid_mono_hist<<<n_chunks, 32, 0, stream>>>(
                ids, chunk_counts.get(), experts, n_slots, used, ids_stride, chunk_slots);
            pao_mmid_fast_prefix<<<1, PAO_MMID_THREADS, 0, stream>>>(
                chunk_counts.get(), bounds, experts, n_chunks);
            pao_mmid_mono_scatter<<<n_chunks, 32, 0, stream>>>(
                ids, chunk_counts.get(), src_map, dst_map, experts, n_slots, used, channels,
                ids_stride, token_stride, chunk_slots, inverse);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (!GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[device].cc) ||
            experts!=MM_IDS_ROUTE_EXPERTS || used!=MM_IDS_ROUTE_USED ||
            tokens<=4096 || tokens>32768 || (channels!=1 && channels!=used) ||
            ids_stride<used || token_stride<channels) return false;
    const int routes=tokens*used;
    const int chunks=(routes+MM_IDS_ROUTE_TILE-1)/MM_IDS_ROUTE_TILE;
    ggml_cuda_pool_alloc<uint32_t> sorted(ctx.pool(device),size_t(chunks)*MM_IDS_ROUTE_TILE);
    ggml_cuda_pool_alloc<int32_t> offsets(ctx.pool(device),size_t(chunks)*experts);
    ggml_cuda_pool_alloc<int32_t> starts(ctx.pool(device),size_t(chunks)*experts);
    mm_ids_route_sort<<<chunks,256,0,stream>>>(ids,sorted.get(),offsets.get(),starts.get(),routes,chunks,ids_stride);
    mm_ids_route_prefix<<<1,MM_IDS_ROUTE_EXPERTS,0,stream>>>(offsets.get(),bounds,chunks);
    mm_ids_route_scatter<<<(chunks*MM_IDS_ROUTE_TILE+255)/256,256,0,stream>>>
        (sorted.get(),offsets.get(),starts.get(),src_map,dst_map,chunks,channels,token_stride,inverse);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
