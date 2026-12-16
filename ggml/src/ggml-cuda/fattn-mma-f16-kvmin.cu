#include "fattn-mma-f16.cuh"

template<int DV, int ncols1, int ncols2, bool needs_fixup, bool is_fixup>
static __device__ __forceinline__ void flash_attn_kvmin_write_empty(
        float2 * dstk, float2 * dst_meta, const float * sinks_f,
        const uint3 ne01, const int ne02, const int gqa_ratio,
        const int jt, const int zt_gqa, const uint32_t sinks_stride) {
    constexpr int ncols = ncols1 * ncols2;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int nthreads = blockDim.x * blockDim.y;
    const float2 zero2 = make_float2(0.0f, 0.0f);

    if constexpr (is_fixup) {
        float2 * dstk_fixup_data = dst_meta + gridDim.x*(2*ncols) + blockIdx.x*(ncols*(DV/2));
        for (int idx = tid; idx < ncols*(DV/2); idx += nthreads) {
            dstk_fixup_data[idx] = zero2;
        }
        if (tid < ncols) {
            dst_meta[(gridDim.x + blockIdx.x)*ncols + tid] = make_float2(-FLT_MAX/2, 0.0f);
        }
    } else {
        if constexpr (needs_fixup) {
            if (tid < ncols) {
                const int j_dst = tid / ncols2;
                const int c_dst = tid % ncols2;
                float m = -FLT_MAX/2;
                float r = 0.0f;
                if (sinks_f && jt*ncols1 + j_dst < int(ne01.z) && (ncols2 == 1 || zt_gqa*ncols2 + c_dst < gqa_ratio)) {
                    m = sinks_f[c_dst + int64_t(jt*ncols1 + j_dst)*sinks_stride];
                    r = 1.0f;
                }
                dst_meta[blockIdx.x*ncols + tid] = make_float2(m, r);
            }
        }
        for (int idx = tid; idx < ncols*(DV/2); idx += nthreads) {
            const int jc_dst = idx / (DV/2);
            const int k      = idx % (DV/2);
            const int j_dst  = jc_dst / ncols2;
            const int c_dst  = jc_dst % ncols2;
            if ((ncols1 == 1 || jt*ncols1 + j_dst < int(ne01.z)) && (ncols2 == 1 || zt_gqa*ncols2 + c_dst < gqa_ratio)) {
                dstk[((jt*ncols1 + j_dst)*ne02 + c_dst)*(DV/2) + k] = zero2;
            }
        }
    }
    __syncthreads();
}

template<int DKQ, int DV, int ncols1, int ncols2, bool use_logit_softcap, bool V_is_K_view, bool use_sparse, ggml_type type_K, ggml_type type_V, bool bias_indexed = false, int rdna_mode = 0>
__launch_bounds__(ggml_cuda_fattn_mma_get_nthreads_dev(DKQ, DV, ncols1*ncols2, rdna_mode), ggml_cuda_fattn_mma_get_occupancy_dev(DKQ, DV, ncols1*ncols2, rdna_mode))
static __global__ void flash_attn_ext_f16_kvmin(
        const float2 * Q_ptr,
        const char   * K_ptr,
        const char   * V_ptr,
        const half   * mask_ptr,
        const float  * sinks_ptr,
        const int    * KV_max_ptr,
        const int    * KV_rows_ptr,
        float        * dst_ptr,
        float2       * dst_meta_ptr,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t s01,  const int32_t s02,  const int32_t s03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t s11,  const int32_t s12,  const int64_t s13,
                            const int32_t s21,  const int32_t s22,  const int64_t s23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t s31,  const int64_t s32,  const int64_t s33,
        const fattn_bias_indexed bias,
        const uint32_t sinks_stride) {
    if constexpr (!bias_indexed) {
        GGML_UNUSED(bias);
    }
    ggml_cuda_pdl_sync(); // TODO optimize placement
#if defined(FLASH_ATTN_AVAILABLE) && (defined(VOLTA_MMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE))
    using T_K = decltype(ggml_cuda_fattn_kv_dtype<type_K>());
    using T_V = decltype(ggml_cuda_fattn_kv_dtype<type_V>());

    const float2 * GGML_CUDA_RESTRICT Q              = Q_ptr;
    const T_K    * GGML_CUDA_RESTRICT K              = (const T_K *) K_ptr;
    const T_V    * GGML_CUDA_RESTRICT V              = (const T_V *) V_ptr;
    const half   * GGML_CUDA_RESTRICT mask           = mask_ptr;
    const float  * GGML_CUDA_RESTRICT sinks          = sinks_ptr;
    // sparse: one index list per (sequence, query tile), the live count of each list follows the lists
    const int  * GGML_CUDA_RESTRICT sparse_indices = use_sparse ? KV_max_ptr : nullptr;
    const int  * GGML_CUDA_RESTRICT KV_max         = KV_max_ptr;
    float      * GGML_CUDA_RESTRICT dst            = dst_ptr;
    float2     * GGML_CUDA_RESTRICT dst_meta       = dst_meta_ptr;

    // Skip unused kernel variants for faster compilation:
    if (use_logit_softcap && !(DKQ == 128 || DKQ == 256 || DKQ == 512)) {
        NO_DEVICE_CODE;
        return;
    }
    if (DKQ == 192 && ncols2 != 8 && ncols2 != 16) {
        NO_DEVICE_CODE;
        return;
    }

    if (!ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, ncols1, ncols2) && use_sparse) {
        NO_DEVICE_CODE;
        return;
    }
#ifdef VOLTA_MMA_AVAILABLE
    if (ncols1*ncols2 < 32) {
        NO_DEVICE_CODE;
        return;
    }
#endif // VOLTA_MMA_AVAILABLE

#if __CUDA_ARCH__ == GGML_CUDA_CC_TURING
    if (ncols1*ncols2 > 32) {
        NO_DEVICE_CODE;
        return;
    }
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_TURING

#if defined(AMD_WMMA_AVAILABLE)
    if (ncols1*ncols2 < 16 || DKQ > 256) {
        NO_DEVICE_CODE;
        return;
    }
#endif // defined(AMD_WMMA_AVAILABLE)

#if defined(AMD_MFMA_AVAILABLE)
    if (ncols1*ncols2 < 16 || (DKQ > 256 && ncols1*ncols2 < 32 && !use_sparse)) {
        NO_DEVICE_CODE;
        return;
    }
#endif // defined(AMD_MFMA_AVAILABLE)

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int ncols     = ncols1 * ncols2;
    constexpr int nbatch_fa = ggml_cuda_fattn_mma_get_nbatch_fa_dev(DKQ, DV, ncols, rdna_mode);
    constexpr int nthreads  = ggml_cuda_fattn_mma_get_nthreads_dev(DKQ, DV, ncols, rdna_mode);
    constexpr int nwarps    = nthreads / warp_size;

    const int gqa_ratio = ne02 / ne12; // With grouped query attention there are > 1 Q matrices per K, V matrix.

    const int stride_V = V_is_K_view ? s11 : s21;

    const int iter_k     = (ne11      + (nbatch_fa - 1)) / nbatch_fa;
    const int iter_j     = (ne01.z    + (ncols1    - 1)) / ncols1;
    const int iter_z_gqa = (gqa_ratio + (ncols2    - 1)) / ncols2;

    if (use_sparse) {
        KV_max = KV_max_ptr + int64_t(iter_j)*ne33*ne11;
    }

    // kbc == k block continuous, current index in continuous ijk space.
    int       kbc      = int64_t(blockIdx.x + 0)*(iter_k*iter_j*iter_z_gqa*ne12*ne03) / gridDim.x;
    const int kbc_stop = int64_t(blockIdx.x + 1)*(iter_k*iter_j*iter_z_gqa*ne12*ne03) / gridDim.x;

    // If the seams of 2 CUDA blocks fall within an output tile their results need to be combined.
    // For this we need to track both the block that starts the tile (needs_fixup) and the block that finishes the tile (is_fixup).
    // In the most general case >2 seams can fall into the same tile.

    // kb0 == k start index when in the output tile.
    int kb0_start = kbc % iter_k;
    int kb0_stop  = min(iter_k, kb0_start + kbc_stop - kbc);

    // Rotate the K/V block order: kbc uses K/V block (kbc - kbc_tile) % iter_k instead of kbc % iter_k, kbc_tile is the start of the CUDA block that started the tile.
    // Then concurrent CUDA blocks use the same K/V blocks and can share them in L2. Only with multi-stage loading, else they all wait for the same K/V data.
    constexpr bool rotate = ggml_cuda_fattn_mma_get_nstages_dev(DKQ, DV, ncols1, ncols2, use_sparse, rdna_mode) > 1;
    const int kbc0     = kbc;
    int       kbc_tile = kbc;
    if (rotate && kb0_start != 0) {
        // Get the CUDA block that started the tile, inverse of the kbc formula above:
        const int64_t nkbc    = int64_t(iter_k)*iter_j*iter_z_gqa*ne12*ne03;
        const int64_t b_first = ((kbc - kb0_start + 1)*int64_t(gridDim.x) - 1) / nkbc;
        kbc_tile = b_first*nkbc / gridDim.x;
    }

    while (kbc < kbc_stop && kb0_stop == iter_k) {
        // z_KV == K/V head index, zt_gqa = Q head start index per K/V head, jt = token position start index
        const int sequence =  kbc /(iter_k*iter_j*iter_z_gqa*ne12);
        const int z_KV     = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence)/(iter_k*iter_j*iter_z_gqa);
        const int zt_gqa   = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence - iter_k*iter_j*iter_z_gqa * z_KV)/(iter_k*iter_j);
        const int jt       = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence - iter_k*iter_j*iter_z_gqa * z_KV - iter_k*iter_j * zt_gqa) / iter_k;

        const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.

        const float2 * Q_f2   = Q + s03*sequence + s02*zt_Q;
        const T_K    * K_h2   = K + s13*sequence + s12*z_KV;
        const half   * mask_h = ncols2 == 1 && !mask ? nullptr :
            mask + s33*(sequence % ne33) + s32*(zt_Q % ne32);
        float2       * dstk   = ((float2 *) dst) + (sequence*ne01.z*ne02 + zt_Q) * (DV/2);

        const T_V   * V_h2 = V_is_K_view ? (const T_V *) K_h2 : V + s23*sequence + s22*z_KV;
        const float * sinks_f = sinks ? sinks + int64_t(sequence)*ne01.z*sinks_stride + zt_Q : nullptr;
        const int32_t * indices = use_sparse ? sparse_indices + (int64_t(sequence % ne33)*iter_j + jt)*ne11 :
                                  KV_rows_ptr ? KV_rows_ptr + int64_t(sequence)*ne11 : nullptr;

        const float slope = ncols2 == 1 ? get_alibi_slope(max_bias, zt_Q, n_head_log2, m0, m1) : 1.0f;
        const fattn_bias_indexed head_bias = bias_indexed ? bias.for_head(int64_t(sequence)*ne01.z, zt_Q) : bias;

        int eff_start = kb0_start;
        int eff_stop  = kb0_stop;
        if (use_sparse) {
            eff_stop = min(eff_stop, (KV_max[(sequence % ne33)*iter_j + jt] + nbatch_fa - 1) / nbatch_fa);
        } else if (KV_max && !rotate) {
            const int kv_idx = sequence*iter_j + jt;
            eff_stop  = min(eff_stop,  KV_max[kv_idx] / nbatch_fa);
            eff_start = max(eff_start, KV_max[iter_j*ne03 + kv_idx] / nbatch_fa);
        }
        constexpr bool is_fixup = false; // All but (potentially) the last iterations write their data to dst rather than the fixup buffer.
        if (eff_start >= eff_stop) {
            if (kb0_start == 0) {
                flash_attn_kvmin_write_empty<DV, ncols1, ncols2, false, is_fixup>(
                    dstk, dst_meta, sinks_f, ne01, ne02, gqa_ratio, jt, zt_gqa, sinks_stride);
            } else {
                flash_attn_kvmin_write_empty<DV, ncols1, ncols2, true, is_fixup>(
                    dstk, dst_meta, sinks_f, ne01, ne02, gqa_ratio, jt, zt_gqa, sinks_stride);
            }
        } else {
            const int kb0_max = rotate && KV_max ? KV_max[sequence*iter_j + jt] / nbatch_fa : iter_k;
            const int kb0_rot = rotate ? (kbc - kbc_tile) % iter_k : eff_start;
            if (kb0_start == 0) {
                constexpr bool needs_fixup = false; // CUDA block is working on an entire tile.
                flash_attn_ext_f16_process_tile<DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, use_sparse, needs_fixup, is_fixup, bias_indexed, T_K, T_V, rdna_mode>
                    (Q_f2, K_h2, V_h2, mask_h, indices, sinks_f, dstk, dst_meta, scale, slope, logit_softcap,
                     ne01, ne02, gqa_ratio, ne11, s01, s02, s11, stride_V, s31, jt, zt_gqa, kb0_rot, kb0_rot + eff_stop - eff_start, kb0_max, head_bias, sinks_stride);
            } else {
                constexpr bool needs_fixup = true; // CUDA block is missing the beginning of a tile.
                flash_attn_ext_f16_process_tile<DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, use_sparse, needs_fixup, is_fixup, bias_indexed, T_K, T_V, rdna_mode>
                    (Q_f2, K_h2, V_h2, mask_h, indices, sinks_f, dstk, dst_meta, scale, slope, logit_softcap,
                     ne01, ne02, gqa_ratio, ne11, s01, s02, s11, stride_V, s31, jt, zt_gqa, kb0_rot, kb0_rot + eff_stop - eff_start, kb0_max, head_bias, sinks_stride);
            }
        }

        kbc += iter_k;
        kbc -= kbc % iter_k;
        kbc_tile = kbc0;

        kb0_start = 0;
        kb0_stop  = min(iter_k, kbc_stop - kbc);
    }

    if (kbc >= kbc_stop) {
        return;
    }

    // z_KV == K/V head index, zt_gqa = Q head start index per K/V head, jt = token position start index.
    const int sequence =  kbc /(iter_k*iter_j*iter_z_gqa*ne12);
    const int z_KV     = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence)/(iter_k*iter_j*iter_z_gqa);
    const int zt_gqa   = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence - iter_k*iter_j*iter_z_gqa * z_KV)/(iter_k*iter_j);
    const int jt       = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence - iter_k*iter_j*iter_z_gqa * z_KV - iter_k*iter_j * zt_gqa) / iter_k;

    const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.

    const float2 * Q_f2   = Q + s03*sequence + s02*zt_Q;
    const T_K    * K_h2   = K + s13*sequence + s12*z_KV;
    const half   * mask_h = ncols2 == 1 && !mask ? nullptr :
        mask + s33*(sequence % ne33) + s32*(zt_Q % ne32);
    float2       * dstk   = ((float2 *) dst) + (sequence*ne01.z*ne02 + zt_Q) * (DV/2);

    const T_V   * V_h2 = V_is_K_view ? (const T_V *) K_h2 : V + s23*sequence + s22*z_KV;
    const float * sinks_f = sinks ? sinks + int64_t(sequence)*ne01.z*sinks_stride + zt_Q : nullptr;
    const int32_t * indices = use_sparse ? sparse_indices + (int64_t(sequence % ne33)*iter_j + jt)*ne11 :
                              KV_rows_ptr ? KV_rows_ptr + int64_t(sequence)*ne11 : nullptr;

    const float slope = ncols2 == 1 ? get_alibi_slope(max_bias, zt_Q, n_head_log2, m0, m1) : 1.0f;
    const fattn_bias_indexed head_bias = bias_indexed ? bias.for_head(int64_t(sequence)*ne01.z, zt_Q) : bias;

    int eff_start = kb0_start;
    int eff_stop  = kb0_stop;
    if (use_sparse) {
        eff_stop = min(eff_stop, (KV_max[(sequence % ne33)*iter_j + jt] + nbatch_fa - 1) / nbatch_fa);
    } else if (KV_max && !rotate) {
        const int kv_idx = sequence*iter_j + jt;
        eff_stop  = min(eff_stop,  KV_max[kv_idx] / nbatch_fa);
        eff_start = max(eff_start, KV_max[iter_j*ne03 + kv_idx] / nbatch_fa);
    }
    constexpr bool is_fixup = true; // Last index writes its data to fixup buffer to avoid data races with other blocks.
    constexpr bool needs_fixup = false;
    if (eff_start >= eff_stop) {
        flash_attn_kvmin_write_empty<DV, ncols1, ncols2, needs_fixup, is_fixup>(
            dstk, dst_meta, sinks_f, ne01, ne02, gqa_ratio, jt, zt_gqa, sinks_stride);
        return;
    }
    const int kb0_max = rotate && KV_max ? KV_max[sequence*iter_j + jt] / nbatch_fa : iter_k;
    const int kb0_rot = rotate ? (kbc - kbc_tile) % iter_k : eff_start;

    flash_attn_ext_f16_process_tile<DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, use_sparse, needs_fixup, is_fixup, bias_indexed, T_K, T_V, rdna_mode>
        (Q_f2, K_h2, V_h2, mask_h, indices, sinks_f, dstk, dst_meta, scale, slope, logit_softcap,
         ne01, ne02, gqa_ratio, ne11, s01, s02, s11, stride_V, s31, jt, zt_gqa, kb0_rot, kb0_rot + eff_stop - eff_start, kb0_max, head_bias, sinks_stride);
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, sinks_ptr, KV_max_ptr, KV_rows_ptr, dst_ptr, dst_meta_ptr, scale,
        max_bias, m0, m1, n_head_log2, logit_softcap,
        ne00, ne01, ne02, ne03,
              s01,  s02,  s03,
        ne10, ne11, ne12, ne13,
              s11,  s12,  s13,
              s21,  s22,  s23,
              ne31, ne32, ne33,
              s31,  s32,  s33, bias, sinks_stride);
    NO_DEVICE_CODE;
#endif // defined(FLASH_ATTN_AVAILABLE) && (defined(VOLTA_MMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE))
}


template <int DKQ, int DV, int ncols1, int ncols2, int rdna_mode>
static void ggml_cuda_flash_attn_ext_mma_f16_kvmin_mode_case(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    using T_K = decltype(ggml_cuda_fattn_kv_dtype<GGML_TYPE_F16>());
    using T_V = decltype(ggml_cuda_fattn_kv_dtype<GGML_TYPE_F16>());

    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;

    constexpr int ncols = ncols1 * ncols2;

    const fattn_mma_config cfg_mode = ggml_cuda_fattn_mma_get_config_host(DKQ, DV, ncols, cc, rdna_mode);
    const int  nthreads       = cfg_mode.nthreads;
    const int  nbatch_fa      = cfg_mode.nbatch_fa;
    const int  nbatch_K2      = cfg_mode.nbatch_K2;
    const int  nbatch_V2      = cfg_mode.nbatch_V2;
    const int  nbatch_combine = cfg_mode.nbatch_combine;
    const bool Q_in_reg       = cfg_mode.Q_in_reg;
    const int  nstages        = cp_async_available(cc) && ncols2 >= 2 ? cfg_mode.nstages_target : 0;

    const int cols_per_warp  = std::min(ncols, get_cols_per_warp(cc));
    const int warp_size_host = ggml_cuda_info().devices[ctx.device].warp_size;
    const int nwarps         = nthreads / warp_size_host;

    constexpr int DKQp = GGML_PAD(DKQ, 16);
    const bool swz = ggml_cuda_fattn_mma_get_swizzled(DKQ, DV, ncols, cc);
    const int stride_tile_K = swz ? nbatch_K2 : nbatch_K2 + 4;
    const int stride_tile_V = swz ? nbatch_V2 : nbatch_V2 + 4;
    const size_t nbytes_shared_KV_1stage = nbatch_fa * std::max(stride_tile_K, stride_tile_V) * sizeof(half2);
    const size_t nbytes_shared_KV_2stage = nbatch_fa * (stride_tile_K + stride_tile_V) * sizeof(half2);
    const size_t nbytes_shared_Q         = ncols * (DKQp/2 + 4) * sizeof(half2);
    const size_t nbytes_shared_mask      = ncols1 * (nbatch_fa/2 + 4) * sizeof(half2);
    const size_t nbytes_shared_combine   = nwarps*cols_per_warp * (nbatch_combine + 4) * sizeof(half2);
    const size_t nbytes_shared_KV        = nstages <= 1 ? nbytes_shared_KV_1stage : nbytes_shared_KV_2stage;
    const size_t nbytes_shared_total     = std::max(nbytes_shared_combine, Q_in_reg ?
        std::max(nbytes_shared_Q,  nbytes_shared_KV + nbytes_shared_mask) :
                 nbytes_shared_Q + nbytes_shared_KV + nbytes_shared_mask);

#if defined(GGML_USE_HIP)
    using fattn_kernel_ptr_t = const void*;
#else
    using fattn_kernel_ptr_t = fattn_kernel_t;
#endif
    fattn_kernel_t fattn_kernel = flash_attn_ext_f16_kvmin<DKQ, DV, ncols1, ncols2, false, false, false, GGML_TYPE_F16, GGML_TYPE_F16, true, rdna_mode>;
    static bool shared_memory_limit_raised[GGML_CUDA_MAX_DEVICES] = {false};
    if (!shared_memory_limit_raised[id]) {
        CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<fattn_kernel_ptr_t>(fattn_kernel), cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes_shared_total));
        shared_memory_limit_raised[id] = true;
    }

    const bool async_kv_preload = nstages == 2;
    launch_fattn<DV, ncols1, ncols2, T_K, T_V, true>
        (ctx, dst, fattn_kernel, nwarps, nbytes_shared_total, nbatch_fa, true, true, true, false, warp_size_host, async_kv_preload);
}

template <int DKQ, int DV, int ncols1, int ncols2>
void ggml_cuda_flash_attn_ext_mma_f16_kvmin_case(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if constexpr (DKQ == 128 && DV == 128 && ncols1 == 16 && ncols2 == 4) {
        static const int t218_fa_spill = []() {
            const char * v = std::getenv("PAOAI_T218_FA_SPILL_FIX");
            return v == nullptr || std::atoi(v) != 0 ? 1 : 0;
        }();
        if (t218_fa_spill == 1) {
            ggml_cuda_flash_attn_ext_mma_f16_kvmin_mode_case<DKQ, DV, ncols1, ncols2, 1>(ctx, dst);
            return;
        }
    }
    ggml_cuda_flash_attn_ext_mma_f16_kvmin_mode_case<DKQ, DV, ncols1, ncols2, 0>(ctx, dst);
}

#define DECL_KVMIN(ncols1, ncols2)     template void ggml_cuda_flash_attn_ext_mma_f16_kvmin_case<128, 128, ncols1, ncols2>(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

DECL_KVMIN(64, 1) DECL_KVMIN(32, 1) DECL_KVMIN(16, 1) DECL_KVMIN(8, 1)
DECL_KVMIN(32, 2) DECL_KVMIN(16, 2) DECL_KVMIN( 8, 2) DECL_KVMIN(4, 2)
DECL_KVMIN(16, 4) DECL_KVMIN( 8, 4) DECL_KVMIN( 4, 4) DECL_KVMIN(2, 4)
DECL_KVMIN( 8, 8) DECL_KVMIN( 4, 8) DECL_KVMIN( 2, 8) DECL_KVMIN(1, 8)
DECL_KVMIN( 4,16) DECL_KVMIN( 2,16) DECL_KVMIN( 1,16)
DECL_KVMIN( 2,32) DECL_KVMIN( 1,32)
