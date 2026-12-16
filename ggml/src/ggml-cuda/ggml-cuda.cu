// Modified by PaoAI (Mini-spec FK, roadmap § 6l-E.19.41): under GGML_CUDA_PAO_FK=1 the 32-wide turn writes its 4-bit words, type 120 has its own product, and two merges (GGML_CUDA_PAO_FK_MERGE) run first in ggml_cuda_try_fuse (paoai-fk.cu). PaoAI engine (MIT).
// Modified by PaoAI (Mini-spec MG, roadmap § 6l-E.19.39): the same-words merges M1 (GGML_CUDA_PAO_ADDNORM16), M2 (GGML_CUDA_PAO_ATTNOUT16) and M3
// (GGML_CUDA_PAO_QPATH), each off unless its setting is set; matchers in ggml_cuda_try_fuse. PaoAI engine (MIT).
// Modified by PaoAI (Mini-spec JY, roadmap § 6l-E.19.23): the SwiGLU and the silu gated norm read next by F1 write F1's f16 input themselves
// (GGML_CUDA_ROCMFP4_IN16; GGML_CUDA_NORM_GATED_SILU), their F32 output skipped when every reader takes that copy. PaoAI engine (MIT).
// Modified by PaoAI (Mini-spec JK, roadmap § 6l-E.19.9): GGML_CUDA_F16_SUM32=1 (read once; off by default) makes the 16-bit
// library product ask for 32-bit sums, keeping its 16-bit inputs and result.
// Modified by PaoAI (Mini-spec FU, roadmap § 6l-E.19.6): ggml_cuda_mul_mat sends a ROCmFP4 matrix to the fused f16 kernel when
// ggml_cuda_mmb_rf4_supported says so (the context's flag; off by default), right before the BF16 fused check.
// Modified by PaoAI (Mini-spec SQ, roadmap § 6l-R.22): PAOAI_KV_SEQ_RM_INDEX=1 finds seq_rm's cells through the sequence's
// position index; PAOAI_KV_ZERO_ONE_WAIT=1 waits once per batch of row wipes; PAOAI_KV_SEQ_RM_VERIFY=1 checks both. All unset =
// the old lines. PaoAI engine (MIT).
// Modified by PaoAI (Mini-spec L4, roadmap § 6l-R.25): with PAOAI_L4_Q=1 / PAOAI_L4_C=1 the node walk records where each job starts
// (L4-Q's write check), ggml_cuda_try_fuse runs each run of conv-state saves as one copy job (paoai_l4_copy_try), and the
// evaluation and compute hooks of paoai-l4.cu run; s_precomputed moves to file scope. Both unset = the old lines. PaoAI engine (MIT).
// Modified by PaoAI (Mini-spec B, roadmap § 6l-R.27): PAOAI_B_Z=1 sets each device's integrated flag from the hardware
// (prop.integrated) instead of false, so the GPU may read the pinned host buffer in place. Unset = the old line. PaoAI engine
// branch (fn/v2-r71-b) (MIT).
// Modified by PaoAI (Mini-spec KW part 2, roadmap § 6l-R.29, W-A): the registry hands out "paoai_device_sync" (wait for every job on
// one device, then tell the race checker); llama calls it before a cache wipe only with PAOAI_KW_WIPE_WAIT=1. PaoAI engine
// branch (fn/v2-r71-kwf) (MIT).
// Modified by PaoAI (Mini-spec LCF, roadmap § 6l-R.32, F1): PAOAI_IDX_SUM_WRITE=1 (read once; unset or 0 = the old line) lets the
// indexer head-sum match also take 1 to 4 tokens of one stream (the writing steps), so they run the one head-sum kernel instead of
// the 12 small jobs; the kernel is unchanged. PaoAI engine (MIT).
// Modified by PaoAI (Mini-spec WR, roadmap § 6l-R.33): with PAOAI_WR_VERIFY=1|2 each synchronize and each backend free print the
// verify counts (ggml_cuda_paoai_wr_report, mmvq.cu; a no-op when unset). PaoAI engine (MIT).
#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diagmask.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/moe-weighted-reduction.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/snake.cuh"
#include "ggml-cuda/softcap.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/topk-moe.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include <unordered_map>
#include "ggml-cuda/hyperconn.cuh"
#include "ggml-cuda/norm-gated.cuh"
#include "ggml-cuda/idx-relu-sum.cuh"
#include "ggml-cuda/ple-conv.cuh"
#include "ggml-cuda/qsa-prefill.cuh"
#include "ggml-cuda/gdn-conv.cuh"
#include "ggml-cuda/paoai-sketch-head.cuh"
#include "ggml-cuda/mmb.cuh"
#include "ggml-cuda/paoai-npu-hook.cuh" // PaoAI (E2 part D)
#include "ggml-cuda/paoai-mg.cuh"   // PaoAI (Mini-spec MG)
#include "ggml-cuda/paoai-p2.h"     // PaoAI (S14 Phase 2 default-off flags)
#include "ggml-cuda/expand.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml-cuda/paoai-fk.cuh"   // PaoAI (Mini-spec FK)
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
void ggml_cuda_set_device(int device) {
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (physical_device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(char devName[]) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    int archMajor = 0x0;
    int archMinor = 0x0;
    int archNum = GGML_CUDA_CC_OFFSET_AMD;
    int archLen = strlen(devName);
    char archName[archLen + 1];

    // strip leading 'gfx' while copying into our buffer
    if (archLen > 3) {
        strcpy(archName, &devName[3]);
        archLen -= 3;
    }

    // trim trailing :xnack- or :sramecc- statuses
    archLen = strcspn(archName, ":");
    archName[archLen] = '\0';

    // tease out the version information
    if (archLen > 8) {
        // versions labeled generic use '-' as delimiter
        // strip the trailing "-generic" then iterate through what remains
        if ((strstr(archName, "-generic"))) {
            archName[archLen - 8] = '\0';
            char * pch;
            if ((pch = strtok(archName, "-"))) {
                archMajor = (int)strtoul(pch, 0, 16);
                if ((pch = strtok(NULL, "-"))) {
                    archMinor = 0x10 * (int)strtoul(pch, 0, 16);
                }
            }
        }
    } else if (archLen >= 3) {
        // last two digits should be the minor * 0x10 + stepping
        archMinor = (int)strtoul(&archName[archLen - 2], 0, 16);
        archName[archLen - 2] = '\0';

        // only the major version remains
        archMajor = (int)strtoul(archName, 0, 16);
    }
    archNum += archMajor * 0x100;
    archNum += archMinor;

    return archNum;
}
#endif // defined(GGML_USE_HIP)

// PaoAI (Mini-spec B, § 6l-R.27): the B-Z switch, read once in this library; any value but "1" is off
static bool paoai_b_z_on() {
    static const bool on = []() {
        const char * env = getenv("PAOAI_B_Z");
        return env != nullptr && strcmp(env, "1") == 0;
    }();
    return on;
}

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
    total_vram = 0;

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
        // PaoAI (Mini-spec B, § 6l-R.27): PAOAI_B_Z=1 takes the flag from the hardware, so the GPU reads the pinned host inputs in place
        info.devices[id].integrated = paoai_b_z_on() ? (bool) prop.integrated : false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

#ifndef GGML_USE_MUSA
        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;
#else
        info.devices[id].supports_cooperative_launch = false;
#endif // !(GGML_USE_MUSA)

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        // FIXME: Ensure compatibility with varying warp sizes across different MUSA archs.
        info.devices[id].warp_size = 32;
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
        GGML_LOG_INFO(
            "Consider compiling with CMAKE_CUDA_ARCHITECTURES=61-virtual;80-virtual and DGGML_CUDA_FORCE_MMQ to force the use of the Pascal code for Turing.\n");
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (getenv("GGML_CUDA_P2P") != nullptr) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                }
            }
        }
    }

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

// buffer pool for cuda (legacy)
struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;

    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    explicit ggml_cuda_pool_leg(int device) :
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        cudaError_t err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            const size_t cached_bytes = pool_size;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            }
        }
        CUDA_CHECK(err);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, CUDA_POOL_VMM_MAX_SIZE));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            GGML_ASSERT(pool_size + reserve_size <= CUDA_POOL_VMM_MAX_SIZE);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            CU_CHECK(cuMemCreate(&handle, reserve_size, &prop, 0));

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CU_CHECK(cuMemAddressReserve(&pool_addr, CUDA_POOL_VMM_MAX_SIZE, 0, 0, 0));
            }

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
            bool use_peer_access = getenv("GGML_CUDA_P2P") != nullptr;
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {
                        int can_access_peer = 0;
                        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
                        if (!can_access_peer) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, &access, 1));
            }

            // add to the pool
            pool_size += reserve_size;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(int                  device,
                                                                               [[maybe_unused]] int stream_no) {
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(device));
}

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });
    pao_npu_end(this);   // PaoAI (E2 part D): the NPU end line, before any stream is synced or destroyed

    if (mmb) {
        // Queued work and captured graphs can still reference the MMB buffers.
        for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
            for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
                if (streams[i][j]) {
                    ggml_cuda_set_device(i);
                    CUDA_CHECK(cudaStreamSynchronize(streams[i][j]));
                }
            }
        }
        ggml_cuda_set_device(device);
#ifdef USE_CUDA_GRAPH
        cuda_graphs.clear();
#endif
        ggml_cuda_mmb_release_all(*this);
    }
    if (pfk) {   // PaoAI (Mini-spec FK, FK commit 4): the words cache goes back to its pools whether or not MMB ran, before the pools'
                 // own end (they stop on pool_size != 0: test-backend-ops aborted at exit, 11-02)
        for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
            for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
                if (streams[i][j]) {
                    ggml_cuda_set_device(i);
                    CUDA_CHECK(cudaStreamSynchronize(streams[i][j]));
                }
            }
        }
        ggml_cuda_set_device(device);
        ggml_cuda_pao_fk_release(*this);
    }

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
            if (cublas_handles[i][j] != nullptr) {
                CUBLAS_CHECK(cublasDestroy(cublas_handles[i][j]));
            }
            if (cublas_workspaces[i][j] != nullptr) {
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
            }
        }
    }
}


// cuda buffer

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    std::string name;

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
        CUDA_CHECK(cudaFree(dev_ptr));
    }
};

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            // not cudaMemset: on HIP a synchronous memset invalidates a graph capture running on any other thread
            CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + original_size, 0, padded_size - original_size, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
    }
    return GGML_STATUS_SUCCESS;
}

// PaoAI (Mini-spec SQ, roadmap § 6l-R.22): paoai_memset_defer(true) ... paoai_memset_defer(false) brackets a batch of buffer memsets on
// the calling thread. Inside, ggml_backend_cuda_buffer_memset_tensor queues its fill and skips its wait; the call that brings the depth
// back to 0 waits once per device that got a fill. Other threads and every memset outside a bracket are unchanged. Returns the depth
// after the call. Handed out by the registry under "paoai_memset_defer" (llama_kv_cache's zero_idxs uses it).
static thread_local int      paoai_defer_depth   = 0;
static thread_local uint32_t paoai_defer_devices = 0;

static int paoai_memset_defer(bool on) {
    if (on) {
        return ++paoai_defer_depth;
    }

    GGML_ASSERT(paoai_defer_depth > 0);

    if (--paoai_defer_depth == 0 && paoai_defer_devices != 0) {
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            if (paoai_defer_devices & (1u << d)) {
                ggml_cuda_set_device(d);
                CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            }
        }

        paoai_defer_devices = 0;
    }

    return paoai_defer_depth;
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));

    if (paoai_defer_depth > 0) {    // PaoAI (Mini-spec SQ): inside a bracket the wait comes once, at its end
        paoai_defer_devices |= 1u << ctx->device;
        return;
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    // [TAG_ALLOC_SIZE_EXPAND]
    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .get_alignment    = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size   = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .is_host          = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
    }
};

#ifdef GGML_USE_NCCL
// AllReduce via NCCL. Reduces as FP32 for small tensors and BF16 for large
// tensors (bandwidth-bound), then converts back to FP32.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    const size_t n_backends = comm_ctx->backends.size();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For small tensors, simply reduce them as FP32.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    if ((n_backends <= 2 && ne < 32768) || (n_backends == 3 && ne < 131072) || (n_backends >= 4 && ne < 262144)) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, ncclFloat, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For large tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends == 2);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
        GGML_ASSERT((ggml_nbytes(tensors[i]) & 0xF) == 0);
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    return ret;
}

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (getenv("GGML_CUDA_NO_PINNED") != nullptr) {
        return nullptr;
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name         = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer     = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size   = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .is_host          = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

/// kernels

typedef void (*ggml_cuda_op_mul_mat_t)(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

template<ggml_type compute_type>
static void ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    GGML_ASSERT(ggml_is_contiguous(dst));

    // Byte offsets and tensor dimensions are currently used in an inconsistent way for dst.
    // As long as dst is contiguous this does not matter though.

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ne_dst = ggml_nelements(dst);
    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    float * dst_ddf = (float *) dst->data;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        src0_alloc.alloc(ggml_nelements(src0));

        if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_alloc.get();
    }

    if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        src1_alloc.alloc(ggml_nelements(src1));

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_alloc.get();
    }

    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_ptr;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    bool prefer_f32_output = false;
    if (compute_type == GGML_TYPE_F16) {
        prefer_f32_output = cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    } else if (compute_type == GGML_TYPE_BF16) {
        prefer_f32_output = !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_CDNA(cc);
    }

    if (prefer_f32_output) {
        dst_ptr = (char *) dst_ddf;
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    } else {
        if constexpr (compute_type == GGML_TYPE_F32) {
            dst_ptr = (char *) dst_ddf;  // Direct F32 output
        } else {
            dst_ptr = (char *) dst_temp.alloc(ne_dst);
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    }

    // PaoAI (Mini-spec JK, roadmap § 6l-E.19.9): with GGML_CUDA_F16_SUM32=1 the 16-bit product keeps its 16-bit inputs and result and
    // asks the library for 32-bit sums (rocBLAS's kind HHS_BH on gfx1151, with the matrix instruction); 32-bit sums take 32-bit
    // multiply and add factors. Read once; unset or any value but "1" = the calls below unchanged; a 32-bit result is left alone
    if constexpr (compute_type == GGML_TYPE_F16) {
        static const bool f16_sum32 = [] { const char * e = getenv("GGML_CUDA_F16_SUM32"); return e != nullptr && strcmp(e, "1") == 0; }();
        if (f16_sum32 && !prefer_f32_output) {
            cu_compute_type = CUBLAS_COMPUTE_32F;
            alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
            beta  = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
        }
    }

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ne0));
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ne0,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ne0, ne1*ne0, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

        const size_t src_type_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        const dim3 block_dims(threads_x, threads_y);

        const dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_ptr,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                s02*src_type_size, s03*src_type_size,
                s12*src_type_size, s13*src_type_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ne0,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Convert output back to F32 if needed
    if (cu_data_type != CUDA_R_32F) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda(dst_temp.get(), dst_ddf, ne_dst, main_stream);
    }
}

static void ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type)) {
        compute_type = fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
        if (GGML_CUDA_CC_IS_AMD(cc) && src1->ne[1] > 32) {
            compute_type = GGML_TYPE_F32;
        }
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && src1->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128)) {
            compute_type = GGML_TYPE_F32;
        }
    }
    if (dst->op_params[0] == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr,
                                          const ggml_tensor * ffn_up_scale = nullptr,
                                          const ggml_tensor * ffn_gate_scale = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;
    const bool has_scale = ffn_up_scale != nullptr || ffn_gate_scale != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }
    if (has_scale && (!ffn_up_scale || !ffn_gate_scale)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_bias_src   = has_scale ? ffn_up_scale   : ffn_up;
    const ggml_tensor * ffn_gate_bias_src = has_scale ? ffn_gate_scale : ffn_gate;
    const ggml_tensor * ffn_up_out        = has_bias ? ffn_up_bias     : ffn_up_bias_src;
    const ggml_tensor * ffn_gate_out      = has_bias ? ffn_gate_bias   : ffn_gate_bias_src;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_scale) {
        if (ffn_up_scale->op != GGML_OP_MUL || ffn_gate_scale->op != GGML_OP_MUL) {
            return false;
        }
        const bool up_has_mm   = ffn_up_scale->src[0] == ffn_up || ffn_up_scale->src[1] == ffn_up;
        const bool gate_has_mm = ffn_gate_scale->src[0] == ffn_gate || ffn_gate_scale->src[1] == ffn_gate;
        if (!up_has_mm || !gate_has_mm) {
            return false;
        }
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up_bias_src || ffn_up_bias->src[1] == ffn_up_bias_src;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate_bias_src || ffn_gate_bias->src[1] == ffn_gate_bias_src;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up_bias_src || ffn_gate_bias->src[0] != ffn_gate_bias_src) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    const int cc      = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, is_mul_mat_id ? src1->ne[2] : src1->ne[1]);

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    bool use_mul_mat_vec_q = ggml_is_quantized(src0->type) && !bad_padding_clear && src1->type == GGML_TYPE_F32 &&
                             dst->type == GGML_TYPE_F32 && src1->ne[1] <= MMVQ_MAX_BATCH_SIZE;

    // fusion is not universally faster on Pascal
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (cc <= GGML_CUDA_CC_PASCAL) {
        return false;
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        if (!ggml_cuda_pao_p18b_moe_grouped_t16_supported(src0, src1, tensor->src[2], tensor, cc)) {
            return false;
        }
    }

    return use_mul_mat_vec_q;
}

static void ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS

    const int32_t hint = ggml_get_op_params_i32(dst, 1);
    // PaoAI (Mini-spec FK, roadmap § 6l-E.19.41): under GGML_CUDA_PAO_FK=1 the 32-wide turn writes its words too, and type 120 has
    // its own product (paoai-fk.cu)
    if (hint == GGML_HINT_SRC0_IS_HADAMARD && src0->ne[0] == 32 && ggml_cuda_pao_fk_turn(ctx, src0, src1, dst)) {
        return;
    }
    if (src0->type == GGML_TYPE_PAO_Q4T || src0->type == GGML_TYPE_PAO_Q4T64) {   // PaoAI (K64): 122 too
        ggml_cuda_pao_fk_mul_mat(ctx, src0, src1, dst);
        return;
    }
    if (hint == GGML_HINT_SRC0_IS_HADAMARD && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return;
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    if (bad_padding_clear || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        return;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    const int64_t mmvf_ncols = hint == GGML_HINT_EXACT_BATCH && src0->type == GGML_TYPE_BF16 ? 1 : ne11;
    if (ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, mmvf_ncols)) {
        // The custom F16 vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    // A transposed vector can still use MMVQ (i.e. ne01 == 1)
    if (ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1->type, cc, src1->ne, src1->nb, /*ne11 =*/ 1)) {
        ggml_tensor dst_vec = *dst;
        dst_vec.ne[0] = ne11;
        dst_vec.ne[1] = 1;
        dst_vec.nb[1] = dst_vec.nb[0]*ne11;
        dst_vec.nb[2] = dst_vec.nb[1];
        dst_vec.nb[3] = dst_vec.nb[1];
        ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
        return;
    }
    if (ggml_cuda_pao_p9_mmvf_f32_t16_try(ctx, src0, src1, dst)) {
        return;
    }
    if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (ggml_cuda_mmb_rf4_skinny_active(ne11) && ggml_cuda_mmb_rf4_supported(ctx, src0, src1, dst)) {
        ggml_cuda_mul_mat_mmb_rf4(ctx, src0, src1, dst);
        return;
    }
    const bool p18b_q8_lmhead_mmq = ((paoai_35b_p18b_tg4_mask() & 16) != 0) &&
        GGML_CUDA_CC_IS_RDNA3(cc) && src0->type == GGML_TYPE_Q8_0 &&
        src0->ne[1] >= 65536 && ne11 >= 7 && ne11 <= MMVQ_MAX_BATCH_SIZE;
    if ((!p18b_q8_lmhead_mmq && ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) ||
        ggml_cuda_pao_p9_dense_q8_t16_supported(src0, src1, dst, cc)) {
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (ggml_cuda_mmb_rf4_supported(ctx, src0, src1, dst)) {   // PaoAI (Mini-spec FU): ROCmFP4 through the fused f16 kernel
        ggml_cuda_mul_mat_mmb_rf4(ctx, src0, src1, dst);
        return;
    }
    if (ggml_cuda_mmb_supported_mm(ctx, src0, src1, dst)) {
        ggml_cuda_mul_mat_mmb(ctx, src0, src1, dst);
        return;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return true;
    }

    if (ggml_cuda_pao_p18b_moe_grouped_t16_supported(src0, src1, dst->src[2], dst, cc)) {
        return false;
    }
    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_is_quantized(src0->type)) {
            if (dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc)) {
                return false;
            }
        } else if (GGML_CUDA_CC_IS_AMD(cc)) {
            return false;
        }
    }

    if (ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2])) {
        return false;
    }

    if (ggml_cuda_should_use_mmf(src0->type, cc, WARP_SIZE, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        return false;
    }

    return true;
}

static void ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (ggml_cuda_pao_p18b_moe_grouped_t16_supported(src0, src1, ids, dst, cc)) {
            ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst);
            return;
        }
        if (ne2 <= MMVQ_MAX_BATCH_SIZE) {
            if (ggml_is_quantized(src0->type)) {
                const int mmvq_mmid_max = get_mmvq_mmid_max_batch(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst);
                    return;
                }
            } else {
                if (GGML_CUDA_CC_IS_AMD(cc)) {
                    ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                    return;
                }
            }
        }

        if (ggml_cuda_mmb_supported_mmid(ctx, src0, src1, ids, dst)) {
            ggml_cuda_mul_mat_id_mmb(ctx, src0, src1, ids, dst);
            return;
        }
        if (ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst);
            return;
        }

        if (ggml_cuda_should_use_mmf(src0->type, cc, WARP_SIZE, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return;
        }
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(2*ne_get_rows);
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows);

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), ne2 *n_expert_used* ne0*ts_dst_sorted);

    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int64_t i02 = 0; i02 < ne02; ++i02) { // expert matrices
        for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                assert(expert_to_use >= 0 && expert_to_use < ne02);
                if (expert_to_use == i02) {
                    ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                    ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                    tokens_per_expert[i02]++;
                    break;
                }
            }
        }
    }
    GGML_ASSERT(ids_to_sorted_host.size() == size_t(ne_get_rows));

    ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
        ne10, nb11, nb12, nb13,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
    CUDA_CHECK(cudaGetLastError());

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    // a tensor marked BF16-only was never written as F32: any reader outside the fused paths is a bug, not a fallback
    if (ggml_cuda_mmb_marks_count(ctx) > 0 && dst->op != GGML_OP_MUL_MAT && dst->op != GGML_OP_MUL_MAT_ID && dst->op != GGML_OP_VIEW &&
            dst->op != GGML_OP_RESHAPE && dst->op != GGML_OP_PERMUTE && dst->op != GGML_OP_TRANSPOSE && dst->op != GGML_OP_NONE) {
        for (int s = 0; s < GGML_MAX_SRC && dst->src[s]; ++s) {
            const ggml_tensor * src = dst->src[s];
            if (ggml_cuda_mmb_is_bf16_only(ctx, src) || (src->view_src && ggml_cuda_mmb_is_bf16_only(ctx, src->view_src))) {
                GGML_ABORT("MMB: %s(%s) reads BF16-only tensor %s through the unfused path", ggml_op_name(dst->op), dst->name, src->name);
            }
            if (ggml_cuda_mmb_is_fp16_only(ctx, src) || (src->view_src && ggml_cuda_mmb_is_fp16_only(ctx, src->view_src))) {
                GGML_ABORT("MMB: %s(%s) reads FP16-only tensor %s through the unfused path", ggml_op_name(dst->op), dst->name, src->name);
            }
        }
    }
    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
        case GGML_OP_ADD1: // TODO: more efficient implementation
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
            if (paoai_try_sketch_head_mul_mat(ctx, dst)) {
                break;
            }
            ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
            break;
        case GGML_OP_MUL_MAT_ID:
            ggml_cuda_mul_mat_id(ctx, dst);
            break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_DIAG_MASK_INF:
            ggml_cuda_op_diag_mask_inf(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_cuda_op_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET_RP: // PaoAI QS1
            ggml_cuda_op_gated_delta_net_rp(ctx, dst); // PaoAI QS1
            break; // PaoAI QS1
        case GGML_OP_GATED_DELTA_NET_CM: // PaoAI QS1
            ggml_cuda_op_gated_delta_net_cm(ctx, dst); // PaoAI QS1
            break; // PaoAI QS1
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    ggml_cuda_paoai_wr_report(true, cuda_ctx->streams[cuda_ctx->device][cuda_ctx->curr_stream_no]);   // PaoAI (WR): PAOAI_WR_VERIFY's exit counts (no-op when unset; makes no stream)

    delete cuda_ctx;
    delete backend;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    if (backend_src != backend_dst) {
        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
    ggml_cuda_paoai_wr_report(false, nullptr);   // PaoAI (WR): PAOAI_WR_VERIFY's counts (a no-op when unset)

    GGML_UNUSED(backend);
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {

    bool use_cuda_graph = true;
#ifdef GGML_PAO_NPU
    if (pao_npu_enabled() && pao_npu_pending() != 0) {
        return false;
    }
#endif
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

#ifdef GGML_PAO_NPU
        if (pao_npu_enabled() && pao_npu_unified_mode() && node->op == GGML_OP_MUL_MAT && node->src[0] && node->src[1]) {
            const ggml_type st = node->src[0]->type;
            const int64_t nt = node->src[1]->ne[1] * node->src[1]->ne[2] * node->src[1]->ne[3];
            if ((st == GGML_TYPE_Q4_0_ROCMFP4 || st == GGML_TYPE_Q4_0_ROCMFP4_FAST || st == GGML_TYPE_Q8_0) &&
                nt >= PAO_NPU_UNIFIED_MIN_T && pao_npu_will_take_kind(node->src[0]->name)) {
                use_cuda_graph = false;
            }
        }
#endif

        // PaoAI Phase P21A (BUG-7 + LEAK-1 + BUG-8): skip HIP-graph caching for chunked prefill (T >= 64).
        // Note: Qwen4-35B fuses hidden RMS_NORM into PAO_ADDNORM, so detect prefill via dense MUL_MAT (ne10>=1024, ne11>=64).
        // All decode/verify passes (T <= 16, even -np 2/3 concurrent T <= 63) retain 100% HIP-graph + PM4 fast replay.
        if ((ggml_backend_cuda_context::paoai_35b_p21_harden_mask() & 2) != 0 &&
                node->op == GGML_OP_MUL_MAT && node->src[0] && node->src[1] &&
                node->src[1]->ne[0] >= 1024 && node->src[1]->ne[1] >= 64 && node->src[1]->ne[2] == 1) {
            use_cuda_graph = false;
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                // the mul_mat_id fallback path synchronizes the stream, so we cannot use CUDA graphs
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
#ifndef NDEBUG
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
#endif
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

// PaoAI 6l-R switches (roadmap Mini-spec 6l-R § 6l-R.3). Each is read once; all off = the code path before 6l-R.
static bool ggml_hip_graph_switch(const char * name) {
    const char * v = getenv(name);
    return v != nullptr && atoi(v) != 0;
}
static const bool ggml_hip_graph_stats_on         = ggml_hip_graph_switch("GGML_HIP_GRAPH_STATS");
static const bool ggml_hip_graph_shape_key_on     = ggml_hip_graph_switch("GGML_HIP_GRAPH_SHAPE_KEY");
static const bool ggml_hip_graph_reinstantiate_on = ggml_hip_graph_switch("GGML_HIP_GRAPH_REINSTANTIATE");

struct ggml_hip_graph_stats_t {
    std::atomic<int64_t> launches{0}, captures{0}, instantiates{0}, updates{0}, update_fails{0}, reinstantiates{0};
    std::atomic<int64_t> resets{0}, direct{0}, us_capture{0}, us_instantiate{0}, us_update{0};
};
static ggml_hip_graph_stats_t ggml_hip_graph_stats;
static int64_t ggml_hip_graph_capture_t0 = 0;

static void ggml_hip_graph_stats_launch(size_t slots) {
    static const int64_t every = [] {
        const char * v = getenv("GGML_HIP_GRAPH_STATS_EVERY");
        const int64_t n = v != nullptr ? atoll(v) : 0;
        return n > 0 ? n : (int64_t) 500;
    }();
    ggml_hip_graph_stats_t & st = ggml_hip_graph_stats;
    const int64_t n = ++st.launches;
    if (n % every == 0) {
        fprintf(stderr, "ggml_hip_graph_stats: launches=%lld captures=%lld instantiates=%lld updates=%lld update_fails=%lld "
                "reinstantiates=%lld resets=%lld direct=%lld us_capture=%lld us_instantiate=%lld us_update=%lld slots=%zu "
                "shape_key=%d reinstantiate=%d\n",
                (long long) n, (long long) st.captures.load(), (long long) st.instantiates.load(), (long long) st.updates.load(),
                (long long) st.update_fails.load(), (long long) st.reinstantiates.load(), (long long) st.resets.load(),
                (long long) st.direct.load(), (long long) st.us_capture.load(), (long long) st.us_instantiate.load(),
                (long long) st.us_update.load(), slots, (int) ggml_hip_graph_shape_key_on, (int) ggml_hip_graph_reinstantiate_on);
        fflush(stderr);
    }
}

static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    if (!ggml_hip_graph_shape_key_on) {
        return cgraph->nodes[0];
    }
    // first node alone puts every check width into one slot (each width throws the other's recorded graph out);
    // add the node count and every node's op, type and shape so each width keeps its own slot
    uint64_t h = 1469598103934665603ull;
    h = (h ^ (uint64_t) (uintptr_t) cgraph->nodes[0]) * 1099511628211ull;
    h = (h ^ (uint64_t) cgraph->n_nodes) * 1099511628211ull;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * t = cgraph->nodes[i];
        h = (h ^ (uint64_t) t->op) * 1099511628211ull;
        h = (h ^ (uint64_t) t->type) * 1099511628211ull;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            h = (h ^ (uint64_t) t->ne[d]) * 1099511628211ull;
        }
    }
    return (const void *) (uintptr_t) h;
}

static ggml_cuda_graph::node_properties ggml_cuda_graph_node_props(const ggml_tensor * node) {
    ggml_cuda_graph::node_properties prop = {};
    memcpy(&prop.node, node, sizeof(ggml_tensor));

    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        if (node->src[j]) {
            prop.node_src_data_ptrs[j] = node->src[j]->data;
            memcpy(prop.node_src_ne[j], node->src[j]->ne, sizeof(prop.node_src_ne[j]));
            memcpy(prop.node_src_nb[j], node->src[j]->nb, sizeof(prop.node_src_nb[j]));
        }
    }

    return prop;
}

static bool ggml_cuda_graph_verify_uid() {
#ifndef NDEBUG
    return true;
#else
    static const bool verify = getenv("GGML_CUDA_GRAPH_VERIFY_UID") != nullptr;
    return verify;
#endif
}

// see docs/development/backend-scheduler.md
static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    bool res = false;

    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (cgraph->uid != 0 &&
        cgraph->uid == graph->uid) {
        GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        if (ggml_cuda_graph_verify_uid()) {
            for (int i = 0; i < cgraph->n_nodes; i++) {
                const ggml_cuda_graph::node_properties prop = ggml_cuda_graph_node_props(cgraph->nodes[i]);
                if (memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
                    GGML_LOG_ERROR("%s: node %d (%s) changed while cgraph->uid stayed %llu\n",
                            __func__, i, cgraph->nodes[i]->name, (unsigned long long) cgraph->uid);
                    GGML_ABORT("CUDA graph uid reused after node properties changed - see [TAG_CUDA_GRAPH_UID]");
                }
            }
        }
        return false;
    }

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_cuda_graph::node_properties prop = ggml_cuda_graph_node_props(cgraph->nodes[i]);

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

static void ggml_cuda_graph_update_executable(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    const int64_t t_update0 = ggml_hip_graph_stats_on ? ggml_time_us() : 0;

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
#endif

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
        graph->instance = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
        if (ggml_hip_graph_stats_on) {
            ggml_hip_graph_stats.update_fails++;
        }
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
    if (ggml_hip_graph_stats_on) {
        ggml_hip_graph_stats.updates++;
        ggml_hip_graph_stats.us_update += ggml_time_us() - t_update0;
    }
}
#endif // USE_CUDA_GRAPH

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    // the fused kernel handles the norm/neox rope modes only
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
        return false;
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// QS1 (spec QS-S3 E5): match ggml_gated_delta_net_rp with the two next real nodes: a cpy of the committed state (src[0] a // PaoAI QS1
// view of rp at offset A*4 with D floats; dst a contiguous f32 [D]) and a set_rows of the new bank row (src[0] a view of // PaoAI QS1
// rp at offset (A+D)*4 with [W, 1]; src[1] = idx i64 [1]; src[2] = the bank, f32 [W, 2]). Returns the nodes after rp to // PaoAI QS1
// skip (up to the second of the two), or 0 when the group is not fused. The fused op writes the committed state and row // PaoAI QS1
// 1 - ctrl[1] of the bank itself, so the tails of rp are never written when fused. // PaoAI QS1
static int64_t g_qs1_fuse_count    = 0; // PaoAI QS1
static int64_t g_qs1_capture_count = 0; // PaoAI QS1
 // PaoAI QS1
static int ggml_cuda_try_qs1_rp_fusion(const ggml_cgraph * cgraph, int node_idx, ggml_cuda_qs1_rp_fused & fused) { // PaoAI QS1
    const ggml_tensor * rp = cgraph->nodes[node_idx]; // PaoAI QS1
    if (rp->op != GGML_OP_GATED_DELTA_NET_RP || rp->type != GGML_TYPE_F32 || (rp->flags & GGML_TENSOR_FLAG_OUTPUT)) { // PaoAI QS1
        return 0; // PaoAI QS1
    } // PaoAI QS1
 // PaoAI QS1
    const int64_t S_v = rp->src[2]->ne[0]; // PaoAI QS1
    const int64_t H   = rp->src[2]->ne[1]; // PaoAI QS1
    const int64_t n   = rp->src[2]->ne[2]; // PaoAI QS1
    const int64_t S_k = rp->src[1]->ne[0]; // PaoAI QS1
    const int64_t H_k = rp->src[1]->ne[1]; // PaoAI QS1
    const int64_t P   = ggml_get_op_params_i32(rp, 0); // PaoAI QS1
    const int64_t w   = S_k * H_k + S_v * H + 2 * H; // PaoAI QS1
    const int64_t A   = S_v * H * n; // PaoAI QS1
    const int64_t D   = S_v * S_v * H; // PaoAI QS1
    const int64_t W   = P * w; // PaoAI QS1
    const size_t  fsz = sizeof(float); // PaoAI QS1
    if (ggml_nelements(rp) != A + D + W) { // PaoAI QS1
        return 0; // PaoAI QS1
    } // PaoAI QS1
 // PaoAI QS1
    // the next two real nodes (views skipped): one cpy and one set_rows, in either order // PaoAI QS1
    const ggml_tensor * next[2] = { nullptr, nullptr }; // PaoAI QS1
    int n_next = 0; // PaoAI QS1
    int skip   = 0; // PaoAI QS1
    for (int j = node_idx + 1; j < cgraph->n_nodes && n_next < 2; ++j) { // PaoAI QS1
        const ggml_tensor * nj = cgraph->nodes[j]; // PaoAI QS1
        if (ggml_cuda_is_view_or_noop(nj)) { // PaoAI QS1
            continue; // PaoAI QS1
        } // PaoAI QS1
        if ((nj->op != GGML_OP_CPY && nj->op != GGML_OP_SET_ROWS) || (nj->flags & GGML_TENSOR_FLAG_OUTPUT)) { // PaoAI QS1
            return 0; // PaoAI QS1
        } // PaoAI QS1
        next[n_next++] = nj; // PaoAI QS1
        skip = j - node_idx; // PaoAI QS1
    } // PaoAI QS1
    if (n_next != 2 || next[0]->op == next[1]->op) { // PaoAI QS1
        return 0; // PaoAI QS1
    } // PaoAI QS1
    const ggml_tensor * cpy = next[0]->op == GGML_OP_CPY ? next[0] : next[1]; // PaoAI QS1
    const ggml_tensor * sr  = next[0]->op == GGML_OP_SET_ROWS ? next[0] : next[1]; // PaoAI QS1
 // PaoAI QS1
    // the committed state: a contiguous view of rp at A floats with D floats, into a contiguous f32 [D] destination // PaoAI QS1
    const ggml_tensor * cv   = cpy->src[0]; // PaoAI QS1
    const ggml_tensor * cdst = cpy->src[1]; // PaoAI QS1
    if (cv->op != GGML_OP_VIEW || cv->view_src != rp || cv->view_offs != (size_t) (A * fsz) || !ggml_is_contiguous(cv) || // PaoAI QS1
        cv->type != GGML_TYPE_F32 || ggml_nelements(cv) != D || // PaoAI QS1
        cdst->type != GGML_TYPE_F32 || cdst->data == nullptr || !ggml_is_contiguous(cdst) || ggml_nelements(cdst) != D) { // PaoAI QS1
        return 0; // PaoAI QS1
    } // PaoAI QS1
 // PaoAI QS1
    // the new bank row: a contiguous view of rp at (A + D) floats, [W, 1]; idx i64 [1]; the bank f32 [W, 2] with data // PaoAI QS1
    const ggml_tensor * sv   = sr->src[0]; // PaoAI QS1
    const ggml_tensor * idx  = sr->src[1]; // PaoAI QS1
    const ggml_tensor * bank = sr->src[2]; // PaoAI QS1
    if (sv->op != GGML_OP_VIEW || sv->view_src != rp || sv->view_offs != (size_t) ((A + D) * fsz) || !ggml_is_contiguous(sv) || // PaoAI QS1
        sv->type != GGML_TYPE_F32 || sv->ne[0] != W || sv->ne[1] != 1 || // PaoAI QS1
        idx->type != GGML_TYPE_I64 || ggml_nelements(idx) != 1 || // PaoAI QS1
        bank->type != GGML_TYPE_F32 || bank->data == nullptr || !ggml_is_contiguous_rows(bank) || // PaoAI QS1
        bank->ne[0] != W || bank->ne[1] != 2) { // PaoAI QS1
        return 0; // PaoAI QS1
    } // PaoAI QS1
    if ((cv->flags | sv->flags | cpy->flags | sr->flags) & GGML_TENSOR_FLAG_OUTPUT) { // PaoAI QS1
        return 0; // PaoAI QS1
    } // PaoAI QS1
 // PaoAI QS1
    // the tails are read only by their cpy / set_rows; the cpy and set_rows have no consumers; the other consumers of // PaoAI QS1
    // rp are views of its attention part (at most one) // PaoAI QS1
    int n_cv = 0; // PaoAI QS1
    int n_sv = 0; // PaoAI QS1
    int n_att = 0; // PaoAI QS1
    for (int j = 0; j < cgraph->n_nodes; ++j) { // PaoAI QS1
        const ggml_tensor * nj = cgraph->nodes[j]; // PaoAI QS1
        for (int s = 0; s < GGML_MAX_SRC; ++s) { // PaoAI QS1
            const ggml_tensor * src = nj->src[s]; // PaoAI QS1
            if (src == cpy || src == sr) { // PaoAI QS1
                return 0; // PaoAI QS1
            } // PaoAI QS1
            if (src != rp) { // PaoAI QS1
                continue; // PaoAI QS1
            } // PaoAI QS1
            if (nj == cv) { // PaoAI QS1
                n_cv++; // PaoAI QS1
            } else if (nj == sv) { // PaoAI QS1
                n_sv++; // PaoAI QS1
            } else if (nj->op == GGML_OP_VIEW && nj->view_src == rp && nj->view_offs == 0 && // PaoAI QS1
                       ggml_nbytes(nj) <= (size_t) (A * fsz)) { // PaoAI QS1
                n_att++; // PaoAI QS1
            } else { // PaoAI QS1
                return 0; // PaoAI QS1
            } // PaoAI QS1
        } // PaoAI QS1
    } // PaoAI QS1
    if (n_cv != 1 || n_sv != 1 || n_att > 1) { // PaoAI QS1
        return 0; // PaoAI QS1
    } // PaoAI QS1
 // PaoAI QS1
    fused.commit = (float *) cdst->data; // PaoAI QS1
    fused.bank   = (float *) bank->data; // PaoAI QS1
    return skip; // PaoAI QS1
} // PaoAI QS1
 // PaoAI QS1
int64_t ggml_backend_cuda_qs1_fuse_count(void) { // PaoAI QS1
    return g_qs1_fuse_count; // PaoAI QS1
} // PaoAI QS1
 // PaoAI QS1
void ggml_backend_cuda_qs1_fuse_reset(void) { // PaoAI QS1
    g_qs1_fuse_count = 0; // PaoAI QS1
} // PaoAI QS1
 // PaoAI QS1
int64_t ggml_backend_cuda_qs1_graph_captures(void) { // PaoAI QS1
    return g_qs1_capture_count; // PaoAI QS1
} // PaoAI QS1
 // PaoAI QS1
static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == nodes[node_idx - 2]) {
            args.prob_bias = true;
            node_idx++;
        }
        // RESHAPE/ADD -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT) {
            return false;
        }

        if (args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        } else if (!args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 2]) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // DIV <- CLAMP, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const bool          is_topk_moe = false,
                                                 const bool          topk_moe_logits_copied = false) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // one block reads all logits before it writes, so logits may alias the out nodes
    const ggml_tensor * logits_may_alias = nullptr;
    if (is_topk_moe && (topk_moe_logits_copied || ggml_nrows(cgraph->nodes[node_idx]) <= TOPK_MOE_ROWS_PER_BLOCK)) {
        logits_may_alias = cgraph->nodes[node_idx]->src[0];
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == logits_may_alias) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// Runs the fused topk-moe. When the allocator placed weights/ids over the logits (they are dead after the gating
// activation in the unfused graph), the kernel reads a private copy of the logits instead of declining the fusion.
// Otherwise buffer placement picks between fused and unfused routing, which round differently, so the model output
// would change with allocation.
static bool ggml_cuda_try_topk_moe(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx,
                                   int node_count, const int * out_nodes, const ggml_tensor * logits,
                                   ggml_tensor * weights, ggml_tensor * ids, const ggml_tensor * clamp,
                                   const ggml_tensor * scale, const ggml_tensor * bias,
                                   const ggml_cuda_topk_moe_args & args) {
    if (ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, node_count, out_nodes, 2, /*is_topk_moe=*/true)) {
        ggml_cuda_op_topk_moe(ctx, logits, weights, ids, clamp, scale, bias, args);
        return true;
    }
    if (!ggml_is_contiguous(logits) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, node_count, out_nodes, 2, true, true)) {
        return false;
    }
    ggml_cuda_pool_alloc<char> copy(ctx.pool(), ggml_nbytes(logits));
    CUDA_CHECK(cudaMemcpyAsync(copy.get(), logits->data, ggml_nbytes(logits), cudaMemcpyDeviceToDevice, ctx.stream()));
    ggml_tensor tmp = *logits;
    tmp.data = copy.get();
    ggml_cuda_op_topk_moe(ctx, &tmp, weights, ids, clamp, scale, bias, args);
    return true;
}

// match the Qwen3.5 Gated DeltaNet decode chain
//     concat(conv_state, qkv^T) -> cpy(conv state shift -> cache) -> get_rows(state cache) -> ssm_conv -> silu
//     -> l2_norm(q) -> l2_norm(k) -> add(alpha, dt_bias) -> softplus -> mul(A) -> sigmoid(beta)
//     -> gated_delta_net -> cpy(new state -> cache) -> rms_norm -> mul(norm weight)
// for a single token of a single sequence with S == 128, so that one kernel can replace the 14 nodes.
// Returns the number of nodes to skip after the concat (0 when the pattern does not match).
static int ggml_cuda_try_gdn_decode_fusion(const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gdn_decode_args & args) {
    const ggml_tensor * concat = cgraph->nodes[node_idx];
    if (concat->op != GGML_OP_CONCAT || concat->type != GGML_TYPE_F32 || ggml_get_op_params_i32(concat, 0) != 0) {
        return 0;
    }
    const int64_t d_conv = concat->ne[0];
    const int64_t C      = concat->ne[1];
    if (d_conv != 4 || concat->ne[2] != 1 || concat->ne[3] != 1 || !ggml_is_contiguous(concat)) {
        return 0;
    }
    const ggml_tensor * conv_state = concat->src[0]; // [d_conv-1, C, 1]
    const ggml_tensor * qkv_t      = concat->src[1]; // [1, C, 1]
    if (conv_state->type != GGML_TYPE_F32 || qkv_t->type != GGML_TYPE_F32 ||
        conv_state->ne[0] != d_conv - 1 || conv_state->ne[1] != C || conv_state->ne[2] != 1 || !ggml_is_contiguous(conv_state) ||
        qkv_t->ne[0] != 1 || qkv_t->ne[1] != C || qkv_t->ne[2] != 1 || qkv_t->nb[1] % sizeof(float) != 0) {
        return 0;
    }

    // collect the following compute nodes
    constexpr int n_ops = 14;
    const ggml_op expected[n_ops] = {
        GGML_OP_CPY, GGML_OP_GET_ROWS, GGML_OP_SSM_CONV, GGML_OP_UNARY, GGML_OP_L2_NORM, GGML_OP_L2_NORM,
        GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_GATED_DELTA_NET, GGML_OP_CPY,
        GGML_OP_RMS_NORM, GGML_OP_MUL,
    };
    const ggml_tensor * n[n_ops];
    int idx[n_ops];
    int found = 0;
    int last  = node_idx;
    for (int j = node_idx + 1; j < cgraph->n_nodes && found < n_ops; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) {
            continue;
        }
        if (t->op != expected[found] || t->type != GGML_TYPE_F32) {
            return 0;
        }
        n[found]   = t;
        idx[found] = j;
        last       = j;
        ++found;
    }
    if (found != n_ops) {
        return 0;
    }
    // intermediates must not be graph outputs
    if (concat->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return 0;
    }
    for (int k = 0; k < n_ops; ++k) {
        if (k != 0 && k != 11 && k != 13 && (n[k]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
    }

    const ggml_tensor * cpy_conv = n[0];
    const ggml_tensor * get_rows = n[1];
    const ggml_tensor * ssm_conv = n[2];
    const ggml_tensor * silu     = n[3];
    const ggml_tensor * l2_q     = n[4];
    const ggml_tensor * l2_k     = n[5];
    const ggml_tensor * add      = n[6];
    const ggml_tensor * softplus = n[7];
    const ggml_tensor * mul_a    = n[8];
    const ggml_tensor * sigmoid  = n[9];
    const ggml_tensor * gdn      = n[10];
    const ggml_tensor * rms      = n[12];
    const ggml_tensor * mul_w    = n[13];

    auto is_view_of = [](const ggml_tensor * t, const ggml_tensor * src, size_t offs) {
        return t == src ? offs == 0 : (t->view_src == src && t->view_offs == offs);
    };

    // conv state shift: view of the concat (skipping the oldest column) copied into a contiguous cache row
    {
        const ggml_tensor * src = cpy_conv->src[0];
        const ggml_tensor * dst = cpy_conv->src[1];
        if (!is_view_of(src, concat, sizeof(float)) || src->ne[0] != d_conv - 1 || src->ne[1] != C || src->ne[2] != 1 ||
            src->nb[1] != concat->nb[1] || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
            ggml_nelements(dst) != (d_conv - 1) * C || !ggml_is_contiguous(dst)) {
            return 0;
        }
    }

    // ssm_conv(concat, weight [d_conv, C]) without bias, then silu
    if (ssm_conv->src[0] != concat || ssm_conv->src[2] != nullptr || ssm_conv->src[1]->type != GGML_TYPE_F32 ||
        ssm_conv->src[1]->ne[0] != d_conv || ssm_conv->src[1]->ne[1] != C || !ggml_is_contiguous(ssm_conv->src[1]) ||
        ssm_conv->ne[0] != C || ggml_nelements(ssm_conv) != C ||
        ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != ssm_conv || !ggml_is_contiguous(silu)) {
        return 0;
    }

    // recurrence shapes
    const ggml_tensor * v_view = gdn->src[2];
    const int64_t S   = v_view->ne[0];
    const int64_t H_v = v_view->ne[1];
    const int64_t H_k = l2_q->ne[1];
    if (S != 128 || H_k <= 0 || H_v % H_k != 0 || v_view->ne[2] != 1 || v_view->ne[3] != 1 ||
        2 * S * H_k + S * H_v != C || ggml_get_op_params_i32(gdn, 0) != 1) {
        return 0;
    }

    // q/k/v are views into the silu output: [S, H, 1, 1] with rows of S floats
    auto qkv_view_ok = [&](const ggml_tensor * t, int64_t H, size_t offs) {
        return t->view_src == silu && t->view_offs == offs && t->ne[0] == S && t->ne[1] == H && t->ne[2] == 1 &&
               t->ne[3] == 1 && t->nb[0] == sizeof(float) && t->nb[1] == S * sizeof(float);
    };
    if (!qkv_view_ok(l2_q->src[0], H_k, 0) || !qkv_view_ok(l2_k->src[0], H_k, S * H_k * sizeof(float)) ||
        !qkv_view_ok(v_view, H_v, 2 * S * H_k * sizeof(float)) ||
        !ggml_are_same_shape(l2_q, l2_q->src[0]) || !ggml_are_same_shape(l2_k, l2_k->src[0]) ||
        !ggml_is_contiguous(l2_q) || !ggml_is_contiguous(l2_k)) {
        return 0;
    }
    float eps_q, eps_k;
    memcpy(&eps_q, l2_q->op_params, sizeof(float));
    memcpy(&eps_k, l2_k->op_params, sizeof(float));
    if (eps_q != eps_k) {
        return 0;
    }

    // gate = softplus(alpha + dt_bias) * A, beta = sigmoid(beta): H_v scalars
    if (ggml_nelements(add) != H_v || add->src[0]->type != GGML_TYPE_F32 || add->src[1]->type != GGML_TYPE_F32 ||
        ggml_nelements(add->src[0]) != H_v || ggml_nelements(add->src[1]) != H_v ||
        !ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous(add->src[1]) ||
        ggml_get_unary_op(softplus) != GGML_UNARY_OP_SOFTPLUS || softplus->src[0] != add ||
        mul_a->src[0] != softplus || mul_a->src[1]->type != GGML_TYPE_F32 || ggml_nelements(mul_a->src[1]) != H_v ||
        !ggml_is_contiguous(mul_a->src[1]) || ggml_nelements(mul_a) != H_v ||
        ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID || sigmoid->src[0]->type != GGML_TYPE_F32 ||
        ggml_nelements(sigmoid->src[0]) != H_v || !ggml_is_contiguous(sigmoid->src[0]) || ggml_nelements(sigmoid) != H_v) {
        return 0;
    }

    // gated_delta_net(q, k, v, gate, beta, state) with the state gathered from the cache by get_rows
    if (gdn->src[0] != l2_q || gdn->src[1] != l2_k || !is_view_of(gdn->src[3], mul_a, 0) || !is_view_of(gdn->src[4], sigmoid, 0) ||
        gdn->src[3]->ne[0] != 1 || ggml_nelements(gdn->src[3]) != H_v || ggml_nelements(gdn->src[4]) != H_v ||
        !is_view_of(gdn->src[5], get_rows, 0) || ggml_nelements(get_rows) != S * S * H_v) {
        return 0;
    }
    {
        const ggml_tensor * cache = get_rows->src[0];
        const ggml_tensor * ids   = get_rows->src[1];
        if (cache->type != GGML_TYPE_F32 || cache->ne[0] != S * S * H_v || cache->nb[0] != sizeof(float) ||
            cache->nb[1] % sizeof(float) != 0 || ids->type != GGML_TYPE_I32 || ggml_nelements(ids) != 1) {
            return 0;
        }
    }

    // new state -> cache (same check as the standalone gated_delta_net + cpy fusion)
    ggml_cuda_gated_delta_net_fused_cache state_cpy;
    if (ggml_cuda_try_gdn_cache_fusion(cgraph, idx[10], state_cpy) != idx[11] - idx[10] || state_cpy.slot_stride != 0) {
        return 0;
    }

    // gated rms norm of the attention output [S, H_v]
    {
        const ggml_tensor * x = rms->src[0];
        if (x->view_src != gdn || x->view_offs != 0 || x->ne[0] != S || x->ne[1] != H_v || x->ne[2] != 1 || x->ne[3] != 1 ||
            x->nb[0] != sizeof(float) || x->nb[1] != S * sizeof(float) || !ggml_are_same_shape(rms, x) ||
            mul_w->src[0] != rms || mul_w->src[1]->type != GGML_TYPE_F32 || ggml_nelements(mul_w->src[1]) != S ||
            !ggml_is_contiguous(mul_w->src[1]) || !ggml_are_same_shape(mul_w, rms) || !ggml_is_contiguous(mul_w)) {
            return 0;
        }
    }

    // The first kernel writes only the two cache rows: the state row may alias the gathered input row (in-place
    // update, every block reads its head before writing it) and the conv row must not alias any external input
    // of the range. The final output is written by a second kernel after all inputs have been consumed.
    {
        const ggml_tensor * out = cpy_conv->src[1];
        for (int j = node_idx; j <= last; ++j) {
            const ggml_tensor * t = cgraph->nodes[j];
            for (int si = 0; si < GGML_MAX_SRC; ++si) {
                const ggml_tensor * src = t->src[si];
                if (!src || src->op == GGML_OP_NONE || src == out) {
                    continue;
                }
                const int64_t a0 = (int64_t) out->data;
                const int64_t a1 = a0 + ggml_backend_buft_get_alloc_size(out->buffer->buft, out);
                const int64_t b0 = (int64_t) src->data;
                const int64_t b1 = b0 + ggml_backend_buft_get_alloc_size(src->buffer->buft, src);
                if ((b0 <= a0 && a0 < b1) || (a0 <= b0 && b0 < a1)) {
                    return 0;
                }
            }
        }
    }

    args.conv_state_in  = (const float *) conv_state->data;
    args.qkv            = (const float *) qkv_t->data;
    args.qkv_stride     = qkv_t->nb[1] / sizeof(float);
    args.conv_w         = (const float *) ssm_conv->src[1]->data;
    args.conv_bias      = 0.0f;
    args.conv_state_out = (float *) cpy_conv->src[1]->data;
    args.alpha          = (const float *) add->src[0]->data;
    args.dt_bias        = (const float *) add->src[1]->data;
    args.ssm_a          = (const float *) mul_a->src[1]->data;
    args.beta           = (const float *) sigmoid->src[0]->data;
    args.eps_l2         = eps_q;
    args.state_cache    = (const float *) get_rows->src[0]->data;
    args.state_ids      = (const int32_t *) get_rows->src[1]->data;
    args.state_row_stride = get_rows->src[0]->nb[1] / sizeof(float);
    args.state_out      = state_cpy.data;
    args.scale          = 1.0f / sqrtf((float) S);
    args.norm_w         = (const float *) mul_w->src[1]->data;
    args.norm_w_tensor  = mul_w->src[1];
    memcpy(&args.eps_rms, rms->op_params, sizeof(float));
    args.out            = (float *) mul_w->data;
    args.attn_out       = nullptr;
    args.S     = S;
    args.H_k   = H_k;
    args.H_v   = H_v;
    args.d_conv = d_conv;

    // Every skipped node except the three outputs must have all of its consumers inside this range.
    // Include view nodes in the count even though they are not compute nodes.
    for (int j = node_idx; j <= last; ++j) {
        if (j == idx[0] || j == idx[11] || j == idx[13]) {
            continue;
        }
        const ggml_tensor * candidate = cgraph->nodes[j];
        if (candidate->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return 0;
        }
        int internal_uses = 0;
        for (int k = node_idx; k <= last; ++k) {
            for (int src = 0; src < GGML_MAX_SRC; ++src) {
                internal_uses += cgraph->nodes[k]->src[src] == candidate;
            }
        }
        if (internal_uses != ggml_node_get_use_count(cgraph, j)) {
            return 0;
        }
    }

    return last - node_idx;
}

// Phase TG-2 (TG2-L1/L2): Fused Qwen3.5 GDN speculative verify (n_tokens = 2..16, n_seqs = 1, S == 128).
// All switches default OFF so default binaries match TG-1 behavior and ISA 100%.
static bool paoai_gdn_verify_fuse_enabled() {
    static const bool v = []() -> bool {
        const char * e = getenv("PAOAI_GDN_VERIFY_FUSE");
        return e != nullptr && strcmp(e, "1") == 0;
    }();
    return v;
}

static bool paoai_gdn_nt_store_enabled() {
    static const bool v = []() -> bool {
        const char * e = getenv("PAOAI_GDN_NT_STORE");
        return e != nullptr && strcmp(e, "1") == 0;
    }();
    return v;
}

static bool paoai_mall_prefetch_enabled() {
    static const bool v = []() -> bool {
        const char * e = getenv("PAOAI_MALL_PREFETCH");
        return e != nullptr && strcmp(e, "1") == 0;
    }();
    return v;
}

static bool paoai_gdn_verify_stats_enabled() {
    static const bool v = []() -> bool {
        const char * e = getenv("PAOAI_GDN_VERIFY_STATS");
        return e != nullptr && strcmp(e, "1") == 0;
    }();
    return v;
}

static int64_t paoai_cgraph_max_n_kv(const ggml_cgraph * cgraph) {
    int64_t max_kv = 0;
    for (int j = 0; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_FLASH_ATTN_EXT && t->src[1] != nullptr) {
            max_kv = std::max<int64_t>(max_kv, t->src[1]->ne[1]);
        }
    }
    return max_kv;
}

static int ggml_cuda_try_gdn_verify_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gdn_verify_args & args) {
    if (!paoai_gdn_verify_fuse_enabled()) {
        return 0;
    }
    const ggml_tensor * concat = cgraph->nodes[node_idx];
    if (concat->op != GGML_OP_CONCAT || concat->type != GGML_TYPE_F32 ||
            ggml_get_op_params_i32(concat, 0) != 0 || (concat->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const int64_t d_conv = 4;
    const int64_t n_tok  = concat->ne[0] - (d_conv - 1);
    const int64_t C      = concat->ne[1];
    if (n_tok < 2 || n_tok > 16 || concat->ne[2] != 1 || concat->ne[3] != 1 || !ggml_is_contiguous(concat)) {
        return 0;
    }
    const ggml_tensor * conv_state = concat->src[0]; // [3, C, 1]
    const ggml_tensor * qkv_t      = concat->src[1]; // [n_tok, C, 1]
    if (!conv_state || !qkv_t || conv_state->type != GGML_TYPE_F32 || qkv_t->type != GGML_TYPE_F32 ||
        conv_state->ne[0] != d_conv - 1 || conv_state->ne[1] != C || conv_state->ne[2] != 1 || !ggml_is_contiguous(conv_state) ||
        qkv_t->ne[0] != n_tok || qkv_t->ne[1] != C || qkv_t->ne[2] != 1 ||
        qkv_t->nb[1] != sizeof(float) || qkv_t->nb[0] % sizeof(float) != 0 || qkv_t->nb[0] < (size_t) C * sizeof(float)) {
        return 0;
    }

    auto next_compute_idx = [&](int start_j) -> int {
        for (int k = start_j; k < cgraph->n_nodes; ++k) {
            if (!ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                return k;
            }
        }
        return -1;
    };
    auto is_root_src = [](const ggml_tensor * t, const ggml_tensor * target) -> bool {
        if (t == target) {
            return true;
        }
        return ggml_cuda_is_view_or_noop(t) && t->view_src == target && t->view_offs == 0;
    };

    // Track external sink indices that are permitted to have 0 internal consumers
    int conv_cpy_idxs[17];
    int n_conv_snaps = 0;
    int cur_j = next_compute_idx(node_idx + 1);

    // 1. Collect 1..17 conv state snapshot CPY nodes
    while (cur_j >= 0 && n_conv_snaps < 17 && cgraph->nodes[cur_j]->op == GGML_OP_CPY) {
        const ggml_tensor * cpy = cgraph->nodes[cur_j];
        if ((cpy->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, cur_j) != 0) {
            return 0;
        }
        const ggml_tensor * src = cpy->src[0];
        const ggml_tensor * dst = cpy->src[1];
        if (!src || !dst || src->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
            src->ne[0] != d_conv - 1 || src->ne[1] != C || src->ne[2] != 1 || src->nb[1] != concat->nb[1] ||
            ggml_nelements(dst) != (d_conv - 1) * C || !ggml_is_contiguous(dst)) {
            return 0;
        }
        size_t offs = 0;
        if (src == concat) {
            offs = 0;
        } else if (src->view_src == concat && src->view_offs % sizeof(float) == 0) {
            offs = src->view_offs;
        } else {
            return 0;
        }
        const int64_t s_idx = (int64_t) (offs / sizeof(float));
        if (s_idx < 0 || s_idx > n_tok) {
            return 0;
        }
        conv_cpy_idxs[n_conv_snaps]    = cur_j;
        args.conv_snap_s_idx[n_conv_snaps] = (int) s_idx;
        args.conv_snap_ptrs[n_conv_snaps]  = (float *) dst->data;
        ++n_conv_snaps;
        cur_j = next_compute_idx(cur_j + 1);
    }
    if (n_conv_snaps == 0 || cur_j < 0) {
        return 0;
    }

    // 2. Optional state GET_ROWS before ssm_conv
    const ggml_tensor * state_get_rows = nullptr;
    int state_get_rows_idx = -1;
    if (cgraph->nodes[cur_j]->op == GGML_OP_GET_ROWS) {
        state_get_rows     = cgraph->nodes[cur_j];
        state_get_rows_idx = cur_j;
        cur_j = next_compute_idx(cur_j + 1);
        if (cur_j < 0) {
            return 0;
        }
    }

    // 3. ssm_conv -> silu
    const ggml_tensor * ssm_conv = cgraph->nodes[cur_j];
    const int ssm_conv_idx = cur_j;
    cur_j = next_compute_idx(cur_j + 1);
    if (cur_j < 0) {
        return 0;
    }
    const ggml_tensor * silu = cgraph->nodes[cur_j];
    const int silu_idx = cur_j;
    if (ssm_conv->op != GGML_OP_SSM_CONV || ssm_conv->type != GGML_TYPE_F32 ||
        ssm_conv->src[0] != concat || ssm_conv->src[2] != nullptr || !ssm_conv->src[1] ||
        ssm_conv->src[1]->type != GGML_TYPE_F32 || ssm_conv->src[1]->ne[0] != d_conv ||
        ssm_conv->src[1]->ne[1] != C || !ggml_is_contiguous(ssm_conv->src[1]) ||
        ssm_conv->ne[0] != C || ssm_conv->ne[1] != n_tok || !ggml_is_contiguous(ssm_conv) ||
        silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU ||
        silu->src[0] != ssm_conv || silu->type != GGML_TYPE_F32 || !ggml_is_contiguous(silu)) {
        return 0;
    }

    // 4. Q and K norm: accept (RMS_NORM -> SCALE) x 2 OR (L2_NORM) x 2
    cur_j = next_compute_idx(cur_j + 1);
    if (cur_j < 0) {
        return 0;
    }
    const ggml_tensor * q_norm_out = nullptr;
    const ggml_tensor * k_norm_out = nullptr;
    const ggml_tensor * q_raw_view = nullptr;
    const ggml_tensor * k_raw_view = nullptr;
    bool  use_rms_mean = false;
    float eps_qk = 0.0f;
    float qk_scale = 1.0f;

    if (cgraph->nodes[cur_j]->op == GGML_OP_RMS_NORM) {
        const ggml_tensor * q_rms = cgraph->nodes[cur_j];
        int q_sc_j = next_compute_idx(cur_j + 1);
        int k_rm_j = q_sc_j >= 0 ? next_compute_idx(q_sc_j + 1) : -1;
        int k_sc_j = k_rm_j >= 0 ? next_compute_idx(k_rm_j + 1) : -1;
        if (k_sc_j < 0) {
            return 0;
        }
        const ggml_tensor * q_sc  = cgraph->nodes[q_sc_j];
        const ggml_tensor * k_rms = cgraph->nodes[k_rm_j];
        const ggml_tensor * k_sc  = cgraph->nodes[k_sc_j];
        if (q_sc->op != GGML_OP_SCALE || k_rms->op != GGML_OP_RMS_NORM || k_sc->op != GGML_OP_SCALE ||
            q_sc->src[0] != q_rms || k_sc->src[0] != k_rms ||
            q_rms->type != GGML_TYPE_F32 || q_sc->type != GGML_TYPE_F32 ||
            k_rms->type != GGML_TYPE_F32 || k_sc->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(q_rms) || !ggml_is_contiguous(q_sc) ||
            !ggml_is_contiguous(k_rms) || !ggml_is_contiguous(k_sc)) {
            return 0;
        }
        float eq, ek, sq, sk, bq, bk;
        memcpy(&eq, q_rms->op_params, sizeof(float));
        memcpy(&ek, k_rms->op_params, sizeof(float));
        memcpy(&sq, (const float *) q_sc->op_params + 0, sizeof(float));
        memcpy(&bq, (const float *) q_sc->op_params + 1, sizeof(float));
        memcpy(&sk, (const float *) k_sc->op_params + 0, sizeof(float));
        memcpy(&bk, (const float *) k_sc->op_params + 1, sizeof(float));
        if (eq != ek || sq != sk || bq != 0.0f || bk != 0.0f || eq < 0.0f) {
            return 0;
        }
        use_rms_mean = true;
        eps_qk       = eq;
        qk_scale     = sq;
        q_raw_view   = q_rms->src[0];
        k_raw_view   = k_rms->src[0];
        q_norm_out   = q_sc;
        k_norm_out   = k_sc;
        cur_j        = k_sc_j;
    } else if (cgraph->nodes[cur_j]->op == GGML_OP_L2_NORM) {
        const ggml_tensor * q_l2 = cgraph->nodes[cur_j];
        int k_l2_j = next_compute_idx(cur_j + 1);
        if (k_l2_j < 0 || cgraph->nodes[k_l2_j]->op != GGML_OP_L2_NORM) {
            return 0;
        }
        const ggml_tensor * k_l2 = cgraph->nodes[k_l2_j];
        float eq, ek;
        memcpy(&eq, q_l2->op_params, sizeof(float));
        memcpy(&ek, k_l2->op_params, sizeof(float));
        if (eq != ek || eq < 0.0f || !ggml_is_contiguous(q_l2) || !ggml_is_contiguous(k_l2)) {
            return 0;
        }
        use_rms_mean = false;
        eps_qk       = eq;
        qk_scale     = 1.0f;
        q_raw_view   = q_l2->src[0];
        k_raw_view   = k_l2->src[0];
        q_norm_out   = q_l2;
        k_norm_out   = k_l2;
        cur_j        = k_l2_j;
    } else {
        return 0;
    }

    // 5. alpha (ADD -> SOFTPLUS -> MUL) and beta (SIGMOID) in either relative order
    const ggml_tensor * add      = nullptr;
    const ggml_tensor * softplus = nullptr;
    const ggml_tensor * mul_a    = nullptr;
    const ggml_tensor * sigmoid  = nullptr;

    cur_j = next_compute_idx(cur_j + 1);
    if (cur_j < 0) {
        return 0;
    }
    if (cgraph->nodes[cur_j]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[cur_j]) == GGML_UNARY_OP_SIGMOID) {
        sigmoid = cgraph->nodes[cur_j];
        int j_add = next_compute_idx(cur_j + 1);
        int j_sp  = j_add >= 0 ? next_compute_idx(j_add + 1) : -1;
        int j_mul = j_sp >= 0 ? next_compute_idx(j_sp + 1) : -1;
        if (j_mul < 0) {
            return 0;
        }
        add      = cgraph->nodes[j_add];
        softplus = cgraph->nodes[j_sp];
        mul_a    = cgraph->nodes[j_mul];
        cur_j    = j_mul;
    } else if (cgraph->nodes[cur_j]->op == GGML_OP_ADD) {
        add = cgraph->nodes[cur_j];
        int j_sp  = next_compute_idx(cur_j + 1);
        int j_mul = j_sp >= 0 ? next_compute_idx(j_sp + 1) : -1;
        int j_sig = j_mul >= 0 ? next_compute_idx(j_mul + 1) : -1;
        if (j_sig < 0) {
            return 0;
        }
        softplus = cgraph->nodes[j_sp];
        mul_a    = cgraph->nodes[j_mul];
        sigmoid  = cgraph->nodes[j_sig];
        cur_j    = j_sig;
    } else {
        return 0;
    }

    // 6. Optional state GET_ROWS right before GDN
    cur_j = next_compute_idx(cur_j + 1);
    if (cur_j < 0) {
        return 0;
    }
    if (cgraph->nodes[cur_j]->op == GGML_OP_GET_ROWS) {
        if (state_get_rows != nullptr) {
            return 0;
        }
        state_get_rows     = cgraph->nodes[cur_j];
        state_get_rows_idx = cur_j;
        cur_j = next_compute_idx(cur_j + 1);
        if (cur_j < 0) {
            return 0;
        }
    }
    if (state_get_rows == nullptr) {
        return 0;
    }

    // 7. GDN op: GATED_DELTA_NET_RP + (CPY, SET_ROWS) OR plain GATED_DELTA_NET + CPY
    const ggml_tensor * gdn = cgraph->nodes[cur_j];
    const int gdn_idx = cur_j;
    bool is_rp = false;
    int gdn_end_idx = -1;
    int rp_skip_cpys[2] = { -1, -1 };
    float * rp_commit_ptr = nullptr;
    float * rp_bank_ptr   = nullptr;
    ggml_cuda_gated_delta_net_fused_cache plain_cache = { nullptr, 0 };

    if (gdn->op == GGML_OP_GATED_DELTA_NET_RP) {
        if (n_tok >= 16 && n_tok <= ggml_get_op_params_i32(gdn, 0)) {
            return 0;
        }
        is_rp = true;
        ggml_cuda_qs1_rp_fused qs1_fused;
        const int rp_skip = ggml_cuda_try_qs1_rp_fusion(cgraph, gdn_idx, qs1_fused);
        if (rp_skip <= 0) {
            return 0;
        }
        int found_sinks = 0;
        for (int k = gdn_idx + 1; k <= gdn_idx + rp_skip && found_sinks < 2; ++k) {
            if (!ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                rp_skip_cpys[found_sinks++] = k;
            }
        }
        if (found_sinks != 2) {
            return 0;
        }
        rp_commit_ptr = qs1_fused.commit;
        rp_bank_ptr   = qs1_fused.bank;
        gdn_end_idx   = gdn_idx + rp_skip;
    } else if (gdn->op == GGML_OP_GATED_DELTA_NET) {
        is_rp = false;
        const int cpy_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, gdn_idx, plain_cache);
        if (cpy_skip <= 0) {
            return 0;
        }
        rp_skip_cpys[0] = gdn_idx + cpy_skip;
        gdn_end_idx     = gdn_idx + cpy_skip;
    } else {
        return 0;
    }

    // 8. Validate shapes/strides across conv, qkv, alpha, beta, state_cache, gdn
    const ggml_tensor * v_view = gdn->src[2];
    if (!v_view || v_view->type != GGML_TYPE_F32) {
        return 0;
    }
    const int64_t S   = v_view->ne[0];
    const int64_t H_v = v_view->ne[1];
    const int64_t H_k = q_norm_out->ne[1];
    if (S != 128 || H_k <= 0 || H_v <= 0 || H_v % H_k != 0 ||
        v_view->ne[2] != n_tok || v_view->ne[3] != 1 || 2 * S * H_k + S * H_v != C) {
        return 0;
    }
    auto silu_qkv_ok = [&](const ggml_tensor * t, int64_t H, size_t offs) {
        return t && t->op == GGML_OP_VIEW && t->view_src == silu && t->view_offs == offs &&
            t->ne[0] == S && t->ne[1] == H && t->ne[2] == n_tok && t->ne[3] == 1 &&
            t->nb[0] == sizeof(float) && t->nb[1] == S * sizeof(float) && t->nb[2] == C * sizeof(float);
    };
    if (!silu_qkv_ok(q_raw_view, H_k, 0) ||
        !silu_qkv_ok(k_raw_view, H_k, S * H_k * sizeof(float)) ||
        !silu_qkv_ok(v_view, H_v, 2 * S * H_k * sizeof(float)) ||
        !ggml_are_same_shape(q_norm_out, q_raw_view) || !ggml_are_same_shape(k_norm_out, k_raw_view)) {
        return 0;
    }
    if (add->op != GGML_OP_ADD || !add->src[0] || !add->src[1] ||
        add->src[0]->type != GGML_TYPE_F32 || add->src[1]->type != GGML_TYPE_F32 ||
        ggml_nelements(add) != H_v * n_tok || ggml_nelements(add->src[1]) != H_v ||
        !ggml_is_contiguous(add->src[1]) ||
        add->src[0]->ne[0] != H_v || add->src[0]->ne[1] != n_tok || add->src[0]->nb[0] != sizeof(float) ||
        add->src[0]->nb[1] % sizeof(float) != 0 ||
        softplus->op != GGML_OP_UNARY || ggml_get_unary_op(softplus) != GGML_UNARY_OP_SOFTPLUS || softplus->src[0] != add ||
        mul_a->op != GGML_OP_MUL || mul_a->src[0] != softplus || !mul_a->src[1] ||
        mul_a->src[1]->type != GGML_TYPE_F32 || ggml_nelements(mul_a->src[1]) != H_v || !ggml_is_contiguous(mul_a->src[1]) ||
        ggml_nelements(mul_a) != H_v * n_tok || !ggml_is_contiguous(mul_a) ||
        sigmoid->op != GGML_OP_UNARY || ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID || !sigmoid->src[0] ||
        sigmoid->src[0]->type != GGML_TYPE_F32 || ggml_nelements(sigmoid) != H_v * n_tok || !ggml_is_contiguous(sigmoid)) {
        return 0;
    }
    int64_t beta_stride_t = 0;
    if (sigmoid->src[0]->ne[0] == 1 && sigmoid->src[0]->ne[1] == H_v && sigmoid->src[0]->ne[2] == n_tok &&
        sigmoid->src[0]->nb[1] == sizeof(float) && sigmoid->src[0]->nb[2] % sizeof(float) == 0) {
        beta_stride_t = sigmoid->src[0]->nb[2] / sizeof(float);
    } else if (sigmoid->src[0]->ne[0] == H_v && sigmoid->src[0]->ne[1] == n_tok &&
        sigmoid->src[0]->nb[0] == sizeof(float) && sigmoid->src[0]->nb[1] % sizeof(float) == 0) {
        beta_stride_t = sigmoid->src[0]->nb[1] / sizeof(float);
    } else {
        return 0;
    }

    if (gdn->src[0] != q_norm_out || gdn->src[1] != k_norm_out ||
        !is_root_src(gdn->src[3], mul_a) || !is_root_src(gdn->src[4], sigmoid) ||
        !is_root_src(gdn->src[5], state_get_rows) ||
        ggml_nelements(state_get_rows) != S * S * H_v ||
        !state_get_rows->src[0] || !state_get_rows->src[1] ||
        state_get_rows->src[0]->type != GGML_TYPE_F32 || state_get_rows->src[0]->ne[0] != S * S * H_v ||
        state_get_rows->src[0]->nb[0] != sizeof(float) || state_get_rows->src[0]->nb[1] % sizeof(float) != 0 ||
        state_get_rows->src[1]->type != GGML_TYPE_I32 || ggml_nelements(state_get_rows->src[1]) != 1) {
        return 0;
    }

    // 9. Output RMS_NORM -> MUL(norm_w) -> optional (UNARY_SILU(z) -> MUL)
    const int rms_j = next_compute_idx(gdn_end_idx + 1);
    const int mul_w_j = rms_j >= 0 ? next_compute_idx(rms_j + 1) : -1;
    if (mul_w_j < 0) {
        return 0;
    }
    const ggml_tensor * rms   = cgraph->nodes[rms_j];
    const ggml_tensor * mul_w = cgraph->nodes[mul_w_j];
    if (rms->op != GGML_OP_RMS_NORM || mul_w->op != GGML_OP_MUL ||
        !rms->src[0] || rms->src[0]->view_src != gdn || rms->src[0]->view_offs != 0 ||
        rms->src[0]->ne[0] != S || rms->src[0]->ne[1] != H_v || rms->src[0]->ne[2] != n_tok || rms->src[0]->ne[3] != 1 ||
        rms->src[0]->nb[0] != sizeof(float) || rms->src[0]->nb[1] != S * sizeof(float) ||
        rms->src[0]->nb[2] != S * H_v * sizeof(float) ||
        rms->type != GGML_TYPE_F32 || !ggml_is_contiguous(rms) || !ggml_are_same_shape(rms, rms->src[0]) ||
        mul_w->src[0] != rms || !mul_w->src[1] || mul_w->src[1]->type != GGML_TYPE_F32 ||
        ggml_nelements(mul_w->src[1]) != S || !ggml_is_contiguous(mul_w->src[1]) ||
        mul_w->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul_w) || !ggml_are_same_shape(mul_w, rms)) {
        return 0;
    }

    int last_idx = mul_w_j;
    const ggml_tensor * out_tensor = mul_w;
    const ggml_tensor * z_src      = nullptr;
    int64_t z_stride_t             = S * H_v;
    bool    z_is_sigmoid           = false;
    const bool p17_gdn_on          = (ggml_cuda_pao_p17_bug3_mask() & 1) != 0;
    int z_silu_j = next_compute_idx(mul_w_j + 1);
    int z_mul_j  = z_silu_j >= 0 ? next_compute_idx(z_silu_j + 1) : -1;
    if (z_mul_j >= 0) {
        const ggml_tensor * zs = cgraph->nodes[z_silu_j];
        const ggml_tensor * zm = cgraph->nodes[z_mul_j];
        const bool op_ok = zs->op == GGML_OP_UNARY &&
            (ggml_get_unary_op(zs) == GGML_UNARY_OP_SILU ||
             (p17_gdn_on && ggml_get_unary_op(zs) == GGML_UNARY_OP_SIGMOID));
        if (op_ok && zs->src[0] && zs->src[0]->type == GGML_TYPE_F32 &&
            zs->type == GGML_TYPE_F32 && ggml_is_contiguous(zs) &&
            ggml_nelements(zs->src[0]) == S * H_v * n_tok &&
            zm->op == GGML_OP_MUL && zm->type == GGML_TYPE_F32 && ggml_is_contiguous(zm) &&
            ((zm->src[0] == mul_w && zm->src[1] == zs) || (zm->src[0] == zs && zm->src[1] == mul_w)) &&
            ggml_nelements(zm) == S * H_v * n_tok && ggml_node_get_use_count(cgraph, mul_w_j) == 1 &&
            ggml_node_get_use_count(cgraph, z_silu_j) == 1 &&
            (mul_w->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && (zs->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
            const ggml_tensor * z0 = zs->src[0];
            bool z_layout_ok = false;
            int64_t cand_z_stride = S * H_v;
            if (ggml_is_contiguous(z0)) {
                z_layout_ok = true;
            } else if (p17_gdn_on && z0->ne[0] == S && z0->ne[1] == H_v && z0->ne[2] == n_tok && z0->ne[3] == 1 &&
                z0->nb[0] == sizeof(float) && z0->nb[1] == (size_t) S * sizeof(float) &&
                z0->nb[2] % sizeof(float) == 0 && z0->nb[2] >= (size_t) (S * H_v) * sizeof(float)) {
                z_layout_ok = true;
                cand_z_stride = (int64_t) (z0->nb[2] / sizeof(float));
            }
            if (z_layout_ok) {
                const size_t z_span_bytes = (size_t) ((n_tok - 1) * cand_z_stride + S * H_v) * sizeof(float);
                const uintptr_t a0 = (uintptr_t) zm->data, a1 = a0 + ggml_nbytes(zm);
                const uintptr_t b0 = (uintptr_t) z0->data, b1 = b0 + z_span_bytes;
                if (!(b0 < a1 && a0 < b1)) {
                    z_src        = z0;
                    z_stride_t   = cand_z_stride;
                    z_is_sigmoid = (ggml_get_unary_op(zs) == GGML_UNARY_OP_SIGMOID);
                    out_tensor   = zm;
                    last_idx     = z_mul_j;
                }
            }
        }
    }

    // 10. Verify every non-sink intermediate node has ALL uses strictly inside [node_idx..last_idx]
    auto is_external_sink = [&](int idx_test) -> bool {
        if (idx_test == last_idx || idx_test == rp_skip_cpys[0] || idx_test == rp_skip_cpys[1]) {
            return true;
        }
        for (int ks = 0; ks < n_conv_snaps; ++ks) {
            if (idx_test == conv_cpy_idxs[ks]) {
                return true;
            }
        }
        return false;
    };
    for (int j = node_idx; j <= last_idx; ++j) {
        if (is_external_sink(j)) {
            continue;
        }
        const ggml_tensor * cand = cgraph->nodes[j];
        if (cand->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return 0;
        }
        int internal_uses = 0;
        for (int k = node_idx; k <= last_idx; ++k) {
            for (int src = 0; src < GGML_MAX_SRC; ++src) {
                internal_uses += (cgraph->nodes[k]->src[src] == cand);
            }
        }
        if (internal_uses != ggml_node_get_use_count(cgraph, j)) {
            return 0;
        }
    }

    // 11. Memory non-overlap safety for conv snapshots against read inputs
    auto ranges_overlap = [](const void * p0, size_t n0, const void * p1, size_t n1) -> bool {
        const uintptr_t a0 = (uintptr_t) p0;
        const uintptr_t a1 = a0 + n0;
        const uintptr_t b0 = (uintptr_t) p1;
        const uintptr_t b1 = b0 + n1;
        return (b0 < a1 && a0 < b1);
    };
    const size_t snap_bytes = (size_t) (d_conv - 1) * C * sizeof(float);
    const size_t qkv_span_bytes = (size_t) ((n_tok - 1) * (qkv_t->nb[0] / sizeof(float)) + C) * sizeof(float);
    for (int ks = 0; ks < n_conv_snaps; ++ks) {
        if (ranges_overlap(args.conv_snap_ptrs[ks], snap_bytes, conv_state->data, ggml_nbytes(conv_state)) ||
            ranges_overlap(args.conv_snap_ptrs[ks], snap_bytes, qkv_t->data, qkv_span_bytes)) {
            return 0;
        }
    }
    if (is_rp) {
        if (ranges_overlap(rp_commit_ptr, (size_t) S * S * H_v * sizeof(float), out_tensor->data, ggml_nbytes(out_tensor))) {
            return 0;
        }
    }

    // 12. Populate remaining args
    args.conv_state_in  = (const float *) conv_state->data;
    args.qkv            = (const float *) qkv_t->data;
    args.qkv_stride_tok = qkv_t->nb[0] / sizeof(float);
    args.conv_w         = (const float *) ssm_conv->src[1]->data;
    args.conv_bias      = 0.0f;
    args.n_conv_snaps   = n_conv_snaps;
    args.use_rms_mean   = use_rms_mean;
    args.eps_qk         = eps_qk;
    args.qk_scale       = qk_scale;
    args.alpha          = (const float *) add->src[0]->data;
    args.alpha_stride_t = add->src[0]->nb[1] / sizeof(float);
    args.dt_bias        = (const float *) add->src[1]->data;
    args.ssm_a          = (const float *) mul_a->src[1]->data;
    args.beta           = (const float *) sigmoid->src[0]->data;
    args.beta_stride_t  = beta_stride_t;
    args.state_cache    = (const float *) state_get_rows->src[0]->data;
    args.state_ids      = (const int32_t *) state_get_rows->src[1]->data;
    args.state_row_stride = state_get_rows->src[0]->nb[1] / sizeof(float);
    args.is_rp          = is_rp;
    if (is_rp) {
        args.rp_bank_in     = (const float *) gdn->src[6]->data;
        args.rp_ctrl        = (const int32_t *) gdn->src[7]->data;
        args.rp_commit_out  = rp_commit_ptr;
        args.rp_bank_out    = rp_bank_ptr;
        args.rp_P           = ggml_get_op_params_i32(gdn, 0);
        args.rp_bank_flip   = 1;
        args.rp_form        = ggml_get_op_params_i32(gdn, 1);
        args.plain_state_out   = nullptr;
        args.plain_slot_stride = 0;
        args.plain_K           = 0;
    } else {
        args.rp_bank_in        = nullptr;
        args.rp_ctrl           = nullptr;
        args.rp_commit_out     = nullptr;
        args.rp_bank_out       = nullptr;
        args.rp_P              = 0;
        args.rp_bank_flip      = 0;
        args.rp_form           = 0;
        args.plain_state_out   = plain_cache.data;
        args.plain_slot_stride = plain_cache.slot_stride;
        args.plain_K           = ggml_get_op_params_i32(gdn, 0);
    }
    args.scale          = 1.0f / sqrtf((float) S);
    args.norm_w         = (const float *) mul_w->src[1]->data;
    memcpy(&args.eps_rms, rms->op_params, sizeof(float));
    args.z_in           = z_src ? (const float *) z_src->data : nullptr;
    args.z_stride_t     = z_stride_t;
    args.z_is_sigmoid   = z_is_sigmoid;
    args.out_tensor     = out_tensor;
    args.out_q8         = nullptr;
    args.out_mmq        = nullptr;
    args.out            = (float *) out_tensor->data;
    args.S              = S;
    args.H_k            = H_k;
    args.H_v            = H_v;
    args.d_conv         = d_conv;
    args.n_tokens       = n_tok;
    args.nt_store       = paoai_gdn_nt_store_enabled();
    args.prefetch_ptr   = nullptr;
    args.prefetch_bytes = 0;
    if (paoai_mall_prefetch_enabled()) {
        const int64_t max_kv = paoai_cgraph_max_n_kv(cgraph);
        if (max_kv > 0 && max_kv < 16384) {
            const int mm_j = next_compute_idx(last_idx + 1);
            if (mm_j >= 0 && cgraph->nodes[mm_j]->op == GGML_OP_MUL_MAT && cgraph->nodes[mm_j]->src[0] != nullptr) {
                args.prefetch_ptr   = cgraph->nodes[mm_j]->src[0]->data;
                args.prefetch_bytes = std::min<size_t>(ggml_nbytes(cgraph->nodes[mm_j]->src[0]), 2u * 1024u * 1024u);
            }
        }
    }

    return last_idx - node_idx;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS || n_tokens <= 0) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        //rms norm only supports F32
        if (mul->src[0]->type != GGML_TYPE_F32 ||
            mul->src[1]->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32) {
            return false;
        }

        if (add && (add->src[0]->type != GGML_TYPE_F32 ||
            add->src[1]->type != GGML_TYPE_F32 ||
            add->type != GGML_TYPE_F32) ) {
            return false;
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        GGML_ASSERT(scale->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(scale->type == GGML_TYPE_F32);

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// try and fuse nodes and return the number of nodes to skip
// qwen4exp hyper-connection stream mix chain starting at node i:
//     sigmoid(gate) -> mul(xn, .) -> reshape -> view(stream 0) -> cont -> (view(stream c) -> add) x (hc-1) -> scale
// Fills args and ops (n_ops entries) and returns n_ops, or 0 when the nodes do not form the chain.
static int ggml_cuda_match_hc_mix(const ggml_cgraph * cgraph, const int i, ggml_cuda_hc_mix_args & args, enum ggml_op * ops) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (!(node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID && node->type == GGML_TYPE_F32 &&
        i + 5 < cgraph->n_nodes &&
        cgraph->nodes[i + 1]->op == GGML_OP_MUL && cgraph->nodes[i + 2]->op == GGML_OP_RESHAPE &&
        cgraph->nodes[i + 3]->op == GGML_OP_VIEW && cgraph->nodes[i + 4]->op == GGML_OP_CONT)) {
        return 0;
    }
    const ggml_tensor * gate  = node->src[0];
    const ggml_tensor * mul   = cgraph->nodes[i + 1];
    const ggml_tensor * view0 = cgraph->nodes[i + 3];
    const ggml_tensor * cont  = cgraph->nodes[i + 4];
    const ggml_tensor * xn    = mul->src[0] == node ? mul->src[1] : mul->src[0];

    const int64_t n_embd   = cont->ne[0];
    const int64_t n_tokens = cont->ne[1];
    const int64_t hc_dim   = mul->ne[0];
    const int     hc       = n_embd > 0 ? (int) (hc_dim / n_embd) : 0;
    const size_t  row_size = hc_dim * sizeof(float);

    auto stream_view_ok = [&](const ggml_tensor * v, int c) {
        return v->op == GGML_OP_VIEW && v->view_src == mul && v->type == GGML_TYPE_F32 &&
            v->view_offs == (size_t) c * n_embd * sizeof(float) &&
            v->ne[0] == n_embd && v->ne[1] == n_tokens && v->ne[2] == 1 && v->ne[3] == 1 &&
            v->nb[0] == sizeof(float) && v->nb[1] == row_size;
    };

    bool ok = (mul->src[0] == node || mul->src[1] == node) && xn != node &&
        mul->type == GGML_TYPE_F32 && xn->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(xn) && ggml_is_contiguous(gate) && ggml_are_same_shape(xn, gate) &&
        ggml_are_same_shape(mul, xn) && ggml_are_same_shape(mul, node) &&
        mul->ne[2] == 1 && mul->ne[3] == 1 && ggml_nrows(mul) == n_tokens &&
        hc >= 2 && hc <= 16 && hc_dim == (int64_t) hc * n_embd &&
        cgraph->nodes[i + 2]->view_src == mul && cont->src[0] == view0 && stream_view_ok(view0, 0) &&
        cont->type == GGML_TYPE_F32 && ggml_is_contiguous(cont) && cont->ne[2] == 1 && cont->ne[3] == 1;

    const int n_ops = ok ? 5 + 2 * (hc - 1) + 1 : 0;
    ok = ok && i + n_ops <= cgraph->n_nodes;
    if (!ok) {
        return 0;
    }

    ops[0] = GGML_OP_UNARY; ops[1] = GGML_OP_MUL; ops[2] = GGML_OP_RESHAPE; ops[3] = GGML_OP_VIEW; ops[4] = GGML_OP_CONT;
    const ggml_tensor * prev = cont;
    for (int c = 1; ok && c < hc; ++c) {
        const ggml_tensor * v   = cgraph->nodes[i + 5 + 2 * (c - 1)];
        const ggml_tensor * add = cgraph->nodes[i + 6 + 2 * (c - 1)];
        ok = stream_view_ok(v, c) && add->op == GGML_OP_ADD && add->type == GGML_TYPE_F32 &&
            add->src[0] == prev && add->src[1] == v && ggml_are_same_shape(add, cont);
        ops[5 + 2 * (c - 1)] = GGML_OP_VIEW;
        ops[6 + 2 * (c - 1)] = GGML_OP_ADD;
        prev = add;
    }
    ggml_tensor * scale = cgraph->nodes[i + n_ops - 1];
    ops[n_ops - 1] = GGML_OP_SCALE;
    ok = ok && scale->op == GGML_OP_SCALE && scale->src[0] == prev && scale->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(scale) && ggml_are_same_shape(scale, cont);
    if (!ok) {
        return 0;
    }

    args.xn    = xn;
    args.gate  = gate;
    args.dst   = scale;
    args.hc    = hc;
    args.scale = ggml_get_op_params_f32(scale, 0);
    args.bias  = ggml_get_op_params_f32(scale, 1);
    return n_ops;
}

static int ggml_cuda_match_idx_relu_sum(const ggml_cgraph * g, int i, ggml_cuda_idx_relu_sum_args & a) {
    if (i + 4 >= g->n_nodes) return 0;
    const ggml_tensor * relu = g->nodes[i];
    if (relu->op != GGML_OP_UNARY || ggml_get_unary_op(relu) != GGML_UNARY_OP_RELU) return 0;
    if (relu->type != GGML_TYPE_F32 || !ggml_is_contiguous(relu)) return 0;
    const ggml_tensor * src = relu->src[0];
    if (!src || src->type != GGML_TYPE_F32 || !ggml_is_contiguous(src) || !ggml_are_same_shape(src, relu)) return 0;
    const int64_t nb = relu->ne[0], H = relu->ne[1], nt = relu->ne[2], ns = relu->ne[3];
    // PaoAI (LCF F1 + Phase P21B TG-5): allow nt=1..16 (1207 MTP n=4 nt=5, DFlash2 B=8/16 nt=8/16) when TG-5 Bit 1 is active
    static const bool paoai_sum_write = getenv("PAOAI_IDX_SUM_WRITE") != nullptr && atoi(getenv("PAOAI_IDX_SUM_WRITE")) != 0;
    const bool paoai_few = (paoai_sum_write && ns == 1 && nt >= 1 && nt <= 4) ||
        ((ggml_cuda_pao_35b_p21_idx_tg_mask() & 1) != 0 && ns == 1 && nt >= 1 && nt <= 16);
    if (H < 2 || H > 32 || nb < 64 || (nt * ns < 64 && !paoai_few) || nt * ns > UINT16_MAX) return 0;
    auto is_slice = [&](const ggml_tensor * v, int64_t h) {
        return v->op == GGML_OP_VIEW && v->view_src == relu && v->type == GGML_TYPE_F32 &&
               v->ne[0] == nb && v->ne[1] == nt && v->ne[2] == ns && v->ne[3] == 1 &&
               v->nb[0] == sizeof(float) && v->nb[1] == relu->nb[2] && v->nb[2] == relu->nb[3] &&
               v->view_offs == (size_t) h * relu->nb[1];
    };
    const ggml_tensor * cont = g->nodes[i + 2];
    if (!is_slice(g->nodes[i + 1], 0) || cont->op != GGML_OP_CONT || cont->src[0] != g->nodes[i + 1]) return 0;
    const ggml_tensor * prev = cont;
    int k = i + 3;
    for (int64_t h = 1; h < H; ++h) {
        if (k + 1 >= g->n_nodes) return 0;
        const ggml_tensor * v = g->nodes[k]; const ggml_tensor * add = g->nodes[k + 1];
        if (!is_slice(v, h) || add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32) return 0;
        if (add->src[0] != prev || add->src[1] != v || !ggml_are_same_shape(add, cont) || !ggml_is_contiguous(add)) return 0;
        prev = add; k += 2;
    }
    const int count = k - i;
    if (count > 32) return 0;
    int indices[32]; ggml_op ops[32];
    for (int j = 0; j < count; ++j) { indices[j] = i + j; ops[j] = g->nodes[i + j]->op; }
    const int output = i + count - 1;
    if (!ggml_can_fuse_subgraph_ext(g, indices, count, ops, &output, 1)) return 0;
    if (src->data && prev->data) {
        const uintptr_t av = (uintptr_t) src->data, bv = (uintptr_t) prev->data;
        const bool overlap = av <= bv ? bv - av < ggml_nbytes(src) : av - bv < ggml_nbytes(prev);
        if (overlap) { return 0; }
    }
    a.score = src; a.dst = (ggml_tensor *) prev; a.heads = (int) H;
    a.vis_tails = nullptr; a.vis_starts = nullptr;
    for (auto & l : a.vis_leafs) { l = nullptr; }
    if (getenv("GGML_CUDA_DISABLE_IDX_VIS") != nullptr || ns != 1) return count;

    auto vis_reject = [&]() {
        for (auto & l : a.vis_leafs) { l = nullptr; }
        return count;
    };
    // qwen4exp_apply_compact_visibility with one sequence, emitted right after the head sum:
    //   starts = CPY(VIEW(limits) I32 [nb]) F32; tails = RESHAPE(CPY(VIEW(limits) I32 [nt]) F32, 1, nt)
    //   ADD(sum, LOG(STEP(SUB(REPEAT(tails, sum), starts))))
    // Every node between the head sum and the final ADD must belong to that chain, so skipping them is safe.
    const int last = k - 1;
    int fin = -1;
    for (int j = last + 1; j < g->n_nodes && j <= last + 14; ++j) {
        const ggml_tensor * n = g->nodes[j];
        if (n->op == GGML_OP_ADD && n->src[0] == prev) { fin = j; break; }
    }
    if (fin < 0) return vis_reject();
    const ggml_tensor * add = g->nodes[fin];
    const ggml_tensor * lg  = add->src[1];
    auto is_unary = [](const ggml_tensor * t, ggml_unary_op op) {
        return t && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
    };
    if (add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) || !ggml_are_same_shape(add, prev)) return vis_reject();
    if (!lg || lg->op != GGML_OP_LOG || lg->type != GGML_TYPE_F32 || !ggml_is_contiguous(lg) || !ggml_are_same_shape(lg, prev)) return vis_reject();
    const ggml_tensor * st = lg->src[0];
    if (!is_unary(st, GGML_UNARY_OP_STEP) || !ggml_are_same_shape(st, prev)) return vis_reject();
    const ggml_tensor * sb = st->src[0];
    if (!sb || sb->op != GGML_OP_SUB || sb->type != GGML_TYPE_F32 || !ggml_is_contiguous(sb) || !ggml_are_same_shape(sb, prev)) return vis_reject();
    const ggml_tensor * rp = sb->src[0];
    const ggml_tensor * c1 = sb->src[1];
    if (!rp || rp->op != GGML_OP_REPEAT || rp->type != GGML_TYPE_F32 || !ggml_is_contiguous(rp) || !ggml_are_same_shape(rp, prev)) return vis_reject();
    auto is_i32_cast = [](const ggml_tensor * c, int64_t n) {
        return c && c->op == GGML_OP_CPY && c->type == GGML_TYPE_F32 && ggml_is_contiguous(c) && ggml_nelements(c) == n &&
               c->src[0] && c->src[0]->type == GGML_TYPE_I32 && ggml_is_contiguous(c->src[0]) &&
               ggml_nelements(c->src[0]) == n;
    };
    // starts: [nb] broadcast over the queries
    if (!is_i32_cast(c1, nb) || c1->ne[0] != nb) return vis_reject();
    const ggml_tensor * tr = rp->src[0];
    const ggml_tensor * c2 = tr;
    if (tr && tr->op == GGML_OP_RESHAPE) { c2 = tr->src[0]; }
    if (!tr || tr->ne[0] != 1 || tr->ne[1] != nt || ggml_nelements(tr) != nt || !is_i32_cast(c2, nt)) return vis_reject();

    // the chain, and nothing else, sits between the head sum and the final ADD
    const ggml_tensor * chain[10] = { c1->src[0], c1, c2->src[0], c2, tr, rp, sb, st, lg, add };
    // The limits views and their I32->F32 casts read a graph input, which ggml_can_fuse_subgraph_ext rejects as an
    // external view source (and the cast self-reference would skew its use count), so they are checked here: each
    // must be read only by its successor in the chain. The fused kernel reads the limits input directly. The tails
    // RESHAPE is a view of its cast and is checked the same way. When the scheduler copies the limits views to the
    // device as split inputs, the casts read those copies (leafs) and the original VIEW nodes stay in the range
    // unused; a view computes nothing, so skipping one is harmless whoever reads it.
    const ggml_tensor * leafs[5] = { c1->src[0], c1, c2->src[0], c2, tr };
    const ggml_tensor * users[5] = { c1, sb, c2, tr, rp };
    int indices2[32]; ggml_op ops2[32];
    int count2 = 0;
    int n_manual = 0;
    bool seen[5] = {};
    for (int j = i; j <= fin; ++j) {
        const ggml_tensor * n = g->nodes[j];
        if (j > last) {
            int leaf = -1;
            for (int l = 0; l < 5; ++l) { if (leafs[l] == n) leaf = l; }
            bool member = leaf >= 0;
            for (const ggml_tensor * c : chain) { member = member || c == n; }
            if (!member) {
                if (n->op != GGML_OP_VIEW && n->op != GGML_OP_RESHAPE && n->op != GGML_OP_PERMUTE &&
                    n->op != GGML_OP_TRANSPOSE && n->op != GGML_OP_NONE) return vis_reject();
                if (n_manual >= 16) return vis_reject();
                a.vis_leafs[n_manual++] = n;
                continue;
            }
            if (leaf >= 0) {
                if (n->flags & GGML_TENSOR_FLAG_OUTPUT) return vis_reject();
                if (ggml_node_get_use_count(g, j) != 1 + (n->src[1] == n ? 1 : 0)) return vis_reject();
                int refs = 0;
                for (int s2 = 0; s2 < GGML_MAX_SRC; ++s2) { if (users[leaf]->src[s2] == n) ++refs; }
                if (refs != 1) return vis_reject();
                if (n_manual >= 16) return vis_reject();
                a.vis_leafs[n_manual++] = n;
                seen[leaf] = true;
                continue;
            }
        }
        if (count2 >= 32) return vis_reject();
        indices2[count2] = j; ops2[count2] = n->op; ++count2;
    }
    // the casts and the tails RESHAPE must be nodes of the skipped range; the limits views may instead be leafs
    // (device copies of split inputs), which are ready before the range starts
    if (!seen[1] || !seen[3] || !seen[4] || tr == c2) return vis_reject();
    for (int l : { 0, 2 }) {
        if (!seen[l]) {
            for (int j = i; j < g->n_nodes; ++j) { if (g->nodes[j] == leafs[l]) return vis_reject(); }
        }
    }
    if (!ggml_can_fuse_subgraph_ext(g, indices2, count2, ops2, &fin, 1)) {
        for (auto & l : a.vis_leafs) { l = nullptr; }
        return vis_reject();
    }
    count2 = fin - i + 1;   // nodes skipped: every node from the RELU to the final ADD
    // the fused kernel reads the scores and the limits while it writes the result
    for (const ggml_tensor * in : { src, (const ggml_tensor *) c1->src[0], (const ggml_tensor *) c2->src[0] }) {
        if (in->data && add->data) {
            const uintptr_t av = (uintptr_t) in->data, bv = (uintptr_t) add->data;
            const bool overlap = av <= bv ? bv - av < ggml_nbytes(in) : av - bv < ggml_nbytes(add);
            if (overlap) { return vis_reject(); }
        }
    }
    a.dst = (ggml_tensor *) add;
    a.vis_starts = c1->src[0];
    a.vis_tails  = c2->src[0];
    return count2;
}

// MUL_MAT(keys F32, q) -> RESHAPE [M, 4, nq] -> RELU/head sum (+ visibility): the scorer writes the summed scores
static int ggml_cuda_match_idx_gemm(ggml_backend_cuda_context & ctx, const ggml_cgraph * g, int i, ggml_cuda_idx_relu_sum_args & a) {
    if (getenv("GGML_CUDA_DISABLE_IDX_GEMM") != nullptr || i + 3 >= g->n_nodes) return 0;
    const ggml_tensor * mm = g->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT || mm->src[2] != nullptr || mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm)) return 0;
    const ggml_tensor * rs = g->nodes[i + 1];
    if (rs->op != GGML_OP_RESHAPE || rs->src[0] != mm || rs->ne[0] != mm->ne[0] || rs->ne[1] != 4 || rs->ne[3] != 1 ||
        rs->ne[1] * rs->ne[2] != mm->ne[1] * mm->ne[2] * mm->ne[3]) return 0;
    const ggml_tensor * relu = g->nodes[i + 2];
    if (relu->op != GGML_OP_UNARY || ggml_get_unary_op(relu) != GGML_UNARY_OP_RELU || relu->src[0] != rs) return 0;
    const int c = ggml_cuda_match_idx_relu_sum(g, i + 2, a);
    if (c <= 0 || a.score != rs || a.heads != 4) return 0;
    if (!ggml_cuda_mmb_idx_score_supported(ctx, mm->src[0], mm->src[1], mm, a.heads)) return 0;
    const int count = c + 2;
    const int output = i + count - 1;
    if (g->nodes[output] != a.dst) return 0;
    int indices[32]; ggml_op ops[32];
    int n = 0;
    for (int j = i; j <= output; ++j) {
        const ggml_tensor * node = g->nodes[j];
        bool checked = false;
        for (const ggml_tensor * l : a.vis_leafs) { checked = checked || (l && l == node); }
        if (checked) continue;
        if (n >= 32) return 0;
        indices[n] = j; ops[n] = node->op; ++n;
    }
    if (!ggml_can_fuse_subgraph_ext(g, indices, n, ops, &output, 1)) return 0;
    for (const ggml_tensor * in : { (const ggml_tensor *) mm->src[0], (const ggml_tensor *) mm->src[1], a.vis_tails, a.vis_starts }) {
        if (in && in->data && a.dst->data) {
            const uintptr_t av = (uintptr_t) in->data, bv = (uintptr_t) a.dst->data;
            const bool overlap = av <= bv ? bv - av < ggml_nbytes(in) : av - bv < ggml_nbytes(a.dst);
            if (overlap) { return 0; }
        }
    }
    return count;
}

// hc_mix match plus the fusion-closure check, as one call
static int ggml_cuda_hc_mix_closed(const ggml_cgraph * graph, int index, ggml_cuda_hc_mix_args & args) {
    ggml_op ops[36];
    const int count = ggml_cuda_match_hc_mix(graph, index, args, ops);
    if (count == 0) { return 0; }
    int indices[36];
    for (int j = 0; j < count; ++j) { indices[j] = index + j; }
    const int output = index + count - 1;
    return ggml_can_fuse_subgraph_ext(graph, indices, count, ops, &output, 1) ? count : 0;
}

static int ggml_cuda_match_hc_combine_norm(ggml_cgraph * cgraph, int i,
        ggml_cuda_hc_combine_norm_args & args, int warp_size, bool check_alias) {
    ggml_tensor * node = cgraph->nodes[i];
    args.single_block = false;
    if (node->op == GGML_OP_SCALE && node->type == GGML_TYPE_F32 && i + 8 < cgraph->n_nodes &&
        cgraph->nodes[i + 1]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID &&
        cgraph->nodes[i + 1]->src[0] == node &&
        cgraph->nodes[i + 2]->op == GGML_OP_SCALE && cgraph->nodes[i + 2]->src[0] == cgraph->nodes[i + 1]) {
        const ggml_tensor * scale1 = node;
        const ggml_tensor * scale2 = cgraph->nodes[i + 2];
        const ggml_tensor * inject = scale1->src[0];

        int j = i + 3;
        while (j < cgraph->n_nodes && j < i + 7 && ggml_cuda_is_view_or_noop(cgraph->nodes[j]) && !ggml_is_empty(cgraph->nodes[j])) {
            j++;
        }

        if (j + 4 < cgraph->n_nodes &&
            cgraph->nodes[j]->op == GGML_OP_REPEAT && cgraph->nodes[j + 1]->op == GGML_OP_MUL && cgraph->nodes[j + 2]->op == GGML_OP_ADD &&
            cgraph->nodes[j + 3]->op == GGML_OP_RMS_NORM && cgraph->nodes[j + 4]->op == GGML_OP_MUL) {
            const ggml_tensor * repeat = cgraph->nodes[j];
            const ggml_tensor * mul    = cgraph->nodes[j + 1];
            ggml_tensor *       add    = cgraph->nodes[j + 2];
            const ggml_tensor * rms    = cgraph->nodes[j + 3];
            ggml_tensor *       mulg   = cgraph->nodes[j + 4];
            const ggml_tensor * b      = repeat->src[0];
            const ggml_tensor * w      = mul->src[0] == repeat ? mul->src[1] : mul->src[0];
            const ggml_tensor * res    = add->src[0] == mul ? add->src[1] : add->src[0];
            const ggml_tensor * gamma  = mulg->src[0] == rms ? mulg->src[1] : mulg->src[0];

            const int64_t n_embd = add->ne[0];
            const int64_t hc     = add->ne[1];
            const int64_t n_tok  = add->ne[2];

            const bool w_ok = (w == scale2 || (ggml_cuda_is_view_or_noop(w) && w->view_src == scale2)) &&
                w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && ggml_nelements(w) == hc * n_tok && w->ne[0] == 1 && w->ne[1] == hc;
            const bool b_ok = b->type == GGML_TYPE_F32 && ggml_is_contiguous(b) && ggml_nelements(b) == n_embd * n_tok &&
                b->ne[0] == n_embd && b->ne[1] == 1;
            const bool ok = add->ne[3] == 1 && n_tok <= 65535 &&
                inject->type == GGML_TYPE_F32 && ggml_is_contiguous(inject) && ggml_nelements(inject) == hc * n_tok &&
                ggml_nrows(inject) == n_tok &&
                ggml_are_same_shape(scale1, inject) && ggml_are_same_shape(scale2, inject) &&
                (mul->src[0] == repeat || mul->src[1] == repeat) && w != repeat &&
                (add->src[0] == mul || add->src[1] == mul) && res != mul &&
                rms->src[0] == add && (mulg->src[0] == rms || mulg->src[1] == rms) && gamma != rms &&
                scale2->type == GGML_TYPE_F32 && repeat->type == GGML_TYPE_F32 &&
                mul->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 && res->type == GGML_TYPE_F32 &&
                rms->type == GGML_TYPE_F32 && mulg->type == GGML_TYPE_F32 && gamma->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(repeat, add) && ggml_are_same_shape(mul, add) && ggml_are_same_shape(res, add) &&
                ggml_are_same_shape(rms, add) && ggml_are_same_shape(mulg, add) &&
                ggml_is_contiguous(res) && ggml_is_contiguous(add) && ggml_is_contiguous(mulg) && ggml_is_contiguous(gamma) &&
                ggml_nelements(gamma) == n_embd * hc && gamma->ne[0] == n_embd && gamma->ne[1] == hc && w_ok && b_ok;

            if (ok) {
                args.inject    = inject;
                args.residual  = res;
                args.block_out = b;
                args.gamma     = gamma;
                args.out_res   = add;
                args.out_xn    = mulg;
                args.s1        = ggml_get_op_params_f32(scale1, 0);
                args.b1        = ggml_get_op_params_f32(scale1, 1);
                args.s2        = ggml_get_op_params_f32(scale2, 0);
                args.b2        = ggml_get_op_params_f32(scale2, 1);
                memcpy(&args.eps, rms->op_params, sizeof(float));

                int k_inj = -1;
                args.w_inject   = nullptr;
                args.out_inject = nullptr;
                if (hc == 4 && n_tok >= 512) {
                    int k = j + 5;
                    while (k < cgraph->n_nodes && k < j + 9 && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                        k++;
                    }
                    ggml_tensor * mm = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
                    const ggml_tensor * wi = mm ? mm->src[0] : nullptr;
                    const ggml_tensor * xi = mm ? mm->src[1] : nullptr;
                    if (mm && mm->op == GGML_OP_MUL_MAT && (mm->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                        (xi == mulg || (xi->view_src == mulg && xi->view_offs == 0)) && ggml_is_contiguous(xi) &&
                        wi->op == GGML_OP_NONE && wi->type == GGML_TYPE_F32 && ggml_is_contiguous(wi) &&
                        wi->ne[0] == n_embd * hc && wi->ne[1] == hc && wi->ne[2] == 1 && wi->ne[3] == 1 &&
                        mm->type == GGML_TYPE_F32 && ggml_is_contiguous(mm) &&
                        mm->ne[0] == hc && mm->ne[1] == n_tok && mm->ne[2] == 1 && mm->ne[3] == 1) {
                        k_inj = k;
                        args.w_inject   = wi;
                        args.out_inject = mm;
                    }
                }

                bool alias_ok = true;
                if (check_alias) {
                    // every block reads block_out and inject and writes its own stream of both outputs: the outputs
                    // must not overlap those, and the residual may only alias the first output in place
                    auto overlap = [](const ggml_tensor * p, const ggml_tensor * q) {
                        const uintptr_t p0 = (uintptr_t) p->data, p1 = p0 + ggml_backend_buft_get_alloc_size(p->buffer->buft, p);
                        const uintptr_t q0 = (uintptr_t) q->data, q1 = q0 + ggml_backend_buft_get_alloc_size(q->buffer->buft, q);
                        return p0 < q1 && q0 < p1;
                    };
                    if (overlap(add, gamma) || overlap(mulg, gamma)) {
                        return 0;
                    }
                    const bool res_inplace = res->data == add->data && ggml_are_same_layout(res, add);
                    alias_ok = !overlap(add, b) && !overlap(add, inject) && (res_inplace || !overlap(add, res)) &&
                        !overlap(mulg, b) && !overlap(mulg, inject) && !overlap(mulg, res) && !overlap(mulg, add);
                    if (k_inj >= 0) {
                        const ggml_tensor * mm = args.out_inject;
                        if (overlap(mm, add) || overlap(mm, mulg) || overlap(mm, res) || overlap(mm, b) ||
                            overlap(mm, inject) || overlap(mm, gamma) || overlap(mm, args.w_inject)) {
                            k_inj = -1;
                            args.w_inject   = nullptr;
                            args.out_inject = nullptr;
                        }
                    }
                    // The single-block kernel reads aliased inputs before writing either output.
                    if (!alias_ok && n_tok == 1 && hc <= 4) {
                        args.single_block = true;
                        alias_ok = true;
                    }
                }

                int          idxs[16];
                enum ggml_op ops[16];
                int          count = 0;
                const int    last  = k_inj >= 0 ? k_inj : j + 4;
                for (int k = i; k <= last; ++k) {
                    const ggml_tensor * n = cgraph->nodes[k];
                    if (ggml_cuda_is_view_or_noop(n) && n->view_src != scale2) {
                        continue;
                    }
                    idxs[count] = k;
                    ops[count]  = n->op;
                    count++;
                }
                const int out_nodes[] = { j + 2, j + 4, k_inj };
                if (alias_ok && ggml_cuda_hc_combine_norm_supported(args, warp_size) &&
                    ggml_can_fuse_subgraph_ext(cgraph, idxs, count, ops, out_nodes, k_inj >= 0 ? 3 : 2)) {
                    return last - i;
                }
                if (k_inj >= 0) {
                    args.w_inject   = nullptr;
                    args.out_inject = nullptr;
                    const int out_nodes2[] = { j + 2, j + 4 };
                    count = 0;
                    for (int k = i; k <= j + 4; ++k) {
                        const ggml_tensor * n = cgraph->nodes[k];
                        if (ggml_cuda_is_view_or_noop(n) && n->view_src != scale2) {
                            continue;
                        }
                        idxs[count] = k;
                        ops[count]  = n->op;
                        count++;
                    }
                    if (alias_ok && ggml_cuda_hc_combine_norm_supported(args, warp_size) &&
                        ggml_can_fuse_subgraph_ext(cgraph, idxs, count, ops, out_nodes2, 2)) {
                        return j + 4 - i;
                    }
                }
            }
        }
    }

    return 0;
}

// QSA indexer key pooling: get_rows(k, member_rows) -> reshape [128, 4, n_blocks, n_stream] -> four contiguous
// stream slices added in order -> scale 1/4. One kernel reads the four member rows and writes the mean.
struct ggml_cuda_get_rows_mean4_match {
    const ggml_tensor * src = nullptr;
    const ggml_tensor * ids = nullptr;
    ggml_tensor * dst = nullptr;
    int node_count = 14;
};

static bool ggml_cuda_match_get_rows_mean4(
        const ggml_cgraph * graph, int i, ggml_cuda_get_rows_mean4_match & match) {
    if (i < 0 || i + match.node_count > graph->n_nodes || graph->nodes[i]->op != GGML_OP_GET_ROWS) {
        return false;
    }
    if (!ggml_can_fuse_subgraph(graph, i,
            { GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
              GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_ADD,
              GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_ADD, GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_ADD,
              GGML_OP_SCALE }, { i + 13 })) {
        return false;
    }
    const ggml_tensor * rows = graph->nodes[i];
    const ggml_tensor * src = rows->src[0];
    const ggml_tensor * ids = rows->src[1];
    const ggml_tensor * members = graph->nodes[i+1];
    ggml_tensor * dst = graph->nodes[i+13];
    if ((src->type != GGML_TYPE_F16 && src->type != GGML_TYPE_F32) || ids->type != GGML_TYPE_I32 ||
            src->ne[0] != 128 || src->ne[1] <= 0 || src->ne[2] <= 0 || src->nb[0] != ggml_type_size(src->type) || src->ne[3] != 1 ||
            ids->nb[0] != sizeof(int32_t) || ids->ne[0] <= 0 || ids->ne[0] % 4 != 0 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            ids->ne[1] != src->ne[2] || ids->ne[1] > 65535 || ids->ne[0]/4 > INT32_MAX) {
        return false;
    }
    if (members->src[0] != rows || members->ne[0] != 128 || members->ne[1] != 4 ||
            members->ne[2] != ids->ne[0]/4 || members->ne[3] != ids->ne[1] ||
            !ggml_is_contiguous(members)) {
        return false;
    }
    for (int n = 0; n < match.node_count; ++n) {
        if (graph->nodes[i+n]->type != GGML_TYPE_F32) {
            return false;
        }
    }
    const int offsets[4] = { 2, 4, 7, 10 };
    const ggml_tensor * sum = nullptr;
    for (int n = 0; n < 4; ++n) {
        const ggml_tensor * view = graph->nodes[i+offsets[n]];
        const ggml_tensor * copy = graph->nodes[i+offsets[n]+1];
        if (view->src[0] != members || view->ne[0] != 128 || view->ne[1] != members->ne[2] ||
                view->ne[2] != members->ne[3] || view->ne[3] != 1 || view->nb[0] != sizeof(float) ||
                view->nb[1] != members->nb[2] || view->nb[2] != members->nb[3] ||
                view->view_offs != members->view_offs + n*members->nb[1] ||
                copy->src[0] != view || !ggml_are_same_shape(copy, view) || !ggml_is_contiguous(copy)) {
            return false;
        }
        if (n == 0) {
            sum = copy;
        } else {
            const ggml_tensor * add = graph->nodes[i+offsets[n]+2];
            if (add->src[0] != sum || add->src[1] != copy || !ggml_are_same_shape(add, copy)) {
                return false;
            }
            sum = add;
        }
    }
    if (dst->src[0] != sum || !ggml_are_same_shape(dst, sum) || !ggml_is_contiguous(dst) ||
            ggml_get_op_params_f32(dst, 0) != 0.25f || ggml_get_op_params_f32(dst, 1) != 0.0f) {
        return false;
    }
    match.src = src;
    match.ids = ids;
    match.dst = dst;
    return true;
}

static bool ggml_cuda_mean4_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const uintptr_t av = (uintptr_t) a->data;
    const uintptr_t bv = (uintptr_t) b->data;
    return av <= bv ? bv-av < ggml_nbytes(a) : av-bv < ggml_nbytes(b);
}

// QSA complete-block selection (qwen4exp_select_complete_blocks): top-512 blocks -> ascending order -> cells with
// validity -> concat tail, as one kernel. Matches the 20/21-node subgraph the builder emits for 512 blocks / 2051 cells.
static int ggml_cuda_match_qsa_expand(const ggml_cgraph * graph, int first, ggml_cuda_qsa_expand_args & args) {
    if (first + 19 >= graph->n_nodes) return 0;
    if (graph->nodes[first]->op != GGML_OP_CONT || !graph->nodes[first]->src[0] || graph->nodes[first]->src[0]->op != GGML_OP_TOP_K) return 0;
    static const bool debug = getenv("GGML_QSA_EXPAND_DEBUG") != nullptr;
    static int debug_left = 3;
    auto reject = [&](int line) {
        if (debug && debug_left-- > 0) {
            fprintf(stderr, "qsa_expand: reject at line %d, node %d (%s)\n", line, first, graph->nodes[first]->name);
            for (int j = 0; j < 22 && first + j < graph->n_nodes; ++j) {
                const ggml_tensor * t = graph->nodes[first + j];
                fprintf(stderr, "  [%2d] %-10s %-6s [%lld,%lld,%lld,%lld] %s\n", j, ggml_op_name(t->op), ggml_type_name(t->type),
                        (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], t->name);
            }
        }
        return 0;
    };
    const ggml_op expected[] = {GGML_OP_CONT, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_ARGSORT,
        GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_RESHAPE, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
        GGML_OP_CPY, GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE, GGML_OP_UNARY,
        GGML_OP_MUL, GGML_OP_SCALE, GGML_OP_CPY, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CONCAT};
    const ggml_tensor * n[21];
    for (int j = 0; j < 19; ++j) {
        n[j] = graph->nodes[first+j];
        if (n[j]->op != expected[j]) return reject(__LINE__);
    }
    // the tail may arrive through a view (a strip of the tail input) or a reshape of the whole input
    const bool tail_view = graph->nodes[first+19]->op == GGML_OP_VIEW || graph->nodes[first+19]->op == GGML_OP_RESHAPE;
    const int node_count = tail_view ? 21 : 20;
    if (first + node_count > graph->n_nodes) return reject(__LINE__);
    n[20] = graph->nodes[first+node_count-1];
    if (n[20]->op != GGML_OP_CONCAT) return reject(__LINE__);
    // the tail the concat reads: the scheduler may substitute an input copy for the graph's own view node (the tail
    // indices are a host input), so take the concat's actual source rather than nodes[first+19]
    n[19] = n[20]->src[1];
    if (!n[19]) return reject(__LINE__);
    auto source = [&](int node, int src, int producer) { return n[node]->src[src] == n[producer]; };
    for (const auto & edge : {std::array<int,3>{1,0,0}, {2,0,0}, {3,0,2}, {4,0,1}, {4,1,3},
            {5,0,4}, {6,0,5}, {7,1,6}, {8,0,7}, {9,0,8}, {10,0,9}, {12,0,11}, {12,1,5},
            {13,0,12}, {14,0,13}, {15,0,10}, {15,1,14}, {16,0,15}, {17,0,16}, {18,0,17},
            {20,0,18}}) {
        if (!source(edge[0], edge[1], edge[2])) { if (debug) fprintf(stderr, "qsa_expand: edge n[%d]->src[%d] != n[%d] (is %s)\n", edge[0], edge[1], edge[2], n[edge[0]]->src[edge[1]] ? n[edge[0]]->src[edge[1]]->name : "null"); return reject(__LINE__); }
    }
    const auto * blocks = n[0]->src[0];
    const auto * scores = n[11]->src[0];
    const auto * cells = n[7]->src[0];
    const auto * tail = n[19];
    if (!blocks || !scores || !cells || blocks->op != GGML_OP_TOP_K || blocks->src[0] != scores ||
            blocks->type != GGML_TYPE_I32 || scores->type != GGML_TYPE_F32 || cells->type != GGML_TYPE_I32 ||
            tail->type != GGML_TYPE_I32 || n[20]->type != GGML_TYPE_I32 ||
            ggml_get_op_params_i32(n[3],0) != GGML_SORT_ORDER_ASC ||
            ggml_get_unary_op(n[14]) != GGML_UNARY_OP_STEP || ggml_get_op_params_i32(n[20],0) != 0) return reject(__LINE__);
    auto shape = [](const ggml_tensor * t, int64_t a, int64_t b, int64_t c=1, int64_t d=1) {
        return t->ne[0]==a && t->ne[1]==b && t->ne[2]==c && t->ne[3]==d;
    };
    const int64_t nq = blocks->ne[1], nb = scores->ne[0];
    if (nq < 1 || nq > INT_MAX || nb < 512 || nb > 16777216 ||
            !shape(blocks,512,nq) || !shape(scores,nb,nq) || !shape(cells,4,nb) || !shape(tail,3,nq) ||
            !shape(n[0],512,nq) || !shape(n[1],1,512,nq) || !shape(n[2],512,nq) ||
            !shape(n[3],512,nq) || !shape(n[4],1,512,nq) || !shape(n[5],512,nq) ||
            !shape(n[6],512*nq,1) || !shape(n[7],4,512*nq) || !shape(n[8],4,512,nq) ||
            !shape(n[9],4,512,nq) || !shape(n[10],4,512,nq) || !shape(n[11],1,nb,nq) ||
            !shape(n[12],1,512,nq) || !shape(n[13],1,512,nq) || !shape(n[14],1,512,nq) ||
            !shape(n[15],4,512,nq) || !shape(n[16],4,512,nq) || !shape(n[17],4,512,nq) ||
            !shape(n[18],2048,nq) || !shape(n[20],2051,nq)) return reject(__LINE__);
    for (int j : {2,9,10,11,12,13,14,15,16}) if (n[j]->type != GGML_TYPE_F32) return reject(__LINE__);
    for (int j : {0,1,3,4,5,6,7,8,17,18,19,20}) if (n[j]->type != GGML_TYPE_I32) return reject(__LINE__);
    for (int j : {10,13,16}) {
        if (ggml_get_op_params_f32(n[j],0) != 1.0f || ggml_get_op_params_f32(n[j],1) != (j==16 ? -1.0f : 1.0f)) return reject(__LINE__);
    }
    for (const auto * t : {blocks,scores,cells,tail,n[20]}) {
        if (!ggml_is_contiguous(t) || t->nb[0] != 4) return reject(__LINE__);
    }
    if (n[1]->view_offs != 0 || n[11]->view_offs != 0 ||
            n[1]->nb[1] != 4 || n[1]->nb[2] != size_t(512)*4 ||
            n[11]->nb[1] != 4 || n[11]->nb[2] != size_t(nb)*4) return reject(__LINE__);
    int indices[21], count=0; ggml_op ops[21];
    for (int j=0;j<node_count;++j) {
        if (j==11 || (tail_view && j==19)) continue;
        indices[count]=first+j;ops[count++]=graph->nodes[first+j]->op;
    }
    const int outputs[] = {first+2,first+9,first+17,first+18,first+node_count-1};
    if (!ggml_can_fuse_subgraph_ext(graph, indices, count, ops, outputs, 5)) return reject(__LINE__);
    args = {blocks,scores,cells,tail,graph->nodes[first+2],graph->nodes[first+9],graph->nodes[first+17],graph->nodes[first+node_count-1]};
    return node_count-1;
}

static bool ggml_cuda_qsa_expand_alias_ok(const ggml_cuda_qsa_expand_args & args) {
    const ggml_tensor * outputs[] = {args.cast_blocks,args.cast_cells,args.expanded,args.output};
    for (int i=0;i<4;++i) {
        for (const auto * input : {args.blocks,args.scores,args.cells,args.tail}) {
            if (ggml_cuda_mean4_ranges_overlap(input,outputs[i])) return false;
        }
        for (int j=0;j<i;++j) if (ggml_cuda_mean4_ranges_overlap(outputs[i],outputs[j])) return false;
    }
    return true;
}

// true when the BF16 WMMA GEMM would take this MUL_MAT / MUL_MAT_ID, so MMQ-based fusions leave it alone
static bool ggml_cuda_mmb_claims(ggml_backend_cuda_context & ctx, const ggml_tensor * t) {
    if (!t || !t->src[0] || !t->src[1]) {
        return false;
    }
    if (t->op == GGML_OP_MUL_MAT_ID) {
        return t->src[2] && ggml_cuda_mmb_supported_mmid(ctx, t->src[0], t->src[1], t->src[2], t);
    }
    return t->op == GGML_OP_MUL_MAT && ggml_cuda_mmb_supported_mm(ctx, t->src[0], t->src[1], t);
}

// ggml_cuda_try_fuse: node i was computed on its own and no later node is skipped
static constexpr int GGML_CUDA_FUSED_SELF = -1;

// Returns a BF16 cache entry for the producer of t to fill when the next node that computes anything is an MMB GEMM reading t, else nullptr.
static uint16_t * ggml_cuda_bf16_for_mmb_reader(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i_last,
        const ggml_tensor * t) {
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        return nullptr;
    }
    for (int k = i_last + 1; k < cgraph->n_nodes && k <= i_last + 4; ++k) {
        ggml_tensor * n = cgraph->nodes[k];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        const ggml_tensor * x = n->src[1];
        if (n->op == GGML_OP_MUL_MAT && x && (x == t || (x->view_src == t && x->view_offs == 0)) && ggml_is_contiguous(x) &&
            ggml_nelements(x) == ggml_nelements(t) && ggml_cuda_mmb_supported_mm(ctx, n->src[0], x, n)) {
            return ggml_cuda_mmb_cache_produce(ctx, x, (size_t) ggml_nelements(x));
        }
        return nullptr;
    }
    return nullptr;
}

// PaoAI (Mini-spec JY, roadmap § 6l-E.19.23): F1's f16 input entry for the producer of t to fill when the next node that computes
// anything is a ROCmFP4 matrix F1 takes, reading t (GGML_CUDA_ROCMFP4_IN16 on), else nullptr; skip_f32 = t carries the 16-bit-only
// mark (every reader of t takes the f16 copy), so the producer leaves t's F32 data unwritten
static uint16_t * ggml_cuda_f16_for_rf4_reader(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i_last,
        const ggml_tensor * t, bool & skip_f32) {
    skip_f32 = false;
    if (!ggml_cuda_rf4_in16() || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        return nullptr;
    }
    for (int k = i_last + 1; k < cgraph->n_nodes && k <= i_last + 4; ++k) {
        ggml_tensor * n = cgraph->nodes[k];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        const ggml_tensor * x = n->src[1];
        if (n->op == GGML_OP_MUL_MAT && x && (x == t || (x->view_src == t && x->view_offs == 0)) && ggml_is_contiguous(x) &&
            ggml_nelements(x) == ggml_nelements(t) && ggml_cuda_mmb_rf4_supported(ctx, n->src[0], x, n)) {
            skip_f32 = ggml_cuda_mmb_is_bf16_only(ctx, t);
            return ggml_cuda_rf4_f16_produce(ctx, t, (size_t) ggml_nelements(t), skip_f32);
        }
        return nullptr;
    }
    return nullptr;
}

// qwen4exp chunked Gated DeltaNet prefill: the q/k L2 norms RMS_NORM(x, eps/n) -> SCALE(s) (x2) at node i whose only
// reader is a chunk-eligible GATED_DELTA_NET. Returns the index of the last matched node (-1: no match) and the GDN index,
// the raw q/k views, eps (n * eps/n) and the factor s*sqrt(n) of x * s*sqrt(n) * rsqrt(sum(x^2) + eps).
static int ggml_cuda_gdn_qk_norm_match(const ggml_cgraph * cgraph, const int i, int & ig, const ggml_tensor *& q_raw,
        const ggml_tensor *& k_raw, float & eps, float & mul) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_RMS_NORM) {
        return -1;
    }
    auto next_compute = [&](int k) {
        while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
            k++;
        }
        return k;
    };
    const int iq_s = next_compute(i + 1);
    const int ik_n = iq_s < cgraph->n_nodes ? next_compute(iq_s + 1) : cgraph->n_nodes;
    const int ik_s = ik_n < cgraph->n_nodes ? next_compute(ik_n + 1) : cgraph->n_nodes;
    if (ik_s >= cgraph->n_nodes) {
        return -1;
    }
    const ggml_tensor * qs = cgraph->nodes[iq_s];
    const ggml_tensor * kn = cgraph->nodes[ik_n];
    const ggml_tensor * ks = cgraph->nodes[ik_s];
    q_raw = node->src[0];
    k_raw = kn->src[0];
    bool ok = qs->op == GGML_OP_SCALE && qs->src[0] == node && kn->op == GGML_OP_RMS_NORM && ks->op == GGML_OP_SCALE &&
        ks->src[0] == kn && q_raw && k_raw && node->ne[0] == 128 && q_raw->type == GGML_TYPE_F32 &&
        node->type == GGML_TYPE_F32 && qs->type == GGML_TYPE_F32 && ks->type == GGML_TYPE_F32 &&
        ggml_are_same_shape(q_raw, k_raw) &&
        ggml_get_op_params_f32(node, 0) == ggml_get_op_params_f32(kn, 0) &&
        ggml_get_op_params_f32(qs, 0) == ggml_get_op_params_f32(ks, 0) &&
        ggml_get_op_params_f32(qs, 1) == 0.0f && ggml_get_op_params_f32(ks, 1) == 0.0f;
    ig = -1;
    for (int k = ik_s + 1; ok && k < cgraph->n_nodes && k <= ik_s + 24; ++k) {
        const ggml_tensor * g = cgraph->nodes[k];
        if (g->op == GGML_OP_GATED_DELTA_NET && g->src[0] == qs && g->src[1] == ks) {
            ig = k;
            break;
        }
    }
    ok = ok && ig > 0 &&
        ggml_node_get_use_count(cgraph, i) == 1 && ggml_node_get_use_count(cgraph, iq_s) == 1 &&
        ggml_node_get_use_count(cgraph, ik_n) == 1 && ggml_node_get_use_count(cgraph, ik_s) == 1 &&
        ((node->flags | qs->flags | kn->flags | ks->flags) & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        ggml_cuda_gdn_chunk_eligible(cgraph->nodes[ig], q_raw, k_raw);
    if (!ok) {
        return -1;
    }
    const float n = (float) node->ne[0];
    eps = ggml_get_op_params_f32(node, 0) * n;
    mul = ggml_get_op_params_f32(qs, 0) * sqrtf(n);
    return ik_s;
}

// shared-expert merge after the MoE weighted reduction `red`: SIGMOID(gate [1, T]) -> MUL(shexp, .) -> ADD(red, .).
// One predicate for the fusion in ggml_cuda_try_fuse and the reorder in graph_optimize, so nodes are only moved
// when the fusion can fire (use counts are checked by each caller).
static bool ggml_cuda_moe_sgma_enabled() {
    static const bool on = getenv("GGML_CUDA_DISABLE_MOE_SGMA") == nullptr && getenv("GGML_CUDA_DISABLE_SGMA") == nullptr &&
        !(getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION")));
    return on;
}

static bool ggml_cuda_moe_sgma_tail(const ggml_cuda_moe_weighted_reduction_match & m, const ggml_tensor * sig,
                                    const ggml_tensor * mul, const ggml_tensor * add) {
    const ggml_tensor * red = m.dst;
    return sig->op == GGML_OP_UNARY && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID && sig->ne[0] == 1 &&
        mul->op == GGML_OP_MUL && mul->src[1] == sig && add->op == GGML_OP_ADD &&
        ((add->src[0] == mul && add->src[1] == red) || (add->src[1] == mul && add->src[0] == red)) &&
        ggml_are_same_shape(mul->src[0], add) && ggml_are_same_shape(red, add) && ggml_nrows(add) == ggml_nelements(sig) &&
        (sig->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && (mul->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        (red->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        ggml_cuda_moe_weighted_reduction_sgma_supported(m.experts, m.expert_scale, m.weights, sig->src[0], mul->src[0], add);
}

// chains already computed by an earlier fused kernel (the chunked GDN writes its gated output norm itself). PaoAI (Mini-spec L4):
// at file scope (it was a static inside ggml_cuda_try_fuse) so that L4-Q's write check sees the nodes written ahead of their place
static thread_local std::unordered_map<const ggml_tensor *, int> s_precomputed;

// PaoAI (Mini-spec MG, roadmap § 6l-E.19.39): the matchers of M1, M2 and M3 and what they share (here, below s_precomputed, which they read).
static int ggml_cuda_pao_next_compute(const ggml_cgraph * cgraph, int k) {   // the first node from k that computes anything
    while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
        ++k;
    }
    return k;
}

static bool ggml_cuda_pao_overlap(const ggml_tensor * a, const ggml_tensor * b) {   // byte ranges, as norm-gated.cu's norm_overlaps
    if (!a || !b || !a->data || !b->data) {
        return false;
    }
    const uintptr_t a0 = (uintptr_t) a->data, a1 = a0 + ggml_nbytes(a), b0 = (uintptr_t) b->data, b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

static bool ggml_cuda_pao_reads(const ggml_tensor * n, const ggml_tensor * t) {   // n reads t or a view of it
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        for (const ggml_tensor * v = n->src[s]; v != nullptr; v = v->view_src) {
            if (v == t) {
                return true;
            }
        }
    }
    return false;
}

static int ggml_cuda_pao_index(const ggml_cgraph * cgraph, int from, int to, const ggml_tensor * t) {   // t's node index in [from, to)
    for (int k = from; k < to && k < cgraph->n_nodes; ++k) {
        if (cgraph->nodes[k] == t) {
            return k;
        }
    }
    return -1;
}

static bool ggml_cuda_pao_precomputed(const ggml_cgraph * cgraph, int from, int to) {   // a node in [from, to] already computed ahead
    if (s_precomputed.empty()) {
        return false;
    }
    for (int k = from; k <= to && k < cgraph->n_nodes; ++k) {
        if (s_precomputed.count(cgraph->nodes[k]) > 0) {
            return true;
        }
    }
    return false;
}

// root's F32 data is never written by the merge: root is no graph output and has one reader, and so has every view of it among
// nodes [from, to), so it is read only along the one chain of views that ends at the merge's own node
static bool ggml_cuda_pao_view_chain_ok(const ggml_cgraph * cgraph, int root_idx, int from, int to) {
    const ggml_tensor * root = cgraph->nodes[root_idx];
    if ((root->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, root_idx) != 1) {
        return false;
    }
    for (int k = from; k < to && k < cgraph->n_nodes; ++k) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (n->view_src == root && ((n->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, k) != 1)) {
            return false;
        }
    }
    return true;
}

// F1's f16 entry for t when the first node after j_last that reads t is a ROCmFP4 matrix F1 takes (the same checks as
// ggml_cuda_f16_for_rf4_reader), past at most 3 nodes that compute something else and are not matrix products. F1's list holds 4
// entries (mmb_cache_max) and drops the oldest, so at most 3 newer entries ahead of the reader leave this one in it.
// Else nullptr. skip_f32 = t carries the 16-bit-only mark.
static uint16_t * ggml_cuda_pao_f16_for_reader(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int j_last,
        const ggml_tensor * t, bool & skip_f32) {
    skip_f32 = false;
    if (!ggml_cuda_rf4_in16() || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        return nullptr;
    }
    int others = 0;
    for (int k = j_last + 1; k < cgraph->n_nodes && k <= j_last + 16; ++k) {
        ggml_tensor * n = cgraph->nodes[k];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (ggml_cuda_pao_reads(n, t)) {
            const ggml_tensor * x = n->src[1];
            if (n->op == GGML_OP_MUL_MAT && x && (x == t || (x->view_src == t && x->view_offs == 0)) && ggml_is_contiguous(x) &&
                    ggml_nelements(x) == ggml_nelements(t) && ggml_cuda_mmb_rf4_supported(ctx, n->src[0], x, n) &&
                    n->src[0] != t) {   // PaoAI FW commit 3 (§ 6l-E.19.40): MG's !ggml_cuda_pao_reads(n, n->src[0]) was always false
                skip_f32 = ggml_cuda_mmb_is_bf16_only(ctx, t);
                return ggml_cuda_rf4_f16_produce(ctx, t, (size_t) ggml_nelements(t), skip_f32);
            }
            return nullptr;
        }
        if (n->op == GGML_OP_MUL_MAT || n->op == GGML_OP_MUL_MAT_ID || ++others > 3) {
            return nullptr;
        }
    }
    return nullptr;
}

// M1 at an ADD: ADD -> RMS_NORM -> MUL(w), where today the ADD runs alone and the norm as ggml_cuda_op_rms_norm_fused
// (rms_norm_f32<1024, true>). Returns the nodes taken past i, 0 = no match.
// PaoAI (PH1 C3): M1's matcher alone (no launch), so the defer decision and the launch below read the same conditions. j2 or 0.
static int ggml_cuda_pao_addnorm16_match(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * add = cgraph->nodes[i];
    const int j1 = ggml_cuda_pao_next_compute(cgraph, i + 1);
    if (j1 + 1 >= cgraph->n_nodes) {
        return 0;
    }
    const int j2 = j1 + 1;
    ggml_tensor * rms = cgraph->nodes[j1];
    ggml_tensor * mul = cgraph->nodes[j2];
    if (rms->op != GGML_OP_RMS_NORM || rms->src[0] != add || mul->op != GGML_OP_MUL || ggml_cuda_pao_precomputed(cgraph, i + 1, j2)) {
        return 0;
    }
    const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : (mul->src[1] == rms ? mul->src[0] : nullptr);
    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];
    if (!w || !a || !b) {
        return 0;
    }
    for (const ggml_tensor * t : { a, b, w, (const ggml_tensor *) add, (const ggml_tensor *) rms, (const ggml_tensor *) mul }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return 0;
        }
    }
    const int64_t ncols = add->ne[0];
    if (!ggml_are_same_shape(a, add) || !ggml_are_same_shape(b, add) || !ggml_are_same_shape(rms, add) || !ggml_are_same_shape(mul, add) ||
            ncols < 1024 || ncols > 8 * 1024 || w->ne[0] != ncols || ggml_nrows(w) != 1) {
        return 0;
    }
    // today's path at j1: no fusion ahead of the plain norm and weight one
    if (!ggml_cuda_can_fuse(cgraph, j1, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {}) ||
            ggml_cuda_can_fuse(cgraph, j1, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {}) ||
            ggml_cuda_can_fuse(cgraph, j1, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        return 0;
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        ggml_cuda_norm_gated_match m;
        if (ggml_cuda_norm_gated_match_at(cgraph, j1, m) > 0 || ggml_cuda_norm_rows_match_at(cgraph, j1, m) > 0) {
            return 0;
        }
    }
    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));
    if (!(eps >= 0.0f)) {
        return 0;
    }
    // the sum may take a's or b's place element for element (as the plain add may). PaoAI (MG commit 2, after gfx1151 parity verification,
    // where M1 never ran): the graph allocator gives the norm output the place of the input whose last reader is the add (the residual
    // stream), so the norm output may also take a's or b's place exactly, never the sum's and never in part: each thread reads its
    // own elements of a and b before the block's barrier and writes the same elements of the norm output after it
    const bool mul_on_a = mul->data == a->data && add->data != a->data;
    const bool mul_on_b = mul->data == b->data && add->data != b->data;
    if ((ggml_cuda_pao_overlap(mul, a) && !mul_on_a) || (ggml_cuda_pao_overlap(mul, b) && !mul_on_b) || ggml_cuda_pao_overlap(mul, w) ||
            ggml_cuda_pao_overlap(mul, add) || ggml_cuda_pao_overlap(add, w) || (ggml_cuda_pao_overlap(add, a) && a->data != add->data) ||
            (ggml_cuda_pao_overlap(add, b) && b->data != add->data)) {
        return 0;
    }
    return j2;
}

#ifdef GGML_PAO_NPU
// PaoAI (PH1): t reads a deferred NPU dst (its root is the job's tag). Usable here (ok_here, the class and the layout: t is the whole
// root, element for element) = true with the entry in de; otherwise today's unpack is enqueued first and false (t reads F32 as today).
static bool ggml_cuda_pao_defer_operand(const ggml_tensor * t, int cls, bool ok_here, PaoNpuDefer & de, const void * stream) {
    if (!t || !pao_npu_defer_mode()) {
        return false;
    }
    const ggml_tensor * root = t->view_src ? t->view_src : t;
    if (!pao_npu_defer_get(root->data, &de) || de.tag != (const void *) root) {
        return false;
    }
    if (ok_here && de.cls == cls && de.stream == stream && t->type == GGML_TYPE_F32 && t->data == root->data && ggml_is_contiguous(t) && ggml_is_contiguous(root) &&
            ggml_nelements(t) == (int64_t) de.valid * de.N && ggml_nelements(root) == (int64_t) de.valid * de.N) {
        return true;
    }
    pao_npu_defer_materialize(root->data);
    return false;
}

// PaoAI (PH1): before a fused launch that reads node's sources as F32 (the PLE / GDN conv and decode paths at a concat): today's unpack
// for any deferred source first
static void ggml_cuda_pao_defer_flush_srcs(const ggml_tensor * node) {
    for (int j = 0; j < GGML_MAX_SRC && pao_npu_defer_mode(); ++j) {
        PaoNpuDefer de;
        ggml_cuda_pao_defer_operand(node->src[j], 0, false, de, nullptr);
    }
}
#endif

// P2-L1 / P2-L2b shared matchers used by both ggml_cuda_try_fuse and ggml_cuda_pao_defer_site
static bool ggml_cuda_gdn_conv_chunk_match(const ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
        const ggml_cuda_gdn_conv_match & gm, int & i_rms, int & last, int & ig,
        const ggml_tensor *& q_raw, const ggml_tensor *& k_raw, float & eps, float & mul) {
    if (!GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[ctx.device].cc) || getenv("GGML_CUDA_DISABLE_GDN_CONV") != nullptr ||
            getenv("GGML_CUDA_DISABLE_GDN_QKNORM") != nullptr || i + 1 >= cgraph->n_nodes || cgraph->nodes[i + 1] != gm.out) {
        return false;
    }
    const ggml_tensor * out = gm.out;
    i_rms = -1;
    for (int k = i + 2; k < cgraph->n_nodes && k <= i + 24; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (t->op == GGML_OP_RMS_NORM && t->src[0] && t->src[0]->view_src == out) { i_rms = k; break; }
    }
    ig = -1; q_raw = nullptr; k_raw = nullptr; eps = 0.0f; mul = 1.0f;
    last = i_rms > 0 ? ggml_cuda_gdn_qk_norm_match(cgraph, i_rms, ig, q_raw, k_raw, eps, mul) : -1;
    const ggml_tensor * gdn = last > 0 ? cgraph->nodes[ig] : nullptr;
    const ggml_tensor * v_raw = gdn ? gdn->src[2] : nullptr;
    bool ok = gdn && v_raw && q_raw->view_src == out && k_raw->view_src == out && v_raw->view_src == out &&
        (out->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_node_get_use_count(cgraph, i + 1) == 3 &&
        out->ne[0] == gm.C && ggml_is_contiguous(out) && gm.x->ne[0] == gm.C &&
        q_raw->nb[2] == (size_t) gm.C * 4 && v_raw->nb[2] == (size_t) gm.C * 4 && v_raw->nb[1] == 128 * 4 &&
        q_raw->view_offs % 16 == 0 && k_raw->view_offs % 16 == 0 && v_raw->view_offs % 16 == 0 && gm.C % 4 == 0;
    // the three views are the only readers of the SiLU output, and each view has exactly one reader
    for (int k = i + 2; ok && k < cgraph->n_nodes; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        for (int sidx = 0; ok && sidx < GGML_MAX_SRC && t->src[sidx]; ++sidx) {
            const ggml_tensor * sv = t->src[sidx];
            if (sv == out) {
                ok = t == q_raw || t == k_raw || t == v_raw;
            } else if (sv->view_src == out) {
                ok = (sv == q_raw && t == cgraph->nodes[i_rms]) || (sv == k_raw && t->op == GGML_OP_RMS_NORM && t->src[0] == k_raw) ||
                     (sv == v_raw && t == gdn);
            }
        }
    }
    return ok;
}

static bool ggml_cuda_gdn_out_norm_match(const ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
        int & out_j, ggml_cuda_norm_gated_match & m, int & sk, int & r_sig) {
    out_j = -1; sk = 0; r_sig = -1;
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_GATED_DELTA_NET ||
            !GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[ctx.device].cc) ||
            getenv("GGML_CUDA_DISABLE_GDN_OUTNORM") != nullptr) {
        return false;
    }
    const ggml_tensor * v = node->src[2];
    int ix = -1;
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + 16; ++j) {
        ggml_tensor * r = cgraph->nodes[j];
        if (r->op == GGML_OP_VIEW && r->view_src == node && r->view_offs == 0) {
            ix = j;
        }
        if (r->op != GGML_OP_RMS_NORM) {
            continue;
        }
        const ggml_tensor * x = r->src[0];
        if (!(x && x->view_src == node && x->view_offs == 0)) {
            return false;
        }
        sk = ggml_cuda_norm_gated_match_at(cgraph, j, m);
        const int64_t S = v->ne[0], H = v->ne[1], T = v->ne[2];
        const bool silu_ok = !m.silu || paoai_p2_gdn_outnorm();
        const bool ok = sk > 0 && silu_ok && !m.staged && m.pre < 0 && m.x == x && m.z && S == 128 && v->ne[3] == 1 &&
            x->ne[0] == S && x->ne[1] == H && x->ne[2] == T && x->nb[0] == 4 && x->nb[1] == (size_t) S * 4 &&
            x->nb[2] == (size_t) S * H * 4 && ggml_nelements(m.dst) == S * H * T && ggml_is_contiguous(m.dst) &&
            ggml_nelements(m.z) == S * H * T && ggml_is_contiguous(m.z) && ggml_nelements(m.w) == S &&
            (ix < 0 || ggml_node_get_use_count(cgraph, ix) == 1) &&
            (m.dst->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            ggml_cuda_gdn_chunk_eligible_node(node);
        bool alias_ok = ok && !ggml_cuda_pao_overlap(m.dst, node) &&
            (!ggml_cuda_pao_overlap(m.dst, m.z) || (m.dst->data == m.z->data && ggml_nbytes(m.dst) == ggml_nbytes(m.z)));
        // any non-noop node strictly between GDN (i) and out_norm (j) must not overlap m.dst or overwrite m.z / m.w
        for (int k = i + 1; alias_ok && k < j; ++k) {
            const ggml_tensor * tk = cgraph->nodes[k];
            if (ggml_cuda_is_view_or_noop(tk)) {
                continue;
            }
            if (ggml_cuda_pao_overlap(tk, m.dst) || ggml_cuda_pao_overlap(tk, m.z) || ggml_cuda_pao_overlap(tk, m.w)) {
                alias_ok = false;
                break;
            }
            for (int sidx = 0; sidx < GGML_MAX_SRC && tk->src[sidx]; ++sidx) {
                if (ggml_cuda_pao_overlap(tk->src[sidx], m.dst)) {
                    alias_ok = false;
                    break;
                }
            }
        }
        if (alias_ok) {
            out_j = j;
            r_sig = j + sk - 1;
            return true;
        }
        return false;
    }
    return false;
}

int ggml_cuda_pao_addnorm_words64_plan(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, uint16_t * dst16, int & j3_out) {
    j3_out = 0;
    if (!cgraph || i < 0 || i >= cgraph->n_nodes || dst16 != nullptr || !ggml_cuda_pao_addnorm_words_on()) {
        return 0;
    }
    const int j2 = ggml_cuda_pao_addnorm16_match(&ctx, const_cast<ggml_cgraph *>(cgraph), i);
    if (j2 <= 0) {
        return 0;
    }
    const ggml_tensor * add = cgraph->nodes[i];
    const ggml_tensor * mul = cgraph->nodes[j2];
    const int64_t ncols = add->ne[0];
    if ((ncols % 64) != 0 || ncols > 8192 || !ggml_cuda_pao_fk_words64_active()) {
        return 0;
    }
    const int j3 = ggml_cuda_pao_fk_match_turn_after(ctx, cgraph, j2, mul);
    if (j3 <= j2 || j3 - i > 16 || ggml_cuda_pao_precomputed(cgraph, j2 + 1, j3)) {
        return 0;
    }
    j3_out = j3;
    return j3 - i;
}

static int ggml_cuda_pao_try_addnorm16(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int j2 = ggml_cuda_pao_addnorm16_match(cuda_ctx, cgraph, i);
    if (j2 <= 0) {
        return 0;
    }
    ggml_tensor * add = cgraph->nodes[i];
    ggml_tensor * rms = cgraph->nodes[j2 - 1];
    ggml_tensor * mul = cgraph->nodes[j2];
    const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];
    const int64_t ncols = add->ne[0];
    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));
    bool skip_f32 = false;
    uint16_t * dst16 = ggml_cuda_pao_f16_for_reader(*cuda_ctx, cgraph, j2, mul, skip_f32);
    if (pao_npu_win_exact()) {
        pao_npu_wait_span(cgraph->nodes, cgraph->n_nodes, i + 1, j2);
    }
    if (dst16 == nullptr && ggml_cuda_pao_addnorm_words_on()) {
        int j3 = 0;
        const int skip = ggml_cuda_pao_addnorm_words64_plan(*cuda_ctx, cgraph, i, dst16, j3);
        if (skip > 0) {
            const ggml_tensor * turn = cgraph->nodes[j3];
            pao_npu_wait_span(cgraph->nodes, cgraph->n_nodes, i + 1, j3);
#ifdef GGML_PAO_NPU
            {
                PaoNpuDefer da, db;
                const bool a16 = ggml_cuda_pao_defer_operand(a, 3, true, da, (const void *) cuda_ctx->stream());
                const bool b16 = ggml_cuda_pao_defer_operand(b, 3, !a16, db, (const void *) cuda_ctx->stream());
                if (a16 || b16) {
                    const PaoNpuDefer & de = a16 ? da : db;
                    uint8_t * words = ggml_cuda_pao_fk_commit_turn_words(*cuda_ctx, mul, turn);
                    ggml_cuda_pao_addnorm16_c16_words64(*cuda_ctx, de.c16, a16 ? 0 : 1,
                        (const float *) (a16 ? b : a)->data, (float *) add->data, (const float *) w->data,
                        words, (int) ncols, ggml_nrows(add), eps, de.flag, de.bit);
                    pao_npu_defer_done((a16 ? a : b)->data);
                    return skip;
                }
            }
#endif
            uint8_t * words = ggml_cuda_pao_fk_commit_turn_words(*cuda_ctx, mul, turn);
            ggml_cuda_pao_addnorm16_words64(*cuda_ctx, (const float *) a->data, (const float *) b->data,
                (float *) add->data, (const float *) w->data, words, (int) ncols, ggml_nrows(add), eps);
            return skip;
        }
    }
#ifdef GGML_PAO_NPU
    {   // PaoAI (PH1 C3): the O operand straight from the NPU's C part (one side at most; a second deferred side is unpacked first)
        PaoNpuDefer da, db;
        const bool a16 = ggml_cuda_pao_defer_operand(a, 3, true, da, (const void *) cuda_ctx->stream());
        const bool b16 = ggml_cuda_pao_defer_operand(b, 3, !a16, db, (const void *) cuda_ctx->stream());
        if (a16 || b16) {
            const PaoNpuDefer & de = a16 ? da : db;
            ggml_cuda_pao_addnorm16_c16(*cuda_ctx, de.c16, a16 ? 0 : 1, (const float *) (a16 ? b : a)->data, (float *) add->data,
                (const float *) w->data, skip_f32 ? nullptr : (float *) mul->data, (half *) dst16, (int) ncols, ggml_nrows(add), eps,
                de.flag, de.bit);
            pao_npu_defer_done((a16 ? a : b)->data);
            return j2 - i;
        }
    }
#endif
    ggml_cuda_pao_addnorm16(*cuda_ctx, (const float *) a->data, (const float *) b->data, (float *) add->data, (const float *) w->data,
        skip_f32 ? nullptr : (float *) mul->data, (half *) dst16, (int) ncols, ggml_nrows(add), eps);
    return j2 - i;
}

// M2 at the attention output's 64-wide turn (a MUL_MAT with the Hadamard hint that ggml_cuda_op_fwht takes), then the gate's
// CONT -> sigmoid -> MUL that ggml_cuda_op_cont_sigmoid_mul takes today. Returns the nodes taken past i, 0 = no match.
static int ggml_cuda_pao_try_attnout16(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * had = cgraph->nodes[i];
    const ggml_tensor * fa = had->src[1];
    if (!fa || !had->src[0] || had->src[0]->ne[0] != 64 || fa->ne[0] != 64 || fa->type != GGML_TYPE_F32 || had->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(fa, had) || !ggml_is_contiguous(fa) || !ggml_is_contiguous(had) || !ggml_node_has_n_uses(cgraph, i, 1)) {
        return 0;
    }
    const int c = ggml_cuda_pao_next_compute(cgraph, i + 1);
    if (c + 2 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * cont  = cgraph->nodes[c];
    ggml_tensor * unary = cgraph->nodes[c + 1];
    ggml_tensor * mul   = cgraph->nodes[c + 2];
    const ggml_tensor * gate = cont->src[0];
    if (cont->op != GGML_OP_CONT || !gate || mul->op != GGML_OP_MUL) {
        return 0;
    }
    const ggml_tensor * other = mul->src[0] == unary ? mul->src[1] : mul->src[0];
    const int out_nodes[] = { c + 2 };
    // today's match at c, as ggml_cuda_try_fuse writes it
    if (!(unary->op == GGML_OP_UNARY && ggml_get_unary_op(unary) == GGML_UNARY_OP_SIGMOID &&
            (mul->src[0] == unary || mul->src[1] == unary) && gate->type == GGML_TYPE_F32 && other && other->type == GGML_TYPE_F32 &&
            gate->nb[0] == sizeof(float) && gate->nb[1] == 2 * gate->ne[0] * sizeof(float) &&
            gate->nb[2] == gate->nb[1] * gate->ne[1] && gate->nb[3] == gate->nb[2] * gate->ne[2] &&
            ggml_is_contiguous(other) && ggml_are_same_shape(cont, other) && ggml_are_same_shape(unary, cont) &&
            ggml_are_same_shape(mul, other) &&
            ggml_can_fuse_subgraph(cgraph, c, { GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL }, { c + 2 }) &&
            ggml_cuda_check_fusion_memory_ranges(cgraph, c, 3, out_nodes, 1))) {
        return 0;
    }
    // the multiply's other input is the turn's output or a view of all of it, and nothing else reads the turn's output (the merge
    // never writes it)
    if (!(other == had || (other->view_src == had && other->view_offs == 0 && ggml_cuda_pao_index(cgraph, i + 1, c, other) >= 0)) ||
            ggml_nelements(other) != ggml_nelements(had) || !ggml_cuda_pao_view_chain_ok(cgraph, i, i + 1, c) ||
            ggml_cuda_pao_precomputed(cgraph, i + 1, c + 2) || gate->ne[0] % 64 != 0 || mul->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(mul)) {
        return 0;
    }
    // today's kernel writes a BF16 copy when a BF16 MMB matrix reads the product next (ggml_cuda_bf16_for_mmb_reader): leave that case
    for (int k = c + 3; k < cgraph->n_nodes && k <= c + 6; ++k) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        const ggml_tensor * x = n->src[1];
        if (n->op == GGML_OP_MUL_MAT && x && (x == mul || (x->view_src == mul && x->view_offs == 0)) && ggml_is_contiguous(x) &&
                ggml_nelements(x) == ggml_nelements(mul) && ggml_cuda_mmb_supported_mm(*cuda_ctx, n->src[0], x, n)) {
            return 0;
        }
        break;
    }
    // the kernel reads fa and the gate and writes mul: fa may share mul's place only element for element
    if (ggml_cuda_pao_overlap(mul, fa) && !(mul->data == fa->data && ggml_nbytes(mul) == ggml_nbytes(fa))) {
        return 0;
    }
    if (pao_npu_win_exact()) {
        pao_npu_wait_span(cgraph->nodes, cgraph->n_nodes, i + 1, c + 2);
    }
    bool skip_f32 = false;
    uint16_t * dst16 = ggml_cuda_pao_f16_for_reader(*cuda_ctx, cgraph, c + 2, mul, skip_f32);
    ggml_cuda_pao_attnout16(*cuda_ctx, (const float *) fa->data, (const float *) gate->data, skip_f32 ? nullptr : (float *) mul->data,
        (half *) dst16, ggml_nelements(mul), gate->ne[0], (int64_t) (gate->nb[1] / sizeof(float)), 1 / sqrtf(64));
    return c + 2 - i;
}

// M3 at the query's RMS_NORM: today's rms_rows_f32<false, false> (ggml_cuda_norm_rows_match_at, not staged), then a multi-section
// ROPE, then the 256-wide turn (a MUL_MAT with the Hadamard hint). Returns the nodes taken past i, 0 = no match.
static int ggml_cuda_pao_try_qpath(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_cuda_norm_gated_match m;
    if (ggml_cuda_norm_gated_match_at(cgraph, i, m) != 0 || ggml_cuda_norm_rows_match_at(cgraph, i, m) != 1 || m.staged) {
        return 0;
    }
    const int jr = ggml_cuda_pao_next_compute(cgraph, i + 2);
    if (jr >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * rope = cgraph->nodes[jr];
    if (rope->op != GGML_OP_ROPE || rope->src[0] != m.dst || !rope->src[1] || rope->src[2] != nullptr || rope->type != GGML_TYPE_F32) {
        return 0;
    }
    const int n_dims = ((const int32_t *) rope->op_params)[1];
    const int mode   = ((const int32_t *) rope->op_params)[2];
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    // the launcher takes the NEOX branch ahead of the multi-section one, so a mode with that bit is not rope_multi's
    if (!(mode & GGML_ROPE_TYPE_MROPE) || (mode & GGML_ROPE_TYPE_NEOX) || mode == GGML_ROPE_TYPE_VISION || n_offs != 0 ||
            (n_dims != 64 && n_dims != 128) ||
            m.x->ne[0] != 256 || !ggml_is_contiguous(rope) || !ggml_are_same_shape(rope, m.dst) || rope->src[1]->type != GGML_TYPE_I32 ||
            (m.dst->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_node_has_n_uses(cgraph, i + 1, 1)) {
        return 0;
    }
    const int jh = ggml_cuda_pao_next_compute(cgraph, jr + 1);
    if (jh >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * had = cgraph->nodes[jh];
    const ggml_tensor * hx = had->src[1];
    if (had->op != GGML_OP_MUL_MAT || ggml_get_op_params_i32(had, 1) != GGML_HINT_SRC0_IS_HADAMARD || !had->src[0] ||
            had->src[0]->ne[0] != 256 || !hx || hx->ne[0] != 256 || hx->type != GGML_TYPE_F32 || had->type != GGML_TYPE_F32 ||
            !(hx == rope || (hx->view_src == rope && hx->view_offs == 0)) || ggml_nelements(hx) != ggml_nelements(rope) ||
            !ggml_is_contiguous(hx) || !ggml_is_contiguous(had) || !ggml_are_same_shape(hx, had)) {
        return 0;
    }
    // the turn reads the rope's output or a view of all of it, and nothing else reads the rope's output (the merge never writes it)
    if ((hx != rope && ggml_cuda_pao_index(cgraph, jr + 1, jh, hx) < 0) || !ggml_cuda_pao_view_chain_ok(cgraph, jr, jr + 1, jh) ||
            ggml_cuda_pao_precomputed(cgraph, i + 1, jh)) {
        return 0;
    }
    if (ggml_cuda_pao_overlap(had, m.x) || ggml_cuda_pao_overlap(had, m.w) || ggml_cuda_pao_overlap(had, rope->src[1])) {
        return 0;
    }
    if (pao_npu_win_exact()) {
        pao_npu_wait_span(cgraph->nodes, cgraph->n_nodes, i + 1, jh);
    }
    ggml_cuda_pao_qpath(*cuda_ctx, m.x, m.w, m.eps, rope, had);
    return jh - i;
}

// P4-L2 (spec-phase4-1000tps.md r1 Sec 2.2): dual RF4 (type 101) GEMM matcher for beta + alpha on shared F32 X.
int ggml_cuda_pao_mmb_rf4_dual_match(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (!cgraph || i < 0 || i >= cgraph->n_nodes || !ggml_cuda_mmb_v2_on()) {
        return 0;
    }
    const ggml_tensor * node = cgraph->nodes[i];
    if (!node || node->op != GGML_OP_MUL_MAT || !node->src[0] || !node->src[1] || node->src[2] != nullptr) {
        return 0;
    }
    if (node->src[0]->type != GGML_TYPE_Q4_0_ROCMFP4_FAST ||
            node->src[0]->ne[1] < 16 || node->src[0]->ne[1] > 64 || (node->src[0]->ne[1] % 16) != 0 ||
            (node->src[0]->ne[0] % 128) != 0 || node->src[1]->type != GGML_TYPE_F32 ||
            ((uintptr_t) node->src[1]->data & 15) != 0 ||
            !ggml_cuda_mmb_rf4_supported(ctx, node->src[0], node->src[1], node) ||
            pao_npu_will_take_kind(node->src[0]->name)) {
        return 0;
    }
    for (int j = i + 1; j < cgraph->n_nodes && j < i + 13; ++j) {
        const ggml_tensor * n2 = cgraph->nodes[j];
        if (!n2 || n2->op != GGML_OP_MUL_MAT || n2->src[1] != node->src[1] || !n2->src[0] ||
                n2->src[0]->type != GGML_TYPE_Q4_0_ROCMFP4_FAST ||
                n2->src[0]->ne[0] != node->src[0]->ne[0] ||
                n2->src[0]->ne[1] < 16 || n2->src[0]->ne[1] > 64 || (n2->src[0]->ne[1] % 16) != 0 ||
                node->src[0]->ne[1] + n2->src[0]->ne[1] > 96 ||
                n2->src[2] != nullptr ||
                !ggml_cuda_mmb_rf4_supported(ctx, n2->src[0], n2->src[1], n2)) {
            continue;
        }
        if (pao_npu_will_take_kind(n2->src[0]->name) || s_precomputed.find(n2) != s_precomputed.end()) {
            return 0;
        }
        bool ok = !ggml_cuda_pao_overlap(n2, node) &&
                  !ggml_cuda_pao_overlap(n2, node->src[1]) &&
                  !ggml_cuda_pao_overlap(n2, node->src[0]) &&
                  !ggml_cuda_pao_overlap(n2, n2->src[0]) &&
                  !ggml_cuda_pao_overlap(node, n2->src[0]) &&
                  !ggml_cuda_pao_overlap(node, n2->src[1]) &&
                  !ggml_cuda_pao_overlap(node->src[0], n2->src[0]);
        for (int k = i + 1; ok && k < j; ++k) {
            const ggml_tensor * t = cgraph->nodes[k];
            ok = !ggml_cuda_pao_overlap(n2, t);
            if (ok && !ggml_cuda_is_view_or_noop(t)) {
                ok = !ggml_cuda_pao_overlap(t, n2->src[0]) && !ggml_cuda_pao_overlap(t, n2->src[1]);
            }
            for (int sidx = 0; ok && sidx < GGML_MAX_SRC && t->src[sidx]; ++sidx) {
                ok = !ggml_cuda_pao_overlap(n2, t->src[sidx]);
            }
        }
        return ok ? j : 0;
    }
    return 0;
}

static int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {

    static bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    if (disable_fusion) {
        return 0;
    }

    // debugging aid: only fuse nodes with GGML_CUDA_FUSE_MIN_NODE <= i < GGML_CUDA_FUSE_MAX_NODE
    static const int fuse_min_node = getenv("GGML_CUDA_FUSE_MIN_NODE") ? std::atoi(getenv("GGML_CUDA_FUSE_MIN_NODE")) : 0;
    static const int fuse_max_node = getenv("GGML_CUDA_FUSE_MAX_NODE") ? std::atoi(getenv("GGML_CUDA_FUSE_MAX_NODE")) : INT_MAX;
    if (i < fuse_min_node || i >= fuse_max_node) {
        return 0;
    }

    ggml_tensor * node = cgraph->nodes[i];

    // chains already computed by an earlier fused kernel (the chunked GDN writes its gated output norm itself)
    // PaoAI (Mini-spec L4): s_precomputed is declared above ggml_cuda_try_fuse
    if (!s_precomputed.empty()) {
        auto it = s_precomputed.find(node);
        if (it != s_precomputed.end()) {
            const int count = it->second;
            s_precomputed.erase(it);
            if (count > 0) {
                pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + count);
            }
            return count > 0 ? count : GGML_CUDA_FUSED_SELF;
        }
    }

    // PaoAI (Mini-spec FK, roadmap § 6l-E.19.41, FK-F5): the turn's words-only merge and the SwiGLU + turn merge, under
    // GGML_CUDA_PAO_FK=1 and unless GGML_CUDA_PAO_FK_MERGE=0 (paoai-fk.cu); first, so no other matcher takes those nodes
    if (ggml_cuda_pao_fk_on() && (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_GLU)) {
        const int taken = ggml_cuda_pao_fk_try_fuse(*cuda_ctx, cgraph, i);
        if (taken != 0) {
            return taken < 0 ? GGML_CUDA_FUSED_SELF : taken;
        }
    }

    // PaoAI (Mini-spec L4): L4-C — a run of conv-state saves (2 to 8 copies of one concat's windows into one cache tensor) as one
    // copy job that writes the same bytes; -1 = no match (paoai-l4.cu, paoai-l4-logic.h). Off: not called
    if (node->op == GGML_OP_CPY && cuda_ctx->l4.c_on) {
        const int last = paoai_l4_copy_try(*cuda_ctx, cgraph, i);
        if (last > i) {
            return last - i;
        }
    }

    // PaoAI (Mini-spec MG): M1, only with its setting on (off: not called). No matcher below starts at an ADD followed by a norm.
    if (node->op == GGML_OP_ADD && ggml_cuda_pao_mg_on(1)) {
        const int taken = ggml_cuda_pao_try_addnorm16(cuda_ctx, cgraph, i);
        if (taken > 0) {
            return taken;
        }
    }

    if (node->op == GGML_OP_MUL_MAT && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        ggml_cuda_idx_relu_sum_args args;
        const int count = ggml_cuda_match_idx_gemm(*cuda_ctx, cgraph, i, args);
        if (count > 0) {
            // PaoAI Phase P20 (PP-9): fuse idx_score + TOP_K(512) + qsa_expand_512 + optional PAD/SET_INPLACE
            if ((ggml_cuda_pao_35b_p20_idx_mask() & 1) != 0 &&
                    node->src[0]->ne[0] == 128 && node->src[0]->ne[1] >= 512 && node->src[0]->ne[1] <= 262144 &&
                    args.dst->ne[1] >= 64 && args.dst->ne[2] == 1 && args.dst->ne[3] == 1 &&
                    (((uintptr_t) args.dst->data) & 15) == 0 &&
                    (((uintptr_t) node->src[0]->data) & 15) == 0 &&
                    (((uintptr_t) node->src[1]->data) & 15) == 0) {
                const int j_topk = ggml_cuda_pao_next_compute(cgraph, i + count);
                if (j_topk < cgraph->n_nodes && cgraph->nodes[j_topk]->op == GGML_OP_TOP_K &&
                        cgraph->nodes[j_topk]->src[0] == args.dst &&
                        cgraph->nodes[j_topk]->ne[0] == 512 && cgraph->nodes[j_topk]->ne[1] == args.dst->ne[1] &&
                        cgraph->nodes[j_topk]->ne[2] == 1 && cgraph->nodes[j_topk]->ne[3] == 1) {
                    const int j_exp = ggml_cuda_pao_next_compute(cgraph, j_topk + 1);
                    ggml_cuda_qsa_expand_args exp_args;
                    const int exp_skip = (j_exp < cgraph->n_nodes && cgraph->nodes[j_exp]->op == GGML_OP_CONT)
                        ? ggml_cuda_match_qsa_expand(cgraph, j_exp, exp_args) : 0;
                    if (exp_skip > 0 && exp_args.blocks == cgraph->nodes[j_topk] && exp_args.scores == args.dst &&
                            exp_args.output->ne[1] == args.dst->ne[1] && exp_args.output->ne[0] == 2051) {
                        auto p20_no_reader_after = [&](int start_k, const ggml_tensor * t) -> bool {
                            if (!t || (t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
                            const ggml_tensor * rt = t->view_src ? t->view_src : t;
                            for (int k = start_k; k < cgraph->n_nodes; ++k) {
                                const ggml_tensor * tk = cgraph->nodes[k];
                                if (ggml_cuda_pao_reads(tk, t) || (rt != t && ggml_cuda_pao_reads(tk, rt))) return false;
                            }
                            return true;
                        };
                        const int exp_end = j_exp + exp_skip;
                        if (!ggml_cuda_pao_precomputed(cgraph, i + 1, exp_end) &&
                                p20_no_reader_after(exp_end + 1, args.dst) &&
                                p20_no_reader_after(exp_end + 1, exp_args.blocks) &&
                                p20_no_reader_after(exp_end + 1, exp_args.cast_blocks) &&
                                p20_no_reader_after(exp_end + 1, exp_args.cast_cells) &&
                                p20_no_reader_after(exp_end + 1, exp_args.expanded) &&
                                p20_no_reader_after(exp_end + 1, cgraph->nodes[j_exp + 18])) {
                            char * target_ptr = (char *) exp_args.output->data;
                            size_t target_nb1 = exp_args.output->nb[1];
                            int final_end = exp_end;
                            if ((ggml_cuda_pao_35b_p12_fuse_mask() & 8) != 0 &&
                                    exp_end + 1 < cgraph->n_nodes &&
                                    !ggml_cuda_pao_precomputed(cgraph, exp_end + 1, exp_end + 1) &&
                                    p20_no_reader_after(exp_end + 2, exp_args.output)) {
                                ggml_tensor * nxt = cgraph->nodes[exp_end + 1];
                                if (nxt->op == GGML_OP_PAD && nxt->src[0] == exp_args.output && nxt->type == GGML_TYPE_I32 &&
                                        nxt->ne[0] == exp_args.output->ne[0] && nxt->ne[2] == 1 && nxt->ne[3] == 1 && ggml_is_contiguous(nxt)) {
                                    const int32_t * pp = (const int32_t *) nxt->op_params;
                                    if (pp[0] == 0 && pp[1] == 0 && pp[2] == 0 && pp[4] == 0 && pp[5] == 0 && pp[6] == 0 && pp[7] == 0 && pp[8] == 0) {
                                        int64_t covered = exp_args.output->ne[1];
                                        const ggml_tensor * chain = nxt;
                                        for (int k = exp_end + 2; k < cgraph->n_nodes && covered < nxt->ne[1]; ++k) {
                                            const ggml_tensor * tk = cgraph->nodes[k];
                                            if (tk->op == GGML_OP_SET && tk->src[0] == chain && tk->src[1] != nullptr) {
                                                const int32_t * sp = (const int32_t *) tk->op_params;
                                                if (sp[4] != 0 && (size_t) sp[0] == nxt->nb[1] && (size_t) (uint32_t) sp[3] == (size_t) covered * nxt->nb[1]) {
                                                    covered += tk->src[1]->ne[1];
                                                    chain = tk;
                                                    continue;
                                                }
                                            }
                                            if (ggml_cuda_pao_reads(tk, chain) || ggml_cuda_pao_reads(tk, nxt)) break;
                                        }
                                        if (covered == nxt->ne[1]) {
                                            target_ptr = (char *) nxt->data;
                                            target_nb1 = nxt->nb[1];
                                            final_end  = exp_end + 1;
                                        }
                                    }
                                } else if (nxt->op == GGML_OP_SET && nxt->src[1] == exp_args.output && nxt->type == GGML_TYPE_I32) {
                                    const int32_t * sp = (const int32_t *) nxt->op_params;
                                    if (sp[4] != 0 && (size_t) sp[0] == nxt->nb[1] && nxt->ne[0] == exp_args.output->ne[0] && nxt->ne[2] == 1 && nxt->ne[3] == 1) {
                                        target_ptr = (char *) nxt->data + (size_t) (uint32_t) sp[3];
                                        target_nb1 = nxt->nb[1];
                                        final_end  = exp_end + 1;
                                    }
                                }
                            }
                            const uintptr_t t0 = (uintptr_t) target_ptr;
                            const uintptr_t t1 = t0 + (size_t) exp_args.output->ne[1] * target_nb1;
                            const uintptr_t s0 = (uintptr_t) args.dst->data;
                            const uintptr_t s1 = s0 + ggml_nbytes(args.dst);
                            bool ov = (s0 < t1 && t0 < s1);
                            const ggml_tensor * inps[6] = { node->src[0], node->src[1], args.vis_tails, args.vis_starts, exp_args.cells, exp_args.tail };
                            for (const ggml_tensor * inp_t : inps) {
                                if (!inp_t || !inp_t->data) continue;
                                const uintptr_t a0 = (uintptr_t) inp_t->data;
                                const uintptr_t a1 = a0 + ggml_nbytes(inp_t);
                                if ((a0 < t1 && t0 < a1) || (a0 < s1 && s0 < a1)) { ov = true; break; }
                            }
                            if (!ov) {
                                // Scan forward in this layer's strips to convert W_f16 ONCE [0, w_max_M) instead of 16 deltas!
                                const ggml_tensor * w_root = node->src[0]->view_src ? node->src[0]->view_src : node->src[0];
                                const void * w_data = node->src[0]->data;
                                int w_max_M = (int) node->src[0]->ne[1];
                                const int scan_lim = std::min(cgraph->n_nodes, i + 1024);
                                for (int k = final_end + 1; k < scan_lim; ++k) {
                                    const ggml_tensor * tk = cgraph->nodes[k];
                                    if (tk->op == GGML_OP_MUL_MAT && tk->src[0] && tk->src[0]->data == w_data) {
                                        const ggml_tensor * rk = tk->src[0]->view_src ? tk->src[0]->view_src : tk->src[0];
                                        if (rk == w_root && tk->src[0]->ne[0] == 128 && (int) tk->src[0]->ne[1] > w_max_M) {
                                            w_max_M = (int) tk->src[0]->ne[1];
                                        }
                                    }
                                }
                                if (pao_npu_win_exact()) {
                                    pao_npu_wait_span(cgraph->nodes, cgraph->n_nodes, i + 1, final_end);
                                }
                                ggml_cuda_pao_p20_idx_score_topk_expand(
                                        *cuda_ctx, node->src[0], node->src[1], args.dst, w_max_M,
                                        args.vis_tails  ? (const int32_t *) args.vis_tails->data  : nullptr,
                                        args.vis_starts ? (const int32_t *) args.vis_starts->data : nullptr,
                                        (const char *) exp_args.cells->data, exp_args.cells->nb[1],
                                        (const char *) exp_args.tail->data,  exp_args.tail->nb[1],
                                        target_ptr, target_nb1);
                                return final_end - i;
                            }
                        }
                    }
                }
            }
            if (pao_npu_win_exact()) {
                pao_npu_wait_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + count - 1);
            }
            ggml_cuda_mmb_idx_score(*cuda_ctx, node->src[0], node->src[1], args.dst,
                args.vis_tails  ? (const int32_t *) args.vis_tails->data  : nullptr,
                args.vis_starts ? (const int32_t *) args.vis_starts->data : nullptr);
            return count - 1;
        }
    }

    // prefill shared-expert merge: SIGMOID(gate [1, T]) -> MUL(shexp [n, T], gate) -> ADD(moe_out, .) in one kernel
    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID && i + 2 < cgraph->n_nodes &&
            node->type == GGML_TYPE_F32 && node->ne[0] == 1 && ggml_nrows(node) >= 2 && getenv("GGML_CUDA_DISABLE_SGMA") == nullptr) {
        ggml_tensor * mul = cgraph->nodes[i + 1];
        ggml_tensor * add = cgraph->nodes[i + 2];
        const ggml_tensor * gate = node->src[0];
        if (mul->op == GGML_OP_MUL && add->op == GGML_OP_ADD && mul->src[1] == node && (add->src[0] == mul || add->src[1] == mul)) {
            const ggml_tensor * src   = mul->src[0];
            const ggml_tensor * other = add->src[0] == mul ? add->src[1] : add->src[0];
            auto aliases_ok = [&](const ggml_tensor * t) {   // disjoint from out, or the same elements in place
                const uintptr_t a0 = (uintptr_t) t->data, a1 = a0 + ggml_nbytes(t), b0 = (uintptr_t) add->data, b1 = b0 + ggml_nbytes(add);
                return !(a0 < b1 && b0 < a1) || (t->data == add->data && ggml_are_same_layout(t, add));
            };
            if (gate->type == GGML_TYPE_F32 && ggml_is_contiguous(gate) && src->type == GGML_TYPE_F32 && other->type == GGML_TYPE_F32 &&
                    add->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 && ggml_is_contiguous(src) && ggml_is_contiguous(other) &&
                    ggml_is_contiguous(add) && ggml_are_same_shape(src, add) && ggml_are_same_shape(other, add) &&
                    ggml_are_same_shape(mul, add) && ggml_nrows(add) == ggml_nelements(node) && other != mul &&
                    !ggml_cuda_mmb_is_bf16_only(*cuda_ctx, add) && aliases_ok(src) && aliases_ok(other) && aliases_ok(gate) &&
                    ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { i + 2 })) {
                if (pao_npu_win_exact()) {
                    pao_npu_wait_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 2);
                }
                ggml_cuda_op_sigmoid_gate_mul_add(*cuda_ctx, gate, src, other, add);
                return 2;
            }
        }
    }

    // qwen4exp GDN: ssm_beta / ssm_alpha, two narrow F32-weight GEMMs on the same activations, in one pass over them.
    // The second node's output is written early, so it must not overlap anything the nodes in between touch.
    if (node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_F32 && node->src[0]->ne[1] <= 64 && node->src[1]->type == GGML_TYPE_F32 &&
            node->src[1]->ne[1] * node->src[1]->ne[2] >= 512 && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc) &&
            getenv("GGML_CUDA_DISABLE_F32_DUAL") == nullptr && ggml_cuda_mmb_supported_mm(*cuda_ctx, node->src[0], node->src[1], node)) {
        for (int j = i + 1; j < cgraph->n_nodes && j <= i + 8; ++j) {
            ggml_tensor * n2 = cgraph->nodes[j];
            if (!(n2->op == GGML_OP_MUL_MAT && n2->src[1] == node->src[1] && n2->src[0]->type == GGML_TYPE_F32 &&
                    n2->src[0]->ne[0] == node->src[0]->ne[0] && n2->src[0]->ne[1] <= 64 && n2->src[2] == nullptr &&
                    ggml_cuda_mmb_supported_mm(*cuda_ctx, n2->src[0], n2->src[1], n2))) {
                continue;
            }
            auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
                if (!a || !b || !a->data || !b->data) return false;
                const uintptr_t a0 = (uintptr_t) a->data, a1 = a0 + ggml_nbytes(a), b0 = (uintptr_t) b->data, b1 = b0 + ggml_nbytes(b);
                return a0 < b1 && b0 < a1;
            };
            bool ok = !overlaps(n2, node) && !overlaps(n2, node->src[1]);
            for (int k = i + 1; ok && k < j; ++k) {
                const ggml_tensor * t = cgraph->nodes[k];
                ok = !overlaps(n2, t);
                for (int sidx = 0; ok && sidx < GGML_MAX_SRC && t->src[sidx]; ++sidx) ok = !overlaps(n2, t->src[sidx]);
            }
            if (ok) {
                if (pao_npu_win_exact()) {
                    pao_npu_wait_span(cgraph->nodes, cgraph->n_nodes, i + 1, j);
                }
                if (ggml_cuda_mmb_f32_dual(*cuda_ctx, node->src[0], n2->src[0], node->src[1], node, n2)) {
                    s_precomputed[n2] = 0;
                    return GGML_CUDA_FUSED_SELF;
                }
            }
            break;
        }
    }

    // P4-L2: dual RF4 (type 101) GEMM (ssm_beta + ssm_alpha) with inline F32->F16 under PAOAI_MMB_V2=1
    if (const int j_rf4 = ggml_cuda_pao_mmb_rf4_dual_match(*cuda_ctx, cgraph, i); j_rf4 > i) {
        ggml_tensor * n2 = cgraph->nodes[j_rf4];
        pao_npu_wait_span(cgraph->nodes, cgraph->n_nodes, j_rf4, j_rf4);
        if (ggml_cuda_mmb_rf4_dual(*cuda_ctx, node->src[0], n2->src[0], node->src[1], node, n2)) {
            s_precomputed[n2] = 0;
            return GGML_CUDA_FUSED_SELF;
        }
    }

    // PaoAI (Mini-spec MG): M2, only with its setting on (off: not called); below the two product matchers above, which keep their
    // first claim on a product as today
    if (node->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(node, 1) == GGML_HINT_SRC0_IS_HADAMARD && ggml_cuda_pao_mg_on(2)) {
        const int taken = ggml_cuda_pao_try_attnout16(cuda_ctx, cgraph, i);
        if (taken > 0) {
            return taken;
        }
    }

    // chunked GDN prefill: RMS_NORM(view of the GDN output) -> MUL(w) -> MUL(sigmoid/silu(z)) is applied by the scan kernel
    // as its epilogue (rms_rows_f32<true> math), so the pre-norm output never round-trips through memory
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_norm_gated_match m;
        int j = -1, sk = 0, r_sig = -1;
        if (ggml_cuda_gdn_out_norm_match(*cuda_ctx, cgraph, i, j, m, sk, r_sig)) {
            ggml_tensor * r = cgraph->nodes[j];
#ifdef GGML_PAO_NPU
            static const bool paoai_gdn_z_wait_late = [] {
                const char * e = getenv("PAOAI_GDN_Z_WAIT_LATE");
                return e && strcmp(e, "1") == 0;
            }();
            const bool z_wait_late = paoai_gdn_z_wait_late && pao_npu_enabled() && !pao_npu_defer_mode() && pao_npu_win_exact();
            PaoNpuDefer zde = {};
            bool z16 = false;
            if (paoai_p2_gdn_outnorm()) {
                if (!z_wait_late) {
                    pao_npu_wait_span(cgraph->nodes, cgraph->n_nodes, pao_npu_win_exact() ? j : r_sig, pao_npu_win_exact() ? j + sk : r_sig);
                }
                z16 = ggml_cuda_pao_defer_operand(m.z, 2, true, zde, (const void *) cuda_ctx->stream());
            } else if (pao_npu_win_exact() && !z_wait_late) {
                pao_npu_wait_span(cgraph->nodes, cgraph->n_nodes, j, j + sk);
            }
#endif
            uint16_t * dst16 = ggml_cuda_bf16_for_mmb_reader(*cuda_ctx, cgraph, j + sk, m.dst);
            bool skip_f32 = dst16 && ggml_cuda_mmb_is_bf16_only(*cuda_ctx, m.dst);
            bool out16_is_f16 = false;
            if (!dst16 && paoai_p2_gdn_outnorm()) {
                dst16 = ggml_cuda_f16_for_rf4_reader(*cuda_ctx, cgraph, j + sk, m.dst, skip_f32);
                out16_is_f16 = dst16 != nullptr;
            }
            float * dst32 = (dst16 && skip_f32) ? nullptr : (float *) m.dst->data;
#ifdef GGML_PAO_NPU
            ggml_cuda_gdn_set_out_norm(node, (const float *) m.w->data, z16 ? nullptr : (const float *) m.z->data,
                dst32, dst16, m.eps, z16 ? zde.c16 : nullptr, z16 ? zde.flag : nullptr, z16 ? zde.bit : 0u,
                z16 ? m.z->data : nullptr, m.silu, out16_is_f16, z_wait_late ? ggml_nbytes(m.z) : 0);
#else
            ggml_cuda_gdn_set_out_norm(node, (const float *) m.w->data, (const float *) m.z->data,
                dst32, dst16, m.eps, nullptr, nullptr, 0u, nullptr, m.silu, out16_is_f16);
#endif
            s_precomputed[r] = sk;
        }
    }

    // routed gate/up + SwiGLU on the BF16 WMMA path from 512 tokens: ahead of the MMQ-based expert fusions below,
    // which yield to MMB whenever it supports the GEMM
    if (node->op == GGML_OP_MUL_MAT_ID && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT_ID &&
            cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
        ggml_tensor * glu  = cgraph->nodes[i + 2];
        ggml_tensor * gate = glu->src[0];
        ggml_tensor * up   = glu->src[1];
        const bool paired = (gate == node && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == node);
        if (paired && ggml_cuda_mmb_supported_glu(*cuda_ctx, gate->src[0], up->src[0], up->src[1], up->src[2], glu) &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU }, { i + 2 })) {
            const int out_nodes[] = { i + 2 };
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, out_nodes, 1)) {
                if (pao_npu_win_exact()) pao_npu_wait_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 2);
                ggml_cuda_mul_mat_id_mmb_glu(*cuda_ctx, gate->src[0], up->src[0], up->src[1], up->src[2], glu);
                return 2;
            }
        }
    }

    // qwen4exp prefill convolutions: the concat writes only the columns its history copies read, and one kernel
    // replaces the tap chain (PLE) or the ssm_conv + SiLU (Gated DeltaNet). Both decisions come from the same matcher.
    if (node->op == GGML_OP_CONCAT || node->op == GGML_OP_CONT) {
        ggml_cuda_ple_conv_match pm;
        if (node->op == GGML_OP_CONCAT && ggml_cuda_ple_conv_match_at_concat(cgraph, i, pm)) {
            if (pao_npu_win_exact()) pao_npu_wait_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 1);
#ifdef GGML_PAO_NPU
            ggml_cuda_pao_defer_flush_srcs(node);   // PaoAI (PH1): this path reads the sources as F32
#endif
            ggml_cuda_ple_conv_write_tail(*cuda_ctx, pm);
            return 1; // the concat and the no-op view after it
        }
        if (node->op == GGML_OP_CONT && ggml_cuda_ple_conv_match_at_tap(cgraph, i, pm)) {
            const int p13_m = ggml_cuda_pao_35b_p13_fuse_mask();
            if ((p13_m & 4) != 0 && pm.C == 8192) {
                auto p13_skip_v = [&](int idx) -> int {
                    while (idx < cgraph->n_nodes && (cgraph->nodes[idx]->op == GGML_OP_VIEW || cgraph->nodes[idx]->op == GGML_OP_RESHAPE)) ++idx;
                    return idx;
                };
                int j = p13_skip_v(pm.silu_idx + 1);
                const ggml_tensor * conv_t = pm.out;
                if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_CONT && cgraph->nodes[j]->src[0] == pm.out) {
                    conv_t = cgraph->nodes[j];
                    j = p13_skip_v(j + 1);
                }
                auto p13_root = [](const ggml_tensor * t) { while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) t = t->src[0]; return t; };
                if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_ADD) {
                    const ggml_tensor * a1 = cgraph->nodes[j];
                    const bool r0 = (p13_root(a1->src[0]) == conv_t || p13_root(a1->src[0]) == pm.out);
                    const bool r1 = (p13_root(a1->src[1]) == conv_t || p13_root(a1->src[1]) == pm.out);
                    if (r0 != r1) {
                        const ggml_tensor * gated_t = r0 ? a1->src[1] : a1->src[0];
                        int j2 = p13_skip_v(j + 1);
                        if (j2 < cgraph->n_nodes && cgraph->nodes[j2]->op == GGML_OP_ADD) {
                            ggml_tensor * a2 = cgraph->nodes[j2];
                            const bool s0 = (a2->src[0] == a1);
                            const bool s1 = (a2->src[1] == a1);
                            if (s0 != s1 && a2->type == GGML_TYPE_F32 && ggml_is_contiguous(a2) && ggml_nelements(a2) == pm.C * pm.T) {
                                const ggml_tensor * hidden_t = s0 ? a2->src[1] : a2->src[0];
                                if (hidden_t && hidden_t->type == GGML_TYPE_F32 && ggml_is_contiguous(hidden_t) &&
                                        gated_t && gated_t->type == GGML_TYPE_F32 && ggml_is_contiguous(gated_t) &&
                                        ggml_nelements(hidden_t) == pm.C * pm.T && ggml_nelements(gated_t) == pm.C * pm.T) {
                                    bool dead_ok = true;
                                    for (int k = j2 + 1; k < cgraph->n_nodes && dead_ok; ++k) {
                                        const ggml_tensor * tk = cgraph->nodes[k];
                                        if (ggml_cuda_pao_reads(tk, pm.out) || ggml_cuda_pao_reads(tk, conv_t) || ggml_cuda_pao_reads(tk, a1)) dead_ok = false;
                                    }
                                    const bool ov = ggml_cuda_pao_overlap(a2, pm.x) || ggml_cuda_pao_overlap(a2, pm.state) || ggml_cuda_pao_overlap(a2, pm.w);
                                    if (dead_ok && !ov) {
                                        const ggml_tensor * val_t = nullptr;
                                        const ggml_tensor * gs_t  = nullptr;
                                        if ((p13_m & 2) != 0 && gated_t->op == GGML_OP_MUL) {
                                            const ggml_tensor * g0 = gated_t->src[0], * g1 = gated_t->src[1];
                                            const ggml_tensor * rep = (g0 && g0->op == GGML_OP_REPEAT) ? g0 : ((g1 && g1->op == GGML_OP_REPEAT) ? g1 : nullptr);
                                            const ggml_tensor * sig = (rep == g0) ? g1 : g0;
                                            if (rep && sig && sig->op == GGML_OP_UNARY && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID) {
                                                const ggml_tensor * vr = p13_root(rep->src[0]);
                                                if (vr && ggml_is_contiguous(vr) && vr->type == GGML_TYPE_F32 && ggml_nelements(vr) == 2048 * pm.T &&
                                                        !ggml_cuda_pao_overlap(a2, vr) && !ggml_cuda_pao_overlap(a2, sig)) {
                                                    val_t = vr; gs_t = sig;
                                                }
                                            }
                                        }
                                        if (pao_npu_win_exact() && j2 > i) pao_npu_wait_span(cgraph->nodes, cgraph->n_nodes, i + 1, j2);
                                        ggml_cuda_ple_conv_direct_add3(*cuda_ctx, pm, hidden_t, gated_t, val_t, gs_t, a2);
                                        return j2 - i;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (pao_npu_win_exact() && pm.silu_idx > i) pao_npu_wait_span(cgraph->nodes, cgraph->n_nodes, i + 1, pm.silu_idx);
            ggml_cuda_ple_conv_direct(*cuda_ctx, pm);
            return pm.silu_idx - i;
        }
    }
    // Phase TG-2 (TG2-L1): Qwen3.5 Gated DeltaNet speculative verify fusion (n_tokens = 2..16).
    if (node->op == GGML_OP_CONCAT && GGML_CUDA_CC_IS_AMD(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        ggml_cuda_gdn_verify_args vargs;
        const int vskip = ggml_cuda_try_gdn_verify_fusion(cgraph, i, vargs);
        if (vskip > 0) {
#ifdef GGML_PAO_NPU
            ggml_cuda_pao_defer_flush_srcs(node);
#endif
            pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + vskip);
            if ((ggml_cuda_pao_p17_bug3_mask() & 1) != 0 && vargs.out_tensor != nullptr && cuda_ctx->l4.q_on) {
                const int64_t row_len = vargs.S * vargs.H_v;
                if (vargs.n_tokens <= 8) {
                    vargs.out_q8 = paoai_l4_q_offer(*cuda_ctx, vargs.out_tensor, row_len, vargs.n_tokens, row_len, i + vskip + 1);
                } else if (vargs.n_tokens <= 16 && (ggml_cuda_pao_p17_bug3_mask() & 4) != 0) {
                    vargs.out_mmq = paoai_l4_mmq_offer(*cuda_ctx, vargs.out_tensor, row_len, vargs.n_tokens, row_len, 0 /*MMQ_Q8_1_DS_LAYOUT_D4*/, i + vskip + 1);
                }
            }
            ggml_cuda_op_gdn_verify_fused(*cuda_ctx, vargs);
            if (paoai_gdn_verify_stats_enabled()) {
                static std::atomic<int64_t> g_gdn_verify_matches{0};
                const int64_t n = ++g_gdn_verify_matches;
                if (n <= 48 || n % 48 == 0) {
                    fprintf(stderr, "PaoAI GDN_VERIFY_FUSE: matches=%lld n_tok=%lld rp=%d\n",
                            (long long) n, (long long) vargs.n_tokens, (int) vargs.is_rp);
                }
            }
            return vskip;
        }
    }
    if (node->op == GGML_OP_CONCAT || node->op == GGML_OP_SSM_CONV) {
        ggml_cuda_gdn_conv_match gm;
        if (node->op == GGML_OP_CONCAT && ggml_cuda_gdn_conv_match_at_concat(cgraph, i, gm)) {
            if (pao_npu_win_exact() && gm.next_is_noop) pao_npu_wait_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 1);
#ifdef GGML_PAO_NPU
            PaoNpuDefer qde = {};
            if (paoai_p2_gdn_conv() && ggml_cuda_pao_defer_operand(gm.x, 1, true, qde, (const void *) cuda_ctx->stream())) {
                // Keep entry in dtab for SSM_CONV / GDN; do not release here.
                ggml_cuda_gdn_conv_write_tail_c16(*cuda_ctx, gm, qde.c16, qde.flag, qde.bit);
            } else {
                ggml_cuda_pao_defer_flush_srcs(node);   // PaoAI (PH1): this path (and the chunked GDN after it) reads qkv as F32
                ggml_cuda_gdn_conv_write_tail(*cuda_ctx, gm);
            }
#else
            ggml_cuda_gdn_conv_write_tail(*cuda_ctx, gm);
#endif
            return gm.next_is_noop ? 1 : GGML_CUDA_FUSED_SELF; // skip next node only when it is a view/noop
        }
        if (node->op == GGML_OP_SSM_CONV && ggml_cuda_gdn_conv_match_at_conv(cgraph, i, gm)) {
#ifdef GGML_PAO_NPU
            PaoNpuDefer qde = {};
            const bool q16 = paoai_p2_gdn_conv() &&
                ggml_cuda_pao_defer_operand(gm.x, 1, true, qde, (const void *) cuda_ctx->stream());
#endif
            // chunked GDN prefill: if the SiLU output is read only through the q/k/v views of one chunk-eligible
            // GATED_DELTA_NET (q/k through the fused L2 norms), the chunk kernels compute the conv themselves
            int i_rms = -1, last = -1, ig = -1;
            const ggml_tensor * q_raw = nullptr, * k_raw = nullptr;
            float eps = 0.0f, mul = 1.0f;
            if (ggml_cuda_gdn_conv_chunk_match(*cuda_ctx, cgraph, i, gm, i_rms, last, ig, q_raw, k_raw, eps, mul)) {
                if (pao_npu_win_exact()) pao_npu_wait_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 1);
                const ggml_tensor * gdn = cgraph->nodes[ig];
                ggml_cuda_gdn_set_qk_norm(gdn, q_raw, k_raw, eps, mul);
#ifdef GGML_PAO_NPU
                ggml_cuda_gdn_set_conv(gdn, q16 ? nullptr : (const float *) gm.x->data, (const float *) gm.state->data,
                    (const float *) gm.w->data, gm.C, (int64_t) (q_raw->view_offs / 4),
                    (int64_t) (k_raw->view_offs / 4), (int64_t) (gdn->src[2]->view_offs / 4),
                    q16 ? qde.c16 : nullptr, q16 ? qde.flag : nullptr, q16 ? qde.bit : 0u, q16 ? gm.x->data : nullptr);
#else
                ggml_cuda_gdn_set_conv(gdn, (const float *) gm.x->data, (const float *) gm.state->data,
                    (const float *) gm.w->data, gm.C, (int64_t) (q_raw->view_offs / 4),
                    (int64_t) (k_raw->view_offs / 4), (int64_t) (gdn->src[2]->view_offs / 4));
#endif
                s_precomputed[cgraph->nodes[i_rms]] = last - i_rms;
                return 1;
            }
#ifdef GGML_PAO_NPU
            if (pao_npu_win_exact()) pao_npu_wait_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 1);
            if (q16) {
                ggml_cuda_gdn_conv_direct_c16(*cuda_ctx, gm, qde.c16, qde.flag, qde.bit);
                pao_npu_defer_done(gm.x->data);
            } else {
                ggml_cuda_gdn_conv_direct(*cuda_ctx, gm);
            }
#else
            if (pao_npu_win_exact()) pao_npu_wait_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 1);
            ggml_cuda_gdn_conv_direct(*cuda_ctx, gm);
#endif
            return 1;
        }
    }
    if (node->op == GGML_OP_UNARY && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        ggml_cuda_idx_relu_sum_args args;
        const int count = ggml_cuda_match_idx_relu_sum(cgraph, i, args);
        if (count > 0) {
            if (pao_npu_win_exact() && count > 1) pao_npu_wait_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + count - 1);
            ggml_cuda_op_idx_relu_sum(*cuda_ctx, args);
            return count - 1;
        }
    }



    // RDNA3.5 decode: consecutive single-column MUL_MATs that read the same activation vector (plain Q8_0/F32
    // matvecs, or a [mul_mat, mul_mat, glu] gate/up pair) are launched as one grouped kernel. The segments are
    // mutually independent, so the launch position of the first one is valid for all of them.
    if (getenv("GGML_CUDA_DISABLE_MMV_GROUP") == nullptr &&
            node->op == GGML_OP_MUL_MAT && node->src[2] == nullptr && ggml_cuda_mmv_group_seg_ok(node->src[0], node->src[1])) {
        const ggml_tensor * y = node->src[1];
        ggml_cuda_mmv_group_seg segs[GGML_CUDA_MMV_GROUP_MAX];
        int out_nodes[GGML_CUDA_MMV_GROUP_MAX];
        int nseg  = 0;
        int j     = i;
        int j_end = i; // index of the last node that belongs to the group
        while (j < cgraph->n_nodes && nseg < GGML_CUDA_MMV_GROUP_MAX) {
            ggml_tensor * n = cgraph->nodes[j];
            if (j > i && ggml_cuda_is_view_or_noop(n)) {
                j++;
                continue;
            }
            const bool is_mmv = n->op == GGML_OP_MUL_MAT && n->src[2] == nullptr && n->src[1] == y &&
                (n->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && n->type == GGML_TYPE_F32 && ggml_is_contiguous(n) &&
                ggml_cuda_mmv_group_seg_ok(n->src[0], y);
            if (!is_mmv) {
                break;
            }
            // gate/up pair followed by the GLU that combines them
            if (j + 2 < cgraph->n_nodes && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT && cgraph->nodes[j + 2]->op == GGML_OP_GLU) {
                ggml_tensor * n2  = cgraph->nodes[j + 1];
                ggml_tensor * glu = cgraph->nodes[j + 2];
                ggml_tensor * gate_n = nullptr;
                ggml_tensor * up_n   = nullptr;
                if (glu->src[0] == n && glu->src[1] == n2) {
                    gate_n = n;
                    up_n   = n2;
                } else if (glu->src[0] == n2 && glu->src[1] == n) {
                    gate_n = n2;
                    up_n   = n;
                }
                if (gate_n && n2->src[2] == nullptr && n2->src[1] == y && (n2->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                        up_n->src[0]->type == GGML_TYPE_Q8_0 && gate_n->src[0]->type == GGML_TYPE_Q8_0 &&
                        ggml_are_same_shape(up_n->src[0], gate_n->src[0]) && ggml_cuda_mmv_group_seg_ok(n2->src[0], y) &&
                        glu->type == GGML_TYPE_F32 && ggml_is_contiguous(glu) && ggml_nelements(glu) == up_n->src[0]->ne[1] &&
                        ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu) &&
                        ggml_can_fuse_subgraph(cgraph, j, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, { j + 2 })) {
                    segs[nseg].w         = up_n->src[0];
                    segs[nseg].gate      = gate_n->src[0];
                    segs[nseg].dst       = glu;
                    segs[nseg].glu_op    = ggml_get_glu_op(glu);
                    segs[nseg].glu_limit = ggml_get_op_params_f32(glu, 3);
                    out_nodes[nseg++] = j + 2;
                    j_end = j + 2;
                    j += 3;
                    continue;
                }
            }
            segs[nseg].w   = n->src[0];
            segs[nseg].dst = n;
            out_nodes[nseg++] = j;
            j_end = j;
            j++;
        }
        if (nseg >= 2 && ggml_cuda_check_fusion_memory_ranges(cgraph, i, j_end - i + 1, out_nodes, nseg)) {
            if (pao_npu_win_exact() && j_end > i) {
                for (int ks = i + 1; ks <= j_end; ks += PAO_NPU_FUSE_WINDOW + 1) {
                    const int ke = std::min(j_end, ks + PAO_NPU_FUSE_WINDOW);
                    pao_npu_wait_span(cgraph->nodes, cgraph->n_nodes, ks, ke);
                }
            }
            ggml_cuda_mmv_group(*cuda_ctx, y, segs, nseg);
            return j_end - i;
        }
    }

    // qwen4exp chunked Gated DeltaNet prefill: q/k L2 norms folded into the chunk kernels (ggml_cuda_gdn_qk_norm_match)
    if (node->op == GGML_OP_RMS_NORM && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc) &&
            getenv("GGML_CUDA_DISABLE_GDN_QKNORM") == nullptr) {
        int ig; const ggml_tensor * q_raw; const ggml_tensor * k_raw; float eps, mul;
        const int last = ggml_cuda_gdn_qk_norm_match(cgraph, i, ig, q_raw, k_raw, eps, mul);
        if (last > 0) {
            pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, last);
            ggml_cuda_gdn_set_qk_norm(cgraph->nodes[ig], q_raw, k_raw, eps, mul);
            return last - i;
        }
    }

    if (node->op == GGML_OP_L2_NORM && i + 2 < cgraph->n_nodes &&
        GGML_CUDA_CC_IS_AMD(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        ggml_tensor * k_view = cgraph->nodes[i + 1];
        ggml_tensor * k_norm = cgraph->nodes[i + 2];
        const ggml_tensor * q_view = node->src[0];
        const int out_nodes[] = { i, i + 2 };
        const bool graph_ok = k_view->op == GGML_OP_VIEW && k_norm->op == GGML_OP_L2_NORM &&
            k_norm->src[0] == k_view && (k_view->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
            (k_norm->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && ggml_node_get_use_count(cgraph, i + 1) == 1 &&
            (k_view->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
        const bool shape_ok = q_view && q_view->op == GGML_OP_VIEW && q_view->view_src &&
            q_view->view_src == k_view->view_src && node->ne[0] == 128 && ggml_are_same_shape(node, k_norm) &&
            ggml_are_same_shape(q_view, k_view) && q_view->type == GGML_TYPE_F32 && k_view->type == GGML_TYPE_F32 &&
            node->type == GGML_TYPE_F32 && k_norm->type == GGML_TYPE_F32;
        const bool layout_ok = shape_ok && ggml_is_contiguous_rows(q_view) && ggml_is_contiguous_rows(k_view) &&
            ggml_is_contiguous(node) && ggml_is_contiguous(k_norm) &&
            q_view->nb[1] == k_view->nb[1] && q_view->nb[2] == k_view->nb[2] && q_view->nb[3] == k_view->nb[3] &&
            k_view->view_offs == q_view->view_offs + ggml_row_size(q_view->type, q_view->ne[0])*q_view->ne[1] &&
            q_view->nb[2] > ggml_row_size(q_view->type, q_view->ne[0])*q_view->ne[1] && q_view->ne[2] <= UINT16_MAX/2;

        if (graph_ok && layout_ok && ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, out_nodes, 2)) {
            if (pao_npu_win_exact()) pao_npu_wait_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 2);
            ggml_cuda_op_l2_norm_dual_s128(*cuda_ctx, node, k_norm);
            return 2;
        }
    }

    // Qwen3.5 Gated DeltaNet decode step: conv + norms + gate + recurrence + state writes + gated rms norm
    if (node->op == GGML_OP_CONCAT && GGML_CUDA_CC_IS_AMD(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        ggml_cuda_gdn_decode_args args;
        const int nodes_to_skip = ggml_cuda_try_gdn_decode_fusion(cgraph, i, args);
        if (nodes_to_skip > 0) {
#ifdef GGML_PAO_NPU
            ggml_cuda_pao_defer_flush_srcs(node);   // PaoAI (PH1): the decode kernel reads the sources as F32
#endif
            // qwen4exp: the gated norm output only feeds sigmoid(z) * . -> ssm_out matvec. Apply the norm and the
            // gate in the prologue of the fused-quantize matvec instead of two more kernels.
            {
                const int norm_idx = i + nodes_to_skip; // MUL(rms_norm, w): the last node of the chain
                ggml_tensor * norm_out = cgraph->nodes[norm_idx];
                int j = norm_idx + 1;
                auto next_compute = [&](int & k) -> ggml_tensor * {
                    while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                        k++;
                    }
                    return k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
                };
                ggml_tensor * sig = next_compute(j);
                const int sig_idx = j;
                j++;
                ggml_tensor * mul = next_compute(j);
                const int mul_idx = j;
                j++;
                ggml_tensor * mm  = next_compute(j);
                const int mm_idx  = j;
                if (getenv("GGML_CUDA_DISABLE_GDN_GATE") == nullptr &&
                        sig && mul && mm && sig->op == GGML_OP_UNARY && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID &&
                        mul->op == GGML_OP_MUL && mm->op == GGML_OP_MUL_MAT && mm->src[2] == nullptr &&
                        (mm->src[1] == mul || (ggml_cuda_is_view_or_noop(mm->src[1]) && mm->src[1]->view_src == mul &&
                            ggml_is_contiguous(mm->src[1]) && ggml_nelements(mm->src[1]) == ggml_nelements(mul))) &&
                        ((mul->src[0] == sig && mul->src[1] == norm_out) || (mul->src[0] == norm_out && mul->src[1] == sig)) &&
                        sig->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 && ggml_is_contiguous(mul) &&
                        ggml_are_same_shape(sig, norm_out) && ggml_are_same_shape(mul, norm_out) &&
                        ggml_nelements(norm_out) == args.S * args.H_v && args.S == 128 &&
                        ggml_node_get_use_count(cgraph, norm_idx) == 1 && ggml_node_get_use_count(cgraph, sig_idx) == 1 &&
                        ggml_node_get_use_count(cgraph, mul_idx) == 1 &&
                        (norm_out->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && (sig->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        (mul->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        ggml_cuda_mul_mat_vec_q_fq_gdn_gate_ok(*cuda_ctx, mm, sig->src[0])) {
                    pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, mm_idx);
                    ggml_cuda_pool_alloc<float> attn(cuda_ctx->pool(), args.S * args.H_v);
                    ggml_cuda_op_gdn_decode_fused_prenorm(*cuda_ctx, args, attn.get());
                    ggml_cuda_mul_mat_vec_q_fq_gdn_gate(*cuda_ctx, mm, attn.get(), sig->src[0], args.norm_w_tensor, args.eps_rms);
                    return mm_idx - i;
                }
            }
            pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + nodes_to_skip);
            ggml_cuda_op_gdn_decode_fused(*cuda_ctx, args);
            return nodes_to_skip;
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            int count = match.node_count;
            const ggml_tensor * merge = nullptr;
            {   // shared-expert merge: ADD(reduction, ffn_shexp_gated) right after, with the reduction used only there
                const int nadd = i + match.node_count;
                if (ggml_cuda_mmb_blk16() && nadd < cgraph->n_nodes && ggml_node_has_n_uses(cgraph, i + match.node_count - 1, 1)) {
                    const ggml_tensor * add = cgraph->nodes[nadd];
                    if (add->op == GGML_OP_ADD && add->type == GGML_TYPE_F32 && ggml_is_contiguous(add) &&
                            ggml_are_same_shape(add, match.dst) && ggml_cuda_mmb_is_bf16_only(*cuda_ctx, add)) {
                        const ggml_tensor * o = add->src[0] == match.dst ? add->src[1] : (add->src[1] == match.dst ? add->src[0] : nullptr);
                        if (o && o->type == GGML_TYPE_F32 && ggml_is_contiguous(o) && ggml_are_same_shape(o, match.dst)) {
                            merge = o; match.dst = const_cast<ggml_tensor *>(add); count = match.node_count + 1;
                        }
                    }
                }
            }
            // prefill shared-expert merge right after: SIGMOID(gate [1, T]) -> MUL(shexp, .) -> ADD(reduction, .), the reduction
            // and the product used only there -> one kernel (bit-identical to reduction + sigmoid_gate_mul_add_f32)
            if (ggml_cuda_moe_sgma_enabled() && !merge && i + count + 2 < cgraph->n_nodes && ggml_node_has_n_uses(cgraph, i + count - 1, 1)) {
                ggml_tensor * sig = cgraph->nodes[i + count], * mul = cgraph->nodes[i + count + 1], * add = cgraph->nodes[i + count + 2];
                if (ggml_cuda_moe_sgma_tail(match, sig, mul, add) &&
                        ggml_node_has_n_uses(cgraph, i + count, 1) && ggml_node_has_n_uses(cgraph, i + count + 1, 1)) {
                    const int out_idx = i + count + 2;
                    if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, count + 3, &out_idx, 1)) {
                        pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, out_idx);
                        if (ggml_cuda_op_moe_weighted_reduction_sgma(*cuda_ctx, match.experts, match.expert_scale, match.weights,
                                                                     sig->src[0], mul->src[0], add)) {
                            return count + 2;
                        }
                    }
                }
            }
            const int output_idx = i + count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, count, &output_idx, 1)) {
                pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, output_idx);
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst, merge);
                return count - 1;
            }
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
            bool uses_ok = true;
            for (int j = i; uses_ok && j <= i + nodes_to_skip; ++j) {
                if (j == i + nodes_to_skip) {
                    continue;
                }
                const ggml_tensor * candidate = cgraph->nodes[j];
                int internal_uses = 0;
                for (int k = i; k <= i + nodes_to_skip; ++k) {
                    for (int src = 0; src < GGML_MAX_SRC; ++src) {
                        internal_uses += cgraph->nodes[k]->src[src] == candidate;
                    }
                }
                // The attention-score view is the one expected consumer after the snapshot copy.
                const int allowed_external = j == i ? 1 : 0;
                uses_ok = internal_uses + allowed_external == ggml_node_get_use_count(cgraph, j);
            }
            if (!uses_ok) {
                return 0;
            }
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + nodes_to_skip);
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // QS1 (spec QS-S3 E5): rp with its committed-state cpy and bank set_rows, one fused op // PaoAI QS1
    if (node->op == GGML_OP_GATED_DELTA_NET_RP) { // PaoAI QS1
        ggml_cuda_qs1_rp_fused qs1_fused; // PaoAI QS1
        const int qs1_skip = ggml_cuda_try_qs1_rp_fusion(cgraph, i, qs1_fused); // PaoAI QS1
        if (qs1_skip > 0) { // PaoAI QS1
            pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + qs1_skip);
            ggml_cuda_op_gated_delta_net_rp_fused(*cuda_ctx, node, qs1_fused); // PaoAI QS1
            g_qs1_fuse_count++; // PaoAI QS1
            return qs1_skip; // PaoAI QS1
        } // PaoAI QS1
    } // PaoAI QS1
    if (node->op == GGML_OP_GLU && i + 1 < cgraph->n_nodes && ggml_get_glu_op(node) == GGML_GLU_OP_SWIGLU && node->src[1] &&
            !ggml_cuda_mmb_is_bf16_only(*cuda_ctx, node) && !ggml_cuda_mmb_claims(*cuda_ctx, cgraph->nodes[i + 1])) {
        ggml_tensor * next = cgraph->nodes[i + 1];
        const bool has_ids = next->op == GGML_OP_MUL_MAT_ID;
        if (has_ids || next->op == GGML_OP_MUL_MAT) {
            const ggml_tensor * weights = next->src[0];
            const ggml_tensor * ids = has_ids ? next->src[2] : nullptr;
            const ggml_tensor * gate = node->src[0];
            const ggml_tensor * up = node->src[1];
            const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
            const int64_t mmq_cols = has_ids ? node->ne[2] : node->ne[1];
            const int64_t n_experts = has_ids ? weights->ne[2] : 0;
            const bool bad_padding_clear = ggml_backend_buffer_get_usage(weights->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                ggml_nbytes(weights) != ggml_backend_buffer_get_alloc_size(weights->buffer, weights) && weights->view_src;

            const bool target_qwen36 = node->ne[0] == 512 && next->ne[0] == 2048 &&
                (!has_ids || (gate->ne[1] == 8 && weights->ne[2] == 256));
            const bool target_qwen4exp = node->ne[0] == 640 && next->ne[0] == 2560 &&
                (!has_ids || (gate->ne[1] == 10 && weights->ne[2] == 512));
            const bool target_shape = target_qwen36 || target_qwen4exp;
            const bool p17_sw_types = (ggml_cuda_pao_p17_bug3_mask() & 4) != 0 && target_qwen36 && mmq_cols <= 16 &&
                (weights->type == GGML_TYPE_Q4_K || weights->type == GGML_TYPE_Q5_K ||
                 weights->type == GGML_TYPE_Q6_K || weights->type == GGML_TYPE_IQ4_NL);
            const bool weight_type_ok = weights->type == GGML_TYPE_Q8_0 ||
                (target_qwen4exp && weights->type == GGML_TYPE_IQ4_NL) || p17_sw_types;
            const bool shape_ok = target_shape && next->src[1] == node && gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 &&
                node->type == GGML_TYPE_F32 && next->type == GGML_TYPE_F32 && weight_type_ok &&
                ggml_are_same_shape(gate, up) && ggml_are_same_shape(gate, node) && gate->nb[0] == sizeof(float) && up->nb[0] == sizeof(float) &&
                gate->ne[3] == 1 && (has_ids ? gate->ne[1] == ids->ne[0] && gate->ne[2] == ids->ne[1] : gate->ne[2] == 1);
            const bool use_mmq = shape_ok && !bad_padding_clear && GGML_CUDA_CC_IS_RDNA3_5(cc) &&
                ggml_cuda_should_use_mmq(weights->type, cc, mmq_cols, n_experts);

            if (use_mmq && ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_GLU, next->op }, { i + 1 })) {
                pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 1);
                ggml_cuda_mul_mat_q_swiglu(*cuda_ctx, weights, ids, next, node);
                return 1;
            }
        }
    }

    // PaoAI (Mini-spec JY): a SwiGLU of two F32 tensors read next by F1 writes F1's f16 input itself, and its F32 output unless every
    // reader takes the f16 copy
    if (node->op == GGML_OP_GLU && ggml_get_glu_op(node) == GGML_GLU_OP_SWIGLU && node->type == GGML_TYPE_F32 && node->src[1] &&
        node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(node)) {
        bool skip_f32 = false;
        uint16_t * dst16 = ggml_cuda_f16_for_rf4_reader(*cuda_ctx, cgraph, i, node, skip_f32);
        if (dst16) {
            ggml_cuda_op_swiglu_f16(*cuda_ctx, node, dst16, !skip_f32);
            return GGML_CUDA_FUSED_SELF;
        }
    }

    if (node->op == GGML_OP_GLU && ggml_get_glu_op(node) == GGML_GLU_OP_SWIGLU && node->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(node)) {
        const bool is_b16_only = ggml_cuda_mmb_is_bf16_only(*cuda_ctx, node);
        if (is_b16_only && (ggml_cuda_pao_35b_p12_fuse_mask() & 4) != 0) {
            uint16_t * dst16 = ggml_cuda_mmb_slot_reserve(*cuda_ctx, 4, node, (size_t) ggml_nelements(node));
            if (dst16) {
                ggml_cuda_op_swiglu(*cuda_ctx, node, dst16, false);
                return GGML_CUDA_FUSED_SELF;
            }
        }
        if (!is_b16_only) {
            uint16_t * dst16 = ggml_cuda_bf16_for_mmb_reader(*cuda_ctx, cgraph, i, node);
            if (dst16) {
                ggml_cuda_op_swiglu(*cuda_ctx, node, dst16, true);
                return GGML_CUDA_FUSED_SELF;
            }
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * clamp   = nullptr;
            const ggml_tensor * scale   = nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                if (args.prob_bias) {
                    bias = cgraph->nodes[i_probs + 2]->src[1];
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                            GGML_OP_GET_ROWS });
                    out_nodes[0] = i_probs + 4;
                } else {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                    out_nodes[0] = i_probs + 3;
                }
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(),
                               { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                    clamp = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {
                    pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + (int) ops.size() - 1);
                    if (ggml_cuda_try_topk_moe(*cuda_ctx, cgraph, i, ops.size(), out_nodes, logits, weights, ids, clamp,
                                               scale, bias, args)) {
                        return ops.size() - 1;
                    }
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids)) {
                    pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + (int) ops.size() - 1);
                    if (ggml_cuda_try_topk_moe(*cuda_ctx, cgraph, i, ops.size(), out_nodes, logits, weights, ids, clamp,
                                               scale, bias, args)) {
                        return ops.size() - 1;
                    }
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 2);
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 4);
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // Shared expert gate for one token: mul_mat(w [n_embd, 1], y) -> sigmoid -> mul -> add [-> add]
    // (Qwen3.5 adds the residual in a second add, qwen4exp folds the result into the hyper-connection instead)
    if (node->op == GGML_OP_MUL_MAT && i + 3 < cgraph->n_nodes && node->type == GGML_TYPE_F32 &&
        node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32 &&
        node->src[0]->ne[0] % 2 == 0 && ggml_nelements(node->src[0]) == node->src[0]->ne[0] &&
        ggml_nelements(node->src[1]) == node->src[0]->ne[0] &&
        ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node->src[1]) && ggml_nelements(node) == 1 &&
        cgraph->nodes[i + 1]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID &&
        cgraph->nodes[i + 1]->src[0] == node && cgraph->nodes[i + 2]->op == GGML_OP_MUL && cgraph->nodes[i + 3]->op == GGML_OP_ADD &&
        GGML_CUDA_CC_IS_AMD(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        // the fused kernel replays mul_mat_vec_f<float, float, 1, 256>: only valid where mmvf would pick that block size
        const int64_t ncols = node->src[0]->ne[0];
        const int     warp_size = ggml_cuda_info().devices[cuda_ctx->device].warp_size;
        int64_t block_size_best = warp_size;
        int64_t niter_best      = (ncols + 2*warp_size - 1) / (2*warp_size);
        for (int64_t block_size = 2*warp_size; block_size <= 256; block_size += warp_size) {
            const int64_t niter = (ncols + 2*block_size - 1) / (2*block_size);
            if (niter < niter_best) {
                niter_best      = niter;
                block_size_best = block_size;
            }
        }

        const bool two_adds = i + 4 < cgraph->n_nodes && cgraph->nodes[i + 4]->op == GGML_OP_ADD &&
            cgraph->nodes[i + 4]->src[0] == cgraph->nodes[i + 3];
        const bool subgraph_ok = block_size_best == 256 && warp_size == 32 && (two_adds ?
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_ADD }, { i + 4 }) :
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { i + 3 }));

        if (subgraph_ok) {
            const ggml_tensor * sigmoid = cgraph->nodes[i + 1];
            ggml_tensor * mul  = cgraph->nodes[i + 2];
            ggml_tensor * add0 = cgraph->nodes[i + 3];
            ggml_tensor * add1 = two_adds ? cgraph->nodes[i + 4] : nullptr;
            ggml_tensor * out  = two_adds ? add1 : add0;
            const ggml_tensor * gate = mul->src[0] == sigmoid ? mul->src[0] : mul->src[1];
            const ggml_tensor * src  = gate == mul->src[0] ? mul->src[1] : mul->src[0];
            const ggml_tensor * other = add0->src[0] == mul ? add0->src[1] : add0->src[0];
            const ggml_tensor * residual = two_adds ? (add1->src[0] == add0 ? add1->src[1] : add1->src[0]) : nullptr;
            const uintptr_t dst_begin = (uintptr_t) out->data;
            const uintptr_t dst_end = dst_begin + ggml_backend_buft_get_alloc_size(out->buffer->buft, out);
            const auto safe_output_alias = [&](const ggml_tensor * input) {
                const uintptr_t begin = (uintptr_t) input->data;
                const uintptr_t end = begin + ggml_backend_buft_get_alloc_size(input->buffer->buft, input);
                return !(begin < dst_end && dst_begin < end) || (input->data == out->data && ggml_are_same_layout(input, out));
            };
            const bool residual_ok = !two_adds || (residual != mul && residual != add0 && residual->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(mul, residual) && ggml_is_contiguous(residual) && safe_output_alias(residual));
            if (gate == sigmoid && ggml_nelements(sigmoid) == 1 && (add0->src[0] == mul || add0->src[1] == mul) &&
                other != mul && residual_ok &&
                mul->type == GGML_TYPE_F32 && src->type == GGML_TYPE_F32 && other->type == GGML_TYPE_F32 &&
                mul->ne[0] == ncols && ggml_nelements(mul) == ncols && ggml_are_same_shape(mul, src) && ggml_are_same_shape(mul, other) &&
                ggml_are_same_shape(mul, out) &&
                ggml_is_contiguous(src) && ggml_is_contiguous(other) && ggml_is_contiguous(out) &&
                safe_output_alias(src) && safe_output_alias(other) && safe_output_alias(node->src[1])) {
                pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, two_adds ? i + 4 : i + 3);
                ggml_cuda_op_shared_gate_mul_add(*cuda_ctx, node, src, other, residual, out);
                return two_adds ? 4 : 3;
            }
        }
    }

    if (node->op == GGML_OP_MUL && node->ne[0] == 2048 && i + 2 < cgraph->n_nodes &&
        ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_ADD }, { i + 2 })) {
        ggml_tensor * add0 = cgraph->nodes[i + 1];
        ggml_tensor * add1 = cgraph->nodes[i + 2];
        const ggml_tensor * src = ggml_are_same_shape(node, node->src[0]) ? node->src[0] : node->src[1];
        const ggml_tensor * gate = src == node->src[0] ? node->src[1] : node->src[0];
        const ggml_tensor * other = add0->src[0];
        const ggml_tensor * residual = add1->src[1];
        const uintptr_t gate_begin = (uintptr_t) gate->data;
        const uintptr_t gate_end = gate_begin + ggml_backend_buft_get_alloc_size(gate->buffer->buft, gate);
        const uintptr_t dst_begin = (uintptr_t) add1->data;
        const uintptr_t dst_end = dst_begin + ggml_backend_buft_get_alloc_size(add1->buffer->buft, add1);
        const bool gate_overlap = gate_begin < dst_end && dst_begin < gate_end;
        const auto safe_output_alias = [&](const ggml_tensor * input) {
            const uintptr_t begin = (uintptr_t) input->data;
            const uintptr_t end = begin + ggml_backend_buft_get_alloc_size(input->buffer->buft, input);
            return !(begin < dst_end && dst_begin < end) || (input->data == add1->data && ggml_are_same_layout(input, add1));
        };

        if (add0->src[1] == node && add1->src[0] == add0 && other != node && residual != node && residual != add0 &&
            node->type == GGML_TYPE_F32 &&
            src->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32 && other->type == GGML_TYPE_F32 && residual->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(node, src) && ggml_are_same_shape(node, other) && ggml_are_same_shape(node, residual) &&
            gate->ne[0] == 1 && gate->ne[1] == node->ne[1] && gate->ne[2] == node->ne[2] && gate->ne[3] == node->ne[3] &&
            ggml_is_contiguous(src) && ggml_is_contiguous(gate) && ggml_is_contiguous(other) &&
            ggml_is_contiguous(residual) && ggml_is_contiguous(add1) && !gate_overlap &&
            safe_output_alias(src) && safe_output_alias(other) && safe_output_alias(residual) &&
            ggml_nelements(add1) <= int64_t(INT_MAX) * 256) {
            pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 2);
            ggml_cuda_op_shared_mul_add(*cuda_ctx, node, other, residual, add1);
            return 2;
        }
    }

    // qwen4exp IQ4_NL routed down projection followed by the 10-expert weighted sum. Compute all selected
    // experts for one output row in a wave and apply their routing weights immediately, avoiding the
    // [n_embd, n_used] intermediate and its separate reduction launch.
    if (getenv("GGML_CUDA_DISABLE_WEIGHTED_DOWN") == nullptr &&
            node->op == GGML_OP_MUL_MAT_ID && i + 20 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
            !ggml_cuda_mmb_claims(*cuda_ctx, node)) {
        constexpr int n_used = 10;
        constexpr int n_ops  = 2 + n_used + (n_used - 1);
        ggml_tensor * mul = cgraph->nodes[i + 1];
        const ggml_tensor * experts = ggml_are_same_shape(mul, mul->src[0]) ? mul->src[0] : mul->src[1];
        const ggml_tensor * weights = experts == mul->src[0] ? mul->src[1] : mul->src[0];
        const int output_idx = i + n_ops - 1;
        ggml_tensor * output = cgraph->nodes[output_idx];
        bool valid = experts == node && node->ne[1] == n_used &&
            ggml_cuda_mul_mat_id_weighted_rdna3_5_ok(experts, weights, output);

        for (int j = 0; valid && j < n_used; ++j) {
            const ggml_tensor * view = cgraph->nodes[i + 2 + j];
            valid = view->op == GGML_OP_VIEW && view->src[0] == mul &&
                view->ne[0] == mul->ne[0] && view->ne[1] == mul->ne[2] && view->ne[2] == 1 && view->ne[3] == 1 &&
                view->nb[0] == sizeof(float) && view->nb[1] == mul->nb[2] && view->view_offs == size_t(j) * mul->nb[1];
        }
        const int add_start = i + 2 + n_used;
        if (valid) {
            const ggml_tensor * first = cgraph->nodes[add_start];
            valid = first->op == GGML_OP_ADD && first->src[0] == cgraph->nodes[i + 2] && first->src[1] == cgraph->nodes[i + 3];
        }
        for (int j = 2; valid && j < n_used; ++j) {
            const ggml_tensor * add = cgraph->nodes[add_start + j - 1];
            valid = add->op == GGML_OP_ADD && add->src[0] == cgraph->nodes[add_start + j - 2] && add->src[1] == cgraph->nodes[i + 2 + j];
        }
        if (valid) {
            std::vector<ggml_op> ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL };
            ops.insert(ops.end(), n_used, GGML_OP_VIEW);
            ops.insert(ops.end(), n_used - 1, GGML_OP_ADD);
            const int out_nodes[] = { output_idx };
            if (ggml_can_fuse_subgraph(cgraph, i, n_ops, ops.data(), out_nodes, 1) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, output_idx);
                ggml_cuda_mul_mat_id_weighted_rdna3_5(*cuda_ctx, experts, weights, output);
                return n_ops - 1;
            }
        }
    }

    if (node->op == GGML_OP_MUL && node->type == GGML_TYPE_F32 && node->ne[0] % 4 == 0 &&
        node->ne[3] == 1 && node->ne[1] >= 2 && node->ne[1] <= 16) {
        const int n_expert_used = node->ne[1];
        const int n_ops = 2 * n_expert_used;
        if (i + n_ops <= cgraph->n_nodes) {
            std::vector<ggml_op> ops = { GGML_OP_MUL };
            ops.insert(ops.end(), n_expert_used, GGML_OP_VIEW);
            ops.insert(ops.end(), n_expert_used - 1, GGML_OP_ADD);
            const int output_idx = i + n_ops - 1;

            if (ggml_can_fuse_subgraph(cgraph, i, n_ops, ops.data(), &output_idx, 1)) {
                const ggml_tensor * experts = ggml_are_same_shape(node, node->src[0]) ? node->src[0] : node->src[1];
                const ggml_tensor * weights = experts == node->src[0] ? node->src[1] : node->src[0];
                ggml_tensor * output = cgraph->nodes[output_idx];
                bool valid = experts->op == GGML_OP_MUL_MAT_ID && experts->type == GGML_TYPE_F32 && weights->type == GGML_TYPE_F32 &&
                    experts->ne[0] == node->ne[0] && experts->ne[1] == n_expert_used && experts->ne[2] == node->ne[2] &&
                    experts->ne[3] == 1 && weights->ne[0] == 1 && weights->ne[1] == n_expert_used &&
                    weights->ne[2] == node->ne[2] && weights->ne[3] == 1 &&
                    ggml_is_contiguous(experts) && ggml_is_contiguous(weights) && ggml_is_contiguous(output) &&
                    output->type == GGML_TYPE_F32 && output->ne[0] == node->ne[0] && output->ne[1] == node->ne[2] &&
                    output->ne[2] == 1 && output->ne[3] == 1 && ggml_nelements(output) <= UINT32_MAX;

                for (int j = 0; valid && j < n_expert_used; ++j) {
                    const ggml_tensor * view = cgraph->nodes[i + 1 + j];
                    valid = view->src[0] == node && view->ne[0] == node->ne[0] && view->ne[1] == node->ne[2] &&
                        view->ne[2] == 1 && view->ne[3] == 1 && view->nb[0] == sizeof(float) &&
                        view->nb[1] == node->nb[2] && view->view_offs == size_t(j) * node->nb[1];
                }

                const int add_start = i + 1 + n_expert_used;
                if (valid) {
                    const ggml_tensor * first = cgraph->nodes[add_start];
                    valid = first->src[0] == cgraph->nodes[i + 1] && first->src[1] == cgraph->nodes[i + 2];
                }
                for (int j = 2; valid && j < n_expert_used; ++j) {
                    const ggml_tensor * add = cgraph->nodes[add_start + j - 1];
                    valid = add->src[0] == cgraph->nodes[add_start + j - 2] && add->src[1] == cgraph->nodes[i + 1 + j];
                }

                if (valid) {
                    pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, output_idx);
                    ggml_cuda_op_weighted_expert_sum(*cuda_ctx, node, output, n_expert_used);
                    return n_ops - 1;
                }
            }
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + n_fuse - 1);
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    if ((node->op == GGML_OP_MUL_MAT_ID || node->op == GGML_OP_MUL_MAT) && i + 1 < cgraph->n_nodes) {
        ggml_tensor * next = cgraph->nodes[i + 1];
        const ggml_tensor * src0 = node->src[0];
        const ggml_tensor * src0_next = next->src[0];
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;

        const bool has_ids = node->op == GGML_OP_MUL_MAT_ID;
        const bool valid_sources = next->op == node->op && src0 && src0_next && node->src[1] && next->src[1] &&
            (!has_ids || node->src[2] && next->src[2]);
        const bool ordinary_q8 = valid_sources && !has_ids && src0->type == GGML_TYPE_Q8_0 && src0_next->type == GGML_TYPE_Q8_0;
        const bool shared_inputs = valid_sources && (has_ids || ordinary_q8) && node->src[1] == next->src[1] &&
            (!has_ids || node->src[2] == next->src[2]);
        const int64_t mmq_cols = shared_inputs ? (has_ids ? node->src[1]->ne[2] : node->src[1]->ne[1]) : 0;
        const int64_t n_experts = shared_inputs && has_ids ? src0->ne[2] : 0;
        const bool use_mmq = shared_inputs &&
            ggml_cuda_should_use_mmq(src0->type, cc, mmq_cols, n_experts) &&
            ggml_cuda_should_use_mmq(src0_next->type, cc, mmq_cols, n_experts);
        const bool compatible = use_mmq && !ggml_cuda_mmb_claims(*cuda_ctx, node) && node->src[1]->type == GGML_TYPE_F32 &&
            node->type == GGML_TYPE_F32 && next->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(src0, src0_next) && ggml_are_same_shape(node, next) &&
            mmq_get_q8_1_ds_layout(src0->type) == mmq_get_q8_1_ds_layout(src0_next->type) &&
            !blackwell_mma_available(cc);
        const int64_t ncols_dst = has_ids ? node->ne[2] : node->ne[1];
        const bool p18b_t16_pair = has_ids &&
            ggml_cuda_pao_p18b_moe_grouped_t16_supported(src0, node->src[1], node->src[2], node, cc) &&
            ggml_cuda_pao_p18b_moe_grouped_t16_supported(src0_next, next->src[1], next->src[2], next, cc);
        const bool use_mmvq = compatible && (
            p18b_t16_pair ||
            (ncols_dst <= MMVQ_MAX_BATCH_SIZE &&
             (!has_ids || ncols_dst <= get_mmvq_mmid_max_batch(src0->type, cc) ||
              ncols_dst <= get_mmvq_mmid_max_batch(src0_next->type, cc))));

        if (compatible && !use_mmvq) {
            pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 1);
            ggml_cuda_mul_mat_q_pair(*cuda_ctx, node, next);
            return 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_mul_mat_scale = [](const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        const bool scale_lhs_mm = scale_node->src[0] == mm_node;
        const bool scale_rhs_mm = scale_node->src[1] == mm_node;
        if (!scale_lhs_mm && !scale_rhs_mm) {
            return nullptr;
        }

        const ggml_tensor * scale = scale_lhs_mm ? scale_node->src[1] : scale_node->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != 1 ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_mul_mat_id_scale = [](const ggml_tensor * reshape, const ggml_tensor * repeat, const ggml_tensor * getrows,
            const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        if (repeat->src[0] != reshape || getrows->src[0] != repeat || getrows->src[1] != mm_node->src[2]) {
            return nullptr;
        }
        if (!((scale_node->src[0] == mm_node && scale_node->src[1] == getrows) ||
                (scale_node->src[0] == getrows && scale_node->src[1] == mm_node))) {
            return nullptr;
        }

        const ggml_tensor * scale = reshape->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != mm_node->src[0]->ne[2] ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional scale/bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (op == GGML_OP_MUL_MAT) {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 1;
                const int gate_bias_idx  = with_bias ? i + 2 : -1;
                const int up_idx         = with_bias ? i + 3 : i + 2;
                const int up_scale_idx   = up_idx + 1;
                const int up_bias_idx    = with_bias ? up_idx + 2 : -1;
                const int glu_idx        = with_bias ? up_idx + 3 : up_idx + 2;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[7];
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                    ops[3] = op;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                    ops[6] = GGML_OP_GLU;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = op;
                    ops[3] = GGML_OP_MUL;
                    ops[4] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 7 : 5;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_scale(gate_scale_n, gate_n);
                const ggml_tensor * up_scale   = get_mul_mat_scale(up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;
                if (with_bias && (!ggml_are_same_shape(gate_out_n->src[0], gate_out_n->src[1]) ||
                        !ggml_are_same_shape(up_out_n->src[0], up_out_n->src[1]))) {
                    continue;
                }

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, glu_idx);
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        } else {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 4;
                const int gate_bias_idx  = with_bias ? i + 5 : -1;
                const int up_idx         = with_bias ? i + 6 : i + 5;
                const int up_scale_idx   = up_idx + 4;
                const int up_bias_idx    = with_bias ? up_idx + 5 : -1;
                const int glu_idx        = with_bias ? up_idx + 6 : up_idx + 5;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[13];
                if (with_bias) {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = bias_op;
                    ops[6]  = op;
                    ops[7]  = GGML_OP_RESHAPE;
                    ops[8]  = GGML_OP_REPEAT;
                    ops[9]  = GGML_OP_GET_ROWS;
                    ops[10] = GGML_OP_MUL;
                    ops[11] = bias_op;
                    ops[12] = GGML_OP_GLU;
                } else {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = op;
                    ops[6]  = GGML_OP_RESHAPE;
                    ops[7]  = GGML_OP_REPEAT;
                    ops[8]  = GGML_OP_GET_ROWS;
                    ops[9]  = GGML_OP_MUL;
                    ops[10] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 13 : 11;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_id_scale(cgraph->nodes[gate_idx + 1], cgraph->nodes[gate_idx + 2],
                        cgraph->nodes[gate_idx + 3], gate_scale_n, gate_n);
                const ggml_tensor * up_scale = get_mul_mat_id_scale(cgraph->nodes[up_idx + 1], cgraph->nodes[up_idx + 2],
                        cgraph->nodes[up_idx + 3], up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, glu_idx);
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        }

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = up_n->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 4);
                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 4);
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = up->src[2];

            if (op == GGML_OP_MUL_MAT_ID && ggml_cuda_mmb_supported_glu(*cuda_ctx, gate->src[0], up->src[0], src1, ids, glu)) {
                pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 2);
                ggml_cuda_mul_mat_id_mmb_glu(*cuda_ctx, gate->src[0], up->src[0], src1, ids, glu);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 2);
                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 2);
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    fused_mul_mat_vec = false;
    fused_node_count  = 0;

    // mul_mat + scale + optional bias
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        for (const bool with_bias : { false, true }) {
            const int n_ops = op == GGML_OP_MUL_MAT ? (with_bias ? 3 : 2) : (with_bias ? 6 : 5);
            const int out_nodes[] = { i + n_ops - 1 };
            ggml_op ops[6];
            if (op == GGML_OP_MUL_MAT) {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                }
            } else {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                }
            }

            if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                    !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                continue;
            }

            ggml_tensor * mm_node    = cgraph->nodes[i];
            ggml_tensor * scale_node = op == GGML_OP_MUL_MAT ? cgraph->nodes[i + 1] : cgraph->nodes[i + 4];
            ggml_tensor * out_node   = with_bias ? cgraph->nodes[i + n_ops - 1] : scale_node;

            const ggml_tensor * scale = nullptr;
            if (op == GGML_OP_MUL_MAT) {
                scale = get_mul_mat_scale(scale_node, mm_node);
            } else {
                scale = get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], scale_node, mm_node);
            }
            if (!scale) {
                continue;
            }

            const ggml_tensor * bias = with_bias ? get_bias_tensor(out_node, scale_node, bias_op) : nullptr;
            if (with_bias && !bias) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD && !ggml_are_same_shape(out_node->src[0], out_node->src[1])) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD_ID && out_node->src[2] != mm_node->src[2]) {
                continue;
            }

            const ggml_tensor * src0 = mm_node->src[0];
            const ggml_tensor * src1 = mm_node->src[1];
            const ggml_tensor * ids  = mm_node->src[2];

            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.x_bias  = bias;
            fusion_data.x_scale = scale;

            if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
                pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + n_ops - 1);
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }
        }
        if (fused_mul_mat_vec) {
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 1);
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 1);
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 4);
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 2);
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 2);
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    // PaoAI (Mini-spec MG): M3, only with its setting on (off: not called)
    if (node->op == GGML_OP_RMS_NORM && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc) && ggml_cuda_pao_mg_on(3)) {
        const int taken = ggml_cuda_pao_try_qpath(cuda_ctx, cgraph, i);
        if (taken > 0) {
            return taken;
        }
    }

    // PaoAI Phase P12 (Bit 2): fused warp-per-row RMS_NORM + MUL(w) + ROPE_MULTI (+ optional VIEW+SET_ROWS)
    if (node->op == GGML_OP_RMS_NORM && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc) &&
            (ggml_cuda_pao_35b_p12_fuse_mask() & 2) != 0 && i + 2 < cgraph->n_nodes) {
        ggml_tensor * rms = node;
        ggml_tensor * mul = cgraph->nodes[i + 1];
        const ggml_tensor * x = rms->src[0];
        const ggml_tensor * w = (mul->op == GGML_OP_MUL) ? (mul->src[0] == rms ? mul->src[1] : (mul->src[1] == rms ? mul->src[0] : nullptr)) : nullptr;
        if (x && w && x->type == GGML_TYPE_F32 && rms->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 &&
                (x->ne[0] == 128 || x->ne[0] == 256) && x->nb[0] == 4 && ggml_is_contiguous_rows(x) &&
                w->ne[0] == x->ne[0] && ggml_nrows(w) == 1 && ggml_is_contiguous(w) &&
                ggml_are_same_shape(rms, mul) && ggml_is_contiguous(mul) &&
                ggml_node_has_n_uses(cgraph, i, 1) && ggml_node_has_n_uses(cgraph, i + 1, 1) &&
                ((rms->flags | mul->flags) & GGML_TENSOR_FLAG_OUTPUT) == 0) {
            const int jr = ggml_cuda_pao_next_compute(cgraph, i + 2);
            if (jr < cgraph->n_nodes && !ggml_cuda_pao_precomputed(cgraph, i + 1, jr)) {
                ggml_tensor * rope = cgraph->nodes[jr];
                if (rope->op == GGML_OP_ROPE && rope->src[0] == mul && rope->src[1] != nullptr && rope->src[2] == nullptr &&
                        rope->type == GGML_TYPE_F32 && rope->src[1]->type == GGML_TYPE_I32 &&
                        ggml_is_contiguous(rope) && ggml_are_same_shape(rope, mul)) {
                    const int n_dims = ((const int32_t *) rope->op_params)[1];
                    const int mode   = ((const int32_t *) rope->op_params)[2];
                    const int n_offs = ((const int32_t *) rope->op_params)[15];
                    if ((mode & GGML_ROPE_TYPE_MROPE) != 0 && !(mode & GGML_ROPE_TYPE_NEOX) && mode != GGML_ROPE_TYPE_VISION &&
                            n_offs == 0 && (n_dims == 64 || n_dims == 128) && n_dims <= x->ne[0]) {
                        // Check optional trailing VIEW -> SET_ROWS (KV cache write)
                        const int js = ggml_cuda_pao_next_compute(cgraph, jr + 1);
                        bool fused_sr = false;
                        if (js < cgraph->n_nodes && !ggml_cuda_pao_precomputed(cgraph, jr + 1, js) && rope->ne[3] == 1) {
                            ggml_tensor * sr = cgraph->nodes[js];
                            const ggml_tensor * sv = sr->src[0];
                            if (sr->op == GGML_OP_SET_ROWS && (sr->type == GGML_TYPE_F32 || sr->type == GGML_TYPE_F16) &&
                                    sr->src[1] != nullptr && sr->src[1]->type == GGML_TYPE_I64 &&
                                    sv != nullptr && sv->op == GGML_OP_VIEW && sv->view_src == rope && sv->view_offs == 0 &&
                                    ggml_is_contiguous(sv) && sv->ne[0] == rope->ne[0] * rope->ne[1] &&
                                    ggml_cuda_pao_view_chain_ok(cgraph, jr, jr + 1, js) &&
                                    !ggml_cuda_pao_overlap(sr, x) && !ggml_cuda_pao_overlap(sr, w) &&
                                    !ggml_cuda_pao_overlap(sr, rope->src[1]) && !ggml_cuda_pao_overlap(sr, sr->src[1])) {
                                pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, js);
                                ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, rms, mul, rope, sr);
                                return js - i;
                            }
                        }
                        if (!fused_sr && !ggml_cuda_pao_overlap(rope, w) && !ggml_cuda_pao_overlap(rope, rope->src[1]) &&
                                (!ggml_cuda_pao_overlap(rope, x) || (rope->data == x->data && ggml_are_same_layout(rope, x)))) {
                            pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, jr);
                            ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, rms, mul, rope, nullptr);
                            return jr - i;
                        }
                    }
                }
            }
        }
    }

    if (node->op == GGML_OP_RMS_NORM && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        ggml_cuda_norm_gated_match match;
        int skip = ggml_cuda_norm_gated_match_at(cgraph, i, match);
        if (skip == 0) skip = ggml_cuda_norm_rows_match_at(cgraph, i, match);
        if (skip > 0) {
            if (match.staged) {
#ifdef GGML_PAO_NPU
                {   // PaoAI (PH1): the staged nodes read z as F32
                    PaoNpuDefer zde;
                    ggml_cuda_pao_defer_operand(match.z, 2, false, zde, nullptr);
                }
#endif
                for (int j = i; j <= i + skip; ++j) {
                    if (ggml_cuda_is_view_or_noop(cgraph->nodes[j])) continue;
                    pao_npu_wait_span(cgraph->nodes, cgraph->n_nodes, j, j);   // PaoAI (E3H-02): an inner node reads what the NPU MUL_MAT before it queued
                    if (!ggml_cuda_compute_forward(*cuda_ctx, cgraph->nodes[j])) {
                        GGML_ABORT("norm-gated: staged dispatch failed");
                    }
                }
            } else {
                if (match.pre >= 0 && !ggml_cuda_compute_forward(*cuda_ctx, cgraph->nodes[match.pre])) {
                    GGML_ABORT("norm-gated: gate MUL_MAT dispatch failed");
                }
                if (match.pre >= 0) {   // PaoAI (E3H-02): in async NPU mode the gate MUL_MAT above queued a job; the norm kernel below reads its output
                    pao_npu_wait_span(cgraph->nodes, cgraph->n_nodes, match.pre, i + skip);
                } else {
                    pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + skip);
                }
                match.dst16 = ggml_cuda_bf16_for_mmb_reader(*cuda_ctx, cgraph, i + skip, match.dst);
                if (!match.dst16 && match.silu) {   // PaoAI (Mini-spec JY): the silu gated norm writes F1's f16 input itself
                    bool skip_f32 = false;
                    match.dst16 = ggml_cuda_f16_for_rf4_reader(*cuda_ctx, cgraph, i + skip, match.dst, skip_f32);
                    match.dst16_f16 = match.dst16 != nullptr; match.store_f32 = !skip_f32;
                }
#ifdef GGML_PAO_NPU
                PaoNpuDefer zde;   // PaoAI (PH1 C4): z straight from the NPU's C part (silu gate, no gate MUL_MAT in the span)
                const bool z16 = ggml_cuda_pao_defer_operand(match.z, 2, match.silu && match.pre < 0, zde, (const void *) cuda_ctx->stream());
                if (z16) {
                    match.z16 = zde.c16; match.zflag = zde.flag; match.zbit = zde.bit;
                }
#endif
                ggml_cuda_op_norm_gated(*cuda_ctx, match);
#ifdef GGML_PAO_NPU
                if (z16) {
                    pao_npu_defer_done(match.z->data);
                }
#endif
            }
            return skip;
        }
    }

    // PaoAI Phase P13 (Bit 1) + Phase P19 (Bit 4 / BUG-6): QSA FLASH_ATTN_EXT + [optional FWHT_64] + CONT(gate) + SIGMOID + MUL -> BF16-only epilogue
    if (node->op == GGML_OP_FLASH_ATTN_EXT && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc) &&
            (ggml_cuda_pao_35b_p13_fuse_mask() & 1) != 0 &&
            ggml_cuda_flash_attn_ext_qsa_prefill_supported(*cuda_ctx, node) &&
            ggml_cuda_flash_attn_ext_qsa_prefill_v2_ready(node)) {
        static const int p19_pp_m = []() {
            const char * e = getenv("PAOAI_35B_P19_PP");
            return (e && e[0]) ? atoi(e) : 12; // sealed default ON (Bit 4 BUG-6 | Bit 8 idx_score_k128); =0 exact P18B rollback
        }();
        int jc = ggml_cuda_pao_next_compute(cgraph, i + 1);
        ggml_tensor * had = nullptr;
        if ((p19_pp_m & 4) != 0 && jc < cgraph->n_nodes && node->ne[0] == 256) {
            ggml_tensor * maybe_had = cgraph->nodes[jc];
            if (maybe_had->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(maybe_had, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
                    maybe_had->src[0] && maybe_had->src[0]->ne[0] == 64 &&
                    maybe_had->src[1] && maybe_had->src[1]->ne[0] == 64 &&
                    maybe_had->type == GGML_TYPE_F32 && ggml_is_contiguous(maybe_had) &&
                    ggml_is_contiguous(maybe_had->src[1]) && ggml_nelements(maybe_had) == ggml_nelements(node) &&
                    (maybe_had->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                const ggml_tensor * h_root = maybe_had->src[1];
                while (h_root && (h_root->op == GGML_OP_RESHAPE || h_root->op == GGML_OP_VIEW)) h_root = h_root->src[0];
                if (h_root == node) {
                    had = maybe_had;
                    jc  = ggml_cuda_pao_next_compute(cgraph, jc + 1);
                }
            }
        }
        if (jc + 2 < cgraph->n_nodes && !ggml_cuda_pao_precomputed(cgraph, i + 1, jc + 2)) {
            ggml_tensor * cont  = cgraph->nodes[jc];
            ggml_tensor * unary = cgraph->nodes[jc + 1];
            ggml_tensor * mul   = cgraph->nodes[jc + 2];
            if (cont->op == GGML_OP_CONT && unary->op == GGML_OP_UNARY && ggml_get_unary_op(unary) == GGML_UNARY_OP_SIGMOID &&
                    mul->op == GGML_OP_MUL && (mul->src[0] == unary || mul->src[1] == unary) && unary->src[0] == cont) {
                const ggml_tensor * gate  = cont->src[0];
                const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
                const ggml_tensor * fa_root = other;
                while (fa_root && (fa_root->op == GGML_OP_RESHAPE || fa_root->op == GGML_OP_VIEW)) fa_root = fa_root->src[0];
                const ggml_tensor * expected_root = had ? had : node;
                if (gate && other && fa_root == expected_root && gate->type == GGML_TYPE_F32 && other->type == GGML_TYPE_F32 &&
                        mul->type == GGML_TYPE_F32 && ggml_is_contiguous(other) && ggml_is_contiguous(mul) &&
                        ggml_nelements(other) == ggml_nelements(node) && ggml_nelements(mul) == ggml_nelements(node) &&
                        gate->ne[0] == node->ne[0] && gate->ne[1] == node->ne[1] && gate->ne[2] == node->ne[2] && gate->ne[3] == 1 &&
                        gate->nb[0] == sizeof(float) && (gate->nb[1] % 16) == 0 && (gate->nb[2] % 16) == 0 &&
                        (((uintptr_t) gate->data) % 16) == 0 && node->ne[3] == 1 && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                    bool dead_ok = true;
                    for (int k = jc + 3; k < cgraph->n_nodes && dead_ok; ++k) {
                        const ggml_tensor * tk = cgraph->nodes[k];
                        if (ggml_cuda_pao_reads(tk, node) || (had && ggml_cuda_pao_reads(tk, had)) ||
                                ggml_cuda_pao_reads(tk, cont) || ggml_cuda_pao_reads(tk, unary)) dead_ok = false;
                    }
                    if (dead_ok) {
                        uint16_t * dst16 = ggml_cuda_bf16_for_mmb_reader(*cuda_ctx, cgraph, jc + 2, mul);
                        const bool store_f32 = !(dst16 != nullptr && ggml_cuda_mmb_is_bf16_only(*cuda_ctx, mul));
                        bool ov = false;
                        if (store_f32) {
                            const ggml_tensor * inps[6] = {node->src[0], node->src[1], node->src[2], node->src[3], node->src[5], gate};
                            for (const ggml_tensor * inp_t : inps) {
                                if (inp_t && ggml_cuda_pao_overlap(mul, inp_t)) { ov = true; break; }
                            }
                        }
                        if (!ov && (dst16 != nullptr || store_f32)) {
                            pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, jc + 2);
                            ggml_cuda_flash_attn_ext_qsa_prefill_gated(*cuda_ctx, node, gate, store_f32 ? (float *) mul->data : nullptr, dst16, had != nullptr);
                            return (jc + 2) - i;
                        }
                    }
                }
            }
        }
    }

    // PaoAI Phase P13 (Bit 2): single-pass blk.1 PLE gate+norm fusion (15 ops incl. repeat -> 1 kernel)
    if ((node->op == GGML_OP_REPEAT || node->op == GGML_OP_RMS_NORM) && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc) &&
            (ggml_cuda_pao_35b_p13_fuse_mask() & 2) != 0) {
        ggml_cuda_ple_gate_norm_match pm;
        if (ggml_cuda_ple_gate_norm_match_at(cgraph, i, pm)) {
            const bool bit3_on = (ggml_cuda_pao_35b_p13_fuse_mask() & 4) != 0;
            // Skip writing 256 MiB gated_out when Bit 3 is ON and gated_out is ONLY read by the PLE ResAdd3 ADD!
            bool write_gated = true;
            if (bit3_on && (pm.gated_out->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                int g_reads = 0; bool only_add = true;
                for (int k = pm.end_idx + 1; k < cgraph->n_nodes; ++k) {
                    if (ggml_cuda_pao_reads(cgraph->nodes[k], pm.gated_out)) {
                        ++g_reads;
                        if (cgraph->nodes[k]->op != GGML_OP_ADD) only_add = false;
                    }
                }
                if (g_reads == 1 && only_add) write_gated = false;
            }
            bool ov = ggml_cuda_pao_overlap(pm.norm_out, pm.gate_out) ||
                      (write_gated && (ggml_cuda_pao_overlap(pm.norm_out, pm.gated_out) || ggml_cuda_pao_overlap(pm.gate_out, pm.gated_out)));
            for (const ggml_tensor * inp_t : {pm.key, pm.hidden, pm.value, pm.w_key, pm.w_qry, pm.w_conv}) {
                if (ggml_cuda_pao_overlap(pm.norm_out, inp_t) || ggml_cuda_pao_overlap(pm.gate_out, inp_t)) { ov = true; break; }
                if (write_gated && ggml_cuda_pao_overlap(pm.gated_out, inp_t)) { ov = true; break; }
            }
            if (!ov) {
                pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, pm.end_idx);
                ggml_cuda_op_ple_gate_norm(*cuda_ctx, pm, write_gated);
                return pm.end_idx - i;
            }
        }
    }

    // PaoAI Phase P13 (Bit 4): standalone RMS_NORM+MUL -> BF16-only into slot 0 (blk.0 & blk.1 hc_attn_norm)
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_tensor * mul_t = cgraph->nodes[i + 1];
        if (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc) &&
                (ggml_cuda_pao_35b_p13_fuse_mask() & 8) != 0 && node->src[0]->ne[0] == 2048 &&
                ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(mul_t) &&
                ggml_cuda_mmb_is_bf16_only(*cuda_ctx, mul_t)) {
            uint16_t * dst16 = ggml_cuda_mmb_slot_reserve(*cuda_ctx, 0, mul_t, (size_t) ggml_nelements(mul_t));
            if (dst16) {
                pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 1);
                ggml_cuda_op_rms_norm_fused_bf16(*cuda_ctx, node, mul_t, dst16, false);
                return 1;
            }
        }
        pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 1);
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, mul_t);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 2);
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 1);
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    // qwen4exp complete-block selection: sort the chosen blocks, gather their cells, validity, tail, in one kernel
    if (node->op == GGML_OP_CONT && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        ggml_cuda_qsa_expand_args args;
        const int skip = ggml_cuda_match_qsa_expand(cgraph, i, args);
        if (skip && ggml_cuda_qsa_expand_alias_ok(args)) {
            const bool p12_b4 = (ggml_cuda_pao_35b_p12_fuse_mask() & 8) != 0;
            auto p12_no_reader_after = [&](int start_k, const ggml_tensor * t) -> bool {
                if (!t || (t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
                const ggml_tensor * rt = t->view_src ? t->view_src : t;
                for (int k = start_k; k < cgraph->n_nodes; ++k) {
                    const ggml_tensor * tk = cgraph->nodes[k];
                    if (ggml_cuda_pao_reads(tk, t) || (rt != t && ggml_cuda_pao_reads(tk, rt))) return false;
                }
                return true;
            };
            const bool dead_ok = p12_b4 &&
                p12_no_reader_after(i + skip + 1, args.cast_blocks) &&
                p12_no_reader_after(i + skip + 1, args.cast_cells) &&
                p12_no_reader_after(i + skip + 1, args.expanded) &&
                p12_no_reader_after(i + skip + 1, cgraph->nodes[i + 18]);
            if (dead_ok && i + skip + 1 < cgraph->n_nodes && p12_no_reader_after(i + skip + 2, args.output)) {
                ggml_tensor * nxt = cgraph->nodes[i + skip + 1];
                char * target_ptr = nullptr;
                size_t target_nb1 = 0;
                bool fused_next = false;
                if (nxt->op == GGML_OP_PAD && nxt->src[0] == args.output && nxt->type == GGML_TYPE_I32 &&
                        nxt->ne[0] == args.output->ne[0] && nxt->ne[2] == 1 && nxt->ne[3] == 1 && ggml_is_contiguous(nxt)) {
                    const int32_t * pp = (const int32_t *) nxt->op_params;
                    if (pp[0] == 0 && pp[1] == 0 && pp[2] == 0 && pp[4] == 0 && pp[5] == 0 && pp[6] == 0 && pp[7] == 0 && pp[8] == 0) {
                        // Verify subsequent SET_INPLACE strips cover all padded rows [args.output->ne[1], nxt->ne[1]) before any consumer!
                        int64_t covered = args.output->ne[1];
                        const ggml_tensor * chain = nxt;
                        for (int k = i + skip + 2; k < cgraph->n_nodes && covered < nxt->ne[1]; ++k) {
                            const ggml_tensor * tk = cgraph->nodes[k];
                            if (tk->op == GGML_OP_SET && tk->src[0] == chain && tk->src[1] != nullptr) {
                                const int32_t * sp = (const int32_t *) tk->op_params;
                                if (sp[4] != 0 && (size_t) sp[0] == nxt->nb[1] && (size_t) (uint32_t) sp[3] == (size_t) covered * nxt->nb[1]) {
                                    covered += tk->src[1]->ne[1];
                                    chain = tk;
                                    continue;
                                }
                            }
                            if (ggml_cuda_pao_reads(tk, chain) || ggml_cuda_pao_reads(tk, nxt)) break;
                        }
                        if (covered == nxt->ne[1]) {
                            target_ptr = (char *) nxt->data;
                            target_nb1 = nxt->nb[1];
                            fused_next = true;
                        }
                    }
                } else if (nxt->op == GGML_OP_SET && nxt->src[1] == args.output && nxt->type == GGML_TYPE_I32 &&
                        ggml_is_contiguous(nxt)) {
                    const int32_t * sp = (const int32_t *) nxt->op_params;
                    const bool is_inplace = sp[4] != 0;
                    if (is_inplace && (size_t) sp[0] == nxt->nb[1] && nxt->ne[0] == args.output->ne[0] && nxt->ne[2] == 1 && nxt->ne[3] == 1) {
                        target_ptr = (char *) nxt->data + (size_t) (uint32_t) sp[3];
                        target_nb1 = nxt->nb[1];
                        fused_next = true;
                    }
                }
                if (fused_next) {
                    const uintptr_t t0 = (uintptr_t) target_ptr;
                    const uintptr_t t1 = t0 + (size_t) args.output->ne[1] * target_nb1;
                    bool ov = false;
                    for (const auto * inp_t : {args.blocks, args.scores, args.cells, args.tail}) {
                        const uintptr_t a0 = (uintptr_t) inp_t->data;
                        const uintptr_t a1 = a0 + ggml_nbytes(inp_t);
                        if (a0 < t1 && t0 < a1) { ov = true; break; }
                    }
                    if (!ov) {
                        pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + skip + 1);
                        ggml_cuda_op_qsa_expand_to(*cuda_ctx, args, target_ptr, target_nb1, true);
                        return skip + 1;
                    }
                }
            }
            pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + skip);
            ggml_cuda_op_qsa_expand_to(*cuda_ctx, args, (char *) args.output->data, args.output->nb[1], dead_ok);
            return skip;
        }
    }

    // qwen4exp indexer key pooling: get_rows of the four member rows per block, summed and scaled in one kernel
    if (node->op == GGML_OP_GET_ROWS && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        ggml_cuda_get_rows_mean4_match match;
        if (ggml_cuda_match_get_rows_mean4(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1) &&
                    !ggml_cuda_mean4_ranges_overlap(match.src, match.dst) &&
                    !ggml_cuda_mean4_ranges_overlap(match.ids, match.dst)) {
                pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, output_idx);
                ggml_cuda_op_get_rows_mean4(*cuda_ctx, match.src, match.ids, match.dst);
                return match.node_count - 1;
            }
        }
    }


    // PaoAI Phase P10 (TG-1 Bit 2): fuse HC lo_inject split (c0 = cont(v0), v1, c1 = cont(v1)) + scale + silu + Q8_1 (T=2..16)
    if ((ggml_cuda_pao_p10_tg_fuse_mask() & 2) != 0 && node->op == GGML_OP_CONT && node->type == GGML_TYPE_F32 &&
            GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        ggml_tensor * c0 = node;
        const ggml_tensor * v0 = c0->src[0];
        if (v0 && v0->op == GGML_OP_VIEW && v0->view_src && v0->view_offs == 0 && v0->view_src->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(v0->view_src) && ggml_is_contiguous(c0)) {
            const ggml_tensor * mm = v0->view_src;
            const int64_t n_lo  = v0->ne[0];
            const int64_t M     = mm->ne[0];
            const int64_t n_inj = M - n_lo;
            const int64_t T     = ggml_nrows(mm);
            if (T >= 2 && T <= 16 && n_lo > 0 && n_lo <= 256 && (n_lo % QK8_1) == 0 && n_inj > 0 && n_inj <= 256 &&
                    v0->nb[1] == mm->nb[1] && ggml_nrows(v0) == T && ggml_nelements(c0) == n_lo * T) {
                auto p10_overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
                    const char * a0 = (const char *) a->data, * a1 = a0 + ggml_nbytes(a);
                    const char * b0 = (const char *) b->data, * b1 = b0 + ggml_nbytes(b);
                    return a0 < b1 && b0 < a1;
                };
                // Case A: c0, v1, c1, scale(c0), silu(scale)
                if (i + 4 < cgraph->n_nodes) {
                    const ggml_tensor * v1 = cgraph->nodes[i + 1];
                    ggml_tensor       * c1 = cgraph->nodes[i + 2];
                    const ggml_tensor * sc = cgraph->nodes[i + 3];
                    ggml_tensor       * si = cgraph->nodes[i + 4];
                    if (v1->op == GGML_OP_VIEW && v1->view_src == mm && v1->view_offs == (size_t) n_lo * sizeof(float) &&
                            v1->ne[0] == n_inj && v1->nb[1] == mm->nb[1] && ggml_nrows(v1) == T &&
                            c1->op == GGML_OP_CONT && c1->src[0] == v1 && c1->type == GGML_TYPE_F32 && ggml_is_contiguous(c1) &&
                            sc->op == GGML_OP_SCALE && sc->src[0] == c0 && sc->type == GGML_TYPE_F32 &&
                            si->op == GGML_OP_UNARY && ggml_get_unary_op(si) == GGML_UNARY_OP_SILU && si->src[0] == sc &&
                            si->type == GGML_TYPE_F32 && ggml_is_contiguous(si) &&
                            ggml_node_has_n_uses(cgraph, i, 1) && !(c0->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                            ggml_node_get_use_count(cgraph, i + 1) == 1 && !(v1->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                            ggml_node_get_use_count(cgraph, i + 3) == 1 && !(sc->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                        const int out_idxs[2] = { i + 2, i + 4 };
                        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 5, out_idxs, 2) &&
                                !p10_overlap(c1, mm) && !p10_overlap(si, mm) && !p10_overlap(c1, si)) {
                            pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 4);
                            ggml_cuda_op_pao_p10_hc_split_silu(*cuda_ctx, mm, si, c1,
                                (int) n_lo, (int) n_inj, (int) T, true,
                                ggml_get_op_params_f32(sc, 0), ggml_get_op_params_f32(sc, 1), i + 5);
                            return 4;
                        }
                    }
                }
                // Case D (Polish A): c0, scale(c0), silu(scale), v1, c1
                if (i + 4 < cgraph->n_nodes) {
                    const ggml_tensor * sc = cgraph->nodes[i + 1];
                    ggml_tensor       * si = cgraph->nodes[i + 2];
                    const ggml_tensor * v1 = cgraph->nodes[i + 3];
                    ggml_tensor       * c1 = cgraph->nodes[i + 4];
                    if (sc->op == GGML_OP_SCALE && sc->src[0] == c0 && sc->type == GGML_TYPE_F32 &&
                            si->op == GGML_OP_UNARY && ggml_get_unary_op(si) == GGML_UNARY_OP_SILU && si->src[0] == sc &&
                            si->type == GGML_TYPE_F32 && ggml_is_contiguous(si) &&
                            v1->op == GGML_OP_VIEW && v1->view_src == mm && v1->view_offs == (size_t) n_lo * sizeof(float) &&
                            v1->ne[0] == n_inj && v1->nb[1] == mm->nb[1] && ggml_nrows(v1) == T &&
                            c1->op == GGML_OP_CONT && c1->src[0] == v1 && c1->type == GGML_TYPE_F32 && ggml_is_contiguous(c1) &&
                            ggml_node_has_n_uses(cgraph, i, 1) && !(c0->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                            ggml_node_get_use_count(cgraph, i + 1) == 1 && !(sc->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                            ggml_node_get_use_count(cgraph, i + 3) == 1 && !(v1->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                        const int out_idxs[2] = { i + 2, i + 4 };
                        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 5, out_idxs, 2) &&
                                !p10_overlap(c1, mm) && !p10_overlap(si, mm) && !p10_overlap(c1, si)) {
                            pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 4);
                            ggml_cuda_op_pao_p10_hc_split_silu(*cuda_ctx, mm, si, c1,
                                (int) n_lo, (int) n_inj, (int) T, true,
                                ggml_get_op_params_f32(sc, 0), ggml_get_op_params_f32(sc, 1), i + 5);
                            return 4;
                        }
                    }
                }
                // Case C: c0, scale(c0), silu(scale)
                if (i + 2 < cgraph->n_nodes) {
                    const ggml_tensor * sc = cgraph->nodes[i + 1];
                    ggml_tensor       * si = cgraph->nodes[i + 2];
                    if (sc->op == GGML_OP_SCALE && sc->src[0] == c0 && sc->type == GGML_TYPE_F32 &&
                            si->op == GGML_OP_UNARY && ggml_get_unary_op(si) == GGML_UNARY_OP_SILU && si->src[0] == sc &&
                            si->type == GGML_TYPE_F32 && ggml_is_contiguous(si) &&
                            ggml_node_has_n_uses(cgraph, i, 1) && !(c0->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                            ggml_node_get_use_count(cgraph, i + 1) == 1 && !(sc->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                        const int out_idxs[1] = { i + 2 };
                        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, out_idxs, 1) && !p10_overlap(si, mm)) {
                            pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 2);
                            ggml_cuda_op_pao_p10_hc_split_silu(*cuda_ctx, mm, si, nullptr,
                                (int) n_lo, (int) n_inj, (int) T, true,
                                ggml_get_op_params_f32(sc, 0), ggml_get_op_params_f32(sc, 1), i + 3);
                            return 2;
                        }
                    }
                }
                // Case B: c0, v1, c1 (split only)
                if (i + 2 < cgraph->n_nodes) {
                    const ggml_tensor * v1 = cgraph->nodes[i + 1];
                    ggml_tensor       * c1 = cgraph->nodes[i + 2];
                    if (v1->op == GGML_OP_VIEW && v1->view_src == mm && v1->view_offs == (size_t) n_lo * sizeof(float) &&
                            v1->ne[0] == n_inj && v1->nb[1] == mm->nb[1] && ggml_nrows(v1) == T &&
                            c1->op == GGML_OP_CONT && c1->src[0] == v1 && c1->type == GGML_TYPE_F32 && ggml_is_contiguous(c1) &&
                            ggml_node_get_use_count(cgraph, i + 1) == 1 && !(v1->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                        const int out_idxs[2] = { i, i + 2 };
                        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, out_idxs, 2) &&
                                !p10_overlap(c0, mm) && !p10_overlap(c1, mm) && !p10_overlap(c0, c1)) {
                            pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 2);
                            ggml_cuda_op_pao_p10_hc_split_silu(*cuda_ctx, mm, c0, c1,
                                (int) n_lo, (int) n_inj, (int) T, false, 1.0f, 0.0f, i + 3);
                            return 2;
                        }
                    }
                }
            }
        }
    }

    // PaoAI Phase P4: fuse MUL_MAT(w, x) -> VIEW(0, n0) -> CONT(c0) -> VIEW(n0, n1) -> CONT(c1)
    if (ggml_cuda_pao_35b_p4_enabled() && node->op == GGML_OP_MUL_MAT && i + 4 < cgraph->n_nodes &&
            GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        const ggml_tensor * mm = node;
        const ggml_tensor * v0 = cgraph->nodes[i + 1];
        ggml_tensor       * c0 = cgraph->nodes[i + 2];
        const ggml_tensor * v1 = cgraph->nodes[i + 3];
        ggml_tensor       * c1 = cgraph->nodes[i + 4];
        if (mm->type == GGML_TYPE_F32 &&
                v0->op == GGML_OP_VIEW && v0->view_src == mm && v0->view_offs == 0 &&
                c0->op == GGML_OP_CONT && c0->src[0] == v0 && c0->type == GGML_TYPE_F32 &&
                v1->op == GGML_OP_VIEW && v1->view_src == mm &&
                c1->op == GGML_OP_CONT && c1->src[0] == v1 && c1->type == GGML_TYPE_F32) {
            const int64_t n0 = v0->ne[0], n1 = v1->ne[0];
            const int64_t M  = mm->ne[0], T  = ggml_nrows(mm);
            if (T >= 512 && n0 > 0 && n1 > 0 && (n0 + n1) == M && (n0 % 128) == 0 &&
                    v1->view_offs == (size_t)n0 * sizeof(float) &&
                    v0->nb[1] == mm->nb[1] && v1->nb[1] == mm->nb[1] &&
                    ggml_nrows(v0) == T && ggml_nrows(v1) == T &&
                    ggml_node_has_n_uses(cgraph, i, 2) &&
                    ggml_node_get_use_count(cgraph, i + 1) == 1 && !(v0->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    ggml_node_get_use_count(cgraph, i + 3) == 1 && !(v1->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    ggml_cuda_mmb_supported_mm(*cuda_ctx, mm->src[0], mm->src[1], mm)) {
                const int out_idxs[2] = { i + 2, i + 4 };
                auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
                    const char * a0 = (const char *) a->data, * a1 = a0 + ggml_nbytes(a);
                    const char * b0 = (const char *) b->data, * b1 = b0 + ggml_nbytes(b);
                    return a0 < b1 && b0 < a1;
                };
                if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 5, out_idxs, 2) &&
                        !overlap(c0, c1) && !overlap(c0, mm->src[1]) && !overlap(c1, mm->src[1]) &&
                        !overlap(c0, mm->src[0]) && !overlap(c1, mm->src[0])) {
                    pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 4);
                    if (ggml_cuda_mul_mat_mmb_split2(*cuda_ctx, mm->src[0], mm->src[1], c0, c1, (int) n0)) {
                        return 4;
                    }
                }
            }
        }
    }

    // qwen4exp hyper-connection stream mix:
    // HC gate GEMM [320 -> 10240] whose only consumer is the fused stream mix: GEMM + sigmoid + mix in one kernel
    if (node->op == GGML_OP_MUL_MAT && ggml_cuda_mmb_gatemix() && i + 1 < cgraph->n_nodes && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        const ggml_tensor * w = node->src[0], * lo = node->src[1];
        if (ggml_is_quantized(w->type) && ggml_node_has_n_uses(cgraph, i, 1) && ggml_cuda_mmb_supported_mm(*cuda_ctx, w, lo, node)) {
            ggml_cuda_hc_mix_args ma;
            const int count = ggml_cuda_hc_mix_closed(cgraph, i + 1, ma);
            if (count > 0 && ma.gate == node) {
                pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + count);
                if (ggml_cuda_hc_gate_mix(*cuda_ctx, w, lo, ma.xn, ma.dst, ma.hc, ma.scale, ma.bias)) return count;
            }
        }
    }

    //     sigmoid(gate) -> mul(xn, .) -> reshape -> view(stream 0) -> cont -> (view(stream c) -> add) x (hc-1) -> scale
    // one kernel reads xn/gate once and writes the [n_embd, T] mean of the gated streams
    {
        ggml_cuda_hc_mix_args args;
        enum ggml_op ops[5 + 2 * 15 + 1];
        int n_ops = ggml_cuda_match_hc_mix(cgraph, i, args, ops);
        if (n_ops > 0 && args.dst->ne[1] == 1 && (ggml_cuda_pao_p10_tg_fuse_mask() & 1) == 0) {
            n_ops = 0; // Decode preserves bit-identical routing. Prefill uses the fused reduction.
        }
        if (n_ops > 0) {
            int node_idxs[5 + 2 * 15 + 1];
            for (int j = 0; j < n_ops; ++j) {
                node_idxs[j] = i + j;
            }
            const int out_nodes[] = { i + n_ops - 1 };
            if (ggml_can_fuse_subgraph_ext(cgraph, node_idxs, n_ops, ops, out_nodes, 1)) {
                pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + n_ops - 1);
                args.born_after = i + n_ops;
                ggml_cuda_op_hc_mix_reduce(*cuda_ctx, args);
                return n_ops - 1;
            }
        }
    }

    {
        ggml_cuda_hc_combine_norm_args args;
        const int skip = ggml_cuda_match_hc_combine_norm(cgraph, i, args,
                ggml_cuda_info().devices[cuda_ctx->device].warp_size, true);
        if (skip > 0 && !args.single_block) {
            // HC16: a BF16 copy of xn for its consumers, and BF16 residual / block_out streams where every reader agreed
            args.out_xn_bf16  = ggml_cuda_mmb_cache_reserve(*cuda_ctx, args.out_xn, (size_t) ggml_nelements(args.out_xn));
            args.store_xn_f32 = !(args.out_xn_bf16 && ggml_cuda_mmb_is_bf16_only(*cuda_ctx, args.out_xn));
            if (!args.store_xn_f32 && !args.out_inject) {
                ggml_cuda_hc_combine_norm_args sa;
                ggml_cuda_match_hc_combine_norm(cgraph, i, sa, ggml_cuda_info().devices[cuda_ctx->device].warp_size, false);
                if (sa.out_inject) {
                    GGML_ABORT("hc_combine_norm: %s is BF16-only but the fused inject projection was refused (aliasing); "
                               "the graph_optimize allocation dependencies should have prevented it", args.out_xn->name);
                }
            }
            if (ggml_cuda_mmb_res16()) {
                const ggml_tensor * rin  = args.residual->view_src ? args.residual->view_src : args.residual;
                const ggml_tensor * rout = args.out_res->view_src  ? args.out_res->view_src  : args.out_res;
                const bool in16  = ggml_cuda_mmb_is_bf16_only(*cuda_ctx, rin)  && args.residual->view_offs == 0;
                const bool out16 = ggml_cuda_mmb_is_bf16_only(*cuda_ctx, rout) && args.out_res->view_offs == 0;
                if (args.out_res->data == args.residual->data && in16 != out16) {
                    GGML_ABORT("hc_combine_norm: in-place residual with mismatched BF16 marks (%s); the graph_optimize "
                               "allocation dependency should have separated them", args.out_res->name);
                }
                const ggml_tensor * rblk = args.block_out->view_src ? args.block_out->view_src : args.block_out;
                args.blk_in_bf16  = (ggml_cuda_mmb_blk16() && ggml_cuda_mmb_is_bf16_only(*cuda_ctx, rblk) && args.block_out->view_offs == 0)
                                  ? (const uint16_t *) args.block_out->data : nullptr;
                args.res_in_bf16  = in16  ? (const uint16_t *) args.residual->data : nullptr;
                args.res_out_bf16 = out16 ? (uint16_t *) args.out_res->data : nullptr;
            }
        } else {
            // HC16: a combine whose streams were marked BF16-only in graph_optimize has no unfused fallback (the marked
            // tensors were never written as F32), so a refusal here (buffer aliasing, or the single-block kernel) is a bug
            ggml_cuda_hc_combine_norm_args sa;
            const int structural = skip > 0 ? skip : ggml_cuda_match_hc_combine_norm(cgraph, i, sa,
                    ggml_cuda_info().devices[cuda_ctx->device].warp_size, false);
            if (structural > 0) {
                const ggml_cuda_hc_combine_norm_args & a = skip > 0 ? args : sa;
                auto marked = [cuda_ctx](const ggml_tensor * t) { return ggml_cuda_mmb_is_bf16_only(*cuda_ctx, t) || (t->view_src && ggml_cuda_mmb_is_bf16_only(*cuda_ctx, t->view_src)); };
                if (marked(a.out_xn) || marked(a.residual) || marked(a.out_res) || marked(a.block_out)) {
                    GGML_ABORT("hc_combine_norm: %s has BF16-only streams but the fused kernel was refused (%s); the graph_optimize "
                               "allocation dependencies should have prevented the aliasing", a.out_res->name,
                               skip > 0 ? "single-block only" : "buffer aliasing");
                }
            }
        }
        if (skip > 0) {
            pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + skip);
            ggml_cuda_op_hc_combine_norm(*cuda_ctx, args);
            return skip;
        }
    }

    // qwen4exp hyper-connection combine:
    //     scale(inject) -> sigmoid -> scale -> [reshape] -> repeat(block_out) -> mul -> add(residual, .)
    // one kernel writes residual + block_out (x) (s2*sigmoid(s1*inject))
    if (node->op == GGML_OP_SCALE && node->type == GGML_TYPE_F32 && i + 6 < cgraph->n_nodes &&
        cgraph->nodes[i + 1]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID &&
        cgraph->nodes[i + 2]->op == GGML_OP_SCALE) {
        const ggml_tensor * scale1  = node;
        const ggml_tensor * sigmoid = cgraph->nodes[i + 1];
        const ggml_tensor * scale2  = cgraph->nodes[i + 2];
        const ggml_tensor * inject  = scale1->src[0];

        // a few view nodes follow: the scatter weights [1, hc, T] and the block output [n_embd, 1, T]
        int j = i + 3;
        while (j < cgraph->n_nodes && j < i + 7 && ggml_cuda_is_view_or_noop(cgraph->nodes[j]) && !ggml_is_empty(cgraph->nodes[j])) {
            j++;
        }

        if (j + 2 < cgraph->n_nodes &&
            cgraph->nodes[j]->op == GGML_OP_REPEAT && cgraph->nodes[j + 1]->op == GGML_OP_MUL && cgraph->nodes[j + 2]->op == GGML_OP_ADD) {
            const ggml_tensor * repeat = cgraph->nodes[j];
            const ggml_tensor * mul    = cgraph->nodes[j + 1];
            ggml_tensor *       add    = cgraph->nodes[j + 2];
            const ggml_tensor * b      = repeat->src[0];
            const ggml_tensor * w      = mul->src[0] == repeat ? mul->src[1] : mul->src[0];
            const ggml_tensor * res    = add->src[0] == mul ? add->src[1] : add->src[0];

            const int64_t n_embd   = add->ne[0];
            const int64_t hc       = add->ne[1];
            const int64_t n_tokens = add->ne[2];

            const bool w_ok = (w == scale2 || (ggml_cuda_is_view_or_noop(w) && w->view_src == scale2)) &&
                w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) &&
                w->ne[0] == 1 && w->ne[1] == hc && w->ne[2] == n_tokens && w->ne[3] == 1;
            const bool b_ok = b->type == GGML_TYPE_F32 && ggml_is_contiguous(b) &&
                b->ne[0] == n_embd && b->ne[1] == 1 && b->ne[2] == n_tokens && b->ne[3] == 1;
            const bool ok = sigmoid->src[0] == scale1 && scale2->src[0] == sigmoid &&
                (mul->src[0] == repeat || mul->src[1] == repeat) && w != repeat &&
                (add->src[0] == mul || add->src[1] == mul) && res != mul &&
                sigmoid->type == GGML_TYPE_F32 && scale2->type == GGML_TYPE_F32 && inject->type == GGML_TYPE_F32 &&
                repeat->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 && res->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(inject) && ggml_nelements(inject) == hc * n_tokens && ggml_nrows(inject) == n_tokens &&
                ggml_are_same_shape(scale1, inject) && ggml_are_same_shape(sigmoid, inject) && ggml_are_same_shape(scale2, inject) &&
                ggml_are_same_shape(repeat, add) && ggml_are_same_shape(mul, add) && ggml_are_same_shape(res, add) &&
                add->ne[3] == 1 && ggml_is_contiguous(res) && ggml_is_contiguous(add) && w_ok && b_ok;

            if (ok) {
                // the block-output reshape views an external tensor, so it is left out of the subgraph check
                int          idxs[12];
                enum ggml_op ops[12];
                int          count = 0;
                for (int k = i; k <= j + 2; ++k) {
                    const ggml_tensor * n = cgraph->nodes[k];
                    if (ggml_cuda_is_view_or_noop(n) && n->view_src != scale2) {
                        continue;
                    }
                    idxs[count] = k;
                    ops[count]  = n->op;
                    count++;
                }
                const int out_nodes[] = { j + 2 };
                if (ggml_can_fuse_subgraph_ext(cgraph, idxs, count, ops, out_nodes, 1)) {
                    pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, j + 2);
                    ggml_cuda_hc_combine_args args;
                    args.residual  = res;
                    args.block_out = b;
                    args.inject    = inject;
                    args.dst       = add;
                    args.s1        = ggml_get_op_params_f32(scale1, 0);
                    args.b1        = ggml_get_op_params_f32(scale1, 1);
                    args.s2        = ggml_get_op_params_f32(scale2, 0);
                    args.b2        = ggml_get_op_params_f32(scale2, 1);
                    ggml_cuda_op_hc_combine(*cuda_ctx, args);
                    return j + 2 - i;
                }
            }
        }
    }

    if (node->op == GGML_OP_CONT && i + 2 < cgraph->n_nodes) {
        ggml_tensor * unary = cgraph->nodes[i + 1];
        ggml_tensor * mul = cgraph->nodes[i + 2];
        const ggml_tensor * gate = node->src[0];
        const ggml_tensor * other = mul->src[0] == unary ? mul->src[1] : mul->src[0];
        const int out_nodes[] = { i + 2 };
        if (unary->op == GGML_OP_UNARY && ggml_get_unary_op(unary) == GGML_UNARY_OP_SIGMOID && mul->op == GGML_OP_MUL &&
                (mul->src[0] == unary || mul->src[1] == unary) && gate->type == GGML_TYPE_F32 && other->type == GGML_TYPE_F32 &&
                gate->nb[0] == sizeof(float) && gate->nb[1] == 2 * gate->ne[0] * sizeof(float) &&
                gate->nb[2] == gate->nb[1] * gate->ne[1] && gate->nb[3] == gate->nb[2] * gate->ne[2] &&
                ggml_is_contiguous(other) && ggml_are_same_shape(node, other) && ggml_are_same_shape(unary, node) &&
                ggml_are_same_shape(mul, other) &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL }, { i + 2 }) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, out_nodes, 1)) {
            pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 2);
            uint16_t * dst16 = ggml_cuda_bf16_for_mmb_reader(*cuda_ctx, cgraph, i + 2, mul);
            const bool store_f32 = !((ggml_cuda_pao_35b_p12_fuse_mask() & 4) != 0 && dst16 != nullptr && ggml_cuda_mmb_is_bf16_only(*cuda_ctx, mul));
            ggml_cuda_op_cont_sigmoid_mul(*cuda_ctx, node, unary, mul, dst16, store_f32);
            return 2;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 1);
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 1);
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 2);
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    // scale -> silu/sigmoid -> quantized matvec (decode): apply the activation while the matvec quantizes it
    if (node->op == GGML_OP_SCALE && node->type == GGML_TYPE_F32 && i + 2 < cgraph->n_nodes &&
        cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
        (ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SILU || ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID) &&
        cgraph->nodes[i + 2]->op == GGML_OP_MUL_MAT && cgraph->nodes[i + 2]->src[1] == cgraph->nodes[i + 1] &&
        cgraph->nodes[i + 1]->src[0] == node && cgraph->nodes[i + 1]->type == GGML_TYPE_F32 && node->src[0]->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(node->src[0]) && ggml_are_same_shape(node->src[0], cgraph->nodes[i + 1]) &&
        ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL_MAT }, { i + 2 }) &&
        ggml_cuda_mul_mat_vec_q_fq_prologue_ok(*cuda_ctx, cgraph->nodes[i + 2], node->src[0])) {
        pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 2);
        const int y_op = ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SILU ? 1 : 2;
        ggml_tensor * mm = cgraph->nodes[i + 2];

        ggml_cuda_mul_mat_vec_q_fq_prologue(*cuda_ctx, mm, node->src[0],
            ggml_get_op_params_f32(node, 0), ggml_get_op_params_f32(node, 1), y_op);
        return 2;
    }

    // scale -> silu/sigmoid (e.g. the qwen4exp hyper-connection low-rank gate: silu(x / hc))
    if (node->op == GGML_OP_SCALE && node->type == GGML_TYPE_F32 && i + 1 < cgraph->n_nodes &&
        cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
        (ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SILU || ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID) &&
        cgraph->nodes[i + 1]->type == GGML_TYPE_F32 && node->src[0]->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(cgraph->nodes[i + 1]) &&
        ggml_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY })) {
        pao_npu_wait_fuse_span(cgraph->nodes, cgraph->n_nodes, i + 1, i + 1);
        ggml_cuda_op_scale_unary(*cuda_ctx, node, cgraph->nodes[i + 1],
            ggml_cuda_bf16_for_mmb_reader(*cuda_ctx, cgraph, i + 1, cgraph->nodes[i + 1]));
        return 1;
    }

    return 0;
}

#ifdef GGML_PAO_NPU
// ---- PaoAI (PH1 C1, spec-ph1.md r1): the defer decision. One map per graph compute: root tensor -> the compute nodes that read it
// (through any view). A pending NPU dst is deferred only if exactly ONE node reads it and that node is a supported site, tested
// with the same matcher its launch runs (qkv: the transposed concat, refused when the PLE / GDN conv or decode paths take it;
// z: the silu gated norm with no gate MUL_MAT in its span; O: M1's add + norm).
struct ggml_cuda_pao_defer_map {
    const ggml_cgraph * g = nullptr;
    std::unordered_map<const ggml_tensor *, std::vector<int>> readers;
};
static ggml_cuda_pao_defer_map s_pao_defer_map;

static const std::vector<int> * ggml_cuda_pao_defer_readers(const ggml_cgraph * g, const ggml_tensor * x) {
    ggml_cuda_pao_defer_map & m = s_pao_defer_map;
    if (m.g != g) {
        m.readers.clear();
        for (int k = 0; k < g->n_nodes; ++k) {
            const ggml_tensor * t = g->nodes[k];
            if (ggml_cuda_is_view_or_noop(t)) {
                continue;
            }
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                const ggml_tensor * s = t->src[j];
                if (!s) {
                    continue;
                }
                std::vector<int> & v = m.readers[s->view_src ? s->view_src : s];
                if (v.empty() || v.back() != k) {
                    v.push_back(k);
                }
            }
        }
        m.g = g;
    }
    auto it = m.readers.find(x);
    return it == m.readers.end() ? nullptr : &it->second;
}

// 0 = defer at (site, reader); else the reason it is refused (printed by PAOAI_NPU_DEFER_TRACE=1)
static int ggml_cuda_pao_defer_site(ggml_backend_cuda_context * ctx, ggml_cgraph * g, const ggml_tensor * x, int cls, int & site, int & reader) {
    const std::vector<int> * rd = ggml_cuda_pao_defer_readers(g, x);
    if (!rd || rd->size() != 1) {
        return rd ? 1 : 2;   // 1 = more than one reader, 2 = no reader in this graph
    }
    reader = (*rd)[0];
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || (x->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 3;
    }
    const int r = reader;
    ggml_tensor * rn = g->nodes[r];
    if (s_precomputed.count(rn)) {
        return 4;
    }
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    auto root = [](const ggml_tensor * t) { return t ? (t->view_src ? t->view_src : t) : nullptr; };
    if (cls == 1) {
        if (rn->op != GGML_OP_CONCAT || root(rn->src[1]) != x || !rn->src[0] || root(rn->src[0]) == x ||
                ggml_nelements(rn->src[1]) != ggml_nelements(x)) {   // PH1R-07: the transposed view covers the whole dst
            return 10;
        }
        if (!ggml_cuda_pao_concat_t_ok(rn)) {
            return 11;   // fewer than 32 words or another layout: the transposed kernel does not run today either
        }
        ggml_cuda_ple_conv_match pm;
        ggml_cuda_gdn_conv_match gm;
        if (ggml_cuda_ple_conv_match_at_concat(g, r, pm)) {
            return 12;
        }
        if (ggml_cuda_gdn_conv_match_at_concat(g, r, gm)) {
            if (!paoai_p2_gdn_conv()) {
                return 13;   // the last piece of a layer: the chunked GDN reads qkv itself
            }
            int i_rms = -1, last = -1, ig = -1;
            const ggml_tensor * q_raw = nullptr, * k_raw = nullptr;
            float eps = 0.0f, mul = 1.0f;
            if (ggml_cuda_gdn_conv_chunk_match(*ctx, g, gm.conv_idx, gm, i_rms, last, ig, q_raw, k_raw, eps, mul)) {
                site = ig;
                reader = ig;
            } else {
                site = gm.conv_idx;
                reader = gm.conv_idx;
            }
            return 0;
        }
        if (GGML_CUDA_CC_IS_AMD(cc)) {
            ggml_cuda_gdn_decode_args da;
            if (ggml_cuda_try_gdn_decode_fusion(g, r, da) > 0) {
                return 14;
            }
        }
        site = r;
        return 0;
    }
    if (cls == 2) {
        if (rn->op != GGML_OP_UNARY || !GGML_CUDA_CC_IS_RDNA3_5(cc)) {
            return 20;
        }
        for (int i0 = r - 1; i0 >= 0 && i0 >= r - 6; --i0) {
            if (g->nodes[i0]->op != GGML_OP_RMS_NORM) {
                continue;
            }
            ggml_cuda_norm_gated_match m;
            const int skip = ggml_cuda_norm_gated_match_at(g, i0, m);
            if (skip <= 0 || i0 + skip < r) {
                continue;
            }
            if (root(m.z) != x || m.z->data != x->data || !ggml_is_contiguous(m.z) || ggml_nelements(m.z) != ggml_nelements(x)) {
                return 22;
            }
            if (m.staged || m.pre >= 0 || !m.silu || s_precomputed.count(g->nodes[i0])) {
                return 23;
            }
            if (paoai_p2_gdn_outnorm()) {
                for (int ig = i0 - 1; ig >= 0 && ig >= i0 - 16; --ig) {
                    if (g->nodes[ig]->op != GGML_OP_GATED_DELTA_NET) {
                        continue;
                    }
                    ggml_cuda_norm_gated_match gm;
                    int j_out = -1, sk = 0, r_sig = -1;
                    if (ggml_cuda_gdn_out_norm_match(*ctx, g, ig, j_out, gm, sk, r_sig) && j_out == i0) {
                        site = ig;
                        return 0;
                    }
                }
            }
            site = i0;
            return 0;
        }
        return 21;
    }
    if (cls == 3) {
        if (rn->op != GGML_OP_ADD || !ggml_cuda_pao_mg_on(1)) {
            return 30;
        }
        if (ggml_cuda_pao_addnorm16_match(ctx, g, r) <= 0) {
            return 31;
        }
        for (const ggml_tensor * t : { rn->src[0], rn->src[1] }) {
            if (t && root(t) == x && t->data == x->data && ggml_nelements(t) == ggml_nelements(x)) {
                site = r;
                return 0;
            }
        }
        return 32;
    }
    return 9;
}

static bool paoai_npu_skip_split_drain(void) {
    static const bool v = []() {
        const char * env = getenv("PAOAI_NPU_SKIP_SPLIT_DRAIN");
        const bool on = env && strcmp(env, "1") == 0;
        if (on) {
            fprintf(stderr, "PAOAI_NPU_SKIP_SPLIT_DRAIN=1\n");
            fflush(stderr);
        }
        return on;
    }();
    return v;
}

// before pao_npu_before at node i: decide every pending job that has no decision yet (jobs are decided once)
static void ggml_cuda_pao_defer_decide(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int i) {
    const int mode = pao_npu_defer_mode();
    if (!mode || pao_npu_pending() == 0) {
        return;
    }
    const void * tag[16];
    int cls[16], single[16];
    const int n = pao_npu_defer_undecided(tag, cls, single, 16);
    for (int k = 0; k < n; ++k) {
        int site = -1, reader = -1;
        const bool on = tag[k] && cls[k] > 0 && (mode & (1 << (cls[k] - 1))) != 0 && single[k];
        int why = !tag[k] ? 5 : cls[k] == 0 ? 6 : !single[k] ? 7 : !on ? 8 : 0;
        if (why == 0) {
            why = ggml_cuda_pao_defer_site(ctx, g, (const ggml_tensor *) tag[k], cls[k], site, reader);
        }
        if (why == 0 && site < i) {
            why = 40;
        }
        static const bool trace = getenv("PAOAI_NPU_DEFER_TRACE") && atoi(getenv("PAOAI_NPU_DEFER_TRACE")) != 0;
        static int traced = 0;
        if (trace && cls[k] != 0 && why != 0 && traced < 400) {   // the refusals only (the yes count is in the decisions line)
            ++traced;
            const ggml_tensor * x = (const ggml_tensor *) tag[k];
            const ggml_tensor * rn = reader >= 0 && reader < g->n_nodes ? g->nodes[reader] : nullptr;
            fprintf(stderr, "npu-detail: defer-trace node %d cls %d %s %s why %d site %d reader %d %s %s\n", i, cls[k], x ? x->name : "-",
                    why == 0 ? "yes" : "no", why, site, reader, rn ? ggml_op_name(rn->op) : "-", rn ? rn->name : "-");
        }
        pao_npu_defer_decide(tag[k], why == 0 ? 1 : 0, site, reader);
    }
}
#endif

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, const void * graph_key) {
    bool graph_evaluated_or_captured = false;

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            // PaoAI (Mini-spec L4): L4's state for this node walk (returns at once when both switches are off)
            paoai_l4_eval_begin(*cuda_ctx, cgraph, &s_precomputed, !stream_ctx.concurrent_events.empty());
#ifdef GGML_PAO_NPU
            s_pao_defer_map.g = nullptr;   // PaoAI (PH1 C1): the reader map is rebuilt once per node walk (graphs are rebuilt and reused)
#endif

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                prev_i = i;

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

#ifdef GGML_PAO_NPU
                ggml_cuda_pao_defer_decide(cuda_ctx, cgraph, i);   // PaoAI (PH1 C1): no-op while PAOAI_NPU_DEFER is off
#endif
                pao_npu_before(cgraph->nodes, cgraph->n_nodes, i);   // PaoAI (E3 part C): wait + unpack pending NPU jobs this node (or its fusion window) touches
                cuda_ctx->l4.job = i;   // PaoAI (Mini-spec L4): where this job starts (L4-Q's write check)
                int nodes_to_skip = ggml_cuda_try_fuse(cuda_ctx, cgraph, i);
                pao_npu_after_fuse(cgraph->nodes, cgraph->n_nodes, i, nodes_to_skip);   // PaoAI (E3 part C): abort if a fused span outran the before-node window with jobs pending

                if (nodes_to_skip == GGML_CUDA_FUSED_SELF) {
                    continue;
                }
                if (nodes_to_skip != 0) {
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    i += nodes_to_skip;
                    continue;
                }
#ifndef NDEBUG
                // On integrated GPUs (APUs, e.g. RDNA3.5) the scheduler may place a
                // node's output on the host-visible buffer, which the compute path
                // handles. Allow that here, mirroring the src-tensor check below.
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                       (integrated && ggml_backend_buft_is_cuda_host(node->buffer->buft)));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }
            if (!paoai_npu_skip_split_drain() || pao_npu_defer_mode() != 0 || !ggml_backend_sched_paoai_same_backend_next()) {
                pao_npu_drain();   // PaoAI (E3 part C): graph end, every pending NPU job waited for and unpacked
            }

            if (cuda_ctx->l4.cgraph != nullptr) {   // PaoAI (Mini-spec L4): the kept buffer back to the pool; the counts kept or added
#ifdef USE_CUDA_GRAPH
                paoai_l4_eval_end(*cuda_ctx, use_cuda_graph ? &cuda_ctx->cuda_graph(graph_key)->l4 : nullptr);
#else
                paoai_l4_eval_end(*cuda_ctx, nullptr);
#endif // USE_CUDA_GRAPH
            }
        }

#ifdef USE_CUDA_GRAPH
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            if (graph->graph != nullptr) {
                CUDA_CHECK(cudaGraphDestroy(graph->graph));
                graph->graph = nullptr;
            }

            CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &graph->graph));
            graph_evaluated_or_captured = true; // CUDA graph has been captured
#if defined(GGML_USE_HIP)
            if (ggml_hip_census_enabled()) {
                ggml_hip_census_end(graph->graph); // R7-1: node types + copy call sites of this plan
            }
#endif // defined(GGML_USE_HIP)
            if (ggml_hip_graph_stats_on) {
                ggml_hip_graph_stats.captures++;
                ggml_hip_graph_stats.us_capture += ggml_time_us() - ggml_hip_graph_capture_t0;
            }

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph) {
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        bool fresh_instance = false;
        if (graph->instance == nullptr) { // Create executable graph from captured graph.
            const int64_t t_inst0 = ggml_hip_graph_stats_on ? ggml_time_us() : 0;
            CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
            fresh_instance = true;
            if (ggml_hip_graph_stats_on) {
                ggml_hip_graph_stats.instantiates++;
                ggml_hip_graph_stats.us_instantiate += ggml_time_us() - t_inst0;
            }
        }
        if (cuda_graph_update_required) { // Update graph executable
            if (ggml_hip_graph_reinstantiate_on) {
                // 6l-R: a fresh executable instead of an in-place update (a preloaded PM4 layer replays only executables
                // that were never updated); the update right after a fresh instantiate is redundant and skipped
                if (!fresh_instance) {
                    const int64_t t_inst0 = ggml_hip_graph_stats_on ? ggml_time_us() : 0;
                    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream())); // the old executable may still be in flight
                    CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
                    graph->instance = nullptr;
                    CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
                    if (ggml_hip_graph_stats_on) {
                        ggml_hip_graph_stats.reinstantiates++;
                        ggml_hip_graph_stats.us_instantiate += ggml_time_us() - t_inst0;
                    }
                }
            } else {
                ggml_cuda_graph_update_executable(cuda_ctx, graph_key);
            }
        }
        // Launch graph
        CUDA_CHECK(cudaGraphLaunch(graph->instance, cuda_ctx->stream()));
        paoai_l4_launched(graph->l4);   // PaoAI (Mini-spec L4): a replay runs the captured jobs again (returns at once when off)
        if (ggml_hip_graph_stats_on) {
            ggml_hip_graph_stats_launch(cuda_ctx->cuda_graphs.size());
        }
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    static const bool disable_graphs_env = getenv("GGML_CUDA_DISABLE_GRAPHS") != nullptr && atoi(getenv("GGML_CUDA_DISABLE_GRAPHS")) != 0;
    if (disable_graphs_env) {
        graph->disable_due_to_gpu_arch = true;
    }

    if (graph->graph == nullptr) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            if (!graph->disable_due_to_gpu_arch) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

// the marks are keyed by tensor pointer and belong to the graphs graph_optimize last saw. A graph computed without
// that optimize (test-backend-ops, any direct ggml_backend_graph_compute caller) can recycle those addresses, so a
// producer would store BF16 into a tensor of another graph and a plain reader would abort. Fingerprint each optimized
// split and drop the marks when a graph arrives that none of them match; a reused (identical) graph keeps them.
static uint64_t ggml_cuda_graph_sig(const ggml_cgraph * cgraph) {
    // no data pointers: the scheduler allocates after graph_optimize, so they differ between optimize and compute
    uint64_t h = 1469598103934665603ull ^ (uint64_t) cgraph->n_nodes;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * t = cgraph->nodes[i];
        h = (h ^ (uint64_t) (uintptr_t) t) * 1099511628211ull;
        h = (h ^ (uint64_t) t->op ^ ((uint64_t) t->ne[0] << 8) ^ ((uint64_t) t->ne[1] << 24)) * 1099511628211ull;
        for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) {
            h = (h ^ (uint64_t) (uintptr_t) t->src[s]) * 1099511628211ull;
        }
    }
    return h;
}

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    if (ggml_cuda_mmb_marks_count(*cuda_ctx) > 0) {
        const uint64_t sig = ggml_cuda_graph_sig(cgraph);
        if (std::find(cuda_ctx->mmb_graph_sigs.begin(), cuda_ctx->mmb_graph_sigs.end(), sig) == cuda_ctx->mmb_graph_sigs.end()) {
            ggml_cuda_mmb_marks_clear(*cuda_ctx);
            cuda_ctx->mmb_graph_sigs.clear();
            cuda_ctx->mmb_res16_pending.clear();
            cuda_ctx->mmb_first_split = nullptr;
        }
    }
    ggml_cuda_mmb_begin_graph(*cuda_ctx);
    ggml_cuda_pao_fk_begin_graph(*cuda_ctx);   // PaoAI (Mini-spec FK)

    ggml_cuda_set_device(cuda_ctx->device);

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    const void * graph_key = nullptr;

#ifdef USE_CUDA_GRAPH
    graph_key = ggml_cuda_graph_get_key(cgraph);

    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    if (graph->is_enabled()) {
        const bool graph_compatible = ggml_cuda_graph_check_compability(cgraph);
        if (graph_compatible) {
            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);

            if (!graph->warmup_complete) {
                // Warmup: need at least 2 calls with no property change on the 2nd call
                if (!properties_changed) {
                    graph->warmup_complete = true;
                    GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: properties changed or first call - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation
                if (properties_changed) {
                    // Properties changed - reset warmup, execute directly until stable again
                    graph->warmup_complete = false;
                    GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                    if (ggml_hip_graph_stats_on) {
                        ggml_hip_graph_stats.resets++;
                    }
                } else {
                    use_cuda_graph = true;
                    cuda_graph_update_required = graph->instance == nullptr;
                }
            }
        }
    }
    if (ggml_hip_graph_stats_on && !use_cuda_graph) {
        ggml_hip_graph_stats.direct++;
    }
#endif // USE_CUDA_GRAPH

    paoai_l4_compute_begin(*cuda_ctx);   // PaoAI (Mini-spec L4): the start line; the byte checks' device state, before any capture

    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

#ifdef USE_CUDA_GRAPH
        if (ggml_hip_graph_stats_on) {
            ggml_hip_graph_capture_t0 = ggml_time_us();
        }
#endif // USE_CUDA_GRAPH
#if defined(GGML_USE_HIP)
        if (ggml_hip_census_enabled()) {
            ggml_hip_census_begin();
        }
#endif // defined(GGML_USE_HIP)
        g_qs1_capture_count++; // PaoAI QS1
        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
    }

    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);
    paoai_l4_compute_end(*cuda_ctx);     // PaoAI (Mini-spec L4): with PAOAI_L4_VERIFY=1, the byte checks' result (one wait)

    cuda_ctx->mmb_after_compute = true;
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}


// true when every use of x, and of the views of x present in this split, is a node of this split graph. The scheduler
// optimizes each split separately and the split graph view shares the full graph's use counts, so a reader that lives
// in a later split (llama-bench's zero-output prefill ubatches place the final get_rows elsewhere) shows up as a use
// count the local scan cannot account for; such a tensor must keep its F32 store.
static bool ggml_cuda_marks_is_view(const ggml_tensor * t) {
    return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
}

static int ggml_cuda_marks_uses(const ggml_cgraph * g, const ggml_tensor * t) {
    const size_t h = ggml_hash_find(&g->visited_hash_set, t);
    return h == GGML_HASHSET_FULL || !ggml_bitset_get(g->visited_hash_set.used, h) ? -1 : g->use_counts[h];
}

// uses of x (and of its views present in this split) that no node of this split accounts for; -1 when unknown
static int ggml_cuda_marks_readers_left(const ggml_cgraph * g, const ggml_tensor * x) {
    int expected = ggml_cuda_marks_uses(g, x), found = 0;
    if (expected < 0) return -1;
    for (int i = 0; i < g->n_nodes; ++i) {
        const ggml_tensor * t = g->nodes[i];
        if (t != x && ggml_cuda_marks_is_view(t) && t->view_src == x) {
            const int u = ggml_cuda_marks_uses(g, t);
            if (u < 0) return -1;
            expected += u;
        }
        for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) {
            const ggml_tensor * src = t->src[s];
            if (src == x || (ggml_cuda_marks_is_view(src) && src->view_src == x)) ++found;
        }
    }
    return expected - found;
}

static bool ggml_cuda_marks_readers_local(const ggml_cgraph * g, const ggml_tensor * x) {
    return ggml_cuda_marks_readers_left(g, x) == 0;
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    {   // marks live for the whole scheduled graph (all splits): clear at the first optimize after a compute, or when the first split repeats
        const void * key = cgraph->n_nodes ? cgraph->nodes[0] : nullptr;
        if (cuda_ctx->mmb_after_compute || cuda_ctx->mmb_first_split == nullptr || key == cuda_ctx->mmb_first_split) { ggml_cuda_mmb_marks_clear(*cuda_ctx); cuda_ctx->mmb_graph_sigs.clear(); cuda_ctx->mmb_res16_pending.clear(); cuda_ctx->mmb_first_split = key; cuda_ctx->mmb_after_compute = false; }
    }
    // MoE prefill with a sigmoid-gated shared expert (qwen4exp, and any model with the same pattern): the weighted
    // reduction is followed by the shared-expert GEMMs and only then by SIGMOID(gate) -> MUL(shexp, .) -> ADD(moe_out, .).
    // Move the reduction nodes down to just before the SIGMOID so the fusion computes reduction + merge in one kernel.
    // Only done when that fusion can fire (same predicate) and no node in between reads a reduction node or writes
    // (in place / through a view) memory the reduction reads. Runs before allocation, so buffer lifetimes follow the new
    // order. GGML_CUDA_DISABLE_MOE_SGMA=1 or GGML_CUDA_DISABLE_FUSION=1 keeps the original order.
    if (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc) && ggml_cuda_moe_sgma_enabled()) {
        auto root = [](const ggml_tensor * t) { return t->view_src ? t->view_src : t; };
        // readers of t in this graph (the use-count table is not guaranteed on a split's graph view)
        auto n_uses = [&](const ggml_tensor * t) {
            int c = 0;
            for (int n = 0; n < cgraph->n_nodes; ++n) {
                for (int s = 0; s < GGML_MAX_SRC && cgraph->nodes[n]->src[s]; ++s) {
                    c += cgraph->nodes[n]->src[s] == t;
                }
            }
            return c;
        };
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i]->op != GGML_OP_MUL) continue;
            ggml_cuda_moe_weighted_reduction_match mm;
            if (!ggml_cuda_match_moe_weighted_reduction(cgraph, i, mm) || ggml_nrows(mm.dst) < 512) continue;
            const int cnt = mm.node_count;
            int k = -1;
            for (int n = i + cnt; n + 2 < cgraph->n_nodes && n <= i + cnt + 24; ++n) {
                const ggml_tensor * sig = cgraph->nodes[n], * mul = cgraph->nodes[n + 1], * add = cgraph->nodes[n + 2];
                if (ggml_cuda_moe_sgma_tail(mm, sig, mul, add)) { k = n; break; }
            }
            if (k <= i + cnt) continue;   // not found, or already adjacent
            if (n_uses(mm.dst) != 1 || n_uses(cgraph->nodes[k]) != 1 || n_uses(cgraph->nodes[k + 1]) != 1) continue;
            bool indep = true;
            for (int n = i + cnt; n < k && indep; ++n) {
                const ggml_tensor * t = cgraph->nodes[n];
                for (int r = i; r < i + cnt && indep; ++r) {
                    const ggml_tensor * red = cgraph->nodes[r];
                    for (int s = 0; s < GGML_MAX_SRC && t->src[s] && indep; ++s) {          // t reads a reduction node
                        indep = t->src[s] != red && root(t->src[s]) != red;
                    }
                    for (int s = 0; s < GGML_MAX_SRC && red->src[s] && indep; ++s) {        // t writes what the reduction reads
                        indep = !(t->view_src && root(red->src[s]) == t->view_src) && red->src[s] != t;
                    }
                }
            }
            if (!indep) continue;
            std::rotate(cgraph->nodes + i, cgraph->nodes + i + cnt, cgraph->nodes + k);   // [between][reduction] SIGMOID MUL ADD
            i = k + 2;
        }
    }
    {   // HC16: mark tensors whose readers all take the BF16 copy, so their producers skip the F32 store
        if (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
            const int ws = ggml_cuda_info().devices[cuda_ctx->device].warp_size;
            auto reads = [](const ggml_tensor * t, const ggml_tensor * x) { for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) if (t->src[s] == x || t->src[s]->view_src == x) return true; return false; };
            // normalized stream xn: read only by MMB GEMMs (which take the BF16 copy) and the fused stream mix
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                ggml_cuda_hc_combine_norm_args ca;
                if (ggml_cuda_match_hc_combine_norm(cgraph, i, ca, ws, false) <= 0) continue;   // structure only: no data pointers yet
                const ggml_tensor * xn = ca.out_xn;
                if (ggml_nrows(xn) < 512) continue;
                bool ok = true; int nread = 0;
                for (int n = i + 1; n < cgraph->n_nodes && ok; ++n) {
                    const ggml_tensor * t = cgraph->nodes[n];
                    if (!reads(t, xn)) continue;
                    ++nread;
                    if (t == ca.out_inject) continue;
                    if (t->op == GGML_OP_MUL_MAT && t->src[0]->type != GGML_TYPE_F32 &&
                        ggml_cuda_mmb_supported_mm(*cuda_ctx, t->src[0], t->src[1], t)) {
#ifdef GGML_PAO_NPU
                        // NPU-taken Q8_0 tensors read F32 activations directly (no BF16 copy), so keep F32 store on xn.
                        const int64_t nt_t = t->src[1]->ne[1] * t->src[1]->ne[2] * t->src[1]->ne[3];
                        if (t->src[0]->type == GGML_TYPE_Q8_0 && pao_npu_enabled() &&
                            (!pao_npu_unified_mode() || nt_t >= PAO_NPU_UNIFIED_MIN_T) &&
                            pao_npu_will_take_kind(t->src[0]->name)) {
                            ok = false;
                            break;
                        }
#endif
                        continue;
                    }
                    if (t->op == GGML_OP_MUL && n >= 1) { ggml_cuda_hc_mix_args ma; if (ggml_cuda_hc_mix_closed(cgraph, n - 1, ma) > 0 && (ma.xn == t->src[0] || ma.xn == t->src[1]) && (ma.xn == xn || ma.xn->view_src == xn)) continue; }
                    if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) continue;
                    ok = false;
                }
                if (ok && nread > 0 && ggml_cuda_marks_readers_local(cgraph, xn)) ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, xn);
            }
            if (ggml_cuda_mmb_blk16()) {   // block_out (attention out-proj / MoE merge) is read only by the fused combine
                std::vector<const ggml_tensor *> blks;
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    ggml_cuda_hc_combine_norm_args ca;
                    if (ggml_cuda_match_hc_combine_norm(cgraph, i, ca, ws, false) > 0)
                        blks.push_back(ca.block_out->view_src ? ca.block_out->view_src : ca.block_out);
                }
                for (const ggml_tensor * b : blks) {
                    if (ggml_nrows(b) < 512 || b->ne[0] % 8 != 0) continue;
                    bool producer_ok = false;   // only producers that honour a BF16 mark
                    if (b->op == GGML_OP_MUL_MAT && ggml_cuda_mmb_supported_mm(*cuda_ctx, b->src[0], b->src[1], b)) {
                        producer_ok = true;
#ifdef GGML_PAO_NPU
                        // NPU-taken Q8_0 tensors unpack F32 into dst, never BF16.
                        const int64_t nt_b = b->src[1]->ne[1] * b->src[1]->ne[2] * b->src[1]->ne[3];
                        if (b->src[0]->type == GGML_TYPE_Q8_0 && pao_npu_enabled() &&
                            (!pao_npu_unified_mode() || nt_b >= PAO_NPU_UNIFIED_MIN_T) &&
                            pao_npu_will_take_kind(b->src[0]->name)) {
                            producer_ok = false;
                        }
#endif
                    }
                    if (!producer_ok) {
                        for (int k = 0; k < cgraph->n_nodes && !producer_ok; ++k) {
                            ggml_cuda_moe_weighted_reduction_match mm;
                            if (cgraph->nodes[k]->op != GGML_OP_MUL) continue;
                            if (!ggml_cuda_match_moe_weighted_reduction(cgraph, k, mm)) continue;
                            if (mm.dst == b) producer_ok = true;
                            else if (k + mm.node_count < cgraph->n_nodes &&
                                     cgraph->nodes[k + mm.node_count] == b && b->op == GGML_OP_ADD &&
                                     ggml_node_has_n_uses(cgraph, k + mm.node_count - 1, 1) &&
                                     (b->src[0] == mm.dst || b->src[1] == mm.dst)) producer_ok = true;
                            else if (ggml_cuda_pao_35b_p4_enabled() && ggml_cuda_moe_sgma_enabled() &&
                                     k + mm.node_count + 2 < cgraph->n_nodes &&
                                     cgraph->nodes[k + mm.node_count + 2] == b && b->op == GGML_OP_ADD &&
                                     ggml_node_has_n_uses(cgraph, k + mm.node_count - 1, 1) &&
                                     ggml_node_has_n_uses(cgraph, k + mm.node_count, 1) &&
                                     ggml_node_has_n_uses(cgraph, k + mm.node_count + 1, 1) &&
                                     ggml_cuda_moe_sgma_tail(mm, cgraph->nodes[k + mm.node_count], cgraph->nodes[k + mm.node_count + 1], const_cast<ggml_tensor *>(b))) producer_ok = true;
                        }
                    }
                    if (!producer_ok) continue;
                    int bi = -1;
                    for (int k = 0; k < cgraph->n_nodes; ++k) if (cgraph->nodes[k] == b) { bi = k; break; }
                    if (bi < 0) continue;
                    bool ok = true; int nread = 0;
                    for (int n = bi + 1; n < cgraph->n_nodes && ok; ++n) {
                        const ggml_tensor * t = cgraph->nodes[n];
                        if (!reads(t, b)) continue;
                        ++nread;
                        if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_REPEAT) continue;
                        if (t->op == GGML_OP_MUL || t->op == GGML_OP_ADD) continue;
                        ok = false;
                    }
                    if (ok && nread > 0 && ggml_cuda_marks_readers_local(cgraph, b)) ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, b);
                }
            }
            if (ggml_cuda_mmb_res16()) {   // residual stream: the only readers are the fused norm and the next combine
                std::vector<std::pair<const ggml_tensor *, const ggml_tensor *>> comb;
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    ggml_cuda_hc_combine_norm_args ca;
                    if (ggml_cuda_match_hc_combine_norm(cgraph, i, ca, ws, false) > 0) comb.emplace_back(ca.residual, ca.out_res);
                }
                auto is_next_combine = [&comb](const ggml_tensor * r, const ggml_tensor * t) {
                    for (const auto & d : comb) {
                        const ggml_tensor * dr = d.first->view_src ? d.first->view_src : d.first;
                        if (dr == r && d.second == t) return true;
                    }
                    return false;
                };
                // The scheduler cuts a split wherever the input count runs out (GGML_SCHED_MAX_SPLIT_INPUTS), so a
                // residual's next combine can land in a later split. Every split is optimized before any is computed
                // and the marks live for the whole graph, so finish the reader check here instead of dropping the
                // mark: otherwise precision depends on where the cuts fall (e.g. QSA fast vs full re-pool inputs).
                // Only the next fused combine may read it across a cut; a reader on another backend is never seen,
                // so its residual stays F32.
                auto & pending = cuda_ctx->mmb_res16_pending;
                for (auto it = pending.begin(); it != pending.end(); ) {
                    const ggml_tensor * r = it->first;
                    int left = it->second;
                    bool ok = true;
                    for (int n = 0; n < cgraph->n_nodes && ok; ++n) {
                        const ggml_tensor * t = cgraph->nodes[n];
                        const bool view_of_r = t != r && ggml_cuda_marks_is_view(t) && t->view_src == r;
                        if (view_of_r) {
                            const int u = ggml_cuda_marks_uses(cgraph, t);
                            if (u < 0) { ok = false; break; }
                            left += u;
                        }
                        for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) {
                            const ggml_tensor * src = t->src[s];
                            if (src != r && !(ggml_cuda_marks_is_view(src) && src->view_src == r)) continue;
                            --left;
                            if (view_of_r && (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE)) continue;
                            if (!is_next_combine(r, t)) ok = false;
                        }
                    }
                    if (!ok || left < 0) { it = pending.erase(it); continue; }
                    if (left == 0) { ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, r); it = pending.erase(it); continue; }
                    it->second = left;
                    ++it;
                }
                for (const auto & c : comb) {
                    const ggml_tensor * r = c.second;
                    if (ggml_nrows(r) < 512) continue;
                    int ri = -1;
                    for (int k = 0; k < cgraph->n_nodes; ++k) if (cgraph->nodes[k] == r) { ri = k; break; }
                    if (ri < 0) continue;
                    bool ok = true; int nread = 0;
                    for (int n = ri + 1; n < cgraph->n_nodes && ok; ++n) {
                        const ggml_tensor * t = cgraph->nodes[n];
                        if (!reads(t, r)) continue;
                        ++nread;
                        if (t->op == GGML_OP_RMS_NORM) continue;
                        if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) continue;
                        if (is_next_combine(r, t)) continue;
                        ok = false;
                    }
                    if (!ok) continue;
                    const int left = ggml_cuda_marks_readers_left(cgraph, r);
                    if (left == 0 && nread > 0) ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, r);
                    else if (left > 0) pending[r] = left;
                }
            }
            static const int pao_df2_guard = []() {
                const char * e = getenv("PAOAI_35B_DFLASH_V2");
                return (e && e[0]) ? atoi(e) : 1; // sealed default ON (=0 rollback)
            }();
            for (int i = 0; i < cgraph->n_nodes; ++i) {   // fused stream mix output read only by MMB GEMMs
                ggml_cuda_hc_mix_args ma;
                if (ggml_cuda_hc_mix_closed(cgraph, i, ma) <= 0 || !ma.dst) continue;
                const ggml_tensor * d = ma.dst;
                if (ggml_nrows(d) < 512) continue;
                // PaoAI Phase P7: ONLY the 5 DFlash2-tapped hc_mix tensors keep their F32 store.
                if (pao_df2_guard != 0 && strncmp(d->name, "pao_dflash_tap_", 15) == 0) continue;
                bool ok = true; int nread = 0;
                for (int n = i + 1; n < cgraph->n_nodes && ok; ++n) {
                    const ggml_tensor * t = cgraph->nodes[n];
                    if (!reads(t, d)) continue;
                    ++nread;
                    if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) continue;
                    if (t->op == GGML_OP_MUL_MAT && t->src[0]->type != GGML_TYPE_F32 &&
                        ggml_cuda_mmb_supported_mm(*cuda_ctx, t->src[0], t->src[1], t)) {
#ifdef GGML_PAO_NPU
                        // NPU-taken Q8_0 tensors read F32 activations directly (no BF16 copy), so keep F32 store on xn.
                        const int64_t nt_t = t->src[1]->ne[1] * t->src[1]->ne[2] * t->src[1]->ne[3];
                        if (t->src[0]->type == GGML_TYPE_Q8_0 && pao_npu_enabled() &&
                            (!pao_npu_unified_mode() || nt_t >= PAO_NPU_UNIFIED_MIN_T) &&
                            pao_npu_will_take_kind(t->src[0]->name)) {
                            ok = false;
                            break;
                        }
#endif
                        continue;
                    }
                    ok = false;
                }
                if (ok && nread > 0 && ggml_cuda_marks_readers_local(cgraph, d)) ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, d);
            }
            if ((ggml_cuda_pao_35b_p12_fuse_mask() & 4) != 0) {
                auto check_mmb_only = [&](int prod_idx, const ggml_tensor * d, bool require_immediate, bool no_intervening_swiglu) -> bool {
                    if (!d || (d->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || !ggml_is_contiguous(d) || ggml_nrows(d) < 512) return false;
                    bool first_checked = !require_immediate;
                    int nread = 0;
                    int last_read = -1;
                    for (int n = prod_idx + 1; n < cgraph->n_nodes; ++n) {
                        const ggml_tensor * t = cgraph->nodes[n];
                        if (!first_checked && !ggml_cuda_is_view_or_noop(t)) {
                            first_checked = true;
                            if (t->op != GGML_OP_MUL_MAT || !reads(t, d) || t->src[0]->type == GGML_TYPE_F32 ||
                                    !ggml_cuda_mmb_supported_mm(*cuda_ctx, t->src[0], t->src[1], t)) return false;
                        }
                        if (!reads(t, d)) continue;
                        ++nread;
                        last_read = n;
                        if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) continue;
                        if (t->op == GGML_OP_MUL_MAT && t->src[0]->type != GGML_TYPE_F32 &&
                                t->src[1] && (t->src[1] == d || (t->src[1]->view_src == d && t->src[1]->view_offs == 0)) &&
                                ggml_nelements(t->src[1]) == ggml_nelements(d) &&
                                ggml_cuda_mmb_supported_mm(*cuda_ctx, t->src[0], t->src[1], t)) {
#ifdef GGML_PAO_NPU
                            const int64_t nt_t = t->src[1]->ne[1] * t->src[1]->ne[2] * t->src[1]->ne[3];
                            if (t->src[0]->type == GGML_TYPE_Q8_0 && pao_npu_enabled() &&
                                (!pao_npu_unified_mode() || nt_t >= PAO_NPU_UNIFIED_MIN_T) &&
                                pao_npu_will_take_kind(t->src[0]->name)) return false;
#endif
                            continue;
                        }
                        return false;
                    }
                    if (!first_checked || nread == 0 || !ggml_cuda_marks_readers_local(cgraph, d)) return false;
                    if (no_intervening_swiglu) {
                        for (int n = prod_idx + 1; n < last_read; ++n) {
                            const ggml_tensor * t = cgraph->nodes[n];
                            if (t->op == GGML_OP_GLU && ggml_get_glu_op(t) == GGML_GLU_OP_SWIGLU &&
                                    (!t->src[0] || t->src[0]->op != GGML_OP_MUL_MAT_ID)) {
                                return false;
                            }
                        }
                    }
                    return true;
                };
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    const ggml_tensor * t0 = cgraph->nodes[i];
                    if (t0->op == GGML_OP_GLU && ggml_get_glu_op(t0) == GGML_GLU_OP_SWIGLU && t0->type == GGML_TYPE_F32 &&
                            (!t0->src[0] || t0->src[0]->op != GGML_OP_MUL_MAT_ID)) {
                        if (check_mmb_only(i, t0, false, true)) ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, t0);
                    } else if (t0->op == GGML_OP_CONT && i + 2 < cgraph->n_nodes) {
                        const ggml_tensor * u = cgraph->nodes[i + 1];
                        const ggml_tensor * m = cgraph->nodes[i + 2];
                        if (u->op == GGML_OP_UNARY && ggml_get_unary_op(u) == GGML_UNARY_OP_SIGMOID && m->op == GGML_OP_MUL &&
                                (m->src[0] == u || m->src[1] == u) && check_mmb_only(i + 2, m, true, false)) {
                            ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, m);
                        }
                    }
                }
            }
            if ((ggml_cuda_pao_35b_p13_fuse_mask() & 8) != 0) {
                for (int i = 0; i + 1 < cgraph->n_nodes; ++i) {
                    const ggml_tensor * rn = cgraph->nodes[i];
                    const ggml_tensor * ml = cgraph->nodes[i + 1];
                    if (rn->op != GGML_OP_RMS_NORM || ml->op != GGML_OP_MUL || (ml->src[0] != rn && ml->src[1] != rn)) continue;
                    if (!rn->src[0] || rn->src[0]->type != GGML_TYPE_F32 || ml->type != GGML_TYPE_F32) continue;
                    if (rn->ne[0] != 2048 || rn->ne[1] != 4 || rn->ne[2] < 512 || rn->ne[3] != 1) continue;
                    if (!ggml_is_contiguous(rn->src[0]) || !ggml_is_contiguous(ml) || (ml->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) continue;
                    if (!ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) continue;
                    bool ok = true; int nread = 0;
                    for (int n = i + 2; n < cgraph->n_nodes && ok; ++n) {
                        const ggml_tensor * t = cgraph->nodes[n];
                        if (!reads(t, ml)) continue;
                        ++nread;
                        if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) continue;
                        if (t->op == GGML_OP_MUL_MAT && t->src[0]->type != GGML_TYPE_F32 &&
                                t->src[1] && (t->src[1] == ml || (t->src[1]->view_src == ml && t->src[1]->view_offs == 0)) &&
                                ggml_nelements(t->src[1]) == ggml_nelements(ml) &&
                                ggml_cuda_mmb_supported_mm(*cuda_ctx, t->src[0], t->src[1], t)) {
#ifdef GGML_PAO_NPU
                            const int64_t nt_t = t->src[1]->ne[1] * t->src[1]->ne[2] * t->src[1]->ne[3];
                            if (t->src[0]->type == GGML_TYPE_Q8_0 && pao_npu_enabled() &&
                                (!pao_npu_unified_mode() || nt_t >= PAO_NPU_UNIFIED_MIN_T) &&
                                pao_npu_will_take_kind(t->src[0]->name)) { ok = false; break; }
#endif
                            continue;
                        }
                        if (t->op == GGML_OP_MUL && n >= 2 && ggml_cuda_mmb_gatemix()) {
                            ggml_cuda_hc_mix_args ma;
                            if (ggml_cuda_hc_mix_closed(cgraph, n - 1, ma) > 0 && ma.hc == 4 &&
                                    (ma.xn == ml || (ma.xn->view_src == ml && ma.xn->view_offs == 0)) &&
                                    ma.gate && ma.gate->op == GGML_OP_MUL_MAT && ggml_is_quantized(ma.gate->src[0]->type) &&
                                    ggml_cuda_mmb_supported_mm(*cuda_ctx, ma.gate->src[0], ma.gate->src[1], ma.gate)) {
                                continue;
                            }
                        }
                        ok = false;
                    }
                    if (ok && nread > 0 && ggml_cuda_marks_readers_local(cgraph, ml)) {
                        ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, ml);
                    }
                }
            }
            for (int i = 0; i < cgraph->n_nodes; ++i) {   // gated norm of a GDN output read only by MMB GEMMs (ssm_out): the
                ggml_cuda_norm_gated_match m;                 // chunked scan epilogue then stores only the BF16 copy
                if (ggml_cuda_norm_gated_match_at(cgraph, i, m) <= 0 || !m.dst || !m.x || m.silu) continue;   // PaoAI (JY): sigmoid only
                const ggml_tensor * xs = m.x->view_src;
                if (!xs || xs->op != GGML_OP_GATED_DELTA_NET) continue;
                const ggml_tensor * d = m.dst;
                if (ggml_nrows(d) < 512) continue;
                bool ok = true; int nread = 0;
                for (int n = i + 1; n < cgraph->n_nodes && ok; ++n) {
                    const ggml_tensor * t = cgraph->nodes[n];
                    if (!reads(t, d)) continue;
                    ++nread;
                    if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) continue;
                    if (t->op == GGML_OP_MUL_MAT && t->src[0]->type != GGML_TYPE_F32 &&
                        ggml_cuda_mmb_supported_mm(*cuda_ctx, t->src[0], t->src[1], t)) {
#ifdef GGML_PAO_NPU
                        // NPU-taken Q8_0 tensors read F32 activations directly (no BF16 copy), so keep F32 store on xn.
                        const int64_t nt_t = t->src[1]->ne[1] * t->src[1]->ne[2] * t->src[1]->ne[3];
                        if (t->src[0]->type == GGML_TYPE_Q8_0 && pao_npu_enabled() &&
                            (!pao_npu_unified_mode() || nt_t >= PAO_NPU_UNIFIED_MIN_T) &&
                            pao_npu_will_take_kind(t->src[0]->name)) {
                            ok = false;
                            break;
                        }
#endif
                        continue;
                    }
                    ok = false;
                }
                if (ok && nread > 0 && ggml_cuda_marks_readers_local(cgraph, d)) ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, d);
            }
            // PaoAI (Mini-spec JY, roadmap § 6l-E.19.23): a SwiGLU of two tensors or a silu gated norm whose every reader is an F1
            // matrix (or a view on the way to one) gets the 16-bit-only mark: its producer then writes F1's f16 copy alone
            if (ggml_cuda_rf4_in16() && cuda_ctx->rocmfp4_fused) {
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    const ggml_tensor * t0 = cgraph->nodes[i]; const ggml_tensor * d = nullptr;
                    ggml_cuda_norm_gated_match m;
                    if (t0->op == GGML_OP_GLU && ggml_get_glu_op(t0) == GGML_GLU_OP_SWIGLU && t0->src[1] && t0->type == GGML_TYPE_F32) d = t0;
                    else if (t0->op == GGML_OP_RMS_NORM && ggml_cuda_norm_gated_match_at(cgraph, i, m) > 0 && m.silu) d = m.dst;
                    if (!d || (d->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || !ggml_is_contiguous(d)) continue;
                    bool ok = true; int nread = 0;
                    for (int n = i + 1; n < cgraph->n_nodes && ok; ++n) {
                        const ggml_tensor * t = cgraph->nodes[n];
                        if (!reads(t, d)) continue;
                        ++nread;
                        if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) continue;
                        const ggml_tensor * x = t->src[1];
                        if (t->op == GGML_OP_MUL_MAT && x && t->src[0] != d && (x == d || (x->view_src == d && x->view_offs == 0)) &&
                            ggml_cuda_mmb_rf4_supported(*cuda_ctx, t->src[0], x, t)) continue;
                        ok = false;
                    }
                    if (ok && nread > 0 && ggml_cuda_marks_readers_local(cgraph, d)) ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, d);
                }
            }
            for (int i = 0; i < cgraph->n_nodes; ++i) {   // the HC gate GEMM feeding only the fused mix keeps its BF16 epilogue
                const ggml_tensor * t = cgraph->nodes[i];
                if (t->op != GGML_OP_MUL_MAT || t->src[0]->ne[0] != 320 || t->src[0]->ne[1] != 10240 || !ggml_cuda_mmb_supported_mm(*cuda_ctx, t->src[0], t->src[1], t)) continue;
                bool ok = true; int nread = 0;
                for (int n = i + 1; n < cgraph->n_nodes && ok; ++n) {
                    const ggml_tensor * u = cgraph->nodes[n];
                    if (!reads(u, t)) continue;
                    ++nread;
                    if (u->op == GGML_OP_UNARY && ggml_get_unary_op(u) == GGML_UNARY_OP_SIGMOID) { ggml_cuda_hc_mix_args ma; if (ggml_cuda_hc_mix_closed(cgraph, n, ma) > 0 && ma.gate == t) continue; }
                    ok = false;
                }
                if (ok && nread > 0 && ggml_cuda_marks_readers_local(cgraph, t)) ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, t);
            }
            if (ggml_cuda_mmb_down16()) {   // routed down GEMM read only by weighted reduction: IQ4_NL BF16; P3 K-quants FP16 (mode==1)
                const int p3m = ggml_cuda_pao_35b_moe_pp_v2_mode();
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    ggml_cuda_moe_weighted_reduction_match match;
                    if (!ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) continue;
                    const ggml_tensor * ex = match.experts;
                    int xi = -1;
                    for (int k = 0; k < i; ++k) { if (cgraph->nodes[k] == ex) { xi = k; break; } }
                    if (xi < 0 || ex->op != GGML_OP_MUL_MAT_ID || ex->type != GGML_TYPE_F32) continue;
                    if (!ggml_cuda_mmb_supported_mmid(*cuda_ctx, ex->src[0], ex->src[1], ex->src[2], const_cast<ggml_tensor *>(ex))) continue;
                    const ggml_type wt = ex->src[0]->type;
                    const bool is_k = (wt == GGML_TYPE_Q4_K || wt == GGML_TYPE_Q5_K || wt == GGML_TYPE_Q6_K);
                    const bool is_q8 = (ggml_cuda_pao_35b_p8b_moe_q6q8_on() && wt == GGML_TYPE_Q8_0);
                    if (!ggml_node_has_n_uses(cgraph, xi, 1)) continue;
                    if (ex->ne[0] % 8 != 0 || ggml_nrows(ex) < 512) continue;
                    if (!ggml_cuda_marks_readers_local(cgraph, ex)) continue;
                    if (p3m == 1 && is_k) {
                        ggml_cuda_mmb_mark_fp16_only(*cuda_ctx, ex);
                    } else if (wt == GGML_TYPE_IQ4_NL || (p3m == 1 && is_q8)) {
                        ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, ex);
                    }
                }
            }
            if (ggml_cuda_mmb_res16()) {   // 16-bit residual stream: producer and consumer on different buffers
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    ggml_cuda_hc_combine_norm_args ca;
                    if (ggml_cuda_match_hc_combine_norm(cgraph, i, ca, ws, false) <= 0) continue;
                    ggml_tensor * rr = const_cast<ggml_tensor *>(ca.residual->view_src ? ca.residual->view_src : ca.residual);
                    params->add_alloc_dep(params->user_data, rr, ca.out_res);
                    params->add_alloc_dep(params->user_data, rr, ca.out_xn);
                }
            }
        }
    }
    {   // BF16 shadow copies of eligible dense weights, and the fused gate/up GEMM: its inputs stay allocated through the
        // GLU output, and a GLU read only by a supported routed GEMM keeps the BF16 epilogue copy instead of the F32 output
        auto reads = [](const ggml_tensor * t, const ggml_tensor * x) { for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) if (t->src[s] == x || t->src[s]->view_src == x) return true; return false; };
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const ggml_tensor * t = cgraph->nodes[i];
            if (t->op == GGML_OP_MUL_MAT && (t->src[0]->type == GGML_TYPE_IQ4_NL || t->src[0]->type == GGML_TYPE_Q6_K || t->src[0]->type == GGML_TYPE_Q8_0 || t->src[0]->type == GGML_TYPE_F32) && ggml_cuda_mmb_supported_mm(*cuda_ctx, t->src[0], t->src[1], t)) ggml_cuda_mmb_shadow_prepare(*cuda_ctx, t->src[0]);
        }
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const ggml_tensor * glu = cgraph->nodes[i];
            if (glu->op != GGML_OP_GLU || !glu->src[0] || !glu->src[1] || glu->src[0]->op != GGML_OP_MUL_MAT_ID) continue;
            if (!ggml_cuda_mmb_supported_glu(*cuda_ctx, glu->src[0]->src[0], glu->src[1]->src[0], glu->src[0]->src[1], glu->src[0]->src[2], glu)) continue;
            for (const auto * input : {glu->src[0]->src[0], glu->src[1]->src[0], glu->src[0]->src[1], glu->src[0]->src[2], glu->src[0], glu->src[1]}) {
                auto * root = const_cast<ggml_tensor *>(input->view_src ? input->view_src : input);
                params->add_alloc_dep(params->user_data, root, const_cast<ggml_tensor *>(glu));
            }
            bool ok = true; int nread = 0;
            for (int n = i + 1; n < cgraph->n_nodes && ok; ++n) {
                const ggml_tensor * t = cgraph->nodes[n];
                if (!reads(t, glu)) continue;
                ++nread;
                if (t->op == GGML_OP_MUL_MAT_ID && t->src[1] == glu && ggml_cuda_mmb_supported_mmid(*cuda_ctx, t->src[0], t->src[1], t->src[2], t)) continue;
                ok = false;
            }
            if (ok && nread > 0 && ggml_cuda_marks_readers_local(cgraph, glu)) ggml_cuda_mmb_mark_bf16_only(*cuda_ctx, glu);
        }
    }

    static const bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    if (!disable_fusion) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            ggml_cuda_hc_combine_norm_args args;
            const int skip = ggml_cuda_match_hc_combine_norm(cgraph, i, args,
                    ggml_cuda_info().devices[cuda_ctx->device].warp_size, false);
            if (skip > 0) {
                const ggml_tensor * inputs[] = {args.block_out, args.inject};
                for (const auto * input : inputs) {
                    auto * root = const_cast<ggml_tensor *>(input->view_src ? input->view_src : input);
                    params->add_alloc_dep(params->user_data, root, args.out_xn);
                }
                // the combined stream must not share a buffer with the normalized output either: the alias check refuses
                // that overlap, and a refused combine whose streams are BF16-only has no fallback (last layer: out_res is
                // otherwise dead after its own norm, so the allocator would hand its buffer to out_xn)
                params->add_alloc_dep(params->user_data, args.out_res, args.out_xn);
                if (args.out_inject) {
                    const ggml_tensor * live[] = {args.block_out, args.inject, args.residual, args.out_res, args.out_xn};
                    for (const auto * t : live) {
                        auto * root = const_cast<ggml_tensor *>(t->view_src ? t->view_src : t);
                        params->add_alloc_dep(params->user_data, root, args.out_inject);
                    }
                }
                i += skip;
            }
        }
        // PaoAI Phase P4: keep w, x, c0 live through c1 so split-write GEMM has disjoint outputs
        if (ggml_cuda_pao_35b_p4_enabled() && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
            for (int i = 0; i + 4 < cgraph->n_nodes; ++i) {
                const ggml_tensor * mm = cgraph->nodes[i];
                if (mm->op != GGML_OP_MUL_MAT || mm->type != GGML_TYPE_F32) continue;
                const ggml_tensor * v0 = cgraph->nodes[i + 1];
                ggml_tensor       * c0 = cgraph->nodes[i + 2];
                const ggml_tensor * v1 = cgraph->nodes[i + 3];
                ggml_tensor       * c1 = cgraph->nodes[i + 4];
                if (v0->op == GGML_OP_VIEW && v0->view_src == mm && v0->view_offs == 0 &&
                        c0->op == GGML_OP_CONT && c0->src[0] == v0 && c0->type == GGML_TYPE_F32 &&
                        v1->op == GGML_OP_VIEW && v1->view_src == mm &&
                        c1->op == GGML_OP_CONT && c1->src[0] == v1 && c1->type == GGML_TYPE_F32) {
                    const int64_t n0 = v0->ne[0], n1 = v1->ne[0], M = mm->ne[0], T = ggml_nrows(mm);
                    if (T >= 512 && n0 > 0 && n1 > 0 && (n0 + n1) == M && (n0 % 128) == 0 &&
                            v1->view_offs == (size_t)n0 * sizeof(float) &&
                            ggml_cuda_mmb_supported_mm(*cuda_ctx, mm->src[0], mm->src[1], mm)) {
                        ggml_tensor * w_root = const_cast<ggml_tensor *>(mm->src[0]->view_src ? mm->src[0]->view_src : mm->src[0]);
                        ggml_tensor * x_root = const_cast<ggml_tensor *>(mm->src[1]->view_src ? mm->src[1]->view_src : mm->src[1]);
                        params->add_alloc_dep(params->user_data, w_root, c0);
                        params->add_alloc_dep(params->user_data, x_root, c0);
                        params->add_alloc_dep(params->user_data, w_root, c1);
                        params->add_alloc_dep(params->user_data, x_root, c1);
                        params->add_alloc_dep(params->user_data, c0, c1);
                        i += 4;
                    }
                }
            }
        }
        // PaoAI Phase P4: keep sgma inputs live through add so BF16-only sgma fusion is never refused
        if (ggml_cuda_pao_35b_p4_enabled() && ggml_cuda_moe_sgma_enabled() &&
                GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                if (cgraph->nodes[i]->op != GGML_OP_MUL) continue;
                ggml_cuda_moe_weighted_reduction_match mm;
                if (!ggml_cuda_match_moe_weighted_reduction(cgraph, i, mm)) continue;
                if (i + mm.node_count + 2 >= cgraph->n_nodes) continue;
                ggml_tensor * sig = cgraph->nodes[i + mm.node_count];
                ggml_tensor * mul = cgraph->nodes[i + mm.node_count + 1];
                ggml_tensor * add = cgraph->nodes[i + mm.node_count + 2];
                if (ggml_cuda_mmb_is_bf16_only(*cuda_ctx, add) &&
                        ggml_cuda_moe_sgma_tail(mm, sig, mul, add)) {
                    const ggml_tensor * inps[] = { mm.experts, mm.expert_scale, mm.weights, sig->src[0], mul->src[0] };
                    for (const ggml_tensor * inp : inps) {
                        if (!inp) continue;
                        ggml_tensor * r = const_cast<ggml_tensor *>(inp->view_src ? inp->view_src : inp);
                        params->add_alloc_dep(params->user_data, r, add);
                    }
                    i += mm.node_count + 2;
                }
            }
        }

        // fused block selection: every input and intermediate output stays allocated through the final output
        if (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                ggml_cuda_qsa_expand_args args;
                const int skip = ggml_cuda_match_qsa_expand(cgraph, i, args);
                if (skip) {
                    for (const auto * input : {args.blocks, args.scores, args.cells, args.tail,
                            (const ggml_tensor *) args.cast_blocks, (const ggml_tensor *) args.cast_cells, (const ggml_tensor *) args.expanded}) {
                        auto * root = const_cast<ggml_tensor *>(input->view_src ? input->view_src : input);
                        params->add_alloc_dep(params->user_data, root, args.output);
                    }
                    if ((ggml_cuda_pao_35b_p12_fuse_mask() & 8) != 0 && i + skip + 1 < cgraph->n_nodes) {
                        ggml_tensor * nxt = cgraph->nodes[i + skip + 1];
                        if ((nxt->op == GGML_OP_PAD && nxt->src[0] == args.output) ||
                                (nxt->op == GGML_OP_SET && nxt->src[1] == args.output && ((const int32_t *) nxt->op_params)[4] != 0)) {
                            for (const auto * input : {args.blocks, args.scores, args.cells, args.tail}) {
                                auto * root = const_cast<ggml_tensor *>(input->view_src ? input->view_src : input);
                                params->add_alloc_dep(params->user_data, root, nxt);
                            }
                        }
                    }
                    i += skip;
                }
            }
        }
        // fused indexer key pooling: the key cache view and the member rows stay allocated through the pooled output
        if (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                ggml_cuda_get_rows_mean4_match pool;
                if (ggml_cuda_match_get_rows_mean4(cgraph, i, pool)) {
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(pool.src->view_src ? pool.src->view_src : pool.src), pool.dst);
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(pool.ids->view_src ? pool.ids->view_src : pool.ids), pool.dst);
                    i += pool.node_count - 1;
                }
            }
        }

        if (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT) continue;
                ggml_cuda_idx_relu_sum_args args;
                const int count = ggml_cuda_match_idx_gemm(*cuda_ctx, cgraph, i, args);
                if (count > 0) {
                    const ggml_tensor * mm = cgraph->nodes[i];
                    for (const ggml_tensor * in : { (const ggml_tensor *) mm->src[0], (const ggml_tensor *) mm->src[1], args.vis_tails, args.vis_starts }) {
                        if (!in) { continue; }
                        auto * root = const_cast<ggml_tensor *>(in->view_src ? in->view_src : in);
                        params->add_alloc_dep(params->user_data, root, args.dst);
                    }
                    if ((ggml_cuda_pao_35b_p20_idx_mask() & 1) != 0) {
                        const int j_topk = ggml_cuda_pao_next_compute(cgraph, i + count);
                        if (j_topk < cgraph->n_nodes && cgraph->nodes[j_topk]->op == GGML_OP_TOP_K && cgraph->nodes[j_topk]->src[0] == args.dst) {
                            const int j_exp = ggml_cuda_pao_next_compute(cgraph, j_topk + 1);
                            ggml_cuda_qsa_expand_args exp_args;
                            const int exp_skip = (j_exp < cgraph->n_nodes && cgraph->nodes[j_exp]->op == GGML_OP_CONT)
                                ? ggml_cuda_match_qsa_expand(cgraph, j_exp, exp_args) : 0;
                            if (exp_skip > 0 && exp_args.blocks == cgraph->nodes[j_topk] && exp_args.scores == args.dst) {
                                ggml_tensor * anchor = exp_args.output;
                                const int exp_end = j_exp + exp_skip;
                                if ((ggml_cuda_pao_35b_p12_fuse_mask() & 8) != 0 && exp_end + 1 < cgraph->n_nodes) {
                                    ggml_tensor * nxt = cgraph->nodes[exp_end + 1];
                                    if ((nxt->op == GGML_OP_PAD && nxt->src[0] == exp_args.output) ||
                                            (nxt->op == GGML_OP_SET && nxt->src[1] == exp_args.output && ((const int32_t *) nxt->op_params)[4] != 0)) {
                                        anchor = nxt;
                                    }
                                }
                                for (const ggml_tensor * in : { (const ggml_tensor *) mm->src[0], (const ggml_tensor *) mm->src[1], args.vis_tails, args.vis_starts }) {
                                    if (!in) { continue; }
                                    auto * root = const_cast<ggml_tensor *>(in->view_src ? in->view_src : in);
                                    params->add_alloc_dep(params->user_data, root, anchor);
                                }
                            }
                        }
                    }
                }
            }
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                if (cgraph->nodes[i]->op != GGML_OP_UNARY) continue;
                ggml_cuda_idx_relu_sum_args args;
                if (ggml_cuda_match_idx_relu_sum(cgraph, i, args) > 0) {
                    for (const ggml_tensor * in : { args.score, args.vis_tails, args.vis_starts }) {
                        if (!in) { continue; }
                        auto * root = const_cast<ggml_tensor *>(in->view_src ? in->view_src : in);
                        params->add_alloc_dep(params->user_data, root, args.dst);
                    }
                }
            }
        }

        if (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                if (cgraph->nodes[i]->op != GGML_OP_RMS_NORM) continue;
                ggml_cuda_norm_gated_match match;
                if (ggml_cuda_norm_gated_match_at(cgraph, i, match) > 0 && match.pre >= 0) {
                    for (const auto * input : {match.x, match.w, match.z}) {
                        auto * root = const_cast<ggml_tensor *>(input->view_src ? input->view_src : input);
                        params->add_alloc_dep(params->user_data, root, match.dst);
                    }
                }
            }
        }

        // PaoAI Phase P13 (Bit 1 & Bit 2): alloc_deps for QSA gated epilogue & PLE gate+norm fusion
        if (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
            const int p13_m = ggml_cuda_pao_35b_p13_fuse_mask();
            if ((p13_m & 1) != 0) {
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    ggml_tensor * fa = cgraph->nodes[i];
                    if (fa->op != GGML_OP_FLASH_ATTN_EXT || !ggml_cuda_flash_attn_ext_qsa_prefill_v2_ready(fa)) continue;
                    const int jc = ggml_cuda_pao_next_compute(cgraph, i + 1);
                    if (jc + 2 < cgraph->n_nodes && cgraph->nodes[jc]->op == GGML_OP_CONT &&
                            cgraph->nodes[jc + 1]->op == GGML_OP_UNARY && cgraph->nodes[jc + 2]->op == GGML_OP_MUL) {
                        ggml_tensor * mul = cgraph->nodes[jc + 2];
                        const ggml_tensor * gate = cgraph->nodes[jc]->src[0];
                        const ggml_tensor * inps[6] = {fa->src[0], fa->src[1], fa->src[2], fa->src[3], fa->src[5], gate};
                        for (const ggml_tensor * inp_t : inps) {
                            if (!inp_t) continue;
                            auto * r = const_cast<ggml_tensor *>(inp_t->view_src ? inp_t->view_src : inp_t);
                            params->add_alloc_dep(params->user_data, r, mul);
                        }
                    }
                }
            }
            if ((p13_m & 2) != 0) {
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    ggml_cuda_ple_gate_norm_match pm;
                    if (ggml_cuda_ple_gate_norm_match_at(cgraph, i, pm)) {
                        for (const ggml_tensor * inp_t : {pm.key, pm.hidden, pm.value, pm.w_key, pm.w_qry, pm.w_conv}) {
                            auto * r = const_cast<ggml_tensor *>(inp_t->view_src ? inp_t->view_src : inp_t);
                            params->add_alloc_dep(params->user_data, r, pm.norm_out);
                            params->add_alloc_dep(params->user_data, r, pm.gate_out);
                            params->add_alloc_dep(params->user_data, r, pm.gated_out);
                        }
                        i = pm.end_idx;
                    }
                }
            }
        }

        // the direct convolution kernels read the history and x while writing the SiLU output
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i]->op != GGML_OP_CONCAT) {
                continue;
            }
            ggml_cuda_ple_conv_match pm;
            ggml_cuda_gdn_conv_match gm;
            const ggml_tensor * inputs[2] = { nullptr, nullptr };
            ggml_tensor * out = nullptr;
            if (ggml_cuda_ple_conv_match_at_concat(cgraph, i, pm)) {
                inputs[0] = pm.x; inputs[1] = pm.state; out = pm.out;
                if ((ggml_cuda_pao_35b_p13_fuse_mask() & 4) != 0 && pm.C == 8192) {
                    int j = pm.silu_idx + 1;
                    while (j < cgraph->n_nodes && (cgraph->nodes[j]->op == GGML_OP_VIEW || cgraph->nodes[j]->op == GGML_OP_RESHAPE || cgraph->nodes[j]->op == GGML_OP_CONT)) ++j;
                    if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_ADD) {
                        const ggml_tensor * a1 = cgraph->nodes[j];
                        int j2 = j + 1;
                        while (j2 < cgraph->n_nodes && (cgraph->nodes[j2]->op == GGML_OP_VIEW || cgraph->nodes[j2]->op == GGML_OP_RESHAPE)) ++j2;
                        if (j2 < cgraph->n_nodes && cgraph->nodes[j2]->op == GGML_OP_ADD) {
                            ggml_tensor * a2 = cgraph->nodes[j2];
                            const ggml_tensor * deps[7] = {pm.x, pm.state, pm.w, a1->src[0], a1->src[1], a2->src[0], a2->src[1]};
                            for (const ggml_tensor * dep : deps) {
                                if (!dep) continue;
                                auto * r = const_cast<ggml_tensor *>(dep->view_src ? dep->view_src : dep);
                                params->add_alloc_dep(params->user_data, r, a2);
                            }
                            for (const ggml_tensor * gs_cand : {a1->src[0], a1->src[1]}) {
                                if (gs_cand && gs_cand->op == GGML_OP_MUL) {
                                    for (int s = 0; s < 2; ++s) {
                                        const ggml_tensor * x0 = gs_cand->src[s];
                                        if (!x0) continue;
                                        const ggml_tensor * vr = (x0->op == GGML_OP_REPEAT && x0->src[0]) ? x0->src[0] : x0;
                                        auto * r = const_cast<ggml_tensor *>(vr->view_src ? vr->view_src : vr);
                                        params->add_alloc_dep(params->user_data, r, a2);
                                    }
                                }
                            }
                        }
                    }
                }
            } else if (ggml_cuda_gdn_conv_match_at_concat(cgraph, i, gm)) {
                inputs[0] = gm.x; inputs[1] = gm.state; out = gm.out;

                // The chunked GDN can elide the conv/SiLU and read x, history and taps at the GDN node instead.
                // Keeping them only through the SiLU allows the scheduler to reuse x (and corrupt q/k/v) before
                // gdn_chunk_prep_kernel reads it. Restrict the longer lifetime to the fused prefill pattern.
                if (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc) &&
                        getenv("GGML_CUDA_DISABLE_GDN_CONV") == nullptr &&
                        getenv("GGML_CUDA_DISABLE_GDN_QKNORM") == nullptr) {
                    int i_rms = -1;
                    for (int j = gm.conv_idx + 2; j < cgraph->n_nodes && j <= gm.conv_idx + 24; ++j) {
                        const ggml_tensor * t = cgraph->nodes[j];
                        if (t->op == GGML_OP_RMS_NORM && t->src[0] && t->src[0]->view_src == gm.out) {
                            i_rms = j;
                            break;
                        }
                    }
                    int ig = -1;
                    const ggml_tensor * q_raw = nullptr, * k_raw = nullptr;
                    float eps = 0.0f, mul = 1.0f;
                    if (i_rms >= 0 && ggml_cuda_gdn_qk_norm_match(cgraph, i_rms, ig, q_raw, k_raw, eps, mul) > 0 &&
                            ig >= 0 && cgraph->nodes[ig]->src[2] && cgraph->nodes[ig]->src[2]->view_src == gm.out) {
                        for (const ggml_tensor * input : {gm.x, gm.state, gm.w}) {
                            auto * root = const_cast<ggml_tensor *>(input->view_src ? input->view_src : input);
                            params->add_alloc_dep(params->user_data, root, cgraph->nodes[ig]);
                        }
                    }
                }
            }
            for (const ggml_tensor * input : inputs) {
                if (input) {
                    auto * root = const_cast<ggml_tensor *>(input->view_src ? input->view_src : input);
                    params->add_alloc_dep(params->user_data, root, out);
                }
            }
        }

        for (int i = 0; i < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i]->op != GGML_OP_MUL) {
                continue;
            }

            ggml_cuda_moe_weighted_reduction_match match;
            if (!ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
                continue;
            }

            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
            if (match.expert_scale != nullptr) {
                params->add_alloc_dep(
                    params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
            }
            i += match.node_count - 1;
        }
    }

#ifdef USE_CUDA_GRAPH
    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    // the marks for this split are complete here; the fingerprint must be recorded before the early returns below
    cuda_ctx->mmb_graph_sigs.push_back(ggml_cuda_graph_sig(cgraph));

    static bool enable_graph_optimization = [] {
        const char * env     = getenv("GGML_CUDA_GRAPH_OPT");
        return env != nullptr && atoi(env) == 1;
    }();

    if (!enable_graph_optimization) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph) {
        return;
    }

    ggml_cuda_set_device(cuda_ctx->device);

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (dev p" + std::to_string(info.devices[device].physical_device) +
                       "/v" + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__) && !defined(GGML_USE_HIP)
    // Check if this is a UMA (Unified Memory Architecture) system
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    // Check if UMA is explicitly enabled via environment variable
    bool uma_env = getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr;
    bool is_uma = prop.integrated > 0 || uma_env;

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__) && !defined(GGML_USE_HIP)

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    return prop.integrated
        ? GGML_BACKEND_DEVICE_TYPE_IGPU
        : GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    bool host_buffer = getenv("GGML_CUDA_NO_PINNED") == nullptr;
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ props->type != GGML_BACKEND_DEVICE_TYPE_IGPU,
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_SIGMOID:
                    if ((ggml_cuda_pao_p17_bug3_mask() & 1) != 0 &&
                        op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(op)) {
                        return true;
                    }
                    return ggml_is_contiguous(op->src[0]);
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    // TODO: should become:
                    //return ggml_is_contiguous_rows(op->src[0]);
                    return ggml_is_contiguous(op->src[0]);
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
            break;
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16) {
                    return false;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && b->type == GGML_TYPE_F32) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                if (a->type == GGML_TYPE_PAO_Q4T || a->type == GGML_TYPE_PAO_Q4T64) {   // PaoAI (Mini-spec FK; K64: 122 too): own product, plain products only
                    return op->op == GGML_OP_MUL_MAT && ggml_cuda_pao_fk_supported(ggml_cuda_info().devices[dev_ctx->device].cc, a, b, op);
                }
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_Q4_0_ROCMFP4:
                    case GGML_TYPE_Q4_0_ROCMFP4_FAST:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                        return true;
                    default:
                        return false;
                }
            } break;
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                    // PaoAI (Mini-spec RT, roadmap § 6l-E.19.2): the two ROCmFP4 types already have row kernels in
                    // getrows.cu and 32-value blocks, so they take the same guard. PaoAI engine (MIT).
                    case GGML_TYPE_Q4_0_ROCMFP4:
                    case GGML_TYPE_Q4_0_ROCMFP4_FAST:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
                    default:
                        return false;
                }
            } break;
        case GGML_OP_GET_ROWS_BACK:
            {
                return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
            } break;
        case GGML_OP_SET_ROWS:
            {
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL) &&
                               op->src[0]->type == GGML_TYPE_F32
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            } break;
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            } break;
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            } break;
        case GGML_OP_DUP:
                return true;
        case GGML_OP_ARGMAX:
        case GGML_OP_COUNT_EQUAL:
            {
                return true;
            } break;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16;
            } break;
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            } break;
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            } break;
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32;
            break;
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return ggml_is_contiguous(op->src[0]);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD1:
        case GGML_OP_SCALE:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_CLAMP:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 128 || d_state == 256) && d_head % 16 == 0)
                return (op->src[0]->ne[0] == 128 || op->src[0]->ne[0] == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0
            return op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_DIAG_MASK_INF:
            return true;
        case GGML_OP_SOFT_MAX:
            return true;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0])) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
            return (ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]));
        case GGML_OP_CONV_2D_DW:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return true;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_TOP_K:
#if defined(GGML_USE_HIP) || defined(GGML_CUDA_USE_CUB)
            return true;
#else
            return op->src[0]->ne[0] <= 1024;
#endif // defined(GGML_USE_HIP) || defined(GGML_CUDA_USE_CUB)
        case GGML_OP_ARGSORT:
#ifndef GGML_CUDA_USE_CUB
            return op->src[0]->ne[0] <= 1024;
#else
            return true;
#endif
        case GGML_OP_SUM_ROWS:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_MEAN:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_GROUP_NORM:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
            return true;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            return true;
        case GGML_OP_GATED_DELTA_NET:
            //TODO: enable once MUSA compiler is solved https://github.com/ggml-org/llama.cpp/pull/19504#issuecomment-4018634327
#ifdef GGML_USE_MUSA
            return false;
#else
            return true;
#endif // GGML_USE_MUSA
        case GGML_OP_GATED_DELTA_NET_RP: // PaoAI QS1
            return op->src[2]->ne[0] == 128 && op->src[2]->ne[3] == 1 && op->src[3]->ne[0] == 1 && // PaoAI QS1
                op->src[0]->type == GGML_TYPE_F32 && op->src[2]->type == GGML_TYPE_F32 && // PaoAI QS1
                op->src[3]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32; // PaoAI QS1
        case GGML_OP_GATED_DELTA_NET_CM: // PaoAI QS1
            return op->src[0]->ne[0] == 128 && op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32; // PaoAI QS1
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_POST:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->src[3]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_FLASH_ATTN_EXT:
            return ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
        case GGML_OP_FILL:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_DIAG:
        case GGML_OP_SOLVE_TRI:
            return true;
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev) || (integrated && ggml_backend_buft_is_cuda_host(buft));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    GGML_UNUSED(dev);
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_FA_QUANTS
        features.push_back({ "FA_QUANTS", GGML_CUDA_FA_QUANTS });
    #endif

    {
        const auto & info = ggml_cuda_info();
        for (int id = 0; id < info.device_count; ++id) {
            if (blackwell_mma_available(info.devices[id].cc)) {
                features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
                break;
            }
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

// opt this backend context in to the BF16 WMMA matmul path (mmb); call before the first graph
static void ggml_backend_cuda_set_mmb_enabled(ggml_backend_t backend, bool enable) {
    GGML_ASSERT(ggml_backend_is_cuda(backend));
    ((ggml_backend_cuda_context *) backend->context)->mmb_opt_in = enable;
}

// PaoAI (Mini-spec KW part 2, roadmap § 6l-R.29, W-A): wait for every job on one device (every stream of every context on it),
// then tell the race checker (ggml_backend_san_device_wait; nothing while it is off). Handed out by the registry under
// "paoai_device_sync"; llama calls it before a cache wipe only with PAOAI_KW_WIPE_WAIT=1 (src/paoai-kw-dump.h).
static void paoai_device_sync(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;
    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaDeviceSynchronize());
    ggml_backend_san_device_wait(dev);
}

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_cuda_set_mmb_enabled") == 0) {
        return (void *)ggml_backend_cuda_set_mmb_enabled;
    }
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    if (strcmp(name, "paoai_memset_defer") == 0) {     // PaoAI (Mini-spec SQ)
        return (void *)paoai_memset_defer;
    }
    if (strcmp(name, "paoai_device_sync") == 0) {      // PaoAI (Mini-spec KW part 2, W-A)
        return (void *)paoai_device_sync;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = getenv("GGML_OP_OFFLOAD_MIN_BATCH") ? atoi(getenv("GGML_OP_OFFLOAD_MIN_BATCH")) : 32;

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
