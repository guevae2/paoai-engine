// PaoAI R7-1 (roadmap Mini-spec 6l-R § 6l-R.13): copy / fill wrappers for the HIP build + the graph census.
//   GGML_HIP_GRAPH_KERNEL_COPIES=1  while the stream is capturing, device-to-device cudaMemcpyAsync / cudaMemcpy2DAsync and
//                                   cudaMemsetAsync run as the small kernels below (launched with <<<>>> on the same stream), so a
//                                   captured plan holds kernel steps only; outside capture: the HIP call, unchanged
//   GGML_HIP_GRAPH_CENSUS=1         count, per captured plan, the HIP node types and the ggml call sites (file:line) of every copy /
//                                   fill made while capturing; one stderr line per capture
// Both switches off: every wrapper is the HIP call with the same arguments (same calls, same order as before R7-1).
#if defined(GGML_USE_HIP)
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <utility>

static bool ggml_hip_r71_switch(const char * name) {
    const char * v = getenv(name);
    return v != nullptr && atoi(v) != 0;
}
static const bool ggml_hip_kernel_copies_on = ggml_hip_r71_switch("GGML_HIP_GRAPH_KERNEL_COPIES");
static const bool ggml_hip_census_on        = ggml_hip_r71_switch("GGML_HIP_GRAPH_CENSUS");

// ---------------------------------------------------------------- kernels (grid-stride, one element per thread per step)
template <typename T>
static __global__ void ggml_hip_r71_copy_1d(const T * __restrict__ src, T * __restrict__ dst, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        dst[i] = src[i];
    }
}
template <typename T>
static __global__ void ggml_hip_r71_copy_2d(const char * __restrict__ src, size_t spitch, char * __restrict__ dst, size_t dpitch,
                                            size_t width_elems, size_t height) {
    for (size_t row = blockIdx.y; row < height; row += gridDim.y) {
        const T * s = (const T *) (src + row * spitch);
        T *       d = (T *) (dst + row * dpitch);
        for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < width_elems; i += (size_t) gridDim.x * blockDim.x) {
            d[i] = s[i];
        }
    }
}
template <typename T>
static __global__ void ggml_hip_r71_fill_1d(T * __restrict__ dst, T value, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        dst[i] = value;
    }
}

static constexpr int R71_BLOCK = 256;
static unsigned int r71_blocks(size_t n) {
    const size_t b = (n + R71_BLOCK - 1) / R71_BLOCK;
    return (unsigned int) (b < 1 ? 1 : (b > 4096 ? 4096 : b));
}
static size_t r71_align(uintptr_t x) {               // largest of 16 / 8 / 4 / 1 that divides x
    return (x % 16 == 0) ? 16 : (x % 8 == 0) ? 8 : (x % 4 == 0) ? 4 : 1;
}

// ---------------------------------------------------------------- census state (one capture at a time per process)
static std::mutex                                     r71_mutex;
static std::map<std::pair<std::string, int>, int>     r71_sites;      // (file basename, line) -> count while capturing
static int                                            r71_kernel_copies = 0;

static bool r71_capturing(hipStream_t st) {
    hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(st, &cs) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return cs == hipStreamCaptureStatusActive;
}
static void r71_note(const char * file, int line, bool as_kernel) {
    const char * b = strrchr(file, '/');
    std::lock_guard<std::mutex> lock(r71_mutex);
    r71_sites[{std::string(b ? b + 1 : file), line}]++;
    if (as_kernel) {
        r71_kernel_copies++;
    }
}

hipError_t ggml_hip_memcpy_async(void * dst, const void * src, size_t n, hipMemcpyKind kind, hipStream_t st,
                                              const char * file, int line) {
    if (!ggml_hip_kernel_copies_on && !ggml_hip_census_on) {
        return hipMemcpyAsync(dst, src, n, kind, st);
    }
    const bool cap = r71_capturing(st);
    const bool as_kernel = cap && ggml_hip_kernel_copies_on && kind == hipMemcpyDeviceToDevice;
    if (cap && ggml_hip_census_on) {
        r71_note(file, line, as_kernel);
    }
    if (!as_kernel) {
        return hipMemcpyAsync(dst, src, n, kind, st);
    }
    if (n == 0) {
        return hipSuccess;
    }
    const size_t a = r71_align((uintptr_t) dst | (uintptr_t) src | (uintptr_t) n);
    const size_t e = n / a;
    switch (a) {
        case 16: ggml_hip_r71_copy_1d<uint4><<<r71_blocks(e), R71_BLOCK, 0, st>>>((const uint4 *) src, (uint4 *) dst, e); break;
        case 8:  ggml_hip_r71_copy_1d<uint2><<<r71_blocks(e), R71_BLOCK, 0, st>>>((const uint2 *) src, (uint2 *) dst, e); break;
        case 4:  ggml_hip_r71_copy_1d<uint32_t><<<r71_blocks(e), R71_BLOCK, 0, st>>>((const uint32_t *) src, (uint32_t *) dst, e); break;
        default: ggml_hip_r71_copy_1d<uint8_t><<<r71_blocks(e), R71_BLOCK, 0, st>>>((const uint8_t *) src, (uint8_t *) dst, e); break;
    }
    return hipGetLastError();
}

hipError_t ggml_hip_memcpy2d_async(void * dst, size_t dpitch, const void * src, size_t spitch, size_t width, size_t height,
                                                hipMemcpyKind kind, hipStream_t st, const char * file, int line) {
    if (!ggml_hip_kernel_copies_on && !ggml_hip_census_on) {
        return hipMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, st);
    }
    const bool cap = r71_capturing(st);
    const bool as_kernel = cap && ggml_hip_kernel_copies_on && kind == hipMemcpyDeviceToDevice;
    if (cap && ggml_hip_census_on) {
        r71_note(file, line, as_kernel);
    }
    if (!as_kernel) {
        return hipMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, st);
    }
    if (width == 0 || height == 0) {
        return hipSuccess;
    }
    const size_t a = r71_align((uintptr_t) dst | (uintptr_t) src | (uintptr_t) width | (uintptr_t) spitch | (uintptr_t) dpitch);
    const size_t w = width / a;
    const dim3 grid(r71_blocks(w), (unsigned int) (height < 65535 ? height : 65535));
    switch (a) {
        case 16: ggml_hip_r71_copy_2d<uint4><<<grid, R71_BLOCK, 0, st>>>((const char *) src, spitch, (char *) dst, dpitch, w, height); break;
        case 8:  ggml_hip_r71_copy_2d<uint2><<<grid, R71_BLOCK, 0, st>>>((const char *) src, spitch, (char *) dst, dpitch, w, height); break;
        case 4:  ggml_hip_r71_copy_2d<uint32_t><<<grid, R71_BLOCK, 0, st>>>((const char *) src, spitch, (char *) dst, dpitch, w, height); break;
        default: ggml_hip_r71_copy_2d<uint8_t><<<grid, R71_BLOCK, 0, st>>>((const char *) src, spitch, (char *) dst, dpitch, w, height); break;
    }
    return hipGetLastError();
}

hipError_t ggml_hip_memset_async(void * dst, int value, size_t n, hipStream_t st, const char * file, int line) {
    if (!ggml_hip_kernel_copies_on && !ggml_hip_census_on) {
        return hipMemsetAsync(dst, value, n, st);
    }
    const bool cap = r71_capturing(st);
    const bool as_kernel = cap && ggml_hip_kernel_copies_on;
    if (cap && ggml_hip_census_on) {
        r71_note(file, line, as_kernel);
    }
    if (!as_kernel) {
        return hipMemsetAsync(dst, value, n, st);
    }
    if (n == 0) {
        return hipSuccess;
    }
    const uint8_t v = (uint8_t) value;
    if (((uintptr_t) dst | (uintptr_t) n) % 4 == 0) {
        const uint32_t v4 = 0x01010101u * v;
        ggml_hip_r71_fill_1d<uint32_t><<<r71_blocks(n / 4), R71_BLOCK, 0, st>>>((uint32_t *) dst, v4, n / 4);
    } else {
        ggml_hip_r71_fill_1d<uint8_t><<<r71_blocks(n), R71_BLOCK, 0, st>>>((uint8_t *) dst, v, n);
    }
    return hipGetLastError();
}

bool ggml_hip_census_enabled(void) {
    return ggml_hip_census_on;
}

void ggml_hip_census_begin(void) {
    std::lock_guard<std::mutex> lock(r71_mutex);
    r71_sites.clear();
    r71_kernel_copies = 0;
}

void ggml_hip_census_end(hipGraph_t graph) {
    size_t num = 0;
    if (hipGraphGetNodes(graph, nullptr, &num) != hipSuccess) {
        (void) hipGetLastError();
        fprintf(stderr, "ggml_hip_graph_census: error=hipGraphGetNodes\n");
        return;
    }
    hipGraphNode_t * nodes = (hipGraphNode_t *) malloc(sizeof(hipGraphNode_t) * (num ? num : 1));
    size_t got = num;
    int n_kernel = 0, n_memcpy = 0, n_memset = 0, n_other = 0;
    if (nodes != nullptr && hipGraphGetNodes(graph, nodes, &got) == hipSuccess) {
        for (size_t i = 0; i < got; ++i) {
            hipGraphNodeType t;
            if (hipGraphNodeGetType(nodes[i], &t) != hipSuccess) { (void) hipGetLastError(); n_other++; continue; }
            if (t == hipGraphNodeTypeKernel) n_kernel++;
            else if (t == hipGraphNodeTypeMemcpy) n_memcpy++;
            else if (t == hipGraphNodeTypeMemset) n_memset++;
            else n_other++;
        }
    }
    free(nodes);
    std::string sites;
    int kc;
    {
        std::lock_guard<std::mutex> lock(r71_mutex);
        for (const auto & [k, c] : r71_sites) {
            sites += (sites.empty() ? "" : ",") + k.first + ":" + std::to_string(k.second) + "x" + std::to_string(c);
        }
        kc = r71_kernel_copies;
    }
    fprintf(stderr, "ggml_hip_graph_census: nodes=%zu kernel=%d memcpy=%d memset=%d other=%d kernel_copies=%d sites=%s\n",
            got, n_kernel, n_memcpy, n_memset, n_other, kc, sites.empty() ? "-" : sites.c_str());
    fflush(stderr);
}
#endif // defined(GGML_USE_HIP)
