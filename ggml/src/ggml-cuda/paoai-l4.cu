// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// PaoAI (Mini-spec L4, roadmap § 6l-R.25): the GPU side of L4 — the switches (read once at load; all unset = nothing here runs), the
// evaluation hooks, the 8-bit buffer L4-Q keeps for one evaluation, the merged copy kernel of L4-C, the byte checks of
// PAOAI_L4_VERIFY=1 (they only read and compare; the first mismatch aborts after the graph compute that found it) and the two log
// lines: paoai_l4_mode: at start, paoai_l4: at exit. The decisions live in paoai-l4-logic.h (CPU-tested).
#include "common.cuh"
#include "quantize.cuh"
#include "mmvf.cuh"
#include "mmq.cuh"

#include <atomic>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

// the device structs and the kernels sit at file scope (static), not in the anonymous namespace below: the GPU job record names a
// kernel by its demangled symbol, and "(anonymous namespace)::" in front would hide the name
// the byte checks' result on the device: any mismatch, how many bytes, the first failing check's index (names the node)
struct paoai_l4_dev {
    int          flag;
    unsigned int mismatches;
    int          first;
};

struct paoai_l4_copy_args {
    const char * src[PAOAI_L4_MAX_RUN];
    char *       dst[PAOAI_L4_MAX_RUN];
    int64_t      ne0, ne1, ne2;
    int64_t      nb0, nb1, nb2, nb3;
    int64_t      n;
};

// window blockIdx.y: value e of the source view (its shape and strides) → value e of the contiguous destination; the index arithmetic
// and the assignment of cpy_scalar<cpy_1_scalar<float, float>> (cpy.cu), so the same bytes land
static __global__ void paoai_l4_copy_windows(const paoai_l4_copy_args a) {
    const int64_t e = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (e >= a.n) {
        return;
    }
    const int64_t i3 = e / (a.ne0 * a.ne1 * a.ne2);
    const int64_t i2 = (e - i3 * a.ne0 * a.ne1 * a.ne2) / (a.ne0 * a.ne1);
    const int64_t i1 = (e - i3 * a.ne0 * a.ne1 * a.ne2 - i2 * a.ne0 * a.ne1) / a.ne0;
    const int64_t i0 = e - i3 * a.ne0 * a.ne1 * a.ne2 - i2 * a.ne0 * a.ne1 - i1 * a.ne0;
    const char * x = a.src[blockIdx.y] + i0 * a.nb0 + i1 * a.nb1 + i2 * a.nb2 + i3 * a.nb3;
    *(float *) (a.dst[blockIdx.y] + e * (int64_t) sizeof(float)) = *(const float *) x;
}

static __device__ void paoai_l4_report(paoai_l4_dev * d, unsigned int bad, int idx) {
    if (bad != 0) {
        atomicAdd(&d->mismatches, bad);
        atomicOr(&d->flag, 1);
        atomicMin(&d->first, idx);
    }
}

// a skip: the kept 8-bit bytes against a fresh quantize of the same input
static __global__ void paoai_l4_cmp_bytes(const uint8_t * a, const uint8_t * b, int64_t n, paoai_l4_dev * d, int idx) {
    unsigned int bad = 0;
    for (int64_t i = (int64_t) blockDim.x * blockIdx.x + threadIdx.x; i < n; i += (int64_t) blockDim.x * gridDim.x) {
        bad += a[i] != b[i];
    }
    paoai_l4_report(d, bad, idx);
}

// a merged run: every destination value against its source value, byte by byte
static __global__ void paoai_l4_cmp_windows(const paoai_l4_copy_args a, paoai_l4_dev * d, int idx) {
    const int64_t e = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (e >= a.n) {
        return;
    }
    const int64_t i3 = e / (a.ne0 * a.ne1 * a.ne2);
    const int64_t i2 = (e - i3 * a.ne0 * a.ne1 * a.ne2) / (a.ne0 * a.ne1);
    const int64_t i1 = (e - i3 * a.ne0 * a.ne1 * a.ne2 - i2 * a.ne0 * a.ne1) / a.ne0;
    const int64_t i0 = e - i3 * a.ne0 * a.ne1 * a.ne2 - i2 * a.ne0 * a.ne1 - i1 * a.ne0;
    const uint32_t x = *(const uint32_t *) (a.src[blockIdx.y] + i0 * a.nb0 + i1 * a.nb1 + i2 * a.nb2 + i3 * a.nb3);
    const uint32_t y = *(const uint32_t *) (a.dst[blockIdx.y] + e * (int64_t) sizeof(float));
    const uint32_t z = x ^ y;
    paoai_l4_report(d, ((z & 0xffu) != 0) + ((z & 0xff00u) != 0) + ((z & 0xff0000u) != 0) + ((z & 0xff000000u) != 0), idx);
}

namespace {

bool paoai_l4_switch(const char * name) {
    const char * v = getenv(name);
    return v != nullptr && strcmp(v, "1") == 0;
}

const bool paoai_l4_q_sw      = paoai_l4_switch("PAOAI_L4_Q");
const bool paoai_l4_c_sw      = paoai_l4_switch("PAOAI_L4_C");
const bool paoai_l4_verify_sw = paoai_l4_switch("PAOAI_L4_VERIFY");
const bool paoai_l4_streams   = [] {   // more than one stream: the engine's multi-stream path (GGML_CUDA_GRAPH_OPT=1)
    const char * e = getenv("GGML_CUDA_GRAPH_OPT");
    return e != nullptr && atoi(e) == 1;
}();

bool paoai_l4_legacy_pool(int device) {
#if defined(GGML_USE_VMM)
    return !ggml_cuda_info().devices[device].vmm;
#else
    GGML_UNUSED(device);
    return true;
#endif // defined(GGML_USE_VMM)
}

struct paoai_l4_totals {
    std::atomic<bool>    on{false};             // the start line was printed
    std::atomic<int>     q{0}, c{0}, verify{0}; // as the start line said
    std::atomic<int64_t> evals{0}, q_taken{0}, c_runs{0}, c_copies{0}, checks{0}, mismatches{0}, ns{0};
    std::atomic<int64_t> pre_left{0};          // node walks that started with s_precomputed entries left over (L4-Q off in them)

    ~paoai_l4_totals() {
        if (!on.load()) {
            return;
        }
        fprintf(stderr, "paoai_l4: q=%d c=%d verify=%d evals=%lld q_taken=%lld c_runs=%lld c_copies=%lld checks=%lld mismatches=%lld "
                "us=%lld pre_left=%lld\n", q.load(), c.load(), verify.load(), (long long) evals.load(), (long long) q_taken.load(),
                (long long) c_runs.load(), (long long) c_copies.load(), (long long) checks.load(), (long long) mismatches.load(),
                (long long) (ns.load() / 1000), (long long) pre_left.load());
        fflush(stderr);
    }

    void add(const paoai_l4_counts & n) {
        q_taken += n.q_taken;
        c_runs += n.c_runs;
        c_copies += n.c_copies;
        checks += n.checks;
    }
};
paoai_l4_totals paoai_l4_tot;

paoai_l4_dev * paoai_l4_dev_state[GGML_CUDA_MAX_DEVICES] = {};
std::mutex                                  paoai_l4_names_mu;
std::vector<std::pair<char, std::string>>   paoai_l4_names;     // check index → (kind q|c, node name)
constexpr size_t                            PAOAI_L4_NAMES_MAX = 1u << 22;

int paoai_l4_name(char kind, const ggml_tensor * t) {
    std::lock_guard<std::mutex> lock(paoai_l4_names_mu);
    if (paoai_l4_names.size() >= PAOAI_L4_NAMES_MAX) {
        return INT_MAX - 1;
    }
    paoai_l4_names.emplace_back(kind, t->name);
    return (int) paoai_l4_names.size() - 1;
}

int64_t paoai_l4_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool paoai_l4_in_own_buffer(const ggml_tensor * t) {
    paoai_l4_key k;
    if (t->buffer == nullptr || !paoai_l4_key_of(t, k)) {
        return false;
    }
    const uintptr_t base = (uintptr_t) ggml_backend_buffer_get_base(t->buffer);
    return k.addr >= base && paoai_l4_key_end(k) <= base + ggml_backend_buffer_get_size(t->buffer);
}

} // namespace

const char * paoai_l4_q_take(ggml_backend_cuda_context & ctx, ggml_type type_src0, const ggml_tensor * src1, const ggml_tensor * dst,
        int64_t ne10_padded) {
    paoai_l4_state & s = ctx.l4;
    if (!s.q_on) {
        return nullptr;                            // off, or outside a graph evaluation: the quantize as it was
    }
    const int64_t t0 = paoai_l4_now_ns();
    paoai_l4_key k;
    int sl = 0;
    const paoai_l4_q_act act = paoai_l4_q_decide(s, src1, dst, paoai_l4_in_own_buffer(src1), ne10_padded, k, sl);
    if (act == PAOAI_L4_Q_TODAY) {
        s.ns += paoai_l4_now_ns() - t0;
        return nullptr;
    }
    const size_t bytes = (size_t) k.nrows * (size_t) (ne10_padded / QK8_1) * sizeof(block_q8_1);
    cudaStream_t stream = ctx.stream();
    paoai_l4_slot & slot = s.slots[sl];
    if (act == PAOAI_L4_Q_SKIP && slot.buf != nullptr && slot.buf_size >= bytes) {
        s.n.q_taken++;
        if (paoai_l4_verify_sw) {
            s.n.checks++;
            const int idx = paoai_l4_name('q', dst);
            s.ns += paoai_l4_now_ns() - t0;
            ggml_cuda_pool_alloc<char> fresh(ctx.pool(), bytes);
            quantize_row_q8_1_cuda((const float *) src1->data, nullptr, fresh.get(), type_src0, src1->ne[0], src1->nb[1] / sizeof(float),
                src1->nb[2] / sizeof(float), src1->nb[3] / sizeof(float), ne10_padded, src1->ne[1], src1->ne[2], src1->ne[3], stream);
            const int64_t nblk = std::min<int64_t>(((int64_t) bytes + 255) / 256, 1024);
            paoai_l4_cmp_bytes<<<(unsigned int) nblk, 256, 0, stream>>>((const uint8_t *) fresh.get(), (const uint8_t *) slot.buf,
                (int64_t) bytes, paoai_l4_dev_state[ctx.device], idx);
            CUDA_CHECK(cudaGetLastError());
        } else {
            s.ns += paoai_l4_now_ns() - t0;
        }
        return (const char *) slot.buf;
    }
    if (slot.buf_size < bytes) {                   // a larger buffer from the pool; the smaller one handed back
        if (slot.buf != nullptr) {
            ctx.pool().free(slot.buf, slot.buf_size);
        }
        slot.buf = ctx.pool().alloc(bytes, &slot.buf_size);
    }
    paoai_l4_q_remember(s, sl, k, ne10_padded, 0);
    s.ns += paoai_l4_now_ns() - t0;
    quantize_row_q8_1_cuda((const float *) src1->data, nullptr, slot.buf, type_src0, src1->ne[0], src1->nb[1] / sizeof(float),
        src1->nb[2] / sizeof(float), src1->nb[3] / sizeof(float), ne10_padded, src1->ne[1], src1->ne[2], src1->ne[3], stream);
    return (const char *) slot.buf;
}

void * paoai_l4_q_offer(ggml_backend_cuda_context & ctx, const ggml_tensor * dst,
        int64_t row_len, int64_t nrows, int64_t ne10_padded, int born_after) {
    paoai_l4_state & s = ctx.l4;
    if (!s.q_on || s.cgraph == nullptr || dst == nullptr || dst->data == nullptr || dst->buffer == nullptr) {
        return nullptr;
    }
    if (dst->type != GGML_TYPE_F32 || row_len <= 0 || nrows <= 0 || (ne10_padded % QK8_1) != 0) {
        return nullptr;
    }
    const int64_t row_step = row_len * (int64_t) sizeof(float);
    paoai_l4_key k;
    k.addr     = (uintptr_t) dst->data;
    k.row_len  = row_len;
    k.nrows    = nrows;
    k.row_step = row_step;
    const uintptr_t base = (uintptr_t) ggml_backend_buffer_get_base(dst->buffer);
    const uintptr_t end  = paoai_l4_key_end(k);
    if (k.addr < base || end > base + ggml_backend_buffer_get_size(dst->buffer)) {
        return nullptr;
    }
    const int64_t t0 = paoai_l4_now_ns();
    paoai_l4_walk(s, s.job);
    for (int sl = 0; sl < s.n_slots; ++sl) {
        if (s.slots[sl].valid && s.slots[sl].lo < end && k.addr < s.slots[sl].hi) {
            s.slots[sl].valid = false;
        }
        if (s.mmq_slots[sl].valid && s.mmq_slots[sl].lo < end && k.addr < s.mmq_slots[sl].hi) {
            s.mmq_slots[sl].valid = false;
        }
    }
    const int sl = paoai_l4_pick_victim(s);
    const size_t bytes = (size_t) nrows * (size_t) (ne10_padded / QK8_1) * sizeof(block_q8_1);
    paoai_l4_slot & slot = s.slots[sl];
    if (slot.buf_size < bytes) {
        if (slot.buf != nullptr) {
            ctx.pool().free(slot.buf, slot.buf_size);
        }
        slot.buf = ctx.pool().alloc(bytes, &slot.buf_size);
    }
    paoai_l4_q_remember(s, sl, k, ne10_padded, born_after);
    s.ns += paoai_l4_now_ns() - t0;
    return slot.buf;
}

int ggml_cuda_pao_p17_bug3_mask() {
    static const int m = []() {
        const char * e = std::getenv("PAOAI_35B_P17_BUG3");
        return (e && e[0]) ? std::atoi(e) : 7;
    }();
    return m;
}

const char * paoai_l4_mmq_take(ggml_backend_cuda_context & ctx, ggml_type type_src0, int ds_layout,
        const ggml_tensor * src1, const ggml_tensor * dst, int64_t ne10_padded, size_t extra_pad_bytes) {
    paoai_l4_state & s = ctx.l4;
    if (!s.q_on || (ne10_padded % QK8_1_MMQ) != 0) {
        return nullptr;
    }
    const int64_t t0 = paoai_l4_now_ns();
    paoai_l4_key k;
    int sl = 0;
    const paoai_l4_q_act act = paoai_l4_mmq_decide(s, src1, dst, paoai_l4_in_own_buffer(src1), ne10_padded, ds_layout, k, sl);
    if (act == PAOAI_L4_Q_TODAY) {
        s.ns += paoai_l4_now_ns() - t0;
        return nullptr;
    }
    const size_t data_bytes  = (size_t) k.nrows * (size_t) (ne10_padded / QK8_1_MMQ) * sizeof(block_q8_1_mmq);
    const size_t pad_bytes   = std::max<size_t>(extra_pad_bytes, 128u * sizeof(block_q8_1_mmq));
    const size_t alloc_bytes = data_bytes + pad_bytes;
    cudaStream_t stream = ctx.stream();
    paoai_l4_slot & slot = s.mmq_slots[sl];
    if (act == PAOAI_L4_Q_SKIP && slot.buf != nullptr && slot.buf_size >= alloc_bytes) {
        s.n.q_taken++;
        if (paoai_l4_verify_sw) {
            s.n.checks++;
            const int idx = paoai_l4_name('m', dst);
            s.ns += paoai_l4_now_ns() - t0;
            ggml_cuda_pool_alloc<char> fresh(ctx.pool(), alloc_bytes);
            quantize_mmq_q8_1_cuda((const float *) src1->data, nullptr, fresh.get(), type_src0,
                src1->ne[0], src1->nb[1] / sizeof(float), src1->nb[2] / sizeof(float), src1->nb[3] / sizeof(float),
                ne10_padded, src1->ne[1], src1->ne[2], src1->ne[3], stream);
            const int64_t nblk = std::min<int64_t>(((int64_t) data_bytes + 255) / 256, 1024);
            paoai_l4_cmp_bytes<<<(unsigned int) nblk, 256, 0, stream>>>((const uint8_t *) fresh.get(), (const uint8_t *) slot.buf,
                (int64_t) data_bytes, paoai_l4_dev_state[ctx.device], idx);
            CUDA_CHECK(cudaGetLastError());
        } else {
            s.ns += paoai_l4_now_ns() - t0;
        }
        return (const char *) slot.buf;
    }
    if (slot.buf_size < alloc_bytes) {
        if (slot.buf != nullptr) {
            ctx.pool().free(slot.buf, slot.buf_size);
        }
        slot.buf = ctx.pool().alloc(alloc_bytes, &slot.buf_size);
    }
    paoai_l4_mmq_remember(s, sl, k, ne10_padded, ds_layout, 0);
    s.ns += paoai_l4_now_ns() - t0;
    quantize_mmq_q8_1_cuda((const float *) src1->data, nullptr, slot.buf, type_src0,
        src1->ne[0], src1->nb[1] / sizeof(float), src1->nb[2] / sizeof(float), src1->nb[3] / sizeof(float),
        ne10_padded, src1->ne[1], src1->ne[2], src1->ne[3], stream);
    return (const char *) slot.buf;
}

void * paoai_l4_mmq_offer(ggml_backend_cuda_context & ctx, const ggml_tensor * dst,
        int64_t row_len, int64_t nrows, int64_t ne10_padded, int ds_layout, int born_after) {
    paoai_l4_state & s = ctx.l4;
    if (!s.q_on || s.cgraph == nullptr || dst == nullptr || dst->data == nullptr || dst->buffer == nullptr) {
        return nullptr;
    }
    if (dst->type != GGML_TYPE_F32 || row_len <= 0 || nrows <= 0 || (ne10_padded % QK8_1_MMQ) != 0) {
        return nullptr;
    }
    const int64_t row_step = row_len * (int64_t) sizeof(float);
    paoai_l4_key k;
    k.addr     = (uintptr_t) dst->data;
    k.row_len  = row_len;
    k.nrows    = nrows;
    k.row_step = row_step;
    const uintptr_t base = (uintptr_t) ggml_backend_buffer_get_base(dst->buffer);
    const uintptr_t end  = paoai_l4_key_end(k);
    if (k.addr < base || end > base + ggml_backend_buffer_get_size(dst->buffer)) {
        return nullptr;
    }
    const int64_t t0 = paoai_l4_now_ns();
    paoai_l4_walk(s, s.job);
    for (int sl = 0; sl < s.n_slots; ++sl) {
        if (s.mmq_slots[sl].valid && s.mmq_slots[sl].lo < end && k.addr < s.mmq_slots[sl].hi) {
            s.mmq_slots[sl].valid = false;
        }
    }
    const int sl = paoai_l4_mmq_pick_victim(s);
    const size_t data_bytes  = (size_t) nrows * (size_t) (ne10_padded / QK8_1_MMQ) * sizeof(block_q8_1_mmq);
    const size_t alloc_bytes = data_bytes + 128u * sizeof(block_q8_1_mmq);
    paoai_l4_slot & slot = s.mmq_slots[sl];
    if (slot.buf_size < alloc_bytes) {
        if (slot.buf != nullptr) {
            ctx.pool().free(slot.buf, slot.buf_size);
        }
        slot.buf = ctx.pool().alloc(alloc_bytes, &slot.buf_size);
    }
    paoai_l4_mmq_remember(s, sl, k, ne10_padded, ds_layout, born_after);
    s.ns += paoai_l4_now_ns() - t0;
    return slot.buf;
}

bool paoai_l4_routed_get(ggml_backend_cuda_context & ctx, const ggml_tensor * ids, const ggml_tensor * dst,
        int n_experts, int n_tokens, int n_expert_used, int si1, int J, int max_descriptors,
        bool & hit_out, int32_t *& ids_src1_inv_out, int32_t *& ids_dst_out,
        int32_t *& expert_bounds_out, uint32_t *& descriptors_out) {
    hit_out = false;
    paoai_l4_state & s = ctx.l4;
    if (!s.q_on || s.cgraph == nullptr || ids == nullptr || ids->data == nullptr || ids->buffer == nullptr || dst == nullptr) {
        return false;
    }
    const uintptr_t addr = (uintptr_t) ids->data;
    const uintptr_t end  = addr + ggml_nbytes(ids);
    const uintptr_t base = (uintptr_t) ggml_backend_buffer_get_base(ids->buffer);
    if (addr < base || end > base + ggml_backend_buffer_get_size(ids->buffer)) {
        return false;
    }
    paoai_l4_walk(s, s.job);
    if (s.pre != nullptr && s.routed.valid) {
        for (const auto & e : *s.pre) {
            if (paoai_l4_writes_into(e.first, s.routed.lo, s.routed.hi)) {
                s.routed.valid = false;
                break;
            }
        }
    }
    int m = -1;
    for (int j = s.job; j < s.cgraph->n_nodes && j < s.job + PAOAI_L4_LOOKAHEAD; ++j) {
        if (s.cgraph->nodes[j] == dst) {
            m = j;
            break;
        }
    }
    if (m < 0) {
        return false;
    }
    if (s.routed.valid) {
        for (int j = s.job; j < m; ++j) {
            const ggml_tensor * t = s.cgraph->nodes[j];
            if ((t->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && j >= s.routed.born_after &&
                paoai_l4_writes_into(t, s.routed.lo, s.routed.hi)) {
                s.routed.valid = false;
                break;
            }
        }
    }
    paoai_l4_routed_slot & r = s.routed;
    if (r.valid && r.ids_addr == addr && r.n_experts == n_experts && r.n_tokens == n_tokens &&
        r.n_expert_used == n_expert_used && r.si1 == si1 && r.J == J && r.max_descriptors == max_descriptors &&
        r.buf != nullptr) {
        hit_out           = true;
        ids_src1_inv_out  = r.ids_src1_inv;
        ids_dst_out       = r.ids_dst;
        expert_bounds_out = r.expert_bounds;
        descriptors_out   = r.descriptors;
        return true;
    }
    const size_t ne_get_rows = (size_t) n_tokens * (size_t) n_expert_used;
    const size_t sz_src1     = GGML_PAD(ne_get_rows * sizeof(int32_t), 256);
    const size_t sz_dst      = GGML_PAD(ne_get_rows * sizeof(int32_t), 256);
    const size_t sz_bounds   = GGML_PAD((size_t) (n_experts + 1) * sizeof(int32_t), 256);
    const size_t sz_desc     = GGML_PAD((size_t) max_descriptors * sizeof(uint32_t), 256);
    const size_t need        = sz_src1 + sz_dst + sz_bounds + sz_desc;
    if (r.buf_size < need) {
        if (r.buf != nullptr) {
            ctx.pool().free(r.buf, r.buf_size);
        }
        r.buf = ctx.pool().alloc(need, &r.buf_size);
    }
    char * p        = (char *) r.buf;
    r.ids_src1_inv  = (int32_t *)  (p);
    r.ids_dst       = (int32_t *)  (p + sz_src1);
    r.expert_bounds = (int32_t *)  (p + sz_src1 + sz_dst);
    r.descriptors   = (uint32_t *) (p + sz_src1 + sz_dst + sz_bounds);
    r.ids_addr      = addr;
    r.lo            = addr;
    r.hi            = end;
    r.n_experts     = n_experts;
    r.n_tokens      = n_tokens;
    r.n_expert_used = n_expert_used;
    r.si1           = si1;
    r.J             = J;
    r.max_descriptors = max_descriptors;
    r.born_after    = m;
    r.valid         = true;
    hit_out           = false;
    ids_src1_inv_out  = r.ids_src1_inv;
    ids_dst_out       = r.ids_dst;
    expert_bounds_out = r.expert_bounds;
    descriptors_out   = r.descriptors;
    return true;
}

int paoai_l4_copy_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    paoai_l4_state & s = ctx.l4;
    if (!s.c_on || s.cgraph != cgraph) {
        return -1;
    }
    const int64_t t0 = paoai_l4_now_ns();
    paoai_l4_copy_run r;
    bool ok = paoai_l4_copy_match(cgraph, i, r) >= 2;
    for (int w = 0; ok && w < r.k && s.pre != nullptr; ++w) {
        ok = s.pre->find(cgraph->nodes[r.node[w]]) == s.pre->end();   // a node an earlier kernel already wrote
    }
    if (!ok) {
        s.ns += paoai_l4_now_ns() - t0;
        return -1;
    }
    paoai_l4_copy_args a = {};
    for (int w = 0; w < r.k; ++w) {
        a.src[w] = r.src[w];
        a.dst[w] = r.dst[w];
    }
    a.ne0 = r.ne[0]; a.ne1 = r.ne[1]; a.ne2 = r.ne[2];
    a.nb0 = r.nb[0]; a.nb1 = r.nb[1]; a.nb2 = r.nb[2]; a.nb3 = r.nb[3];
    a.n   = r.n;
    s.n.c_runs++;
    s.n.c_copies += r.k;
    const int idx = paoai_l4_verify_sw ? paoai_l4_name('c', cgraph->nodes[r.node[0]]) : 0;
    s.ns += paoai_l4_now_ns() - t0;
    cudaStream_t stream = ctx.stream();
    const dim3 grid((unsigned int) ((r.n + 255) / 256), (unsigned int) r.k, 1);
    paoai_l4_copy_windows<<<grid, 256, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    if (paoai_l4_verify_sw) {
        s.n.checks++;
        paoai_l4_cmp_windows<<<grid, 256, 0, stream>>>(a, paoai_l4_dev_state[ctx.device], idx);
        CUDA_CHECK(cudaGetLastError());
    }
    return r.last;
}

void paoai_l4_eval_begin(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph,
        const std::unordered_map<const ggml_tensor *, int> * precomputed, bool more_streams) {
    paoai_l4_state & s = ctx.l4;
    s.cgraph = nullptr;
    s.q_on = s.c_on = false;
    if (!paoai_l4_q_sw && !paoai_l4_c_sw) {
        return;                                    // off: nothing
    }
    const bool one_stream = !paoai_l4_streams && !more_streams;
    s.q_on = paoai_l4_q_sw && one_stream && paoai_l4_legacy_pool(ctx.device);
    s.c_on = paoai_l4_c_sw && one_stream;
    if (s.q_on && precomputed != nullptr && !precomputed->empty()) {
        // s_precomputed is filled and emptied inside one node walk (an entry is erased only when the walk reaches its node,
        // ggml_cuda_try_fuse); an entry left from an earlier walk may name a tensor that no longer exists, and L4-Q's write check
        // reads every entry's tensor, so L4-Q stays off in a walk that starts with one (counted: pre_left in the exit line)
        s.q_on = false;
        paoai_l4_tot.pre_left++;
    }
    // the walk is entered even when both halves are off for it (more than one stream, or pre_left with L4-C off), so that
    // paoai_l4_eval_end runs: a graph captured in this walk then keeps zero counts, never an earlier capture's counts
    s.cgraph    = cgraph;
    s.pre       = precomputed;
    s.job       = 0;
    s.scan      = 0;
    s.n_slots   = (ggml_cuda_pao_p10_tg_fuse_mask() & 3) ? PAOAI_L4_MAX_SLOTS : 1;
    s.lru_clock = 0;
    for (int sl = 0; sl < PAOAI_L4_MAX_SLOTS; ++sl) {
        s.slots[sl].valid          = false;
        s.slots[sl].born_after     = 0;
        s.slots[sl].lru            = 0;
        s.mmq_slots[sl].valid      = false;
        s.mmq_slots[sl].born_after = 0;
        s.mmq_slots[sl].lru        = 0;
    }
    s.routed.valid      = false;
    s.routed.born_after = 0;
    s.n      = paoai_l4_counts();
    s.ns     = 0;
    paoai_l4_tot.evals++;
}

void paoai_l4_eval_end(ggml_backend_cuda_context & ctx, paoai_l4_counts * captured) {
    paoai_l4_state & s = ctx.l4;
    if (s.cgraph == nullptr) {
        if (captured != nullptr) {
            *captured = paoai_l4_counts();
        }
        return;
    }
    for (int sl = 0; sl < PAOAI_L4_MAX_SLOTS; ++sl) {
        if (s.slots[sl].buf != nullptr) {          // the kept buffers go back to the pool
            ctx.pool().free(s.slots[sl].buf, s.slots[sl].buf_size);
            s.slots[sl].buf      = nullptr;
            s.slots[sl].buf_size = 0;
        }
        s.slots[sl].valid = false;
        if (s.mmq_slots[sl].buf != nullptr) {
            ctx.pool().free(s.mmq_slots[sl].buf, s.mmq_slots[sl].buf_size);
            s.mmq_slots[sl].buf      = nullptr;
            s.mmq_slots[sl].buf_size = 0;
        }
        s.mmq_slots[sl].valid = false;
    }
    if (s.routed.buf != nullptr) {
        ctx.pool().free(s.routed.buf, s.routed.buf_size);
        s.routed.buf      = nullptr;
        s.routed.buf_size = 0;
    }
    s.routed.valid = false;
    if (captured != nullptr) {
        *captured = s.n;                           // added at every launch of this graph
    } else {
        paoai_l4_tot.add(s.n);                     // run directly: added now
    }
    paoai_l4_tot.ns += s.ns;
    s.cgraph = nullptr;
    s.pre = nullptr;
    s.q_on = s.c_on = false;
}

void paoai_l4_launched(const paoai_l4_counts & counts) {
    if (paoai_l4_q_sw || paoai_l4_c_sw) {
        paoai_l4_tot.add(counts);
    }
}

void paoai_l4_compute_begin(ggml_backend_cuda_context & ctx) {
    if (!paoai_l4_q_sw && !paoai_l4_c_sw) {
        return;
    }
    if (!paoai_l4_tot.on.exchange(true)) {
        const bool one_stream = !paoai_l4_streams;
        const bool legacy = paoai_l4_legacy_pool(ctx.device);
        const int q = paoai_l4_q_sw && one_stream && legacy, c = paoai_l4_c_sw && one_stream;
        paoai_l4_tot.q = q;
        paoai_l4_tot.c = c;
        paoai_l4_tot.verify = paoai_l4_verify_sw && (q || c);
        fprintf(stderr, "paoai_l4_mode: q=%d c=%d verify=%d pool=%s streams=%d\n", q, c, paoai_l4_tot.verify.load(),
                legacy ? "legacy" : "vmm", one_stream ? 1 : GGML_CUDA_MAX_STREAMS);
        fflush(stderr);
    }
    if (paoai_l4_verify_sw && paoai_l4_dev_state[ctx.device] == nullptr) {   // before any capture starts
        const paoai_l4_dev init = { 0, 0u, INT_MAX };
        paoai_l4_dev * d = nullptr;
        CUDA_CHECK(cudaMalloc((void **) &d, sizeof(paoai_l4_dev)));
        CUDA_CHECK(cudaMemcpy(d, &init, sizeof(init), cudaMemcpyHostToDevice));
        paoai_l4_dev_state[ctx.device] = d;
    }
}

void paoai_l4_compute_end(ggml_backend_cuda_context & ctx) {
    if (!paoai_l4_verify_sw || paoai_l4_dev_state[ctx.device] == nullptr || paoai_l4_tot.verify.load() == 0) {
        return;
    }
    paoai_l4_dev h = {};
    CUDA_CHECK(cudaMemcpyAsync(&h, paoai_l4_dev_state[ctx.device], sizeof(h), cudaMemcpyDeviceToHost, ctx.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    paoai_l4_tot.mismatches = (int64_t) h.mismatches;
    if (h.flag != 0) {
        char kind = '?';
        std::string name = "?";
        {
            std::lock_guard<std::mutex> lock(paoai_l4_names_mu);
            if (h.first >= 0 && (size_t) h.first < paoai_l4_names.size()) {
                kind = paoai_l4_names[h.first].first;
                name = paoai_l4_names[h.first].second;
            }
        }
        fprintf(stderr, "paoai_l4_verify: MISMATCH kind=%c node=%s bytes=%u\n", kind, name.c_str(), h.mismatches);
        fflush(stderr);
        GGML_ABORT("paoai_l4_verify: MISMATCH");
    }
}
