// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// E2 parts C (the B cache) + D (the hook core), spec-e2.md r1 section 3, interface-e2.md r1 sections 3 and 4. Own code.
// See paoai-npu.h. Uses the E1 files as landed (E1 XDNA2 XRT integration): e1_npu.{h,cpp} (XRT runner), e1_gpu.hip
// (e1_pack_a_f16, e1_unpack_c), e1_conv.hip (e1_conv_b), e1_util.h (e1_sha); and paoai-npu-k.hip (the NaN/Inf check).
//
// Part C, the B cache: 208 slots (48 x qkv, gate, ssm_out; 16 x q, k, v, attn_out), one region per kind, slot sizes
// K * N * 9 / 8 rounded up to 4096 (all already multiples of 4096). Variant a (E1 t7a): ONE hipMalloc arena of
// 8,115,978,240 B, imported once, one sub-BO per slot, all made at init. Variant b (E1 t7b), only if a's hipMalloc, its
// import or any sub-BO is refused: one hipMalloc + import per slot (about 230 fds). The variant a arena is freed only
// when its import was refused (nothing refers to it then); after a refused sub-BO it is kept (no teardown of a buffer
// an XRT object may still refer to). A weight is converted (e1_conv_b) the first time its tensor reaches the hook; the
// slot table is keyed by src0->data and every later hit is checked against the tensor name, K and M (STOP slot).
// One A buffer (3,538,944 B = 512 x 6144 x 9/8) and one C buffer (12,582,912 B = 512 x 12288 x 2) are hipMalloc'd and
// imported once and shared by every call: calls are synchronous, so no two calls are ever in flight.
//
// Part D, per call: for each 512-row tile of T: NaN/Inf check of xh (bit 1) -> e1_pack_a_f16 (rows >= valid zeroed)
// -> stream sync -> read the flag word (bit 2 = the PREVIOUS tile's C was bad) -> NPU call (timeout 2,000 ms) ->
// e1_unpack_c into dst rows [0, valid) -> NaN/Inf check of C (bit 2), all on the call's stream. dst is written in stream
// order, so every later reader on that stream sees it. The last C check is read at the end line.
// Times (ms, host clock): ms_pack = launch of check + pack; ms_sync = the stream sync (it also waits for the GPU work
// queued before the call); ms_npu = the runner's own call time; ms_unpack = launch of unpack + check (asynchronous: its
// GPU time lands in the next ms_sync); ms_conv = conversion including its sync. E2 reads only KLD and counts from these.
//
// E3 part C (spec-e3.md section C; interface-e3.md section 4), PAOAI_NPU_ASYNC=1 (needs GGML_CUDA_DISABLE_GRAPHS=1 and
// GGML_CUDA_GRAPH_OPT unset, else STOP init_async). Unset = the E2 path above, unchanged (init line "mode sync ring 0").
// Ring of RING slots; slot j = A[j] + C[j] (both imported once), event ev[j], flag words fl[2j] (A check, reset per job)
// and fl[2j+1] (C check, sticky). A dense tile: take a free slot (none free: wait for the OLDEST job and unpack it,
// ring_waits++), then on the stream memset fl[2j], NaN check of xh -> fl[2j], pack -> A[j], record ev[j]; push the job
// to the worker FIFO and return (dst pending). The worker thread (one per process) waits ev[j], reads fl[2j..2j+1] on its
// own non-blocking stream (bit 2 there = this slot's previous job had a bad C), runs the NPU into C[j], marks done.
// The E2 mutex is never taken by the worker. Before a graph node whose ranges overlap a pending dst, and at graph end,
// the host waits for that job (waits++, ms_hostwait; starved++ when the stream is already empty after the wait), then
// enqueues unpack C[j] -> dst and the C check -> fl[2j+1]; the slot is free again (a later pack into A[j] on the same
// stream runs after that unpack, and the NPU writes C[j] again only after the later job's event).
// Both modes: t512 count, msk_<kind> (NPU ms per kind), ms_wall (first hook call to end line), kern_pack / kern_unpack
// (GPU ms of check + pack and of unpack + check for one 512-token piece's 208 calls: per kind the median of
// KERN_RUNS timed runs on an idle stream at init, times that kind's layer count).
#include "paoai-npu.h"
#include "paoai-p2.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "e1_conv.h"
#include "e1_gpu.h"
#include "e1_npu.h"
#include "e1_util.h"

#include <dirent.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iterator>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

extern "C" hipError_t pao_npu_pack_chk(const uint16_t *X, int64_t ldx, int m_valid, int M, int K, uint8_t *A,
                                       unsigned bit, unsigned *flag, hipStream_t s);   // E4 I5 A1 (paoai-npu-k.hip)
extern "C" hipError_t pao_npu_pack_chk_f32(const float *X, int64_t ldx, int m_valid, int M, int K, uint8_t *A,
                                           unsigned bit, unsigned *flag, hipStream_t s);   // P2-L3 (paoai-npu-k.hip)
extern "C" hipError_t pao_npu_unpack_chk(const uint16_t *C, int M, int N, int m_valid, float *dst, unsigned bit,
                                         unsigned *flag, int *vec_used, hipStream_t s);   // E4 I5 A2
extern "C" hipError_t pao_npu_unpack_chk_stride(const uint16_t *C, int M, int N_pad, int N_dst, int m_valid, float *dst,
                                                unsigned bit, unsigned *flag, int *vec_used, hipStream_t s);
extern "C" hipError_t pao_npu_naninf(const uint16_t *p, int64_t n, int kind, unsigned bit, unsigned *flag,
                                     hipStream_t s);

namespace {

struct Kind { const char *suffix, *shortname, *insts; int layers, K, N, N_raw; };
// 27B dense kinds (ROCmFP4, 208 slots = ~7.56 GiB)
const Kind KINDS_27B[] = {
    {"attn_qkv.weight",    "qkv",      "d1",   48, 5120, 10240, 10240},
    {"attn_gate.weight",   "gate",     "gate", 48, 5120,  6144,  6144},
    {"ssm_out.weight",     "ssm_out",  "out",  48, 6144,  5120,  5120},
    {"attn_q.weight",      "q",        "q",    16, 5120, 12288, 12288},
    {"attn_k.weight",      "k",        "kv",   16, 5120,  1024,  1024},
    {"attn_v.weight",      "v",        "kv",   16, 5120,  1024,  1024},
    {"attn_output.weight", "attn_out", "out",  16, 6144,  5120,  5120},
};
// FN Stage-1/Stage-2 dense kinds (Q8_0 -> bfp16ebs8, bitmask-selectable via PAOAI_NPU_FN_MASK, default 0x0F = gate+q+shexp)
const Kind KINDS_FN[] = {
    {"attn_gate.weight",      "gate",     "fn_gate",  36, 2560,  6144,  6144}, // bit 0 (0x01)
    {"attn_q.weight",         "q",        "fn_q",     12, 2560, 12288, 12288}, // bit 1 (0x02)
    {"ffn_up_shexp.weight",   "shexp_up", "fn_shexp", 48, 2560,  1024,   640}, // bit 2 (0x04)
    {"ffn_gate_shexp.weight", "shexp_gt", "fn_shexp", 48, 2560,  1024,   640}, // bit 3 (0x08)
    {"attn_qkv.weight",       "qkv",      "fn_qkv",   36, 2560, 10240, 10240}, // bit 4 (0x10)
    {"ssm_out.weight",        "ssm_out",  "fn_out3k", 36, 6144,  3072,  2560}, // bit 5 (0x20)
    {"attn_output.weight",    "attn_out", "fn_out3k", 12, 6144,  3072,  2560}, // bit 6 (0x40)
};
// 35B-A3B dense kinds (Q8_0 -> bfp16ebs8, bitmask-selectable via PAOAI_NPU_35B_MASK, default 0x0F)
const Kind KINDS_35B[] = {
    {"attn_qkv_gate.weight",  "qkv_gate", "35b_qkv_gate", 30, 2048, 12288, 12288}, // bit 0 (0x01)
    {"attn_q.weight",         "q",        "35b_q",        10, 2048,  8192,  8192}, // bit 1 (0x02)
    {"ffn_up_shexp.weight",   "shexp_up", "35b_shexp",    40, 2048,  1024,   512}, // bit 2 (0x04)
    {"ffn_gate_shexp.weight", "shexp_gt", "35b_shexp",    40, 2048,  1024,   512}, // bit 3 (0x08)
    {"ssm_out.weight",        "ssm_out",  "35b_out",      30, 4096,  2048,  2048}, // bit 4 (0x10)
    {"attn_output.weight",    "attn_out", "35b_out",      10, 4096,  2048,  2048}, // bit 5 (0x20)
};
// Inkling-2-Mini dense Q8_0 attention kinds (24 physical layers; looped blk.6..17 reuse weight pointers)
const Kind KINDS_INKLING[] = {
    {"attn_gate.weight",      "gate",     "ink_q3k",      24, 2304,  3072,  3072}, // bit 0 (0x01)
    {"attn_q.weight",         "q",        "ink_q3k",      24, 2304,  3072,  3072}, // bit 1 (0x02)
    {"attn_k.weight",         "k",        "ink_kv1k",     24, 2304,  1024,  1024}, // bit 2 (0x04)
    {"attn_v.weight",         "v",        "ink_kv1k",     24, 2304,  1024,  1024}, // bit 3 (0x08)
    {"attn_output.weight",    "attn_out", "ink_out3k",    24, 3072,  3072,  2304}, // bit 4 (0x10)
};
constexpr int NKIND = 7;          // max static array size across profiles
constexpr int SLOTS_MAX_27B = 208;
constexpr int TILE = 512, TIMEOUT_MS = 2000;
constexpr int RING = 12, KERN_RUNS = 20, KMAX = 6144, NMAX = 12288;
constexpr size_t A_BYTES = 3538944, C_BYTES = 12582912;
constexpr unsigned BIT_IN = 1, BIT_OUT = 2;

bool fn_profile_on() {
    static const bool v = [] {
        const char *e = getenv("PAOAI_NPU_PROFILE");
        return e && strcmp(e, "fn") == 0;
    }();
    return v;
}

bool profile_35b_on() {
    static const bool v = [] {
        const char *e = getenv("PAOAI_NPU_PROFILE");
        return e && strcmp(e, "35b") == 0;
    }();
    return v;
}

bool profile_inkling2_on() {
    static const bool v = [] {
        const char *e = getenv("PAOAI_NPU_PROFILE");
        return e && strcmp(e, "inkling2") == 0;
    }();
    return v;
}

unsigned fn_kind_mask() {
    static const unsigned m = [] {
        const char *e = getenv("PAOAI_NPU_FN_MASK");
        if (!e || !e[0]) return 0x03u;
        return (unsigned) strtol(e, nullptr, 0);
    }();
    return m;
}

unsigned kind_mask_35b() {
    static const unsigned m = [] {
        const char *e = getenv("PAOAI_NPU_35B_MASK");
        if (!e || !e[0]) return 0x0Fu;
        return (unsigned) strtol(e, nullptr, 0);
    }();
    return m;
}

unsigned kind_mask_inkling2() {
    static const unsigned m = [] {
        const char *e = getenv("PAOAI_NPU_INK_MASK");
        if (!e || !e[0]) return 0x0Fu;
        return (unsigned) strtol(e, nullptr, 0);
    }();
    return m;
}

bool kind_enabled(int k) {
    if (fn_profile_on()) return (fn_kind_mask() & (1u << k)) != 0;
    if (profile_35b_on()) return (kind_mask_35b() & (1u << k)) != 0;
    if (profile_inkling2_on()) return (kind_mask_inkling2() & (1u << k)) != 0;
    return true;
}

const Kind * active_kinds(int *nkind_out) {
    if (fn_profile_on()) {
        if (nkind_out) *nkind_out = (int) (sizeof KINDS_FN / sizeof KINDS_FN[0]);
        return KINDS_FN;
    }
    if (profile_35b_on()) {
        if (nkind_out) *nkind_out = (int) (sizeof KINDS_35B / sizeof KINDS_35B[0]);
        return KINDS_35B;
    }
    if (profile_inkling2_on()) {
        if (nkind_out) *nkind_out = (int) (sizeof KINDS_INKLING / sizeof KINDS_INKLING[0]);
        return KINDS_INKLING;
    }
    if (nkind_out) *nkind_out = (int) (sizeof KINDS_27B / sizeof KINDS_27B[0]);
    return KINDS_27B;
}

int active_slots_max() {
    if (!fn_profile_on() && !profile_35b_on() && !profile_inkling2_on()) return SLOTS_MAX_27B;
    int nk = 0, sm = 0;
    const Kind *KDS = active_kinds(&nk);
    for (int k = 0; k < nk; ++k) if (kind_enabled(k)) sm += KDS[k].layers;
    return sm;
}

size_t al4k(size_t n) { return (n + 4095) / 4096 * 4096; }
size_t slot_bytes(const Kind &k) { return al4k((size_t) k.K * k.N * 9 / 8); }

using clk = std::chrono::steady_clock;
double ms_since(clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }

struct Slot { std::string name; int kind = -1, K = 0, M = 0, h = -1; uint8_t *B = nullptr; };

// E3 part C: one ring slot and one queued 512-row tile
struct RSlot {
    uint8_t *A = nullptr;
    uint16_t *C = nullptr;
    int hA = -1, hC = -1, users = 0;
    hipEvent_t ev = nullptr;
    unsigned *fl = nullptr;          // fl[0] = A check (reset per job), fl[1] = C check (sticky)
    std::string last_name = "-";
    int last_T = 0;
    // E4 I5 stage A (glue on): A and C of a slot are separate resources. a_users = queued jobs that read A (the owner
    // and its sharers); the A part is repacked only when a_users is 0 (after the LAST reader's unpack). c_busy = one
    // queued job writes C. The key of the packed input (cache16 generation, xh, tile offset, rows, K, stream) lets a
    // later call with the same key read this A instead of packing again. flh/fld = host / device pointers of this
    // slot's two flag words in host-mapped coherent memory: [0] = A check (cleared by the owner before its pack),
    // [1] = C check (sticky).
    int a_users = 0;
    bool c_busy = false;
    unsigned long long kgen = 0;
    const void *kx = nullptr;
    int kt0 = -1, kvalid = 0, kK = 0, kis_f32 = 0;
    hipStream_t kst = nullptr;
    unsigned *flh = nullptr, *fld = nullptr;
};
struct Job {
    long long seq = 0;
    int kind = -1, slot = -1, hB = -1, T = 0, valid = 0, N = 0, N_raw = 0;
    std::string name, prev_name;
    int prev_T = 0;
    float *d = nullptr;              // dst rows [t0, t0 + valid)
    size_t bytes = 0;                // valid * N * 4
    hipStream_t st = nullptr;
    bool done = false;               // set by the worker under qm
    int aslot = -1;                  // E4 I5 (glue on): the slot whose A this job reads (= slot when it packed)
    bool owns_a = true;              // E4 I5: this job packed A (false = a sharer: no pack, no A flag)
    const void *tag = nullptr;       // PH1: the dst tensor (the hook's decision key)
    int dec = 0;                     // PH1: 0 undecided, 1 defer, 2 keep the unpack
    int site = -1, reader = -1;      // PH1: graph node indices from the hook's decision (site = the launch node)
    bool prep_err = false;
    int prep_T = 0;
    std::string prep_why, prep_tensor, prep_detail;
};

// PH1: one deferred dst. Its job is done and its A part released; its C part stays busy (c_busy) until the reader's
// kernel is enqueued (pao_npu_defer_done) or today's unpack is enqueued instead (pao_npu_defer_materialize).
struct DEnt {
    float *d = nullptr;
    size_t bytes = 0;
    int slot = -1, N = 0, N_raw = 0, valid = 0, T = 0, cls = 0, site = -1, reader = -1;
    const void *tag = nullptr;
    hipStream_t st = nullptr;
    std::string name;
};

struct State {
    std::mutex mu;
    bool inited = false, ended = false, warned_owner = false, unified = false;
    const void *owner = nullptr;
    hipStream_t stream = nullptr;   // the init call's stream: the end line syncs it before its last flag read
    E1Npu npu;
    int hA = -1, hC = -1;
    uint8_t *A = nullptr;
    uint16_t *C = nullptr;
    unsigned *flag = nullptr;
    char variant = 'a';
    size_t arena_bytes = 0;
    int base[NKIND] = {0}, used[NKIND] = {0};
    std::vector<int> slot_h;
    std::vector<uint8_t *> slot_p;
    std::unordered_map<const void *, Slot> slots;
    bool first_done[NKIND] = {false};
    long long calls = 0, kcount[NKIND] = {0}, t384 = 0, t128 = 0, tother = 0, declines = 0, other_rf4 = 0;
    double ms_npu = 0, ms_pack = 0, ms_unpack = 0, ms_conv = 0, ms_sync = 0;
    std::string prev_name = "-";   // the tile whose C check may still be on the stream
    int prev_T = 0;
    // E3 part C
    long long t512 = 0, jobs = 0, max_inflight = 0, ring_waits = 0, waits = 0, starved = 0;
    double ms_hostwait = 0, ms_npu_busy = 0, kern_pack = 0, kern_unpack = 0, msk[NKIND] = {0};
    bool t_started = false;
    clk::time_point t_first;
    bool async = false, plant_skip = false;
    int ring = 0;
    std::vector<RSlot> rs;
    unsigned *ring_fl = nullptr;
    std::vector<Job *> inflight;     // host side, job order: taken tiles whose unpack is not yet enqueued
    std::atomic<int> npend{0};
    std::mutex qm;                   // worker FIFO, job->done, ms_npu / msk / ms_npu_busy in async mode
    std::condition_variable cv_q, cv_ready, cv_done;
    std::deque<Job *> q, q_ready;
    bool quit = false;
    std::thread worker, prep_worker;
    hipStream_t wst = nullptr;       // the worker's own non-blocking stream
    unsigned wfl[2] = {0, 0};
    // E4 I5 stage A: PAOAI_NPU_GLUE (async only; unset or "1" = on, "0" = the E3 path exactly; read once at init)
    bool glue = false;
    bool pipe = false;               // Phase 7 P7-L3: PAOAI_NPU_PIPE=1 (async + glue only)
    unsigned *ring_flh = nullptr, *ring_fld = nullptr;   // host-mapped coherent flag page: host / device pointer
    long long pack_shared = 0, unpack_vec = 0, unpack_one = 0;
#ifdef PAO_NPU_DESK_PLANTS
    std::string plant4;              // E4_DESK_PLANT: free_first | key_bare (desk only)
    std::string plant7;              // P7_DESK_PLANT: race_done | no_ev_sync (desk only)
#endif
    // PH1 (spec-ph1.md r1 section 3): PAOAI_NPU_DEFER (read once at init; async + glue only)
    int defer_mask = 0;              // 0 = off (today's engine); else 1 qkv | 2 z | 4 O
    bool defer_poison = false;       // PAOAI_NPU_DEFER_POISON=1: fill a deferred dst with 0xFF bytes (finds a missed reader)
    std::vector<DEnt> dtab;          // live deferred entries (host side, small)
    long long defer_n[4] = {0}, defer_skip = 0, defer_late = 0, max_table = 0, defer_ring = 0;
    bool defer_dry = false;          // PAOAI_NPU_DEFER=2: decide and count only, never defer (the box's D3: real graph, real matchers)
    long long dec_yes[4] = {0}, dec_no[4] = {0};
};

State &S() { static State *s = new State(); return *s; }   // never destroyed: no device teardown, ever

[[noreturn]] void stop(const char *why, const char *tensor, int T, const std::string &detail, bool in_flight) {
    if (!detail.empty()) fprintf(stderr, "npu-detail: %s\n", detail.c_str());
    fprintf(stderr, "PaoAI NPU: STOP %s tensor %s T %d\n", why, (tensor && tensor[0]) ? tensor : "-", T);
    fflush(stderr);
    if (in_flight) {   // the STOP line is out first (E1 order), then the run in flight is aborted, then the exit
        int st = 0;
        S().npu.abort_last(&st);
    }
    _exit(strcmp(why, "timeout") == 0 ? 3 : 4);
}

#define PAO_HIP(expr, why, name, T)                                                                   \
    do {                                                                                              \
        const hipError_t e_ = (expr);                                                                 \
        if (e_ != hipSuccess) stop(why, name, T, std::string(#expr) + ": " + hipGetErrorString(e_), false); \
    } while (0)

bool unified_env_on() {
    static const bool v = [] {
        const char *e = getenv("PAOAI_NPU_UNIFIED");
        if (!e || !e[0] || (e[0] == '0' && !e[1])) return false;
        if (e[0] == '1' && !e[1]) return true;
        fprintf(stderr, "npu-detail: PAOAI_NPU_UNIFIED must be 0 or 1 (got \"%s\"); off\n", e);
        return false;
    }();
    return v;
}

int kind_of(const char *name) {
    if (!name) return -1;
    const bool fn = fn_profile_on();
    const bool p35 = profile_35b_on();
    if (fn && strncmp(name, "blk.48.", 7) == 0) return -1;
    if (p35 && strncmp(name, "blk.40.", 7) == 0) return -1;   // skip 35B-A3B integrated MTP layer (blk.40)
    if (unified_env_on() && !fn && !p35 && !profile_inkling2_on() && strncmp(name, "blk.64.", 7) == 0) return -1;   // skip MTP layer so slot table keeps target trunk layers
    const size_t n = strlen(name);
    int nk = 0;
    const Kind *KDS = active_kinds(&nk);
    for (int k = 0; k < nk; ++k) {
        if (!kind_enabled(k)) continue;
        const size_t m = strlen(KDS[k].suffix);
        if (n > m && name[n - m - 1] == '.' && strcmp(name + n - m, KDS[k].suffix) == 0) return k;
    }
    return -1;
}

// PH1: the defer class of a kind (KINDS order): 1 qkv, 2 z (attn_gate), 3 O (ssm_out, attn_out), 0 = never deferred
int defer_cls(int kind) { return kind == 0 ? 1 : kind == 1 ? 2 : (kind == 2 || kind == 6) ? 3 : 0; }
bool defer_cls_on(const State &s, int cls) { return cls > 0 && (s.defer_mask & (1 << (cls - 1))) != 0; }

int count_fds() {
    int n = 0;
    if (DIR *d = opendir("/proc/self/fd")) {
        while (dirent *e = readdir(d)) if (e->d_name[0] != '.') ++n;
        closedir(d);
        --n;   // the fd opendir itself holds
    }
    return n;
}

// Phase 7 P7-L3 (PAOAI_NPU_PIPE=1): dedicated prep thread runs hipEventSynchronize + acquire flag checks
// while worker_main executes the active NPU call, hiding host->NPU prep behind NPU compute. Errors are
// recorded onto Job so stop()/abort_last() only runs on worker_main with zero active NPU commands.
void prep_worker_main() {
    State &s = S();
    for (;;) {
        Job *j = nullptr;
        {
            std::unique_lock<std::mutex> lk(s.qm);
            s.cv_q.wait(lk, [&] { return !s.q.empty() || s.quit; });
            if (s.q.empty()) return;
            j = s.q.front();
            s.q.pop_front();
        }
        const RSlot &r = s.rs[j->slot];
        const RSlot &ra = s.rs[j->aslot];
        bool skip_sync = false;
#ifdef PAO_NPU_DESK_PLANTS
        skip_sync = (s.plant7 == "no_ev_sync");
#endif
        const hipError_t ev_rc = skip_sync ? hipSuccess : hipEventSynchronize(r.ev);
        if (ev_rc != hipSuccess) {
            j->prep_err = true;
            j->prep_why = "worker";
            j->prep_tensor = j->name;
            j->prep_T = j->T;
            j->prep_detail = std::string("hipEventSynchronize(r.ev): ") + hipGetErrorString(ev_rc);
        } else {
            const unsigned cfl = __atomic_load_n(&r.flh[1], __ATOMIC_ACQUIRE);
            const unsigned afl = j->owns_a ? __atomic_load_n(&ra.flh[0], __ATOMIC_ACQUIRE) : 0u;
            if (cfl & BIT_OUT) {
                j->prep_err = true;
                j->prep_why = "nan_inf_out";
                j->prep_tensor = j->prev_name;
                j->prep_T = j->prev_T;
            } else if (afl & BIT_IN) {
                j->prep_err = true;
                j->prep_why = "nan_inf_in";
                j->prep_tensor = j->name;
                j->prep_T = j->T;
            }
        }
        {
            std::lock_guard<std::mutex> lk(s.qm);
            s.q_ready.push_back(j);
        }
        s.cv_ready.notify_one();
    }
}

// E3 part C: the worker thread. Never takes S().mu. A STOP here aborts the NPU run in flight and _exits from this thread.
void worker_main() {
    State &s = S();
    for (;;) {
        Job *j = nullptr;
        {
            std::unique_lock<std::mutex> lk(s.qm);
            if (s.pipe) {
                s.cv_ready.wait(lk, [&] { return !s.q_ready.empty() || s.quit; });
                if (s.q_ready.empty()) return;
                j = s.q_ready.front();
                s.q_ready.pop_front();
            } else {
                s.cv_q.wait(lk, [&] { return !s.q.empty() || s.quit; });
                if (s.q.empty()) return;   // quit, and nothing left
                j = s.q.front();
                s.q.pop_front();
            }
        }
        if (s.pipe && j->prep_err) {
            stop(j->prep_why.c_str(), j->prep_tensor.c_str(), j->prep_T, j->prep_detail, false);
        }
        const RSlot &r = s.rs[j->slot];
        int hA = r.hA;
        if (s.pipe) {
            hA = s.rs[j->aslot].hA;
        } else if (!s.glue) {   // the E3 path
            PAO_HIP(hipEventSynchronize(r.ev), "worker", j->name.c_str(), j->T);
            PAO_HIP(hipMemcpyAsync(s.wfl, r.fl, sizeof s.wfl, hipMemcpyDeviceToHost, s.wst), "worker", j->name.c_str(), j->T);
            PAO_HIP(hipStreamSynchronize(s.wst), "worker", j->name.c_str(), j->T);
            if (s.wfl[1] & BIT_OUT) stop("nan_inf_out", j->prev_name.c_str(), j->prev_T, "", false);
            if (s.wfl[0] & BIT_IN) stop("nan_inf_in", j->name.c_str(), j->T, "", false);
        } else {         // E4 I5 A4: the flag words are read in place, after this job's event (system release)
            const RSlot &ra = s.rs[j->aslot];
            hA = ra.hA;
            unsigned afl = 0, cfl = 0;
            // the event is recorded after this job's pack (owner) or after the owner's pack and the slot's last unpack
            // (sharer: same stream, key includes it), so one wait covers both; it is a ReleaseToSystem event.
            PAO_HIP(hipEventSynchronize(r.ev), "worker", j->name.c_str(), j->T);
            cfl = __atomic_load_n(&r.flh[1], __ATOMIC_ACQUIRE);
            if (j->owns_a) afl = __atomic_load_n(&ra.flh[0], __ATOMIC_ACQUIRE);
            if (cfl & BIT_OUT) stop("nan_inf_out", j->prev_name.c_str(), j->prev_T, "", false);
            if (afl & BIT_IN) stop("nan_inf_in", j->name.c_str(), j->T, "", false);
        }
        const Kind &kd = active_kinds(nullptr)[j->kind];
        double ms = 0;
        const auto t0 = clk::now();
        const E1Status rr = s.pipe ? s.npu.call_pooled(kd.insts, hA, j->hB, r.hC, TIMEOUT_MS, &ms)
                                   : s.npu.call(kd.insts, hA, j->hB, r.hC, TIMEOUT_MS, &ms);
        const double busy = ms_since(t0);
        if (rr == E1_TIMEOUT)
            stop("timeout", j->name.c_str(), j->T, "state " + std::to_string(s.npu.last_state()) + " " + s.npu.last_error(),
                 true);
        if (rr != E1_OK)
            stop("xrt", j->name.c_str(), j->T, "status " + std::to_string((int) rr) + " state " +
                 std::to_string(s.npu.last_state()) + " " + s.npu.last_error(), rr == E1_XRT);
#ifdef PAO_NPU_DESK_PLANTS
        if (s.plant7 == "race_done") {
            j->done = true;   // DESK PLANT (M4): deliberate unlocked write caught by TSan
        }
#endif
        {
            std::lock_guard<std::mutex> lk(s.qm);
            s.ms_npu += ms;
            s.msk[j->kind] += ms;
            s.ms_npu_busy += busy;
            j->done = true;
        }
        s.cv_done.notify_all();
    }
}

// E3 part C: host side (S().mu held). Wait for job j, then enqueue its unpack + C check and free its slot.
void unpack_job(State &s, Job *j) {
    if (s.defer_mask && defer_cls_on(s, defer_cls(j->kind))) s.defer_skip++;   // PH1: an enabled class kept today's unpack
    {
        std::unique_lock<std::mutex> lk(s.qm);
        if (!j->done) {
            const auto t0 = clk::now();
            s.cv_done.wait(lk, [&] { return j->done; });
            s.ms_hostwait += ms_since(t0);
            s.waits++;
            lk.unlock();
            if (hipStreamQuery(j->st) == hipSuccess) s.starved++;   // the GPU had nothing left to run: a gap
        }
    }
    RSlot &r = s.rs[j->slot];
    const auto p0 = clk::now();
    if (!s.glue) {   // the E3 path
        PAO_HIP(e1_unpack_c(r.C, TILE, j->N, j->valid, 0, j->N_raw, j->d, j->N_raw, j->st), "hip", j->name.c_str(), j->T);
        PAO_HIP(pao_npu_naninf(r.C, (int64_t) j->valid * j->N, 1, BIT_OUT, r.fl + 1, j->st), "hip", j->name.c_str(), j->T);
    } else {         // E4 I5 A2: one fused kernel; then the C part is free and this job stops reading its A slot
        int vec = 0;
        PAO_HIP(pao_npu_unpack_chk_stride(r.C, TILE, j->N, j->N_raw, j->valid, j->d, BIT_OUT, r.fld + 1, &vec, j->st), "hip",
                j->name.c_str(), j->T);
        (vec ? s.unpack_vec : s.unpack_one)++;
        r.c_busy = false;
        RSlot &ra = s.rs[j->aslot];
#ifdef PAO_NPU_DESK_PLANTS
        if (s.plant4 == "free_first") ra.a_users = 0; else   // PLANT: the shared A freed after its FIRST reader
#endif
        ra.a_users--;
        if (ra.a_users < 0) stop("ring", j->name.c_str(), j->T, "a_users below 0", false);
    }
    s.ms_unpack += ms_since(p0);
    r.users--;
    s.inflight.erase(std::find(s.inflight.begin(), s.inflight.end(), j));
    s.npend.store((int) (s.inflight.size() + s.dtab.size()));   // PH1: table entries count as pending
    delete j;   // the worker no longer refers to it (done was set under qm, nothing after)
}

// PH1 (spec-ph1.md r1 C1, C5; S().mu held): instead of the unpack, wait for job j as unpack_job does, release its A part,
// keep its C part busy and move it to the table. Refused (false: the caller unpacks) unless the job covers its whole dst
// (one tile) and at least 3 C parts stay free with this one held.
bool defer_job(State &s, Job *j) {
    if (!s.defer_mask || s.defer_dry || !s.async || !s.glue || !defer_cls_on(s, defer_cls(j->kind)) || j->valid != j->T || j->T > TILE) return false;
    int free_c = 0;
    for (int q = 0; q < s.ring; ++q) free_c += s.rs[q].c_busy ? 0 : 1;
    if (free_c < 3) { s.defer_ring++; return false; }
    {
        std::unique_lock<std::mutex> lk(s.qm);
        if (!j->done) {
            const auto t0 = clk::now();
            s.cv_done.wait(lk, [&] { return j->done; });
            s.ms_hostwait += ms_since(t0);
            s.waits++;
            lk.unlock();
            if (hipStreamQuery(j->st) == hipSuccess) s.starved++;
        }
    }
    RSlot &r = s.rs[j->slot], &ra = s.rs[j->aslot];
    ra.a_users--;   // the A part: as unpack_job (no later reader of A; C is not A)
    if (ra.a_users < 0) stop("ring", j->name.c_str(), j->T, "a_users below 0", false);
    r.users--;
    if (s.defer_poison) PAO_HIP(hipMemsetAsync(j->d, 0xFF, j->bytes, j->st), "hip", j->name.c_str(), j->T);
    DEnt e;
    e.d = j->d; e.bytes = j->bytes; e.slot = j->slot; e.N = j->N; e.N_raw = j->N_raw; e.valid = j->valid; e.T = j->T; e.cls = defer_cls(j->kind);
    e.site = j->site; e.reader = j->reader; e.tag = j->tag; e.st = j->st; e.name = j->name;
    s.dtab.push_back(e);   // r.c_busy stays true
    if ((long long) s.dtab.size() > s.max_table) s.max_table = (long long) s.dtab.size();
    s.inflight.erase(std::find(s.inflight.begin(), s.inflight.end(), j));
    s.npend.store((int) (s.inflight.size() + s.dtab.size()));
    delete j;
    return true;
}

// E3 part C: a free ring slot; none free = the ring rule (wait for the oldest job, unpack it).
int acquire_slot(State &s) {
    for (;;) {
        for (int j = 0; j < s.ring; ++j)
            if (s.rs[j].users == 0) return j;
        s.ring_waits++;
#ifdef PAO_NPU_DESK_PLANTS
        if (s.plant_skip) return s.inflight.front()->slot;   // DESK PLANT: re-use a busy slot without its wait
#endif
        if (s.inflight.empty()) stop("ring", "-", 0, "no free slot and no job in flight (deferred entries hold the ring)", false);   // PH1
        unpack_job(s, s.inflight.front());
    }
}

// E4 I5 (glue on): a slot for an owner (its A part and its C part both free), or only a C part for a sharer (prefer a
// slot whose A is pinned by readers, so wholly free slots stay for owners). None free = the ring rule as above.
int acquire_owner(State &s) {
    for (;;) {
        for (int j = 0; j < s.ring; ++j)
            if (s.rs[j].a_users == 0 && !s.rs[j].c_busy) return j;
        s.ring_waits++;
        if (s.inflight.empty()) stop("ring", "-", 0, "no free C part and no job in flight (deferred entries hold the ring)", false);   // PH1
        unpack_job(s, s.inflight.front());
    }
}
int acquire_c(State &s) {
    for (;;) {
        for (int pass = 0; pass < 2; ++pass)
            for (int j = 0; j < s.ring; ++j)
                if (!s.rs[j].c_busy && (pass == 1 || s.rs[j].a_users > 0)) return j;
        s.ring_waits++;
        if (s.inflight.empty()) stop("ring", "-", 0, "no free C part and no job in flight (deferred entries hold the ring)", false);   // PH1
        unpack_job(s, s.inflight.front());
    }
}

// Both modes, at init on an idle stream before any job: kern_pack / kern_unpack (interface-e3.md section 4).
void time_kernels(State &s, const PaoNpuCall *c) {
    hipStream_t st = (hipStream_t) c->stream;
    int runs = KERN_RUNS;
#ifdef PAO_NPU_DESK_PLANTS
    if (const char *r = getenv("E3_DESK_KERN_RUNS")) runs = std::max(1, atoi(r));
#endif
    uint8_t *A = s.async ? s.rs[0].A : s.A;
    uint16_t *C = s.async ? s.rs[0].C : s.C;
    unsigned *tf = s.flag + 512;   // a scratch word of the E2 flag page, never read as a flag
    uint16_t *X = nullptr;   // E4 I5: X stays all zero, so the fused checks never fire on the scratch word
    float *D = nullptr;
    hipEvent_t e0 = nullptr, e1 = nullptr;
    PAO_HIP(hipMalloc((void **) &X, (size_t) TILE * KMAX * 2), "init_hip", c->name, c->T);
    PAO_HIP(hipMalloc((void **) &D, (size_t) TILE * NMAX * 4), "init_hip", c->name, c->T);
    PAO_HIP(hipMemset(X, 0, (size_t) TILE * KMAX * 2), "init_hip", c->name, c->T);
    PAO_HIP(hipMemset(C, 0, C_BYTES), "init_hip", c->name, c->T);
    PAO_HIP(hipEventCreate(&e0), "init_hip", c->name, c->T);
    PAO_HIP(hipEventCreate(&e1), "init_hip", c->name, c->T);
    PAO_HIP(hipStreamSynchronize(st), "init_hip", c->name, c->T);
    int nk = 0;
    const Kind *KDS = active_kinds(&nk);
    for (int k = 0; k < nk; ++k) {
        if (!kind_enabled(k)) continue;
        const Kind &kd = KDS[k];
        std::vector<float> tp, tu;
        for (int r = 0; r < runs; ++r) {
            float ms = 0;
            PAO_HIP(hipEventRecord(e0, st), "init_hip", c->name, c->T);
            if (s.glue) {   // E4 I5: the fused kernel the jobs run
                PAO_HIP(pao_npu_pack_chk(X, kd.K, TILE, TILE, kd.K, A, BIT_IN, tf, st), "init_hip", c->name, c->T);
            } else {
            PAO_HIP(pao_npu_naninf(X, (int64_t) TILE * kd.K, 0, BIT_IN, tf, st), "init_hip", c->name, c->T);
            PAO_HIP(e1_pack_a_f16((const __half *) X, kd.K, TILE, TILE, kd.K, A, st), "init_hip", c->name, c->T);
            }
            PAO_HIP(hipEventRecord(e1, st), "init_hip", c->name, c->T);
            PAO_HIP(hipEventSynchronize(e1), "init_hip", c->name, c->T);
            PAO_HIP(hipEventElapsedTime(&ms, e0, e1), "init_hip", c->name, c->T);
            tp.push_back(ms);
            PAO_HIP(hipEventRecord(e0, st), "init_hip", c->name, c->T);
            if (s.glue) {   // E4 I5
                PAO_HIP(pao_npu_unpack_chk_stride(C, TILE, kd.N, kd.N_raw, TILE, D, BIT_OUT, tf, nullptr, st), "init_hip", c->name, c->T);
            } else {
            PAO_HIP(e1_unpack_c(C, TILE, kd.N, TILE, 0, kd.N_raw, D, kd.N_raw, st), "init_hip", c->name, c->T);
            PAO_HIP(pao_npu_naninf(C, (int64_t) TILE * kd.N, 1, BIT_OUT, tf, st), "init_hip", c->name, c->T);
            }
            PAO_HIP(hipEventRecord(e1, st), "init_hip", c->name, c->T);
            PAO_HIP(hipEventSynchronize(e1), "init_hip", c->name, c->T);
            PAO_HIP(hipEventElapsedTime(&ms, e0, e1), "init_hip", c->name, c->T);
            tu.push_back(ms);
        }
        std::sort(tp.begin(), tp.end());
        std::sort(tu.begin(), tu.end());
        s.kern_pack += (double) tp[tp.size() / 2] * kd.layers;
        s.kern_unpack += (double) tu[tu.size() / 2] * kd.layers;
    }
    PAO_HIP(hipStreamSynchronize(st), "init_hip", c->name, c->T);
    (void) hipEventDestroy(e0);
    (void) hipEventDestroy(e1);
    (void) hipFree(X);   // never imported: no XRT object refers to these two
    (void) hipFree(D);
}

// E4 I5 (review E4A-01): once at init with glue on, before any job: a GPU write to the host-mapped flag words must reach the
// host through the exact path the worker uses (system-scope atomic in the fused kernels, the ReleaseToSystem slot event,
// hipEventSynchronize, acquire load). Three rounds with one bad value each (an f16 Inf for the A word, a bf16 NaN for the C
// word), then one clean round that must leave both words 0. A miss = STOP init_async: the run never starts with a flag path
// that cannot report. PAOAI_NPU_GLUE=0 is the E3 path.
void glue_flag_selftest(State &s, const PaoNpuCall *c) {
    hipStream_t st = (hipStream_t) c->stream;
    RSlot &q = s.rs[0];
    uint16_t *X = nullptr;
    float *D = nullptr;
    PAO_HIP(hipMalloc((void **) &X, (size_t) TILE * 64 * 2), "init_hip", c->name, c->T);
    PAO_HIP(hipMalloc((void **) &D, (size_t) TILE * 64 * 4), "init_hip", c->name, c->T);
    PAO_HIP(hipMemset(X, 0, (size_t) TILE * 64 * 2), "init_hip", c->name, c->T);
    PAO_HIP(hipMemset(q.C, 0, C_BYTES), "init_hip", c->name, c->T);
    const uint16_t inf16 = 0x7c00, nan_bf = 0x7fc0, zero16 = 0;
    for (int round = 0; round < 4; ++round) {
        const bool bad = round < 3;
        PAO_HIP(hipMemcpy(X, bad ? &inf16 : &zero16, 2, hipMemcpyHostToDevice), "init_hip", c->name, c->T);
        PAO_HIP(hipMemcpy(q.C, bad ? &nan_bf : &zero16, 2, hipMemcpyHostToDevice), "init_hip", c->name, c->T);
        __atomic_store_n(&q.flh[0], 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&q.flh[1], 0u, __ATOMIC_RELEASE);
        PAO_HIP(pao_npu_pack_chk(X, 64, TILE, TILE, 64, q.A, BIT_IN, q.fld, st), "init_hip", c->name, c->T);
        PAO_HIP(pao_npu_unpack_chk(q.C, TILE, 64, TILE, D, BIT_OUT, q.fld + 1, nullptr, st), "init_hip", c->name, c->T);
        PAO_HIP(hipEventRecord(q.ev, st), "init_hip", c->name, c->T);
        PAO_HIP(hipEventSynchronize(q.ev), "init_hip", c->name, c->T);
        const unsigned a = __atomic_load_n(&q.flh[0], __ATOMIC_ACQUIRE), cc = __atomic_load_n(&q.flh[1], __ATOMIC_ACQUIRE);
        const bool ok = bad ? ((a & BIT_IN) != 0 && (cc & BIT_OUT) != 0) : (a == 0 && cc == 0);
        if (!ok)
            stop("init_async", c->name, c->T, "glue flag self-test round " + std::to_string(round) + " (bad " + std::to_string((int) bad) +
                 "): host words A " + std::to_string(a) + " C " + std::to_string(cc) + "; PAOAI_NPU_GLUE=0 runs the E3 path", false);
    }
    if (paoai_p2_pack_f32()) {
        float *XF = nullptr;
        PAO_HIP(hipMalloc((void **) &XF, (size_t) TILE * 64 * sizeof(float)), "init_hip", c->name, c->T);
        PAO_HIP(hipMemset(XF, 0, (size_t) TILE * 64 * sizeof(float)), "init_hip", c->name, c->T);
        const float f_over = 70000.0f, f_zero = 0.0f;
        for (int round = 0; round < 2; ++round) {
            const bool bad = round == 0;
            PAO_HIP(hipMemcpy(XF, bad ? &f_over : &f_zero, sizeof(float), hipMemcpyHostToDevice), "init_hip", c->name, c->T);
            __atomic_store_n(&q.flh[0], 0u, __ATOMIC_RELEASE);
            PAO_HIP(pao_npu_pack_chk_f32(XF, 64, TILE, TILE, 64, q.A, BIT_IN, q.fld, st), "init_hip", c->name, c->T);
            PAO_HIP(hipEventRecord(q.ev, st), "init_hip", c->name, c->T);
            PAO_HIP(hipEventSynchronize(q.ev), "init_hip", c->name, c->T);
            const unsigned a = __atomic_load_n(&q.flh[0], __ATOMIC_ACQUIRE);
            const bool ok = bad ? ((a & BIT_IN) != 0) : (a == 0);
            if (!ok)
                stop("init_async", c->name, c->T, "glue F32 flag self-test round " + std::to_string(round) + " (bad " +
                     std::to_string((int) bad) + "): host word A " + std::to_string(a), false);
        }
        (void) hipFree(XF);
    }
    __atomic_store_n(&q.flh[0], 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&q.flh[1], 0u, __ATOMIC_RELEASE);
    (void) hipFree(X);
    (void) hipFree(D);
}

void init(const PaoNpuCall *c) {
    State &s = S();
    s.unified = unified_env_on();
    const char *as = getenv("PAOAI_NPU_ASYNC");
    if (as && strcmp(as, "1") == 0) s.async = true;
    else if (as) fprintf(stderr, "npu-detail: PAOAI_NPU_ASYNC must be exactly 1 (got \"%s\"); sync mode\n", as);
    const char *g = getenv("GGML_CUDA_DISABLE_GRAPHS");
    const bool graphs_ok = (g && strcmp(g, "1") == 0) || s.unified;
    if (s.async) {
        if (!graphs_ok) stop("init_async", c->name, c->T, "PAOAI_NPU_ASYNC=1 needs GGML_CUDA_DISABLE_GRAPHS=1 (or PAOAI_NPU_UNIFIED=1)", false);
        if (getenv("GGML_CUDA_GRAPH_OPT")) stop("init_async", c->name, c->T, "PAOAI_NPU_ASYNC=1 needs GGML_CUDA_GRAPH_OPT unset", false);
        for (const char *n : {"PAOAI_L4_Q", "PAOAI_L4_C"}) {   // L4 acts on the node walk ahead of the before-node check
            const char *v = getenv(n);
            if (v && strcmp(v, "1") == 0) stop("init_async", c->name, c->T, std::string("PAOAI_NPU_ASYNC=1 needs ") + n + " unset", false);
        }
    }
    if (!graphs_ok) stop("init_graphs", c->name, c->T, "GGML_CUDA_DISABLE_GRAPHS must be exactly 1 (or PAOAI_NPU_UNIFIED=1)", false);
    if (getenv("GGML_CUDA_GRAPH_OPT")) stop("init_graphs", c->name, c->T, "GGML_CUDA_GRAPH_OPT must be unset", false);
    const char *dir = getenv("PAOAI_NPU_DIR");
    if (!dir || !dir[0]) stop("init_xrt", c->name, c->T, "PAOAI_NPU_DIR is not set", false);
    const std::string d = dir, xp = d + "/e1.xclbin";
    std::string sha16;
    {
        std::ifstream f(xp, std::ios::binary);
        if (!f) stop("init_xrt", c->name, c->T, "cannot read " + xp, false);
        const std::vector<char> v((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        sha16 = e1_sha(v.data(), v.size()).substr(0, 16);
    }
    if (s.npu.open(xp) != E1_OK) stop("init_xrt", c->name, c->T, "open: " + s.npu.last_error(), false);
    int nk = 0;
    const Kind *KDS = active_kinds(&nk);
    const int smax = active_slots_max();
    std::vector<const char *> added_insts;
    for (int k = 0; k < nk; ++k) {
        if (!kind_enabled(k)) continue;
        bool seen = false;
        for (const char *p : added_insts) if (strcmp(p, KDS[k].insts) == 0) seen = true;
        if (seen) continue;
        added_insts.push_back(KDS[k].insts);
        const E1Shape sh{KDS[k].insts, TILE, KDS[k].K, KDS[k].N};
        if (s.npu.add_shape(sh, d + "/insts/" + KDS[k].insts + ".insts.bin") != E1_OK)
            stop("init_xrt", c->name, c->T, std::string("add_shape ") + KDS[k].insts + ": " + s.npu.last_error(), false);
    }
    PAO_HIP(hipMalloc((void **) &s.flag, 4096), "init_hip", c->name, c->T);
    PAO_HIP(hipMemset(s.flag, 0, 4096), "init_hip", c->name, c->T);
    if (!s.async) {
        const char *pe = getenv("PAOAI_NPU_PIPE");
        if (pe && strcmp(pe, "1") == 0) stop("init_async", c->name, c->T, "PAOAI_NPU_PIPE=1 needs PAOAI_NPU_ASYNC=1", false);
        if (pe && pe[0] && strcmp(pe, "0") != 0) stop("init_async", c->name, c->T, std::string("PAOAI_NPU_PIPE must be 0 or 1 (got \"") + pe + "\")", false);
        PAO_HIP(hipMalloc((void **) &s.A, A_BYTES), "init_hip", c->name, c->T);
        PAO_HIP(hipMalloc((void **) &s.C, C_BYTES), "init_hip", c->name, c->T);
        if ((s.hA = s.npu.import(s.A, A_BYTES)) < 0) stop("init_xrt", c->name, c->T, "import A: " + s.npu.last_error(), false);
        if ((s.hC = s.npu.import(s.C, C_BYTES)) < 0) stop("init_xrt", c->name, c->T, "import C: " + s.npu.last_error(), false);
    } else {
        s.ring = (fn_profile_on() || profile_35b_on() || profile_inkling2_on()) ? 32 : RING;
        if (const char *r = getenv("PAOAI_NPU_RING"); r && r[0]) {
            const int rv = atoi(r);
            if (rv >= 1 && rv <= 128) s.ring = rv;
        }
#ifdef PAO_NPU_DESK_PLANTS
        if (const char *r = getenv("E3_DESK_RING")) s.ring = atoi(r);
        s.plant_skip = getenv("E3_DESK_SKIP_RING_WAIT") != nullptr;
#endif
        if (s.ring < 1 || s.ring > 512) stop("init_async", c->name, c->T, "ring " + std::to_string(s.ring), false);
        {   // E4 I5 stage A switch
            const char *ge = getenv("PAOAI_NPU_GLUE");
            if (!ge || strcmp(ge, "1") == 0) s.glue = true;
            else if (strcmp(ge, "0") == 0) s.glue = false;
            else stop("init_async", c->name, c->T, std::string("PAOAI_NPU_GLUE must be 0 or 1 (got \"") + ge + "\")", false);
#ifdef PAO_NPU_DESK_PLANTS
            if (const char *pl = getenv("E4_DESK_PLANT")) s.plant4 = pl;
            if (const char *p7 = getenv("P7_DESK_PLANT")) s.plant7 = p7;
#endif
        }
        {   // Phase 7 P7-L3: PAOAI_NPU_PIPE=1 (unset or "0" = off)
            const char *pe = getenv("PAOAI_NPU_PIPE");
            if (pe && strcmp(pe, "1") == 0) {
                if (!s.glue) stop("init_async", c->name, c->T, "PAOAI_NPU_PIPE=1 needs PAOAI_NPU_GLUE on", false);
                s.pipe = true;
                fprintf(stderr, "PAOAI_NPU_PIPE=1: pooled xrt::run + prep_worker event pre-sync\n");
                fflush(stderr);
            } else if (pe && pe[0] && strcmp(pe, "0") != 0) {
                stop("init_async", c->name, c->T, std::string("PAOAI_NPU_PIPE must be 0 or 1 (got \"") + pe + "\")", false);
            }
        }
        {   // PH1: PAOAI_NPU_DEFER (unset or "0" = off: today's engine), PAOAI_NPU_DEFER_KINDS (1..7, default 7), POISON
            const char *de = getenv("PAOAI_NPU_DEFER");
            if (de && (strcmp(de, "1") == 0 || strcmp(de, "2") == 0)) {
                s.defer_dry = de[0] == '2';
                if (!s.glue) stop("init_async", c->name, c->T, "PAOAI_NPU_DEFER=1 needs PAOAI_NPU_GLUE on", false);
                s.defer_mask = 7;
                if (const char *dk = getenv("PAOAI_NPU_DEFER_KINDS")) {
                    char *end = nullptr;
                    const long v = strtol(dk, &end, 10);
                    if (!dk[0] || *end || v < 1 || v > 7)
                        stop("init_async", c->name, c->T, std::string("PAOAI_NPU_DEFER_KINDS must be 1..7 (got \"") + dk + "\")", false);
                    s.defer_mask = (int) v;
                }
                const char *dp = getenv("PAOAI_NPU_DEFER_POISON");
                s.defer_poison = dp && strcmp(dp, "1") == 0;
                fprintf(stderr, "npu-detail: defer on kinds %d poison %d dry %d\n", s.defer_mask, s.defer_poison ? 1 : 0, s.defer_dry ? 1 : 0);
            } else if (de && strcmp(de, "0") != 0) {
                stop("init_async", c->name, c->T, std::string("PAOAI_NPU_DEFER must be 0, 1 or 2 (got \"") + de + "\")", false);
            }
        }
        s.rs.resize(s.ring);
        PAO_HIP(hipMalloc((void **) &s.ring_fl, 4096), "ring", c->name, c->T);
        PAO_HIP(hipMemset(s.ring_fl, 0, 4096), "ring", c->name, c->T);
        if (s.glue) {   // E4 I5 A4: the flag page the kernels write and the worker reads in place (no copies, no memsets)
            PAO_HIP(hipHostMalloc((void **) &s.ring_flh, 4096, hipHostMallocMapped | hipHostMallocCoherent), "ring", c->name,
                    c->T);
            memset(s.ring_flh, 0, 4096);
            PAO_HIP(hipHostGetDevicePointer((void **) &s.ring_fld, s.ring_flh, 0), "ring", c->name, c->T);
        }
        for (int j = 0; j < s.ring; ++j) {
            RSlot &r = s.rs[j];
            r.fl = s.ring_fl + 2 * j;
            if (s.glue) {
                r.flh = s.ring_flh + 2 * j;
                r.fld = s.ring_fld + 2 * j;
            }
            PAO_HIP(hipMalloc((void **) &r.A, A_BYTES), "ring", c->name, c->T);
            PAO_HIP(hipMalloc((void **) &r.C, C_BYTES), "ring", c->name, c->T);
            if ((r.hA = s.npu.import(r.A, A_BYTES)) < 0) stop("ring", c->name, c->T, "import A " + std::to_string(j) + ": " + s.npu.last_error(), false);
            if ((r.hC = s.npu.import(r.C, C_BYTES)) < 0) stop("ring", c->name, c->T, "import C " + std::to_string(j) + ": " + s.npu.last_error(), false);
            PAO_HIP(hipEventCreateWithFlags(&r.ev, hipEventDisableTiming | hipEventReleaseToSystem), "ring", c->name, c->T);
        }
        PAO_HIP(hipStreamCreateWithFlags(&s.wst, hipStreamNonBlocking), "init_async", c->name, c->T);
    }

    size_t total = 0;
    int nslot = 0;
    for (int k = 0; k < nk; ++k) {
        if (!kind_enabled(k)) continue;
        s.base[k] = nslot;
        nslot += KDS[k].layers;
        total += (size_t) KDS[k].layers * slot_bytes(KDS[k]);
    }
    if (nslot != smax || smax == 0) stop("init_hip", c->name, c->T, "kind table has " + std::to_string(nslot) + " slots", false);
    s.slot_h.assign(smax, -1);
    s.slot_p.assign(smax, nullptr);
    s.arena_bytes = total;

    std::string why_a;
    bool ok_a = false;
    uint8_t *arena = nullptr;
    const hipError_t ea = hipMalloc((void **) &arena, total);
    if (ea != hipSuccess) {
        why_a = std::string("hipMalloc arena: ") + hipGetErrorString(ea);
    } else {
        const int h = s.npu.import(arena, total);
        if (h < 0) {
            why_a = "import arena: " + s.npu.last_error();
            (void) hipFree(arena);   // refused import: no XRT object refers to the arena
        } else {
            ok_a = true;
            size_t off = 0;
            for (int k = 0, i = 0; k < nk && ok_a; ++k) {
                if (!kind_enabled(k)) continue;
                for (int l = 0; l < KDS[k].layers; ++l, ++i) {
                    const int sh = s.npu.sub(h, off, slot_bytes(KDS[k]));
                    if (sh < 0) { ok_a = false; why_a = "sub " + std::to_string(i) + ": " + s.npu.last_error(); break; }
                    s.slot_h[i] = sh;
                    s.slot_p[i] = arena + off;
                    off += slot_bytes(KDS[k]);
                }
            }
        }
    }
    if (!ok_a) {
        fprintf(stderr, "npu-detail: variant a refused (%s); variant b, one buffer per slot\n", why_a.c_str());
        s.variant = 'b';
        for (int k = 0, i = 0; k < nk; ++k) {
            if (!kind_enabled(k)) continue;
            for (int l = 0; l < KDS[k].layers; ++l, ++i) {
                uint8_t *p = nullptr;
                PAO_HIP(hipMalloc((void **) &p, slot_bytes(KDS[k])), "init_hip", c->name, c->T);
                const int h = s.npu.import(p, slot_bytes(KDS[k]));
                if (h < 0) stop("init_xrt", c->name, c->T, "import slot " + std::to_string(i) + ": " + s.npu.last_error(), false);
                s.slot_h[i] = h;
                s.slot_p[i] = p;
            }
        }
    }
    time_kernels(s, c);
    if (s.async && s.glue) glue_flag_selftest(s, c);   // E4 I5 (review E4A-01)
    if (s.async) {
        try {
            if (s.pipe) {
                s.prep_worker = std::thread(prep_worker_main);
                s.prep_worker.detach();
            }
            s.worker = std::thread(worker_main);
            s.worker.detach();
        } catch (const std::exception &e) {
            stop("worker", c->name, c->T, std::string("std::thread: ") + e.what(), false);
        }
    }
    rlimit rl{};
    long long memlock_kb = -1;
    if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY) memlock_kb = (long long) (rl.rlim_cur / 1024);
    fprintf(stderr, "PaoAI NPU: init ok xclbin %s arena %zu slots_max %d variant %c fds %d memlock %lld mode %s ring %d"
            " glue %d unified %d\n", sha16.c_str(), s.arena_bytes, smax, s.variant, count_fds(), memlock_kb,
            s.async ? "async" : "sync", s.async ? s.ring : 0, s.glue ? 1 : 0, s.unified ? 1 : 0);
    fflush(stderr);
    s.inited = true;
    s.owner = c->owner;
    s.stream = (hipStream_t) c->stream;
}

}  // namespace

extern "C" int pao_npu_enabled(void) {
    static const int v = [] {
        const char *e = getenv("PAOAI_NPU");
        if (e && strcmp(e, "1") != 0) fprintf(stderr, "npu-detail: PAOAI_NPU must be exactly 1 (got \"%s\"); NPU off\n", e);
        return e && strcmp(e, "1") == 0 ? 1 : 0;
    }();
    return v;
}

extern "C" int pao_npu_unified_mode(void) {
    return unified_env_on() ? 1 : 0;
}

extern "C" int pao_npu_unified_min_t(void) {
    static const int v = [] {
        if (const char *e = getenv("PAOAI_NPU_MIN_T"); e && e[0]) {
            const int tv = atoi(e);
            if (tv >= 1) return tv;
        }
        return profile_inkling2_on() ? 512 : PAO_NPU_UNIFIED_MIN_T;
    }();
    return v;
}

extern "C" int pao_npu_will_take_kind(const char *name) {
    return (pao_npu_enabled() && kind_of(name) >= 0) ? 1 : 0;
}

extern "C" int pao_npu_pack_f32_supported(void) {
    if (!paoai_p2_pack_f32() || !pao_npu_enabled()) return 0;
    const State &s = S();
    if (s.inited) return (s.async && s.glue) ? 1 : 0;
    const char *as = getenv("PAOAI_NPU_ASYNC");
    const bool async = as && strcmp(as, "1") == 0;
    const char *ge = getenv("PAOAI_NPU_GLUE");
    const bool glue = !ge || strcmp(ge, "1") == 0;
    return (async && glue) ? 1 : 0;
}

extern "C" int pao_npu_take_core(const PaoNpuCall *c) {
    if (!pao_npu_enabled() || !c) return 0;
    State &s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.t_started) { s.t_started = true; s.t_first = clk::now(); }   // ms_wall starts at the first hook call
    const int k = kind_of(c->name);
    if (k < 0) { s.other_rf4++; return 0; }   // ssm_alpha, ssm_beta, ...: the GPU path, never an error
    const Kind &kd = active_kinds(nullptr)[k];
    const bool type_ok = (fn_profile_on() || profile_35b_on() || profile_inkling2_on()) ? (c->type == 8) : (c->type == 100 || c->type == 101);
    const void *xin = c->is_f32 ? (const void *) c->xf32 : c->xh;
    if (c->K != kd.K || c->M != kd.N_raw || !type_ok || c->T <= 0 || !c->w || !xin || !c->dst || !c->stream)
        stop("shape", c->name, c->T, "kind " + std::string(kd.shortname) + " wants K " + std::to_string(kd.K) + " N " +
             std::to_string(kd.N_raw) + "; got K " + std::to_string(c->K) + " M " + std::to_string(c->M) + " type " +
             std::to_string(c->type), false);
    if (!s.inited) init(c);
    if (s.ended) {
        s.owner = c->owner;
        s.stream = (hipStream_t) c->stream;
        s.ended = false;
        s.calls = 0;
        memset(s.kcount, 0, sizeof s.kcount);
        s.t512 = s.t384 = s.t128 = s.tother = s.declines = s.other_rf4 = 0;
        s.ms_npu = s.ms_pack = s.ms_unpack = s.ms_sync = 0;
        s.jobs = s.max_inflight = s.ring_waits = s.waits = s.starved = 0;
        s.ms_hostwait = s.ms_npu_busy = 0;
        memset(s.msk, 0, sizeof s.msk);
        s.pack_shared = 0;
        s.t_first = clk::now();
        s.t_started = true;
    }
    if (c->is_f32 && (!paoai_p2_pack_f32() || !s.async || !s.glue))
        stop("shape", c->name, c->T, "is_f32 requires PAOAI_P2_PACK_F32=1 with async+glue", false);
    if (c->owner != s.owner && !s.warned_owner) {
        fprintf(stderr, "npu-detail: a second CUDA backend context calls the hook (the end line is the first one's)\n");
        s.warned_owner = true;
    }
    hipStream_t st = (hipStream_t) c->stream;
    if (s.unified) {
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        PAO_HIP(hipStreamIsCapturing(st, &cap), "hip", c->name, c->T);
        if (cap != hipStreamCaptureStatusNone) {
            stop("capture", c->name, c->T, "PAOAI_NPU_UNIFIED=1: NPU called during active hipGraph capture", false);
        }
    }

    Slot *sl = nullptr;
    auto it = s.slots.find(c->w);
    if (it == s.slots.end()) {
        if (s.used[k] >= kd.layers)
            stop("slot", c->name, c->T, "kind " + std::string(kd.shortname) + " already has " + std::to_string(kd.layers) +
                 " tensors", false);
        const int i = s.base[k] + s.used[k]++;
        Slot n;
        n.name = c->name; n.kind = k; n.K = c->K; n.M = c->M; n.h = s.slot_h[i]; n.B = s.slot_p[i];
        E1ConvArgs a{};
        a.seg[0].data = (const uint8_t *) c->w; a.seg[0].type = c->type; a.seg[0].n0 = 0; a.seg[0].rows = kd.N_raw;
        a.nseg = 1; a.N = kd.N; a.K = c->K;
        const auto t0 = clk::now();
        PAO_HIP(e1_conv_b(&a, n.B, st), "hip", c->name, c->T);
        PAO_HIP(hipStreamSynchronize(st), "hip", c->name, c->T);
        const double conv_ms = ms_since(t0);
        s.ms_conv += conv_ms;
        sl = &(s.slots[c->w] = n);
        if (!s.first_done[k]) {
            fprintf(stderr, "PaoAI NPU: first %s T %d K %d N %d (pad %d) units %d conv_ms %.3f\n", kd.shortname, c->T, c->K,
                    kd.N_raw, kd.N, kd.N / 1024, conv_ms);
            fflush(stderr);
            s.first_done[k] = true;
        }
    } else {
        sl = &it->second;
        if (sl->name != c->name || sl->K != c->K || sl->M != c->M)
            stop("slot", c->name, c->T, "data pointer already holds " + sl->name, false);
    }

    const int K = c->K, N_pad = kd.N, N_raw = kd.N_raw;
    const void *x_key = c->is_f32 ? (const void *) c->xf32 : c->xh;
    for (int t0 = 0; t0 < c->T; t0 += TILE) {
        const int valid = c->T - t0 < TILE ? c->T - t0 : TILE;
        const uint16_t *x = c->is_f32 ? nullptr : (const uint16_t *) c->xh + (int64_t) t0 * K;
        const float *xf = c->is_f32 ? c->xf32 + (int64_t) t0 * K : nullptr;
        float *d = c->dst + (int64_t) t0 * N_raw;
        if (s.async && s.glue) {   // E4 I5 stage A: fused pack + check into a ring slot, or share a live packed A
            const unsigned long long gen = c->xgen;
            int as = -1;
            if (gen != 0) {   // A3: a live A packed from the same cache16/f32_gens entry, tile, rows, K, stream and dtype
                for (int i = 0; i < s.ring && as < 0; ++i) {
                    const RSlot &q = s.rs[i];
                    bool key = q.kgen == gen && q.kx == x_key && q.kt0 == t0 && q.kvalid == valid && q.kK == K &&
                               q.kst == st && q.kis_f32 == c->is_f32;
#ifdef PAO_NPU_DESK_PLANTS
                    if (s.plant4 == "key_bare") key = q.kx == x_key && q.kt0 == t0 && q.kvalid == valid && q.kK == K;   // PLANT
#endif
                    if (q.a_users > 0 && key) as = i;
                }
            }
            const bool owns = as < 0;
            if (!owns) {      // pin the shared A before any ring wait below can unpack its owner
                s.rs[as].a_users++;
                s.pack_shared++;
            }
            const int j = owns ? acquire_owner(s) : acquire_c(s);
            if (owns) as = j;
            RSlot &ra = s.rs[as], &r = s.rs[j];
            const auto p0 = clk::now();
            if (owns) {
                __atomic_store_n(&ra.flh[0], 0u, __ATOMIC_RELEASE);   // the A flag: cleared by its owner before its pack
                if (c->is_f32) {
                    PAO_HIP(pao_npu_pack_chk_f32(xf, K, valid, TILE, K, ra.A, BIT_IN, ra.fld, st), "hip", c->name, c->T);
                } else {
                    PAO_HIP(pao_npu_pack_chk(x, K, valid, TILE, K, ra.A, BIT_IN, ra.fld, st), "hip", c->name, c->T);
                }
                ra.kgen = gen; ra.kx = x_key; ra.kt0 = t0; ra.kvalid = valid; ra.kK = K; ra.kst = st;
                ra.kis_f32 = c->is_f32;
                ra.a_users++;
            }
            PAO_HIP(hipEventRecord(r.ev, st), "hip", c->name, c->T);
            s.ms_pack += ms_since(p0);
            Job *jb = new Job();
            jb->seq = s.jobs++; jb->kind = k; jb->slot = j; jb->hB = sl->h; jb->T = c->T; jb->valid = valid; jb->N = N_pad; jb->N_raw = N_raw;
            jb->name = c->name; jb->prev_name = r.last_name; jb->prev_T = r.last_T;
            jb->d = d; jb->bytes = (size_t) valid * N_raw * sizeof(float); jb->st = st; jb->tag = c->tag;
            jb->aslot = as; jb->owns_a = owns;
            r.last_name = c->name;
            r.last_T = c->T;
            r.users++;
            r.c_busy = true;
            s.inflight.push_back(jb);
            s.npend.store((int) (s.inflight.size() + s.dtab.size()));   // PH1: table entries count as pending
            if ((long long) s.inflight.size() > s.max_inflight) s.max_inflight = (long long) s.inflight.size();
            {
                std::lock_guard<std::mutex> lq(s.qm);
                s.q.push_back(jb);
            }
            s.cv_q.notify_one();
            continue;
        }
        if (s.async) {   // E3 part C: pack into a ring slot, queue the job, return with d pending
            const int j = acquire_slot(s);
            RSlot &r = s.rs[j];
            const auto p0 = clk::now();
            PAO_HIP(hipMemsetAsync(r.fl, 0, sizeof(unsigned), st), "hip", c->name, c->T);
            PAO_HIP(pao_npu_naninf(x, (int64_t) valid * K, 0, BIT_IN, r.fl, st), "hip", c->name, c->T);
            PAO_HIP(e1_pack_a_f16((const __half *) x, K, valid, TILE, K, r.A, st), "hip", c->name, c->T);
            PAO_HIP(hipEventRecord(r.ev, st), "hip", c->name, c->T);
            s.ms_pack += ms_since(p0);
            Job *jb = new Job();
            jb->seq = s.jobs++; jb->kind = k; jb->slot = j; jb->hB = sl->h; jb->T = c->T; jb->valid = valid; jb->N = N_pad; jb->N_raw = N_raw;
            jb->name = c->name; jb->prev_name = r.last_name; jb->prev_T = r.last_T;
            jb->d = d; jb->bytes = (size_t) valid * N_raw * sizeof(float); jb->st = st; jb->tag = c->tag;
            jb->aslot = j;
            r.last_name = c->name;
            r.last_T = c->T;
            r.users++;
            s.inflight.push_back(jb);
            s.npend.store((int) (s.inflight.size() + s.dtab.size()));   // PH1: table entries count as pending
            if ((long long) s.inflight.size() > s.max_inflight) s.max_inflight = (long long) s.inflight.size();
            {
                std::lock_guard<std::mutex> lq(s.qm);
                s.q.push_back(jb);
            }
            s.cv_q.notify_one();
            continue;
        }
        auto p0 = clk::now();
        PAO_HIP(pao_npu_naninf(x, (int64_t) valid * K, 0, BIT_IN, s.flag, st), "hip", c->name, c->T);
        PAO_HIP(e1_pack_a_f16((const __half *) x, K, valid, TILE, K, s.A, st), "hip", c->name, c->T);
        s.ms_pack += ms_since(p0);
        p0 = clk::now();
        PAO_HIP(hipStreamSynchronize(st), "hip", c->name, c->T);
        s.ms_sync += ms_since(p0);
        unsigned fl = 0;
        PAO_HIP(hipMemcpy(&fl, s.flag, sizeof fl, hipMemcpyDeviceToHost), "hip", c->name, c->T);
        if (fl & BIT_OUT) stop("nan_inf_out", s.prev_name.c_str(), s.prev_T, "", false);
        if (fl & BIT_IN) stop("nan_inf_in", c->name, c->T, "", false);
        double ms = 0;
        const E1Status r = s.npu.call(kd.insts, s.hA, sl->h, s.hC, TIMEOUT_MS, &ms);
        if (r == E1_TIMEOUT)
            stop("timeout", c->name, c->T, "state " + std::to_string(s.npu.last_state()) + " " + s.npu.last_error(), true);
        if (r != E1_OK)
            stop("xrt", c->name, c->T, "status " + std::to_string((int) r) + " state " + std::to_string(s.npu.last_state()) +
                 " " + s.npu.last_error(), r == E1_XRT);
        s.ms_npu += ms;
        s.msk[k] += ms;
        p0 = clk::now();
        PAO_HIP(e1_unpack_c(s.C, TILE, N_pad, valid, 0, N_raw, d, N_raw, st), "hip", c->name, c->T);
        PAO_HIP(pao_npu_naninf(s.C, (int64_t) valid * N_pad, 1, BIT_OUT, s.flag, st), "hip", c->name, c->T);
        s.ms_unpack += ms_since(p0);
        s.prev_name = c->name;
        s.prev_T = c->T;
    }
    s.calls++;
    s.kcount[k]++;
    if (c->T == 512) s.t512++;
    else if (c->T == 384) s.t384++;
    else if (c->T == 128) s.t128++;
    else s.tother++;
    return 1;
}

extern "C" int pao_npu_pending(void) { return S().npend.load(std::memory_order_relaxed); }

extern "C" void pao_npu_before_core(const void *const *ptr, const size_t *bytes, int n) {
    if (!pao_npu_enabled() || !ptr || !bytes || n <= 0) return;
    State &s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    if (s.inflight.empty()) return;
    std::vector<Job *> hit;
    for (Job *j : s.inflight) {
        const char *d0 = (const char *) j->d, *d1 = d0 + j->bytes;
        for (int i = 0; i < n; ++i) {
            if (!ptr[i] || !bytes[i]) continue;
            const char *a0 = (const char *) ptr[i], *a1 = a0 + bytes[i];
            if (a0 < d1 && d0 < a1) { hit.push_back(j); break; }
        }
    }
    for (Job *j : hit) {   // job order (inflight is in job order)
        if (j->dec == 1 && defer_job(s, j)) continue;   // PH1: the reader reads C itself
        unpack_job(s, j);
    }
}

extern "C" int pao_npu_hits_core(const void *const *ptr, const size_t *bytes, int n) {
    if (!pao_npu_enabled() || !ptr || !bytes || n <= 0) return 0;
    State &s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    int hits = 0;
    for (Job *j : s.inflight) {
        const char *d0 = (const char *) j->d, *d1 = d0 + j->bytes;
        for (int i = 0; i < n; ++i) {
            if (!ptr[i] || !bytes[i]) continue;
            const char *a0 = (const char *) ptr[i], *a1 = a0 + bytes[i];
            if (a0 < d1 && d0 < a1) { hits++; break; }
        }
    }
    return hits;
}

// ---- PH1 entry points (spec-ph1.md r1 section 3). All take S().mu; all are no-ops while the defer is off.
extern "C" int pao_npu_defer_mode(void) {
    const State &s = S();
    return (pao_npu_enabled() && s.inited && s.async && s.glue) ? s.defer_mask : 0;
}

extern "C" int pao_npu_defer_undecided(const void **tag, int *cls, int *single, int max) {
    if (!pao_npu_defer_mode() || !tag || !cls || !single || max <= 0) return 0;
    State &s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    int n = 0;
    for (Job *j : s.inflight) {
        if (j->dec != 0) continue;
        if (n == max) break;
        tag[n] = j->tag; cls[n] = defer_cls(j->kind); single[n] = (j->valid == j->T && j->T <= TILE) ? 1 : 0;
        ++n;
    }
    return n;
}

extern "C" void pao_npu_defer_decide(const void *tag, int yes, int site, int reader) {
    if (!pao_npu_defer_mode() || !tag) return;
    State &s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    for (Job *j : s.inflight)
        if (j->tag == tag && j->dec == 0) {
            j->dec = yes ? 1 : 2; j->site = site; j->reader = reader;
            const int cl = defer_cls(j->kind);
            (yes ? s.dec_yes : s.dec_no)[cl]++;
        }
}

extern "C" int pao_npu_defer_live(const void **d, int *cls, int *site, int *reader, int max) {
    if (!pao_npu_defer_mode()) return 0;
    State &s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    int n = 0;
    for (const DEnt &e : s.dtab) {
        if (n == max) break;
        if (d) d[n] = e.d;
        if (cls) cls[n] = e.cls;
        if (site) site[n] = e.site;
        if (reader) reader[n] = e.reader;
        ++n;
    }
    return n;
}

extern "C" int pao_npu_defer_get(const void *d, PaoNpuDefer *out) {
    if (!pao_npu_defer_mode() || !d || !out) return 0;
    State &s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    for (const DEnt &e : s.dtab) {
        if (e.d != d) continue;
        const RSlot &r = s.rs[e.slot];
        out->c16 = r.C; out->flag = r.fld + 1; out->bit = BIT_OUT; out->tag = e.tag; out->stream = (const void *) e.st;
        out->N = e.N; out->valid = e.valid; out->cls = e.cls; out->site = e.site; out->reader = e.reader;
        return 1;
    }
    return 0;
}

static void defer_drop(State &s, std::vector<DEnt>::iterator it) {
    s.rs[it->slot].c_busy = false;   // the C part is free once the kernel that reads it is on the stream (as unpack_job)
    s.dtab.erase(it);
    s.npend.store((int) (s.inflight.size() + s.dtab.size()));
}

extern "C" void pao_npu_defer_done(const void *d) {
    if (!pao_npu_defer_mode() || !d) return;
    State &s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    for (auto it = s.dtab.begin(); it != s.dtab.end(); ++it) {
        if (it->d != d) continue;
        s.defer_n[it->cls]++;
        defer_drop(s, it);
        return;
    }
    stop("defer", "-", 0, "pao_npu_defer_done for a dst with no live entry", false);
}

extern "C" void pao_npu_defer_materialize(const void *d) {
    if (!pao_npu_defer_mode() || !d) return;
    State &s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    for (auto it = s.dtab.begin(); it != s.dtab.end(); ++it) {
        if (it->d != d) continue;
        const RSlot &r = s.rs[it->slot];
        int vec = 0;
        const auto p0 = clk::now();
        PAO_HIP(pao_npu_unpack_chk_stride(r.C, TILE, it->N, it->N_raw, it->valid, it->d, BIT_OUT, r.fld + 1, &vec, it->st), "hip",
                it->name.c_str(), it->T);
        (vec ? s.unpack_vec : s.unpack_one)++;
        s.ms_unpack += ms_since(p0);
        s.defer_late++;
        defer_drop(s, it);
        return;
    }
}

static std::atomic<int> g_live_span_max{0};
static std::atomic<long long> g_live_span_n[18];
extern "C" void pao_npu_span_note(int nodes_to_skip) {
    if (nodes_to_skip <= 0) return;   // 0 = not fused, GGML_CUDA_FUSED_SELF (-1) = handled inside one op
    int m = g_live_span_max.load(std::memory_order_relaxed);
    while (nodes_to_skip > m && !g_live_span_max.compare_exchange_weak(m, nodes_to_skip)) {}
    g_live_span_n[nodes_to_skip > 17 ? 17 : nodes_to_skip].fetch_add(1, std::memory_order_relaxed);
}

extern "C" void pao_npu_drain_core(void) {
    if (!pao_npu_enabled()) return;
    State &s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    while (!s.inflight.empty()) unpack_job(s, s.inflight.front());
    if (!s.dtab.empty())   // PH1: a deferred dst whose reader never ran in this graph
        stop("defer", s.dtab.front().name.c_str(), s.dtab.front().T, "graph end with " + std::to_string(s.dtab.size()) +
             " deferred dst(s) never read (reader node " + std::to_string(s.dtab.front().reader) + ")", false);
}

extern "C" void pao_npu_end_core(const void *owner) {
    if (!pao_npu_enabled()) return;
    State &s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.inited || s.ended || owner != s.owner) return;
    s.ended = true;
    const long long pending_end = (long long) s.inflight.size();
    if (!s.dtab.empty())   // PH1
        stop("defer", s.dtab.front().name.c_str(), s.dtab.front().T, "end with deferred dst(s) never read", false);
    if (s.async) {   // drain in-flight jobs; workers stay detached across contexts
        while (!s.inflight.empty()) unpack_job(s, s.inflight.front());
    }
    PAO_HIP(hipStreamSynchronize(s.stream), "hip", s.prev_name.c_str(), s.prev_T);
    if (!s.async) {
        unsigned fl = 0;
        PAO_HIP(hipMemcpy(&fl, s.flag, sizeof fl, hipMemcpyDeviceToHost), "hip", s.prev_name.c_str(), s.prev_T);
        if (fl & BIT_OUT) stop("nan_inf_out", s.prev_name.c_str(), s.prev_T, "", false);
    } else if (!s.glue) {
        std::vector<unsigned> fl(2 * (size_t) s.ring, 0);
        PAO_HIP(hipMemcpy(fl.data(), s.ring_fl, fl.size() * sizeof(unsigned), hipMemcpyDeviceToHost), "hip", "-", 0);
        for (int j = 0; j < s.ring; ++j)
            if (fl[2 * j + 1] & BIT_OUT) stop("nan_inf_out", s.rs[j].last_name.c_str(), s.rs[j].last_T, "", false);
    } else {   // E4 I5: after the stream sync, one ReleaseToSystem event on the same stream, then read the words in place
        hipEvent_t ee = nullptr;
        PAO_HIP(hipEventCreateWithFlags(&ee, hipEventDisableTiming | hipEventReleaseToSystem), "hip", "-", 0);
        PAO_HIP(hipEventRecord(ee, s.stream), "hip", "-", 0);
        PAO_HIP(hipEventSynchronize(ee), "hip", "-", 0);
        (void) hipEventDestroy(ee);
        for (int j = 0; j < s.ring; ++j)
            if (__atomic_load_n(&s.rs[j].flh[1], __ATOMIC_ACQUIRE) & BIT_OUT)
                stop("nan_inf_out", s.rs[j].last_name.c_str(), s.rs[j].last_T, "", false);
    }
    const double ms_wall = ms_since(s.t_first);
    int nk = 0;
    const Kind *KDS = active_kinds(&nk);
    fprintf(stderr, "PaoAI NPU: end calls %lld", s.calls);
    for (int k = 0; k < nk; ++k) fprintf(stderr, " %s %lld", KDS[k].shortname, s.kcount[k]);
    fprintf(stderr, " t512 %lld t384 %lld t128 %lld tother %lld declines %lld other_rf4 %lld slots %zu ms_npu %.3f"
            " ms_pack %.3f ms_unpack %.3f ms_conv %.3f ms_sync %.3f", s.t512, s.t384, s.t128, s.tother, s.declines,
            s.other_rf4, s.slots.size(), s.ms_npu, s.ms_pack, s.ms_unpack, s.ms_conv, s.ms_sync);
    fprintf(stderr, " jobs %lld max_inflight %lld ring_waits %lld pending_end %lld ms_hostwait %.3f ms_npu_busy %.3f"
            " ms_wall %.3f waits %lld starved %lld kern_pack %.3f kern_unpack %.3f", s.jobs, s.max_inflight, s.ring_waits,
            pending_end, s.ms_hostwait, s.ms_npu_busy, ms_wall, s.waits, s.starved, s.kern_pack, s.kern_unpack);
    for (int k = 0; k < nk; ++k) fprintf(stderr, " msk_%s %.3f", KDS[k].shortname, s.msk[k]);
    fprintf(stderr, " pack_shared %lld", s.pack_shared);   // E4 I5: trailing pair (kv_pairs reads it; 0 when glue is off)
    fprintf(stderr, " defer_qkv %lld defer_z %lld defer_o %lld defer_skip %lld defer_late %lld defer_ring %lld max_table %lld\n",
            s.defer_n[1], s.defer_n[2], s.defer_n[3], s.defer_skip, s.defer_late, s.defer_ring, s.max_table);   // PH1
    if (s.defer_mask)   // PH1: the decisions per class (the dry run's D3 numbers)
        fprintf(stderr, "npu-detail: defer decisions qkv yes %lld no %lld z yes %lld no %lld o yes %lld no %lld other %lld dry %d\n",
                s.dec_yes[1], s.dec_no[1], s.dec_yes[2], s.dec_no[2], s.dec_yes[3], s.dec_no[3], s.dec_yes[0] + s.dec_no[0],
                s.defer_dry ? 1 : 0);
    {   // E3 live1: a separate line (the end line above keeps the format read_e3.py parses)
        const char *we = getenv("PAOAI_NPU_WIN");   // the effective window: the same parse and clamp as pao_npu_win() (paoai-npu-hook.cuh)
        const char *ex = getenv("PAOAI_NPU_WIN_EXACT");
        const bool exact_on = ex && ex[0] == '1' && !ex[1];
        int wv = (we && *we) ? atoi(we) : PAO_NPU_WIN_DEFAULT;
        wv = exact_on ? 0 : (wv < 0 ? 0 : (wv > 16 ? 16 : wv));
        fprintf(stderr, "PaoAI LIVE: win %d%s span_max %d spans", wv, exact_on ? "(exact)" : ((we && *we) ? "" : "(unset)"),
                g_live_span_max.load());
        for (int k = 1; k < 18; ++k) if (g_live_span_n[k].load()) fprintf(stderr, " %d:%lld", k, g_live_span_n[k].load());
        fprintf(stderr, " glue %d pipe %d unpack_vec %lld unpack_one %lld\n", s.glue ? 1 : 0, s.pipe ? 1 : 0,
                s.unpack_vec, s.unpack_one);
    }
    fflush(stderr);
}
