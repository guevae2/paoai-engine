// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// E1 NPU runner (spec-e1.md r1 section 3.2). See e1_npu.h. Own code (re-aimed from ns4/p1/p1probe.cpp).
#include "e1_npu.h"

#include <hip/hip_runtime.h>

#include "xrt/xrt_device.h"
#include "xrt/xrt_bo.h"
#include "xrt/xrt_kernel.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/experimental/xrt_xclbin.h"

#include <chrono>
#include <cstring>
#include <exception>
#include <fstream>
#include <iterator>

using clk = std::chrono::steady_clock;
static double ms_since(clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }

struct E1Inst { E1Shape s; xrt::bo bo; uint32_t nwords = 0; };
struct E1Buf { xrt::bo bo; size_t bytes = 0; bool host = false; bool imported = false; };
struct E1PooledRun {
  std::unique_ptr<xrt::run> run;
  int last_a = -1, last_b = -1, last_c = -1;
  bool in_use = false;
};
struct E1NpuImpl {
  bool opened = false;
  xrt::device dev; xrt::xclbin xb; xrt::uuid uuid; xrt::hw_context hw; xrt::kernel k; std::string kname;
  std::map<std::string, E1Inst> shapes;
  std::map<std::string, E1PooledRun> pooled;   // P7-L3: 1 persistent xrt::run per shape (never destroyed: no D-state teardown)
  std::vector<E1Buf> bufs;
  std::unique_ptr<xrt::run> last;      // the run of the last call (kept alive: no teardown)
  xrt::run * last_active = nullptr;    // non-owning alias of last or pooled entry currently in flight / timed out
  std::vector<std::unique_ptr<xrt::run>> keep;
  int state = 0; std::string err;
};

E1Npu::E1Npu() : p_(std::make_shared<E1NpuImpl>()) {}
std::string E1Npu::last_error() const { return p_->err; }
std::string E1Npu::kernel_name() const { return p_->kname; }
int E1Npu::last_state() const { return p_->state; }
size_t E1Npu::bytes(int h) const { return (h >= 0 && (size_t) h < p_->bufs.size()) ? p_->bufs[h].bytes : 0; }

E1Status E1Npu::open(const std::string &xclbin_path) {
  E1NpuImpl &q = *p_;
  if (q.opened) { q.err = "open twice"; return E1_BADARG; }
  try {
    q.dev = xrt::device(0);
    auto t0 = clk::now();
    q.xb = xrt::xclbin(xclbin_path);
    t_xclbin_ms = ms_since(t0);
    t0 = clk::now();
    q.dev.register_xclbin(q.xb);
    t_register_ms = ms_since(t0);
    q.uuid = q.xb.get_uuid();
    int found = 0;
    for (auto &kk : q.xb.get_kernels()) {
      std::string n = kk.get_name();
      if (n.rfind("MLIR_AIE", 0) == 0) {
        found++; q.kname = n;
        auto args = kk.get_args();
        if (args.size() >= 3) { arg0_bytes = args[0].get_size(); arg2_bytes = args[2].get_size(); }
      }
    }
    if (found != 1) { q.err = "need exactly one kernel name starting MLIR_AIE, found " + std::to_string(found); return E1_XRT; }
    t0 = clk::now();
    q.hw = xrt::hw_context(q.dev, q.uuid);
    t_ctx_ms = ms_since(t0);
    t0 = clk::now();
    q.k = xrt::kernel(q.hw, q.kname);
    t_kernel_ms = ms_since(t0);
  } catch (std::exception &e) { q.err = std::string("open: ") + e.what(); return E1_XRT; }
  q.opened = true;
  return E1_OK;
}

E1Status E1Npu::add_shape(const E1Shape &s, const std::string &insts_path) {
  E1NpuImpl &q = *p_;
  if (!q.opened) { q.err = "add_shape before open"; return E1_BADARG; }
  if (s.name.empty() || q.shapes.count(s.name) || s.M <= 0 || s.K <= 0 || s.N <= 0) { q.err = "bad shape " + s.name; return E1_BADARG; }
  std::ifstream f(insts_path, std::ios::binary);
  if (!f) { q.err = "cannot open " + insts_path; return E1_BADARG; }
  std::vector<uint8_t> v((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (v.empty() || v.size() % 4) { q.err = insts_path + ": not whole 32-bit words"; return E1_BADARG; }
  try {
    E1Inst in; in.s = s; in.nwords = (uint32_t) (v.size() / 4);
    in.bo = xrt::bo(q.dev, v.size(), xrt::bo::flags::cacheable, q.k.group_id(1));
    memcpy(in.bo.map<uint8_t *>(), v.data(), v.size());
    in.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    q.shapes[s.name] = in;
  } catch (std::exception &e) { q.err = std::string("add_shape ") + s.name + ": " + e.what(); return E1_XRT; }
  return E1_OK;
}

int E1Npu::import(void *hip_ptr, size_t n) {
  E1NpuImpl &q = *p_;
  if (!q.opened || !hip_ptr || n == 0 || n % 4096) { q.err = "import: bad argument"; return -1; }
  int fd = -1;
  hipError_t e = hipMemGetHandleForAddressRange(&fd, (hipDeviceptr_t) hip_ptr, n, hipMemRangeHandleTypeDmaBufFd, 0);
  if (e != hipSuccess || fd < 0) { (void) hipGetLastError(); q.err = std::string("hipMemGetHandleForAddressRange ") + hipGetErrorName(e); return -1; }
  E1Buf b; b.bytes = n; b.imported = true;
  try { b.bo = xrt::bo(q.dev, (xrt::bo::export_handle) fd); }
  catch (std::exception &ex) { q.err = std::string("xrt::bo import: ") + ex.what(); return -1; }
  try { b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE); }   // once at import (P1 m3 order for a new imported BO)
  catch (std::exception &ex) { q.err = std::string("import sync: ") + ex.what(); return -1; }
  q.bufs.push_back(b);
  return (int) q.bufs.size() - 1;
}

int E1Npu::host_bo(size_t n, int arg) {
  E1NpuImpl &q = *p_;
  if (!q.opened || n == 0 || arg < 3 || arg > 5) { q.err = "host_bo: bad argument"; return -1; }
  E1Buf b; b.bytes = n; b.host = true;
  try { b.bo = xrt::bo(q.dev, n, xrt::bo::flags::host_only, q.k.group_id(arg)); }
  catch (std::exception &ex) { q.err = std::string("host_bo: ") + ex.what(); return -1; }
  q.bufs.push_back(b);
  return (int) q.bufs.size() - 1;
}

void *E1Npu::host_map(int h) {
  E1NpuImpl &q = *p_;
  if (h < 0 || (size_t) h >= q.bufs.size() || !q.bufs[h].host) return nullptr;
  try { return q.bufs[h].bo.map<void *>(); } catch (std::exception &ex) { q.err = std::string("map: ") + ex.what(); return nullptr; }
}

E1Status E1Npu::host_sync(int h, bool to_device) {
  E1NpuImpl &q = *p_;
  if (h < 0 || (size_t) h >= q.bufs.size() || !q.bufs[h].host) { q.err = "host_sync: not a host BO"; return E1_BADARG; }
  try { q.bufs[h].bo.sync(to_device ? XCL_BO_SYNC_BO_TO_DEVICE : XCL_BO_SYNC_BO_FROM_DEVICE); }
  catch (std::exception &ex) { q.err = std::string("host_sync: ") + ex.what(); return E1_XRT; }
  return E1_OK;
}

int E1Npu::sub(int parent, size_t offset, size_t n) {
  E1NpuImpl &q = *p_;
  if (parent < 0 || (size_t) parent >= q.bufs.size() || !q.bufs[parent].imported || n == 0 ||
      offset % 4096 || n % 4096 || offset + n > q.bufs[parent].bytes) { q.err = "sub: bad argument"; return -1; }
  E1Buf b; b.bytes = n; b.imported = true;
  try { b.bo = xrt::bo(q.bufs[parent].bo, n, offset); }
  catch (std::exception &ex) { q.err = std::string("xrt::bo sub-buffer: ") + ex.what(); return -1; }
  q.bufs.push_back(b);
  return (int) q.bufs.size() - 1;
}

E1Status E1Npu::call(const std::string &shape, int a, int b, int c, int timeout_ms, double *ms_out) {
  E1NpuImpl &q = *p_;
  auto it = q.shapes.find(shape);
  const int nb = (int) q.bufs.size();
  if (it == q.shapes.end() || a < 0 || b < 0 || c < 0 || a >= nb || b >= nb || c >= nb || timeout_ms <= 0) {
    q.err = "call: bad argument"; return E1_BADARG;
  }
  const E1Shape &s = it->second.s;
  const size_t an = (size_t) s.M * s.K * 9 / 8, bn = (size_t) s.N * s.K * 9 / 8, cn = (size_t) s.M * s.N * 2;
  if (q.bufs[a].bytes < an || q.bufs[b].bytes < bn || q.bufs[c].bytes < cn) { q.err = "call: a buffer is smaller than the shape needs"; return E1_BADARG; }
  q.state = 0;
  std::unique_ptr<xrt::run> r;
  try {   // argument set-up only: nothing is submitted yet, so a refusal here is a reportable FAIL (spec 3.2), not a stop
    r.reset(new xrt::run(q.k));
    if (arg0_bytes == 8) r->set_arg(0, (uint64_t) 3); else r->set_arg(0, (uint32_t) 3);
    r->set_arg(1, it->second.bo);
    if (arg2_bytes == 8) r->set_arg(2, (uint64_t) it->second.nwords); else r->set_arg(2, (uint32_t) it->second.nwords);
    r->set_arg(3, q.bufs[a].bo); r->set_arg(4, q.bufs[b].bo); r->set_arg(5, q.bufs[c].bo);
  } catch (std::exception &e) { q.err = std::string("call set_arg: ") + e.what(); return E1_BADARG; }
  try {
    auto t0 = clk::now();
    q.last_active = r.get();
    r->start();
    ert_cmd_state st = r->wait(std::chrono::milliseconds(timeout_ms));
    if (ms_out) *ms_out = ms_since(t0);
    q.state = (int) st;
    if (q.last) q.keep.push_back(std::move(q.last));   // never destroyed: no teardown
    q.last = std::move(r);
    q.last_active = q.last.get();
    if (st == ERT_CMD_STATE_COMPLETED) return E1_OK;
    if (st == ERT_CMD_STATE_TIMEOUT || st == ERT_CMD_STATE_NORESPONSE) { q.err = "npu call timed out, state " + std::to_string((int) st); return E1_TIMEOUT; }
    q.err = "npu call ended in state " + std::to_string((int) st);
    return E1_XRT;
  } catch (std::exception &e) { q.err = std::string("call: ") + e.what(); return E1_XRT; }
}

E1Status E1Npu::call_pooled(const std::string &shape, int a, int b, int c, int timeout_ms, double *ms_out) {
  E1NpuImpl &q = *p_;
  auto it = q.shapes.find(shape);
  const int nb = (int) q.bufs.size();
  if (it == q.shapes.end() || a < 0 || b < 0 || c < 0 || a >= nb || b >= nb || c >= nb || timeout_ms <= 0) {
    q.err = "call_pooled: bad argument"; return E1_BADARG;
  }
  const E1Shape &s = it->second.s;
  const size_t an = (size_t) s.M * s.K * 9 / 8, bn = (size_t) s.N * s.K * 9 / 8, cn = (size_t) s.M * s.N * 2;
  if (q.bufs[a].bytes < an || q.bufs[b].bytes < bn || q.bufs[c].bytes < cn) { q.err = "call_pooled: buffer too small"; return E1_BADARG; }
  q.state = 0;
  E1PooledRun &pr = q.pooled[shape];
  if (pr.in_use) {
    q.err = "call_pooled: pooled xrt::run already in_use for " + shape;
    return E1_BADARG;
  }
  pr.in_use = true;
  try {
    if (!pr.run) {
      pr.run.reset(new xrt::run(q.k));
      if (arg0_bytes == 8) pr.run->set_arg(0, (uint64_t) 3); else pr.run->set_arg(0, (uint32_t) 3);
      pr.run->set_arg(1, it->second.bo);
      if (arg2_bytes == 8) pr.run->set_arg(2, (uint64_t) it->second.nwords); else pr.run->set_arg(2, (uint32_t) it->second.nwords);
    }
    if (pr.last_a != a) { pr.run->set_arg(3, q.bufs[a].bo); pr.last_a = a; }
    if (pr.last_b != b) { pr.run->set_arg(4, q.bufs[b].bo); pr.last_b = b; }
    if (pr.last_c != c) { pr.run->set_arg(5, q.bufs[c].bo); pr.last_c = c; }
  } catch (std::exception &e) {
    pr.in_use = false;
    q.err = std::string("call_pooled set_arg: ") + e.what();
    return E1_BADARG;
  }
  try {
    auto t0 = clk::now();
    q.last_active = pr.run.get();
    pr.run->start();
    ert_cmd_state st = pr.run->wait(std::chrono::milliseconds(timeout_ms));
    if (ms_out) *ms_out = ms_since(t0);
    q.state = (int) st;
    if (st == ERT_CMD_STATE_COMPLETED) {
      pr.in_use = false;
      return E1_OK;
    }
    if (st == ERT_CMD_STATE_TIMEOUT || st == ERT_CMD_STATE_NORESPONSE) { q.err = "npu call_pooled timed out, state " + std::to_string((int) st); return E1_TIMEOUT; }
    q.err = "npu call_pooled ended in state " + std::to_string((int) st);
    return E1_XRT;
  } catch (std::exception &e) {
    q.err = std::string("call_pooled: ") + e.what();
    return E1_XRT;
  }
}

E1Status E1Npu::abort_last(int *state_out) {
  E1NpuImpl &q = *p_;
  xrt::run * target = q.last_active ? q.last_active : q.last.get();
  if (!target) { q.err = "abort_last: no run"; return E1_BADARG; }
  try { int st = (int) target->abort(); if (state_out) *state_out = st; }
  catch (std::exception &e) { q.err = std::string("abort: ") + e.what(); return E1_XRT; }
  return E1_OK;
}
