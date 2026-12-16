// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// E1 NPU runner, public API (spec-e1.md r1 section 3.2). Own code; it re-aims the planner's landed P1 probe
// (ns4/p1/p1probe.cpp: load_xclbin 193-216, make_ctx 217-231, make_run 232-239, npu_call 240-256, view_new 304-319)
// from "one hw_context per shape" to "one hw_context, one instr BO per shape". Uses only the public XRT 2.27 C++ API
// headers (p1/xrt-include, commit 06c43a7f) and the HIP runtime API.
//
// Rules carried from P1/NS3: no bo.sync per call on imported (hip2xrt) BOs (P1 m2/m3 SEES); a call that does not
// complete in time is NOT aborted here: call() returns E1_TIMEOUT, the caller writes its FAIL line to disk, then calls
// abort_last(), then _exit (p1probe.cpp:248-250 order). No teardown of device objects anywhere (NS3 D-state lesson).
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

struct E1Shape { std::string name; int M, K, N; };   // d1 512,5120,10240; out 512,6144,5120;
                                                       // in_lin 512,5120,16384; in_att 512,5120,14336
enum E1Status { E1_OK = 0, E1_BADARG, E1_XRT, E1_TIMEOUT, E1_HIP };

struct E1NpuImpl;
class E1Npu {
 public:
  E1Npu();
  E1Status open(const std::string &xclbin_path);                        // device 0, register, ONE hw_context
  E1Status add_shape(const E1Shape &s, const std::string &insts_path);   // instr BO (cacheable, group_id(1)) + 1 sync
  int import(void *hip_ptr, size_t bytes);                               // hip2xrt; bytes % 4096 == 0; -1 on failure
  int host_bo(size_t bytes, int arg);                                    // XRT host_only BO in group_id(arg) (t1h)
  void *host_map(int h);                                                 // CPU map of a host_bo (nullptr otherwise)
  E1Status host_sync(int h, bool to_device);                             // bo.sync for host_bo only (t1h, P1 m0 path)
  int sub(int parent, size_t offset, size_t bytes);                      // sub-buffer of an imported BO; -1 if refused
  size_t bytes(int h) const;
  E1Status call(const std::string &shape, int a, int b, int c, int timeout_ms, double *ms_out);
  E1Status call_pooled(const std::string &shape, int a, int b, int c, int timeout_ms, double *ms_out);
  E1Status abort_last(int *state_out);                                   // only after the FAIL line is on disk
  int last_state() const;                                                // ert_cmd_state of the last call
  std::string last_error() const;
  // what open() saw (for the t0 line)
  std::string kernel_name() const;
  double t_xclbin_ms = 0, t_register_ms = 0, t_ctx_ms = 0, t_kernel_ms = 0;
  size_t arg0_bytes = 8, arg2_bytes = 4;
 private:
  std::shared_ptr<E1NpuImpl> p_;
};
