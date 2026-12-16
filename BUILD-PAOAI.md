# PaoAI `engine-35b` (`v2.3.0-35b`) — AMD Strix Halo (`gfx1151`) Inference Engine

> Part of [`guevae2/paoai-engine`](https://github.com/guevae2/paoai-engine) (see the [`main`](https://github.com/guevae2/paoai-engine/tree/main) branch for all 4 engine branches, container launcher, runtime profiles, retained-PM4 patch, and full third-party license texts).

- **Target Model Family:** [Qwen4-35B-A3B (PaoAI STRIX v2, Q4/Q5/Q6/Q8-2.0 + v1 back-compat)](https://huggingface.co/PaoAI/Qwen4-35B-A3B-PaoAI-STRIX-GGUF)
- **Prebuilt Container:** `ghcr.io/guevae2/paoai-engine:2.3.0`
- **NPU Mode:** OFF (GPU-only default; optional opt-in via -DGGML_PAO_NPU=ON and PAOAI_NPU=1)
- **Upstream Base README:** [`README-strix-llama.cpp.md`](README-strix-llama.cpp.md)

## Key Engine Optimizations
- `gfx1151` Q8_0 KV & F16 KV sparse-attention (`QSA`) prefill/decode kernels (`1,048,576`-token native context)
- Wave32 lockstep `MMID` scatter, split-`qkvz` + zero-spill `HyperConn`, grouped `T=2..16` routed MoE (`MMVQ`/`MMQ`), fused `10+5`-bit `u16` indexer top-512
- Built-in `1207` MTP adaptive early-stop speculative decoding (zero sidecar) + native `DFlash2` burst drafting with `0.000000` probabilistic-draft drift
- Load-time `IQ4_NL` draft-head & `Q4_K` MTP compression + shared `PaoAI-PLE` (`--ple`) shard support

## Prerequisites
- Linux on AMD Strix Halo (`gfx1151` / Ryzen AI Max+ 395)
- ROCm SDK for `gfx1151` (tested with AMD TheRock `10.0.0` `therock-dist-linux-gfx1151-10.0.0.tar.gz`)
- `cmake`, `make` (or `ninja`), `clang++` / `hipcc` (bundled with TheRock)
- Optional for `PAOAI_PM4=1`: patch `ROCm/rocm-systems` (`0fa7c6c1eb`) with [`patches/rocm-d1-pm4.patch`](https://github.com/guevae2/paoai-engine/blob/main/patches/rocm-d1-pm4.patch) from `main`
- Optional for `PAOAI_NPU=1`: AMD XRT (`libxrt_coreutil.so.2`) + `libuuid`

## 1. Build (GPU-Only — Recommended Default, No XRT Required)

```bash
export ROCM_PATH=/path/to/therock-10.0.0
export PATH="$ROCM_PATH/bin:$PATH"

cmake -S . -B build -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 -DAMDGPU_TARGETS=gfx1151 \
  -DGGML_HIP_GRAPHS=ON -DGGML_HIP_NO_VMM=ON -DGGML_HIP_MMQ_MFMA=ON -DGGML_HIP_RCCL=OFF \
  -DGGML_HIP_FA_CUMODE=OFF -DGGML_HIP_FA_RESCALE_VOTE=ON \
  -DGGML_VULKAN=OFF -DGGML_NATIVE=OFF -DGGML_PAO_NPU=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
  -DCMAKE_C_FLAGS="-march=znver5" -DCMAKE_CXX_FLAGS="-march=znver5"

cmake --build build --parallel "$(nproc)" --target llama-server llama-bench
```

## 2. Optional Build with AMD XDNA2 NPU Support (`-DGGML_PAO_NPU=ON`)

The bundled Apache-2.0 XRT 2.27 header shim lives in [`paoai-xrt/`](paoai-xrt/). On a Linux host with AMD XRT installed under `/opt/xilinx/xrt`:

```bash
cmake -S . -B build-npu -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 -DAMDGPU_TARGETS=gfx1151 \
  -DGGML_HIP_GRAPHS=ON -DGGML_HIP_NO_VMM=ON -DGGML_HIP_MMQ_MFMA=ON -DGGML_HIP_RCCL=OFF \
  -DGGML_HIP_FA_CUMODE=OFF -DGGML_HIP_FA_RESCALE_VOTE=ON \
  -DGGML_VULKAN=OFF -DGGML_NATIVE=OFF -DGGML_PAO_NPU=ON \
  -DPAO_NPU_XRT_INC="$PWD/paoai-xrt/xrt-include" \
  -DPAO_NPU_XRT_GEN="$PWD/paoai-xrt/xrt-include-gen" \
  -DPAO_NPU_SHIM="$PWD/paoai-xrt/shim" \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
  -DCMAKE_C_FLAGS="-march=znver5" -DCMAKE_CXX_FLAGS="-march=znver5"

cmake --build build-npu --parallel "$(nproc)" --target llama-server llama-bench
```

## Runtime Flags & Container Launcher
Exact tested runtime environment variables and CLI arguments for every model are documented in [`launcher/profiles.json`](https://github.com/guevae2/paoai-engine/blob/main/launcher/profiles.json) on the `main` branch.

## License & Notices
MIT License (see [`LICENSE`](LICENSE)). Incorporates upstream code from [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp), [`halo-box/strix-llama.cpp`](https://github.com/halo-box/strix-llama.cpp) (`pwilkin` / `ilintar` & [`gaetan-puleo` PR #91](https://github.com/halo-box/strix-llama.cpp/pull/91)), [`Nathanw1014/llama.cpp`](https://github.com/Nathanw1014/llama.cpp), and `ROCmFPX` ([`charlie12345/ROCmFPX`](https://github.com/charlie12345/ROCmFPX) & [`ciru-ai/ROCmFPX`](https://github.com/ciru-ai/ROCmFPX)); see [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md) and [`NOTICE`](NOTICE).
