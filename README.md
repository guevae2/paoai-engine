# PaoAI Engine (`v2.3.0`) — Open-Source Inference Engines for AMD Strix Halo (`gfx1151`)

Open-source `llama.cpp`-based HIP (`gfx1151`) & optional AMD XDNA2 NPU inference engines, runtime launcher, and retained-PM4 HIP graph patch powering all **PaoAI STRIX** models on Linux AMD Strix Halo (Ryzen AI Max+ 395, `32 GB` / `64 GB` / `128 GB`).

> **Scope note:** This repository open-sources the **inference engines, kernels, PM4 runtime patch, and container launcher** under the MIT License (with full third-party notices). PaoAI's offline Hessian quantization solver and model-specific STRIX recipe pipeline remain separate.

---

## Engine Branches (One Clean Source Branch per Model Family)

Each model family ships on its own dedicated, build-ready source branch (exact code compiled into `ghcr.io/guevae2/paoai-engine:2.3.0`):

| Branch | Tag | Model Family | Default Accelerator | Model Card (Hugging Face) |
|---|---|---|---|---|
| **[`engine-35b`](https://github.com/guevae2/paoai-engine/tree/engine-35b)** | `v2.3.0-35b` | **Qwen4-35B-A3B v2** (`Q4`–`Q8-2.0` + v1 back-compat) | GPU (`gfx1151`, `Q8_0` KV, `1M` ctx, built-in `1207` MTP + `DFlash2`) | [PaoAI/Qwen4-35B-A3B-PaoAI-STRIX-GGUF](https://huggingface.co/PaoAI/Qwen4-35B-A3B-PaoAI-STRIX-GGUF) |
| **[`engine-inkling2`](https://github.com/guevae2/paoai-engine/tree/engine-inkling2)** | `v2.3.0-inkling2` | **Inkling-2-Mini** (`NVFP4-1.0` / `Q3-1.0`) | GPU (`gfx1151`, `DFlash2` / `DSpark`, `256K` ctx) | [PaoAI/Inkling-2-Mini-PaoAI-STRIX-GGUF](https://huggingface.co/PaoAI/Inkling-2-Mini-PaoAI-STRIX-GGUF) |
| **[`engine-fn2`](https://github.com/guevae2/paoai-engine/tree/engine-fn2)** | `v2.3.0-fn2` | **Qwen3.8-Flash-Next 2.0** (`Q4-2.0`) | GPU + XDNA2 NPU (`PAOAI_NPU=1`, `256K` ctx) | [PaoAI/Qwen3.8-Flash-Next-PaoAI-STRIX-GGUF-2.0](https://huggingface.co/PaoAI/Qwen3.8-Flash-Next-PaoAI-STRIX-GGUF-2.0) |
| **[`engine-27b`](https://github.com/guevae2/paoai-engine/tree/engine-27b)** | `v2.3.0-27b` | **Qwen3.8-27B** (`Q4-1.1` / `ROCmFP4`) | GPU + XDNA2 NPU (`PAOAI_NPU=1`, `ROCmFP4` fused FFN) | [PaoAI/Qwen3.8-27B-PaoAI-STRIX-GGUF](https://huggingface.co/PaoAI/Qwen3.8-27B-PaoAI-STRIX-GGUF) |

---

## What's on `main`

- **`launcher/paoai`, `launcher/profiles.json` & `launcher/profiles.sh`** — The unified CLI launcher (`doctor`, `verify`, `serve`, `--dry-run`, `list`, `version`) and exact tested runtime flags/env presets for all models.
- **`patches/rocm-d1-pm4.patch`** — Clean retained-PM4 HIP graph dispatch patch (`PAOAI_PM4=1`) against upstream `ROCm/rocm-systems@0fa7c6c1eb` for `gfx1151`.
- **`assets/draft-vocab-v2-65536.bin`** — 65K token shortlist vocabulary IDs for MTP/DFlash2 drafting.
- **`assets/npu/`** — Optional XDNA2 NPU `e1.xclbin` and `.insts.bin` instruction binaries (compiled via AMD `mlir-aie`, Apache-2.0 with LLVM-exception).
- **`LICENSE`, `NOTICE`, `THIRD-PARTY-NOTICES.md`, `licenses/texts/`** — Complete upstream licensing and attribution records.

---

## Quick Start: Prebuilt Container (`ghcr.io/guevae2/paoai-engine:2.3.0`)

```bash
podman pull ghcr.io/guevae2/paoai-engine:2.3.0

podman run --rm -it \
  --device /dev/kfd --device /dev/dri --device /dev/accel \
  --group-add keep-groups --ipc=host --ulimit memlock=-1:-1 \
  -v ~/paoai-models:/models:ro,z \
  -p 127.0.0.1:8080:8080 \
  ghcr.io/guevae2/paoai-engine:2.3.0
```

## Quick Start: Build Any Engine from Source

```bash
# Example: build Qwen4-35B-A3B v2 engine
git clone --branch engine-35b --single-branch https://github.com/guevae2/paoai-engine.git paoai-engine-35b
cd paoai-engine-35b
# See README.md (and BUILD-PAOAI.md) in each branch for exact GPU-only and optional XRT NPU CMake flags
```

---

## Credits & Third-Party Notices

This project builds on outstanding open-source work from the community:

- **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** (MIT) — Core inference framework, speculative decoding (incl. PR #27694 probabilistic-draft verification), and WebUI
- **[`halo-box/strix-llama.cpp`](https://github.com/halo-box/strix-llama.cpp)** (`pwilkin` / `ilintar`, plus [`gaetan-puleo` PR #91](https://github.com/halo-box/strix-llama.cpp/pull/91), MIT) — Strix Halo `gfx1151` HIP optimizations, Qwen4 sparse-attention prefill base, and TheRock build tooling
- **[`Nathanw1014/llama.cpp`](https://github.com/Nathanw1014/llama.cpp)** (MIT) — Upstream `llama.cpp` fork contributions
- **`ROCmFPX`** ([`charlie12345/ROCmFPX`](https://github.com/charlie12345/ROCmFPX) & [`ciru-ai/ROCmFPX`](https://github.com/ciru-ai/ROCmFPX), MIT) — `ROCmFP4` format/loader integrated into `engine-27b`
- **[`Redline`](https://github.com/Kaden-Schutt/redline)** (`Kaden Schutt`, Apache-2.0 — see [`NOTICE`](NOTICE)) — Retained PM4 capture/replay design and GFX11 encoder ported into `patches/rocm-d1-pm4.patch`
- **AMD ROCm / TheRock / XRT / `mlir-aie`** (MIT / NCSA / Apache-2.0) — GPU and XDNA2 NPU runtime and compiler toolchains

See [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md) and [`NOTICE`](NOTICE) for full license texts and attribution details.
