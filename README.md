<div align="center">

# Agent-Venus-125BA6B-NVFP4 · HyperFlare Build & Serve Pack (GB10)

**Reproducible zero-copy snapshot prep, minimal patches, and production serve recipes for [`wzy2786/Agent-Venus-125BA6B-NVFP4`](https://huggingface.co/wzy2786/Agent-Venus-125BA6B-NVFP4) on NVIDIA GB10 (`SM121`, Linux ARM64).**  
**`78.28 tok/s` C1 Code · `50.40 tok/s` C1 Math (Think) · `215.56 tok/s` C6 Aggregate · `256K` Context × `6` Concurrency**

[![Precompiled Core](https://img.shields.io/badge/Hugging_Face-Precompiled_Core_(gb10)-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/OctoNodeAI/Agent-Venus-125BA6B-NVFP4-DFlash2-FLARE)
[![Platform](https://img.shields.io/badge/Platform-NVIDIA_GB10_(SM121)-76B900?style=flat-square&logo=nvidia&logoColor=white)](#prerequisites)
[![Runtime](https://img.shields.io/badge/HyperFlare-v0.8.0-090D16?style=flat-square)](https://github.com/NVIDIA/hyperflare-inference)
[![C1 Code](https://img.shields.io/badge/C1_Code-78.28_tok%2Fs-087DFF?style=flat-square)](#benchmarks-gb10-tp1)
[![C6 Code](https://img.shields.io/badge/C6_Code-215.56_tok%2Fs_agg-0055FF?style=flat-square)](#benchmarks-gb10-tp1)
[![Signed](https://img.shields.io/badge/Signed-OctoNodeAI_Ed25519-10B981?style=flat-square)](https://huggingface.co/OctoNodeAI/Agent-Venus-125BA6B-NVFP4-DFlash2-FLARE)
[![Scripts License](https://img.shields.io/badge/Scripts-Apache_2.0-087DFF?style=flat-square)](LICENSE)
[![Model License](https://img.shields.io/badge/Model-Qwen_Community_1.0-F59E0B?style=flat-square)](NOTICE)

[Quick Pull](#quick-pull-no-build-required) · [Why This Workflow](#why-this-workflow-is-needed) · [Build from Source](#build-from-source) · [Serve Recipes](#direct-flare-run-serve-recipe) · [Benchmarks](#benchmarks-gb10-tp1) · [中文说明](#中文说明)

</div>

---

## Quick Pull (No Build Required)

Already running `flare-inference >= v0.8.0` on **NVIDIA GB10 (`SM121`)**? Pull the precompiled, production-signed core directly from Hugging Face:

```bash
flare models search OctoNodeAI
flare download OctoNodeAI/Agent-Venus-125BA6B-NVFP4-DFlash2-FLARE --gpus 0
```

Official repository: **[`OctoNodeAI/Agent-Venus-125BA6B-NVFP4-DFlash2-FLARE`](https://huggingface.co/OctoNodeAI/Agent-Venus-125BA6B-NVFP4-DFlash2-FLARE)** (`gb10` revision · Ed25519 fingerprint `72819ddfd714f1b6df771d5f320adfeae707b917113ce215f03ca23aedbc8499`).

---

## Why This Workflow Is Needed

`wzy2786/Agent-Venus-125BA6B-NVFP4` is already in ModelOpt 0.49 format (`exact_parity_with_nvidia_ref: true`), so **no 124 GiB offline weight conversion is required**. However, exporting it directly with `qwen3.8-flash` (`hyperflare-blackwell-recipes@2bbdfb34`) hits 5 schema/recipe/template checks that this repo resolves cleanly **without mutating your shared `recipes` install**:

1. **Zero-copy snapshot overlay (`prepare-snapshot`)**: Symlinks all 66 weight shards without duplicating 124 GiB, patching only `config.json` to declare `"ple_embedding_dtype": "fp8"`.
2. **Minimal 16-line recipe patch ([`qwen38-checkpoint-and-ple.patch`](qwen38-checkpoint-and-ple.patch))**:
   - `checkpoint.py`: Allows ModelOpt `qwen4_exp` checkpoints with FP8 PLE (`allow_flexible_quant = True`) and skips unused FP8 `mtp.*` expert validation under `--speculative-method dflash2`.
   - `ple.py`: Fixes the upstream `prefill4096.ple.convolution` `prepare_sequence_binding` bug.
3. **Isolated runtime wrapper ([`run_export.py`](run_export.py))**:
   - Relaxes `QWEN38_GEOMETRY.strict_frontend_hashes` and allows `BF16` `hc_norm.weight` in memory;
   - Patches `bootstrap._qwen4_template_asset` so Jinja tags without trailing `-` (`{{- '<|im_end|>\n' }}`) pass template extraction (with `--self-test-template` preflight);
   - Properly guarded with `if __name__ == "__main__":` so `multiprocessing` `spawn` compiler workers never recurse.
4. **SSD PLE offload for 128 GB GB10**: Offloads the `47.7 GiB` FP8 PLE table to NVMe (`--embedding-table-storage disk --embedding-table-cache-size 5G`), leaving ~`19–21 GiB` for shared FP8 KV cache (`5.75–6.67 × 256K`) under `--memory-limit 100G`.

---

## Repository Layout

| File | Purpose |
| --- | --- |
| [`build_and_serve.sh`](build_and_serve.sh) | End-to-end wrapper: `prepare-snapshot` / `self-test` / `export` / `plan` / `serve` / `smoke` |
| [`run_export.py`](run_export.py) | Isolated exporter wrapper (keeps shared `hyperflare-blackwell-recipes` untouched) |
| [`qwen38-checkpoint-and-ple.patch`](qwen38-checkpoint-and-ple.patch) | Minimal unified diff (`checkpoint.py` + `ple.py`) against `2bbdfb34` |
| [`smoke.py`](smoke.py) | OpenAI-compatible smoke test (`medium` thinking, `enable_thinking=false`, Python code) |
| [`examples/config.toml.example`](examples/config.toml.example) | Server paths & `64G` NVMe prefix-cache template |
| [`examples/hyperflare-agent-venus-125ba6b.service.example`](examples/hyperflare-agent-venus-125ba6b.service.example) | Production `systemd` unit template (`100G` cap, `PLE disk + 5G`, `C6`) |
| [`LICENSE`](LICENSE) / [`NOTICE`](NOTICE) | Apache-2.0 for scripts + upstream `Qwen Community License 1.0` attribution |

---

## Pinned Versions

| Component | Repository | Revision |
| --- | --- | --- |
| **Target checkpoint** | [`wzy2786/Agent-Venus-125BA6B-NVFP4`](https://huggingface.co/wzy2786/Agent-Venus-125BA6B-NVFP4) | `46dbe952f8f52e5c1db1a09f18079e6f26569c73` |
| **Draft model** | [`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) | `a22a1744e85c17364dcc54a6a420af7135d4c7f6` |
| **Flare / Ignition** | [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) | `v0.8.0` (`73a95ac8c240535f869a648079dcdf17b6620189`) |
| **Recipes** | [`local-inference-lab/hyperflare-blackwell-recipes`](https://github.com/local-inference-lab/hyperflare-blackwell-recipes) | `2bbdfb347d726d26f37083049ef38ed71ca7cbae` |
| **FlashInfer** | [`local-inference-lab/flashinfer`](https://github.com/local-inference-lab/flashinfer) | `5d81c9e41ce3833c0595c03ccec34284ab152c31` |

---

## Prerequisites

- **Hardware**: NVIDIA GB10 (`SM121`, 128 GB unified memory, Linux ARM64 / Ubuntu 24.04) + `>= 300 GiB` free NVMe space for build & cache
- **Runtime**: `flare-inference v0.8.0` (`/usr/bin/flare`) & CUDA Toolkit 13.0 (`nvcc`)
- **Build deps**: `liburing-dev libssl-dev protobuf-compiler python3.12-dev ninja-build`

## Build from Source

```bash
# 1. Create zero-copy snapshot overlay + isolated recipes_overlay
./build_and_serve.sh prepare-snapshot

# 2. Verify Jinja chat template patching in <1s before spending compile time
./build_and_serve.sh self-test

# 3. Export DFlash-2 + MXFP8 + CSF core (256K context, concurrency 6)
./build_and_serve.sh export

# 4. Plan & serve (100G cap, PLE disk + 5G hot cache, 64G disk prefix cache)
./build_and_serve.sh plan 100G
./build_and_serve.sh serve 100G

# 5. Run end-to-end smoke checks
./build_and_serve.sh smoke
```

## Direct `flare run` Serve Recipe

```bash
flare run OctoNodeAI/Agent-Venus-125BA6B-NVFP4-DFlash2-FLARE \
  --config ./examples/config.toml.example \
  --gpus 0 \
  --host 127.0.0.1 --port 8006 \
  --no-advertise \
  --max-concurrency 6 \
  --memory-limit 100G \
  --embedding-table-storage disk \
  --embedding-table-cache-size 5G \
  --prefix-cache-disk /path/to/work/prefix \
  --prefix-cache-disk-limit 64G
```

> **Note on `reasoning_effort`:** `Agent-Venus-125BA6B`'s `chat_template.jinja` strictly accepts `low`, `medium`, and `xhigh` (**not `high`**).

---

## Benchmarks (GB10, TP1)

| Configuration | C1 Code | C1 Chinese Prose | C1 Math (`thinking`) | C6 Code (Agg / Median) | C6 Math (Agg / Median) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fastest vLLM (`Qwen3.8-Flash-Next`) | 63.49 | — | 34.77 | — | — |
| **This Repo (`DFlash-2 + MXFP8 + CSF`)** | **78.28** (peak **84.38**) | **26.28** (cold `29.10`) | **50.40** (peak **52.00**) | **215.56 / 40.88** | **130.69 / 26.34** |

## License

Build scripts, patches, and templates in this repository are licensed under **Apache-2.0** ([`LICENSE`](LICENSE)). Model weights are **not** redistributed here and remain subject to their upstream licenses — notably **`Qwen Community License 1.0`** for `wzy2786/Agent-Venus-125BA6B-NVFP4` (see [`NOTICE`](NOTICE)).

---

## 中文说明

本仓库提供在 **NVIDIA GB10（`SM121`，Linux ARM64）** 上复现 **`wzy2786/Agent-Venus-125BA6B-NVFP4`**（HyperFlare `v0.8.0` · `DFlash-2 + MXFP8 + CSF` · `256K` · 盘载 PLE）的零拷贝快照脚本、最小 16 行补丁与生产启动模板。

- **预编译 Core（直接拉取免编译）**：[`OctoNodeAI/Agent-Venus-125BA6B-NVFP4-DFlash2-FLARE`](https://huggingface.co/OctoNodeAI/Agent-Venus-125BA6B-NVFP4-DFlash2-FLARE)（`gb10` 分支 · 正式 `OctoNodeAI` Ed25519 签名 · `119 GiB` 硬盘 / `~71.8 GiB` 常驻显存）

### 快速复现 / 直接启动

```bash
# 免编译直接拉取
flare models search OctoNodeAI
flare download OctoNodeAI/Agent-Venus-125BA6B-NVFP4-DFlash2-FLARE --gpus 0

# 从源码复现（无需修改公共 hyperflare-blackwell-recipes）
./build_and_serve.sh prepare-snapshot
./build_and_serve.sh self-test
./build_and_serve.sh export
./build_and_serve.sh serve 100G
./build_and_serve.sh smoke
```

- 生产模板见 [`examples/`](examples/)（`config.toml.example`、`systemd` 单元模板）；注意 `reasoning_effort` 仅支持 `low` / `medium` / `xhigh`（不认 `high`）。

---

<div align="center">

Maintained by **[OctoNodeAI](https://huggingface.co/OctoNodeAI)** — Precompiled Blackwell HyperFlare Cores & Reproducible Recipes

</div>
