# DeepSeek-V4.1-Flash-1214 on 2×NVIDIA H200 141 GB (SM90 Hopper), TP=2

Dual-GPU `TP=2` configuration for **`DeepSeek-V4.1-Flash-1214`** (also compatible with `1017`) on **2× NVIDIA H200 141 GB (SM90 Hopper)** with **one GPU per NUMA node** (`XTIER_TP_NODES="0|1"`, `--numa-node 0 1`), targeting intact upstream **`SGLang main 22cc4c02cb`** (zero SGLang source patches) and **`XTier v0.2.3+`**.

> **Status notice**: SM90 (H200) is **not yet hardware-verified** in upstream `docs/support.md`. All code paths have been audited against SM90 (`HW_FP8=True`, `HW_FP4=False`, 227 KiB/block shared memory), and in-place mHC prefill (`xtier/packs/deepseek_v4/mhc_sm120.py`) has been enabled for `cap[0] >= 9`. Run the staged bring-up & calibration checklist below on actual H200 hardware before production use.

## Why XTier on 2×H200

- `DeepSeek-V4.1-Flash-1214` weights total ~510 GB (476 GiB): 259.5 GiB MXFP4 routed experts (40 MoE layers × 384 experts) + 183.1 GiB FP8 Engram tables + ~35 GB non-MoE dense/attention/embedding weights.
- Even after moving Engram to host RAM, the GPU-side weights still need ~313.7 GB, exceeding 2×H200 usable HBM3e (`2 × 140.40 GiB = 280.80 GiB`) by ~32 GB. Stock vLLM TP=2 fails to start; generic UVA CPU offload drops to ~2.8K tok/s prefill and ~43.6 tok/s decode.
- XTier keeps ~91.8 GiB/rank of hot routed experts directly in H200 HBM3e while running the small cold tail on the dual-socket AVX-512 CPU engine behind CUDA-graph-capturable zero-copy mailboxes.

## Key SM90 / 2×H200 Tuning Decisions

| Dimension | Choice | Rationale |
|---|---|---|
| **GPU arch & FP4** | `FLASHINFER_CUDA_ARCH_LIST=9.0a`, `XTIER_PREFILL_FP4=0`, no `--enable-deepseek-v4-fp4-indexer` | Hopper SM90 has native FP8 Tensor Cores, FlashMLA, DeepGEMM and 227 KiB/block shared memory (supports 128-wide prefill tiles), but **no hardware FP4 Tensor Cores**. |
| **FP8 GEMM backend** | `--fp8-gemm-backend deep_gemm`, `XTIER_FP8_CONFIGS=0` | `xtier/packs/deepseek_v4/fp8_configs/` has no `NVIDIA_H200` JSON; use Hopper native DeepGEMM directly (fall back to `FP8_GEMM=auto` if any `[32, 32]` shape is unsupported). |
| **In-place mHC prefill** | `XTIER_DS_MHC_INPLACE=1` (enabled for `cap[0] >= 9`) | Pure FP32 PTX FMA kernel (`mhc_sm120.py`); saves ~1.25 GiB at 32K / ~1.88 GiB at 48K per GPU without precision loss (`XTIER_DS_MHC_INPLACE=0` opts out). |
| **Default layout (`LAYOUT=split-full`)** | `XTIER_CACHE_FULL=0-19` (67.24 GiB/rank) + `L20..39` 140 base → 192 elastic slots (24.51 → 33.62 GiB/rank), `XTIER_CACHE_PREFILL=staged` | With `--enable-decoder-swa-bounded-replay`, non-final chunks of long prefills execute **only `L0..19`**. Making `L0..19` 100% GPU resident eliminates all PCIe H2D expert uploads on intermediate chunks (`0 GB` vs `72.2 GB/chunk`) and halves decode mailbox round trips (`40 → 20`). |
| **Alternative layouts** | `LAYOUT=uniform` (all 40 layers 256→288 slots) / `LAYOUT=native-early` (`XTIER_LAYERS=20-39`) | `uniform` serves as a clean baseline; `native-early` leaves `L0..19` on SGLang's native Hopper MoE, saving **~134.5 GiB host RAM** (enables `ENGRAM=ram` on 512 GiB hosts). |
| **NUMA binding** | `XTIER_TP_NODES="0|1"`, `--numa-node 0 1`, `SGLANG_NUMA_BIND_V2=0` | Mandatory one TP rank per NUMA node (`csrc/engine/engine.cpp` has no per-rank CPU offset). |
| **Interconnect** | NVLink P2P default; `NO_NVLINK=1` for cross-socket PCIe (`SYS`) | `NO_NVLINK=1` adds `--disable-custom-all-reduce` and `NCCL_P2P_LEVEL=PHB` so CUDA graph capture does not fail without P2P. |
| **DSpark & Recall** | `DSPARK=1`, `XTIER_DSPARK_TRUNCATE=0.25`, `XTIER_RECALL=1`, `SGLANG_RAGGED_VERIFY_MODE=compact` + 7 `SGLANG_OPT_*` flags | Do **not** pass `--speculative-dspark-align-verify-tokens-to-graph-tier` (v0.2.1+ skips padded compact rows via `active_flags`). Calibrate a machine-specific `SPS_TABLE` with `tools/sps_profile.py` before production compact verify. |

## VRAM & Host RAM Budget (TP=2, 2M KV Pool, 32K Chunk)

Single expert slice at TP=2 (`H=5120`, `I_rank=1152`, MXFP4): **`8.965 MiB`** (`0.3502 GiB/slot` across 40 layers; `3.362 GiB/full layer`).

| Layout | GPU Expert Cache / rank | 32K Prefill Peak / rank (of 140.4 GiB) | Decode Elastic Steady / rank | Host RAM (`ENGRAM=ram` / `nvme`) |
|---|---:|---:|---:|---:|
| **`split-full` (default)** | `67.24` (`L0–19`) + `24.51` (`L20–39`, 140 slots) = **`91.75 GiB`** | **`~129.0 GiB`** (~11.4 GiB free) | **`~128.4 GiB`** (`L20–39` @ 192 slots) | `~485–505 GiB` / `~300–315 GiB` |
| **`uniform`** | `89.65 GiB` (all 40 layers × 256 slots) | **`~127.0 GiB`** (~13.4 GiB free) | **`~128.4 GiB`** (288 slots) | `~485–505 GiB` / `~300–315 GiB` |
| **`native-early`** (experimental) | `67.24` (SGLang native `L0–19`) + `24.51` (`L20–39`) | `~129 GiB` (verify native workspace) | `~128 GiB` | **`~350–370 GiB`** / `~165–180 GiB` |

## Staged Bring-Up & Calibration Workflow

```bash
# 0. Pre-flight static & SM90 checks (run from repo root)
python tools/repo_check.py
bash tools/isa_check.sh
python tools/check_sglang.py --strict
nvidia-smi topo -m    # Verify GPU0/GPU1 are on NUMA 0/1; set NO_NVLINK=1 if SYS

# 1. Dry-run resolved flags
M=/path/to/DeepSeek-V4.1-Flash-1214 DRYRUN=1 \
  bash configs/ds41-h200-tp2/run-ds-xtier.sh

# 2. Minimal smoke bring-up (DSpark off, elastic off) + greedy verification
M=/path/to/DeepSeek-V4.1-Flash-1214 PY=/path/to/env/bin/python \
  DSPARK=0 XTIER_CACHE_ELASTIC=0 \
  bash configs/ds41-h200-tp2/run-ds-xtier.sh
# In another shell: run bench/copy_test.py and python tests/ds_mhc_inplace_check.py

# 3. Calibrate H200-specific DSpark compact SPS cost table (~5-10 min)
M=/path/to/DeepSeek-V4.1-Flash-1214 PY=/path/to/env/bin/python DSPARK=1 \
  SGLANG_RAGGED_VERIFY_MODE=compact SGLANG_DSPARK_ENABLE_SPS_RECORD=1 \
  SGLANG_SIMULATE_ACC_LEN=1.0 MAX_REQ=4 \
  bash configs/ds41-h200-tp2/run-ds-xtier.sh
# In another shell:
python tools/sps_profile.py --base-url http://127.0.0.1:18194 \
  --out configs/ds41-h200-tp2/sps-table.json

# 4. Production launch with calibrated SPS table
M=/path/to/DeepSeek-V4.1-Flash-1214 PY=/path/to/env/bin/python DSPARK=1 \
  SPS_TABLE=$PWD/configs/ds41-h200-tp2/sps-table.json \
  bash configs/ds41-h200-tp2/run-ds-xtier.sh
```

## Optional H200 A/B Experiments After Bring-Up

1. **`XTIER_CACHE_PREFILL=staged` vs `packed`**: Compare 128K cold prefill latency on `split-full`; `staged` unpacks MXFP4→BF16 via HBM3e and runs 128-wide BF16/TF32 tiles, whereas `packed` runs in-place W4A16 software decode.
2. **`XTIER_DOWN_PRECISION=bf16` vs `tf32`**: H200 BF16 Tensor Core peak (989 TFLOPS) is 2× TF32 (495 TFLOPS); verify `bench/copy_test.py` (`0/8` diffs) and PPL (`ΔNLL < 0.002`) before adopting `bf16`.
3. **`ENGRAM=nvme`**: On hosts with ≤512 GiB RAM (under `split-full` or `uniform`), pass `ENGRAM=nvme XTIER_ENGRAM_CACHE_GIB=8`.
4. **Clients sending `min_p`**: SGLang's DSpark speculative decoding rejects `min_p > 0`; disable `min_p` (or set `0`) in client presets.

## Air-Gapped / Completely Offline Deployment

For isolated intranet servers (fresh Ubuntu 24.04 LTS, Route A via Docker), see [`offline/README.md`](offline/README.md):

- `offline/Dockerfile.h200-offline` — Pre-bakes Python 3.12, PyTorch 2.15 (`cu130`), SGLang `22cc4c02cb`, XTier, `flashinfer-cubin==0.7.7`, and `flashinfer-jit-cache==0.7.7` with offline defaults.
- `offline/pack_offline_bundle.sh` — One-command internet-side packager for matched Ubuntu 24.04 GA kernel/headers, build deps, NVIDIA driver `595.112.13` (+ Fabric Manager), Docker Engine, NVIDIA Container Toolkit, and the zstd-compressed image archive + `SHA256SUMS`.
- `offline/install_host_offline.sh` & `offline/start_container.sh` — Two-phase offline host installer and container launcher with mandatory `--ipc=host`, `--ulimit memlock=-1`, `SYS_NICE`, and persistent JIT cache mounts.
- `offline/systemd/` — Production `systemd` boot auto-start unit (`ds41-h200-xtier.service`), env template (`ds41-h200-xtier.env.example`), container entrypoint (`service_entrypoint.sh`), and installer (`install_systemd_service.sh`).
