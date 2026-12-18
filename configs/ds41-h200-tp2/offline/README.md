# Air-Gapped (Completely Offline) 2×H200 Deployment Guide (Route A: Docker)

This directory provides a reproducible, zero-internet deployment kit for **`DeepSeek-V4.1-Flash-1214`** on a freshly installed **Ubuntu 24.04 LTS** server with **2× NVIDIA H200 141 GB (SM90)**.

## What Gets Packaged

Running `pack_offline_bundle.sh` on any internet-connected `x86_64` Linux machine (no GPU required) collects:

| Subdirectory / File | Contents | Purpose |
|---|---|---|
| `host-debs/kernel/` | Matched Ubuntu 24.04 GA `linux-generic` + `linux-headers-generic` `.deb` set | Prevents `uname -r` vs `linux-headers` mismatch when compiling NVIDIA driver offline |
| `host-debs/sysdeps/` | `build-essential`, `gcc`, `make`, `dkms`, `numactl`, `zstd`, `pciutils`, `iptables`, etc. | Clean Ubuntu Server lacks compiler and NUMA tools |
| `driver/` | `NVIDIA-Linux-x86_64-595.112.13.run` (+ matching `nvidia-fabricmanager_*.deb`) | CUDA 13.2 native driver (supports H200 NVL & HGX H200); Fabric Manager installed automatically only if NVSwitch is detected |
| `docker/` | Aligned `containerd.io`, `docker-ce-cli`, `docker-ce`, `docker-buildx-plugin`, `docker-compose-plugin` (`noble`) | Offline Docker Engine |
| `nvidia-ctk/` | Version-aligned 4-package `nvidia-container-toolkit` (`ubuntu2404`) | Exposes host H200 GPUs and driver into Docker |
| `xtier-h200-ds41-v0.2.3.tar.zst` | Pre-built container with Python 3.12, PyTorch 2.15 (`cu130`), SGLang `22cc4c02cb`, XTier, **`flashinfer-cubin==0.7.7`**, and **`flashinfer-jit-cache==0.7.7`** | Eliminates all runtime pip/GitHub/FlashInfer internet calls |
| `scripts/` | `install_host_offline.sh`, `start_container.sh`, `install_systemd_service.sh` | Automated air-gapped host bring-up, manual container launch, and systemd boot auto-start installer |
| `systemd/` | `ds41-h200-xtier.service`, `ds41-h200-xtier.env.example` | Production `systemd` boot auto-start unit (`CPUWeight=10000`, `LimitMEMLOCK=infinity`, persistent `engine-lib`/JIT mounts) |
| `SHA256SUMS` | Checksums for all packaged files | Integrity check after physical media transfer |

Separately carry:
1. **`ubuntu-24.04.5-live-server-amd64.iso`** (choose default GA 6.8 kernel; disable Secure Boot; enable Above 4G Decoding & Resizable BAR; allocate `>= 200 GB` for `/` or put Docker on `/data/docker`).
2. **`DeepSeek-V4.1-Flash-1214/`** checkpoint directory (~510 GB, 48 shards) plus its `SHA256SUMS`.

---

## Step 1 — Build the Offline Bundle (Internet Machine, No GPU Needed)

```bash
git clone https://github.com/aqua19/xtier.git
cd xtier

# Optional: use China mirrors if faster
# NVIDIA_REPO_BASE=https://developer.download.nvidia.cn/compute/cuda/repos/ubuntu2404/x86_64 \
# BUILD_ARGS="--build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple" \
bash configs/ds41-h200-tp2/offline/pack_offline_bundle.sh
```

Output lands in `build/h200-offline-bundle/` (override with `OUT_DIR=`).

---

## Step 2 — Set Up the Fresh Ubuntu 24.04 H200 Server (Air-Gapped)

Copy `h200-offline-bundle/` to `/data/offline/h200-offline-bundle/` and the model to `/data/models/DeepSeek-V4.1-Flash-1214/`.

```bash
cd /data/offline/h200-offline-bundle
sha256sum -c SHA256SUMS

# Phase 1: align GA kernel & headers, install build tools, blacklist nouveau
sudo bash scripts/install_host_offline.sh phase1
sudo reboot

# Phase 2: install NVIDIA driver 595.112.13 (+ Fabric Manager if NVSwitch), Docker, Container Toolkit, load image
cd /data/offline/h200-offline-bundle
sudo bash scripts/install_host_offline.sh phase2

# Verify GPU passthrough into the loaded image
sudo docker run --rm --gpus all xtier-h200-ds41:v0.2.3 nvidia-smi
```

> **Note on CUDA 13.2 KASLR / UVM issue**: If `dmesg` ever reports `nvidia-uvm: request_free_mem_region() err -34`, re-run with `DISABLE_UVM_HMM=1` or write `options nvidia_uvm uvm_disable_hmm=1` to `/etc/modprobe.d/uvm.conf` and reboot.

---

## Step 3 — Start Container, Build Host-Tuned CPU Engine & Run

```bash
MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1214 \
  bash /data/offline/h200-offline-bundle/scripts/start_container.sh

docker exec -it ds41-h200 bash

# 1. Build CPU engine tuned to this exact Xeon/EPYC and link against the host's libcuda.so.1 (~10s, fully offline)
bash tools/build_engine.sh "$CUDA_HOME"
bash tools/isa_check.sh
python tools/check_sglang.py --strict
python tests/ds_mhc_inplace_check.py

# 2. Stage 1 smoke test (DSpark off, elastic off; add NO_NVLINK=1 if nvidia-smi topo -m shows SYS; ENGRAM=nvme if RAM <= 512 GiB)
M=/models/ds41-1214 PY=/opt/xtier-env/bin/python HOST=0.0.0.0 PORT=18194 \
  DSPARK=0 XTIER_CACHE_ELASTIC=0 \
  bash configs/ds41-h200-tp2/run-ds-xtier.sh
```

After passing `bench/copy_test.py` (`0/8` diffs), calibrate `/configs/h200-tp2-sps-table.json` via `tools/sps_profile.py` (see [`../README.md`](../README.md)) and launch production with `DSPARK=1 XTIER_CACHE_ELASTIC=1 SPS_TABLE=/configs/h200-tp2-sps-table.json`.

---

## Step 4 — Enable Production `systemd` Boot Auto-Start

Once smoke testing and `sps-table.json` calibration are complete, stop the interactive container (`docker rm -f ds41-h200`) and hand lifecycle management over to `systemd`:

```bash
cd /data/offline/h200-offline-bundle
sudo bash scripts/install_systemd_service.sh

# Customize MODEL_DIR, XTIER_THREADS, NO_NVLINK, ENGRAM, LAYOUT, PORT, DSPARK
sudo nano /etc/xtier/ds41-h200-xtier.env

# Start now & verify logs (auto-builds host CPU engine once into /data/xtier-cache/engine-lib,
# auto-loads /data/xtier-cache/configs/h200-tp2-sps-table.json if present)
sudo systemctl start ds41-h200-xtier.service
journalctl -u ds41-h200-xtier.service -f
```

Key design details of `ds41-h200-xtier.service`:
- **`After=docker.service nvidia-persistenced.service nvidia-fabricmanager.service`**: waits for GPU driver persistence, NVSwitch fabric initialization, and Docker before launching.
- **`CPUWeight=10000` & `LimitMEMLOCK=infinity`**: prevents SSH/cron/monitoring jobs from starving XTier's AVX-512 MoE threads (see `docs/faq.md`) and allows unlimited CUDA host page locking.
- **Persistent `/data/xtier-cache/engine-lib` + `flashinfer` + `triton` mounts**: survives container recreation and reboots with zero re-compilation; `service_entrypoint.sh` automatically rebuilds the native engine on first boot if `engine-lib/` is empty.
- **Clean shutdown (`--rm --init`, `docker stop -t 45`)**: `service_entrypoint.sh` uses `exec` so `SIGTERM` reaches SGLang cleanly without leaving orphan GPU allocations.
