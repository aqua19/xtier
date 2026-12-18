#!/usr/bin/env bash
# Two-phase air-gapped host setup for a freshly installed Ubuntu 24.04 LTS 2x H200 server (Route A: Docker).
#
# Run from the extracted offline bundle directory (or pass BUNDLE_DIR=/path/to/bundle):
#   Phase 1 (align kernel + headers + toolchain + blacklist nouveau, then reboot):
#     sudo bash scripts/install_host_offline.sh phase1
#     sudo reboot
#   Phase 2 (install NVIDIA Data Center Driver + optional Fabric Manager + Docker + Container Toolkit + load image):
#     sudo bash scripts/install_host_offline.sh phase2
#
# Optional overrides:
#   DOCKER_DATA_ROOT=/data/docker     Docker storage directory (keep off small / partitions)
#   DRIVER_MODULE=kernel-open         kernel-open (default for Hopper H200) or kernel
#   SKIP_LOAD_IMAGE=0                 set 1 to skip docker load during phase2
#   DISABLE_UVM_HMM=0                 set 1 to write /etc/modprobe.d/uvm.conf (workaround for KASLR err -34)
set -euo pipefail

PHASE=${1:-}
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
BUNDLE_DIR=${BUNDLE_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}
DOCKER_DATA_ROOT=${DOCKER_DATA_ROOT:-/data/docker}
DRIVER_MODULE=${DRIVER_MODULE:-kernel-open}
SKIP_LOAD_IMAGE=${SKIP_LOAD_IMAGE:-0}
DISABLE_UVM_HMM=${DISABLE_UVM_HMM:-0}

usage() {
  cat >&2 <<'EOF'
Usage:
  sudo bash scripts/install_host_offline.sh phase1   # Install matched kernel/headers/sysdeps + disable nouveau (then reboot)
  sudo bash scripts/install_host_offline.sh phase2   # Install NVIDIA driver, Docker, Container Toolkit, sysctl, and load image
EOF
  exit 2
}

if [ "$PHASE" != "phase1" ] && [ "$PHASE" != "phase2" ]; then
  usage
fi

if [ "$(id -u)" -ne 0 ]; then
  echo "ERROR: please run as root (sudo bash $0 $PHASE)" >&2
  exit 1
fi

install_debs_dir() {
  local dir=$1
  shopt -s nullglob
  local files=("$dir"/*.deb)
  shopt -u nullglob
  if [ "${#files[@]}" -eq 0 ]; then
    echo "ERROR: no .deb files found in $dir" >&2
    exit 1
  fi
  dpkg -i --skip-same-version "${files[@]}" || dpkg --configure -a
}

case "$PHASE" in
  phase1)
    echo "=== [Phase 1/2] Installing host sysdeps and matched Ubuntu 24.04 GA kernel + headers ==="
    install_debs_dir "$BUNDLE_DIR/host-debs/sysdeps"
    install_debs_dir "$BUNDLE_DIR/host-debs/kernel"

    echo "=== Blacklisting nouveau and refreshing initramfs ==="
    cat <<'EOF' > /etc/modprobe.d/blacklist-nouveau.conf
blacklist nouveau
options nouveau modeset=0
EOF

    if [ "$DISABLE_UVM_HMM" = 1 ]; then
      echo "options nvidia_uvm uvm_disable_hmm=1" > /etc/modprobe.d/uvm.conf
    fi

    update-initramfs -u
    echo ""
    echo "Phase 1 complete. Reboot now so the newly installed GA kernel and matching headers become active:"
    echo "  sudo reboot"
    ;;

  phase2)
    echo "=== [Phase 2/2] Checking active kernel headers ==="
    KVER=$(uname -r)
    if [ ! -d "/lib/modules/${KVER}/build" ]; then
      echo "ERROR: /lib/modules/${KVER}/build not found. Did you run phase1 and reboot into the new kernel?" >&2
      exit 1
    fi

    echo "=== Installing NVIDIA Data Center Driver (${DRIVER_MODULE}) ==="
    shopt -s nullglob
    DRIVERS=("$BUNDLE_DIR/driver"/NVIDIA-Linux-x86_64-*.run)
    shopt -u nullglob
    if [ "${#DRIVERS[@]}" -ne 1 ]; then
      echo "ERROR: expected exactly 1 NVIDIA-Linux-x86_64-*.run in $BUNDLE_DIR/driver (found ${#DRIVERS[@]})" >&2
      exit 1
    fi
    chmod +x "${DRIVERS[0]}"
    "${DRIVERS[0]}" --silent --dkms --no-opengl-files "-m=${DRIVER_MODULE}"

    systemctl enable --now nvidia-persistenced 2>/dev/null || nvidia-smi -pm 1

    # Install Fabric Manager only when an NVSwitch / NVLink bridge PCI device is present
    if lspci -nn | grep -i nvidia | grep -qiE 'nvswitch|1af'; then
      echo "=== NVSwitch/Bridge detected: installing NVIDIA Fabric Manager ==="
      shopt -s nullglob
      FM_DEBS=("$BUNDLE_DIR/driver"/nvidia-fabricmanager_*.deb)
      shopt -u nullglob
      if [ "${#FM_DEBS[@]}" -eq 0 ]; then
        echo "WARNING: NVSwitch detected but no nvidia-fabricmanager_*.deb found in $BUNDLE_DIR/driver!" >&2
      else
        dpkg -i "${FM_DEBS[@]}"
        systemctl enable --now nvidia-fabricmanager
      fi
    else
      echo "=== No NVSwitch detected; skipping Fabric Manager ==="
    fi

    echo "=== Installing Docker Engine & configuring data-root=${DOCKER_DATA_ROOT} ==="
    install_debs_dir "$BUNDLE_DIR/docker"
    mkdir -p "$DOCKER_DATA_ROOT" /etc/docker
    cat <<EOF > /etc/docker/daemon.json
{
  "data-root": "${DOCKER_DATA_ROOT}",
  "log-driver": "json-file",
  "log-opts": {
    "max-size": "100m",
    "max-file": "3"
  }
}
EOF
    systemctl enable --now docker

    echo "=== Installing NVIDIA Container Toolkit and wiring Docker runtime ==="
    install_debs_dir "$BUNDLE_DIR/nvidia-ctk"
    nvidia-ctk runtime configure --runtime=docker
    systemctl restart docker

    echo "=== Applying XTier host sysctl tuning ==="
    cat <<'EOF' > /etc/sysctl.d/99-xtier-h200.conf
vm.swappiness = 1
vm.max_map_count = 1048576
EOF
    sysctl --system >/dev/null

    if [ "$SKIP_LOAD_IMAGE" != 1 ]; then
      echo "=== Loading offline XTier Docker image ==="
      shopt -s nullglob
      ZST_IMGS=("$BUNDLE_DIR"/*.tar.zst)
      GZ_IMGS=("$BUNDLE_DIR"/*.tar.gz)
      shopt -u nullglob
      if [ "${#ZST_IMGS[@]}" -gt 0 ]; then
        zstd -dc "${ZST_IMGS[0]}" | docker load
      elif [ "${#GZ_IMGS[@]}" -gt 0 ]; then
        gzip -dc "${GZ_IMGS[0]}" | docker load
      else
        echo "WARNING: no *.tar.zst or *.tar.gz image found in $BUNDLE_DIR; load manually later."
      fi
    fi

    echo "=== Host verification ==="
    nvidia-smi
    nvidia-smi topo -m
    numactl --hardware | head -n 10
    echo ""
    echo "Phase 2 complete! Next, start the container:"
    echo "  MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1214 bash $BUNDLE_DIR/scripts/start_container.sh"
    ;;
esac
