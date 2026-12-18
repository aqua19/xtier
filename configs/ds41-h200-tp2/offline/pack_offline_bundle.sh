#!/usr/bin/env bash
# Package everything needed for air-gapped Route-A (Docker) deployment on 2x NVIDIA H200 (Ubuntu 24.04 LTS).
#
# Run on an internet-connected x86_64 Linux machine with Docker installed (no GPU required):
#   bash configs/ds41-h200-tp2/offline/pack_offline_bundle.sh
#
# Optional overrides:
#   OUT_DIR=/data/h200-offline-bundle         output directory
#   IMAGE_TAG=xtier-h200-ds41:v0.2.3          Docker image tag
#   DRIVER_VER=595.112.13                     NVIDIA Data Center Driver (.run) version (595.112.13 or 580.196.07)
#   NVIDIA_REPO_BASE=https://developer.download.nvidia.cn/compute/cuda/repos/ubuntu2404/x86_64
#   DOCKER_REPO_BASE=https://download.docker.com/linux/ubuntu
#   INCLUDE_FABRICMANAGER=1                   also fetch matching nvidia-fabricmanager .deb (for HGX NVSwitch)
#   SKIP_IMAGE=0                              set 1 to only download host .deb + driver
#   SKIP_HOST_DEPS=0                          set 1 to only build & export the Docker image
#   BUILD_ARGS="..."                          extra docker build args (e.g. --build-arg PIP_INDEX_URL=...)
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../../.." && pwd)

OUT_DIR=${OUT_DIR:-$REPO_ROOT/build/h200-offline-bundle}
IMAGE_TAG=${IMAGE_TAG:-xtier-h200-ds41:v0.2.3}
IMAGE_ARCHIVE=${IMAGE_ARCHIVE:-xtier-h200-ds41-v0.2.3.tar.zst}
DRIVER_VER=${DRIVER_VER:-595.112.13}
DRIVER_URL=${DRIVER_URL:-https://us.download.nvidia.com/tesla/${DRIVER_VER}/NVIDIA-Linux-x86_64-${DRIVER_VER}.run}
NVIDIA_REPO_BASE=${NVIDIA_REPO_BASE:-https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64}
DOCKER_REPO_BASE=${DOCKER_REPO_BASE:-https://download.docker.com/linux/ubuntu}
INCLUDE_FABRICMANAGER=${INCLUDE_FABRICMANAGER:-1}
SKIP_IMAGE=${SKIP_IMAGE:-0}
SKIP_HOST_DEPS=${SKIP_HOST_DEPS:-0}
DRYRUN=${DRYRUN:-0}

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || { echo "ERROR: required command '$1' not found" >&2; exit 1; }
}

if [ "$DRYRUN" = 1 ]; then
  cat <<EOF
OUT_DIR=$OUT_DIR
REPO_ROOT=$REPO_ROOT
IMAGE_TAG=$IMAGE_TAG
IMAGE_ARCHIVE=$IMAGE_ARCHIVE
DRIVER_VER=$DRIVER_VER
DRIVER_URL=$DRIVER_URL
NVIDIA_REPO_BASE=$NVIDIA_REPO_BASE
DOCKER_REPO_BASE=$DOCKER_REPO_BASE
INCLUDE_FABRICMANAGER=$INCLUDE_FABRICMANAGER
SKIP_IMAGE=$SKIP_IMAGE
SKIP_HOST_DEPS=$SKIP_HOST_DEPS
EOF
  exit 0
fi

need_cmd docker
need_cmd curl
need_cmd python3
need_cmd sha256sum

mkdir -p "$OUT_DIR"/{host-debs/kernel,host-debs/sysdeps,docker,nvidia-ctk,driver,scripts,systemd}

# Copy air-gapped helper & systemd auto-start scripts into the bundle so the target machine has everything in one directory
cp -f "$SCRIPT_DIR/install_host_offline.sh" "$OUT_DIR/scripts/"
cp -f "$SCRIPT_DIR/start_container.sh" "$OUT_DIR/scripts/"
cp -f "$SCRIPT_DIR/systemd/install_systemd_service.sh" "$OUT_DIR/scripts/"
cp -f "$SCRIPT_DIR/systemd/ds41-h200-xtier.service" "$OUT_DIR/systemd/"
cp -f "$SCRIPT_DIR/systemd/ds41-h200-xtier.env.example" "$OUT_DIR/systemd/"
cp -f "$SCRIPT_DIR/README.md" "$OUT_DIR/OFFLINE_README.md"
chmod +x "$OUT_DIR/scripts/"*.sh

if [ "$SKIP_HOST_DEPS" != 1 ]; then
  echo "=== [1/4] Fetching matched Ubuntu 24.04 GA kernel + host build/runtime .deb packages ==="
  docker run --rm --platform linux/amd64 \
    -v "$OUT_DIR/host-debs:/out" \
    ubuntu:24.04 bash -c '
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update
mkdir -p /out/kernel /out/sysdeps
rm -f /out/kernel/*.deb /out/sysdeps/*.deb

# Matched GA 6.8 kernel + headers so offline NVIDIA .run compilation never hits version mismatch
apt-get install -y --download-only -o Dir::Cache::archives=/out/kernel \
  linux-generic linux-headers-generic

# Driver build toolchain + Docker & XTier host operational dependencies
apt-get install -y --download-only -o Dir::Cache::archives=/out/sysdeps \
  build-essential gcc make dkms pkg-config \
  numactl zstd pciutils iptables ca-certificates curl gnupg \
  pigz libseccomp2 libslirp0 slirp4netns

rm -f /out/kernel/lock /out/sysdeps/lock
rm -rf /out/kernel/partial /out/sysdeps/partial
'

  echo "=== [2/4] Downloading Docker Engine (.deb) for Ubuntu 24.04 (noble) ==="
  python3 - "$DOCKER_REPO_BASE" "$OUT_DIR/docker" <<'PYEOF'
import gzip, os, sys, urllib.request
from pathlib import Path

base, out_dir = sys.argv[1].rstrip('/'), Path(sys.argv[2])
pkg_index = f"{base}/dists/noble/stable/binary-amd64/Packages.gz"
raw = gzip.decompress(urllib.request.urlopen(pkg_index, timeout=60).read()).decode('utf-8', 'replace')

pkgs = {}
cur = {}
for line in raw.splitlines():
    if not line.strip():
        if 'Package' in cur:
            pkgs.setdefault(cur['Package'], []).append((cur.get('Version', ''), cur.get('Filename', '')))
        cur = {}
    elif ':' in line and not line[0].isspace():
        k, v = line.split(':', 1)
        cur[k.strip()] = v.strip()

wanted = ['containerd.io', 'docker-ce-cli', 'docker-ce', 'docker-buildx-plugin', 'docker-compose-plugin']
for name in wanted:
    entries = pkgs.get(name)
    if not entries:
        raise SystemExit(f"ERROR: {name} not found in {pkg_index}")
    ver, rel = entries[-1]
    url = f"{base}/{rel.lstrip('./')}"
    dst = out_dir / os.path.basename(rel)
    print(f"  downloading {name}={ver} -> {dst.name}")
    urllib.request.urlretrieve(url, dst)
PYEOF

  echo "=== [3/4] Downloading NVIDIA Container Toolkit & Fabric Manager (.deb) + Driver ${DRIVER_VER} (.run) ==="
  python3 - "$NVIDIA_REPO_BASE" "$OUT_DIR/nvidia-ctk" "$OUT_DIR/driver" "$DRIVER_VER" "$INCLUDE_FABRICMANAGER" <<'PYEOF'
import gzip, os, sys, urllib.request
from pathlib import Path

base = sys.argv[1].rstrip('/')
ctk_dir = Path(sys.argv[2])
drv_dir = Path(sys.argv[3])
driver_ver = sys.argv[4]
want_fm = sys.argv[5] == '1'

pkg_index = f"{base}/Packages.gz"
raw = gzip.decompress(urllib.request.urlopen(pkg_index, timeout=60).read()).decode('utf-8', 'replace')

pkgs = {}
cur = {}
for line in raw.splitlines():
    if not line.strip():
        if 'Package' in cur:
            pkgs.setdefault(cur['Package'], []).append((cur.get('Version', ''), cur.get('Filename', '')))
        cur = {}
    elif ':' in line and not line[0].isspace():
        k, v = line.split(':', 1)
        cur[k.strip()] = v.strip()

ctk_names = [
    'libnvidia-container1',
    'libnvidia-container-tools',
    'nvidia-container-toolkit-base',
    'nvidia-container-toolkit',
]
# Pick the latest version common to all 4 packages so versions stay strictly aligned
common_vers = None
by_pkg_ver = {}
for name in ctk_names:
    m = {ver: fn for ver, fn in pkgs.get(name, [])}
    by_pkg_ver[name] = m
    common_vers = set(m) if common_vers is None else (common_vers & set(m))

if not common_vers:
    raise SystemExit(f"ERROR: no aligned nvidia-container-toolkit package set found in {pkg_index}")

def _ver_key(v):
    out = []
    for part in v.replace('-', '.').split('.'):
        out.append((0, int(part)) if part.isdigit() else (1, part))
    return out

picked_ver = sorted(common_vers, key=_ver_key)[-1]
for name in ctk_names:
    rel = by_pkg_ver[name][picked_ver]
    url = f"{base}/{rel.lstrip('./')}"
    dst = ctk_dir / os.path.basename(rel)
    print(f"  downloading {name}={picked_ver} -> {dst.name}")
    urllib.request.urlretrieve(url, dst)

if want_fm:
    fm_matches = [
        (ver, fn) for ver, fn in pkgs.get('nvidia-fabricmanager', [])
        if ver.startswith(f"{driver_ver}-") or ver == driver_ver
    ]
    if fm_matches:
        ver, rel = fm_matches[-1]
        url = f"{base}/{rel.lstrip('./')}"
        dst = drv_dir / os.path.basename(rel)
        print(f"  downloading nvidia-fabricmanager={ver} -> {dst.name}")
        urllib.request.urlretrieve(url, dst)
    else:
        print(f"  WARNING: nvidia-fabricmanager matching {driver_ver} not found in {pkg_index} (only needed on NVSwitch/HGX)")
PYEOF

  DRIVER_FILE="$OUT_DIR/driver/NVIDIA-Linux-x86_64-${DRIVER_VER}.run"
  if [ ! -s "$DRIVER_FILE" ]; then
    echo "  downloading NVIDIA Data Center Driver ${DRIVER_VER} (.run)..."
    curl -fL --retry 3 -o "$DRIVER_FILE" "$DRIVER_URL"
    chmod +x "$DRIVER_FILE"
  else
    echo "  reusing existing $DRIVER_FILE"
  fi
fi

if [ "$SKIP_IMAGE" != 1 ]; then
  echo "=== [4/4] Building & exporting offline Docker image (${IMAGE_TAG}) ==="
  # shellcheck disable=SC2086
  docker build --platform linux/amd64 \
    -f "$SCRIPT_DIR/Dockerfile.h200-offline" \
    -t "$IMAGE_TAG" \
    ${BUILD_ARGS:-} \
    "$REPO_ROOT"

  if command -v zstd >/dev/null 2>&1; then
    docker save "$IMAGE_TAG" | zstd -T0 -3 -f -o "$OUT_DIR/$IMAGE_ARCHIVE"
  else
    echo "WARNING: zstd not found on build host, falling back to gzip (.tar.gz)"
    IMAGE_ARCHIVE="${IMAGE_ARCHIVE%.zst}.gz"
    docker save "$IMAGE_TAG" | gzip -3 > "$OUT_DIR/$IMAGE_ARCHIVE"
  fi
fi

echo "=== Generating SHA256SUMS manifest ==="
(
  cd "$OUT_DIR"
  find . -type f ! -name 'SHA256SUMS' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
)

cat <<EOF

Offline bundle ready: $OUT_DIR
Contents:
$(du -sh "$OUT_DIR"/*)

Next steps:
  1. Transfer '$OUT_DIR' AND the DeepSeek-V4.1-Flash-1214 checkpoint directory (with its own SHA256SUMS) into the air-gapped server.
  2. On the freshly installed Ubuntu 24.04 LTS H200 server, run:
       cd /data/offline/h200-offline-bundle
       sha256sum -c SHA256SUMS
       sudo bash scripts/install_host_offline.sh phase1
       sudo reboot
       sudo bash scripts/install_host_offline.sh phase2
EOF
