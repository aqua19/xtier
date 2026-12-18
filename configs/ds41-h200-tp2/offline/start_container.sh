#!/usr/bin/env bash
# Start the air-gapped XTier 2x H200 container with all required NUMA, memlock, IPC, and cache mounts.
#
# Usage:
#   MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1214 bash start_container.sh
#
# Optional overrides:
#   IMAGE_TAG=xtier-h200-ds41:v0.2.3
#   CONTAINER_NAME=ds41-h200
#   CACHE_DIR=/data/xtier-cache
#   SHM_SIZE=64g
#   DRYRUN=1                          print docker run command without executing
set -euo pipefail

MODEL_DIR=${MODEL_DIR:?set MODEL_DIR to the host DeepSeek-V4.1-Flash-1214 checkpoint directory}
IMAGE_TAG=${IMAGE_TAG:-xtier-h200-ds41:v0.2.3}
CONTAINER_NAME=${CONTAINER_NAME:-ds41-h200}
CACHE_DIR=${CACHE_DIR:-/data/xtier-cache}
SHM_SIZE=${SHM_SIZE:-64g}
DRYRUN=${DRYRUN:-0}

if [ "$DRYRUN" != 1 ]; then
  if [ ! -d "$MODEL_DIR" ]; then
    echo "ERROR: MODEL_DIR does not exist: $MODEL_DIR" >&2
    exit 1
  fi
  mkdir -p "$CACHE_DIR"/{flashinfer,triton,configs,logs,engine-lib}
fi

CMD=(
  docker run -d --name "$CONTAINER_NAME"
  --restart unless-stopped
  --gpus all
  --network host
  --ipc=host
  --shm-size="$SHM_SIZE"
  --ulimit memlock=-1
  --ulimit stack=67108864
  --cap-add=SYS_NICE
  --security-opt seccomp=unconfined
  -v "${MODEL_DIR}:/models/ds41-1214:ro"
  -v "${CACHE_DIR}/flashinfer:/root/.cache/flashinfer"
  -v "${CACHE_DIR}/triton:/root/.triton"
  -v "${CACHE_DIR}/configs:/configs"
  -v "${CACHE_DIR}/logs:/logs"
  -v "${CACHE_DIR}/engine-lib:/opt/src/xtier/xtier/engine/lib"
  "$IMAGE_TAG"
  sleep infinity
)

if [ "$DRYRUN" = 1 ]; then
  printf '%s\n' "${CMD[@]}"
  exit 0
fi

"${CMD[@]}"

cat <<EOF
Container '${CONTAINER_NAME}' started.
Enter the container and run the one-time local CPU engine build & checks:
  docker exec -it ${CONTAINER_NAME} bash
  bash tools/build_engine.sh "\$CUDA_HOME"
  bash tools/isa_check.sh
  python tools/check_sglang.py --strict
  python tests/ds_mhc_inplace_check.py

Then launch Stage 1 smoke test (no DSpark / no elastic):
  M=/models/ds41-1214 PY=/opt/xtier-env/bin/python HOST=0.0.0.0 PORT=18194 \\
    DSPARK=0 XTIER_CACHE_ELASTIC=0 \\
    bash configs/ds41-h200-tp2/run-ds-xtier.sh
EOF
