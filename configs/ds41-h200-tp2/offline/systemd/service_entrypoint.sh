#!/usr/bin/env bash
# Container entrypoint for systemd-managed air-gapped 2x H200 DeepSeek-V4.1-Flash-1214 service.
#
# Responsibilities:
#   1. Ensure host-CPU-tuned native libraries (libxtier_engine*.so, libxtier_mailbox.so, libxtier_tables.so) exist
#      in /opt/src/xtier/xtier/engine/lib (persisted on host via /engine-lib mount, rebuilt once automatically if
#      missing or if FORCE_REBUILD_ENGINE=1).
#   2. Validate SGLang commit/hooks when VERIFY_HOOKS=1 (fast ~1s check).
#   3. Auto-attach /configs/h200-tp2-sps-table.json if present and SPS_TABLE is not explicitly overridden.
#   4. Exec configs/ds41-h200-tp2/run-ds-xtier.sh in foreground so systemd tracks the process cleanly.
set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/opt/src/xtier}
ENGINE_LIB_DIR=${ENGINE_LIB_DIR:-${REPO_ROOT}/xtier/engine/lib}
DEFAULT_SPS_TABLE=${DEFAULT_SPS_TABLE:-/configs/h200-tp2-sps-table.json}
FORCE_REBUILD_ENGINE=${FORCE_REBUILD_ENGINE:-0}
VERIFY_HOOKS=${VERIFY_HOOKS:-0}
DRYRUN=${DRYRUN:-0}

export PY=${PY:-/opt/xtier-env/bin/python}
export CUDA_HOME=${CUDA_HOME:-/opt/xtier-env/lib/python3.12/site-packages/nvidia/cu13}
export PATH="/opt/xtier-env/bin:${CUDA_HOME}/bin:${PATH}"
export M=${M:-/models/ds41-1214}
export HOST=${HOST:-0.0.0.0}
export PORT=${PORT:-18194}

# Auto-pick calibrated SPS table when present and not explicitly set
if [ -z "${SPS_TABLE:-}" ] && [ -f "$DEFAULT_SPS_TABLE" ]; then
  export SPS_TABLE="$DEFAULT_SPS_TABLE"
fi

if [ "$DRYRUN" = 1 ]; then
  echo "[service_entrypoint] DRYRUN: REPO_ROOT=$REPO_ROOT M=$M HOST=$HOST PORT=$PORT SPS_TABLE=${SPS_TABLE:-<unset>}"
  exec bash "${REPO_ROOT}/configs/ds41-h200-tp2/run-ds-xtier.sh" "$@"
fi

# 1. One-time native C++ CPU engine + CUDA mailbox build on the real H200 host CPU
if [ "$FORCE_REBUILD_ENGINE" = 1 ] \
   || [ ! -f "${ENGINE_LIB_DIR}/libxtier_engine.so" ] \
   || [ ! -f "${ENGINE_LIB_DIR}/libxtier_mailbox.so" ] \
   || [ ! -f "${ENGINE_LIB_DIR}/libxtier_tables.so" ]; then
  echo "[service_entrypoint] Building host-tuned XTier native engine & mailbox into ${ENGINE_LIB_DIR}..."
  bash "${REPO_ROOT}/tools/build_engine.sh" "$CUDA_HOME"
fi

# 2. Optional pre-launch strict SGLang hook verification
if [ "$VERIFY_HOOKS" = 1 ]; then
  "$PY" "${REPO_ROOT}/tools/check_sglang.py" --strict
fi

# 3. Launch server in foreground (exec replaces shell so SIGTERM reaches SGLang cleanly)
cd "$REPO_ROOT"
exec bash "${REPO_ROOT}/configs/ds41-h200-tp2/run-ds-xtier.sh" "$@"
