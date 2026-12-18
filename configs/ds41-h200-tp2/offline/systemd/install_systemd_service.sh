#!/usr/bin/env bash
# Install and enable the systemd auto-start service for DeepSeek-V4.1-Flash-1214 on 2x H200 (air-gapped Docker).
#
# Usage (on the target Ubuntu 24.04 H200 server after install_host_offline.sh phase2):
#   sudo bash scripts/install_systemd_service.sh
#
# Optional overrides:
#   SERVICE_NAME=ds41-h200-xtier
#   ENV_FILE=/etc/xtier/ds41-h200-xtier.env
#   START_NOW=0              set 1 to immediately start the service after enabling
#   FORCE_OVERWRITE_ENV=0    set 1 to overwrite an existing /etc/xtier/ds41-h200-xtier.env
#   DRYRUN=1                 print planned actions without touching /etc
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
# Support running either from repo (configs/ds41-h200-tp2/offline/systemd/) or unpacked bundle (scripts/)
if [ -f "$SCRIPT_DIR/ds41-h200-xtier.service" ]; then
  UNIT_SRC="$SCRIPT_DIR/ds41-h200-xtier.service"
  ENV_SRC="$SCRIPT_DIR/ds41-h200-xtier.env.example"
elif [ -f "$SCRIPT_DIR/../systemd/ds41-h200-xtier.service" ]; then
  UNIT_SRC="$SCRIPT_DIR/../systemd/ds41-h200-xtier.service"
  ENV_SRC="$SCRIPT_DIR/../systemd/ds41-h200-xtier.env.example"
else
  echo "ERROR: ds41-h200-xtier.service not found beside $SCRIPT_DIR" >&2
  exit 1
fi

SERVICE_NAME=${SERVICE_NAME:-ds41-h200-xtier}
UNIT_DST="/etc/systemd/system/${SERVICE_NAME}.service"
ENV_FILE=${ENV_FILE:-/etc/xtier/${SERVICE_NAME}.env}
START_NOW=${START_NOW:-0}
FORCE_OVERWRITE_ENV=${FORCE_OVERWRITE_ENV:-0}
DRYRUN=${DRYRUN:-0}

if [ "$DRYRUN" = 1 ]; then
  cat <<EOF
UNIT_SRC=$UNIT_SRC
UNIT_DST=$UNIT_DST
ENV_SRC=$ENV_SRC
ENV_FILE=$ENV_FILE
START_NOW=$START_NOW
EOF
  exit 0
fi

if [ "$(id -u)" -ne 0 ]; then
  echo "ERROR: please run as root (sudo bash $0)" >&2
  exit 1
fi

mkdir -p "$(dirname "$ENV_FILE")"
if [ ! -f "$ENV_FILE" ] || [ "$FORCE_OVERWRITE_ENV" = 1 ]; then
  cp -f "$ENV_SRC" "$ENV_FILE"
  chmod 0640 "$ENV_FILE"
  echo "Installed env template -> $ENV_FILE"
else
  echo "Preserving existing env file -> $ENV_FILE (set FORCE_OVERWRITE_ENV=1 to overwrite)"
fi

cp -f "$UNIT_SRC" "$UNIT_DST"
chmod 0644 "$UNIT_DST"
echo "Installed systemd unit -> $UNIT_DST"

systemctl daemon-reload
systemctl enable "${SERVICE_NAME}.service"

if [ "$START_NOW" = 1 ]; then
  systemctl restart "${SERVICE_NAME}.service"
  systemctl status --no-pager "${SERVICE_NAME}.service" || true
else
  cat <<EOF

Service '${SERVICE_NAME}.service' is installed and enabled for boot auto-start.
Next steps:
  1. Review and customize host paths / CPU threads / NO_NVLINK / ENGRAM in:
       sudo nano $ENV_FILE
  2. Start the service now and follow logs:
       sudo systemctl start ${SERVICE_NAME}.service
       journalctl -u ${SERVICE_NAME}.service -f
  3. Health check once "The server is fired up" appears:
       curl -s http://127.0.0.1:18194/health
EOF
fi
