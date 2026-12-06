#!/usr/bin/env bash
#
# Launch the interactive XProf UI for captured SoftWhere `.xplane.pb` traces.
#
# Usage:
#   ./tpu/view_xprof.sh                                  # local personal/xprof
#   ./tpu/view_xprof.sh --logdir /path/to/xprof_dir      # custom local logdir
#   ./tpu/view_xprof.sh --remote                         # SSH port-forward from TPU VM
#   ./tpu/view_xprof.sh --artifact entity/proj/xprof-id:latest  # download W&B artifact & view

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export PATH="$HOME/google-cloud-sdk/bin:$PATH"

if [[ -f "$SCRIPT_DIR/config.env" ]]; then
  # shellcheck disable=SC1091
  source "$SCRIPT_DIR/config.env"
fi

MODE="local"
LOGDIR="${SOFTWHERE_XPROF_DIR:-$REPO_ROOT/personal/xprof}"
PORT="${XPROF_PORT:-6006}"
VM_NAME="${VM_NAME:-softwhere-spot-1t}"
ZONE="${ZONE:-europe-west4-a}"
ARTIFACT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --remote)
      MODE="remote"
      shift
      ;;
    --logdir)
      LOGDIR="$2"
      shift 2
      ;;
    --port)
      PORT="$2"
      shift 2
      ;;
    --vm)
      VM_NAME="$2"
      shift 2
      ;;
    --zone)
      ZONE="$2"
      shift 2
      ;;
    --artifact)
      MODE="artifact"
      ARTIFACT="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

XPROF_BIN="$REPO_ROOT/.venv/bin/xprof"
PY_BIN="$REPO_ROOT/.venv/bin/python"

if [[ "$MODE" == "remote" ]]; then
  echo "==> Starting XProf on $VM_NAME ($ZONE) and forwarding http://localhost:$PORT"
  exec gcloud compute ssh "$VM_NAME" --zone="$ZONE" -- -L "${PORT}:localhost:${PORT}" \
    "source /etc/profile.d/softwhere-uv.sh && cd /mnt/data/softwhere && .venv/bin/xprof --logdir personal/xprof --port ${PORT}"
fi

if [[ "$MODE" == "artifact" ]]; then
  [[ -n "$ARTIFACT" ]] || { echo "ERROR: --artifact requires <entity/project/name:alias>" >&2; exit 1; }
  [[ -x "$PY_BIN" ]] || { echo "ERROR: $PY_BIN not found; run 'make prepare-cpu' first." >&2; exit 1; }
  DEST="$REPO_ROOT/personal/xprof/downloaded_$(date +%Y%m%d_%H%M%S)"
  echo "==> Downloading W&B XProf artifact '$ARTIFACT' -> $DEST"
  "$PY_BIN" - "$ARTIFACT" "$DEST" <<'PY'
import sys, wandb
art_ref, dest = sys.argv[1], sys.argv[2]
api = wandb.Api()
art = api.artifact(art_ref)
path = art.download(root=dest)
print(f"Downloaded XProf trace to: {path}")
PY
  LOGDIR="$DEST"
fi

[[ -x "$XPROF_BIN" ]] || { echo "ERROR: $XPROF_BIN not found; run 'uv sync --frozen --extra cpu' (or tpu/cuda)." >&2; exit 1; }
[[ -d "$LOGDIR" ]] || { echo "ERROR: logdir does not exist: $LOGDIR" >&2; exit 1; }

echo "==> Launching XProf UI on http://localhost:$PORT (logdir=$LOGDIR)"
exec "$XPROF_BIN" --logdir "$LOGDIR" --port "$PORT"
