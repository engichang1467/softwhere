#!/usr/bin/env bash
#
# Attach to (or create) a persistent `tmux` session on the TPU VM with live
# `tpu-top` visible in the top pane and an interactive shell in the bottom pane.
#
# Usage:
#   ./tpu/attach_tmux.sh [--name VM_NAME] [--zone europe-west4-a] [--session softwhere] [--local]

set -euo pipefail

[[ -d "$HOME/google-cloud-sdk/bin" ]] && export PATH="$HOME/google-cloud-sdk/bin:$PATH"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ -f "$SCRIPT_DIR/config.env" ]] && source "$SCRIPT_DIR/config.env"

ZONE="${ZONE:-europe-west4-a}"
VM_NAME="${VM_NAME:-softwhere-spot-1t}"
SESSION="softwhere"
LOCAL_MODE=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --name) VM_NAME="$2"; shift 2 ;;
    --zone) ZONE="$2"; shift 2 ;;
    --session) SESSION="$2"; shift 2 ;;
    --local) LOCAL_MODE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--name VM_NAME] [--zone europe-west4-a] [--session softwhere] [--local] [--dry-run]"
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

read -r -d '' REMOTE_TMUX_CMD <<EOF || true
export PATH="/mnt/data/bin:\$HOME/.local/bin:\$PATH"
export TERM=xterm-256color
WORKDIR="\$HOME"
[[ -d /mnt/data/softwhere ]] && WORKDIR="/mnt/data/softwhere"
if ! command -v tmux >/dev/null 2>&1; then
  echo "ERROR: tmux is not installed on this VM (run: sudo apt-get update && sudo apt-get install -y tmux)" >&2
  exit 1
fi
if ! tmux has-session -t "$SESSION" 2>/dev/null; then
  MONITOR_CMD='if command -v tpu-top >/dev/null 2>&1; then tpu-top; else tpu-info --streaming; fi'
  tmux new-session -d -s "$SESSION" -c "\$WORKDIR" "bash -lc '\$MONITOR_CMD; exec bash'"
  tmux split-window -v -p 55 -t "$SESSION":0.0 -c "\$WORKDIR"
  tmux select-pane -t "$SESSION":0.1
fi
exec tmux attach-session -t "$SESSION"
EOF

if [[ "$LOCAL_MODE" == "1" ]]; then
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "bash -lc $(printf '%q' "$REMOTE_TMUX_CMD")"
    exit 0
  fi
  exec bash -lc "$REMOTE_TMUX_CMD"
fi

SSH_CMD=(gcloud compute ssh "$VM_NAME" --zone="$ZONE" -- -t "$REMOTE_TMUX_CMD")
if [[ "$DRY_RUN" == "1" ]]; then
  printf '%q ' "${SSH_CMD[@]}"
  echo
  exit 0
fi

command -v gcloud >/dev/null 2>&1 || { echo "ERROR: gcloud not found" >&2; exit 1; }
exec "${SSH_CMD[@]}"
