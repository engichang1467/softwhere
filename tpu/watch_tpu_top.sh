#!/usr/bin/env bash
#
# Display live `tpu-top` (or `tpu-info --streaming`) in the current terminal or
# spawn it inside a dedicated local terminal window alongside your main shell.
#
# Usage:
#   ./tpu/watch_tpu_top.sh                       # inline SSH TTY
#   ./tpu/watch_tpu_top.sh --window              # open dedicated local terminal window
#   ./tpu/watch_tpu_top.sh --tpu-info            # fallback to tpu-info --streaming
#   ./tpu/watch_tpu_top.sh --local               # run directly when already on the TPU VM

set -euo pipefail

[[ -d "$HOME/google-cloud-sdk/bin" ]] && export PATH="$HOME/google-cloud-sdk/bin:$PATH"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ -f "$SCRIPT_DIR/config.env" ]] && source "$SCRIPT_DIR/config.env"

ZONE="${ZONE:-europe-west4-a}"
VM_NAME="${VM_NAME:-softwhere-spot-1t}"
OPEN_WINDOW=0
LOCAL_MODE=0
USE_TPU_INFO=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --name) VM_NAME="$2"; shift 2 ;;
    --zone) ZONE="$2"; shift 2 ;;
    --window) OPEN_WINDOW=1; shift ;;
    --local) LOCAL_MODE=1; shift ;;
    --tpu-info) USE_TPU_INFO=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      cat <<USAGE
Usage: $0 [--name VM_NAME] [--zone europe-west4-a] [--window] [--tpu-info] [--local] [--dry-run]
  --window    Launch tpu-top inside a separate local terminal window
  --tpu-info  Stream Google's tpu-info CLI instead of tpu-top TUI
  --local     Run directly on the current TPU VM (skip gcloud SSH)
  --dry-run   Print the command without executing it
USAGE
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

if [[ "$USE_TPU_INFO" == "1" ]]; then
  REMOTE_TOOL='export PATH="/mnt/data/bin:$HOME/.local/bin:$PATH"; export TERM=xterm-256color; tpu-info --streaming'
  TITLE="tpu-info ($VM_NAME)"
else
  REMOTE_TOOL='export PATH="/mnt/data/bin:$HOME/.local/bin:$PATH"; export TERM=xterm-256color; if command -v tpu-top >/dev/null 2>&1; then exec tpu-top; else echo "tpu-top not installed yet; falling back to tpu-info --streaming"; exec tpu-info --streaming; fi'
  TITLE="tpu-top ($VM_NAME)"
fi

if [[ "$LOCAL_MODE" == "1" ]]; then
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "bash -lc $(printf '%q' "$REMOTE_TOOL")"
    exit 0
  fi
  exec bash -lc "$REMOTE_TOOL"
fi

SSH_CMD=(gcloud compute ssh "$VM_NAME" --zone="$ZONE" -- -t "$REMOTE_TOOL")

if [[ "$OPEN_WINDOW" == "0" ]]; then
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '%q ' "${SSH_CMD[@]}"
    echo
    exit 0
  fi
  command -v gcloud >/dev/null 2>&1 || { echo "ERROR: gcloud not found" >&2; exit 1; }
  exec "${SSH_CMD[@]}"
fi

# Build a shell snippet that keeps the spawned window open if SSH exits with an error.
printf -v ESCAPED_SSH '%q ' "${SSH_CMD[@]}"
WINDOW_RUNNER="${ESCAPED_SSH}; rc=\$?; if [ \$rc -ne 0 ]; then echo; echo \"[exited with status \$rc - press Enter to close]\"; read -r _; fi"

run_term() {
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '%q ' "$@"
    echo
    return 0
  fi
  command -v gcloud >/dev/null 2>&1 || { echo "ERROR: gcloud not found" >&2; exit 1; }
  nohup "$@" >/dev/null 2>&1 &
  echo "==> Opened $TITLE in a new terminal window (pid $!)."
}

if command -v kitty >/dev/null 2>&1; then
  run_term kitty --title "$TITLE" bash -lc "$WINDOW_RUNNER"
elif command -v alacritty >/dev/null 2>&1; then
  run_term alacritty --title "$TITLE" -e bash -lc "$WINDOW_RUNNER"
elif command -v wezterm >/dev/null 2>&1; then
  run_term wezterm start -- bash -lc "$WINDOW_RUNNER"
elif command -v gnome-terminal >/dev/null 2>&1; then
  run_term gnome-terminal --title="$TITLE" -- bash -lc "$WINDOW_RUNNER"
elif command -v konsole >/dev/null 2>&1; then
  run_term konsole -p "tabtitle=$TITLE" -e bash -lc "$WINDOW_RUNNER"
elif command -v x-terminal-emulator >/dev/null 2>&1; then
  run_term x-terminal-emulator -e bash -lc "$WINDOW_RUNNER"
elif command -v xterm >/dev/null 2>&1; then
  run_term xterm -T "$TITLE" -e bash -lc "$WINDOW_RUNNER"
else
  echo "ERROR: No supported GUI terminal emulator found (tried kitty, alacritty, wezterm, gnome-terminal, konsole, x-terminal-emulator, xterm)." >&2
  echo "Run inline instead:  ./tpu/watch_tpu_top.sh --name $VM_NAME --zone $ZONE" >&2
  exit 1
fi
