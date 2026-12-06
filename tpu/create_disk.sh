#!/usr/bin/env bash
#
# Create a persistent Hyperdisk in europe-west4-a for datasets, uv caches,
# isolated tpu-top tools, and checkpoints. TPU v6e requires hyperdisk-balanced
# or hyperdisk-ml (standard pd-balanced/pd-ssd are not supported on v6e).

set -euo pipefail

[[ -d "$HOME/google-cloud-sdk/bin" ]] && export PATH="$HOME/google-cloud-sdk/bin:$PATH"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ -f "$SCRIPT_DIR/config.env" ]] && source "$SCRIPT_DIR/config.env"

ZONE="${ZONE:-europe-west4-a}"
DISK_NAME="${DISK_NAME:-softwhere-data}"
DISK_SIZE="${DISK_SIZE:-200GB}"
DISK_TYPE="${DISK_TYPE:-hyperdisk-balanced}"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --name) DISK_NAME="$2"; shift 2 ;;
    --size) DISK_SIZE="$2"; shift 2 ;;
    --zone) ZONE="$2"; shift 2 ;;
    --type) DISK_TYPE="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--name NAME] [--size 200GB] [--zone europe-west4-a] [--type hyperdisk-balanced|hyperdisk-ml] [--dry-run]"
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

CMD=(
  gcloud compute disks create "$DISK_NAME"
  --zone="$ZONE"
  --size="$DISK_SIZE"
  --type="$DISK_TYPE"
)

if [[ "$DRY_RUN" == "1" ]]; then
  printf '%q ' "${CMD[@]}"
  echo
  exit 0
fi

command -v gcloud >/dev/null 2>&1 || { echo "ERROR: gcloud not found" >&2; exit 1; }

if gcloud compute disks describe "$DISK_NAME" --zone="$ZONE" >/dev/null 2>&1; then
  echo "==> Hyperdisk '$DISK_NAME' already exists in $ZONE; skipping creation."
  exit 0
fi

echo "==> Creating $DISK_TYPE disk '$DISK_NAME' ($DISK_SIZE) in $ZONE"
"${CMD[@]}"
