#!/usr/bin/env bash
#
# Provision a Compute Engine Spot TPU v6e VM in europe-west4-a for TorchTPU
# porting, smoke tests, and interactive experimentation.
#
# Defaults:
#   Phase 1 (port & exp1-7):  ct6e-standard-1t (1 chip, 32 GiB HBM)
#   Phase 2 (tpu_dist & kNN): ct6e-standard-4t (4 chips, 128 GiB HBM)

set -euo pipefail

[[ -d "$HOME/google-cloud-sdk/bin" ]] && export PATH="$HOME/google-cloud-sdk/bin:$PATH"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ -f "$SCRIPT_DIR/config.env" ]] && source "$SCRIPT_DIR/config.env"

ZONE="${ZONE:-europe-west4-a}"
VM_NAME="${VM_NAME:-softwhere-spot-1t}"
MACHINE_TYPE="${MACHINE_TYPE:-ct6e-standard-1t}"
DISK_NAME="${DISK_NAME:-softwhere-data}"
DISK_DEVICE_NAME="${DISK_DEVICE_NAME:-data-disk}"
BOOT_DISK_SIZE="${BOOT_DISK_SIZE:-100GB}"
IMAGE_PROJECT="${IMAGE_PROJECT:-ubuntu-os-accelerator-images}"
IMAGE_FAMILY="${IMAGE_FAMILY:-ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e}"
ATTACH_DISK=1
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --name) VM_NAME="$2"; shift 2 ;;
    --machine-type) MACHINE_TYPE="$2"; shift 2 ;;
    --zone) ZONE="$2"; shift 2 ;;
    --disk) DISK_NAME="$2"; ATTACH_DISK=1; shift 2 ;;
    --no-disk) ATTACH_DISK=0; shift ;;
    --boot-disk-size) BOOT_DISK_SIZE="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      cat <<USAGE
Usage: $0 [options]
  --name NAME               VM name (default: $VM_NAME)
  --machine-type TYPE       ct6e-standard-1t | ct6e-standard-4t | ct6e-standard-8t (default: $MACHINE_TYPE)
  --zone ZONE               GCP zone (default: $ZONE)
  --disk NAME               Persistent Hyperdisk name to attach (default: $DISK_NAME)
  --no-disk                 Launch without attaching a separate Hyperdisk
  --boot-disk-size SIZE     Boot disk size (default: $BOOT_DISK_SIZE; GCE default is only 10GB)
  --dry-run                 Print the gcloud command without executing it
USAGE
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

CMD=(
  gcloud compute instances create "$VM_NAME"
  --zone="$ZONE"
  --machine-type="$MACHINE_TYPE"
  --provisioning-model=SPOT
  --instance-termination-action=DELETE
  --maintenance-policy=TERMINATE
  --image-project="$IMAGE_PROJECT"
  --image-family="$IMAGE_FAMILY"
  --boot-disk-size="$BOOT_DISK_SIZE"
  --metadata-from-file="startup-script=$SCRIPT_DIR/startup.sh"
)

if [[ "$MACHINE_TYPE" == "ct6e-standard-8t" ]]; then
  CMD+=(--threads-per-core=1)
fi

if [[ "$ATTACH_DISK" == "1" && -n "$DISK_NAME" ]]; then
  CMD+=(--disk="name=$DISK_NAME,device-name=$DISK_DEVICE_NAME,mode=rw,boot=no")
fi

if [[ "$DRY_RUN" == "1" ]]; then
  printf '%q ' "${CMD[@]}"
  echo
  exit 0
fi

command -v gcloud >/dev/null 2>&1 || { echo "ERROR: gcloud not found" >&2; exit 1; }

echo "==> Creating Spot TPU v6e VM '$VM_NAME' ($MACHINE_TYPE) in $ZONE"
"${CMD[@]}"

cat <<EOF

==> Spot VM '$VM_NAME' requested. Next steps:
  SSH:              gcloud compute ssh $VM_NAME --zone=$ZONE
  Live tpu-top:     VM_NAME=$VM_NAME ZONE=$ZONE make tpu-top-window
  Split tmux+top:   VM_NAME=$VM_NAME ZONE=$ZONE make tpu-tmux
  Delete when done: gcloud compute instances delete $VM_NAME --zone=$ZONE --quiet
EOF
