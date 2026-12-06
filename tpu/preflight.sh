#!/usr/bin/env bash
#
# TPU Builders Program pre-flight setup and diagnostics for europe-west4-a.
# Enables required APIs, checks gcloud alpha, and runs tpu_diagnostic.py to
# verify GPUS_ALL_REGIONS > 0 and PREEMPTIBLE_TPU_V6E quota.

set -euo pipefail

[[ -d "$HOME/google-cloud-sdk/bin" ]] && export PATH="$HOME/google-cloud-sdk/bin:$PATH"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ -f "$SCRIPT_DIR/config.env" ]] && source "$SCRIPT_DIR/config.env"

PROJECT_ID="${PROJECT_ID:-}"
ZONE="${ZONE:-europe-west4-a}"

command -v gcloud >/dev/null 2>&1 || {
  echo "ERROR: gcloud CLI not found. Install from https://cloud.google.com/sdk/docs/install" >&2
  exit 1
}

if [[ -n "$PROJECT_ID" && "$PROJECT_ID" != "YOUR_NEW_GCP_PROJECT_ID" ]]; then
  echo "==> Setting gcloud project: $PROJECT_ID"
  gcloud config set project "$PROJECT_ID"
else
  PROJECT_ID="$(gcloud config get-value project 2>/dev/null || true)"
  [[ -n "$PROJECT_ID" ]] || {
    echo "ERROR: Set PROJECT_ID in tpu/config.env or run 'gcloud config set project YOUR_PROJECT_ID'" >&2
    exit 1
  }
fi

echo "==> Active project: $PROJECT_ID | target zone: $ZONE"
echo "==> Enabling Compute Engine and Cloud TPU APIs"
gcloud services enable compute.googleapis.com tpu.googleapis.com

echo "==> Ensuring gcloud alpha components are installed"
gcloud components install alpha --quiet || true

echo "==> Running TPU Builders pre-flight diagnostic script"
DIAG_PATH="/tmp/tpu_diagnostic.py"
curl -sSL "https://gist.githubusercontent.com/RobMulla/ee1a530f9ff0bdb9aa5b493c7faf9aa2/raw/tpu_diagnostic.py" -o "$DIAG_PATH"
python3 "$DIAG_PATH"

cat <<EOF

==> Pre-flight checklist before provisioning in $ZONE:
  1. Confirm GPUS_ALL_REGIONS > 0 (if 0, link billing card/bank or email tpu-builders-support@google.com).
  2. Confirm PREEMPTIBLE_TPU_V6E quota in ${ZONE%-*} >= chips needed (1, 4, or 16).
  3. Configure 50% / 75% / 90% Billing budget alerts in the Cloud Console.
  4. Create your persistent Hyperdisk once:  ./tpu/create_disk.sh
  5. Launch your first Spot VM:              ./tpu/create_spot.sh
EOF
