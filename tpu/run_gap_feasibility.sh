#!/usr/bin/env bash
# Single B1 diagnostic session on an existing four-chip host. No downloads or training.
set -euo pipefail
cd "$(dirname "$0")/.."
source tpu/study.sh
umask 077
seed=${1:?Pass seed 42 or 43}
role=${2:?Pass A or B}
[[ $# -ge 2 && $# -le 3 && $seed =~ ^4[23]$ && $role =~ ^[AB]$ ]]
[[ $# -eq 2 || $3 == --preflight ]]
[[ -s .env && -z "$(git status --porcelain)" ]]
export WANDB_MODE=online SOFTWHERE_AMP_DTYPE=bfloat16 PYTHONUNBUFFERED=1
unset WANDB_RUN_ID WANDB_RESUME WANDB_NAME
args=(--seed "$seed")
if [[ $role == B ]]; then args+=(--rotate); fi
if [[ $# -eq 3 ]]; then args+=(--preflight); fi
start_study
trial "cost-$seed" -m lookwhere.dense_gap_run "${args[@]}"
file="$out/cost-$seed/complete.json"
test -s "$file"
sha256sum --check --quiet "$out/lock.sha256"
test -z "$(git status --porcelain)"
test "$(git rev-parse HEAD)" = "$(<"$out/commit")"
sha256sum "$file" > "$out/.confirmed"
mv "$out/.confirmed" "$out/confirmed.sha256"
echo "Checked $file"
