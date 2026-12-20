#!/usr/bin/env bash
# Use a fresh group and verified references on the existing four-chip host.
set -euo pipefail
cd "$(dirname "$0")/.."
source tpu/study.sh
umask 077
seed=${1:?Pass seed 42 or 43}
role=${2:?Pass reference, A, B, C or D}
[[ $# -ge 2 && $# -le 3 && $seed =~ ^4[23]$ && $role =~ ^(reference|A|B|C|D)$ ]]
[[ $# -eq 2 || ( $role == A && $3 == --preflight ) ]]
[[ -s .env && -z "$(git status --porcelain)" ]]
export WANDB_MODE=online SOFTWHERE_AMP_DTYPE=bfloat16 PYTHONUNBUFFERED=1
unset WANDB_RUN_ID WANDB_RESUME WANDB_NAME
args=(--seed "$seed")
if [[ $role == reference ]]; then
  args+=(--reference)
elif [[ $# -eq 3 ]]; then
  args+=(--preflight)
else
  if [[ $role == B ]]; then args+=(--rotate); fi
  if [[ $role == C || $role == D ]]; then args+=(--audit "$role"); fi
  group=${PHYSICAL_REFERENCE:?Supply a verified reference group}
  [[ $group =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]
  args+=(--source "$group")
fi
start_study
trial "physical-$seed" -m lookwhere.dense_physical_run "${args[@]}"
file="$out/physical-$seed/complete.json"
test -s "$file"
sha256sum --check --quiet "$out/lock.sha256"
test -z "$(git status --porcelain)"
test "$(git rev-parse HEAD)" = "$(<"$out/commit")"
sha256sum "$file" > "$out/.confirmed"
mv "$out/.confirmed" "$out/confirmed.sha256"
echo "Checked $file"
