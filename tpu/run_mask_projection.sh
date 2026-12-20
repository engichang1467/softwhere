#!/usr/bin/env bash
# Use a fresh study group for each run. Keep rank-specific data on the host.
set -euo pipefail
cd "$(dirname "$0")/.."
source tpu/study.sh
umask 077
[[ -s .env && -z "$(git status --porcelain)" ]]
export WANDB_MODE=online SOFTWHERE_AMP_DTYPE=bfloat16 PYTHONUNBUFFERED=1
unset WANDB_CONFIG_PATHS WANDB_PROGRAM WANDB_ARGS
unset WANDB_RUN_ID WANDB_RESUME WANDB_NAME WANDB_TAGS WANDB_NOTES SOFTWHERE_MAKE_TARGET
export WANDB_CONSOLE=off WANDB_DISABLE_CODE=true WANDB_SAVE_CODE=false WANDB__SAVE_REQUIREMENTS=false
export WANDB_DISABLE_GIT=true WANDB__DISABLE_META=true WANDB__DISABLE_MACHINE_INFO=true
export WANDB__DISABLE_STATS=true
if [[ $# == 1 && $1 =~ ^(screen|projection|order|signature)$ ]]; then
  name=screen
  args=(-m lookwhere.dense_mask_screen)
  if [[ $1 == screen ]]; then args+=(--compile); else args+=("--$1"); fi
  marker=metrics
elif [[ $# == 2 && $1 =~ ^4[23]$ && $2 == pack ]]; then
  name="mask-$1"
  args=(-m lookwhere.dense_mask_pack --seed "$1" --compile)
  marker=complete
else
  [[ $# == 2 && $1 =~ ^4[23]$ && $2 =~ ^(smoke|parity|diagnose|raw|stages|A|B|P[0-7]|L[PAB0-3])$ ]]
  name="mask-$1"
  args=(-m lookwhere.dense_mask_run --seed "$1" --role "$2")
  if [[ $2 != smoke && $2 != LP && $2 != parity && $2 != diagnose ]]; then
    args+=(--passes "${PASS42:?Supply seed 42 parity}" "${PASS43:?Supply seed 43 parity}")
  fi
  marker=complete
fi
start_study
trial "$name" "${args[@]}"
file="$out/$name/$marker.json"
test -s "$file"
sha256sum --check --quiet "$out/lock.sha256"
test -z "$(git status --porcelain)"
test "$(git rev-parse HEAD)" = "$(<"$out/commit")"
sha256sum "$file" > "$out/.confirmed"
mv "$out/.confirmed" "$out/confirmed.sha256"
echo "Checked $file"
