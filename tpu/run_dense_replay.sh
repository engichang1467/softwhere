#!/usr/bin/env bash
# Run on an existing TPU host. Do not provision, download, or select a checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
source tpu/study.sh
umask 077

mode=${1:?Choose pilot or study-a}
case "$mode" in
  pilot|study-a) ;;
  *) echo "Expected pilot or study-a" >&2; exit 2 ;;
esac
shift
seed=${DENSE_SEED:-42}
[[ $seed == 42 || $seed == 43 ]] || { echo "Use seed 42 or 43" >&2; exit 2; }
args=("$mode" --seed "$seed" --groups personal/ade-neighbors
      --workers "${DENSE_WORKERS:-2}" --chunk "${DENSE_CHUNK:-1}")
if [[ $mode == study-a ]]; then
  args+=(--registration "${DENSE_REGISTRATION:?Provide the locked preregistration record}"
         --registration-sha256 "${DENSE_SHA256:?Provide the previously published digest}")
  if [[ -n ${DENSE_LIMIT_FIT:-}${DENSE_LIMIT_EVAL:-} ]]; then
    echo "Study A cannot use pilot limits" >&2
    exit 2
  fi
elif [[ -n ${DENSE_LIMIT_FIT:-}${DENSE_LIMIT_EVAL:-} ]]; then
  args+=(--limit-fit "${DENSE_LIMIT_FIT:?Missing pilot fitting count}"
         --limit-eval "${DENSE_LIMIT_EVAL:?Missing pilot evaluation count}")
fi
if [[ $mode == study-a || $# == 0 ]]; then
  [[ $# == 0 ]] || { echo "Study A requires the complete matrix" >&2; exit 2; }
  args+=(--budgets 16 72 128 136 219 --common --profile)
else
  args+=("$@")
fi
export WANDB_MODE="${WANDB_MODE:-online}" SOFTWHERE_AMP_DTYPE=bfloat16
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
start_study
run="$out/$mode-$seed"
trial "$mode-$seed" -m lookwhere.dense_replay "${args[@]}"
test -s "$run/complete.json"
sha256sum --check --quiet "$out/lock.sha256"
git diff --exit-code --quiet
echo "Checked $run/complete.json"
