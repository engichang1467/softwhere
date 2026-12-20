#!/usr/bin/env bash
# Run on an existing TPU host. Do not provision, download, or select a checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
source tpu/study.sh
umask 077

mode=${1:?Choose speed, pilot, study-a, disruption, hybrid, ownership, border or ranked}
case "$mode" in
  speed|pilot|study-a|disruption|hybrid|ownership|border|ranked) ;;
  *) echo "Expected speed, pilot, study-a, disruption, hybrid, ownership, border or ranked" >&2; exit 2 ;;
esac
shift
for option in "$@"; do
  case "$option" in
    --loader|--loader=*|--seed|--seed=*|--chunk|--chunk=*|--workers|--workers=*|--output|--output=*)
      echo "Use DENSE_* settings for loader, seed, chunk and workers. Output is assigned by the study." >&2
      exit 2 ;;
  esac
done
seed=${DENSE_SEED:-42}
[[ $seed == 42 || $seed == 43 ]] || { echo "Use seed 42 or 43" >&2; exit 2; }
loader=${DENSE_LOADER:-native}
args=("$mode" --loader "$loader" --seed "$seed" --groups personal/ade-neighbors
      --workers "${DENSE_WORKERS:-2}" --chunk "${DENSE_CHUNK:-1}")
if [[ $mode == speed ]]; then
  [[ $loader == ray-core && $# == 2 && $1 == --change && -z ${DENSE_LIMIT_FIT:-}${DENSE_LIMIT_EVAL:-} ]] ||
    { echo "Set DENSE_LOADER=ray-core and pass speed --change NAME" >&2; exit 2; }
elif [[ $mode == disruption || $mode == hybrid || $mode == ownership || $mode == border || $mode == ranked ]]; then
  [[ $loader == ray-cached && ${DENSE_WORKERS:-2} == 2 && ${DENSE_CHUNK:-1} == 1 &&
     -z ${DENSE_LIMIT_FIT:-}${DENSE_LIMIT_EVAL:-} &&
     ( $# == 0 || ( $# == 1 && ${1:-} == --preflight ) ) ]] ||
    { echo "Use DENSE_LOADER=ray-cached and $mode [--preflight] with no overrides" >&2; exit 2; }
elif [[ $mode == study-a ]]; then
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
if [[ $mode == disruption || $mode == hybrid || $mode == ownership || $mode == border || $mode == ranked ]]; then
  args=(--seed "$seed" --shared "personal/pr44-rfast${seed}/pilot-${seed}"
        --dense "personal/pr44-rdense${seed}/pilot-${seed}"
        --manifest personal/readout44/release/quality.json "$@")
elif [[ $mode == study-a || $# == 0 ]]; then
  [[ $# == 0 ]] || { echo "Study A requires the complete matrix" >&2; exit 2; }
  args+=(--budgets 16 72 128 136 219 --common --profile)
else
  args+=("$@")
fi
export WANDB_MODE="${WANDB_MODE:-online}" SOFTWHERE_AMP_DTYPE=bfloat16
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
start_ray=yes
if [[ $loader == native || ( $mode == hybrid && -n ${DENSE_LATENCY_SOURCE:-} && -z ${DENSE_SHAPE_SOURCE:-} ) ]]; then
  start_ray=no
fi
if [[ $mode == ownership || $mode == border || $mode == ranked ]]; then
  role=${DENSE_OWNERSHIP_ROLE:-}
  if [[ $mode == border || $mode == ranked ]]; then
    role=${DENSE_BORDER_ROLE:-}
    if [[ $mode == ranked ]]; then role=${DENSE_RANKED_ROLE:-}; fi
    if [[ $role == same || $role == rotate ]]; then
      [[ ${DENSE_SINGLE_SOURCE:-} =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] ||
        { echo "Set DENSE_SINGLE_SOURCE to the independent B1 group" >&2; exit 2; }
      args+=(--single-from "personal/$DENSE_SINGLE_SOURCE/$mode-$seed")
    fi
  fi
  case "$role" in
    score|single) ;;
    same|rotate) start_ray=no ;;
    *) echo "Choose score, single, same or rotate for the $mode study" >&2; exit 2 ;;
  esac
  args+=(--study "$mode" --role "$role")
fi
start_study
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 RAY_USAGE_STATS_ENABLED=0 RAY_DATA_DISABLE_PROGRESS_BARS=1
if [[ $start_ray == yes ]]; then
  [[ $loader == ray-cached || $loader == ray-array || $loader == ray-core || $loader == ray-data ]] || { echo "Unknown loader" >&2; exit 2; }
  address_file="$out/ray.address"
  cpu_py=${DENSE_CPU_PY:-$PWD/personal/cpu/bin/python}
  [[ -x $cpu_py ]] || { echo "Prepare the separate CPU + Ray environment first" >&2; exit 1; }
  TPU_VISIBLE_CHIPS="" TORCH_DEVICE_BACKEND_AUTOLOAD=0 SOFTWHERE_BACKEND=cpu \
    WANDB_MODE=disabled PYTHONPATH="$PWD" "$cpu_py" tpu/dense_ray_head.py \
    "$address_file" 12 > "$out/ray.log" 2>&1 &
  supervisor=$!
  stop_head() {
    local status=0
    kill -TERM "$supervisor" 2>/dev/null || status=$?
    wait "$supervisor" || status=$?
    return "$status"
  }
  trap 'stop_head || true' EXIT
  for ((i=0; i<90; i++)); do
    [[ -s $address_file ]] && break
    kill -0 "$supervisor" 2>/dev/null || { echo "Check $out/ray.log" >&2; exit 1; }
    sleep 1
  done
  [[ -s $address_file ]] || { echo "Ray startup timed out" >&2; exit 1; }
  DENSE_RAY_ADDRESS=$(<"$address_file")
  export DENSE_RAY_ADDRESS
fi
run="$out/$mode-$seed"
if [[ $mode == ownership || $mode == border || $mode == ranked ]]; then
  trial "$mode-$seed" -m lookwhere.dense_ownership_run "${args[@]}"
elif [[ $mode == hybrid ]]; then
  if [[ -n ${DENSE_LATENCY_SOURCE:-} ]]; then
    [[ $DENSE_LATENCY_SOURCE =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] ||
      { echo "Expected a previous hybrid scoring group" >&2; exit 2; }
    args+=(--timing-from "personal/$DENSE_LATENCY_SOURCE/hybrid-$seed")
  fi
  if [[ -n ${DENSE_SHAPE_SOURCE:-} ]]; then
    [[ -n ${DENSE_LATENCY_SOURCE:-} && $DENSE_SHAPE_SOURCE =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] ||
      { echo "Expected scoring and timing groups for a shape audit" >&2; exit 2; }
    args+=(--shape-from "personal/$DENSE_SHAPE_SOURCE/hybrid-$seed")
  fi
  trial "$mode-$seed" -m lookwhere.dense_hybrid_run "${args[@]}"
elif [[ $mode == disruption ]]; then
  trial "$mode-$seed" -m lookwhere.dense_shift_run "${args[@]}"
else
  trial "$mode-$seed" -m lookwhere.dense_replay "${args[@]}"
fi
if [[ $start_ray == yes ]]; then
  trap - EXIT
  # The address is unlinked before ray.init's context manager exits.
  # Require a successful shutdown as well as removal of the file.
  stop_head || { echo "Ray supervisor failed. Check $out/ray.log" >&2; exit 1; }
  test ! -e "$address_file"
fi
test -s "$run/complete.json"
sha256sum --check --quiet "$out/lock.sha256"
git diff --exit-code --quiet
git diff --cached --exit-code --quiet
test "$(git rev-parse HEAD)" = "$(<"$out/commit")"
sha256sum "$run/complete.json" > "$out/.confirmed"
mv "$out/.confirmed" "$out/confirmed.sha256"
echo "Checked $run/complete.json"
