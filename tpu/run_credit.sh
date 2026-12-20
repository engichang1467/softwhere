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
export WANDB_LOG_XPROF_ARTIFACT=true
[[ ( $# == 2 || $# == 3 ) && $1 =~ ^4[23]$ ]]
name="credit-$1"
args=(-m lookwhere.dense_credit_run --seed "$1" --arm "$2")
case ${WANDB_GROUP:-} in
  pr56-*) [[ ${3:-} == --weight-study ]] || exit 2 ;;
  pr57-*) [[ ${3:-} == --retention-study ]] || exit 2 ;;
esac
if [[ $# == 3 && $3 == --retention-study ]]; then
  [[ $2 =~ ^(smoke|targets|control|metric|protect|combined|shuffled)$ ]]
  args+=(--retention-study)
elif [[ $# == 3 && $3 == --weight-study ]]; then
  [[ $2 =~ ^(smoke|targets|control|exchange1|replay1|(uniform|flip)_(exchange|replay))$ ]]
  args+=(--weight-study)
elif [[ $# == 3 ]]; then
  [[ $3 == --live-study && $2 =~ ^(smoke|targets|control|(live_)?(exchange|replay))$ ]]
  args+=(--live-study)
else
  [[ $2 =~ ^(smoke|targets|control|exchange1?|replay1?)$ ]]
fi
if [[ $2 != smoke && $2 != targets ]]; then
  [[ ${TARGETS:?Supply the target study group} =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || exit 2
  args+=(--targets "personal/$TARGETS/$name")
fi
start_study
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 RAY_USAGE_STATS_ENABLED=0 RAY_DATA_DISABLE_PROGRESS_BARS=1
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
run="$out/$name"
credit_monitor_gate() {
  TPU_VISIBLE_CHIPS="" TORCH_DEVICE_BACKEND_AUTOLOAD=0 SOFTWHERE_BACKEND=cpu \
    WANDB_MODE=disabled PYTHONPATH="$PWD" "$cpu_py" -B tpu/validate_credit_monitor.py "$@"
}
# Read the existing monitor pane, never start a second accelerator client.
"$cpu_py" tpu/observe41.py "$out/monitor.jsonl" --pane "${CREDIT_PANE:-softwhere:0.1}" &
observer=$!
stop_monitor() {
  kill -TERM "$observer" 2>/dev/null || true
  wait "$observer" 2>/dev/null || true
}
trap 'stop_monitor; stop_head || true' EXIT
if [[ ${3:-} == --weight-study || ${3:-} == --retention-study ]]; then
  credit_monitor_gate ready "$out/monitor.jsonl" "${CREDIT_PANE:-softwhere:0.1}"
  kill -0 "$observer" 2>/dev/null || { echo "Monitor exited before measurement" >&2; exit 1; }
fi
trial "$name" "${args[@]}"
stop_monitor
if [[ -s $out/monitor.jsonl ]]; then
  mv "$out/monitor.jsonl" "$run/monitor.jsonl"
fi
trap - EXIT
# The address is unlinked before ray.init's context manager exits.
# Require a successful shutdown as well as removal of the file.
stop_head || { echo "Ray supervisor failed. Check $out/ray.log" >&2; exit 1; }
test ! -e "$address_file"
test -s "$run/complete.json"
if [[ ${3:-} == --weight-study || ${3:-} == --retention-study ]]; then
  credit_monitor_gate coverage "$run" "$2"
fi
sha256sum --check --quiet "$out/lock.sha256"
test -z "$(git status --porcelain)"
test "$(git rev-parse HEAD)" = "$(<"$out/commit")"
if [[ ${3:-} == --retention-study ]]; then
  sha256sum "$run/monitor.jsonl" | cut -c1-64 > "$out/monitor.sha256"
fi
sha256sum "$run/complete.json" > "$out/.confirmed"
mv "$out/.confirmed" "$out/confirmed.sha256"
echo "Checked $run/complete.json"
