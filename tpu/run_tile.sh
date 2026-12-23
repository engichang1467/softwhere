#!/usr/bin/env bash
# K72 frozen B1 scoring. Keep private input records on the original cloud host.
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
[[ $# == 2 && $1 =~ ^4[23]$ && $2 =~ ^(smoke|grid|native|matched|soft|soft_shift|teacher|teacher_shift)$ ]]
[[ ${WANDB_GROUP:-} == "pr58-$2$1" && -s personal/tile-screen.json ]]
name="credit-$1"
start_study
cpu_py=${DENSE_CPU_PY:-$PWD/personal/cpu/bin/python}
[[ -x $cpu_py && ! -L personal/tile-screen.json && ${TILE_SCREEN_SHA256:-} =~ ^[0-9a-f]{64}$ ]]
[[ $(sha256sum personal/tile-screen.json | cut -c1-64) == "$TILE_SCREEN_SHA256" ]]
export TILE_SCREEN_SHA256
TPU_VISIBLE_CHIPS="" TORCH_DEVICE_BACKEND_AUTOLOAD=0 SOFTWHERE_BACKEND=cpu \
  WANDB_MODE=disabled PYTHONPATH="$PWD" "$cpu_py" -B - "$(<"$out/commit")" <<'PY'
import json, sys
from pathlib import Path
from lookwhere.dense_tile_screen import require_screen
require_screen(json.loads(Path("personal/tile-screen.json").read_bytes()), sys.argv[1])
PY
"$cpu_py" tpu/observe41.py "$out/monitor.jsonl" --pane "${CREDIT_PANE:-softwhere:0.1}" &
observer=$!
stop_monitor() {
  kill -TERM "$observer" 2>/dev/null || true
  wait "$observer" 2>/dev/null || true
}
trap stop_monitor EXIT
TPU_VISIBLE_CHIPS="" TORCH_DEVICE_BACKEND_AUTOLOAD=0 SOFTWHERE_BACKEND=cpu \
  WANDB_MODE=disabled PYTHONPATH="$PWD" "$cpu_py" -B tpu/validate_credit_monitor.py \
  ready "$out/monitor.jsonl" "${CREDIT_PANE:-softwhere:0.1}"
kill -0 "$observer"
trial "$name" -m lookwhere.dense_tile_run --seed "$1" --arm "$2"
kill -0 "$observer"
stop_monitor
trap - EXIT
run="$out/$name"
test -s "$out/monitor.jsonl"
test -s "$run/complete.json"
mv "$out/monitor.jsonl" "$run/monitor.jsonl"
TPU_VISIBLE_CHIPS="" TORCH_DEVICE_BACKEND_AUTOLOAD=0 SOFTWHERE_BACKEND=cpu \
  WANDB_MODE=disabled PYTHONPATH="$PWD" "$cpu_py" -B - "$run" <<'PY'
import sys
from pathlib import Path
from lookwhere.dense_tile_windows import windows
windows(Path(sys.argv[1]))
PY
sha256sum --check --quiet "$out/lock.sha256"
test -z "$(git status --porcelain)"
test "$(git rev-parse HEAD)" = "$(<"$out/commit")"
sha256sum "$run/monitor.jsonl" | cut -c1-64 > "$out/monitor.sha256"
sha256sum "$run/complete.json" > "$out/.confirmed"
mv "$out/.confirmed" "$out/confirmed.sha256"
echo "Checked $run/complete.json"
