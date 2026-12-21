#!/usr/bin/env bash
# Frozen color-pair scores or a separate two-question scoring profile.
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")/.."
: "${PILOT:?}" "${DATA:?}" "${CACHE:?}" "${TEACHER:?}"
: "${OFFLINE:?PR60 output root}" "${LOCALIZED:?PR61 output root}" "${SUPPORT:?New private output root}"
: "${MONITOR_PANE:?}" "${STUDY_LOCK:?}"
[[ $# = 2 && $1 =~ ^L[ACX]4[23]$ && $2 =~ ^(score|profile)$ ]] || exit 2
tag=$1
mode=$2
exec 9>"$STUDY_LOCK"
flock -n 9 || exit 77
receipt="$LOCALIZED/receipts/$tag-128.json"
out="$SUPPORT/$mode/$tag"
test ! -e "$out" && test ! -L "$out" || exit 3
test -s "$receipt"
test -s "$LOCALIZED/main1/$tag/complete.json"
if [[ "$mode" = profile ]];then test -s "$SUPPORT/score/$tag/complete.json";fi
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled PYTHONHASHSEED=0
export SOFTWHERE_BACKEND=tpu PYTHONPATH="$PWD:$PWD/lookwhere"
mkdir -p "$SUPPORT/captures"
test "$(df -Pk "$SUPPORT" | awk 'NR==2 {print $4}')" -gt 6000000
job=$(mktemp -d "$SUPPORT/captures/$tag-$mode.XXXXXX")
finish() {
    local rc=$?
    if [[ -n ${watcher:-} ]]; then
        kill -TERM "$watcher" 2>/dev/null || :
        wait "$watcher" || :
    fi
    printf '%d\n' "$rc" > "$job/exit"
}
trap finish EXIT
python3 -u tpu/observe41.py "$job/sensor.jsonl" --pane "$MONITOR_PANE" 9>&- >"$job/observer.log" 2>&1 &
watcher=$!
date +%s.%N > "$job/begin"
./tpu/run_tpu_dist.sh -m tools.replay_textaware_support --mode "$mode" \
    --pilot "$PILOT" --panels "$OFFLINE/private/locked" --root "$OFFLINE/private/ade" \
    --captions "$DATA" --cache-dir "$CACHE" --lookwhere-checkpoint "$TEACHER" \
    --receipt "$receipt" --output "$LOCALIZED/fits" --earlier "$LOCALIZED/main1" \
    --result "$out" --trial "${tag:0:2}" --seed "${tag:2:2}" --stop 128
date +%s.%N > "$job/end"
test -s "$job/sensor.jsonl"
