#!/usr/bin/env bash
# Frozen color-pair scores or a separate two-question scoring profile.
set -euo pipefail
umask 077
# A launcher started from nohup or a non-interactive background job can
# inherit ignored signals. Bash cannot trap these without a fresh exec.
if [[ $(trap -p HUP INT TERM) == *"trap -- '' SIG"* ]]; then
    exec env --default-signal=HUP,INT,TERM bash "$0" "$@"
fi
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
worker=
watcher=
success=0
finish() {
    local rc=$? pid
    trap - EXIT
    trap '' HUP INT TERM
    # An interrupted shell can enter EXIT with the last command's zero status.
    if (( rc == 0 && !success )); then rc=1; fi
    printf '%d\n' "$rc" > "$job/exit" || rc=1
    for pid in "$worker" "$watcher"; do
        if [[ -n $pid ]]; then kill -TERM "$pid" 2>/dev/null || :; fi
    done
    for pid in "$worker" "$watcher"; do
        if [[ -n $pid ]]; then wait "$pid" 2>/dev/null || :; fi
    done
    exit "$rc"
}
trap finish EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
date +%s.%N > "$job/begin"
python3 -u tpu/observe41.py "$job/sensor.jsonl" --pane "$MONITOR_PANE" 9>&- >"$job/observer.log" 2>&1 &
watcher=$!
# A background worker makes wait interruptible even for launcher-only signals.
./tpu/run_tpu_dist.sh -m tools.replay_textaware_support --mode "$mode" \
    --pilot "$PILOT" --panels "$OFFLINE/private/locked" --root "$OFFLINE/private/ade" \
    --captions "$DATA" --cache-dir "$CACHE" --lookwhere-checkpoint "$TEACHER" \
    --receipt "$receipt" --output "$LOCALIZED/fits" --earlier "$LOCALIZED/main1" \
    --result "$out" --trial "${tag:0:2}" --seed "${tag:2:2}" --stop 128 &
worker=$!
rc=0
wait -n -p ended "$worker" "$watcher" || rc=$?
if [[ ${ended:-} == "$watcher" ]]; then
    watcher=
    echo "Observer exited before the worker completed" >&2
    exit 1
fi
[[ ${ended:-} == "$worker" ]] || exit 1
worker=
(( rc == 0 )) || exit "$rc"
date +%s.%N > "$job/end"
kill -TERM "$watcher"
wait "$watcher" || rc=$?
watcher=
(( rc == 0 || rc == 143 )) || exit 1

terminal=complete.json
if [[ $mode == profile ]]; then terminal=capture.json; fi
for path in "$job/begin" "$job/end" "$job/sensor.jsonl" "$out/$terminal"; do
    [[ -f $path && ! -L $path && -s $path ]] || { echo "Missing launcher evidence: ${path##*/}" >&2; exit 1; }
done
success=1
