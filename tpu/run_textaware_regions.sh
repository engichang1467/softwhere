#!/usr/bin/env bash
# Run from the SoftWhere checkout on a four-rank host. No new resources.
set -euo pipefail
umask 077
: "${PILOT:?}" "${DATA:?}" "${CACHE:?}" "${TEACHER:?}" "${CPU:?}"
: "${OFFLINE:?PR 60 output directory}" "${TRIALS_ROOT:?new PR 61 root}" "${STUDY_LOCK:?}"
: "${MONITOR_PANE:?tmux pane running tpu-top}"
test "$#" = 3 || { echo 'usage: bash tpu/run_textaware_regions.sh LA42 fit 1' >&2; exit 2; }
tag=$1
action=$2
stop=$3
[[ $tag =~ ^L[ACX]4[23]$ && $stop =~ ^(1|128)$ ]] || exit 2
[[ $action =~ ^(fit|smoke|profile|color|relation)$ ]] || exit 2
if [[ $action == smoke ]]; then test "$stop" = 1; fi
if [[ $action != fit && $action != smoke ]]; then test "$stop" = 128; fi
test -f "$TRIALS_ROOT/preflight/inputs.json"
test -x "$CPU" && test -f tpu/observe41.py
exec 9>"$STUDY_LOCK"
flock -n 9 || exit 77
export PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 WANDB_MODE=disabled HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
export SOFTWHERE_BACKEND=tpu PYTHONPATH="$PWD:$PWD/lookwhere"
cpu=(env SOFTWHERE_BACKEND=cpu TORCH_DEVICE_BACKEND_AUTOLOAD=0 TPU_VISIBLE_CHIPS="" OMP_NUM_THREADS=1 "$CPU")
mkdir -p "$TRIALS_ROOT/receipts" "$TRIALS_ROOT/captures"
activity="$TRIALS_ROOT/captures/$tag-$action-$stop"
# Keep failed attempts as well, including their timings.
activity=$(mktemp -d "$activity.XXXXXX")
opts=(--pilot "$PILOT" --panels "$OFFLINE/private/locked" --root "$OFFLINE/private/ade"
      --captions "$DATA" --cache-dir "$CACHE" --lookwhere-checkpoint "$TEACHER"
      --output "$TRIALS_ROOT/fits" --trial "${tag:0:2}" --seed "${tag:2:2}" --stop "$stop")
receipt="$TRIALS_ROOT/receipts/$tag-$stop.json"
echo "$tag $action $stop" > "$activity/identity"
trap 'exitcode=$?; if [[ -n ${monitor:-} ]]; then kill -TERM "$monitor" 2>/dev/null || :; wait "$monitor" || :; fi; echo "$exitcode" > "$activity/exit"' EXIT
test "$(df -Pk "$TRIALS_ROOT" | awk 'NR==2 {print $4}')" -gt 6500000
if [[ "$action" == fit ]]; then
    test ! -e "$receipt"
    if [[ "$stop" == 128 ]]; then
        test -s "$TRIALS_ROOT/receipts/$tag-1.json"
        "${cpu[@]}" -m tools.verify_textaware_region_fit --directory "$TRIALS_ROOT" --tag "$tag" --stop 1
    fi
    job=(tools.train_textaware_regions "${opts[@]}")
else
    test -s "$receipt"
    case "$action" in
        color) result=main1 ;;
        relation) result=relations1 ;;
        profile) result=profiles ;;
        smoke) result=smoke ;;
    esac
    test ! -e "$TRIALS_ROOT/$result/$tag"
    job=(tools.replay_textaware_regions "${opts[@]}" --receipt "$receipt" --panel "$action"
         --result "$TRIALS_ROOT/$result/$tag")
fi
python3 -u tpu/observe41.py "$activity/sensor.jsonl" --pane "$MONITOR_PANE" 9>&- > "$activity/observe.log" 2>&1 &
monitor=$!
date +%s.%N > "$activity/begin"
./tpu/run_tpu_dist.sh -m "${job[@]}"
date +%s.%N > "$activity/end"
kill -TERM "$monitor" 2>/dev/null || :
wait "$monitor" || :
monitor=''
test -s "$activity/sensor.jsonl"
if [[ "$action" == fit ]]; then
    for boundary in 1 32 64 96 128; do
        if (( boundary > stop )); then break; fi
        where="$TRIALS_ROOT/receipts/$tag-$boundary.json"
        if [[ ! -e "$where" ]]; then
            "${cpu[@]}" -m tools.audit_textaware_regions "${opts[@]}" --stop "$boundary" --receipt "$where"
        fi
        "${cpu[@]}" -m tools.verify_textaware_region_fit --directory "$TRIALS_ROOT" --tag "$tag" --stop "$boundary"
    done
fi
echo "Verified $tag $action $stop"
