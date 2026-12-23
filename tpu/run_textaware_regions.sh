#!/usr/bin/env bash
# Run from the SoftWhere checkout on a four-rank host. No new resources.
set -euo pipefail
umask 077
# A launcher started from nohup or a non-interactive background job can
# inherit ignored signals. Bash cannot trap these without a fresh exec.
if [[ $(trap -p HUP INT TERM) == *"trap -- '' SIG"* ]]; then
    exec env --default-signal=HUP,INT,TERM bash "$0" "$@"
fi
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
# EXIT alone can see status zero when a signal interrupts a foreground command.
verified=0
worker=
monitor=
stop_child() {
    [[ -n $1 ]] || return 0
    kill -TERM "$1" 2>/dev/null || :
    wait "$1" 2>/dev/null || :
}
finish() {
    local rc=$1
    trap - EXIT
    trap '' TERM HUP INT
    stop_child "$worker"
    stop_child "$monitor"
    if (( rc == 0 && ! verified )); then rc=1; fi
    echo "$rc" > "$activity/exit" || exit 1
    exit "$rc"
}
trap 'finish "$?"' EXIT
trap 'exit 143' TERM
trap 'exit 129' HUP
trap 'exit 130' INT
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
# A trapped signal interrupts wait immediately. Only signal our own child PIDs.
./tpu/run_tpu_dist.sh -m "${job[@]}" &
worker=$!
rc=0
wait -n -p ended "$worker" "$monitor" || rc=$?
if [[ ${ended:-} == "$monitor" ]]; then
    monitor=
    echo "Observer exited before the worker completed" >&2
    if (( rc == 0 )); then rc=1; fi
    exit "$rc"
fi
[[ ${ended:-} == "$worker" ]] || exit 1
worker=
if (( rc != 0 )); then exit "$rc"; fi
date +%s.%N > "$activity/end"
# Only our deliberate stop permits either a cooperative exit or SIGTERM.
kill -TERM "$monitor"
wait "$monitor" || rc=$?
monitor=
if (( rc != 0 && rc != 143 )); then exit "$rc"; fi
test -s "$activity/begin"
test -s "$activity/end"
test -s "$activity/sensor.jsonl"
if [[ "$action" == fit ]]; then
    for boundary in 1 32 64 96 128; do
        if (( boundary > stop )); then break; fi
        where="$TRIALS_ROOT/receipts/$tag-$boundary.json"
        if [[ ! -e "$where" ]]; then
            "${cpu[@]}" -m tools.audit_textaware_regions "${opts[@]}" --stop "$boundary" --receipt "$where"
        fi
        test -s "$where"
        "${cpu[@]}" -m tools.verify_textaware_region_fit --directory "$TRIALS_ROOT" --tag "$tag" --stop "$boundary"
    done
else
    # Verify that the worker sealed this exact job before reporting success.
    "${cpu[@]}" - "$TRIALS_ROOT/$result/$tag" "$action" "$tag" "$stop" "$receipt" <<'CHECK'
import hashlib
import json
from pathlib import Path
import sys

from tools.replay_textaware_regions import PANELS, _rank_bindings

directory, panel, tag, stop, receipt = sys.argv[1:]
root = Path(directory)

def check(ok):
    if not ok:
        raise SystemExit("Incomplete or mismatched region replay")

def read(path):
    check(path.is_file() and not path.is_symlink())
    return json.loads(path.read_bytes())

def verify_file(path, expected):
    check(path.is_file() and not path.is_symlink() and path.stat().st_size > 0)
    with path.open("rb") as stream:
        check(hashlib.file_digest(stream, "sha256").hexdigest() == expected)

check(root.is_dir() and not root.is_symlink())
checkpoint = read(Path(receipt))["checkpoint_sha256"]
profile = panel == "profile"
end = read(root / ("capture.json" if profile else "complete.json"))
check(end["world_size"] == 4 and end["seed"] == int(tag[2:]) and end["checkpoint_sha256"] == checkpoint)
if profile:
    check(end["arm"] == tag[:2] and end["phase"] == "localized_training_replay"
          and end["updates_at_restore"] == int(stop) and [r["rank"] for r in end["ranks"]] == list(range(4)))
    for rank in range(4):
        folder = root / f"rank-{rank}"
        check(folder.is_dir() and not folder.is_symlink())
        for kind, pattern in (("xplane", "*.xplane.pb"), ("trace", "*.trace.json")):
            path, = folder.rglob(pattern)
            check(path.resolve().is_relative_to(folder.resolve()))
            verify_file(path, end["ranks"][rank][kind + "_sha256"])
else:
    reg = read(root / "registration.json")
    check(all(end[k] == v for k, v in reg.items()) and reg["trial"] == tag[:2]
          and reg["pilot_updates"] == int(stop) and reg["manifest_sha256"] == PANELS[panel]
          and reg["mode"] == ("smoke" if panel == "smoke" else "score"))
    shards = [read(root / f"rank-{i}.json") for i in range(4)]
    check(end["rank_bindings_sha256"] == _rank_bindings(reg, shards)
          and end["decodes"] == sum(s["decodes"] for s in shards) > 0
          and end["elapsed_s"] >= end["max_shard_s"] == max(s["wall_s"] for s in shards) > 0)
    for rank, shard in enumerate(shards):
        verify_file(root / f"rank-{rank}.jsonl", shard["sha256"])
CHECK
fi
verified=1
echo "Verified $tag $action $stop"
