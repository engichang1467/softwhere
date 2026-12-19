#!/usr/bin/env bash
# Replay the two H5 milestones once from a separate reporting checkout.
set -euo pipefail
umask 077

fail() { echo "ImageNet paired validation: $*" >&2; exit 1; }
[[ $# == 2 && -n $1 && -n $2 ]] || { echo "Usage: $0 FINISHED_GROUP FRESH_OUTPUT" >&2; exit 2; }
: "${IMAGENET_PACK:?Set IMAGENET_PACK to the original ImageNet pack}"
: "${DINO_WEIGHTS:?Set DINO_WEIGHTS to the base DINO weights}"

group=$(realpath -e -- "$1")
# Resolve the existing parent, leaving the final component for exclusive mkdir.
parent=$(realpath -e -- "$(dirname -- "$2")")
output=${parent%/}/$(basename -- "$2")
IMAGENET_PACK=$(realpath -e -- "$IMAGENET_PACK")
DINO_WEIGHTS=$(realpath -e -- "$DINO_WEIGHTS")
cd -- "$(dirname -- "$0")/.."
source tpu/study.sh

[[ ! $PWD -ef $group/../.. ]] || fail "Use a separate reporting checkout"
[[ $(findmnt -rn -o TARGET --target "$PWD") == /mnt/data &&
   $(findmnt -rn -o TARGET --target "$group") == /mnt/data ]] || fail "Expected the persistent data mount"

# Check physical ancestors, including aliases of the group or packed data.
while [[ -n $parent ]]; do
    [[ ! $parent -ef $group/../.. && ! $parent -ef $group && ! $parent -ef $IMAGENET_PACK ]] ||
        fail "Choose an output outside the training checkout and ImageNet pack"
    parent=${parent%/*}
done

# Open the existing training lock without creating a reporting-checkout lock.
lock=$group/../tpu-study.lock
[[ -f $lock && ! -L $lock ]] || fail "Missing or linked training lock"
exec 9<"$lock"
flock -n 9 || fail "Another study owns the slice"
study_check_idle
[[ ! -L $group/train && ! -L $group/train/recovery ]] || fail "Linked training state"
for file in tools/imagenet_replay42.py "$group/commit" "$group/train.ok" \
            "$group/train/recovery/"{warmup,final}.pt \
            "$IMAGENET_PACK/manifest.json" "$DINO_WEIGHTS"; do
    [[ -f $file && -s $file && ! -L $file ]] || fail "Missing or invalid ${file##*/}"
done
fit_commit=7c36289f318ac551893e6abca7d050617b5aa265
[[ $(<"$group/commit") == "$fit_commit" ]] || fail "Invalid training commit receipt"

mkdir -- "$output"
unset "${!WANDB_@}"
export WANDB_MODE=disabled SOFTWHERE_XPROF=0 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export SOFTWHERE_BACKEND=tpu SOFTWHERE_DEVICE=tpu SOFTWHERE_AMP_DTYPE=bfloat16
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
./tpu/run_tpu_dist.sh tools/imagenet_replay42.py --data "$IMAGENET_PACK" --weights "$DINO_WEIGHTS" \
    --group "$group" --output "$output" > "$output/replay.log" 2>&1

# A rank can fail in libtpu teardown after rank zero has written the result.
python3 -ISB - "$output" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
log = (root / "replay.log").read_bytes()
if re.search(rb"Traceback|SLICE_FAILURE|SIGABRT|SIGSEGV|Segmentation fault|core dumped|Fatal Python", log, re.I):
    raise SystemExit("Fatal paired validation log marker")
if re.findall(rb"^==> Launching torchrun --nproc_per_node=(\S+)", log, re.M) != [b"4"]:
    raise SystemExit("Expected one four-chip launch")
if sorted(re.findall(rb"Completed ImageNet paired rank=(\d+)", log)) != [b"0", b"1", b"2", b"3"]:
    raise SystemExit("Expected each of the four ranks to finish once")
pairs = root / "pairs.json"
if pairs.is_symlink() or not pairs.is_file():
    raise SystemExit("Missing paired result")
payload = pairs.read_bytes()
if not json.loads(payload):
    raise SystemExit("Invalid paired result")
with (root / "pairs.ok").open("xb") as receipt:
    receipt.write(sha256(payload).hexdigest().encode("ascii") + b"\n")
PY
