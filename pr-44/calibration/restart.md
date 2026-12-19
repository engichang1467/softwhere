# Replaying an update-500 restart on four TPU ranks

This is the supervisor for the separate recovery drill. It reproduces a specific seed-42 calibration and needs the private intermediate snapshot. No private checkpoints, labels, images or identifiers are in this release. The [runbook](README.md) has the frozen dependency and data setup.

## Inputs and invocation

Use a clean checkout of `d86d330c7c58f0b100b8e08799a4512ae345209c`. In the instructions below, the original optimized job group is `pr44-rfast42`. Preserve its launch and lock digests, successful outer status and fit directory. The two-file snapshot under `personal/continuation44/mid-fast42` contains its run manifest and the earlier step-500 readout. A fresh reproduction must substitute the new group's name, independently approved snapshot hash and launcher receipt paths. Do not overwrite the original.

Save the supervisor block under the ignored `personal/` tree. Start with no active study and adequate space for model, replay, W&B and XProf. The worker command alone does not verify the supervisor. The enclosing telemetry collector is optional for this numerical check.

```bash
export SOFTWHERE_SCRATCH="$HOME/softwhere-stage44/scratch"
export WANDB_GROUP="restart42-$(date -u +%Y%m%dT%H%M%SZ)" WANDB_MODE=online
timeout --signal=TERM --kill-after=30s 1800s bash personal/restart42.sh &&
  sha256sum -c "personal/$WANDB_GROUP/confirmed.sha256"
```

## Supervisor

```bash
#!/usr/bin/env bash
set -euo pipefail
umask 077
base="$PWD"
export DENSE_LOADER=ray-cached DENSE_SEED=42 SOFTWHERE_AMP_DTYPE=bfloat16
export PY="$base/.venv/bin/python" TORCHRUN="$base/.venv/bin/torchrun"
export VIRTUAL_ENV="$base/.venv" UV_PROJECT_ENVIRONMENT="$base/.venv"
export WANDB_DISABLE_GIT=true WANDB_DISABLE_CODE=true WANDB_CONSOLE=off WANDB__DISABLE_META=true WANDB__DISABLE_MACHINE_INFO=true WANDB_SAVE_CODE=false
source tpu/study.sh
export SOFTWHERE_LAUNCHER=tpu/run_dense_replay.sh RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 RAY_USAGE_STATS_ENABLED=0
test "$(git rev-parse HEAD)" = d86d330c7c58f0b100b8e08799a4512ae345209c
test -z "$(git status --porcelain)"
start_study
prior="personal/pr44-rfast42"
test "$(cat personal/verification/pr44-rfast42.rc)" = 0
test "$(cat "$prior/pilot-42.status")" = 0
test "$(cat "$prior/commit")" = "$(git rev-parse HEAD)"
test "$(sed -n '1s/^[0-9a-f]*  //p' "$prior/confirmed.sha256")" = "$prior/pilot-42/complete.json"
sha256sum --check --quiet "$prior/confirmed.sha256"
test "$WANDB_MODE" = online
sha256sum --check --quiet "$prior/lock.sha256"
src="personal/continuation44/mid-fast42"
cmp "$prior/pilot-42/run.json" "$src/run.json"
expect=5e732994172bbb16c707297e2037d1c7e92707f82900b947989676418416c84e
echo "$expect  $src/readout.pt" |sha256sum --check
d="$out/pilot-42"
mkdir "$d"
cp "$src/run.json" "$src/readout.pt" "$d/"
cmp "$src/run.json" "$d/run.json"
echo "$expect  $d/readout.pt" |sha256sum --check
# Preserve a pre-launch receipt for the exact bytes copied to this fresh run.
PYTHONPATH="$PWD" TPU_VISIBLE_CHIPS="" TORCH_DEVICE_BACKEND_AUTOLOAD=0 SOFTWHERE_BACKEND=cpu \
  personal/cpu/bin/python - "$d" "$expect" <<'PY'
import sys,hashlib,json,io
from pathlib import Path
import torch
from lookwhere.dense_audit import digest
p=Path(sys.argv[1])
raw=(p/'readout.pt').read_bytes()
if hashlib.sha256(raw).hexdigest()!=sys.argv[2]:raise ValueError("digest")
v=torch.load(io.BytesIO(raw),weights_only=True,map_location='cpu')
steps=[int(x['step']) for x in v['optimizer']['state'].values()]
if steps!=[500,500] or v['cursor']!=500 or v['identity']!=digest(json.loads((p/'run.json').read_bytes())):raise ValueError("source")
target=p.parent/'restart.json'
with target.open("x") as f:json.dump(dict(sha256=sys.argv[2],cursor=v['cursor'],identity=v['identity'],adam_steps=steps),f)
target.chmod(0o400)
PY
address_file="$out/ray.address"
TPU_VISIBLE_CHIPS="" TORCH_DEVICE_BACKEND_AUTOLOAD=0 SOFTWHERE_BACKEND=cpu WANDB_MODE=disabled PYTHONPATH="$PWD" personal/cpu/bin/python tpu/dense_ray_head.py "$address_file" 12 > "$out/ray.log" 2>&1 &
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
  kill -0 "$supervisor" 2>/dev/null || exit 3
  sleep 1
done
test -s "$address_file"
DENSE_RAY_ADDRESS=$(<"$address_file")
export DENSE_RAY_ADDRESS
args=(-m lookwhere.dense_replay pilot --loader ray-cached --retain-pixels --policy-batch 1 --seed 42 --groups personal/ade-neighbors --workers 2 --chunk 1 --budgets 16 72 128 136 219 --common --profile --score-chunk 8 --metric-workers 4 --output "$d" --resume)
printf '%q ' ./tpu/run_tpu_dist.sh "${args[@]}" > "$d.command"
start=$SECONDS
status=0
./tpu/run_tpu_dist.sh "${args[@]}" > "$d.log" 2>&1 || status=$?
echo "$status" > "$d.status"
echo "$((SECONDS-start))" > "$d.wall"
[[ "$status" == 0 ]] || exit "$status"
study_check_result "$d.log" "$d/metrics.json"
trap - EXIT
stop_head
test ! -e "$address_file"
echo "$expect  $src/readout.pt" |sha256sum --check
test "$(sha256sum "$d/readout.pt" |cut -d' ' -f1)" != "$expect"
python3 - "$d" <<'PY'
import sys,json
from pathlib import Path
root=Path(sys.argv[1])
for i in range(4):
 r=json.loads((root/f'fit-time-{i}.json').read_bytes())
 if r["rank"]!=i or r["resumed_step"]!=500 or len(r["input_wait_s"])!=68:raise ValueError("cursor")
PY
cmp "$src/run.json" "$d/run.json"
test -s "$d/complete.json"
sha256sum --check --quiet "$out/lock.sha256"
test -z "$(git status --porcelain)"
test "$(git rev-parse HEAD)" = "$(<"$out/commit")"
sha256sum "$d/complete.json" > "$out/.confirmed"
mv "$out/.confirmed" "$out/confirmed.sha256"
echo "Verified cursor on all four ranks"
```

## Post-run verification

Run the stricter verifier from the final PR 44 revision on the cloud CPU environment, keeping the two fitted run directories and their parent receipts intact. Use the version that accepts `--restart-step`. Do this in an independent checkout after the job completes. The two run manifests still identify the same tested training revision.

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/personal/cpu" SOFTWHERE_BACKEND=cpu
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 TPU_VISIBLE_CHIPS=""
uv run --no-sync python -m lookwhere.dense_verify \
  personal/pr44-rfast42/pilot-42 "personal/$WANDB_GROUP/pilot-42" \
  --restart-step 500 --restart-snapshot personal/continuation44/mid-fast42/readout.pt \
  --checkpoint-sha256 5e732994172bbb16c707297e2037d1c7e92707f82900b947989676418416c84e
```

Verify the accepted W&B identities and complete step histories against the local logs. For the public aggregates, the following command checks all recorded loss and gradient norm values across the 568 updates in each arm and the 68 resumed updates, including the first resumed step. Run it in this evidence directory.

```bash
python3 - <<'PY'
import json
from pathlib import Path
m = json.loads(Path('measurements.json').read_bytes())
for seed in ['42', '43']:
    trace = m['fast' + seed]['learning']
    assert len(trace) == 568 and trace == m['core' + seed]['learning']
suffix = m['mid42']['learning']
assert len(suffix) == 68 and suffix == m['fast42']['learning'][500:]
assert m['mid42']['fit']['resumed_step'] == 500
print("Verified both pairs and the update-501 to 568 suffix")
PY
```

See `parity.json` for the paired output checks, restart receipt and checkpoint digest. These checks establish reproducible endpoints. Logged scalar gradient norms do not establish per-update tensor equality.
