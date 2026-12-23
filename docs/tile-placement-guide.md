# Reproducing the K72 placement audit

Read the [decision rules](tile-placement.md) and [PR44 archive requirements](replay-credit-guide.md).
The four-chip measurement tree needs the authenticated PR44 data, frozen heads,
readouts and overlap groups, PR53 probe and score receipts, the shared flock
inode across worktrees, the existing CPU utility environment at personal/cpu,
a private W&B configuration in .env, and the four-slot tpu-top pane. Never
stage source images, shard contents, weights, score-window timestamps or
credentials for publication. Verify the CPU and TorchTPU environments against
the checked-in lock. Use fresh groups and a clean worktree. The smoke runs
test all seven arms on eight recipients each. Smoke profiles run the local
SoftWhere policy only.

~~~bash
set -euo pipefail
umask 077
git switch --detach 669658d5ae1e3b0432f1f32894e94a830d10aff8
uv sync --frozen --extra tpu
export PYTHONPATH="$PWD" SOFTWHERE_SCRATCH="$HOME/softwhere-stage58a/scratch"
export WANDB_LOG_XPROF_ARTIFACT=true
: "${STUDY57:?Private or verified public copy of PR57 study.json.gz}"
: "${SHA57:?SHA-256 from the verified PR57 manifest}"
SOFTWHERE_BACKEND=cpu TORCH_DEVICE_BACKEND_AUTOLOAD=0 WANDB_MODE=disabled \
  personal/cpu/bin/python -m lookwhere.dense_tile_screen "$STUDY57" "$SHA57"
export TILE_SCREEN_SHA256="$(sha256sum personal/tile-screen.json | cut -c1-64)"
run_tile() {
    local seed=$1 arm=$2
    WANDB_GROUP="pr58-$arm$seed" ./tpu/run_tile.sh "$seed" "$arm"
}
# Proceed past each check only after confirming the preceding evidence.
run_tile 42 smoke
run_tile 43 smoke
for arm in grid native matched soft soft_shift teacher teacher_shift; do run_tile 42 "$arm"; done
for arm in teacher_shift teacher soft_shift soft matched native grid; do run_tile 43 "$arm"; done
~~~

The first command under the study lock independently recomputes the
predecessor decision and measures coverage capacity in both seed orders.
The launcher checks the SHA and the positive capacity gate before calling
torchrun. If the geometry gate fails, stop with the geometry report only.
Frozen SoftWhere placement ranks the maximum of the four existing score
map outputs, after the existing softplus and epsilon. The location swap
uses only the offset from the cell center. All nine choices stay valid.

## Verification

For every job use the credit readback and profile readers as in the
[previous runbook](component-retention-guide.md). Capture files under
`../verified/<arm><seed>/{readback.json,capture.json}` from an independent
download, using the measured code. Check the three reference policies,
smoke receipts and profiles before committing to both full seed orders.
Bind the same artifacts under personal in a separate reporting worktree
and keep the screen file unchanged. Rebuild the report on that cloud host.

~~~bash
export SOFTWHERE_BACKEND=cpu TORCH_DEVICE_BACKEND_AUTOLOAD=0 WANDB_MODE=disabled PYTHONPATH="$PWD"
personal/cpu/bin/python -m lookwhere.dense_tile_report "$STUDY57" "$SHA57" ../verified ../release58.json
personal/cpu/bin/python tools/tile_figures.py ../release58.json ../release58
uv run --no-sync python -m lookwhere.dense_credit_profiles_audit ../verified ../audited --tile-study
~~~

With insufficient capacity, pass personal/tile-screen.json directly to
tools/tile_figures.py. On a full evaluation, retain the JSON, summary PDF,
CSVs, aggregate figures, four-rank profile and monitor plots and both verified
W&B plots per job. The public score-monitor summaries describe the interval
from synchronized start through checks and shard output, excluding rank-zero
aggregation and profiling. They describe display slots. Repeated teacher
choices across seeds are an identity check. Paired intervals apply only
to the reused development panel.
