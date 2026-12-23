# Running and checking the K72 component retention study

Keep the [registration](component-retention.md) intact. This guide separates the
measured checkout from later analysis. Review the [private input and runtime
requirements](replay-credit-guide.md) first. Use a clean workspace with fresh
output directories, ignored credentials, a four-chip host, a shared
`personal/tpu-study.lock`, and a running tpu-top pane. The parent checks for
at least 4 GiB free on the data volume and 3 GiB on scratch before each job.

## Measured revision

Prepare both environments with uv. Use the same CPU Ray environment as in
the previous study. The following groups bind the evidence reader to the
right study, role, arm and seed. Set `CREDIT_PANE` if the monitor pane differs
from `softwhere:0.1`. Pass `--retention-study` even on the shared controls.
Smoke reuses the combined loss, including a restore before the next update.

~~~bash
set -euo pipefail
umask 077
git switch --detach b33e9d521ded7521fde754315bff1251884293b4
uv sync --frozen --extra tpu
export SOFTWHERE_SCRATCH="$HOME/softwhere-stage57a/scratch" PYTHONPATH="$PWD" WANDB_LOG_XPROF_ARTIFACT=true
prefix=pr57
launch_credit() {
    local seed=$1 arm=$2
    WANDB_GROUP="$prefix-$arm$seed" TARGETS="$prefix-targets$seed" ./tpu/run_credit.sh "$seed" "$arm" --retention-study
    local dir="personal/$prefix-$arm$seed"
    test -s "$dir/confirmed.sha256"
    test -s "$dir/monitor.sha256"
}
for arm in smoke targets; do for seed in 42 43; do launch_credit "$seed" "$arm"; done; done
for arm in control metric protect combined shuffled; do launch_credit 42 "$arm"; done
for arm in shuffled combined protect metric control; do launch_credit 43 "$arm"; done
~~~

Check both smoke receipts and both frozen target caches before any full fit.
For each run, first wait for a clean launcher exit. The monitor digest is
recorded immediately after launch completion. It covers the local display
stream and cannot attest to device clocks. The reporting checkout checks
this digest and rejects invariant observations over a full warm run.
Smoke jobs can have fewer than two warm polls. Their training timer skips
five updates and their monitor skips eight. Use full-length fits for
throughput comparisons. No calibration label participates in training.

## Receipts and analysis

In the clean measurement checkout, use the W&B and profile verification
functions from the prior guide with `pr57` as group prefix. Use a new
empty temporary download directory per run. Store each capture, plots and
readback in a separate directory under `../verified/<arm><seed>/`. Keep
the full histories, monitor files, summaries, identities, local checksums
and evaluation shards private.

Switch to the reporting checkout. Link the same private inputs, job groups
and receipts into the corresponding locations. Use the locked CPU
environment for analysis, and the TPU package environment with TPU access
disabled for the offline XProf audit. Use fresh output paths.

~~~bash
export SOFTWHERE_BACKEND=cpu TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH="$PWD"
uv run --no-sync python -m lookwhere.dense_credit_report ../verified ../release57.json --retention-study
uv run --no-sync python tools/retention_figures.py ../release57.json ../release57
uv run --no-sync python -m lookwhere.dense_credit_profiles_audit ../verified ../audited --retention-study
~~~

Finally call `lookwhere.dense_weight_replication.replication` with the
current private group parent, the PR #54 private group parent and the
measured SHA above, with the keyword argument `retention=True`. The
comparison covers the shared frozen decision cache and the task-only
control for both seeds. Check the fresh anchor population separately
against all four authenticated shards. Verify all 568 protected counts
per arm and the calibration grid and scene digests. Check the exactness flags before claiming
reproduction. Re-render the public plots and compare both directories
byte for byte. Check the rendered PR gallery with
`tools/verify_pr_figures.py` and the public checksums.
