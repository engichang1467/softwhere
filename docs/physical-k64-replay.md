# Reproduce the physical K64 diagnostic

Start with the [registered question and endpoints](physical-k64.md) and the
[instrumentation addendum](https://github.com/engichang1467/softwhere/pull/51#issuecomment-7879728809). The first measures ordinary
latency, while the second tests fixed-grid caching and collects isolated
profiles. Neither uses gradients, official validation masks or independent
confirmation images. Checkpoints, ADE20K images, per-image assignments,
predictions and raw logs stay on the authorized host.

## Required state

Use one four-chip v6e host, one clean SoftWhere checkout, the committed
`uv.lock`, the TPU extra, a private `.env` with W&B access and a writable
scratch volume. Record the code revision, available space, device leases
and remaining lifetime. Leave the existing training, calibration, readout
and ownership manifests intact. In particular, supply these original inputs
under the ignored `personal/` tree.

- `dense-data`, `ade-audit`, `ade-neighbors` and `dense-assets` with the same
  training-only exclusions and frozen weights as [the calibration](dense-replay.md).
- PR #44's `pr44-rfast{seed}/pilot-{seed}`, `pr44-rdense{seed}/pilot-{seed}`
  and `readout44/release/quality.json`. Keep each original balanced readout,
  including its final step-568 receipt.
- PR #49's score archives `pr49-k72-s42` and `pr49-k72-s43` for authenticated
  component labels, plus the accepted batch-one archives specified by
  [B1](../lookwhere/dense_gap_run.py). Do not substitute a failed attempt.
  These inputs verify sources and outputs. They supply no predictions,
  scores or cached input features to the measured programs.

Use the GPU-free TPU environment for the actual inference. Reserve both
the data and scratch space for all receipts, XPlanes and W&B readback.
The study launcher holds a single-host lock, checks rank count, records
the command and package versions, and rejects failed teardown even if
the application already wrote a result.

## Full study

Run at [the measurement commit](https://github.com/engichang1467/softwhere/commit/62f5fa9f869f77a504ebf3bd41beaf594d32bf92)
for identical provenance. For a fresh run, use empty group names as shown
or replace the suffixes consistently in both launch and analysis flags.
Retain the same commit throughout the preflight, references and timing.

```bash
set -euo pipefail
uv sync --frozen --extra tpu
export SOFTWHERE_SCRATCH="$HOME/softwhere-stage44/scratch"
WANDB_GROUP=pr51-b1-pre bash tpu/run_physical_replay.sh 42 A --preflight
```

Confirm the 16 grid and anchor examples, 128 independent outputs,
128 timed calls, real 69/77-token inputs and clean four-worker exit.
Read back the W&B summary, history, images and XProf artifact before
starting full measurement. Indexing can lag a finished run. Retry the
readback on the same identity, never replace good measurements to fix
a reporting delay.

```bash
set -euo pipefail
for seed in 42 43; do
    WANDB_GROUP=pr51-b1-r$seed bash tpu/run_physical_replay.sh "$seed" reference
done
for tag in a42 b42 b43 a43; do
    seed=${tag:1}
    role=${tag:0:1}
    export PHYSICAL_REFERENCE=pr51-b1-r$seed
    WANDB_GROUP=pr51-b1-$tag bash tpu/run_physical_replay.sh "$seed" "${role^^}"
done
```

Each seed has 2,019 × 8 independent batch-one predictions. Four timing
sessions use 32 blocks × 32 requests per method × 8 methods, with a
disjoint 28-image warmup queue per rank. Real requests run one at a time.
The 1,024 timing scenes recur across methods, seeds and rotations.
Record the four display channels from `tpu/observe41.py` in a separate
terminal on the same host using the monitor pane. Sampled display order
alone cannot identify physical chip addresses. Use PCI evidence for
rotation. Keep startup, telemetry, data verification and XProf outside
the request clock.

## Independent audit

Use [the audit revision](https://github.com/engichang1467/softwhere/commit/8d31a42c375f8d1eefdd43d701f51699a3df0912)
for the original C/D captures. The subsequent reporting safeguard checks
host mask shape and dtype before hashing profile outputs. It changes no
inference calculation. Use the frozen environment and authenticate the
earlier reference commit separately. Run the following **after** the last
timed process exits. C checks the 8 × 8 grid.
D checks the 8 × 9 grid. Each recomputes interpolation for every image,
compares live and cached masks and verifies site IDs, token hashes and
mask hashes against the independent reference. This adds zero timings.

```bash
set -euo pipefail
for tag in c42 d42 d43 c43; do
    seed=${tag:1}
    role=${tag:0:1}
    export PHYSICAL_REFERENCE=pr51-b1-r$seed
    WANDB_GROUP=pr51-b1-$tag bash tpu/run_physical_replay.sh "$seed" "${role^^}"
done
```

The original A and B captures profile four methods concurrently after
all ordinary requests. They group SoftWhere together in A and controls
in B, with two synchronization calls per active step. Keep them for
diagnostics. C and D use the same first eight warmup inputs, profile
one rank at a time, pair widths on the same chip within a seed, rotate
assignments across seeds and fence once inside each active profiler
scope. Every capture uses three warmup and five active steps. C and D
enforce highest FP32 matmul precision for the readout, check the actual sites
and returned masks for all eight inputs after capture, and record monotonic
intervals across the four ranks. Profile spans include instrumentation and
cannot replace ordinary request times.

The first 42C attempt at `5a94cb35` wrote W&B media but failed libtpu
teardown. It has no confirmation receipt. The accepted replay uses a fresh
group. To read the original study outputs, pass `--audits c42-r1 d42 d43 c43`
to the report command below. The original timing sessions are unchanged.
For a new study using the group names above, the default audit list applies.
The audit checks that C/D windows begin after timed blocks and run in
order on a single boot. Also compare launcher exit timestamps across
jobs to verify complete process teardown before reusing the host.

## Recompute and review

After C/D, return to the **reporting revision** linked in the PR results
before running the command below. Earlier measurement and audit revisions
emitted individual requests and scene records. Keep those files private.
Use the separate locked CPU extra on the cloud host for the statistics
and artifact checks. This command rebuilds both sets of 20,000 scene
resamples and all four sets of 20,000 block resamples from private inputs.
Specify the tested SHA for each phase. The example below reads the
original measured groups (including the successful retry). For a new
study, use your own SHAs and group suffixes. Omit `--audit-commit` to rebuild
only the registered study. The output must be a fresh private directory.

```bash
set -euo pipefail
export UV_PROJECT_ENVIRONMENT="$PWD/personal/cpu"
uv sync --frozen --extra cpu
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    uv run --no-sync python -m lookwhere.dense_physical_report \
    --commit 62f5fa9f869f77a504ebf3bd41beaf594d32bf92 \
    --audit-commit 8d31a42c375f8d1eefdd43d701f51699a3df0912 \
    --audits c42-r1 d42 d43 c43 --output personal/pr51/recomputed
```

Confirm each W&B identity, profile step label, exit and file checksum.
The per-run XProf artifacts contain rank zero. The combined profile
artifact contains all ranks, including the separate smoke and reference
captures. Verify every downloaded file and all rendered figures. Use
the [PR discussion](https://github.com/engichang1467/softwhere/pull/51)
for measured revisions, figures, findings and the standalone public
checker. Use the public tables to recompute pooled crowded recall, mIoU
differences between reported estimates, paired intervals from 32-request
block medians and both screening decisions. Rebuilding class totals,
scene intervals, original request percentiles and within-block balance
requires the private inputs. Within a session, pair policies by block slot.
A slot `i` reappears in B at `(i + 1) % 32` on the next chip. The two
rotations use the same images and are not independent samples.

Review only the six files in `recomputed/tables/` for release. The two
coverage totals tables are `quality.csv` and `recall.csv`. `effects.csv`
contains the 95% and 98.75% bounds, including the crowded-recall floor
comparisons. `latency.csv`, `block-medians.csv` and `paired.csv` record
session percentiles, paired timing units and contrasts, respectively. Keep all working JSON receipts, per-class arrays, individual
hashes, scene records and request times private, even when anonymous.
Never publish the contents of a working directory. Inspect the release
inventory and verify a fresh download against the manifest.
