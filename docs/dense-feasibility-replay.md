# Reproducing the K72 feasibility diagnostic

[Protocol](dense-feasibility.md) · [PR and public results](https://github.com/engichang1467/softwhere/pull/50)

This study has two independent decisions. The labeled packing problem tests whether eight legal replacements could retain crowded component recall. The device replay tests how much batch-one time remains when supplying an image's sites or its entire interpolation plan for free. Neither cached path can select patches for a new image by itself.

## Evidence requirements

Use a private clone on the original four-chip host or a machine with the same data layout. Use a clean git revision, the locked CPU analysis environment and the separate locked TPU environment. Supply the W&B configuration via an ignored `.env`. The study wrapper creates private outputs and refuses existing groups. The wrapper ignores W&B run identity variables in the credential file so that a fresh trial cannot accidentally resume a previous one. Keep the raw W&B profile directories access-controlled. Publish only reviewed figures and traces. The host must be idle before the first session.

PR #44 supplies the authenticated pilot manifests and frozen readouts. PR #49 supplies the B8 score maps, ordered layouts and full B8 and B1 receipts. For seed 43 use the accepted `u43` B1 retry. The audit of the older sessions also uses the five pinned PR #49 release files and the archived traces. Missing source artifacts invalidate the corresponding check. Never substitute masks between batch sizes. Only the private replay can establish physical sample membership and pixel equivalence.

The recorded runtime was `2ce84bb82b82488c443e1dd128ebc68fb0f3d97a`. The later reporting changes add cross-session verification and correct the generated W&B command strings. The original W&B configuration contains the seed, role, preflight flag and measured revision. For those runs prefer the actual launcher commands below to the older automatically generated command text.

## Replay coverage on the host CPU

Run these commands on the TPU VM. Set `CPU_ENV` to a separate environment synchronized with `uv sync --frozen --extra cpu` via `UV_PROJECT_ENVIRONMENT`. Keep the ordinary `.venv` configured with the TPU extra. Start with fresh output names. The optional private exports `input-42.npz` and `input-43.npz`, the directory `both/` and `latency.json` under `personal/pr50/` must be absent for this exact invocation. For a repeat, skip the two optional exports and choose a new directory and a new `latency-*.json` path. The curve solver reloads the authenticated inputs independently.

```bash
(
  set -eu
  export UV_PROJECT_ENVIRONMENT="${CPU_ENV:?supply a separate locked CPU environment}"
  export SOFTWHERE_BACKEND=cpu TORCH_DEVICE_BACKEND_AUTOLOAD=0 WANDB_MODE=disabled
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  for seed in 42 43; do
    uv run --no-sync python -m lookwhere.dense_gap_inputs --seed "$seed"
  done
  uv run --no-sync python -m lookwhere.dense_gap_curve --output personal/pr50/both
  uv run --no-sync python -m lookwhere.dense_gap_latency --output personal/pr50/latency.json
)
```

The packing solver verifies feasible assignments and certifies upper bounds, using an independent integer program for loose bounds. Preserve all witnesses privately. Coverage uses 20,000 resamples of 2,010 whole scenes, with pooled hits over pooled components per draw. The nominal lower bound for the joint crowding ceiling must reach −0.50 percentage points in each seed. The second objective restricting labels to original hits was added [after inspecting the first counts](https://github.com/engichang1467/softwhere/pull/50#issuecomment-7877771360). It cannot alter the original decision.

## Measure physical batch one

Run each command exactly once on a clean host. The following names are for a fresh archive. Choose unused names for a replication and supply the corresponding suffixes to `--groups`. Supply the host's boot-disk scratch path as `SOFTWHERE_SCRATCH`. A separate observer can record `tpu-top` with `tpu/observe41.py`. Its display order does not authenticate rank identity.

```bash
(
  set -eu
  : "${SOFTWHERE_SCRATCH:?set a private scratch directory}"
  export SOFTWHERE_SCRATCH
  WANDB_GROUP=pr50-cost-pre bash tpu/run_gap_feasibility.sh 42 A --preflight
  WANDB_GROUP=pr50-cost-a42 bash tpu/run_gap_feasibility.sh 42 A
  WANDB_GROUP=pr50-cost-b42 bash tpu/run_gap_feasibility.sh 42 B
  WANDB_GROUP=pr50-cost-b43 bash tpu/run_gap_feasibility.sh 43 B
  WANDB_GROUP=pr50-cost-a43 bash tpu/run_gap_feasibility.sh 43 A
)
```

The receipt records the actual runtime SHA. One chip owns a whole 32-recipient block. Four methods run in balanced orders on each recipient. All four sessions use the same 1,024 timing scenes, with a separate set of 28 warmups. B moves block `i` to `(i + 1) % 32`, preserving its recipients and orders while changing the physical device. Reassignment also changes chronology. Treat it as a robustness check with session drift.

The interval begins with decoded RGB and ends when the 518 × 518 class mask reaches the host. All four methods recompute the prefix, features and predictions. The fixed-plan path also avoids validity masking and some dispatch. Grid reuses one plan while SoftWhere receives per-image plans. All paths run with the caches resident. Separate synchronized stage timings and concurrent XProf captures follow the ordinary timings.

## Authenticate all four runs

Run from the reporting revision. Set `RUNTIME` to the exact commit that produced the receipts. Use the original SHA above when auditing this PR's measurements.

```bash
(
  set -eu
  export UV_PROJECT_ENVIRONMENT="${CPU_ENV:?supply the locked CPU environment}"
  export SOFTWHERE_BACKEND=cpu TORCH_DEVICE_BACKEND_AUTOLOAD=0 WANDB_MODE=disabled
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  uv run --no-sync python -m lookwhere.dense_gap_report \
    --commit "${RUNTIME:?supply the measured commit}" \
    --groups a42 b42 b43 a43 --output personal/pr50/audit
)
```

The verifier checks termination, command, schedule, all block and trace hashes, exact B1 outputs, profile labels, PCI ownership, ordering and cross-session parity. It exports anonymous coordinates and integer nanoseconds. In the CSV, `block` is the execution slot. For a B session, recover the corresponding A block with `(block - 1) % 32`, including the wrap from zero back to 31. The public verifier bundled with the report independently recomputes ratios, wins, intervals and feasibility from those aggregates. Private labels, layouts and predictions stay outside the release.

The speed rule requires a pooled median at most 95% of grid and at least 25 strict block wins in **each** session. Paired block intervals use 20,000 draws with seed 42. The 128 executions represent 32 distinct recipient blocks. Do not pool them as independent draws. Retain stalls in the primary analysis and keep all stage timings out of the speed decision.
