# Faster fitting of the ADE20K readout on four TPU v6e chips

[PR 44](https://github.com/engichang1467/softwhere/pull/44) tests whether
a sparse selector can improve both dense pixel mIoU and single-image latency.
This engineering pilot measures a different quantity, **training images per
second while fitting the shared linear readout**. Both the selector and feature
extractor are frozen. The [registered vision study](dense-replay.md) stays paused.

## What changed

Ray workers repeatedly received a Python index of 18,176 rows. In the cached
path each rank passes a nested Ray object reference. Each CPU worker resolves
the reference on first use and caches up to four index references. It returns
NumPy arrays with the same transforms, IDs and labels. See
[Ray object references](https://docs.ray.io/en/latest/ray-core/objects.html)
and [serialization](https://docs.ray.io/en/latest/ray-core/objects/serialization.html).
The launcher owns one host-local Ray head. Four TorchTPU ranks own the chips.

The second change retains the pixel cross-entropy activations for backward,
avoiding checkpoint recomputation. The combined path uses both changes. It
keeps one image per loss chunk, one policy per extractor call and two pending
batches per rank. Use `DENSE_LOADER=ray-cached DENSE_WORKERS=2 DENSE_CHUNK=1`
with `--retain-pixels` for a future training-only pilot. Production defaults
and the official evaluation path stay unchanged. Dropping these options
restores the previous behavior for a fresh run. Keep each output directory
bound to its recorded configuration.

## Paired timings

All trials use seed 42, global batch 32, the same K = 72 readout setup,
FP32 input, BF16 extractor autocast and an FP32 affine readout. AdamW uses a
learning rate of 0.001 and weight decay of 0.01. A barrier brackets the steps.
For each pair both arms reset the readout and optimizer, consume the same 256
images and include the first input wait. Use the slowest rank for elapsed time
and the mean across ranks for step input wait. Alternate the order across six
disjoint eight-step pairs after a separate three-step warmup per arm.

Each pair requires identical input IDs, logged step values, final readout and
optimizer state on every rank. All 30 pairs passed. For a throughput
recommendation every paired gain must exceed 5%. Rates are arm medians.
Compute gains inside pairs before taking their median.

| Isolated change | Reference img/s | Candidate img/s | Median gain | Smallest gain |
|---|---:|---:|---:|---:|
| NumPy transport | 74.63 | 80.36 | +5.48% | −2.35% |
| Also cache the index | 96.99 | 165.27 | +70.69% | +56.84% |
| Also retain activations | 155.53 | 172.61 | +11.04% | +4.28% |
| Combined vs Ray Core, depth 2 | 85.60 | 172.88 | +101.29% | +88.77% |
| Combined vs Ray Core, depth 3 | 113.46 | 173.24 | +50.18% | +47.97% |

At depth two the combined change cut median step input wait from 178.71 to
34.90 ms. Depth three gave a similar candidate rate in a separate session.
There is no paired evidence favoring the larger queue. Increasing the fit
chunk altered results, and grouping two policies into one BF16 extraction
changed masks despite raising peak HBM to 16.67 GiB. Reject both shortcuts.

A separate continuous 32-step measurement on the same sample stream gave
92.71 and 163.53 images/s. Only the logged scalar trace hashes were compared
between these two runs. Do not treat them as independent replications.
Separate five-step profiles after three warmup steps showed mean XProf duty
rising from 22.75% to 25.88% and peak allocation falling from 4.76 to 3.90
GiB per chip. During timing, the median sampled duty went the opposite
way (32.8% vs 5.2% over 22 vs 12 observations). The counters cover
different, brief windows. Sustained device utilization remains unresolved.

## Reproduce one bounded measurement

Use only a prepared four-chip VM with the [audited training data and frozen
heads](dense-replay.md#train-only-calibration-before-scoring), an ignored
`.env` containing W&B credentials, a clean checkout and the locked TPU and
CPU Ray environments. Keep the Ray CPU environment at `personal/cpu`.
The launcher checks the shared lock. A fresh group is required per process.

```bash
export DENSE_SEED=42 DENSE_LOADER=ray-core DENSE_WORKERS=2 DENSE_CHUNK=1
export WANDB_MODE=online SOFTWHERE_SCRATCH="$HOME/softwhere-stage44/scratch"
unset DENSE_LIMIT_FIT DENSE_LIMIT_EVAL
WANDB_GROUP="ray-check-$(date -u +%Y%m%dT%H%M%SZ)" \
  timeout --signal=TERM --kill-after=8s 112s \
  ./tpu/run_dense_replay.sh speed --change combined
```

Use commit `73353c74` for the paired measurements. Substitute `transport`,
`index` or `memory` for the three individual comparisons. Set
`DENSE_WORKERS=3` on `combined` for the second depth. The speed launcher
requires `ray-core` as its reference and selects the actual loaders internally.
For a single continuous measurement plus profile, use `13983fb0` with
`trace-core` or `trace-retained` at depth two. Speed mode fits only a bounded
subset. It never resumes a calibration.

## How to interpret the calibration

The 20,000 paired bootstrap draws use 2,019 images. The K = 72 difference
against matched LookWhere NMS is +0.025 percentage points with a nominal
95% interval of [−0.443, +0.529]. Grouping by 2,010 scenes gives
[−0.465, +0.523]. Only the donor diagnostic uses 1,000 linked groups.
These are exploratory estimates on a training partition. The full Study A
command requires the common readout and all five budgets in protocol order.

## Inspect the results without a TPU

On the cloud host, place the [published aggregates](https://github.com/engichang1467/softwhere/tree/cb41c6fd625de14c9879408c7e6e4a33547f40f4/pr-44)
`measurements.json`, `timeline.json` and `fit.json` together in
`personal/review`. The release also includes `SHA256SUMS` for all 27 files.
Use the locked plotting environment to render the five overview charts
and PDF. The original XProf dashboard and roofline PNGs are separate files.

```bash
UV_PROJECT_ENVIRONMENT="$PWD/personal/cpu" uv run --no-sync \
  python tools/dense_figures.py personal/review/measurements.json personal/review/rendered
```
