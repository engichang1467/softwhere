# Reproduce the physical budget and replay study

Start with the [registered design](budget-replay.md). This study answers two separate questions.

1. Can fewer **physical** tokens buy the joint accuracy and latency lead?
2. Can reconstructing the rest of a greedy NMS selection change the preferred site for a single earlier decision?

Neither experiment changes a model, trains a policy, uses a validation image or changes a production default.

## Inputs and hardware

Use a single four-chip TPU v6e host, an unchanged boot and one clean checkout.
Retain the same PCI assignment across all roles. Keep a locked environment with
the TPU extra. Use the ignored `.env` for W&B credentials. Keep every private
archive, ID, layout, label and class-count shard off the public figure branch.

The prerequisites are the [PR #51 and #52 inputs](mask-projection-replay.md),
including the original training-only data inventory and overlap groups, PR #44
shared and dense fit receipts for both seeds, PR #49 B8 groups
`pr49-k72-s42` and `pr49-k72-s43`, its accepted single-image groups
`pr49-k72-b42` and `pr49-k72-u43` (the seed 43 retry), and PR #51
archives `pr51-b1-r42` and `pr51-b1-r43`. [Pinned checksums](../lookwhere/dense_mask_parity.py)
bind the shared control paths to #51. The [calibration reader](../lookwhere/dense_gap_inputs.py)
reconstructs the 2,019 training images and their 2,010 linked scenes. Keep
the 18,176 fit images and 15 quarantined examples out of this evaluation.

The measured revision is [5f6bf664](https://github.com/engichang1467/softwhere/commit/5f6bf664b1cb793fb2bb2636f4570144301bf2ee).
The reporting code landed afterwards. The final results comment on
[PR #53](https://github.com/engichang1467/softwhere/pull/53) and the figure
archive's README pin the exact reporting revision. To audit the original measurements, use
the reporting checkout, set `rev=5f6bf664b1cb793fb2bb2636f4570144301bf2ee`, and use
the archived groups below. To replicate, use a clean checkout with the reporting
module and set a fresh prefix. Keep its actual commit recorded throughout.
The launcher protects one workload at a time with the project study lock.

## Run a fresh series on the TPU host

```bash
set -euo pipefail
uv sync --frozen --extra tpu
export SOFTWHERE_SCRATCH="$HOME/softwhere-stage44/scratch"
export TORCH_LOGS=recompiles,graph_breaks
export WANDB_LOG_XPROF_ARTIFACT=true
rev=$(git rev-parse HEAD)
prefix=pr53-replication
export PASS42=$prefix-score42 PASS43=$prefix-score43
launch() {
    WANDB_GROUP="$prefix-$3" ./tpu/run_budget_replay.sh "$1" "$2"
}
for seed in 42 43; do
    launch "$seed" smoke "pre$seed"
done
for seed in 42 43; do
    launch "$seed" score "score$seed"
done
audit=(uv run --no-sync python -m lookwhere.dense_budget_report --commit "$rev")
groups=("$PASS42" "$PASS43")
"${audit[@]}" --groups "${groups[@]}" --through score
```

Confirm that each process group shut down with exit status zero. An incomplete
or failed role does not count. Use a fresh group name for a retry and retain
failed evidence. Replacing an earlier scoring job invalidates the dependent
jobs, including the later score if the replacement breaks seed order.

```bash
for tag in 42A 42B 43B 43A; do
    launch "${tag:0:2}" "${tag:2:1}" "t${tag,,}"
    groups+=("$prefix-t${tag,,}")
done
"${audit[@]}" --groups "${groups[@]}" --through timing
for role in probe burst; do
    for seed in 42 43; do
        launch "$seed" "$role" "$role$seed"
        groups+=("$prefix-$role$seed")
    done
    "${audit[@]}" --groups "${groups[@]}" --through "$role"
done
for seed in 42 43; do
    for rank_group in 0 1 2 3; do
        launch "$seed" "P$rank_group" "x${seed}p$rank_group"
        groups+=("$prefix-x${seed}p$rank_group")
    done
done
"${audit[@]}" --groups "${groups[@]}" --output "personal/$prefix-tables"
```

For a historical check, use this command on the authorized host with a new
output directory. It never starts a TPU job. Run receipt analysis in an
isolated CPU environment on that host, using the same lock.

```bash
export SOFTWHERE_BACKEND=cpu TORCH_DEVICE_BACKEND_AUTOLOAD=0 WANDB_MODE=disabled
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export UV_PROJECT_ENVIRONMENT="$PWD/personal/cpu"
uv sync --frozen --extra cpu
uv run --no-sync python -m lookwhere.dense_budget_report \
    --commit 5f6bf664b1cb793fb2bb2636f4570144301bf2ee \
    --groups pr53-score{42,43} pr53-t{42a,42b,43b,43a} \
        pr53-probe{42,43} pr53-burst{42,43} pr53-x{42,43}p{0..3} \
    --output personal/pr53-recheck
```

## Decisions fixed before measurement

* The primary speed check is fresh K16 against both K72 controls. A pass
  requires a pooled median latency ratio ≤0.95 and at least 25 strict wins
  in 32 blocks against each control in each session. `faster_than_k72` reports
  this comparison at each width. `faster` adds the same-width controls.
* A joint lead at one K requires that stricter speed result, a dense mIoU
  advantage ≥0.50 percentage points over every required control in both
  seeds and a nominal lower 95% bound ≥−0.50 points for crowded recall
  against native K72, also in each seed.
* The K72 decision study requires the 95% lower endpoint to exceed 1% of
  attempts in both seeds for both robust and numerically confirmed
  reversals. The individual probe runs call the confirmed count
  `soft72/robust`. In `decisions.csv`, `robust` is the FP32 count before
  confirmation and `confirmed` is the count after the FP64 readout check.

## Reading the measurements

**Physical widths.** `soft16`, `soft32`, `soft48`, `soft64` and `soft72` restart
four-map D2 at the given K. `skip64` selects 72 and discards the final two
sites of each map before extraction. Those eight sites previously suppressed
other candidates. `matchedK` is single-map LookWhere D2 and `gridK` caches
fixed geometry. All paths use five prefix tokens, a 154-pixel selector view,
a 518-pixel full patch projection, sparse BF16-autocast transformer, FP32
scores, five-neighbor readout and checked bounded dense mask. The host receipt
pads its index array to 72 only after inference. The model receives K+5 tokens.

**Latency.** `latency.csv`, `block-medians.csv` and `timing-contrasts.csv`
describe **unprofiled** batch-one requests. The interval covers decoded host
RGB to synchronized host mask, including CPU preparation, device copies,
selection, extraction and prediction. Decode and audit work stay outside.
A/B rotate the same 32 blocks across chips. They share recipients and are
dependent. The decision uses pooled p50 and 25 strict wins among the 32
paired block medians. Bounds are paired block bootstrap intervals on the
median block ratio or difference. `drop_first_` removes both members when
either was first. The uniform time shift is a sensitivity calculation.

**Quality.** `quality.csv` and `quality-contrasts.csv` use percentage levels
and percentage-point differences. Pixel accuracy and mIoU pool 150-class
pixel counts first. One- and two-hit coverage refer to eligible patch-mode
components with at least three or six components per scene image. The two
thresholds include 10,615 and 8,489 components respectively. Per-component
gains and losses are paired. Only crowded recall for four fresh widths versus
native K72 receives additional family-adjusted bounds. `gates.csv` and
`controls.csv` combine the registered timing and quality conditions. The
native K72 row has zero loss against itself by definition. No speed result
at a different width can rescue a quality failure.

**Decisions.** `decisions.csv`, `owners.csv` and `effects.csv` use one fixed
slot per image and width. `native_minus_exchange` and `native_minus_replay`
are gains in mean cross-entropy, in nats per valid pixel, averaged equally
across scored images. Lower loss is better. Positive `exchange_minus_replay`
favors replay. A reversal means opposite signs after the two-sided tie
exclusion (either absolute change ≤0.000001). `robust` requires different downstream sets and both magnitudes
above 0.0001. `confirmed` also requires the same direction and margins in
the FP64 host readout. This check interpolates the same sparse features
before projection, reversing the order in the TPU readout. Reverse-order
TPU reruns check repeatability separately. The owner mismatch counts in
`owners.csv` compare the original quota owner with the highest-scoring map,
including rejected alternatives. A tie favors the first map. A disagreement
can occur under a valid quota allocation. Both primary rates use **all**
2,019 attempts per seed, including ineligible cases as zero events.
Percentage entries in `effects.csv` scale numerators by 100. The raw event
counts are in `decisions.csv`. For every scored unchanged suffix the verifier
requires identical feature hashes, mask hashes and losses. Legal last-slot
interventions must have an unchanged suffix. The geometry audit reconstructs
prefix eligibility, conflicts and exhaustion. Verifying score ranks beyond
the captured winners requires rerunning the frozen selector.
Conditional cells with no denominator are blank. `draws` counts bootstrap
replications with a positive denominator. `specificity.csv` reports exploratory
paired differences in rates, SoftWhere minus matched LookWhere in points,
at the same K72 draw. Choices can have different sites and eligibility.
K219 is only a mechanism check.

**Throughput and attribution.** `burst.csv` and `burst-windows.csv` measure
four concurrent local batches of eight over two steps per window. Use 1,024
valid measured images divided by the sum of window spans. Untimed B8
repetitions check exact B8 results. Counts against B1 measure batch-shape
drift separately. `captures.csv` inventories the 32 isolated traces, each
with three warmup and five recorded requests. Host spans include waits,
can overlap device work and cannot be added to ordinary request latencies.
`runs.csv` and `calibration.csv` bind the measurement groups to software and data.
Audit W&B separately against the private run summaries, history and downloaded
four-file XPlane artifacts. Each automatic W&B dashboard describes rank zero.

## Separate follow-up on pixel drift

The [B8 observation and follow-up protocol](https://github.com/engichang1467/softwhere/pull/53#issuecomment-7887941167)
postdate the primary registration. B8 can reproduce itself exactly while
disagreeing with B1. A digest changes even for one pixel. Measure this
separately **after** closing the original measurements. In the original study
the follow-up code is on a subsequent revision. Its receipt records both
commits, the original score checksums and the burst receipt for this seed.

From the TPU launcher environment above, on the same boot and using the
original prefix, run the following in a clean checkout that includes the drift
role. Each invocation makes a fresh group. The prefix below is the original
one. Replace it if using a fresh replication.

```bash
prefix=pr53
export PASS42=$prefix-score42 PASS43=$prefix-score43
for seed in 42 43; do
    BURST="$prefix-burst$seed" WANDB_GROUP="$prefix-drift$seed" \
        ./tpu/run_budget_replay.sh "$seed" drift
done
```

Read `scoring.json` in each private `personal/$prefix-drift$seed/budget-$seed/`
output. For every method the audit repeats B8 on the original rank, window and
ordered groups of eight, plus a separate B1 prediction for each recipient.
It validates the identity of both paths against their own archived layouts
and complete masks. B1 features and per-image pixel counts must also match.
A repeat mismatch invalidates attribution. The `audit/exact` field refers
to these within-shape checks. The `drift` table reports between-shape
comparisons under `all`, `same_sites` and, where applicable,
`different_sites`. The latter two compare **ordered** site lists. A reordering alone qualifies
as a difference. Identical IDs do not establish feature equality across
batch shapes.

Use all 1,024 images per seed and method for the all-pixel rate. Exclude
target 255 for the non-void rate, pixel accuracy and mIoU. The p50, p95 and
maximum are changed pixels per image before void exclusion. Differences
in accuracy and mIoU use B8 minus B1 in percentage points. These descriptive
results do not enter the speed or quality decision. The published follow-up
ran on [6b25fe4d](https://github.com/engichang1467/softwhere/commit/6b25fe4d1c7cdc289010025742520616c6e3db51).
Its groups used the original prefix `pr53` and followed both P3 jobs.
To recheck an existing study, preserve its groups and give any new replay
a different `WANDB_GROUP` suffix. Match each burst receipt to the exported
`runs.csv` before interpreting changes.

In the public
`batch-drift.csv`, `image_valid_*` describes changes within each non-void
image as a percentage of its valid pixels. The `above_*` columns count
images strictly above the indicated percentage. The pooled `valid_pct`
weights by valid-pixel count. Images with no valid pixels still count in
the full-mask summaries.

## What the pilot established

* [Quality](https://github.com/engichang1467/softwhere/pull/53#issuecomment-7887019249) and
  [latency](https://github.com/engichang1467/softwhere/pull/53#issuecomment-7887683087) failed the joint requirement.
  Even the change from 77 to 21 actual input tokens did not reliably
  lower batch-one request time.
* [Replay](https://github.com/engichang1467/softwhere/pull/53#issuecomment-7888063533) reversed the preferred site on
  150 and 163 of 2,019 attempts at K72 in seeds 42 and 43. Of these,
  **147 and 157 passed the robust margins and FP64 confirmation**.
  The lower 95% endpoints were 6.18% and 6.64%, above the 1% threshold.
  Mean CE included scored ties. Both SoftWhere mean exchange-minus-replay
  intervals included zero.
* Keep defaults unchanged. A learned replay objective would require a
  separate controlled training study and an independently credible speed
  path. The calibration data cannot establish a held-out improvement.
