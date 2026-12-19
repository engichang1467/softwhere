# ImageNet-1K · H5 production study

Experiment 2 of SoftWhere TextAware. Measure the full 15 dense + 20 GRPO epoch LookThere schedule and its actual sparsity, time, top-1 and top-5 accuracy. The H5 pilot and the incomplete PR #40 run provide operating points. Neither supplies a matched 35-epoch control. This step alone cannot establish the SoftWhere speedup or the later ADE20K result.

## Which revision to use

The [completed run and its 19 figures](https://github.com/engichang1467/softwhere/pull/42#issuecomment-7830454740)
used [`7c36289f`](https://github.com/engichang1467/softwhere/commit/7c36289f318ac551893e6abca7d050617b5aa265)
for training, [`ba040229`](https://github.com/engichang1467/softwhere/commit/ba040229940cd51865aa11a4aac842cab959407a)
for the four-chip replay and [`ae26176f`](https://github.com/engichang1467/softwhere/commit/ae26176f946ba8011e4d670a8b09283e9074d687)
for the historical report. Use an isolated cloud checkout of the matching
revision for each step. Training hashes the source and `uv.lock`. Changing
telemetry, training code or the lockfile changes this identity. Keep the
hash checks enabled. New runs use a new group and record their own revision.

The original fit had no restarts. The following safeguards apply to new runs.

- Preserve the W&B URL, project, entity and group. Online H5 resume requires
  the original run. It reads back the retained prefix through the verified
  update and replays a missing suffix. Conflicting values stop the resume.
  Check the final audit before publishing. A normalized launch command is
  a label. Record all inputs, flags, seed and hashes separately.
- A pointer records committed progress. To establish recoverability, use the
  restore check with the corresponding optimizer slot and matching code.
  A crash after pointer publication can lose the timing event. A verified
  resume records `checkpoint/restored_without_timing` at that update.
  The report lists those updates, treats logged cost as a lower bound and
  estimates future save times from timed saves only. An unexplained gap
  still fails the audit.
- Compare the two trained endpoints as a trajectory. A causal comparison
  requires matched training exposure or a same-weight inference replay.
  Report selected and allocated patch counts separately.

## Preregistered checks

Use the pinned [ImageNet and DINOv2 inputs](imagenet-training.md) on the existing four-chip TPU. Preserve both PR #40 slots and start H5 from the original ViT-B/14 with registers. Never reuse the paused directory. The PR #41 [pilot](imagenet-throughput.md) selected peak extractor LR 1e-4 and dense AdamW decay 0.01. Run one cosine schedule over the whole fit with linear warmup for 35,035 updates and floor 1e-6. Keep extractor moments through the transition. In GRPO use decay 0.02, selector peak 2e-5 with 20,020 warmup updates, eight draws, penalty 0.2 and target keep 0.1. Retain parent clipping, sampling and augmentation with seed 42.

Use BF16 image transport with FP32 widening, BF16 neural autocast, FP32 policy probabilities, losses and optimizer state. Defer metric transfer up to 32 updates. Pack selected sites on device during GRPO. Leave compilation, separate prefetch and scheduled denominators out of this run.

| Stage | Zero-based updates, stop excluded | Valid images |
|---|---:|---:|
| Dense | 0–150150 | 19,217,505 |
| GRPO 6 | 150150–216883 | 8,541,146 |
| GRPO 6 + 18 | 216883–283616 | 8,541,033 |
| GRPO 6 + 18 + 37 | 283616–350350 | 8,541,161 |

Four ranks × 32 inputs give 10,010 updates per epoch. Each last batch has 15 valid slots on rank zero and three fully masked ranks. Flooring the new thirds moves 64 examples from the middle to the last GRPO stage relative to PR #40. Total exposure stays at 44,840,845 images and 204,986,720 valid rollouts.

- Before training, test each grid and the actual tails, verify a checkpoint restore and profile disposable states with three warmup and five active updates per phase.
- At update 1,920 save and reload the production state. Require finite statistics, correct sample totals and at least 10% measured memory headroom on every chip. Screen for H6-like collapse using a fixed 5,000-image train-only probe with five examples per class beyond the parent exposure prefix, excluding the pilot holdouts, repeated byte groups and official validation matches. Require FP32 probe accuracy above 1% and cross-entropy below 6.80. Compare the same checkpoint under BF16 input transport with a paired whole-image 95% lower bound of at least −0.50 pp for top-1 (20,000 draws, seed 42). Stop on failure without substituting H6. Passing this probe cannot establish training precision parity or ADE20K recall.
- Preserve the sealed training order. The probe rows subsequently enter training and cannot serve as final test data. Evaluate the fixed schedule on all 50,000 official validation images, with a separate 49,201-image byte-disjoint sensitivity result. Do not select epochs or hyperparameters from official validation.
- Save every 1,000 updates and at epoch and stage boundaries, plus initial and early checks. Retain both rolling slots and immutable dense and final weights. Track actual phase rates, checkpoints, HBM, duty cycle, realized K, fallback and failures. Publish complete and partial results separately, with W&B, profile links and all final charts. Require a new capacity decision if the existing host expires.

## Reproduction and recovery

Run from a clean checkout of the tested commit on the already provisioned host. Use the same audited pack, DINO weights, locked TPU environment and private `.env` as the pilot. Check that no other study owns the host. If the checkout is separate, hard-link its `personal/tpu-study.lock` to the host's common study lock before launching. The shell checks both volumes and refuses to train without successful smoke and profile receipts.

```bash
export IMAGENET_PACK="${IMAGENET_PACK:?Set the verified pack directory on the cloud host}"
export DINO_WEIGHTS="${DINO_WEIGHTS:?Set the verified weights file on the cloud host}"
export WANDB_GROUP="in1k-h5-$(git rev-parse --short=8 HEAD)"
make imagenet-h5-smoke
make imagenet-h5-profile
make imagenet-h5-train
```

Smoke runs in shared memory. All fit checkpoints, public metric journals and profile receipts remain on the persistent volume. Require per-rank allocator high-water marks before starting production. Report training rate using valid global examples divided by the slowest rank's window time. Keep validation, profiling, durability and telemetry costs separate. Training K averages eight stochastic draws, with global per-draw padding and first-draw classification CE. Validation always uses the complete selector after dense warmup. Report actual sparsity separately from the 10% keep target.

For interruption recovery, keep the original group, private W&B identity, committed index, journal and both rolling slots together. Verify the last committed step and that the interruption is understood. Run `bash tpu/run_imagenet_study.sh --check-resume "personal/$WANDB_GROUP"` and rerun only `make imagenet-h5-train` on the same commit and inputs. The early check repeats when resuming at update 1,920. Stop on a failed stability or memory check. Never reset the pointer to bypass a failure. Keep the paused PR #40 directory intact.

## Verification and reporting

Use a separate, locked CPU environment on the approved cloud host for the reporting revision. Leave the training checkout pinned to the measured commit. Keep the group and monitor samples in a protected cloud directory. Limit workstation use to SSH, SCP and cloud control. The observer reads four chip rows from the existing tpu-top pane. The report sorts samples by timestamp and shows gaps. Keep the original profile launcher log for per-phase event-limit warnings. The stored raw profile and the parser output can have different coverage.

```bash
uv run --env-file .env --no-sync python -m tools.imagenet_verify42 --root "$GROUP_DIR" --final --output "$PRIVATE/readback.json"
uv run --no-sync python -m tools.imagenet_summary42 "$GROUP_DIR" --strict
uv run --no-sync python -m tools.imagenet_report42 "$GROUP_DIR" --observations "$PRIVATE"/h5-train-*.ndjson --output "$PRIVATE/report" --strict --elapsed-seconds "$WALL_SECONDS" --usd-per-chip-hour "$RATE"
```

Use a new output path each time. Set elapsed seconds from the fit launcher including startup, validation, writes and any retries. Use the [regional Trillium Flex-start price](https://cloud.google.com/tpu/pricing) per chip-hour as a planning rate. Report idle time, profiles and disk charges separately. During training omit `--strict` and `--final`, label all metrics provisional, and check which history fields have reached W&B. A live audit can tolerate indexing delays. Require both strict checks, the final launch receipt and all four profile receipts before claiming completion.

Only publish reviewed aggregate figures, the PDF and summary JSON. Preserve separate links to verified W&B runs, profiles and milestone weights. Do not publish the private group, licensed examples, row identifiers or rolling optimizer states.

## Paired checks after training

This follow-up is exploratory. We added it after seeing intermediate aggregate scores. Compare the **scheduled** dense endpoint at epoch 15 with the native endpoint at epoch 35. The result measures the combined change in training and inference policy for one seed. It cannot isolate the effect of the GRPO objective.

For a separately authorized replay, use the replay revision in its own cloud checkout on the same mounted volume after training exits. Keep the original fit group and packed data read-only. The launcher acquires the original study lock, requires success from all four replay ranks and writes a SHA-256 receipt in a new private output directory. Set `GROUP_DIR` to the original absolute study directory and `PAIRS_DIR` to an unused path outside that checkout and the pack. Retain the two input environment variables from the reproduction instructions.

```bash
bash tpu/run_imagenet_pairs42.sh "$GROUP_DIR" "$PAIRS_DIR"
```

The replay verifies the measured [training revision](https://github.com/engichang1467/softwhere/commit/7c36289f318ac551893e6abca7d050617b5aa265), source and pack hashes, both milestone weights and sampler settings. It runs validation with the original row order, seed 42, eight images per rank, FP32 inputs and BF16 autocast. Each checkpoint must reproduce the logged top-1 and top-5 counts, selection aggregates and losses (absolute CE tolerance 1e−6). Each row must have exactly one owner. Never substitute unpaired estimates for missing predictions. Account for the extra inference time separately from the fit.

Copy only `pairs.ok` and `pairs.json` into the protected replay directory on the same cloud host. Add `--pairs "$PAIRS_DIR"` to the strict report command. It verifies the digest and endpoint margins and regenerates the intervals. The public `metrics.json` contains 18 counts under `paired.contingency`. Axis 1 separates byte-disjoint images from overlaps. Axes 2 and 3 give dense and final outcomes respectively, ordered as a top-five miss, a top-five hit outside rank one, and a top-one hit. No images, labels or individual predictions leave the host.

Reproduce the paired statistics from the public report alone with the same locked Python environment.

```bash
uv run --no-sync python - <<'PY'
import json
from pathlib import Path
from tools.imagenet_pair_stats42 import paired_counts
evidence = json.loads(Path("metrics.json").read_bytes())["paired"]
assert paired_counts(evidence["contingency"]) == evidence["comparisons"]
PY
```

Resample whole images in pairs using 20,000 multinomial draws over identical joint outcomes with seed 42. Report final minus dense in percentage points for top-1 and top-5 on all 50,000 images and the nested 49,201-image subset. Report percentile 95% intervals and Bonferroni 98.75% intervals for each of the four comparisons (95% family coverage target). Exact two-sided McNemar p-values are unadjusted. The intervals measure image sampling uncertainty. They do not measure training-seed variation or correct for repeated inspection of intermediate scores.

For the timing figure, use only full GRPO windows of 100 optimizer updates and 12,800 valid images within one grid stage. Compare selected and padded widths with milliseconds per update using Spearman correlation separately in each stage. Widths are averaged over eight draws. Padding depends on the maximum across ranks for each draw. Correlation can also reflect changes during training. Neither the observed correlation nor validation sparsity establishes a compute speedup.

## Remaining time on the current host

For a live snapshot after one complete epoch, pair the PR 42 public metrics file with the [PR 41 timing measurements](https://raw.githubusercontent.com/engichang1467/softwhere/797cdc0055bd21118978bbd56c03f80730d0cd32/pr-41/metrics.json). Use the journal timestamp at the measured update, including its UTC offset. Check the VM's termination timestamp or derive the limit from its last start and maximum runtime. Keep the prediction separate from measured results.

```bash
uv run --no-sync python -m tools.imagenet_budget42 "$METRICS42" "$METRICS41" \
  --as-of "$JOURNAL_TIME" --expires "$VM_LIMIT" --figure deadline.png > deadline.json
```

The estimate subtracts valid image counts per phase, including masked tails. It uses the latest complete dense epoch for remaining dense work. For GRPO it scales the matched pilot rates by the ratio of observed to pilot throughput in the latest active phase. Each GRPO stage becomes the reference after at least 600 updates so a short transition window cannot dominate the estimate. The rate uses all windows in that stage. The other two scenarios keep the pilot rates or reduce them by 30%. Variable padded capacity across eight draws can change the realized rate.

The estimate charges the remaining saves at their measured mean and excludes initialization from the evaluation mean. Sparse validation replaces the dense proxy once measured. A separate one-hour allowance covers transitions and uploads. Compare ordinary slack and slack with a 15% time reserve. These are scenarios, with no confidence level implied. Recompute after grid changes. A negative margin calls for a checkpoint and capacity review. The estimator never changes training or requests capacity.
