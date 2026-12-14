# ImageNet-1K · H5 production study

Experiment 2 of SoftWhere TextAware. Measure the full 15 dense + 20 GRPO epoch LookThere schedule and its actual sparsity, time, top-1 and top-5 accuracy. The H5 pilot and the incomplete PR #40 run provide operating points. Neither supplies a matched 35-epoch control. This step alone cannot establish the SoftWhere speedup or the later ADE20K result.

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
export IMAGENET_PACK=/dev/shm/softwhere-in1k-49e2ee26/packed
export DINO_WEIGHTS=/mnt/data/softwhere/personal/imagenet40/model.safetensors
export WANDB_GROUP="in1k-h5-$(git rev-parse --short=8 HEAD)"
make imagenet-h5-smoke
make imagenet-h5-profile
make imagenet-h5-train
```

Smoke runs in shared memory. All fit checkpoints, public metric journals and profile receipts remain on the persistent volume. Require per-rank allocator high-water marks before starting production. Report training rate using valid global examples divided by the slowest rank's window time. Keep validation, profiling, durability and telemetry costs separate. Training K averages eight stochastic draws, with global per-draw padding and first-draw classification CE. Validation always uses the complete selector after dense warmup. Report actual sparsity separately from the 10% keep target.

For interruption recovery, keep the original group, private W&B identity, committed index, journal and both rolling slots together. Verify the last committed step and that the interruption is understood. Run `bash tpu/run_imagenet_study.sh --check-resume "personal/$WANDB_GROUP"` and rerun only `make imagenet-h5-train` on the same commit and inputs. The early check repeats when resuming at update 1,920. Stop on a failed stability or memory check. Never reset the pointer to bypass a failure. Keep the paused PR #40 directory intact.
