# TextAware precision and restart audit

This is a development study for the grounding comparison in [PR #68](https://github.com/engichang1467/softwhere/pull/68). The reference report at `129622197be88a2508ed7be2cde5906f4a9ce914` describes CUDA training on two ranks. A four-chip v6e run is an independent replication. It cannot reproduce a particular lost CUDA update without the weights and optimizer state that preceded it.

## Evidence to recover

1. Match both seeds (42 and 43) and all five arms (A, C, X, B, D) to the release, teacher, model revision, selector, checkpoint and schedule. Treat update 128 and 2,000 as separate exploratory endpoints. A training loss or a count of completed fits cannot replace evaluation.
2. Require exactly 1,538 paired development images, 5,068 pairs, both recipients and five conditions. Check each expected row independently of the order of the shards. Reject nonfinite metrics, changed recipients, incomplete arms, duplicate keys and inconsistent validity, IoU or correctness. Distinguish 506,800 rows from the number of independent photos.
3. Recompute C minus A and C matched minus swapped in each seed. Report D minus B and D matched minus swapped as a separate secondary family. Resample photos together across conditions, arms and seeds for 20,000 draws with seed 42. Report nominal 95% and within-family 98.75% two-sided intervals. Preserve negative results and all prior uncertainty. Report missing raw evidence explicitly.

## Numerical tests

Measure signed AdamW updates around 2⁻⁷, 2⁻⁵, 2⁻⁴ and 1 with positive, negative, missing and zero gradients. Use zero decay for the zero-gradient control. Track the FP32 proposal, adjacent BF16 values, stored change and observable forward change. Vary parameter and moment storage independently in an arithmetic reference and check the actual optimizer on each TPU rank. Matrix multiplication precision is a separate choice.

Audit a legacy checkpoint separately from an FP32 master-weight checkpoint. Check training, evaluation and profiling after loading, including parameter names, dtypes, values, optimizer moments and step, next samples, schedule, ordered sites, first logits, greedy output and stop position where applicable. Reject unverified migrations. A short flat gate history alone cannot identify missing gradients.

## TPU replication if the original files are unavailable

Use the pinned UNC archive and quarantine the known cross-split duplicate. Verify the full audit hash, teacher digest and Qwen3-1.7B revision in the [original protocol](textaware-refcoco-pilot.md). Keep official validation, testA and testB sealed. Use the engineering partition for smoke and restart tests. Record a failed readiness check before expanding training.

Keep the DINOv2 extractor and language model frozen. Use the 154/518 views, K72, four maps, sequential D2 suppression and the same 600-update spatial distillation schedule per seed. Use 128 alignment updates on the 2,000-update schedule, answer checks every 32 updates, effective batch 256, AdamW at 1e-4, 3% warmup, cosine decay to 1%, no weight decay and clipping at 1. Use FP32 trainable storage and BF16 compute. Preserve order within a seed. Report microbatch, accumulation, execution order, restarts and actual completed exposure.

Time synchronized, unprofiled work separately from three warmup and five active profile steps. Record HBM, duty cycle, XProf completeness and W&B readback. No training or timing result changes a production default. If capacity limits a run, identify every missing cell and withhold the full-split decision.

## Engineering controls and the analysis boundary

Use K72 on the pinned development release and retain the official validation and test splits for later confirmation. The two selector runs and ten fits form the primary TPU series. Compare only within a seed and hold the distilled selector fixed across that seed's five arms. Use the 128-update checkpoint, including the shared 2,000-step cosine horizon even when a job pauses early.

Report these numerical controls separately.

- Compare C at 1–4 updates on the engineering split. Start with two identical saved distillation states, pause one after the first of four updates and resume it. Use four ranks, batch eight, accumulation one, a 128-update horizon, zero weight decay and a checkpoint each step. Compare FP32 master tensors, both AdamW moments, schedules, sampler order and the non-timing history. Gate cold inference on an exact state match. Treat any failed exact comparison as a failure even when the rounded weights agree.
- Diagnose the role of gradient bucket rebuilding on the same engineering split. Both variants add the same gradient-coverage checks. Compare each variant against its own uninterrupted trajectory. Disabling bucket rebuild also changes traversal and bucket formation, so this test alone cannot isolate the cause.
- The seed-42 pilot selector resumed after 32 updates and its A arm resumed after one alignment update. Repeat all 600 selector updates and A without interruption. Separately repeat A from the original saved selector. The second comparison isolates alignment recovery from changes in the selector. Neither additional fit is a third training seed.
- Keep training throughput and profiled work separate. Capture three warm and five active microbatches from frozen saved states, with gradients and distributed communication enabled and no optimizer update. A terminal sample reflects the time of the most recent log entry. Do not attribute its values to a specific kernel.
- Use the pilot's native scalar decoder as the reference. Repeated ranks evaluating the same pair provide a reproducibility check. Report the number of distinct recipients and the observed score changes. A separate fixed-width protocol must disclose any disagreement and cannot count as exact scalar replication.

### Reproduce a training arm

Use a prepared UNC root with the pinned annotation audit, the original ViT-B/14 teacher, a pinned Qwen3-1.7B cache, a private environment file and a fresh output root. Use `uv sync --frozen --extra tpu --extra textaware` on the TPU host.

```bash
export SOFTWHERE_BACKEND=tpu OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD:$PWD/lookwhere"
uv run --no-sync --env-file .env ./tpu/run_tpu_dist.sh -m textaware.train \
  --device tpu --dataset refcoco --data-dir "$DATA" --output-dir "$PILOT" \
  --lookwhere-checkpoint "$TEACHER" --cache-dir "$CACHE" \
  --seed 42 --arms A C X --batch-size 64 --grad-acc-steps 4 \
  --trainable-precision fp32 --fixed-padding --max-seq-len 128 \
  --distill-steps 600 --max-steps 2000 --stop-after-updates 128 \
  --save-steps 32 --check-answer-every 32 --num-workers 0 \
  --wandb-project softwhere --wandb-mode online
```

Use `--distill-only --distill-stop-after-updates 32` without `--arms`, `--stop-after-updates` or `--check-answer-every` for the original selector pause, then complete the selector. Request just `--arms A --stop-after-updates 1` before the three-arm command to replay the alignment interruption. For B and D use `--arms B D --save-steps 64`. For seed 43 run `--arms X C A` followed by `--arms D B` in two invocations. The pilot reverses order within each group for that seed and resets the RNG per arm. The initial seed-42 B attempt stopped during TPU compilation, before its first update. Seed-43 MLP runs were moved ahead of the gated retries. Wall-clock order is therefore only partially balanced.

### Affine precision in gated runs

The initial TPU B forward/backward attempt failed in the LayerNorm lowering. FP32 trainable scale and bias met BF16 activations from the frozen decoder or visual media. In gated attention and its feed-forward block, promote a mixed BF16 input to FP32 at the LayerNorm boundary on TPU, then return the normalized values in the incoming dtype. Keep both gradients and AdamW moments for the trainable leaves in FP32. This change leaves CUDA, the MLP arms, like-dtype paths and checkpoint keys unchanged. Validate gated updates and gradients on hardware before drawing conclusions about this change.

### Reproduce a capture

```bash
uv run --no-sync ./tpu/run_tpu_dist.sh -m tools.profile_refcoco \
  --data-dir "$DATA" --pilot "$PILOT" --cache-dir "$CACHE" \
  --lookwhere-checkpoint "$TEACHER" --seed 42 --arm C --update 128 \
  --checkpoint-sha256 "$PIN" --output "$PROFILE"
uv run --no-sync python -m tools.report_refcoco_profiles \
  --capture "42-C=$PROFILE" --output "$PROFILE_REPORT"
```

Keep model state, private rows, credentials and source images out of public assets. Only publish aggregate results and inspected profile evidence.
