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
