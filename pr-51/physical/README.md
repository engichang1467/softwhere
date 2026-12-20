# SoftWhere · physical K64 and K72

[PR #51](https://github.com/engichang1467/softwhere/pull/51) · [Protocol](https://github.com/engichang1467/softwhere/blob/62f5fa9f869f77a504ebf3bd41beaf594d32bf92/docs/physical-k64.md) · [W&B comparison](https://forge.coreweave.com/wandb/cataluna84/softwhere/runs/lswm0y2q) · [All-rank XProf](https://forge.coreweave.com/wandb/cataluna84/softwhere/artifacts/xprof-profile/pr51-physical-b1-xprof-profile/v0)

## Decision

Keep native K72 as the development reference. Dropping the last two slots per map lost 316 and 324 crowded hits across seeds 42 and 43. Direct anchor extraction saved work against the version that still computes replacements. Neither K64 variant passed the registered latency test against all controls. See [the illustrated report](softwhere-pr51.pdf) and the PR discussion for the run ledger and limitations.

This is a frozen diagnostic on 2,019 ADE20K training-calibration images. Both K64 variants retain all 72 native suppression decisions. They send 64 sites plus five prefix tokens to the transformer. The K72 paths send 72 sites plus five prefixes. A smaller learned quota has yet to be tested. No official validation or COCO-Stuff evaluation was performed.

## Read the tables

- [Quality](quality.csv) records pooled crowded one-hit recall and 150-class dense pixel mIoU by seed and policy. [Recall](recall.csv) adds two-hit and broader eligibility checks. Crowded images have at least six eligible components and the broader set has at least three.
- [Effects](effects.csv) reports candidate minus reference in percentage points, from 20,000 paired whole-scene bootstrap draws with seed 42. The 98.75% intervals apply to four primary crowded comparisons across seeds and native or rank72 controls. Other adjusted-width bands are descriptive. `soft_full64` and `soft_skip64` are identical for quality. Each nominal lower endpoint must be ≥ −0.50 pp.
- [Timing](latency.csv) records pooled batch-one percentiles for 1,024 requests each. [Blocks](block-medians.csv) contains a median for each group of 32 calls. Pair by session and slot. Slot i in A reappears on another chip in B at (i + 1) modulo 32. Never count these rotations as independent scenes.
- [Comparisons](paired.csv) combines pooled p50 ratios with within-block paired effects. Confidence intervals resample 32 intact blocks with replacement 20,000 times within each session. A speed pass requires a pooled p50 ratio ≤ 0.95 and ≥ 25 strict wins over each matched and grid control at both widths in all four sessions. The required uniform reduction is a sensitivity calculation with the control held fixed.
- [Profiles](profiles.csv) summarizes 44 five-step captures. The preflight, reference passes, concurrent post-timing A/B profiles and isolated C/D profiles serve different purposes. Use C/D for descriptive isolated utilization and ordinary A/B requests for latency. The two excluded PNGs show the failed first 42C attempt, segregated from every estimate. Rank zero dashboards include their method labels in the ledger in the PR.

## Verify an independent download

On a cloud host, download this directory at its pinned commit, check the SHA-256 of `SHA256SUMS` against the PR and run the following from this directory.

```bash
sha256sum --check SHA256SUMS
uv run --no-project --with numpy==2.5.5 python -B check.py
```

The checker recomputes pooled recall, differences between reported mIoU values, paired block intervals and the two screening decisions. It checks the scope of all 44 profiles. Recreating masks and class totals, resampling individual scenes or reconstructing session percentiles requires private records. Source images, per-image assignments and predictions, per-request rows, class arrays and working receipts are excluded from this release.
