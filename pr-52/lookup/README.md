# SoftWhere PR 52 · compiled packing on the full mask path

This supplement tests whether the [component result](https://github.com/engichang1467/softwhere/pull/52#issuecomment-7884887969)
transfers to a complete request. The [registered comparison](https://github.com/engichang1467/softwhere/pull/52#issuecomment-7884810595)
keeps the bounded mask on both sides. The [primary result](https://github.com/engichang1467/softwhere/pull/52#issuecomment-7884505267)
and production defaults remain unchanged.

## Read the tables

- [timing.csv](timing.csv) compares the original dense patch convolution with the compiled gather and pack plus eager BF16 linear layer. Positive savings favor lookup. The clock includes host preprocessing from decoded RGB, transfers, selection, ViT extraction, readout, resize and synchronized return of the mask. It excludes JPEG decode and verification.
- [blocks.csv](blocks.csv) records the two medians in each 16-image block and a sensitivity calculation dropping both observations whenever either ran first. That leaves 14 image pairs per block. The median of block differences and a difference between pooled medians estimate different quantities.
- [controls.csv](controls.csv) applies the same change to all selectors. The ratio divides learned time by control time. A positive gap means additional milliseconds required to reach 95% of the corresponding control median. We report these descriptive contrasts separately from the registered comparisons.
- [profiles.csv](profiles.csv) links all 32 XPlanes to their rank, run, isolated capture and artifact. Each pair uses the same device. Profiling order within a policy repeats across seeds. The 16 original dashboards and rooflines describe rank zero of each of eight launches. The table and summary plot include all four ranks. Allocator peaks describe memory occupation. Bandwidth and duty cycle are separate metrics.
- [runs.csv](runs.csv) contains both full passes, four timing sessions and eight profile launches in order. [study.json](study.json) gives software versions, checkpoint hashes, acceptance criteria, primary manifest digests and W&B image checksums.

Rank 72 uses score-aware fill. Full 64 derives 64 anchor sites from the complete layout.
Skip 64 omits the extra fill. Native 72 is the sequential reference. Matched uses
LookWhere with distance-2 suppression. Grid uses the existing static geometry
cache. K denotes actual patch tokens. Five prefix tokens are additional.

## Verify or render

From an unmodified copy of this directory, use Python 3.12 with NumPy and Matplotlib.
The public check authenticates the published aggregates against their checksum file.
It recomputes the median paired block effects and the screen from reported medians.
Private images, per-image timings, masks, logs and checkpoints are excluded.
Recomputing pooled quantiles from individual requests requires the private replay.

```bash
sha256sum --check SHA256SUMS
uv run --no-project --with numpy==2.5.5 python -B check.py
uv run --no-project --with numpy==2.5.5 --with matplotlib python -B render.py ../rendered
```

## Interpretation

The 256 timing scenes are disjoint from primary timing and warmup. They remain part
of the same training-calibration population. Sessions reuse them. The four panels
are dependent. Unadjusted 95% intervals use 20,000 within-session draws of whole
blocks, seeded 42. Each cell requires at least 5% lower pooled median and at least
13 of 16 strictly faster block medians. All four sessions must pass for a policy.
A component win alone cannot demonstrate faster or more accurate selection.

[Measured revision](https://github.com/engichang1467/softwhere/tree/983adc14cb9dfa0db86df8d49fcca15e3ed84a7d)
· [Launch instructions](https://github.com/engichang1467/softwhere/blob/983adc14cb9dfa0db86df8d49fcca15e3ed84a7d/docs/mask-projection-replay.md#conditional-image-follow-up)
· [Static operator](https://github.com/engichang1467/softwhere/blob/f43cb756b51aed8b723f14cdea23294955e4074a/lookwhere/dense_mask_pack.py)
