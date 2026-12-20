# SoftWhere · mask generation and selected-patch projection at batch one

[PR #52](https://github.com/engichang1467/softwhere/pull/52) · [Measurement code](https://github.com/engichang1467/softwhere/tree/215fe2b3264f0a80b0f2140b8af7b47de0fe5f95) · [Design](https://github.com/engichang1467/softwhere/blob/e859fd1e5543914375e07f3b9b4ceaafe8cfd63c/docs/mask-projection.md) · [Amendment](https://github.com/engichang1467/softwhere/pull/52#issuecomment-7881475593)

Start with **softwhere-pr52.pdf**. Open the PR's results comment for the recommendation and fresh-download verification. The 18 numbered figures reproduce the report pages. The 32 additional PNGs show rank-zero dashboards and rooflines from 16 isolated profiling jobs. W&B artifact links may require access to the SoftWhere project.

This is an inference engineering study on one four-chip v6e TPU. Each seed uses all 2,019 calibration images from ADE20K training and a shared, frozen balanced readout for that seed. Timing covers 1,024 scene representatives. The same scenes recur across policies, seeds and device rotations. Development results do not establish independent generalization.

## Verify a downloaded copy

Keep this folder together. Use Python 3.12 in a temporary analysis environment on the authorized cloud host. Copy the folder before drawing again so the original checksums remain usable.

```bash
sha256sum -c SHA256SUMS
uv run --no-project --with numpy==2.5.5 python check.py
uv run --no-project --with numpy==2.5.5 --with matplotlib==3.11.2 \
  --with pillow==13.0.0 --with pymupdf==2.3 --with reportlab==5.1.3 python render.py
```

The standalone checker recomputes timing decisions, block intervals and interactions, verifies the coverage denominators, and checks rank assignments and capture counts. It uses the published pooled quantiles and block medians. The original private archives are necessary to recompute full-mask comparisons, per-request quantiles, first-slot identities, restricted pooled p50 ratios or class totals. No scene or recipient IDs, image bytes, weights, paths to private files or per-request timings are included.

## Policies and variants

- Native 72 uses the four-map SoftWhere selector and distance-two suppression. Rank 72 fills eight slots with the ranked replacement rule. Full 64 computes the replacement layout and discards eight slots. Skip 64 keeps the same 16 anchors per map without replacement work.
- Matched 64 and 72 use the frozen LookWhere selector and matched suppression. Grid 64 and 72 use fixed 8 × 8 and 8 × 9 layouts with cached geometry.
- `base` is the PR #51 path. `mask` guards the 37 × 37 FP32 score grid before bilinear resize and a checked uint8 host return. `project` gathers ordered patches and packs width groups in FP32 before BF16 projection. `both` enables both changes. The 64- and 72-patch policies pass 69 and 77 tokens to the transformer in every implementation.
- The attempted compiled mask variants, the early BF16 cast and any launch that failed teardown are excluded. Inspect `study.json` for the diagnostic measurements and failures. The synthetic kernel screen came first, followed by the real-image screen and then the full replay. The 28 screening inputs are in the calibration split and disjoint from the 1,024 timed scenes.

## Independent projection check

The two supplemental W&B runs in `study.json` compare pre-normalization BF16 bit patterns, including signed zero. They use the same 2,019 images and eight ordered layouts per seed after timing and profiling. Each image receives a fresh full convolution and host gather, plus eight selected projections. This check has its own analysis revision and provides no inputs to measured requests. Each `rank_totals` row gives the policy, images, tokens, scalar count, affected images, affected tokens, affected scalars and largest absolute difference.

## Synchronized stage diagnostics

In `study.json`, each of the two entries in `stages` contains a separate
run URL, analysis SHA, receipt along with `median_us` and `quartiles_us` (25th and 75th percentiles) by implementation and
policy. These are 28 instrumented calls per combination on the warmup
images, seven per chip. They cover a different sample and add barriers.
Reporting medians separately avoids counting disabled stages as measured
zeroes. Do not sum these times or use them for the primary decision.

| Stage | Interval |
|---|---|
| prepare, upload | Host resize, crop and normalization, then upload |
| selector, scores | Low-resolution inference, then blocking map copy and finite check |
| nms, layout, site_upload | Sequential distance-two NMS, optional fill or truncation, then site upload |
| gather, pack | RGB row selection and column preparation for WHC256 only |
| embed | Remaining patch embedding work, including positions, selection and prefix concatenation |
| vit | Sparse transformer and final feature conversion |
| readout, neighbors, interpolate | FP32 affine projection without bias, dynamic neighbor planning where needed, then interpolation and bias on the 37 × 37 grid |
| guard, resize, argmax | The finite guard and masking, bilinear resize and class reduction. The optimized mask applies its guard before resize. |
| return | Validity status, uint8 conversion and complete host mask |
| projection_total, mask_total | Per-request durations summed **before** taking medians, from projection through prefix assembly and from the first guard or resize through return |

## Data dictionary

| File | Unit and interpretation |
|---|---|
| study.json | Tested SHA, package versions, checkpoint hashes, registered thresholds, synthetic and warmup diagnostics, preflights, failures and primary W&B records |
| runs.csv | One completed calibration, timing or profile job per row, including source and result hashes, W&B URL and process wall time |
| quality.csv | One row per policy and seed. Dense class-mean IoU over 2,019 masks. Recall counts whether an eligible component was hit at least once across 810 crowded images. |
| latency.csv | p50/p90/p95 in ms per session, panel, method and variant. Each row summarizes 1,024 synchronized calls. |
| blocks.csv | Median ns of 32 requests. Slot i from A occurs in B at (i + 1) mod 32. Arm pairs use the same slot in the same session and panel. |
| carryover.csv | Two medians in ns over 28 retained pairs per block and contrast, after excluding both calls whenever one ran first. These permit a second check of all restricted block wins, ratios and intervals. |
| paired.csv | 96 primary and 192 equally optimized contrasts. Ratio = candidate / reference. Differences = candidate − reference in ms. Restricted estimates exclude a whole pair if either member ran first. `extra_needed_ms` is the minimum uniform latency reduction to meet both criteria with the control fixed. |
| screen.csv | One policy and panel per row. Every session must pass the ≤0.95 pooled p50 ratio and ≥25/32 strict block-win requirements. |
| interaction.csv | Extra combined savings over the sum of the two separate savings, in ms. This combines three median paired differences with the same block draws. Positive favors the combination. |
| robustness.csv | Counts of blocks reaching 5% savings, ms margins to the target, and median block ratios excluding each rank in turn. |
| captures.csv | Checksums, step counts and TPU events for 64 isolated captures. Profiled span durations include instrumentation. |
| profiles.csv | XProf summary for each rank, direct W&B and artifact links, XPlane size and SHA-256. The second seed rotates the profiled chip per policy. `fw_*_us` and `fw_*_n` are device self time in µs and event counts for each framework group over the full five-step capture. |
| activity.csv | Four tpu-top display rows per window. Registration uses monotonic boundaries with 0.75 s trimmed from each end. `owner_rank` identifies the scheduled rank. Display order alone cannot identify the owning PCI device. |
| telemetry.csv | Sorted monitor counts and cadence. Average activity, average of per-sample maxima across displays, and sampled peak HBM across the measured windows. |

Uncertainty intervals use central 95% quantiles of 20,000 paired block bootstrap draws, PCG64 seed 42. Ratio and difference intervals describe medians across paired blocks. The pooled p50 ratio is a separate screening statistic. All intervals are descriptive and unadjusted for multiplicity. Timing spans decoded RGB through the validated 518 × 518 host mask. JPEG decoding, warmups, checksum comparisons and profiling are excluded from ordinary request time. The reported p50 savings percentage equals 100 × (1 − ratio).

## Profiles

For the operator comparison, `study.json` lists the exact op types in each group. XProf's device framework table supplies the summed self time over the five active calls. The report divides by five and gives the median over 16 captures. Every match in the full request contributes, including operations elsewhere in the model. An absent type contributes zero reported self time. This comparison does not measure the isolated cost of a Python function or include host dispatch.

The extra columns in `captures.csv` describe host activity during profiling.
For each of the five calls, take the outermost ATen operators on the
annotated thread. Measure from the last convolution start or the reshape
before patch address arithmetic to the shared prefix concatenation start.
Report the median duration in µs and the median operator count. Packing
runs from that reshape up to the linear call and is zero for dense paths.
We also sum only the outer ATen durations within packing and report counts of the index_select and pad calls across the whole step. The mask tail starts at the final bilinear resize or the bounded guard
and ends at step completion. These descriptive windows include dispatch,
overlapping accelerator work, possible waits and profiler overhead. They
cannot establish isolated kernel costs or explain a latency change by
themselves.

The two device markers in profiles.csv disaggregate the index group.
Do not add them twice. The [conditional diagnostic](https://github.com/engichang1467/softwhere/pull/52#issuecomment-7882898331)
uses a per-step host count of one, zero in its paired control, and matching
device activity in each selected trace. The checker evaluates this separately
from all registered timing outcomes.

The allocator fields in profiles.csv count XProf memory_profile allocation
snapshots with shape f32[1,150,518,518] or pred[1,150,518,518]. Compare
the largest recorded allocationBytes with the logical tensor size. Metadata
may use a placeholder op name. These records show shapes present at sampling,
not bytes allocated by an individual operator or total bytes moved. A zero
count means the shape is absent from the snapshots.

The post-hoc baseline_repeats entry in study.json uses blocks.csv. For each
session it shows how much the same implementation varies across the three
separately timed panels. Match the same policy, slot and chip. Take medians
of the 256 within-block ranges, 768 absolute pairwise differences, 256
position contrasts and 256 absolute within-panel projection differences.
For the time trend, take the median over panels, then policies, then each
eight consecutive slots. Panel shifts can include time, order and neighboring
calls. Use the within-panel comparisons for the decision.

The W&B artifact for each profile job contains one XPlane per labeled rank. Download a specific rank and open the parent of its `plugins` directory in XProf. Use `captures.csv` and `profiles.csv` for the matching seed, role and checksum. Do not combine traces from different policies for an operator comparison. A process-level allocator peak can include allocations from startup. The TPU monitor samples at about 0.5 s, much slower than one inference. Neither measurement supplies per-call memory usage.
