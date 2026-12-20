# Fewer physical patches and the effect of replaying NMS

[SoftWhere PR #53](https://github.com/engichang1467/softwhere/pull/53) · [Registered design](https://github.com/engichang1467/softwhere/pull/53#issuecomment-7886317220) · [13-page report](physical-budget-replay.pdf) · [W&B runs and XPlanes](verification.csv)

**Keep the current defaults. No smaller budget met the accuracy and speed requirements.** At K16, SoftWhere was 2.37–2.70% slower than K72 LookWhere with the same suppression distance and 11.19–11.64% slower than the cached K72 grid. Even K64 cost 3.44 and 3.20 percentage points of crowded recall relative to SoftWhere K72.

**Replaying later NMS decisions changed which replacement was preferable.** At K72 the two methods gave opposite, numerically confirmed preferences on 147/2,019 and 157/2,019 attempts. This passes the predeclared mechanism test. Both mean loss intervals for exchange minus replay include zero. The study tests frozen inference and counterfactual choices for TextAware experiments 1 and 3. It establishes neither a training gain nor a held-out advantage.

![Physical width and replay decisions](01-decision.png)

## How to read the results

These are frozen, training-split calibration measurements. The grid led dense mIoU at all five widths for both seeds. LookWhere D2 led crowded recall in all ten comparisons. A strong score on either metric alone conceals the trade-off.

| Physical patches | SW mIoU | LW mIoU | Grid mIoU | SW recall | LW recall | Grid recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 17.27 / 17.51 | 18.12 / 18.10 | 21.90 / 21.83 | 23.75 / 23.67 | 26.26 / 26.26 | 9.77 / 9.77 |
| 32 | 22.72 / 23.04 | 23.20 / 23.44 | 26.56 / 26.87 | 38.25 / 38.12 | 42.33 / 42.33 | 19.14 / 19.14 |
| 48 | 25.99 / 26.44 | 26.16 / 26.62 | 29.33 / 29.59 | 48.80 / 48.86 | 53.66 / 53.66 | 29.38 / 29.38 |
| 64 | 28.89 / 29.37 | 29.06 / 29.20 | 30.62 / 30.94 | 57.06 / 57.14 | 61.80 / 61.80 | 36.39 / 36.39 |
| 72 | 30.02 / 30.13 | 29.99 / 30.38 | 31.35 / 31.72 | 60.50 / 60.35 | 65.48 / 65.48 | 38.92 / 38.92 |

SW is SoftWhere and LW is matched LookWhere D2. Cells give seed 42 / 43 in %. Recall counts one or more hits on each of 8,489 small components across 810 crowded images. The two control layouts are identical across seeds. Their fitted readouts differ. Full-mask mIoU pools 150-class pixel counts before averaging over nonempty unions.

**Fresh K64 versus native K72.** Even this smallest cut lost 292 and 272 net hits. Crowded recall changed by −3.44 [−3.92, −2.98] and −3.20 [−3.69, −2.74] percentage points (pp) with paired 95% intervals. Dense mIoU changed by −1.14 and −0.75 pp.

**Why rerun NMS at K64?** The #51 shortcut drops the last two picks of each map after K72 selection. Their suppression history still influences later maps. Resetting NMS at K64 gained/lost 200/176 and 209/157 components versus this shortcut. The net recall changes were +0.28 [−0.17, 0.74] and +0.61 [0.16, 1.06] pp. The corresponding mIoU changes were −0.33 [−0.61, −0.05] and +0.09 [−0.30, 0.36] pp. Only the seed 43 recall interval and seed 42 mIoU interval exclude zero in this exploratory comparison.

**End-to-end timing.** The clock starts at decoded RGB on the host and ends with the synchronized full 518×518 prediction on the host. It covers preprocessing, copies and all model work. It excludes JPEG decode, logging, quality checks, warmup and profiling. The same 1,024 images appear in each session. Both rotations and both seeds must meet both registered speed criteria for each required comparison.

| Session | SoftWhere K16 | SoftWhere K72 | LW D2 K72 | Grid K72 | K16 wins vs LW | K16 wins vs grid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42A | 31.103 | 31.205 | 30.383 | 27.972 | 4/32 | 0/32 |
| 42B | 30.613 | 30.543 | 29.863 | 27.422 | 2/32 | 0/32 |
| 43B | 31.192 | 31.205 | 30.420 | 27.939 | 2/32 | 0/32 |
| 43A | 32.311 | 32.398 | 31.461 | 29.035 | 1/32 | 0/32 |

Pooled medians in milliseconds. Each paired win compares the medians of 32 requests per method in a block. The required ratio is ≤0.95, with ≥25 strict wins. The quality rules require a +0.50 percentage-point mIoU lead over both sets of controls for each seed and a lower bound of at least −0.50 points on crowded recall relative to native K72.

**Counterfactual decisions.** Force one seeded adjacent replacement. Direct exchange keeps the remaining slots. Replay recomputes the suffix. A positive native minus branch loss favors the replacement. A reversal means only one branch favors that replacement. The denominator includes every attempted image, including those without a legal alternative.

| Method | Seed | Attempts | Legal | Raw flips | Robust | FP64 confirmed | Confirmed % [95%] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SoftWhere K72 | 42 | 2019 | 1539 | 150 | 147 | 147 | 7.281 [6.176, 8.433] |
| SoftWhere K72 | 43 | 2019 | 1536 | 163 | 157 | 157 | 7.776 [6.644, 8.947] |
| LookWhere D2 K72 | 42 | 2019 | 1371 | 66 | 63 | 63 | 3.120 [2.377, 3.903] |
| LookWhere D2 K72 | 43 | 2019 | 1372 | 71 | 70 | 70 | 3.467 [2.677, 4.272] |

Robust cases require different downstream sets, opposite preferences and both changes larger than 0.0001 nats per valid pixel. Confirmation checks direction and margins in an FP64 readout using the same extracted features. The lower 95% endpoint must exceed 1% for both rates in each SoftWhere seed. K219 and the single-map control are diagnostic.

**Do not promote a smaller K or start a replay training run on this evidence.** The accuracy lead and faster inference required for the proposed claim are both missing. The next useful engineering check is an exact device-resident selector and D2 implementation with no host round trip for scores. Apply the same optimization to matched LookWhere, preserve the cached grid, and verify ordered sites, features and complete masks. At the measured K16 operating point a uniform time saving of roughly 4.53–4.73 ms would have been required against grid K72. That sensitivity calculation does not show how much time the score transfer and suppression actually cost. Recheck the 0.95 median ratio and 25/32 wins in every session against both matched-width and K72 controls before investing in a training comparison. Even a timing pass would leave the quality deficit to close. Reserve the official and independent splits for a candidate that passes development checks.

## Reproduce the public checks

Start in this directory. The checker needs Python 3.11 or later and NumPy. Figure regeneration also needs Matplotlib. Use the versions from the [locked environment](https://github.com/engichang1467/softwhere/blob/3a2e2a5e7288aac0e8d2dbd7bcfe37431566e9f6/uv.lock) for closest visual agreement. Choose a new output directory.

```bash
sha256sum --check SHA256SUMS
python -B check.py
python -B render.py ../pr53-figures
```

The public checker verifies file checksums, table relationships, decision thresholds, pooled latency ratios, paired block statistics and warm throughput. It reconstructs bootstrap intervals from the 2,048 block medians. A complete replay and the whole-scene bootstrap require the private input, model and receipt archives. The public reports never redistribute per-image labels, data or sample keys.

## Evidence map

- [Study](study.json), [calibration hashes](calibration.csv), [18 measured jobs](runs.csv) and [all runs](verification.csv). The last includes four smoke checks and two later, untimed batch-shape checks. W&B access may be required for the underlying artifacts.

- [Absolute quality](quality.csv), [paired differences](quality-contrasts.csv), [per-width decisions](gates.csv) and [required controls](controls.csv). Differences use percentage points. Each bootstrap resamples whole scenes and recomputes the pooled ratios. All intervals use 20,000 draws, PCG64 seed 42. Only the eight predeclared smaller-width crowded contrasts have additional 99.375% bounds.

- [Latency](latency.csv), [block medians](block-medians.csv) and [comparisons](timing-contrasts.csv). Block intervals describe median paired ratios and differences. Removing first-position pairs leaves 896 images per comparison. Rotations reuse images.

- [Counts](decisions.csv), [effects](effects.csv), [map owners](owners.csv) and [paired specificity](specificity.csv). CE is an equal-image average in nats per valid pixel. Positive exchange minus replay favors replay. A blank conditional estimate means no denominator. A blank pilot result means the method was outside the primary K72 test.

- [Four-chip bursts](burst.csv) and [individual windows](burst-windows.csv). B8 per chip describes a warmed throughput workload. Changes count image-level disagreements with B1, including a single changed pixel. Timings are wall times across concurrent chips.

- [Exploratory batch audit](batch-drift.csv) and [figure](13-batch-audit.png). Across 1,024 recipients per method and seed, both batch shapes had to reproduce their own archived predictions first. The p50, p95 and maximum count changed pixels across the entire mask. Valid-pixel metrics exclude voids. The image_valid and above columns summarize individual non-void image rates, with strict thresholds of 1%, 5% and 10%. Metric deltas are in percentage points, B8 minus B1. The all, same_sites and different_sites rows use ordered site IDs and omit empty subgroups. See [the public follow-up plan](https://github.com/engichang1467/softwhere/pull/53#issuecomment-7887941167). The check does not change the original eligibility tests. The two ordered-layout changes occurred on the same LookWhere D2 K72 recipient across both seeds.

- [Trace markers](captures.csv) and [XProf counters](profiles.csv). Each isolated five-step B1 capture has a dashboard and roofline named by seed and method. Host intervals may include synchronization and overlap device activity. They do not decompose the unprofiled median.

## Provenance

[Measured revision](https://github.com/engichang1467/softwhere/commit/5f6bf664b1cb793fb2bb2636f4570144301bf2ee) `5f6bf664b1cb793fb2bb2636f4570144301bf2ee`  
[Private replay guide](https://github.com/engichang1467/softwhere/blob/3a2e2a5e7288aac0e8d2dbd7bcfe37431566e9f6/docs/budget-replay-guide.md) at `3a2e2a5e7288aac0e8d2dbd7bcfe37431566e9f6`

The two supplemental runs used [the pixel-audit implementation](https://github.com/engichang1467/softwhere/commit/6b25fe4d1c7cdc289010025742520616c6e3db51). All runs used the same four-chip TPU v6e host. The 2,019 images are from a reused ADE20K training calibration set. This study trained no model, changed no product default and did not open official ADE20K validation or COCO-Stuff.
