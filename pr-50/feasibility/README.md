# SoftWhere · K72 feasibility and batch-one inference

[Read the 16-page report](softwhere-pr50.pdf) · [PR #50 and links to the complete W&B bundle](https://github.com/engichang1467/softwhere/pull/50) · [Registered design](https://github.com/engichang1467/softwhere/blob/4d54202ba3c6e160fd0283cb0f32b0e60d6b5215/docs/dense-feasibility.md) · [Private replay instructions](https://github.com/engichang1467/softwhere/blob/b9bfe93971826426e187b556f96a2d96efac164a/docs/dense-feasibility-replay.md) · [Prior results](https://github.com/engichang1467/softwhere/pull/49#issuecomment-7876779489)

**Retain the current defaults.** Geometry still permits high coverage, but the observed score rule restores only 26 of 316 and 19 of 324 lost hits. Live SoftWhere takes 13.8–14.5% longer than uniform grid. Even receiving both sites and geometry for free leaves a further 1.36–1.54 ms to save to meet the speed criteria on this implementation. A lower-budget pilot requires a separate protocol.

## What is measured

Two frozen DINOv2 ViT-B/14 heads, 154 × 154 selector input and 518 × 518 extractor input, four maps with 18 sites each. The comparison retains 16 sites per map. All eight replacements exclude the original 72 IDs, preserve at least two cells of Chebyshev separation and respect the number of removed border sites. The matched LookWhere + NMS control preserves its first 64 positions. Existing upstream weights remain unchanged.

The calibration split consists of 2,019 ADE20K train images from 2,010 scenes. Four-connected patch-mode components of area 3–25 cells count once if touched. The primary crowded group requires at least six components on an image. It has 8,489 components on 810 images. The broader group of 10,615 components on 1,356 images includes those images. The label-assisted upper bounds were never substituted into the model. No official validation set or COCO-Stuff example is used.

The batch-one comparison measures decoded RGB through return of the final CPU mask. It includes preparation and upload. It excludes storage, decode, compilation, cache construction, scoring and trace collection. Only one chip owns each timing block. The profiles were taken separately, concurrently across chips. Device firmware reports TPU v6 Lite. The host uses four TPU v6e chips, FP32 selector and shared readout, BF16 extractor and five-neighbor interpolation. Each head uses its corresponding frozen probe. The oracle layouts never enter this comparison.

## Verify the public evidence

Use an extracted copy of this directory on an analysis host. Python 3.12 and the locked NumPy version suffice for the arithmetic checks. Run from the release directory with Python assertions enabled.

```bash
sha256sum --check SHA256SUMS
uv run --no-project --with numpy==2.5.5 python -B check.py
uv run --no-project --with numpy==2.5.5 python -B order.py
```

The first Python check verifies the release inventory, both coverage objectives and their interval endpoints, timing order, 32-block resampling, ordinary and fenced counts, per-session thresholds, telemetry chronology and paired changes. The second rechecks the exploratory order sensitivity. Regenerate the report on a separate copy with `render.py`, NumPy, Matplotlib, PyMuPDF and ReportLab. Generated PDFs can have different timestamps.

| File | Contents |
|---|---|
| [Seed 42](coverage-42.json), [seed 43](coverage-43.json), [decision](decision.json) | Actual and optimal hits after every prefix, both selectors and populations, two objectives, source and witness digests. |
| [Independent witness audit](witness-audit.json), [private recount code](coverage_audit.py) | Counts of per-image deficits, lower bounds on new hits and 290,736 witness checks including repeated prefixes and controls. Code requires private inputs and runs from the project root. |
| [20,000 pooled bootstrap draws](pooled-draws.csv.gz) | Crowded denominator and numerator changes from native for SoftWhere in both seeds. Each row is a whole resample. Multiply a numerator by 100 and divide by that row's denominator for percentage points. |
| [Ordinary](ordinary.csv), [fenced](fenced.csv), [session report](timing.json) | 16,384 integer timings and policy positions, 1,024 additional synchronized diagnostics and four paired sessions. |
| [Order sensitivity](order.json), [recompute](order.py) | First-position repeat versus switch conditioned on row parity, relative times by offset and a descriptive omission of the first row per block. |
| [W&B readbacks](measurements.json), [20 profiles](profiles.csv), [telemetry](telemetry.json) | Per-run receipt, trace digest, W&B URLs and rank metrics. Observer rows use elapsed seconds, ordinary block or −1, rank bit mask and arrays for four display rows. |
| [Environment](versions.json), [earlier audit](latency.json) | Locked runtime versions and verified PR #49 timing, profile and host evidence. |
| [Public checks](check.py), [report source](render.py), [SHA-256](SHA256SUMS) | Reproducible analysis and publication checks. |

## Interpretation

- Coverage intervals use scene-level paired resampling with PCG64 seed 42, including empty scenes. Each vector contains the change, 95% lower and upper limits and 97.5% lower and upper limits. Each of the two nominal lower bounds on the unrestricted ceiling must be at least −0.50 pp. The [native-only objective](https://github.com/engichang1467/softwhere/pull/50#issuecomment-7877771360) was added after inspecting the first counts and has no effect on the primary decision.
- Coverage uses PR #49's full physical B8 data. Timing verifies output equality against its independent B1 references. The B1 subset mIoU is descriptive. The timing subset cannot establish generalization.
- The 1,024 timing scenes and 28 separate warmup scenes are reused. Block and row numbers are zero-based. For sessions B, A's block index is `(block - 1) % 32`. There are 32 distinct recipient blocks. Each session must pass separately. A and B rotate physical chips and shift chronology together. No comparison treats 128 block executions as independent.
- Predeclared speed requires a ratio of pooled medians no larger than 0.95 and at least 25 of 32 strict block wins. The 95% intervals use 20,000 paired block resamples and describe the median of block ratios or differences. The order checks and implementation-level decomposition are descriptive. Latencies rounded for the report can conceal small differences.
- The two supplied-input paths still compute image features. Supplying the interpolation plan also removes masking and dispatch. A grid uses one plan repeatedly, while cached SoftWhere keeps 284 per chip. The paired differences represent complete code paths and cannot isolate a single operation.
- Only the private checks can authenticate scene membership, duplicate handling, original patches, pixel masks, optimal solutions and machine identity. No RGB data, prediction masks, private layouts, labels or dataset row identifiers are distributed. The integer scene draws are pooled summaries. The public verifier checks arithmetic against those totals.
- Host displays sample at approximately 0.52 seconds. Display position is not verified rank identity. Each XProf record covers five active labels following three warmups. Peak memory occupancy, memory bandwidth and estimated roofline efficiency measure separate quantities. Individual W&B profile artifacts contain rank zero. The consolidated XProf artifact linked on the PR includes all four ranks in each session.

## Original runs

| Group suffix | W&B run | Rank-zero profile | Receipt SHA-256 prefix |
|---|---|---|---|
| pre | [5boy7e7k](https://forge.coreweave.com/wandb/cataluna84/softwhere/runs/5boy7e7k) | [XProf](https://forge.coreweave.com/wandb/cataluna84/softwhere/artifacts/xprof-profile/xprof-5boy7e7k/v0) | `6df3135eb31e94b` |
| a42 | [mcdlj2ry](https://forge.coreweave.com/wandb/cataluna84/softwhere/runs/mcdlj2ry) | [XProf](https://forge.coreweave.com/wandb/cataluna84/softwhere/artifacts/xprof-profile/xprof-mcdlj2ry/v0) | `20461f0bdfaeac6` |
| b42 | [ezrxp68u](https://forge.coreweave.com/wandb/cataluna84/softwhere/runs/ezrxp68u) | [XProf](https://forge.coreweave.com/wandb/cataluna84/softwhere/artifacts/xprof-profile/xprof-ezrxp68u/v0) | `89d4d945ba1dc92` |
| b43 | [s6l8xs9o](https://forge.coreweave.com/wandb/cataluna84/softwhere/runs/s6l8xs9o) | [XProf](https://forge.coreweave.com/wandb/cataluna84/softwhere/artifacts/xprof-profile/xprof-s6l8xs9o/v0) | `58a2f21a91fc1c4` |
| a43 | [3xqnsq3r](https://forge.coreweave.com/wandb/cataluna84/softwhere/runs/3xqnsq3r) | [XProf](https://forge.coreweave.com/wandb/cataluna84/softwhere/artifacts/xprof-profile/xprof-3xqnsq3r/v0) | `f9550316df726ae` |

Full configurations and SHA-256 digests are in [measurements.json](measurements.json). The preliminary run is excluded from speed and coverage. Read access to W&B may require membership in the project. The public release independently contains the summaries and all figures.

Measured commit `2ce84bb82b82488c443e1dd128ebc68fb0f3d97a` · Reporting revision `b9bfe93971826426e187b556f96a2d96efac164a` · Locked environment SHA-256 `a4057452922caddb91577bad248a0a334e6cbc6ed9942005c1001df35498b7af`.

Use the actual commands in the replay instructions for the measured revision. Its generated W&B command text could omit module or role flags. Each saved configuration and launcher receipt contains the executed role. The reporting revision fixes future launch metadata and isolates the trial identity from credential-file settings.
