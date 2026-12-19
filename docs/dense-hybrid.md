# Protected anchors and spatial completion at K = 72

## Question and decision

In [the preceding calibration study](https://github.com/engichang1467/softwhere/pull/44#issuecomment-7868501488),
moving sites improved pooled pixel mIoU but lowered small-component recall.
This follow-up to SoftWhere TextAware experiments 1 and 3 asks whether
preserving the highest-ranked sites and filling the largest gaps reduces
that cost. Its second question is whether a single deployed policy can
produce a complete segmentation mask faster.

This is an exploratory test on reused **ADE20K training** images. It uses
frozen ViT-B/14 checkpoints and probes. It cannot establish a paper result
on ViT-S, independent transfer or production speed. Leave the official
validation split, COCO-Stuff, training recipes and defaults unchanged.

## Locked panel

Reuse the [pinned readout archive](https://github.com/engichang1467/softwhere/blob/b5f448fb23d6c79b355f97e13e86db9a9d810ece/pr-44/readout/quality.json)
and both original PR 32 seeds, 42 and 43. Of 20,210 ADE training images,
15 were excluded upstream and 18,176 supplied each readout fit. Evaluate
all 2,019 remaining images in 2,010 scenes. No fitted parameter changes.
Use both balanced sparse (primary) and dense-trained (sensitivity) readouts
with the same 154/518 views, recipient prefix, frozen BF16 extractor, FP32
selector and probe, five-neighbor interpolation and 150 output classes.

For **each** of SoftWhere and matched LookWhere use the native layout, four
gap fills, eight gap fills, four random fills and eight random fills. Add
the 8 × 9 grid and random D2, giving 12 policies per seed. Retain the exact
native ordered indices, grid and random D2 controls from the archive.

* Start from stable greedy NMS, Chebyshev distance at least two, ties by
  lower flat index. SoftWhere has four consecutive groups of 18 in map
  order. Matched LookWhere has one group of 72.
* Replace the last one or two picks per SoftWhere map, or the last four
  or eight picks for LookWhere. Protect the other 68 or 64 slots exactly.
  Work in ascending vacant slot order and exclude all 72 original IDs.
* For each gap fill, choose the legal site with largest squared Euclidean
  distance to the nearest current site. Break ties by lower row-major ID.
  Recompute after every insertion. No image label or probe output enters
  the policy. Squared distance at least four enforces D2 on this lattice.
* Random fills scan a deterministic uniform permutation shared between
  methods and counts for the same seed and image. At each step take the
  first still legal site. Use the same anchors, exclusions and D2 check.
  Fail on any missing replacement, duplicated site or anchor violation.
  Even with 71 occupied sites and eight excluded vacancies, at most
  71 × 9 + 8 of 1,369 positions can be forbidden.

## Quality gate

Eight replacements are primary. Four replacements are a prespecified
sensitivity analysis and cannot rescue a failed primary. Measure pooled
pixel mIoU and component-weighted one-hit and two-hit recall. Use
four-connected nonvoid 3–25-cell components on the patch-mode mask in
images with at least three (eligible) or six (crowded) such components.
Keep every image in the scene resampling frame. Recompute class IoUs from
pooled counts and average over nonempty unions. Use 20,000 paired
whole-scene bootstrap draws, seed 42, common scene order across policies,
readouts and seeds. Show nominal 95% percentile intervals. Decisions
condition on these particular readouts and two seeds.

For each seed, require the balanced probe's lower endpoint for SoftWhere
with eight gap fills to exceed +0.50 mIoU points against native matched
LookWhere, the identically modified LookWhere and the uniform grid. Require
a positive lower endpoint against native SoftWhere, SoftWhere with eight
random fills and random D2. For eligible and crowded one-hit recall the
lower endpoint against native SoftWhere must be at least −0.50 points.
Report the coverage deficit to matched LookWhere. Show all controls even
if an early condition fails. These are conjunctive exploratory filters.
Use separate, prospectively powered data before any claim of superiority.

## Latency gate

Follow the [single-request boundary](dense-replay.md).
One active chip at a time, batch one, with 32 disjoint blocks of 32 scenes
from the calibration set selected by a fixed hash. Rotate the active rank
across blocks. Use identical recipients and chip assignments across arms.
Randomize policy order using balanced cyclic schedules and reverse paired
orders. Warm every policy on each chip before sampling. Keep all measured
requests and stalls. No logging, profiling, file decoding or metric
calculation inside timed requests.

Start with decoded host RGB. Include resize, crop, normalization, input
transfer, the live prefix, requested selector only, host ranking, completion,
site transfer, sparse extraction, projection, interpolation, pixel argmax
and return of a complete uint8 mask to host. Synchronize before and after.
Cache only model weights, fixed geometry and immutable grid constants.
Check ordered sites and mask agreement against the replay outside timing.
Report deviations and do not attribute a speed win to a non-equivalent path.

Report warm median, p90, p95, first calls and paired block ratios. For each
seed require a pooled median at least 5% faster and at least 25 strict
median block wins out of 32 against native matched LookWhere, LookWhere
with eight gap fills and optimized uniform grid. Ties fail. Report nominal
paired block intervals and chip effects. One host session cannot establish
independent sessions. Full advancement needs both the quality and speed
gates in both seeds, with no correctness failures.

## Execution discipline

Use the existing four-chip TPU, one study lock, Ray CPU ingestion, the
locked uv environments, private credentials and new output names. Run a
259-image preflight including a three-recipient tail. Exclude it from all
inference. Require successful rank exit, source and receipt checks, shutdown
and native parity. Capture XProf separately, three warmups and five active
steps. Record all runs, failures, alignment audits, checksums, telemetry,
statistical outputs and every final figure in the PR.
