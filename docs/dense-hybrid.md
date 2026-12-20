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

## Reproduction on the existing four-chip host

The [frozen schedule](https://github.com/engichang1467/softwhere/pull/45#issuecomment-7868964749)
includes the hashes and warmups. Have the original authorized ADE inputs,
overlap inventory, PR 32 weights, PR 44 shared and dense archives, readout
manifest and both disruption result directories under `personal/`. Use the
unchanged uv TPU and separate CPU + Ray environments described in
[dense-replay.md](dense-replay.md). Configure W&B through the ignored
`.env`. Start from a clean checkout with a private scratch directory
and a running four-chip monitor. Set `SOFTWHERE_SCRATCH` to an existing
scratch parent. The script never provisions or downloads anything.

```bash
export DENSE_LOADER=ray-cached DENSE_CHUNK=1 DENSE_WORKERS=2
export SOFTWHERE_BACKEND=tpu WANDB_MODE=online
unset DENSE_LATENCY_SOURCE
trial=pr45-k72
DENSE_SEED=42 WANDB_GROUP=$trial-pre ./tpu/run_dense_replay.sh hybrid --preflight
DENSE_SEED=42 WANDB_GROUP=$trial-pt DENSE_LATENCY_SOURCE=$trial-pre \
  ./tpu/run_dense_replay.sh hybrid --preflight
```

Inspect the preflight receipts, native parity, schedule, empty-rank tail,
timing diagnostics and four XPlane files per run. The full jobs use the
following order after that inspection. Run one launcher at a time and
stop on errors. Verify the W&B and profiler records separately.

```bash
set -e
for seed in 42 43; do
  DENSE_SEED=$seed WANDB_GROUP=$trial-s$seed ./tpu/run_dense_replay.sh hybrid
done
for seed in 42 43; do
  DENSE_SEED=$seed WANDB_GROUP=$trial-t$seed DENSE_LATENCY_SOURCE=$trial-s$seed \
    ./tpu/run_dense_replay.sh hybrid
done
UV_PROJECT_ENVIRONMENT="$PWD/personal/cpu" SOFTWHERE_BACKEND=cpu \
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 TPU_VISIBLE_CHIPS="" uv run --no-sync \
  python -m lookwhere.dense_hybrid_stats --commit "$(git rev-parse HEAD)" \
  --score42 personal/$trial-s42/hybrid-42 --score43 personal/$trial-s43/hybrid-43 \
  --time42 personal/$trial-t42/hybrid-42 --time43 personal/$trial-t43/hybrid-43 \
  --output personal/$trial-results.json
```

Output names are immutable. A failed job needs a fresh group. The timing
job can reuse a completed scoring job at the same commit with matching
seed, plan, input hashes, probes and score shards. An interrupted timed
session is ineligible. Restart the full session without selecting blocks.
The block plan never enters W&B. Keep all recipient-level data private.

The scoring profile assigns SoftWhere gap-4, matched gap-4, matched native
and random D2 to ranks 0 through 3. The timing profile assigns SoftWhere
gap-8, matched gap-8, native SoftWhere and grid. These probes run concurrently
**after** each job. Use the actual synchronized request times for latency.
Compare the two balanced-readout paths by ordered IDs, exact host-mask
SHA-256 and per-image class counts. A mismatch fails the joint gate. Keep
both outcomes, including request-level mIoU on the timed population.

## Separate diagnostic of numerical agreement

The [preflight finding](https://github.com/engichang1467/softwhere/pull/45#issuecomment-7869165205)
motivated a post hoc comparison of eight images per chip against one.
A discrepancy disqualifies the registered performance claim even when the
diagnostic explains its origin. Keep the original jobs on the [measured
revision](https://github.com/engichang1467/softwhere/commit/e4300714b20c410dcac0c39457024fefe69d9385).
Use this revision for postprocessing and the following additional check.
The `screen` field is the sole registered speed flag. The generic helper's
weaker `passed` flag has been removed from this analysis.

Use all real rows from both seeds and the identical scoring batches, including
the original static tail. Evaluate the balanced probe at both shapes. Rerun
the one-image reference using all selector heads and uncached interpolation.
Authenticate the new eight-image results against the scoring run and the new
single-image results against every timed request. Retain both mask changes
and nonvoid pixel changes. A mask can differ in a single pixel.

For the first real row of every nonempty local batch, examine four policies
(SoftWhere gap-8, matched gap-8, native matched and grid). Start with the
scoring path and change one stage per step.

1. Slice the original features and run the readout alone at batch one.
2. Re-extract the same sites at batch one with the original prefix.
3. Recompute the prefix at batch one, still holding the original sites fixed.
4. Apply the new sites if the single-image selector picked different ones.

Measure nonvoid pixel changes between successive masks. These changes can
overlap or cancel. They do not add up to a causal attribution. Compare the
final masks directly to measure total disagreement. The focal subset
localizes numerical sensitivity and is separate from the full quality panel.

Set the scoring and timing groups to the successful runs, including any
retry suffixes. Use a fresh group for every diagnostic.

```bash
export DENSE_LOADER=ray-cached DENSE_CHUNK=1 DENSE_WORKERS=2
export SOFTWHERE_BACKEND=tpu WANDB_MODE=online
DENSE_SEED=42 WANDB_GROUP=pr45-k72-d42 DENSE_LATENCY_SOURCE=pr45-k72-s42b \
  DENSE_SHAPE_SOURCE=pr45-k72-t42 ./tpu/run_dense_replay.sh hybrid
DENSE_SEED=43 WANDB_GROUP=pr45-k72-d43 DENSE_LATENCY_SOURCE=pr45-k72-s43 \
  DENSE_SHAPE_SOURCE=pr45-k72-t43 ./tpu/run_dense_replay.sh hybrid
```

The four follow-up traces use grid with extraction/readout batch sizes of
8/8, 8/1 and 1/1, followed by SoftWhere gap-8 at 1/1. They include the full
score panel, use replicated inputs for the larger shapes and run concurrently
on different chips. They cannot establish a speedup. The original latency
jobs remain the only source of latency estimates.
