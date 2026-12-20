# Does limiting border admissions recover small-object coverage at K = 72?

## Hypothesis and evidence

In [PR 46](https://github.com/engichang1467/softwhere/pull/46#issuecomment-7872242819),
unrestricted gap-8 improved pooled mask mIoU but lowered crowded one-hit recall.
The eight replacements moved towards the outermost ring. Test whether capping
admissions recovers recall while retaining the segmentation gain. This
preregisters a frozen development experiment for TextAware experiments 1 and 3.

* [Eldar et al.](https://mic.net.technion.ac.il/files/2022/02/Eldar-LPZ-FPS.pdf)
  study farthest-point sampling on bounded images. A large geometric hole
  need not coincide with a small object. Excluding the next farthest point
  can also change every later choice.
* [LookWhere](https://proceedings.neurips.cc/paper_files/paper/2025/file/7dd74dcef03c8f88a58d18a9d49d7a10-Paper-Conference.pdf)
  reconstructs a dense grid from sparse features. Report distances to the
  first and fifth samples alongside coverage. Our frozen probes are a separate
  protocol from supervised fine-tuning and patch-token kNN.
* [Darcet et al., Appendix A](https://arxiv.org/pdf/2309.16588#page=12)
  observed high-norm outliers closer to image edges in their model.
  [Yang et al.](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/11504.pdf) document position-dependent
  artifacts. Neither establishes that our outer patches are uninformative.
  The intervention acts on the transformed crop. It cannot identify a
  positional-embedding mechanism or the value of original image borders.

## Frozen design

Reuse the [PR 45](dense-hybrid.md) ADE20K train partition with 15 exclusions,
18,176 probe-fit images and 2,019 calibration images across 2,010 scenes.
Freeze the original ViT-B/14, PR 32 heads for seeds 42 and 43, 154 and 518
views, D2, FP32 selection and readout, BF16 extraction, five-neighbor
interpolation and both PR 44 readouts. No fitting, official validation or
COCO-Stuff access. Use balanced sparse at B8 per chip as primary, dense-trained
and genuine single-image B1 as sensitivities.

Evaluate native, gap-8 and capped gap-8 separately for SoftWhere and matched
LookWhere. Include optimized 8 × 9 grid and random D2. Keep all 72 slots.
Protect the first 16 per map for the four SoftWhere maps or first 64 for
LookWhere. Fill the remaining eight in slot order, excluding every original
ID. Maximize squared Euclidean distance to the nearest occupied site with
row-major ties and Chebyshev distance at least two. On the 37 × 37 crop,
ring depth is min(row, column, 36 − row, 36 − column). The cap permits at
most as many ring-zero insertions as ring-zero removals **per image and
selector**, counting corners once. Do not force that allowance or relax D2.
At most 71 × 9 + 8 sites are forbidden besides the border, leaving at least
578 legal interior destinations at any step.

Authenticate every shared control against PR 45 at its own physical shape.
Independently check all greedy choices and the 64 protected slots. Require
exact agreement where unrestricted completion obeys the cap. Report binding
rates, site changes, ring depth and cumulative occupancy at depths 0–2,
corner use, distance changes and small-component hits gained and lost.
Conditional summaries are descriptive. Keep nonbinding images in all primary
contrasts. A concentration in ring one would qualify any redistribution claim.

## Decision rules before scoring

Recompute pooled nonvoid 150-class pixel mIoU (nonempty unions) and
component-weighted one-hit and two-hit recall. Use four-connected 3–25-cell
components on the patch-mode mask, at least three per eligible image and at
least six per crowded image. Use 20,000 shared paired whole-scene bootstrap
draws with RNG seed 42, including scenes without components. Give nominal
95% percentile intervals separately per seed. Report capped minus unrestricted
for each selector and the difference of those gains, SoftWhere minus matched.

For **both seeds** require these lower endpoints for capped SoftWhere at B8
with the balanced probe, in percentage points.

* mIoU greater than zero versus native SoftWhere and random D2, and at least
  −0.50 versus unrestricted SoftWhere.
* One-hit recall at least −0.50 versus native SoftWhere and greater than zero
  versus unrestricted SoftWhere in **both** eligible and crowded populations.
* For external accuracy superiority require mIoU greater than +0.50 versus
  each matched LookWhere variant and grid. Report coverage gaps as well.

All gates are conjunctive. Sensitivities cannot rescue failures. Two fixed
heads on reused scenes are exploratory. A positive result would still need
independent confirmation.

## Live inference and validation

Use the [PR 46 verification protocol](dense-ownership.md) and
[PR 45 timing boundary](dense-hybrid.md). Run two fresh sessions per seed,
A then B for 42 and B then A for 43. B rotates each block to the next
verified physical chip. Use the same 32 × 32 unique scenes per session,
one active chip per block and 28 warmups per policy and chip. Use an
eight-arm Williams order with paired reversals and exact position and
directed transition balance. Retain every stall. This is synchronized
single-request latency, distinct from offline throughput as discussed in
[MLPerf Inference](https://arxiv.org/html/1911.02549v2). It is a custom test.

Time decoded RGB through synchronized return of a full host mask including
live selection and completion. Verify all ordered sites, full mask digests
including void locations and per-image counts against a separate B1 replay
and across sessions. Preserve the failed B1/B8 exactness result and report
shape differences. Report median, p90, p95, paired block ratios and strict
wins. Require capped SoftWhere median at most 0.95 times each matched variant
and grid and at least 25 of 32 strict block wins against each in every
seed and session. Require accuracy, coverage, speed and exactness together.

Serialize jobs on one four-chip TPU. Use Ray for replay ingestion. Exclude
259-row preflights from estimates. Check rank tails, exits, receipts and
run provenance. Collect separate three-warmup, five-active B1 XProf traces
for both selectors with and without the cap. Keep W&B records, publish all
final plots and aggregate evidence, and keep private row-level records off
the public branch.

## Reproduction on the prepared host

Use the tested commit and locked TPU environment plus the separate CPU Ray
environment. Keep the PR 44 readout and PR 45 hybrid archives under their
original names. The launcher requires an unused W&B group, the private
dataset manifests, a working four-chip host and credentials from the ignored
`.env`. Use a fresh prefix for each replication and never reuse a partial run.
An independent single-image replay must finish before either timing session.
The archived configuration, receipt, profile labels and shard hashes are
revalidated. Failed sessions are discarded whole and kept in the ledger.

```bash
set -euo pipefail
export SOFTWHERE_BACKEND=tpu DENSE_LOADER=ray-cached DENSE_WORKERS=2 DENSE_CHUNK=1
export WANDB_MODE=online
prefix=pr47-k72
rev=$(git rev-parse HEAD)
border_run() {
  local tag=$1 role=$2 seed=$3
  shift 3
  WANDB_GROUP="$prefix-$tag" DENSE_BORDER_ROLE="$role" DENSE_SEED="$seed" \
    ./tpu/run_dense_replay.sh border "$@"
}
border_run ps score 42 --preflight
border_run pb single 42 --preflight
export DENSE_SINGLE_SOURCE="$prefix-pb"
border_run pv same 42 --preflight
border_run pt rotate 42 --preflight
for seed in 42 43; do
  border_run s$seed score "$seed"
  border_run b$seed single "$seed"
done
export DENSE_SINGLE_SOURCE="$prefix-b42"
border_run a42 same 42
border_run r42 rotate 42
export DENSE_SINGLE_SOURCE="$prefix-b43"
border_run r43 rotate 43
border_run a43 same 43

inputs=()
for seed in 42 43; do
  for pair in s:score b:single a:same r:rotate; do
    inputs+=("--${pair#*:}$seed" "personal/$prefix-${pair%:*}$seed/border-$seed")
  done
done
UV_PROJECT_ENVIRONMENT="$PWD/personal/cpu" SOFTWHERE_BACKEND=cpu \
  uv run --no-sync python -m lookwhere.dense_border_stats --commit "$rev" \
  "${inputs[@]}" --output "personal/$prefix-quality.json"
```

The results file contains aggregate contrasts, intervals, ring histograms,
paired timing comparisons, profile hashes and separate decisions by seed.
Protect the raw site, mask and recipient files. The external four-device
monitor samples are observational and are separate from the timed method
comparisons.

### Post-measurement chronology check

A postprocessing change checks the registered 42 A → 42 B → 43 B → 43 A
sequence before emitting a decision. It reopens the first and last blocks
of each timing session and checks their digests against the scored blocks.
Within-session order is already checked on all blocks. The monotonic times
require a common host boot and clock domain. This checks the measured
windows only. The single-workload lock and launcher logs cover other phases.

For the original measurements pass
`--commit c337986e6571f2624148ec53d4bdaf72ad0fcc43` to the analysis.
For a fresh replay use the exact commit that launched all eight full jobs.
The check does not change the masks, timing samples or decision criteria.
