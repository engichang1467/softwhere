# Can learning the consequences of suppression improve dense segmentation?

## Registration for the vision benchmark

This draft covers proposal experiments 1 and 3 in two stages. It starts from
`357831a5e3eec1125315b364bbb01663fc451f5d`. Keep the ImageNet work in
[#42](https://github.com/engichang1467/softwhere/pull/42) and the launch
metadata in [#43](https://github.com/engichang1467/softwhere/pull/43) independent.
The method claim requires better pixel segmentation **and** faster single-image
inference at one deployment setting. A favorable coverage proxy, an accuracy
result from a different budget or faster training cannot clear this test.

### Order and data firewall

1. Audit all ADEChallengeData2016 pairs, frozen checkpoints and result provenance.
   Exercise the code on training-only inputs. Local smoke output has no scientific
   standing. Preserve both the historical pipeline and its results.
2. Calibrate on scene-disjoint parts of training only. Exclude known validation
   overlap from development. Give all references equal tuning time. Freeze data,
   code, final checkpoint rule, precision, budgets, offsets, sampler streams,
   independent evaluation route and timing design **before opening Study A scores**.
   This document registers the hypotheses. A later signed-off record must supply
   the actual choices, hashes and feasibility evidence.
3. Run the controlled ADE replay (A), publish even if unfavorable, then run the
   matched full training study (B) after recovery, budget and execution checks.
   Open the sealed confirmation split once after freezing final models. Do not
   change the route, sample size or winner after observing results.
4. Keep separate A and B reports in this PR. Include exact commits, input and
   checkpoint hashes, commands, hardware, budget violations, failures, raw
   effects, uncertainty, all figures inline, W&B and separate XProf evidence.
   Keep per-image material and weights private.

### A. Do the old selectors choose better locations?

Audit 20,210 ADE training pairs and 2,000 official validation pairs. Report the
standard development split, a second result excluding all byte-identical
train/validation JPEGs (nine expected), and a near-duplicate sensitivity analysis.
Use 150 classes, raw 1–150 mapped to 0–149 and raw 0 ignored. Evaluate at the
fixed 518 × 518 output on the same deterministic crop for every method.
Resize masks with nearest-neighbor and logits with bilinear interpolation
before argmax. Sum intersections and unions by class over all images. Omit
classes with zero pooled union and report support. Retain historical sampled
patch kNN references separately.

Use the original ViT-B/14 LookWhere extractor, positions and recipient prefix
for **every** policy. Verify [six pinned files](dense-checkpoints.json)
before loading. Replay the [PR #32](https://github.com/engichang1467/softwhere/pull/32)
distance-two heads t242 and t243, original LookWhere, LookWhere with the
same D2 exclusion, grid, random, random D2, a 154-pixel local boundary proxy,
reassigned maps and forced-count [LookThere](lookthere-hr.md). The boundary
proxy measures local RGB variation, not model uncertainty. Deterministic parent
choices and top-K fine logits change LookThere's native policy.
Swap complete maps between distinct images within a split. Keep positions,
crop, prefix and extracted features tied to the recipient.

Train one shared affine 768 → 150 probe for each of seeds 42 and 43. Assign
exactly one policy to each training image by a balanced seeded permutation.
Use one pass, global batch 32, AdamW (learning rate 0.001, weight decay 0.01),
valid-pixel cross-entropy with a global denominator, FP32 inputs, selector
and readout, and BF16 extractor autocast on TPU. Mask distributed tail slots.
Freeze the probe for evaluation. Interpolate from the closest five valid
selected sites (all when fewer), using inverse distance with ties by flat
site ID. No prefixes or padding enter this interpolation. Check dense-trained
and separately trained probe sensitivity before attributing differences to
selection.

Primary descriptive effects are the matching seed's t242 or t243 minus
each of original LookWhere, D2 LookWhere and fixed-count LookThere at K=72.
Report nominal paired 95% intervals from 20,000 whole-image draws, seed 42.
Check K=16 and 128. Report every matched count at 16, 72, 128, 136 and 219.
Recompute the selection each time. At 219 four-map quotas are 55/55/55/54.
Audit relaxed picks separately. Never truncate a larger selection.
Report native allocation and a separate pooled-score spacing diagnostic.
Test crowded recall on 3–25-cell four-connected nonvoid components, at
least six per image, as a diagnostic only.

### B. Does assigning credit for subsequent decisions help?

Fit six policies for both seeds. Each fit uses DINOv2 ViT-B/14, a three-block
selector, 154/518 views, a linear dense head, batch 32, 24,000 dense updates
and 30,000 sparse updates. The unshared plan is **648,000 optimizer updates**.
Use fixed K=219 during sparse training, with native LookThere targeting a
similar mean. Report all five inference budgets on the same weights along
with native masks, three independent draws per image, keeping their counts
grouped. A held-out mean outside ±2% stays unmatched. Report any reconstructed
[LookThere schedule](https://arxiv.org/html/2609.04698v2) assumptions explicitly.

| Role | Policy |
| --- | --- |
| External | Original LookWhere, LookWhere trained with D2, native hierarchical LookThere |
| Internal | Existing SoftWhere D2 and legal single exchange |
| Candidate | SoftWhere D2 with greedy replay after a forced alternative |

Use common training-only control snapshots at sparse steps 0, 10k and 20k.
Every eighth step select a nonfallback decision per image by a seeded hash.
Test the best distinct eligible neighbor at Chebyshev distance one on the
owning map, breaking ties by lower ID. Preserve the prefix of earlier picks.
Compare a legal single exchange with recomputation of all later picks.
Use the same frozen targets, valid images and crops in both arms. Form a
detached preference from original minus alternative pixel CE. Gather the
alternative and original FP32 scores on the owning map. Use unit-weight
pairwise softplus loss normalized over globally valid probes. Exclude
ineligible, tied, void, spacing-violating or fallback pairs from both
auxiliary arms while retaining their supervised examples. Measure
preference reversals and whether later choices change. No intervention or
target enters inference.

### Which combination qualifies?

Choose one K across both seeds on training-only pilots. Use the slowest
reference median at the 219 anchor as a common latency ceiling. For each
LookWhere reference choose the highest mean mIoU meeting the ceiling in
both seeds, breaking ties by lower worst-seed latency then smaller K.
Keep native LookThere intact. Prefer a candidate faster and more than 0.50
percentage points ahead of all three on each seed. Rank by mean mIoU then
worst-seed latency then K. If no candidate qualifies, record the shortfall
and freeze the most accurate faster point or the fastest worst-seed point
if none is faster. Keep both internal controls at the candidate K.
Show the full matched-budget curves and flag any dominating simpler method.

For independent confirmation first require genuinely unused, disjoint scenes
with [verified ADE150 masks](https://github.com/CSAILVision/ADE20K).
The historical bank cannot become independent through a new split.
If this source fails eligibility **before scoring**, use
[COCO-Stuff 164K](https://github.com/nightrome/cocostuff) as an independent
transfer experiment. Audit train2017 and val2017 combined PNGs, aliases,
near duplicates, earlier supervised exposure and model ancestry. Freeze
every ADE policy. Fit a fresh 768 → 171 classifier per policy and seed on
eligible training scenes only. Report all 171 classes plus thing and stuff
summaries. COCO supports a transfer claim only. Document foundation model
exposure uncertainty. Require independently reviewed rights, exclusions,
support, minimum detectable effects and at least 80% estimated joint power.
If neither source qualifies, hold the claim. A failed result never triggers
a switch.

Use a family of 16 one-sided tests (0.05 / 16), ten for mIoU and six for
latency across the two seeds. Rebuild pooled counts in every one of 20,000
paired scene draws at seed 42. Require the 0.3125th percentile to exceed
+0.50 percentage points against each external reference and zero against
both internal controls. Show nominal intervals and check tail stability
with 100,000 draws if within 0.05 points of a bound. Require both draws
to pass in that case. Inference conditions on these fits.

Time one request at a time on one warm v6e chip. Include decoded host RGB
through both views, selection, transfers, packing, extraction, interpolation,
readout and complete host mask. Synchronize both ends. Use the exact scoring
checkpoint, precision, K and readout. Randomize arm order within 32 disjoint
paired blocks of 32 images, retaining stalls. Preselect 1,024 scenes by hash
and assess session independence before scoring. Require a lower pooled median
and at least 25 strict block wins against every external competitor in each
seed. Ties fail. If sessions drive variation, revise the unit and power
before opening confirmation. A shared multi-policy loop cannot time a
deployed model.

### Systems and capacity

Keep the native loader and TorchTPU launcher as references. Compare bounded
CPU-only Ray Core workers and Ray Data with identical examples, padding and
augmentation. Require parity, bounded memory, worker recovery and measured
benefit before adoption. Run one four-rank job under the physical study lock.
Capture XProf separately after scoring with three warmup and five active
steps. No capacity is reserved by this registration. Estimate all stages
including labels, scoring, transfer, restore and publication on measured
rates. Hold 20% of remaining time in reserve. The January 12 decision
requires complete evidence. Defer vLLM-TorchTPU to the TextAware pilot,
and TorchTitan, TPU Sync and veRL to measured scaling needs.

## Running the replay

The [training-only calibration](https://github.com/engichang1467/softwhere/pull/44#issuecomment-7864731494)
covers both seeds and all five budgets. See [readout throughput and
profiling](dense-throughput.md) for full-fit results and the separate bounded
Ray measurements. Official scoring requires its own registration.

Use a separate four-chip v6e host for the replay. The control machine only
needs cloud control and SSH/SCP. No target provisions capacity. Run the commands
below at the Git root **on the remote host**. Keep both frozen inputs and all
per-image material in the ignored, private `personal/` tree.

### Train-only calibration before scoring

The first calibration excludes nine exact and six visually reviewed near
matches between ADE training and validation. Fit on 18,176 training images
and evaluate on 2,019 training images from separate scene groups. The
scene manifest identifies 18,105 fit groups and 2,010 calibration groups.
The 2,000 validation images are never needed for this step. An exact
validation JPEG overlap places the corresponding training copy outside
both calibration partitions. The same rule applies to the six additional
perceptual matches. Perceptual hashing can miss altered crops.

* Use the [MIT challenge release](https://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip)
  under `personal/dense-data/ADEChallengeData2016`. The audit host needs the
  original paired `images/` and `annotations/` trees. Validate archive SHA-256
  `7ff1be44964418441f542a7cc1e1a650e7dc0fc275f5d23252bc9bbdbc977b29`.
* Stage `lookwhere_dinov2.pt`, `lookthere90.pt`, and `weights.pt` and
  `metrics.json` in each of `t242/` and `t243/` under `personal/dense-assets/`.
  Check [digests and sizes](dense-checkpoints.json) before loading. The
  distance-two heads are byte-identical to the archived task-gradient controls.
  Keep the original distance-study metadata.
* Create new private audit directories using `make dense-audit` and
  `make dense-overlap` on the audit host. Transfer the two audited directories
  plus the training tree and assets to the compute host. The loader checks
  manifest and group digests, byte identity of the selected samples and
  per-rank configuration. A training-only host can omit both validation trees.

```bash
# Remote CPU environment, separate from the TorchTPU environment.
export UV_PROJECT_ENVIRONMENT="$PWD/personal/cpu"
uv sync --frozen --extra cpu --extra ray
SOFTWHERE_BACKEND=cpu WANDB_MODE=disabled OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --no-sync pytest -q
make dense-smoke
make dense-input-check
unset UV_PROJECT_ENVIRONMENT

# Dedicated TPU environment. Check that the host is idle first.
uv sync --frozen --extra tpu --extra ray
SOFTWHERE_BACKEND=tpu flock -n personal/tpu-study.lock ./tpu/run_tpu_dist.sh tpu/verify_tpu.py
WANDB_GROUP=ade-check-42 DENSE_SEED=42 DENSE_LIMIT_FIT=64 DENSE_LIMIT_EVAL=256 \
  ./tpu/run_dense_replay.sh pilot --budgets 72 --common --profile
for seed in 42 43; do
  WANDB_GROUP=ade-calibration-$seed DENSE_SEED=$seed make dense-pilot || break
done
```

Each invocation needs a fresh group and clean checkout. The first short
engineering check tests two training updates, a 256-image replay and a
separate 3+5-step XProf capture. Never use those two updates to select a
method. The full calibration uses 568 updates per seed. Calibration labels
train no selector. The pilot checks the replay implementation and feasibility.
It cannot select a final Study B intervention operating point before those
trained arms exist.

The locked CPU loader is the timing reference. `--extra ray` installs Ray
Core and Ray Data for a separate parity check covering an uneven tail.
The parity check compares local rank fingerprints with native PyTorch.
It does not establish a performance benefit, cross-host correctness or
worker recovery. Keep the production loader unchanged until these are tested.

### Logging and recovery

Provide `WANDB_API_KEY`, `WANDB_PROJECT` and `WANDB_ENTITY` via a private
mode-0600 `.env`. The repository loader reads these on the host. Keep the
file on ephemeral storage. Do not add keys to commands, run configurations
or reports. Rank zero owns W&B. XProf records TPU traces on each rank in a
separate pass after the scoring timer stops. Check all four trace files,
the W&B history, the artifact contents and the process exit before citing a
run. Do not compare the elapsed time of a shared replay against deployment
latency. Record unit and eligible image population for every timing claim.

`personal/<group>/<mode>-<seed>/` holds the run configuration, readout
and optimizer checkpoint, rank shards with digests, aggregate per-budget
reports and completion marker. The study wrapper refuses to overwrite a
group. For recovery, retain the interrupted directory and inspect the
recorded `.command`. After rechecking the lock, data, commit and identity,
use the original launcher under `flock` with `--resume` and the same paths.
The probe restarts from its committed batch cursor. Scoring can replay. A
resumed session requires recording its separate W&B identity.

### Verifying a restart

A completed fit interrupted during scoring and an interrupted fit need
different recovery procedures. Preserve the original directory, W&B history
and launch receipts in both cases. Check the snapshot using an independently
recorded SHA-256 before loading any weights. Keep new outputs in a fresh
group and verify all four ranks. The launcher checks Ray shutdown as well
as worker completion.

**Completed fit.** For an interrupted seed-42 pilot, score the private copy
without taking an optimizer step. Keep the same setup and pass the source
directory containing `run.json` and `readout.pt`. Restore the original fit receipts,
reports and rank shards as well when checking historical parity. The first
run completed 568 updates and 76 cells across K = 16, 72, 128 and 136.
The new K = 219 report has no complete historical reference.

```bash
export WANDB_GROUP="ade-recovered-$(date -u +%Y%m%dT%H%M%SZ)"
DENSE_SEED=42 DENSE_LOADER=ray-core DENSE_WORKERS=2 DENSE_CHUNK=1 \
  ./tpu/run_dense_replay.sh pilot --budgets 16 72 128 136 219 --common \
    --score-chunk 8 --metric-workers 4 --policy-batch 1 --profile \
    --score-from "${ORIGINAL:?source run directory}" --score-sha256 "${STAMP:?trusted hash}"

UV_PROJECT_ENVIRONMENT="$PWD/personal/cpu" SOFTWHERE_BACKEND=cpu \
  uv run --no-sync python -m lookwhere.dense_verify \
    "$ORIGINAL" "personal/$WANDB_GROUP/pilot-42" --checkpoint-sha256 "$STAMP"
```

**Interrupted fit.** Resume a protected copy at its scheduled cursor under
the same commit, configuration, data order and study lock. In the update-500
test all ranks started at 500 and performed the remaining 68 updates. The
[supervised restart](https://github.com/engichang1467/softwhere/blob/501d2b84d8564651d671eab91f8de406e4de2999/pr-44/calibration/restart.md)
records the preflight digest and both AdamW counters. To check the result,
point the verifier at the uninterrupted and restarted pilots, naming the
original intermediate snapshot separately.

```bash
UV_PROJECT_ENVIRONMENT="$PWD/personal/cpu" SOFTWHERE_BACKEND=cpu \
  uv run --no-sync python -m lookwhere.dense_verify \
    "${REFERENCE:?uninterrupted pilot}" "${RESTARTED:?resumed pilot}" \
    --restart-step 500 --restart-snapshot "${SNAPSHOT:?pinned step-500 readout.pt}" \
    --checkpoint-sha256 "${MID_HASH:?trusted step-500 hash}"
```

Require identical final readout and optimizer tensors, ordered selections,
mask digests, class counts, coverage and paired analyses for all 89 cells.
Verify steps 501–568 of the W&B loss and gradient-norm traces separately.
A comparison needs distinct run identities and matching completion receipts.
This test covers same-host recovery from a snapshot. Recovery after a
multi-host failure remains untested.

### Official development-split scoring

Refit on all 20,195 eligible training images. Retain all 2,000 official
validation images in the descriptive result and report the 1,991 and 1,985
image sensitivity subsets separately. Donors stay in their sensitivity
strata. Validate 37 methods at 72 sites (13 base policies and two additional
12-policy scoring conventions) and 13 at each other count. Report donor-cycle
clustered intervals for the own-map by spacing interaction.

`make dense-replay` requires `DENSE_REGISTRATION` and `DENSE_SHA256` in
addition to the seed and fresh group. The registered digest binds the
reviewed commit, cohort, exact intervention operating point, offsets, timing,
confirmation eligibility and final-checkpoint rule. The private sibling
files are `pilot.json`, `scene_manifest.json`, `eligibility.json`,
`timing.json`, `offsets.json` and `checkpoint_rule.json`.
See [the validation code](../lookwhere/dense_protocol.py). A digest verifies
provenance. Independent review must assess the evidence. No operating point
may be invented to open this gate.

### Verify confirmation before reporting a result

Use [`decide_registered_confirmation`](../lookwhere/dense_decision.py) with the
published registration digest, the independently frozen inference identities
and the private confirmation manifest. The eligibility reviewer records the
SHA-256 of the exact manifest bytes in `eligibility.json` before scoring.
Keep the manifest private. It specifies the registered `route` and two panels.

| Panel | Required ordered fields |
|---|---|
| `accuracy` | `ids` and `scene_ids`, each of length N for all eligible images |
| `latency` | `ids` and `scene_ids`, each 32 × 32, in prespecified block and request order |

A different route, missing image, reordered timing panel or altered digest
invalidates the comparison even if all arms share the error. The output
records the registration and manifest digests without exposing private IDs.
The lower-level `decide_confirmation` computes statistics only. Its
`arithmetic_only` result cannot certify panel membership. Verify image bytes,
rights, split independence, checkpoint provenance and actual timing conditions
separately. A local `confirmed.sha256` marks execution. Check W&B and XProf
publication by reading back the remote records and artifacts.
