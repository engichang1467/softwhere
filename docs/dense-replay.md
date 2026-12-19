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

Use 20,210 ADE training pairs and 2,000 official validation pairs. Report the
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
