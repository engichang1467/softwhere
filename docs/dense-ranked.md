# Do selector scores help fill eight spatial gaps?

This is a frozen development experiment for SoftWhere TextAware experiments 1 and 3.
It extends the [border study](https://github.com/engichang1467/softwhere/pull/47#issuecomment-7873730700)
at revision `e0ca69ac79a90c6fe0ade12669c796c2d14b451b`. No training, parameter search or changes to production selection.

## Evidence and hypothesis

In the previous two heads, unrestricted geometry missed 308 / 315 crowded
components that native SoftWhere hit. The border cap restored none.
At the eighth decision 281 / 295 of those missed components still had a
legal destination individually. The ranking hypothesis predicts that the
selector values assigned to those destinations can recover coverage
without giving up pixel quality. Subsequent choices interact, so these
counts are not a joint recovery target.

An Exa deep research pass and primary-source checks preceded registration.

- [LookWhere, sections 2 and 3.4](https://proceedings.neurips.cc/paper_files/paper/2025/file/7dd74dcef03c8f88a58d18a9d49d7a10-Paper-Conference.pdf)
  motivate retaining the selector prefix and benchmarking the original scoring
  model. Downstream results depend on training and task.
- [Beyond Attentive Tokens, sections 4.2–4.4](https://openaccess.thecvf.com/content/CVPR2023/papers/Long_Beyond_Attentive_Tokens_Incorporating_Token_Importance_and_Diversity_for_Efficient_CVPR_2023_paper.pdf)
  studies importance, token merging and feature diversity. Here diversity
  is measured in grid coordinates and all output lengths are fixed.
- [Which Tokens to Use?, section 5](https://arxiv.org/pdf/2308.04657)
  studies spatial patterns in learned token reduction for classification.
  We therefore condition our negative control on distance to the crop edge.
- [Guided sampling, section 3.2](https://iccvm.org/2024/papers/lncs/8.pdf)
  uses local information in point-cloud sampling. Its empirical results
  do not validate the rank rule below for image segmentation.

## One frozen decision rule

Use the archived DINOv2 ViT-B/14 extractor, 154 × 154 selector view,
518 × 518 extractor view, 37 × 37 crop grid, 72 patches, D2, FP32 selector
and readout, BF16 extractor and five-neighbor interpolation. Use seeds 42
and 43 separately, including their original heads, calibration order and
probes. This is a frozen pixel readout. It is distinct from the paper's
patch kNN and a supervised segmentation training run.

Keep the eight border-study policies in order. For each selector the
first three are native NMS, unrestricted gap-8, and capped gap-8.
Grid and deterministic random D2 follow. Append SoftWhere rank8, SoftWhere
sham8, matched LookWhere rank8, matched LookWhere sham8. Replay all twelve.
Check the original eight ordered layouts, balanced mask digests and both
readouts' class counts against shape-matched, pinned receipts from PR #47.

1. Retain 16 of 18 slots per map for SoftWhere or the first 64 of 72
   for matched LookWhere. Replace the final two per map in map order
   or the final eight in order. Each slot uses its own originating map.
   This avoids comparing raw amplitudes across maps, keeps their quotas
   fixed and gives each decision one score vote. There is no map pooling.
2. Permanently exclude all 72 original IDs, including vacated ones. Require
   Chebyshev distance at least two from every retained or newly chosen
   site. Cap *new* depth-zero admissions at the count of vacated depth-zero
   sites, counting corners once. Depth is min(row, col, 36−row, 36−col).
3. At each pick rank squared Euclidean distance to the nearest retained or
   newly chosen site and the slot's FP32 score within exactly the same
   current legal candidates. Use ascending doubled midranks
   `R(x) = 2·count(v < x) + count(v = x) − 1`. Maximize
   `R(distance) + R(score)`. This is an equal-weight blend of percentiles
   since the denominators match. Break ties by greater squared distance,
   then lower row-major ID. A singleton wins. Constant scores reduce to
   capped gap-8. Reject nonfinite scores or empty legal sets.
4. For sham8, freeze the anchors first. Use a seeded permutation of the
   **initially legal** score vectors within each of 19 rings. Apply the same
   permutation to all maps before the first pick. Freeze it for all eight
   picks. Use PCG64 with the little-endian 16-byte BLAKE2b digest of
   UTF-8 `rank8-v1:{seed}:{recipient}`. Draw a permutation of 1369 integers
   as priorities indexed by site. Within each eligible ring assign scores
   from ascending priority IDs to ascending row-major destinations. Both
   selectors share priorities and restrict them to their own legal sets.
   This excludes suppressed native peaks. Later candidate sets may diverge.

Only inference signals enter the choices. Audit saved private score shards
by rebuilding every winner independently from coordinates and order
statistics. Verify all budgets, anchor slots, border caps, original-ID
exclusions, controls, score identity and physical tails. Never publish
input images, private scores, recipient names or predictions.

## Endpoints and decision thresholds

Use 2,019 ADE20K training-split calibration images (2,010 scenes). The
18,176 prior fit images and 15 exclusions are outside this analysis. Keep
official validation and COCO-Stuff sealed. Report balanced sparse-probe
pixel mIoU at B8 as primary quality, pooled across 488,668,796 labeled
pixels. Average IoU over classes with nonempty union. Use the dense-trained
probe and separate physical B1 scoring as sensitivities. Report B8 versus
B1 mask and ordered-layout differences explicitly.

Measure component-weighted one-hit recall on 4-connected patch-mode
components of 3–25 cells. Eligible images have ≥3 components (1,356 images,
10,615 components) and crowded images ≥6 (810 images, 8,489 components).
Report two-hit recall as sensitivity. Record regained native hits, gains
outside native support and sacrificed hits. Report recovery separately for
native hits lost by unrestricted and capped gap-8. Check gains minus losses
against the net change. Recompute pooled ratios in each draw.

For each seed, compare rank8 against cap8 (value of adding scores) and
sham8 (value of their arrangement conditional on initial ring). Report
the SoftWhere effect minus the matched effect for each comparison.
The primary mechanism test requires positive lower bounds on crowded
one-hit recall against **both** controls for **both** seeds. Also report
Bonferroni intervals across these four primary comparisons. Require a
positive lower bound on the rank8 minus sham8 interaction in both seeds
for a SoftWhere-specific correspondence claim. A shuffle also disrupts
spatial correlation, and a single deterministic shuffle per recipient does
not integrate over every permutation. Interpret a difference accordingly.

Use 20,000 paired whole-scene percentile draws (seed 42) in canonical
scene order. Include scenes without qualifying components. Report nominal
two-sided 95% intervals per seed and 98.75% intervals for the four primary
comparisons. Round lower bounds to 12 decimal places for decisions.
Require every gate, without averaging seeds. Development decisions use
the nominal bounds, with the adjusted result reported separately.

- Eligible and crowded one-hit lower bounds must be ≥ −0.50 percentage
  points versus native SoftWhere and positive versus capped and shuffled.
- Primary mIoU lower bounds must exceed zero against native SoftWhere and
  random D2, be ≥ −0.50 points versus both SoftWhere gap controls and
  exceed +0.50 points against each external control.
- External controls are matched LookWhere native NMS, unrestricted gap-8,
  capped gap-8, rank8 and grid. Require a pooled median latency ratio
  (SoftWhere rank8 divided by control) ≤ 0.95 and ≥25 strict paired block
  wins out of 32 for each external control in each session.
- Require exact independent B1 and cross-chip parity, measured coverage
  and valid authenticated selection. Neither seed substitutes for the other.
  These reused scenes cannot establish independent superiority.

## Device protocol

Use the existing four-chip v6e, one locked workload at a time. Run four
seed-42 preflights (259 recipients including a three-image final batch,
16 timed recipients per timing preflight). Run full B8 and independent B1
scoring per seed. Ray transports 32 images at a time with two outstanding
batches per rank. Slice to B1 before any model work. Do not reuse B8 scores
for B1. Check the complete ordered site lists, mask SHA-256 and per-class
counts against the matching B1 run for every timed request.

Disable Ray producers for timing. Use the PR #47 scenes and assignments,
32 blocks of 32 distinct scenes with 28 disjoint warmups per policy per chip.
One physical chip owns a block at a time. Use the 12-policy Williams
schedule with paired reversals. Position and off-diagonal within-request
transition counts must be 2–3 per block, 21–22 per chip and 85–86 per session.
Session B rotates each intact A block by one physical chip. Verify PCI
bindings and cross-session chronology for 42 A, 42 B, 43 B, 43 A.
This produces 49,152 timed calls on 1,024 repeated scenes.

Time decoded RGB to synchronized host 518 × 518 mask, including resize,
transfer, full live selector, host ranking, extraction and readout. Allow
cached recipient-independent grid geometry. Exclude JPEG decode, queueing,
logging, compilation warmups and profiling. Retain all measured stalls.
Report p50, p90 and p95, paired block wins and median block ratios with
20,000 paired block draws. Report cold warmups separately. Batched scoring
throughput has a different denominator.

Capture separate concurrent B1 XProf windows with three warmups and five
active steps on each rank. Cover all policies across roles. The four focus
policies (SoftWhere rank8 and cap8, matched rank8 and grid) each occupy all
four ranks once across the eight full jobs. Retain telemetry and all XPlanes.
Check W&B config, metrics, dashboards and downloadable artifacts before
publishing results. Keep the defaults even if the pilot succeeds, pending
independent replication.
