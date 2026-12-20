# Smaller physical budgets and credit for later NMS decisions

## Questions and scope

Freeze the design before collecting measurements. In TextAware experiments
1 and 3, can we recover enough **end-to-end** time for a smaller SoftWhere
selector to compete with equally optimized controls? Does updating the
suppression history change the pixel-loss preference given to the map
that made a choice? These are two separate conditions for investing in
a training experiment. Even passing both would leave the independent
[scientific comparison](dense-replay.md) open.

Stack on [#52](https://github.com/engichang1467/softwhere/pull/52) at
`bd07a573243560169333425f97e0f82226c2a4b9`. Reuse the four-chip v6e
host, TorchTPU environment, frozen DINOv2 ViT-B/14, #32 selectors and
seed-specific #44 balanced readouts. Use all 2,019 calibration images
(2,010 linked scenes) from ADE20K **training** for seeds 42 and 43.
Exclude the 18,176 fit and 15 quarantined images. Keep official validation
and COCO-Stuff sealed. No fitting, checkpoint changes or default changes.
No private images, per-image labels or identifiers in public artifacts.

## Physical panels

| K | Four-map quota | Fixed grid | Tokens including five prefixes |
|---:|---:|---|---:|
| 16 | 4 | 4 × 4 | 21 |
| 32 | 8 | 6 centered rows of 5 or 6 | 37 |
| 48 | 12 | 7 centered rows of 6 or 7 | 53 |
| 64 | 16 | 8 × 8 | 69 |
| 72 | 18 | 8 × 9 | 77 |

At every width run fresh sequential four-map SoftWhere D2, single-map
LookWhere D2 and a fixed grid caching just geometry. Use the existing
centered-band convention for uneven grids. The sixteenth path repeats
[#51's shortcut](physical-k64.md) that keeps 16 picks per map from a K72
history. Treat this as a diagnostic bridge. For all other widths, start
over with empty suppression state. D2 forbids Chebyshev distances below
two across **all** maps. Lower flat ID breaks a score tie. No padding in
selection, extraction or interpolation. Keep the 154-pixel selector,
518-pixel BF16-autocast dense patch projection and physical sparse
transformer, FP32 scoring, five-neighbor readout and #52 eager bounded
mask shared. Reject fallback in the mask endpoint.

Inspect real transformer shapes on all chips. Audit every selection,
feature hash, full mask digest and 150-class counts on common #51 B1
paths against their pinned receipts. Verify new paths against independent
greedy selection and live geometry. Validate warm, measured and profile
outputs against the fresh full B1 pass. Use the same weights and masks
for timing and quality.

### Quality and timing

Measure 150-class dense mIoU by pooling pixel intersections and unions
and excluding empty unions. Report pixel accuracy, small-component
coverage (3–25 cells, four-connected patch-mode components), one- and
two-hit recall and site gains and losses. Retain both the crowded
subset (six or more components, 810 images, 8,489 components) and
the wider subset (three or more, 1,356 images, 10,615 components).
Use 20,000 paired whole-scene bootstrap draws with PCG64 seed 42,
canonical scene order, retaining zero-target scenes. Recompute pooled
ratios inside each draw. Keep seeds separate and report nominal 95%
two-sided percentile intervals. For the four fresh smaller widths versus
native K72, also show 99.375% intervals on crowded recall across eight
seed-width contrasts. Retain the nominal lower floor of −0.50 percentage
points on crowded recall as a development safeguard.

Time ordinary B1 decoded host RGB through preprocessing, all transfers,
selection, projection, extraction, full 518-pixel prediction and checked
host return. Synchronize on both sides. Exclude JPEG decode, input and
output audits, warmup, collectives, logging and profiling. Preserve stalls.
Use 42A → 42B → 43B → 43A, the same 1,024 representatives in 32 intact
blocks of 32 and 28 disjoint warmups per rank. Rotate each block one
chip in B. Use one active owner at a time, with 16-arm Williams orders
and reversals. Each arm occupies each position twice per block, and
each ordered pair of distinct arms occurs twice as adjacent requests
within images. Require all 65,536 ordinary calls. Report p50, p90, p95,
paired block ratios and differences, 20,000 paired block draws (PCG64
seed 42) per session, and sensitivity to dropping pairs involving
first position. Repeated rotations are not independent replication.

The primary engineering question is whether fresh K16, the largest
shortening, can beat both K72 controls. For **each** control require
p50 ratio ≤0.95 and at least 25/32 strict block wins in every session.
Apply the same rule to each width against both its own and K72 controls.
Show the complete cross-budget matrix. For a joint lead require the same
candidate to pass against both sets of controls, retain crowded coverage
and lead their dense mIoU by at least 0.50 points on both seeds. Show
remaining milliseconds and quality gaps even on failure. Intermediate
widths 32, 48 and 64 do not change the registered five-budget study.
Separate four-chip batch-32 throughput from B1, using all ranks, warmed
identical inputs and last-rank completion. For each seed, use 16 balanced
windows of two global batches on the same 1,024 representatives. Rotate
the order of the 16 methods across windows. Count valid images from
earliest start to last return, keeping decode and verification outside.
Report as warm bursts, with no change to the latency screen.
Collect isolated XProf traces
on each of the 16 paths per seed, three warmup and five active steps.

## Paired downstream decisions

Use one decision per calibration image per seed and budget from the
[existing oracle](../lookwhere/dense_intervention.py). K72 is primary.
Repeat at 16, 32, 48 and 64, plus a mechanism-only K219 sensitivity
at the intended later training width. These are frozen probes. The
hash input sparse_update=0 fixes the draw and does not imply a trained
ADE snapshot. There are 24,228 SoftWhere attempts. Also run 4,038
matched LookWhere D2 probes at K72 as a specificity control. Its sole map
owns all slots. A similar reversal rate here would point to a general
property of NMS. Never pool these arms or use the control to rescue
a failed primary test.

1. Select one original nonfallback slot by the existing BLAKE2b hash of
   seed, zero and image ID. For step t, the owner is floor(t / ceil(K/4)).
   Keep earlier sites and their suppression history. Pick the highest
   eligible scoring distinct Chebyshev-one neighbor on that map, using
   lower ID for ties. Use no segmentation information in the choice.
2. Force this same alternative in both interventions. Exchange preserves
   every other slot. Replay greedily recomputes **all** subsequent slots,
   including later maps, from the changed history. The displaced original
   is blocked by the forced neighbor. Previously suppressed sites can
   reenter if now eligible. Forcing the original must recover all picks.
3. Audit quotas, uniqueness, prefix, forced site and spacing. If the
   exchange would conflict with a later site, reject the pair without
   trying another neighbor. Record missing alternatives, fallbacks, void
   targets and ties separately. Fail on unexplained invariance violations.
4. Freeze recipient, transform, prefixes, scores, extractor and readout.
   Re-extract features for changed layouts. Compute detached FP32 mean
   valid-pixel cross-entropy with void 255, averaging images equally.
   A positive original minus branch CE favors the alternative. Require
   finite values. Exclude a decision from both preferences if either
   absolute change is ≤1e−6 nats per valid pixel. Equal ordered layouts
   must have equal labels. Check final-slot identity.
5. Report both reversal directions, denominators, changed later slots
   and distinct sets, owner versus maximum-map mismatch, native and
   branch losses, paired exchange minus replay CE and reversal cost.
   Count unchanged suffixes. For robust reversals require different
   downstream site sets, opposite signs and both absolute changes
   above 1e−4. Divide by **all** attempted images, assigning zero events
   to exclusions. Report the mean absolute replay gain on these events
   and its contribution per attempt. Use the same whole-scene resampling.
   As a practical pilot criterion require the 95% interval lower endpoint
   on robust reversal frequency to exceed 1% at K72 in each SoftWhere
   seed. For every apparent reversal repeat the three extractions in
   reverse order and independently recompute readout and loss in FP64
   on the TPU host from the original sparse features. Report numerical
   disagreements. Require the robust criterion to survive this check for
   a positive recommendation. Report
   all other widths descriptively. This threshold is a design choice.

No intervention executes during live inference. Agreement of labels,
changes in layouts and trained improvements are distinct questions.
Evidence of reversals alone cannot show that a learned replay objective
would improve mIoU. Publish all outcomes, diagnostic failures, retries,
W&B runs, measured commits, trace and image checksums, figures and
reproduction commands before a decision on training.
