# Can K72 local placement retain grid coverage and target crowded components?

## Why consider a constrained grid

The [physical-width sweep](budget-replay.md) found little latency benefit
from dropping tokens. The [live credit test](https://github.com/engichang1467/softwhere/pull/55#issuecomment-7893323373)
did not give a reproducible replay advantage. Prior intervention studies
all retain competition for the first picks. This study removes that
competition completely, keeping exactly one pick in each region of an
8 by 9 layout. No new optimization coefficient is tuned.

Proceed after the [component-retention study](component-retention.md)
only if its joint quality criterion fails. Use the existing four-chip v6e
VM. First perform a mathematical feasibility check on the CPU of that
host under the study lock. Only proceed to the score experiment if that
check shows sufficient geometric headroom. Leave both official ADE20K
validation and COCO-Stuff sealed. Reuse of development scenes and the
many prior studies preclude an independent confirmation claim.

## Fixed geometry and exact rejection test

Use the original row-major K72 centers on a 37 by 37 patch grid.
Row centers are 2, 6, 11, 16, 20, 25, 30 and 34. Column centers are
2, 6, 10, 14, 18, 22, 26, 30 and 34. Choices are all nine offsets in
the local 3 by 3 square, in increasing flat site ID. All 648 candidates
are valid and distinct. Closest centers differ by at least four in one
coordinate. Even two opposed moves leave a separation of at least two.
All 72 choices can run in parallel with no NMS, clipping or fallback.

Build a graph per image with cells at left and eligible components at
right. An edge means the cell has at least one candidate site in the
component. Maximum matching gives the exact maximum number of distinct
hits. Assign a matching witness to each matched cell and use center picks
elsewhere. Recount hits directly and check all 72 sites and D2. Certify
optimality independently using a vertex cover of the same size. A larger
set of covered components would require a larger matching. Also report
the uncovered counts from inaccessible components and from competition
among reachable components. The label-informed witness never enters
a model, training, timing or W&B image upload.

Use all 2,019 PR44 calibration images in their authenticated order for each
seed and 2,010 distinct scenes. Measure pooled hits on 3–25 patch-mode
cell components in images with at least six eligible components. Verify
810 crowded images with 8,489 components, 3,304 grid hits, 5,559 LookWhere D2
hits and 5,136/5,123 unmodified SoftWhere hits. Repeat the calculation
in both orders, matching per-image counts across seeds. These are the
same labels and scene groups. Results are one geometry test, with no
replication claim from reordering.

Proceed only if the lower endpoint of the paired 95% interval for maximum
coverage minus LookWhere D2 is strictly positive, and maximum coverage
exceeds LookWhere D2 by at least 0.50 percentage points in both orders.
A negative upper endpoint shows a geometric shortfall. Other misses
are insufficient headroom under this study's rule. A pass establishes
capacity only. It does not certify a useful deployable policy.

## Conditional experiment on live images

Use original development split, model and readout receipts, the 154 and
518 pixel views, DINOv2 ViT-B/14 with registers, frozen PR32 and LookWhere
scores and the same frozen PR44 affine readout per seed. Preserve FP32
selector math, BF16 extractor autocast, five recipient-specific prefix
tokens and 72 physical patch tokens per image. Use the existing FP32
five-neighbor geometry and bounded mask endpoint. Keep the cached grid
plan for the stationary grid. Every dynamic policy uses actual selected
coordinates. Time and profile all transformations. Use no training,
labels as inputs, score caches across recipients or per-image tuning.

| Arm in seed 42 order | Placement |
| --- | --- |
| grid | Original fixed K72 centers |
| native | Original four maps with sequential D2 suppression |
| matched | Original one-map LookWhere with D2 suppression |
| soft | Per-cell maximum of the envelope of the four frozen SoftWhere maps |
| soft_shift | Same 72 offset decisions shifted cyclically by four rows |
| teacher | Per-cell maximum of the frozen LookWhere score |
| teacher_shift | Same 72 LookWhere offsets shifted cyclically by four rows |

The envelope is the maximum raw FP32 value across maps at a site. Resolve
equal maxima by lowest flat site ID. Score maps, prefix and image always
belong to the recipient. Shift by 36 cells within each image to preserve
the exact offset histogram and change ownership. A stationary offset is
allowed. Measure the number of moved cells and unchanged shifted choices.
The shift also exchanges upper and lower scene context. It cannot isolate
absolute position preferences from contextual decisions.

Reverse the arm order in seed 43. Verify all endpoints against an
independent ranking and full mask implementation. Reproduce the three
reference arms against PR53 on the whole panel. Run disjoint unpadded
batch-one shards on four chips. Use a separate profile after scoring with
a primer, three warmups and five active requests per chip. Report aggregate
scoring throughput, host time, device duty, memory and compute. Audit and
I/O time are part of this experiment. Its timings cannot establish a
production latency win. A winning candidate would need the serialized
four-rotation latency study and equally optimized references.

## Evidence and decision

Recompute pooled coverage and dense mIoU, pixel accuracy and small-component
recall for 20,000 paired whole-scene bootstrap resamples using PCG64 seed
42. Use the same scene draws per contrast. Report nominal two-sided 95%
intervals for every comparison and adjusted 98.75% intervals for the four
primary comparisons of crowded recall, soft versus soft_shift and teacher
versus teacher_shift in each seed. Use unrounded estimates.

An arm demonstrates location sensitivity if the adjusted lower endpoint
for the primary contrast exceeds zero in both seeds. For follow-up timing
also require, separately in both seeds, at least +0.50 pp observed dense
mIoU over grid and matched D2 with positive nominal lower bounds against
each, and a nominal lower bound of at least −0.50 pp on crowded recall
against matched D2. Treat those secondary checks as screening criteria.
The teacher's choice is seed invariant, so agreement across seeds is
an implementation check for that policy. The fitted readouts differ.

If geometry passes but the frozen policies fail, the next test is direct
fit-only supervision of local placement with matched controls, including
a null placement intervention. Do not use the geometric oracle as a
prediction. If the geometry fails, reconsider the spatial support before
any training. Keep production defaults unchanged.
