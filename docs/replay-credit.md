# K72 training test of replay-aware credit assignment

This is a development experiment for TextAware 1 and 3. Freeze these
comparisons before inspecting training results. Start from main
`53779111d91e8ede09e905dcb85121694557223f`.

## Hypothesis

A map can be penalized for a good decision if its local score ignores
which later patches a different choice would unblock. Conversely, a good
local exchange can displace a more useful site on a later map. [The frozen
study](https://github.com/engichang1467/softwhere/pull/53#issuecomment-7888565370)
confirmed preference reversals on 147 and 157 of 2,019 attempts. Its mean
loss difference intervals included zero. The new hypothesis is directional.
Assigning credit for the entire remaining greedy trajectory improves dense
mIoU under **ordinary** greedy inference compared with learning from a
single-site exchange. Nothing is replayed at inference.

## Hold these fixed

- Use the existing four-chip v6e host and TorchTPU. Run one job at a time.
  Ray workers decode training inputs on the same host. Keep identifiers,
  images, layout arrays, per-image labels and resumable states private.
- Reproduce the PR #44 training-only ADE20K partition. Fit all 18,176
  images in the same seed-specific order in every arm. Exclude 15
  quarantined images. Use 2,019 disjoint calibration images spanning
  2,010 linked scenes only for evaluation. Leave official validation
  and COCO-Stuff sealed. Prior use of the calibration set makes this
  an exploratory experiment.
- Use the seed-specific fixed PR #32 head, trained originally with task
  gradients, and the balanced PR #44 affine readout. Freeze the readout,
  original DINOv2 ViT-B/14 feature extractor and 154-pixel selector backbone.
  Optimize only the four-map head. Use normalized FP32 518-pixel views,
  BF16 extractor autocast, FP32 maps, losses and optimizer. Predict from
  72 actual patches on a 37 × 37 grid, 18 per map. Apply sequential D2
  suppression across maps with the lower flat index winning score ties.
  Keep five-neighbor interpolation and all 150 classes.
- One epoch per arm. Global batch 32 (eight per chip), 568 AdamW steps,
  constant LR 3e-5, decay 0.01, betas 0.9 and 0.999, epsilon 1e-8,
  global norm clip 1.0. Sum gradients over ranks. Match initial head and
  data hashes across arms. Save and verify final weights. Profile only
  after the measured work, on a disposable copy with three warmups and
  five active steps.

## Define the targets on the training set

Make one paired decision per fit image using a common frozen step-zero
snapshot. Cache these detached labels once per seed. The hash follows
[the paired oracle](../lookwhere/dense_intervention.py) with sparse step
`8 * (batch_index // 8)` and stable image ID. This matches every scheduled
probe exactly and gives the other images in each block the same draw clock.
The extra labels serve the every-step sensitivity, never the primary arms.

At the chosen step, record the owner and previous suppression history.
Force the highest scoring distinct, eligible Chebyshev-one neighbor on that
map. Direct exchange preserves all other picks. Replay fixes the same
prefix and alternative, then greedily rebuilds **every** later pick across
maps. Allow previously blocked sites to return. Re-extract features for
the original and both branches. Use the same batch shape and frozen
prefix. Compute FP32 cross-entropy (CE) averaged over valid pixels in
each image, ignoring 255. A positive original minus alternative CE favors
the alternative.

Reject both auxiliary labels for a missing neighbor, illegal layout,
fallback, void target or either absolute difference at or below 1e-6.
Do not redraw. Reject nonfinite results. Keep these rows in ordinary task
training. Count suppression changes, ties, both directions of reversal
and reversal magnitudes. Tabulate 1e-4 margins with a changed suffix
site set as a sensitivity. Training-batch labels use the training shape.
Keep them separate from the earlier confirmed batch-one probes.

## Train the same selector with different credit

Every arm uses live hard D2 selection, valid-pixel CE normalized across
all four chips and the existing unit-forward sigmoid straight-through
gate on selected patch embeddings. Its backward uses max-over-map scores,
a detached minimum and temperature 0.25. Keep the extractor differentiable
with respect to the gate. No additional map loss. For a valid label,
use the *owning* map of the frozen decision even if the live path diverges.
Gather the two live FP32 scores. Add a unit-weight, globally averaged
pairwise term `softplus(-sign(CE_original - CE_branch) * (alternative_score - original_score))`.
An empty rank still contributes to the global update. Changing only the
branch label isolates the credit mechanism.

| Arm | Auxiliary decision | Cadence |
|---|---|---|
| control | none | task only |
| exchange | direct exchange | primary, every eighth update starting at zero |
| replay | full NMS replay | primary, same 71 batches |
| exchange1 | direct exchange | sensitivity, all 568 batches |
| replay1 | full NMS replay | sensitivity, all 568 batches |

Fit in table order for seed 42 and reverse for seed 43. Total 10 fits,
5,680 measured updates and 181,760 supervised exposures. The primary
contrast attempts 2,272 probes per fit. Rejections are shared within seed
and cadence. Separate preparation, training, scoring and profiling costs.
Keep both seeds and all attempted runs. A smoke test, recovery test or
profile never contributes an accepted training update.

## Test what was learned

Evaluate each final checkpoint at batch one with no force, teacher label or
alternative input. Require 72 unique legal sites, physical sparse extraction,
and full masks. Anchor frozen SoftWhere, LookWhere D2 and grid at K72 to
authenticated PR #53 batch-one receipts. Report pixel accuracy and mIoU
from pooled counts over nonempty unions. Report component recall using
3–25-cell four-connected patch-mode regions. Retain both the ≥3 and ≥6
component populations, including the latter's 810 images and 8,489 regions.
Report changes in selected sites and the signed margin and preference
agreement on the **fixed** PR #53 confirmed reversal cases as a mechanism
diagnostic. Never train on this diagnostic.

Primary outcome is final replay minus exchange mIoU in percentage points
(pp). Use 20,000 paired whole-scene bootstrap draws (PCG64 seed 42,
canonical scene order, including zero-target scenes). Recompute ratios
inside every draw. Keep seeds separate. Report nominal 95% and two-sided
97.5% intervals, correcting the primary family for two seeds. Require
an adjusted lower bound above zero and at least +0.50 pp observed mIoU
in **each** seed, positive observed gain against task-only training and
a nominal 95% lower bound of at least −0.50 pp on crowded recall against
both exchange and task only. Report frozen gaps as context. Treat every-step
training and diagnostic margins as secondary even if they look better.

The [larger study](dense-replay.md) still requires full training, matched
external baselines, latency and independent confirmation. This K72 head
pilot cannot validate K219, claims of speed or generalization. Leave
production defaults unchanged. Post trial settings, hashes, W&B runs,
profiles, failures, all plots and a decision in the PR discussion.
