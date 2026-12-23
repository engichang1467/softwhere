# Can the selector preserve useful coverage while optimizing dense mIoU?

## Motivation and decision boundary

In [the live credit study](https://github.com/engichang1467/softwhere/pull/55#issuecomment-7893323373) refreshing the
selector changed many choices. Both live replay heads still lost crowded
recall against the untouched selector by 3.004 and 2.698 pp. Repeated
agreements between teacher methods can dilute the contrast. The
[matched weighting study](credit-weight.md) tests that possibility.

Run the study below only if the matched weighting study misses its
registered joint decision. This closes the binary preference series at
K72. Use the same development protocol and test two different causes
of regression. A pixel-weighted objective can neglect classes with few
pixels. A task gradient can also erode specific small regions that the
initial selector already covers. Neither change requires extra work
during inference.

## Registered comparisons

Use fresh initializations and optimizer states for every fit. Seed 42
uses the table order and seed 43 uses the reverse order. The original
frozen selector, LookWhere D2 and grid are evaluation references. No
change to production defaults or model architecture.

| Arm | Valid-pixel CE | Soft IoU coefficient | Location penalty |
| --- | --- | --- | --- |
| control | 1 | 0 | None |
| metric | 1 | 1 | None |
| protect | 1 | 0 | 0.1 targeted |
| combined | 1 | 1 | 0.1 targeted |
| shuffled | 1 | 1 | 0.1 permuted |

Use a unit coefficient for the bounded IoU loss. Set a one-nat loss of
owner-map log probability at every weighted pick to cost 0.1 in the
objective. These are fixed pilot values. No coefficient search is part of
this study.

**Data and execution.** Retain the [previous setup](live-replay.md)
and all [input receipts](replay-credit-guide.md). Use only ADE20K train,
15 quarantined, 18,176 fit images and 2,019 calibration images grouped
into 2,010 scenes. Neither official validation nor COCO-Stuff is opened.
Frozen PR #44 affine head and DINOv2 ViT-B/14 selector backbone and
extractor, train only the four PR #32 maps. FP32 inputs, selector and
losses, BF16 extractor autocast, views of 154 and 518 pixels. Physical
K72 on 37×37 with four sequential 18-pick quotas, D2, five-neighbor
interpolation, straight-through temperature 0.25. Ordinary greedy
batch-one inference. One 568-update epoch at batch 32 on four v6e
chips, AdamW LR 3e-5, decay 0.01, betas 0.9 and 0.999, epsilon 1e-8 and
clip 1. Checkpoint round trips every 142 updates. Retain Ray, W&B and
separate XProf with one primer, three warmups and five active steps.

## Losses and controls

Use shared masked CE summed over all valid pixels and divided by their
global count. For soft IoU, sum probabilities assigned to pixels of
each true class to obtain its soft intersection. Add each class's
ground-truth count to its probability mass on other valid pixels
to obtain its soft union. Use one minus the mean ratio over classes
present in the global batch. Pool sufficient statistics across ranks
before division. Exclude void pixels throughout and reject a globally
empty step. Check the first-order gradient against a direct pooled
reference. A differentiable minibatch loss is only a surrogate for
dataset-level hard mIoU.

Freeze the starting head's ordinary ordered D2 picks on the fit images.
Derive 37×37 patch-mode labels from aligned masks using the established
void and lowest-ID convention. On images with at least six eligible
3–25 cell components, give every component covered by the initial layout
unit mass, divided equally across the frozen picks that hit it. All other
picks receive zero. No retention labels use model outcomes on calibration.
The paired CE diagnostics from the earlier studies are retained only for
reproduction checks. Their signs never contribute to this objective.

For each site use its original owning map's spatial log-softmax at
temperature 0.25. Penalize the squared positive drop from its frozen
log probability. Divide the weighted sum by the global protected
component count, clamped to at least one. Keep empty shards participating.
The shuffled control permutes only the weights deterministically within
image, owner map and contiguous six-pick bands. It compares every
recipient's own current and frozen scores. Report overlap and mass moved,
including unchanged strata. The shuffled design matches nominal supervision mass.
Realized gradient norms may differ. A score penalty does not guarantee that a
site survives suppression.

## Decision and reporting

For each crowded calibration image, let H0 and H denote the sets of
eligible components hit by the initial and evaluated layouts. Pool
retention as 100 times the sum of intersection counts divided by the
sum of initial hits. Report lost and newly acquired components as well
as crowded recall. Recompute the per-scene numerators and denominators on
the same 20,000 paired whole-scene draws, PCG64 seed 42, within each seed.

Every condition must pass separately in **both seeds**.

- Combined minus untouched head dense mIoU at least +0.50 percentage
  points, with a strictly positive adjusted lower bound.
- Combined minus shuffled retention strictly positive at its adjusted
  lower bound. These two contrasts in two seeds form one Bonferroni
  family of four with two-sided 98.75% intervals.
- Combined mIoU strictly above protection alone in the point estimate.
- Combined minus untouched crowded recall lower bound at least −0.50 pp
  at nominal 95%.

Show every arm, all paired estimates, gradient and loss trajectories,
the exact control replay, training cost, memory and telemetry. Report
failed attempts separately. Even a pass only justifies further testing
against the strongest quality and timing baselines on independent data.
A miss requires a distinct mechanistic hypothesis. Repeated inspection of
these development images precludes an independent generalization claim.
