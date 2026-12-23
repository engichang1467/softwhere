# K72 credit under a changing selector

## Registered development experiment

Does pricing a decision on the current suppression prefix make replay
more useful than direct exchange? [PR #54](https://github.com/engichang1467/softwhere/pull/54#issuecomment-7891796796)
found essentially no mIoU difference using the initial selector's cached
choices. Only about 14% of its original sites still occupied their assigned
slots during training. Changed ordering, competing decisions and a poor
supervision signal are plausible alternatives to stale credit.
[The prospective argument](replay-credit-next.md) explains the gradient
identity. This study tests the interaction, without changing inference.

Base is `dec83793016352d646eb081c9ff59bb1061b54da`. Retain the
[PR #54 protocol](replay-credit.md) for data, architecture, physical
patch width, optimizer, labels, treatment normalization and inference.
The following cells replace the every-step sensitivity.

| Arm | Pair source | Label |
| --- | --- | --- |
| control | none | task only |
| exchange | initial head | direct exchange |
| replay | initial head | replay all later picks |
| live_exchange | current head before update | direct exchange |
| live_replay | current head before update | replay all later picks |

Run fresh fits in table order for seed 42 and reverse order for 43.
On the existing four v6e chips, serialize all workloads under a shared
study lock. Use Ray for the training input. Keep private assets, absolute
paths, identities, image-level decisions, masks and weights off GitHub.

## What stays matched

- ADE20K training only. Exclude 15 quarantined images and use all 18,176
  fit images and 2,019 separate calibration images in 2,010 linked scenes.
  Calibration has already influenced hypotheses. It cannot establish
  independent generalization. Neither official ADE20K validation nor
  COCO-Stuff enters any phase.
- Same initial head tensors and order for each seed. Freeze ViT-B/14,
  selector backbone and PR #44 affine readout. Train only the four maps
  from the fixed PR #32 head. Use 154 and 518 pixel views, a 37 by 37
  grid and 18 picks per map with sequential Chebyshev distance 2 NMS
  and increasing flat ID for ties. Physical K72, FP32 input, extractor
  BF16 autocast, FP32 selector and losses, five-neighbor interpolation.
- One epoch, global batch 32, 568 synchronized AdamW steps, constant
  learning rate 3e-5, weight decay 0.01, betas 0.9 and 0.999, epsilon
  1e-8 and global norm clip 1.0. Global valid-pixel CE on all images and
  a straight-through gate with temperature 0.25. No additional map KL.
  Round-trip AdamW and head state at 142-step boundaries.
- Generate the initial paired cache once per seed. Use the same 71
  scheduled batches (zero-based indices 0, 8, ..., 560), deterministic
  image and slot hash and step owner in every auxiliary arm. No redraw,
  confidence weighting, extra optimizer step or reversal-only sampling.
  Do not equate the sets of eligible pairs after the heads diverge.

## Live treatment

On scheduled steps construct the original greedy layout and its best
eligible local neighbor from detached current scores before the update.
Exchange keeps every other site. Replay fixes the prefix and alternative
and completes the entire suffix across maps. Re-extract all three
layouts and compute per-image valid-pixel CE on the same example.
Require a legal pair, no fallback, at least one valid pixel and absolute
CE margins above 1e-6 in both branches. Reject both signs otherwise.
Fail on nonfinite values. A positive original minus branch loss favors
the alternative. At the step-zero weights require fresh and frozen
decisions to agree.

The unit-weight auxiliary term is softplus of the negative signed
alternative-minus-original margin on the owning, differentiable map.
Divide by the global accepted count clamped to one. Empty local shards
participate. A rejected pair contributes zero auxiliary gradient. Preserve
the task path for every image. Evaluation uses only greedy D2 at physical
batch one. No target generator or counterfactual extractor is deployed.

## Mechanism checks

1. In both live arms, report actual eligibility, rejections, direction
   reversals, changed sites, selection-slot retention, map membership and
   final membership with denominators. On accepted frozen pairs, test
   both sites against the current prefix. Force the old original and
   complete its suffix on current scores. Compare the old alternative by
   fixed exchange and suffix replay on this baseline where jointly legal.
   Reprice only comparable decisions. Ineligibility is not a flipped sign.
2. At task-only pre-update steps 0, 136, 280, 424 and 560, compare the
   auxiliary gradients at a common head and optimizer state. Measure
   unclipped norms, task alignment and sign reversals. From identical
   AdamW copies take hypothetical task-only, live exchange and live replay
   updates. Score valid-pixel CE on the same final fit batch (index 567,
   still unseen at each probe). Discard all shadow updates. The diagnostic
   never influences optimization or model selection. Reusing the final
   fit batch makes this descriptive, not independent evidence.
3. Retain the previously confirmed PR #53 cases for post-fit agreement and
   signed score margins. Report site changes separately. Record training
   time including audits, teacher and audit cost where measured, device
   activity and memory. Keep monitoring active. Capture XProf separately
   from a disposable restored initial state, one primer, three warmup and
   five active steps including step 8. Exclude audit-only work from the
   live profile. Keep raw evidence and verify all four bindings.

## Decision rule

Use the paired difference in differences in dense mIoU percentage points

$$
I=(M_{live,R}-M_{live,E})-(M_{frozen,R}-M_{frozen,E}).
$$

Recompute every ratio on the same 20,000 whole-scene resamples within
each seed, PCG64 seed 42. Apply two-sided 98.75% percentile intervals
to the interaction and live replay minus live exchange in both seeds
(Bonferroni family of four). Require **all** of the following for each seed.

- Positive adjusted lower bounds for both comparisons and observed live
  replay advantage of at least +0.50 pp over live exchange.
- Positive observed mIoU difference over task only.
- Nominal 95% crowded-recall lower bounds at least −0.50 pp against both
  live exchange and task only. Count 3–25 cell components on images with
  six or more eligible components, pooling hits and eligible counts.

Retain grid, frozen head and LookWhere D2. Show pixel accuracy, small
recall and timing separately. Confidence intervals condition on fitted
heads. Two training seeds cannot estimate the entire training distribution.
A failed gate cannot be rescued by another endpoint. A pass warrants
independent confirmation with inference timing before changing defaults.
If fresh decisions still fail, distinguish weak reversal-specific signal
from excessive common auxiliary weight and test a new, registered contrast.
