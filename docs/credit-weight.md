# Does disagreement carry useful credit at equal total weight?

## Why run this companion

Run only if [the live K72 study](live-replay.md) fails its registered
joint gate. The [every-step sensitivity](https://github.com/engichang1467/softwhere/pull/54#issuecomment-7891796796)
showed a larger replay-minus-exchange difference, yet both policies lost
dense mIoU against task only. Every-step supervision simultaneously
increased the number of distinct decisions and the cumulative weight.
The new experiment fixes which images contribute, the batch schedule
and the teacher, then changes how much each pair contributes.

At a common head, identical preference signs produce identical auxiliary
gradients. On a disagreement, suffix replay reverses the exchange
preference. Does isolating those disagreements improve downstream quality
beyond simply shrinking the auxiliary loss? We need a positive absolute
improvement over task only as well as a larger contrast between the rules.

## Registered protocol

Regenerate both frozen caches from the starting head as in [PR #54](replay-credit.md).
Use only the ADE20K development split and the same private receipts
as [the reproduction guide](replay-credit-guide.md). Quarantine 15 images,
fit on all 18,176 remaining fit images, score all 2,019 calibration images
in 2,010 scene groups. Leave official validation and COCO-Stuff sealed.

All 568 synchronized AdamW updates per fit use the original global batch of
32, supervised valid-pixel cross entropy with straight-through temperature
0.25, LR 3e-5, decay 0.01, betas (0.9, 0.999), epsilon 1e-8, global norm
clip 1.0 and no map KL. Fit only the four PR #32 score maps. Freeze the
ViT-B/14 backbone, sparse extractor and PR #44 affine readout. Use FP32
inputs, selector, reductions and optimizer with extractor BF16 autocast.
Retain 154 and 518 px views, physical K72, 18 sites per map on 37 by 37,
sequential D2 suppression and five-neighbor interpolation. Ordinary batch-one
inference sees no alternate layouts or weight calculations.

For each global batch let **N** count jointly accepted pairs and **D**
count pairs whose preferred alternative differs between direct exchange
and suffix replay. Use the original deterministic slot, acceptance,
legality and 1e-6 loss deadband. Apply weights **outside** the signed
softplus. Sum across chips, divide every auxiliary arm by max(1, N),
and add to the global pixel-mean supervised loss. Never divide by D.
Keep all ranks participating, even when a shard has no acceptances.

| Arm in seed 42 order | Preference | Weight per accepted pair |
| --- | --- | --- |
| control | None | 0 |
| exchange1 | Exchange | 1 |
| replay1 | Replay | 1 |
| uniform_exchange | Exchange | D / max(1, N) |
| uniform_replay | Replay | D / max(1, N) |
| flip_exchange | Exchange | 1 on disagreements, 0 otherwise |
| flip_replay | Replay | 1 on disagreements, 0 otherwise |

Start every arm from identical seed-specific tensors and a fresh optimizer.
Reverse this exact order for seed 43. In both reduced treatments the sum
of weights before normalization equals D. If D is zero, both contribute
zero. Equal nominal weight does not ensure equal gradient norms, clipping
or AdamW displacements. Audit these per update, along with raw and
weighted losses, active counts, zero-disagreement batches and layout
drift. Distinguish summed and averaged dose from selected pair count.
Recompute original controls and check the frozen cache against PR #54.
A fresh trajectory can leave the initialization-time prefix. This design
isolates allocation of weight on common teacher decisions and cannot
establish how another online teacher would behave.

## Primary decision

For each seed require all of the following, using dense pixel mIoU in
percentage points. Let F, U, R and E denote disagreement-only, uniform,
replay and exchange.

- F-R minus F-E at least +0.50 pp with adjusted lower bound above zero.
- (F-R minus F-E) minus (U-R minus U-E) with adjusted lower bound above zero.
- F-R observed mIoU above task only and U-R.
- Nominal 95% crowded-recall lower bounds of at least −0.50 pp for F-R
  against both F-E and task only. Pool numerator and eligible count for
  3–25 cell components on images with six or more qualifying components.

Use 20,000 joint whole-scene bootstrap draws within seed, PCG64 seed 42,
recomputing nonlinear metrics each draw. Report two-sided Bonferroni
98.75% intervals for the four primary mIoU tests. Other comparisons
are descriptive, including the full-weight replication, frozen head,
LookWhere D2 and grid, with nominal 95% intervals. A gain solely from
weakening exchange is insufficient. These are conditional intervals on
reused development data. No defaults change. A pass warrants independent
verification of quality and inference speed. A miss ends this binary
credit series at this operating point.

## Execution

Use one four-chip job at a time on the existing v6e host. Profile a
separate restored run after measurement. Keep the primer, three warmup
steps and five captured steps. Use bounded Ray dispatch in this study
for exact smoke, full-epoch and profile windows. Verify checkpoint reloads
at 142-step intervals. Check the four XPlanes, all W&B history and
artifact digests, then publish aggregate evidence and every final figure.
