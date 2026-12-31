# TextAware | Offline audit of target discrimination and localization geometry

**Prospective specification for PR #109, following [PR #108](https://github.com/engichang1467/softwhere/pull/108#issuecomment-8242502908) and [Issue #73](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8242505760).** Freeze this public specification before any new outcome, subgroup, interval or cost replay. This is an exploratory diagnostic of a known failure on an already inspected sample. No confirmatory evidence or automatic release follows.

## Scope and questions

The failed screen is fixed at 3 qualifying blocks out of 400, versus 299 needed under the planning scenario. Grounding DINO and OWLv2 had 565 and 530 strict hits on 1,600 expressions each, including 344 shared hits. Their respective preferences were 1,219 and 1,233. Those marginals motivated the questions and are already public.

1. Does a complete pair of predictions score better under the assigned pairing of expressions to regions than under the reversed pairing on the same photo?
2. Is the assigned-minus-alternative advantage larger for center containment than strict overlap? Separate location from size and shape errors under a fixed translation bound.
3. How much work could a future all-eight rule avoid without changing any block disposition? Can a router using only these two recorded proposals possibly reach the previous target?

Use the sealed, original training-only Visual Genome pilot and both detector queues from commit `d3dee04c9f6839a185d26ac628d54a00e7f52863`. All 400 donor pairs stay retired. No new pixels, annotation calls, paid inference, detector run, replacement, readers, selector scoring or training. No use of the scientific panels. Private cloud CPU only. No dependency on JPEGs. All 796 temporary copies were deleted with authorization after hash verification. No raw data, identifiers, fine-grained records or private digests in the release.

## Preconditions

Require the sealed roster, exposure and exclusion records, queue bindings, model pins and immutable global lock. Rejoin by ticket and photograph, checking two disjoint native targets, two photos per reciprocal block, immutable text, queue membership and unique keys. Reverify the previous block dispositions and published marginal counts, including availability and 392 fully observed blocks. Stop on changed evidence, malformed coordinates, unexpected identity or denominator drift. Preserve all 400 blocks, 800 photographs and 1,600 expressions per detector, including the four quarantined photos and four OWLv2 length abstentions.

## Primary family

Clip predictions to the recorded native rectangle once. Use continuous half-open coordinates. Use original IoU hit comparisons, including equality at 0.50 and strict preference. A degenerate clipped box has zero overlap and no center hit. For prediction i and region j of a photo define Iij as IoU, Cij as inclusion of the predicted center and Hij as Iij at least 0.50 and strictly above IoU with the other target.

For each detector report both signed endpoints in percentage points, positive favoring the assigned pairing or the center rule respectively.

- **D, assignment advantage.** Per photo compute the sign of (I11 + I22) − (I12 + I21). Treat absolute differences at most 1e−12 as ties. D is the percentage of assigned wins minus reversed wins over 800. An unobserved pair contributes zero. This diagnostic can be positive even if only one target is localized. Also report wins, losses, ties, mean half-margin and the frequency both predictions strictly prefer their assigned target.
- **G, differential precision gap.** Per expression compute (Cii − Cij) − (Hii − Hij) with j the other region. Average over 1,600, retaining unobserved contributions as zero. Report both center advantages and strict advantages with both directions of assigned center versus strict disagreement. A gap does not establish semantic validity.

Aggregate within each original reciprocal block first. Jointly bootstrap the 400 blocks with replacement 50,000 times using NumPy PCG64 seed 109 and common draws across detectors and endpoints. Use percentile intervals with linear interpolation. Report nominal 95% and two-sided Bonferroni-adjusted 98.75% intervals for the four endpoints. Flag degeneracy. For each endpoint give the observed-only mean and deterministic extreme-missingness bounds using ±1 for D and ±2 for G per unavailable unit. These approximate intervals describe stability under independent blocks, conditional on this frame. No inference about human validity, semantic causation or prevalence outside it. Interpret adjusted intervals strictly above zero as directional evidence for that endpoint only. No selector or protocol change is triggered.

## Secondary fixed diagnostics

- Reverse the two reference assignments holding predictions fixed. D, half-margin and G must change sign. Duplicating one predicted box or predicting the image center for both requests must cancel the signed assignment score. Report fixed-center balance over complete pairs. A label swap is algebraic, not a new counterfactual forward pass.
- For a predicted rectangle P and target T, the largest possible intersection over translations preserving predicted width and height is m = min(wP,wT) × min(hP,hT). Compute E = m / (area(P) + area(T) − m). Translation does not resize or reclip. Check E at least as large as the observed overlap within floating tolerance. Among located predictions partition strict misses into E below 0.50 (size/shape incompatible) and E at least 0.50 (overlap threshold attainable by translation). Check for any foil-tie obstruction at the threshold separately. This is an annotation-assisted bound. No oracle pass may count as recovered eligibility.
- Report assigned preference, correct and alternate center, strict hits and mean overlap. Inspect predicted-to-reference area ratio below 1/2, within [1/2, 2], or above 2. Tabulate target and foil ties, including no-overlap ties. Keep predeclared descriptive splits for native area below versus at least 9,216 px², relative area below 1%, 1% to below 10%, or at least 10%, and the PR #108 deictic flag. Use only one split at a time. Report rounded assigned center and strict hit rates. Do not claim causal subgroup effects.
- Compute the union of strict hits from either detector at expression level and the corresponding optimistic all-four count within original blocks. Bound even hypothetical arbitrary repacking by floor((union hits + every incompletely observed expression) / 4). Repacking and substitution remain forbidden.
- Simulate a decision-only screen in both model orders. Check identities first. Scan all four targets in sealed order within each model, skip unavailable or overlength items without treating them as hits. Stop on the first known failure. Count only box-producing evaluations, compare with 3,180 recorded evaluations. Assert identical disposition for every block under both orders, preserving the missingness rule. Present work counts only. No speed, billing or future validity claim. The historical blind lock was complete. Any early stopping in a future protocol needs separate registration and cannot supply full agreement statistics.

## Release and decision

Run synthetic fixtures before the private replay. Exercise ties, exact 0.50, edges, clipping, translation, alternate wins, oversized and degenerate predictions, one-sided missingness, duplicate tickets, reordered records, fixed predictions and donor resampling. Repeat the masked aggregate computation and check results with an independent implementation. Verify published files and rendered images.

Only fixed-schema summary statistics may leave the host. Round new primary estimates and limits to 0.1 pp and subgroup rates to five points. Require at least 30 distinct contributing blocks per stratum and at least ten events and ten non-events per displayed subgroup rate. Withhold an entire unsafe partition. Protect small new diagnostic counts and their complements. Do not publish exact new joint detector or abstention intersections, case examples, or condition on the three accepted blocks. The known locked #108 totals remain public.

Do not modify the 0.50 threshold, original donor construction or eligibility disposition. Report weaknesses, reference-assisted assumptions, possible model pretraining overlap and independent validation requirements. Keep Issues #80 and #76 blocked and #77 training paused. Publish aggregates, reproducible methods, all figures and the PDF on Issue #73 and the draft PR. Future proposals are conditional and require new evidence.

## Methodological precedents

[Visual Genome](https://arxiv.org/abs/1602.07332) describes the annotation source. [Winoground](https://arxiv.org/abs/2204.03162) motivates matched versus crossed tests. [TIDE](https://arxiv.org/abs/2008.08115) motivates isolating errors with geometric oracles. [Molmo and PixMo](https://arxiv.org/pdf/2409.17146#page=14) illustrates point evaluation against masks. The diagnostics here are specific to this screen. Box centers cannot replace independent mask annotations.
