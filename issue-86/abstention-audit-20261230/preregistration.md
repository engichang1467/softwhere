<!-- softwhere-offline-veto-20261230-v1 -->
## Issue #86 · Preregistration for the offline audit of false approvals and abstention

**Status at registration.** Prospective rules for a retrospective analysis. We have already seen the [2×2 aggregate outcomes](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8219546038), including the six Luna errors, and reviewed the scoring schema. We have not scored these vetoes. This is an exploratory test on the same photographs. It cannot independently validate a new policy.

**Additional OpenAI cost is $0.00.** The study uses only the recorded 26,104 attempts, the original frozen geometry, assignments and scoring key. No provider call, response retry, new model, image decoding, new annotation, training, historical replay or private panel access. Run offline on the existing host. No change to the original decision thresholds, defaults or dataset permissions.

### Issue #86 · What the audit can resolve

When a system proposes a box, can we recognize enough wrong approvals to justify withholding correct ones? Separate three disjoint sources.

| Source | Known observations before this audit | Question |
|---|---|---|
| A, strict Luna | 3,631 correct and 170 incorrect | How much risk predates all recovery? |
| B-only, the extra Luna override | 42 correct and six incorrect | Do geometry or decision scores distinguish the six from the 42? |
| Astra residual, after B | 518 eligible prompts with 309 correct and 17 incorrect point-only additions, of which 300 correct and nine incorrect survive marking | Can abstention reduce harm without losing useful recoveries? |

The six include two ambiguous requests, two absent objects, one contradicted relation and one wrong box on a supported request. All B overrides have two unique Luna points in the proposed box, a marked mismatch there and an acceptance on the rival. **No Astra evidence exists on those 48 prompts.** We will neither extrapolate Astra to them nor treat missing Astra decisions as rejections. A B-preserving rule can never repair the six.

Retain all 2,046 photos, 6,138 prompts and 12,276 offered boxes. Reconstruct A, B, full marked (M) and full point-only (P) approvals, plus HM, OM, HP and OP on the original seed-42 assignments of 215 prompts each. H means uniform selection, O prioritizes eligible requests without an explicit conflict. Use the original full 518-case census for mechanism tests. No reranking or refilling rejected slots.

### Issue #86 · Policies frozen before replay

A policy may only retain the original box or withhold it. It cannot switch to another answer. Keep half-open native boxes, with left and top inclusive. A missing, tied or non-unique required positive signal never qualifies. A geometric point means a unique, valid in-frame location. Use no correctness labels, phrase category, answer text, contributor, source split or identifier to choose actions. Shared prior context makes marked evidence correlated.

**Primary comparison.** On the full M reconstruction apply B3 and R3 together versus unchanged M. A stays fixed. Freeze all choices before scoring with the reference key. Report B3 and R3 alone to separate their effects. The directional hypothesis is fewer errors without any loss of a correct approval. B3 and R3 are simple tests of spatial consistency at the two different stages. They cannot establish that the location has the intended meaning.

| ID | Scope | Retain the previously approved box only when |
|---|---|---|
| A1 | Strict Luna only | The first point also hits that box |
| A2 | Strict Luna only | The rival is explicitly marked mismatch |
| A3 | Strict Luna only | The chosen box has Luna probability of acceptance at least 0.80 |
| A4 | Strict Luna only | All three A checks pass |
| B3 | B-only | Point separation is at most 3% of the image diagonal |
| B25 | B-only | Separation is at most 25% of that box's diagonal |
| B10 | B-only | Both clicks are at least 10% inside every edge along the corresponding axis |
| BV | B-only | Luna's acceptance probability for the rival is below 0.80 |
| B0 | B-only | Never. This reproduces A when there is no Astra stage |
| R1 | Astra only | The second Luna point hits Astra's proposed box |
| R2 | Astra only | The first Luna point does not uniquely hit the competing box. An abstention or outside point supplies no positive evidence but does not veto |
| R3 | Astra only | Both Luna points land in Astra's proposed box |
| R4 | Marked Astra only | The rival Astra verdict is explicitly mismatch |
| J | B-only and Astra | Apply B3 to overrides and R3 to Astra, leaving strict approvals unchanged |

Each single-component rule changes just its own source. Apply downstream rules in both verification modes when the inputs are available. A rules also run on the strict control. B rules run on B, without reallocating the abstentions. Presence of Astra marks must never influence point-only decisions. Short-circuit unsupported combinations. No fitted models, threshold search, language heuristic, post hoc winner or unrecorded counterfactual. The 3% and 0.80 constants borrow scales from earlier screening heuristics. The box geometry thresholds are uncalibrated diagnostic choices.

### Issue #86 · Scoring, uncertainty and interpretation

Let F be wrong approvals removed and L be previously correct targets withheld. Each wrong supported box already incurs a miss and an incorrect approval. Abstaining removes only the latter. Recompute both error terms from all actions. Report F, L, counts remaining, gross photograph harms and repairs even on mixed photos, approval coverage per prompt, veto precision F/(F+L), retention, false-removal rate, and **Δ error = 100 × (L − F) / 12,276 percentage points**. Zero denominators are undefined. Also report L − wF at false-approval penalties w = 1, 2, 5, 10 and break-even L/F where defined. Withholding all B additions has break-even 7. A label-aware ceiling can remove only false approvals. It is infeasible and excluded from policy comparisons.

For the single primary comparison, a research signal requires all three conditions.

1. The nominal paired 95% upper endpoint for the error change is strictly below zero.
2. Zero correct approvals are withdrawn, including zero of the 42 valid B overrides.
3. The exact one-sided 97.5% upper bound on photos with any newly withheld correct target is below 0.50%.

This screen cannot authorize promotion. Report component and other comparisons descriptively, without screening for a winner. Quantify loss uncertainty even at zero events. Count remaining false additions above B separately from total false approvals. The original delivery failure and safety decisions remain on record.

Use 20,000 paired whole-photo bootstrap draws with NumPy PCG64 seed 42, sorted joint count vectors within source split × boundary strata and linear percentiles. Keep all three prompts and six decisions together. For primary direction, also show better, tied, worse and both-sided exact sign probability on non-tied photo counts. Report loss bounds within the 42 supported B additions. Repeat the primary estimate excluding both incomplete photographs, dropping one photo, each repeated wording and each connected wording component. Shared language and model behavior limit independence. These checks do not supply new confirmation.

Break down the six errors and correct comparators by evidence pattern, wording family, unsupported versus supported, size, occlusion, boundary, source and prior visibility. Use aggregate counts only. Keep sparse cells and adverse results visible. Attribute losses separately to A, B-only and Astra. No causal attribution to anchoring. Only six prompts use trace-aligned human wording.

### Issue #86 · Checks and release

Verify the read-only ledger chain, original code and input commitments, preassigned routing, two missing replies, skipped checks, ties, full coverage, ancestry of B and the earlier charges. Compare independent action reconstructions and the original released tables. Test exchange symmetry, edge handling, fail-closed missing evidence, order and label invariance, no later-stage input leakage, no switching, and accounting identities. Publish counts, tradeoffs, uncertainty, limitations, reproducible aggregate checks, figures and a report here. Keep raw photos, prompts, boxes, operational receipts, identifiers and the private scoring key off GitHub.

Five AI agents are supporting this audit. Sagan covers paired inference, Hegel the inherited decisions, Descartes ledger integrity, Carson transfer and error strata, and Planck independent review. [Issue #73](https://github.com/engichang1467/softwhere/issues/73) controls any later decision. [Issue #80](https://github.com/engichang1467/softwhere/issues/80) and [Issue #76](https://github.com/engichang1467/softwhere/issues/76) remain gated.
