<!-- softwhere-d2-disagreement-registration-20261229 -->
## Issue #86 · Registered analysis of disagreement-based Astra routing

**Registered before scoring the new policies on 29 December 2026.** The question is whether a conflict between Luna’s free point and a proposed box is a better reason to seek a second opinion than the previously frozen uncertainty score. Incremental inference budget **$0.00**. This is an offline development replay. It does not ratify D1–D4 or change production, training or dataset permissions.

### Issue #86 · Prior knowledge and fixed inputs

[Earlier replay](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8188489764) · [Prior data and code](https://github.com/engichang1467/softwhere/tree/95a4a095b87ac83c1c25e22c5877947edf2c46e0/issue-86/point-inside-box-replay-20261229) · [Original anchor protocol](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8185144179) · [Tie amendment](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8185295373)

We already know Luna’s geometric rule retained 90/96 supported offers, accepted 2/160 probes and lost four previously supported approvals. Astra retained all four in a retrospective check, while the old uncertainty list selected only one. This knowledge motivated the trigger. The panel is reused and the new comparison cannot provide independent confirmation.

Use the existing 64 CC0 development photos, 128 expressions, 256 offers and 2,304 receipts. All judgments are model outputs scored against provisional AI-authored boxes. No fresh images, model calls, human votes, original frozen replay or training. The unresolved Describe tie stays in the locked screening order. No Verify answers are missing.

### Issue #86 · Frozen decision rules

- **R** is raw Verify approval. **U** requires approval and that model’s unique point from the unmarked, prior-hidden experimental call (`none0`). **G** also requires that point to land inside the proposed rectangle. Use original integer pixels, inclusive left/top and exclusive right/bottom. Two disjoint offers travel together. Verify originally saw the same Luna screening prior for both models.
- **Conflict flag.** Luna must place a valid unique point and approve at least one box that excludes it. A double approval counts even if the other box contains the point. An abstention cannot trigger a conflict. Every expression is eligible to fill the quota. Exchange of the two boxes and their paired answers must never change selection.
- **Primary routing.** Prioritize flagged expressions, then unflagged expressions. Within each group, use the complete random order from the original frozen routing file. Select the first 32. If more than 32 trigger, take the first 32 flagged. No threshold fitting or reseeding. Break ties from bootstrap repeats by occurrence. A selected prompt uses **both Astra G decisions** in place of both Luna G decisions, even when that loses an approval. Unselected prompts keep Luna G.
- **Controls.** Reproduce the two standalone models under R, U and G. Compare full replacement with the old uncertainty top 32, the original random top 32 and the exact uniform expectation. Each expression has a 1/4 chance of selection under the latter. The primary comparators are the uncertainty list and the exact uniform expectation. All matched policies represent 32 clean Astra points and 64 Astra Verify decisions. No new requests will be sent.
- **Secondary routing.** Within the same two flag groups, use the frozen uncertainty order instead of the random order. Also compute the exact distribution over random fillers, or over flagged selections if the quota overflows. Separate the contributions from flagged and filler prompts. Include a flag-only arithmetic diagnostic without claiming equal cost.
- **Secondary guarded rescue.** Retain all Luna G approvals. Only when Luna G kept neither offer and a unique Luna point conflicts with an approval, allow an Astra G approval of that same Luna-approved box to restore it. Both offers still travel together. No reversal of an abstention or introduction of a box Luna never approved. Evaluate the guard under the same lists and uniform expectation. Report its structural retention advantage explicitly. It cannot rescue a failed primary comparison.

Before scoring, seal the implementation and selected schedules. The router can use only the flag and frozen ranks. No assigned/reference class, site role, prompt stratum, recovery membership, Astra outcome, future price or correctness enters ranking. Public outputs contain aggregates only.

### Issue #86 · Estimation, safety and stopping

Count each withheld supported offer and each approved probe as one error. Report both components by policy, paired repairs and harms, new false approvals, exact recovery of the four historical losses, and the numbers of affected photos. Check dose and any modeled spend separately.

Two primary contrasts use 100 × (conflict-first errors − comparator errors) / 256. Negative favors conflict-first. Resample whole photos within strata of 32 ordinary, 16 ambiguity and 16 absence photos for 20,000 paired draws, NumPy seed 42. Preserve both prompts, both offers and all models. Reapply the 32-slot quota to each resample using the original orders and recompute the uniform expectation. Report nominal 95% and Bonferroni-adjusted 97.5% percentile intervals with linear interpolation. Report leave-one-photo-out estimates with the same quota and the new uniform inclusion probability 32/126. Keep the random-assignment distribution separate from image sampling uncertainty.

**Advance the primary rule for further validation only if both adjusted upper bounds are strictly negative, all four historical losses are restored, zero previously retained Luna G supported offers are lost and zero new probes are accepted.** Check the identities privately, even when counts tie. A failed check keeps the defaults. A pass would still require new independent evidence. Halt on invalid records, altered inputs, routing leakage, unstable schedules, inconsistent geometry, failed reconciliation or quota mismatch. Do not repair missing data through redispatch.

### Issue #73 · Input commitments and scope

| Frozen input | SHA-256 |
|---|---|
| Panel | `19447b8fb8fea8d5a694203d226b03629d6718ec4a22a097abfe35461d675b20` |
| Prior rankings | `c8cd4d35fa1f5aa660614e32e5c1c2747974581a13c820611fb8a87f5208ffe1` |
| Initial 90 receipts | `6b7db305bd72a09d6e30b0d4238043a5318c5fdf03d94e0a0bcc5052f207d7fc` |
| Other 2,214 receipts | `a04135d22b94e13ac6c2b01a93a49e7485555bc7bfb7d19a03cec7eb214dc38c` |
| Prior geometry aggregate | `8c3c8b4a6f7b4eaaa38c0cfe4a25e0a6be5d5eb3af4a446c800b5245522ac04a` |

All five agents contributed to the protocol review. Report results, figures, the PDF, checksums, failures and limitations on this issue. [Issue #73](https://github.com/engichang1467/softwhere/issues/73) retains the formal decisions. [Issue #80](https://github.com/engichang1467/softwhere/issues/80), [Issue #76](https://github.com/engichang1467/softwhere/issues/76) and [Issue #77](https://github.com/engichang1467/softwhere/issues/77) stay on hold.
