<!-- softwhere-geometry-r1-prereg-20261229 -->
## Issue #86 · Preregistration for the offline point-inside-box replay

**29 December 2026 · Registered before computing the new geometric decisions.** This is a follow-up using previously analyzed observations. The [earlier results](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8187664640) are public. They motivated this check. It is an exploratory policy comparison on a reused development panel, with no independent confirmation.

**Incremental inference budget is $0.00.** Use existing receipts only. No new model requests, retries, reranking from outcomes, image ingestion, training, full frozen replay, model changes or release of scientific panels. No human judgments. This analysis spends no part of the earlier unused allowance. The original [study registration](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8185144179) and [tie amendment](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8185295373) stand.

### Issue #86 · Question and evidence available before scoring

Does requiring the model's own point to fall inside a proposed box remove more erroneous approvals than valid approvals, compared with requiring a unique point alone?

The earlier run evaluated 64 CC0 photos, 128 expressions and two offers per expression for each model. We already know the raw and unique-point outcomes. Luna made 52 and 27 proxy errors. Astra made 5 and 6. Astra retained zero approved probes under the unique-point rule, so its geometric comparison is a **harm check**. A previous exploratory observation linked Luna’s distractor approvals to clicks on a marked image. The new gate uses an **unmarked, prior-hidden experimental point**.

### Issue #86 · Frozen rules and scoring units

| Rule | Exactly when to retain an offered box |
|---|---|
| R · Raw approval | Verify explicitly accepted the offer |
| U · Unique-point veto | R passes and the same model gave a unique point in its clean no-prior `none0` experimental call |
| G · Point inside | U passes and that exact integer point lies inside the offered rectangle |

Use the original pixel coordinates and top-left origin. Include left and top, exclude right and bottom, with no resizing, clipping, padding, tolerance or nearest-box fallback. Apply the same code to each of the two proposed boxes. Never use the assigned answer, prompt type, marked view, screening point, other model's response or class label to decide acceptance. The model only needs a point, the offered rectangle and its Verify decision. Use labels solely for scoring. Verify originally saw a common Luna prior and a marked box. Its answers remain frozen.

Use both models on the same 256 offers each. The 96 provisionally supported offers come from the intended site on positive expressions. The 160 probes are 96 other-site distractors, 32 ambiguous offers and 32 absent-object offers. None of the latter have a unique assigned answer. Withheld supported offers and approved probes count one error each. Preserve abstentions and the original unresolved Describe tie. No Verify ties were observed. Reject malformed or unexpected inputs and reconcile the first 90 and next 2,214 records against the sealed study. Stop on missing or conflicting receipts. Never redispatch.

### Issue #86 · Contrasts, uncertainty and decision

- **Primary comparison per model** is 100 × (G errors − U errors) / 256, in percentage points. A negative value favors the geometric rule. Adjust two paired contrasts using Bonferroni 97.5% two-sided percentile intervals. Also report nominal 95% intervals. An upper bound below zero supports a reduction on this panel. A lower bound above zero signals harm. Otherwise call it inconclusive. Report a constant interval explicitly as a sample property.
- **Safety check** is the count of supported offers that U retained and G discarded, relative to 96. A stricter rule can only remove approvals. For an unqualified recommendation for further validation in a given model, require both a supported error reduction and zero observed additional supported losses. If losses occur, quantify the trade-off and report how assigning a higher cost to lost references changes the decision. No result authorizes production promotion or establishes noninferiority.
- Compare U versus R and G versus R descriptively. Report supported retention, accepted probes by class, error rate, acceptance count, dual approvals and paired repairs, harms, unchanged decisions and affected expressions and photographs. Require G ⊆ U ⊆ R, at most one G approval per expression and error change equal to losses minus repairs. Separate a withheld approval from an actual model rejection.
- Use 20,000 paired stratified whole-photo resamples with replacement, seed 42, preserving 32 ordinary, 16 ambiguity and 16 absence photographs, their paired expressions, both offers and both models within each draw. Keep each repeated draw. Secondary intervals are descriptive. Examine the range when leaving out one whole photo at a time. As a sensitivity only, replace the unmarked hidden-prior point with the unmarked displayed-prior `none1` point for both gates. Do not change Verify.
- For all three rules also report the original frozen top-32 uncertainty and fixed random 32-expression Astra substitutions. Each selected expression moves both offers. Reuse the routing file unchanged. Compute the exact uniform expectation as 75% of Luna plus 25% of Astra, and the distribution of errors across all equal-sized random schedules from the paired expression deltas. This describes schedule variation on a fixed panel. No new routing strategy is being fit. The main inference concerns the two standalone models.

### Issue #86 · Immutable input commitments

[Prior aggregate evidence](https://github.com/engichang1467/softwhere/tree/97656ac7e49b558ec0bedda8e4c8085de587ffe8/issue-86/reference-box-anchoring-20261229) · SHA-256 digests

| Input | SHA-256 |
|---|---|
| Initial ledger | `6b7db305bd72a09d6e30b0d4238043a5318c5fdf03d94e0a0bcc5052f207d7fc` |
| Continuation ledger | `a04135d22b94e13ac6c2b01a93a49e7485555bc7bfb7d19a03cec7eb214dc38c` |
| Panel | `19447b8fb8fea8d5a694203d226b03629d6718ec4a22a097abfe35461d675b20` |
| Frozen routes | `c8cd4d35fa1f5aa660614e32e5c1c2747974581a13c820611fb8a87f5208ffe1` |
| Completion record | `b66344e8c6d92f9b60bc06cc953074d1c45605ba486b753ac5165a72d87d4e8d` |
| Original analysis | `6b813042cd35b42f72198d61ba19f27053dd87fd8d1016cec19359a694c97296` |
| Published aggregate | `f79352a771ba58c1a6a4265cb6d2a8262c8c5248959adcf336c81b3e919e7eb0` |
| Merged prior result | `6c90bb73db6cf1f7a22762190d4857fb78dcaa085ca8b12162dfbaee14aa0ab8` |

Five agents will check input integrity, coordinate rules, routing, inference and interpretation. Publish aggregate tables, figures, downloadable PDF, checksums, offline verification code and any deviations under this issue. No identifiers, individual judgments, coordinates, credentials or private images will be released.

### Issue #73 · Interpretation boundary

AI-authored boxes and descriptions define a proxy task. Geometric agreement can change policy errors mechanically. It cannot establish stronger visual reasoning, human-equivalent review or transfer to RefCLEF. [Issue #80](https://github.com/engichang1467/softwhere/issues/80), [Issue #76](https://github.com/engichang1467/softwhere/issues/76), [Issue #77](https://github.com/engichang1467/softwhere/issues/77) and the research release remain on hold.
