<!-- softwhere-factorial2046-20261230-v1 -->
## Issue #86 · Independent 2×2 routing × verification study

**Prospective study on 2,046 fresh, double-screened photos.** This follows the [enrollment commitment](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8216582222), [completed development pool](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8216335831), [independent broad comparison](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8215565630) and [original five-arm study](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8213906161). Registration precedes all new paid calls. No earlier photograph, provider response or outcome will enter the estimates.

### Issue #86 · What this study can decide

The earlier 465-photo panel suggested that explicit conflicts can concentrate difficult cases and that a marked check can withhold correct targets. We will test both claims on a fresh roster. The unit is an offered box. A missed supported target and an approved probe each cost one error. Negative differences favor the first condition. There are two supported requests and one unsupported request per photo. Each request has two boxes, yielding **6,138 prompts and 12,276 decisions**. A wrong box on a supported request costs two errors.

**Blinded roster, fixed before any model calls.** We screened 9,000 candidate photographs in complete blocks. We used conservative visual eligibility checks by distinct agents on each enrolled image. The first pass left 3,011. We re-presented grids with missing rows, no selections or partial coverage. We withheld 234 positions across three unreliable second-pass sheets before scoring. 2,160 passed both reviews. We selected exactly 2,046 by the registered priority list, leaving 114 passing photos unused. The agents’ visual coverage checks are fallible. No calibrated human-review claim follows.

| Attribute | Count |
|---|---:|
| Source train / validation / test | 1,793 / 61 / 192 |
| Manual xclick / mixed / human-verified automatic | 1,051 / 909 / 86 |
| Contributors never staged / appeared only in unused candidates | 720 / 1,326 |
| Source rotation absent, visual orientation checked | 422 |
| Boundary flag / interior | 761 / 1,285 |
| Occlusion flag | 1,041 |
| Pair / separated extremes / distinct classes | 935 / 716 / 395 |
| Horizontal / vertical / category / size / human phrase | 2,805 / 403 / 785 / 93 / 6 |
| Ambiguous / absent / reversed relation | 1,342 / 309 / 395 |
| Different wordings / most frequent count | 1,375 / 131 |
| Object classes / most common class count | 223 / 132 |
| Historical image IDs / prior fingerprints | 18,718 / 19,034 |
| Minimum fingerprint difference | 33 bits (required ≥33) |

Each of the 2,046 photographs has a different credited contributor profile. We excluded all 3,921 measured contributor profiles and every earlier stored Open Images candidate. Some creators had appeared only in previous unused files. Their newly selected photos are flagged for a separate sensitivity analysis. This definition of independence concerns measured photographs and contributors. It cannot rule out model pretraining exposure. A distinct human phrase must pass the recorded trace and all five additional AI checks.

The reference uses previously published Open Images boxes and image-level human labels. Human-verified proposal boxes have a different localization guarantee from manually drawn xclick boxes. We will report results by source, contributor history, orientation metadata, visibility, wording, scene composition and image provenance. See [annotation definitions](https://storage.googleapis.com/openimages/web/download_v7.html), [source license disclaimer](https://storage.googleapis.com/openimages/web/factsfigures_v7.html) and [Localized Narratives](https://google.github.io/localized-narratives/). Private source attribution remains restricted. Automated eligibility screens do not supply independent human ratings. Pretraining overlap is unknown.

For two instances use relative coordinates. For a larger group use the two separated extremes. For distinct classes use the class. A size description replaces one coordinate template only for unoccluded pairs with at least a 2.5× projected area ratio and the larger object occupying at least 3.5% of the frame. A separately screened verbatim normalized phrase may replace one supported template only if its timed trace contains at least three samples, at least 65% in the target and none in the foil. Ambiguous prompts name a repeated class. Absence requires an explicit human negative. For unlike classes reverse the visible relation. Freeze order and box orientation before inference. Native-pixel tests include top and left but exclude bottom and right.

### Issue #86 · Frozen policies

Luna supplies two unmarked locations, with no earlier answer shown to the second call. The Luna Decisions requests show one magenta box at a time plus the first point. A requires explicit approval and the second point inside that same box. B keeps A and additionally accepts the alternative Y only if both points uniquely land in Y, Y has an explicit mismatch and the other box was accepted. A valid probability tie counts as completed evidence but cannot supply either verdict. A valid screening abstention is a response and can supply context for a marked call. A missing screen cannot. **Keep every B decision in every arm, including its possible mistakes.** We do not assume the 14/14 narrow recoveries from development will recur.

An eligible residual request has complete Luna evidence, a unique second point and no surviving B approval. D contains requests where Luna nevertheless explicitly accepted a box away from that point. O contains the remaining eligible abstentions. A marked Astra decision uses the first Luna point as context, so model errors can be correlated. An unmarked Astra point sees no previous answer. No reference label, realized price, historical coverage or Astra output is used in ranking.

| Arm | Routing | Verification |
|---|---|---|
| HM | Uniform among eligible residuals | Astra point in a candidate and explicit marked acceptance of that candidate |
| OM | O first, then D if needed | Same marked requirement |
| HP | Same assignments as HM | Astra point inside candidate only |
| OP | Same assignments as OM | Astra point inside candidate only |

If R prompts are eligible, use **K = min(330, floor(5R/12))**, with a minimum of one when R is positive. The fraction matches 75 of 180 in the parent study and prevents a small eligible set from collapsing the routing contrast. If no residual case is available in a resample its additional gain is zero. A stratum without any cases has zero inclusion weight. Collect clean Astra points before marked judgments with no routing tag. Report the 330-slot sensitivity capped at R, and the full eligible-pool limit. At full coverage the two routing choices must agree within each verification mode.

Use shared SHA-256 rankings of `sw86-2x2-v1/{seed}/{blinded-id}` with ID tie-breaks. The outside-first arm stably partitions that ordering. Seed 42 is the single prespecified deployment for gross-harm testing. The first K on each list form the core union. Publish the blinded counts before Astra. The seed-42 union is always first within each phase. Each queried prompt contributes one clean location and two separately marked calls, shared across arms. No repeated calls on common assignments.

### Issue #86 · Statistical decision

With complete coverage use exact inclusion probabilities, uniform K/R, or outside-first with up to K outside before conflicts. Denote mean error rates as HM, OM, HP, OP. Evaluate all offers, including withheld cases, on the complete roster.

1. Routing effect = [(OM − HM) + (OP − HP)] / 2. Predict fewer errors for outside-first.
2. Verification effect = [(HP − HM) + (OP − OM)] / 2. Predict fewer errors for point-only.
3. Interaction = (OP − OM) − (HP − HM). Report this, the four simple effects and each arm versus B descriptively. No switch to a better-looking endpoint.

Compute 20,000 paired whole-photograph bootstrap draws within original split × edge-flag strata. Preserve all six offers per photograph. Use sorted anonymous count vectors, NumPy PCG64 seed 42 and linear percentiles, recomputing group sizes, quota and inclusion probabilities in each draw. Report nominal 95% intervals and protected upper endpoints. For each main effect require an adjusted upper bound **strictly below −0.20 percentage points**. Four arm-specific safety endpoints plus the two effectiveness tests share one-sided familywise alpha 0.025 by Bonferroni. Each upper endpoint is at **99.5833%**.

For each seed-42 arm, count every photograph with any newly approved wrong box versus B, regardless of simultaneous repairs. Require the exact one-sided binomial upper limit **below 0.50%** of all 2,046 photographs and zero withdrawn B approvals. Two affected photos pass at 0.4634%. Three fail at 0.5472%. This is stricter than earlier single-policy power planning and assumes independent photographs. Also report gross B versus A mistakes, false approvals per unsupported opportunity, target recoveries and the number blocked by marking. A lower total never overrides a safety failure.

An illustrative planning calculation gives 66.4% probability of clearing one adjusted harm test if the true incidence is 0.10% per photograph. At the previous panel’s observed response mix, synthetic multinomial resampling of 792 eligible cases suggests limited power at the protected practical margins, especially for the point-only main effect. The earlier 2,046-photo calculation assumed one nominal 97.5% harm bound. The new family correction is stricter. No weaker post hoc thresholds.

Fixed quotas can couple assignments across photographs. The seed-42 binomial bounds are model-based diagnostics for that deployment, not permutation-wide guarantees. **Additional binding safety check.** For each verification mode count distinct photos with any potential new false approval across all residual prompts, regardless of assignment. Count every unmeasured or incomplete residual as potentially harmful. This envelope upper-bounds the harm counts for every allocation. Require both envelopes to clear the same protected 0.50% limit. The envelope depends on the independent-photo model and recorded responses, without fixed-quota selection. We will also report raw counts, source and wording sensitivities. No claim about underlying population incidence follows without those assumptions.

Only complete delivery, verified implementation parity, both effectiveness checks, four safety checks and preservation of B could qualify the full hypothesis for later review. Report all component failures. Even a complete pass cannot itself release a private dataset or authorize training.

### Issue #86 · Sensitivity and reproducibility

For a complete census, use shared routing permutations for seeds 0 through 19,999. Report assignment variation separately from whole-photo uncertainty. Validate simulated means against exact means, check full-coverage equality, and compare common-cost prefixes using the lower expected marked-arm incremental cost at K as the ceiling. Stop before the next bundle would exceed the ceiling, without skipping. Treat realized-cost replay as a sensitivity analysis. Report case mix and standardize residual yield over shared strata of support, prompt family and layout, with coverage counts. Measure sensitivity to dropping each photograph, repeated expression and connected wording group. Source and eligibility shifts limit generalization.

### Issue #86 · Spending limits and recovery

Use the existing SoftWhere project key with a **single $20.00 hard cap** across all four policies. No charge for the offline seed analysis. The original full-pool projection was $14.86. Preserving B avoids redundant checks. From previous receipts the refined estimate is **$13.94**, approximately $2.03 for 24,552 Luna requests plus $11.91 for 792 residual Astra bundles. A 20% increase in residual count and 20% higher unit cost project to $19.59. Estimates exclude host charges, taxes and agent work. Use [standard short-context prices](https://developers.openai.com/api/docs/pricing) with GPT-6 Luna and GPT-6.3 Astra. Marked Luna judgments use input-only Decisions. Other requests use synchronous Responses with low reasoning, storage disabled, at most 4,096 input and 2,048 output tokens. No Describe endpoint or zero-retention claim.

Query at most 990 unique Astra bundles. At higher eligibility, cover the complete two-route seed-42 union first, then a preordered sample of the remainder. In that event report the conditional seed-42 comparison with paired whole-photo uncertainty, explicitly withhold census effects and multiseed claims, and prohibit qualification. If the spending guard interrupts a census, the same descriptive-only limit applies. Report the fully measured fixed allocation if available and withhold unmeasured arms. No imputation of unobserved model outputs.

Reserve each maximum possible charge before dispatch under an exclusive lock. Allow ten concurrent unmarked Luna requests, six concurrent marked or Astra requests. Only nonbillable counting requests can retry. Never resend paid or uncertain identities. Count exact probability ties separately. Treat unavailable judgments as missing. Omit dependent marked calls when the screening point is absent. Incomplete Luna responses cannot trigger recovery or escalation. Retain valid strict approvals. An incomplete Astra bundle falls back to B in all arms. Preserve the full maximum debit for unavailable paid calls and report their effect separately. Any missingness blocks qualification.

Halt on integrity changes, unaccounted spend, duplication, model drift, cap risk, twelve losses or three losses within one minute. One isolated service cluster may be followed after at least ten minutes by an audited continuation of untouched requests only at two workers. Report all incidents. Preserve the original panel and every receipt.

All five agents participate. [Issue #73](https://github.com/engichang1467/softwhere/issues/73) governs the separate private-data decision, followed by [Issue #80](https://github.com/engichang1467/softwhere/issues/80) and [Issue #76](https://github.com/engichang1467/softwhere/issues/76). [Issue #77 training](https://github.com/engichang1467/softwhere/issues/77) and [Issue #74 historical replay](https://github.com/engichang1467/softwhere/issues/74) remain paused.

### Issue #86 · Integrity checks

Before sending any paid model request we locked the ordered panel, separate references, code, source and cohort records, all routing rules, and the protocol on the cloud VM. All 42,966 possible request templates passed offline validation. The full-size network-disabled fixture included a deliberate missing reply, all 12,276 box decisions and 20,000 assignment seeds. Independent implementations reproduced the four treatment cells and both Luna controls. Missing evidence correctly blocked qualification. The numerical ledger test rejected a request exceeding the $20.00 cap. The exact operational commitments remain private. No live outcome was available when this protocol was posted.
