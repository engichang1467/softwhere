<!-- softwhere-pool-completion-20261230-v1 -->
## Issue #86 · Preregistration for completing the Astra pool and testing routing across seeds

**30 December 2026 · Prior results known, remaining outcomes unobserved.** This is an exploratory analysis of the [465-photo development panel](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8215565630). It cannot independently validate the policies or clear the release requirements. We will preserve the original [registration](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8214736866) and [allocation](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8215224438) and publish the new results separately.

### Issue #86 · Why run this follow-up?

Broad rechecking E made 169 errors versus B's 190. One uniform draw R made 152 errors. A draw retaining the narrow cases P made 150. R missed eight correct B recoveries. All 14 narrow corrections were correct on this panel. The question is whether spending Astra's full quota **after keeping those corrections** improves the typical result, or whether the original seed was unusually favorable. These observations informed the design.

### Issue #86 · Frozen inputs and budget before inference

The private preflight reconciled 5,946 earlier attempts and all 122 earlier Astra bundles. The fixed pool contains 194 prompts on 148 photographs. No earlier task or paid request body may be dispatched again. The only new assignments are the exact complement of the frozen dispatch list.

| Measure | Frozen quantity |
|---|---:|
| Full denominator | 465 photographs, 1,395 prompts, 2,790 candidate decisions |
| Eligible prompts | 194 |
| Prior Astra coverage | 122 |
| Remaining prompts | **72 on 61 photos** |
| Photographs also represented among the 122 | 20 |
| New supported and unsupported requests | 57 and 15 |
| New calls | 72 locations and 144 marked verifications |
| Prior API cost for both models | $2.2993128 |
| Prior Astra usage only | $1.838264 for 122 bundles |
| Location estimate | $0.391638 |
| Marked verification estimate | $0.693240 |
| **Incremental projection** | **$1.084877** |
| 20% higher unit cost | $1.301853 |
| Combined projection | $3.384190 |
| **Authorized incremental cap** | **$2.00** |
| Maximum combined exposure | $4.2993128 |

The projection scales the two previous Astra stages by 72/122. Standalone policy costs will count Luna once, with the observed usage of the assigned Astra calls. The offline permutations do not create API charges. Host charges, taxes and agent work are excluded.

Use the same GPT-6.3 Astra model and synchronous Responses recipes with storage disabled, low reasoning, a maximum 4,096 input tokens and 2,048 output tokens. Use [standard pricing](https://developers.openai.com/api/docs/pricing). Each prompt gets a clean point without any earlier answer, followed by an independent marked call for each box with the first Luna point visible. Strict approval requires the point in the accepted box. Source photographs, assignments, receipts, attribution and operational hashes remain restricted. No new photographs or private review panels will be accessed.

Verify every intended body against earlier tasks before any dispatch. Use an exclusive lock and a separate chained ledger, at most three workers and atomic maximum debit of $0.12288 per outstanding request including potential cache writes. Never exceed $2, including pending and uncertain exposure. Only nonbillable input counting may retry. Never repeat an attempted paid call. Stop on drift, unaccounted charge, cap risk, duplication, or any unavailable paid response. Preserve incurred and maximum uncertain charges. Incomplete coverage bars a complete-pool claim. Verify all 582 Astra receipts and 6,162 combined attempts offline before analysis.

### Issue #86 · Allocation rules frozen before completion

Separate the 194 eligible strict abstentions into 14 narrow corrections T, 61 additional broad conflicts D and 119 outside broad conflicts O. The formulas never use the answer key, prior coverage flag, realized price or Astra outcomes to rank cases. Keep all existing strict approvals. Position tests and marked acceptance follow the earlier protocol.

| Rule | Behavior at 75 Astra bundles |
|---|---|
| A · Strict Luna | No Astra, retain strict approvals only. |
| B · Two-point Luna | No Astra, also keep all 14 narrow corrections. |
| E · Broad | Recheck all 75 broad prompts with strict Astra. Original reference. |
| R · Uniform | Recheck the first 75 of all 194 uniformly ordered prompts. |
| P · Narrow plus random | Spend on the 14 narrow cases first, then 61 of the other 180. |
| **H · Preserve B** | **Keep B for free and spend all 75 slots uniformly across the remaining 180.** |
| J · Conflict first | Keep B, query the 61 additional conflicts, then 14 others. |
| O · Outside first | Keep B, query 75 of 119 cases outside broad conflicts. |
| U · Unmarked | Same assignments as H. Use only Astra’s point to decide, charging only the point call. |

Each seed generates one shared permutation by sorting blinded expression IDs on SHA-256 of the UTF-8 string `sw86-completion-v1/{seed}/{id}`, then ID for ties. Use seeds **0 through 19,999** inclusive. Every subsequence preserves its order. No seed is chosen for presentation based on performance. Prior R and P assignments are separately located in the exact distributions. They do not supply extra independent evidence.

Use 75 slots for the main comparison. At 61 slots, compare all additional conflicts with 61 uniformly selected residual prompts, preserving B in both. Report a budget curve at 0, 14, 30, 45, 61, 75, 90, 119, 150, 180 and 194, marking unsupported quotas. Residual policies stop at 180. R uses the full eligible permutation. P uses narrow first. E is a fixed benchmark only at 75. Report the zero-Astra B reference throughout. At a common extra ceiling equal to E’s $1.127240, also replay each rule’s frozen order until the next complete bundle would exceed the limit or exhaust eligible prompts. No skipping. This sensitivity uses observed costs, which are unknown prospectively.

### Issue #86 · Primary mechanism test and limitations

The main estimand is **expected H minus E error rate at 75 slots**, in percentage points of 2,790 offers. Count one error per missed target or false approval. Report signed changes, gross restored targets and newly approved probes, and any previously correct B decision lost. State the trade-off against B even for policies with better net scores.

1. Compute exact finite-pool means using inclusion probabilities. Compute the entire without-replacement distribution by weighting selections of helpful, neutral and harmful actions with products of binomial coefficients. Check the mass, expectation, simulated mean, 95% allocation ranges and probabilities of matching or beating E. Use shared seeds for paired differences. Report matched-spend estimates separately. Require the Monte Carlo mean to be within five simulation standard errors of its exact value or exactly equal for deterministic rules.
2. For H versus E use a per-photo expected difference, weighting each residual H action by 75/180. Use 20,000 paired whole-photo bootstrap draws with seed 42 and linear percentiles, resampling sorted anonymous counts within original split × boundary strata. Keep the policy weights fixed. Report leave-one-photo, repeated-expression and connected-wording sensitivity. The photographs determine this uncertainty. Seeds only describe allocation variation on these responses.
3. Prioritize a fresh comparison of H if the upper 95% paired endpoint is strictly below −0.20 pp and no H allocation can lose a correct B recovery. Report new false approvals separately. This is a hypothesis-ranking rule only. The original 0.50% upper risk limits for both harm categories remain. Even zero harms among 465 photos leaves a one-sided 97.5% bound of 0.790%. No rule can qualify for promotion here.
4. Report the previously unqueried 72 separately from the earlier 122. Compare net gain per bundle, conditional recovery per available miss, and false approvals per unsupported opportunity across conflicts, sources, wording, occlusion, layout, boundary and supplementary categories. Distinguish original nonconflicts from newly measured nonconflicts. Twenty photos occur in both assignment waves, and neither wave is a fresh holdout.
5. Compare the unmarked and strict answers on the same prompts, identifying which false approvals Verify prevented and which supported answers it vetoed. Retain the fixed prior as a potential source of correlated model errors. Do not infer general model superiority or RefCLEF transfer.

All five agents reviewed the design. The preserved controls and counted calls will be checked by a separate implementation before publication. Publish complete, negative or inconclusive outcomes, figures, a PDF and an anonymous reanalysis package. [Issue #73](https://github.com/engichang1467/softwhere/issues/73) controls further decisions. Private release, [Issue #80](https://github.com/engichang1467/softwhere/issues/80), [Issue #76](https://github.com/engichang1467/softwhere/issues/76), [historical replay](https://github.com/engichang1467/softwhere/issues/74) and [training](https://github.com/engichang1467/softwhere/issues/77) stay paused.

**Pre-dispatch verification.** All 216 new request bodies were rebuilt without network access. None matched an earlier request. All 875 exact-probability fixtures and 200 assignment tests passed. A synthetic replay validated 63 rule and quota combinations across 20,000 seeds. The runner rejected duplicate identities and a reservation one billionth of a dollar beyond its limit. The private record binds the original ledger and the frozen follow-up code. No new paid request was issued before registration.
