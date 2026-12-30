<!-- softwhere-five-arm-validation-20261230-v1 -->
## Issue #86 · Preregistration of the five-arm Astra versus two-point Luna study

**30 December 2026. Registered before model dispatch.** The primary question is whether adding a prior-hidden Astra point and marked approval to two agreeing Luna points prevents more false switches than the number of correct recoveries it blocks.

The [previous validation](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8210534265) recorded 222 errors for both strategies on 5,632 offers. Of 22 triggers, Astra vetoed one false switch and one supported switch. Astra’s point and its marked approval agreed on all proposed alternatives. One missing screening response left that registered study incomplete. Its cases are excluded from the present estimates.

### Issue #86 · Five rules on shared data

For a proposed location, **strict** approval requires a positive marked verdict and a unique, separately collected free point inside the same candidate. An offer is one of two disjoint boxes. Coordinates are native pixels, inclusive at top and left, exclusive at bottom and right. From each photo create three expressions, randomizing candidate order for each expression. A and B below name policies. X and Y refer to the two boxes, irrespective of truth.

| Arm | Decision |
|---|---|
| A · Strict Luna | Keep each explicit Luna approval supported by Luna’s prior-hidden free point. |
| B · Two-point Luna | Keep A, then accept the alternative Y on the exact contradiction trigger below. |
| C · Astra point | Keep A, then accept Y only when B proposes it and Astra also places a unique free point inside Y. |
| D · Astra point + Verify | Require C plus explicit Astra approval of the marked Y. |
| E · Broad Astra replacement | Keep A outside broad conflicts. On all covered conflicts substitute Astra’s strict decision across both offers, including abstention. |

A broad conflict requires complete Luna evidence, a unique clean point outside an explicitly approved offer and no surviving strict Luna approval. A narrow trigger additionally requires **both unique Luna points in the same Y**, an explicit Luna `mismatch` on Y and `accept` on X. Ties, ambiguous points, invalid judgments and generic non-acceptances cannot substitute for mismatch. Membership must satisfy A ⊆ D ⊆ C ⊆ B and D ⊆ E. E may select X.

Both points are collected on unmarked pictures, with no prior in the second call. The first Luna point is shown to both providers at Verify, as in the discovery protocol. This shared prior can correlate errors. Each Verify call shows one magenta frame. No target index, other box, source title, author or reference category is added as metadata. There is no Describe call because these five rules do not consume its output.

### Issue #86 · Independent photographs and challenge controls

**Locked sample.** From 4,500 staged photos 1,721 passed the first screen and 1,601 survived both. The two visual screens used different reviewers on each photo. Choose up to 1,536 photos rounded down to a multiple of 64. Give priority to independently trace-matched phrases, the original validation/test sources and mixed objects before a seeded hash tie-break. Freeze **1,536 different photos**, with 4608 descriptions and 9216 binary offers. Each photo supplies two supported and one unsupported expression. Four of its six candidate offers are probes.

| Breakdown | Commitments |
|---|---|
| Open Images source | 1107 train, 116 validation, 313 test |
| Boundary status | 533 interior and 1003 with a truncation flag |
| Layout | 439 pairs, 934 larger groups and 163 mixed classes |
| Spatial wording | 2276 horizontal and 425 vertical |
| Non-spatial wording | 324 category, 44 size and 3 trace-aligned phrases |
| Unsupported | 1072 ambiguous, 301 absent and 163 reversed relations |
| Fingerprints | Minimum 36 differing bits, at least 33 required |
| Distinct wording | 1098 strings |

### Issue #86 · Cost estimate before inference

The approved **$8.00** cap covers all five arms together. We project **$3.93**, with about $1.445 for Luna plus 165 three-call Astra bundles at $0.015048 each using the previous study's realized averages. At 312 bundles this projects to $6.14, or $7.37 at 20% higher token usage. These projections depend on observed usage and cannot guarantee completion. They exclude host costs, taxes and agent work.

- 9216 Luna point calls and up to 9216 marked decisions, with each result shared across arms.
- Approximately 36 narrow opportunities at the prior rate and 495 expected Astra calls for the entire broad list. The absolute maximum is 936.
- B adds no calls beyond A. C pays for one additional Astra point per narrow trigger. D uses a point and a matched pair of marked offers. E pays for the entire broad list. Report actual deduplicated receipts and standalone policy costs separately.

[Standard short-context rates](https://developers.openai.com/api/docs/pricing) per million input/output tokens are $0.10/$0.50 for gpt-6-luna and $8/$40 for gpt-6.3-astra. [Luna Decisions](https://openai.com/index/decisions-api/) is input-only for marked verification. Other calls use Responses with a separate token-count preflight, 4,096 maximum input tokens, 2,048 maximum output tokens and low reasoning effort. We reconcile cache reads, writes, output and reasoning separately.

We use the [Open Images public release](https://storage.googleapis.com/openimages/web/download_v7.html) and the [CVDF mirror](https://github.com/cvdfoundation/open-images-dataset). Only manual `xclick` boxes with positive human labels are eligible. Exclude groups, depictions, inside flags, conflicting subclasses and sensitive or identifying material. Permit partial occlusion and clear boundary truncation to test harder cases. Separate edge-flagged photos from interior photos. The split names describe the original dataset. We perform no training. This more challenging mix cannot be used to estimate population prevalence outside the selected panel.

- The source inventory excluded all 7,433 earlier Open Images downloads, their credited profiles and source file digests. We compared normalized rasters and 256-bit perceptual fingerprints against 7,749 historical fingerprints, with a required distance of at least 33. One new photograph per credited profile. No protected dataset or pretraining registry was consulted. We cannot establish absence from proprietary pretraining.
- The five AI agents and lead performed two visual eligibility passes before registration. The second reviewer differed from the first. These are automated screening checks. Manual object annotations predate this study. We have no new independent human ratings of the wording.
- Each photo has two supported requests and one unsupported challenge. Repeated objects use horizontal or vertical position or the separated outermost centers. A clearly different projected box area, at least 2.5× for two unoccluded boxes with the larger at least 3.5% of the frame, permits one size-based query. Box area is a proxy for visible extent. Mixed pairs use object names. On a small screened subset, an exact human-authored color or material noun phrase replaces a template if at least 65% of at least three synchronized pointer samples land in that box and none in its foil. Source credit goes to Pont-Tuset et al., [Localized Narratives](https://google.github.io/localized-narratives/), CC BY 4.0. Natural-phrase evidence is exploratory.
- For repeated objects use an explicitly human-confirmed absent category when available, otherwise use an underspecified description. For distinct classes, reverse their observed left/right or above/below relation as a constructed contradiction. Both offers should be withheld on challenges. Never infer object absence from a missing label.
- Keep full attribution, raw inputs, receipts and expressions restricted. Google LLC releases Open Images annotations under CC BY 4.0. Individual sources list CC BY 2.0 subject to the [release disclaimer](https://storage.googleapis.com/openimages/web/factsfigures_v7.html). Strip image metadata and cap the long edge at 640 pixels. Only public study inputs go to the authorized endpoint. Use synchronous Responses with `store=false` and the project’s [standard data controls](https://developers.openai.com/api/docs/guides/your-data). No claim of zero retention. No private RefCLEF material, reserved rosters, review links or human ballots.

### Issue #86 · Statistical decision

**Sole primary comparison — D versus B.** A newly approved probe and a missed supported offer each cost one error. Negative error change favors D. Pair all methods on the same examples and preserve the full denominator. For the exact test take one trigger per qualifying photograph, using the smallest prespecified SHA-256 priority before querying Astra. Use all expressions for the full-panel effect.

Let W count proposed B probes vetoed by D, L count supported B approvals vetoed by D, and m = W + L. Ties provide no directional evidence. The one-sided exact paired sign test evaluates Pr[Binomial(m, 0.5) ≥ W]. Set p = 1 for m = 0. The test assumes independent photograph-level discordances with the null sign probability bounded by one half. Eligibility is conditional on Luna, so this test does not extrapolate to all review traffic.

To advance D for a separate replication require all of the following.

1. Exact one-sided p ≤ 0.025 on the preselected trigger per photo.
2. Zero lost supported B switches on those photos, with one-sided 97.5% exact upper loss bound strictly below 5% among supported B proposals. No eligible denominator means this check fails.
3. Fewer D than B errors on the full panel.
4. Complete delivery, coverage of all broad conflicts, no unresolved spend and verified seals. A recorded probability tie is a completed response. A transport loss is not.

This is deliberately stringent. Six favorable discordances without a loss give p = 0.015625. Five give 0.03125. At least 72 independent supported proposals with zero loss are needed to bound the loss rate below 5%. At 30 independent triggers and the previous 2/22 discordance frequency, the chance of even six discordances is only about 5%. That scenario is an optimistic ceiling on superiority under all favorable signs. A lack of discordances cannot establish equivalence.

Report all ten pairwise comparisons, gross errors, additions, vetoes and violations, cost per arm, opportunities by source, edge status, occlusion and expression family. Use 20,000 whole-photo bootstrap draws within the fixed source × edge strata, Python Random(42), linear 95% and 97.5% percentiles, sorted anonymous error-vector counts. Reproduce the primary draw stream independently. Report leave-one-photo and leave-one-wording-component ranges. Examine false-approval weights 1, 2, 5 and 10 descriptively. C versus B isolates Astra’s free point. D versus C isolates the extra marked judgment. Report the one-sided 97.5% upper bound on C–D disagreement among triggered photos. No secondary test can rescue a failed primary comparison.

### Issue #86 · Blinding, accounting and stop conditions

Freeze original hashes, data order, multiplicity rules and ranking before billing. After Luna, independently verify the ledger and all selections, then publish the route commitment **before Astra**. One deduplicated Astra bundle supplies a clean point and two marked offers per broad conflict. All narrow triggers come first, followed by other conflicts, each in frozen hash order. At most 312 bundles. Overflow prevents a pass and makes E a coverage-limited diagnostic. Unobserved cases remain flagged and use A operationally.

Run up to six workers. Each paid request is reserved transactionally at the largest possible price, including cache writes. Never repeat a billed or uncertain attempt. An unbilled input-count check alone may be retried twice after a transient failure. Preserve the maximum debit permanently for transient paid transport failures. Withhold unavailable evidence, skip only dependent Verify tasks with no prior, and never invent an approval. Incomplete Luna records cannot trigger. A missing Astra point leaves C–E at A. A missing marked reply cannot authorize its box. Report missingness and whole-photo deletion. If a loss occurs, show conservative bounds by allowing the difference to change by up to four errors per affected expression and prohibit promotion. No outcome-based exclusion, sample expansion or reranking.

Stop on unreconciled reservations, duplicate tasks, non-transient errors, invalid output, hash or model drift, overspending risk, a thirteenth transport loss, or three losses within one minute. A verified exact Decisions tie remains unresolved and is counted once. Publish positive, negative and inconclusive evidence. Use five-agent review. Keep [Issue #73](https://github.com/engichang1467/softwhere/issues/73) D1–D4, [Issue #80](https://github.com/engichang1467/softwhere/issues/80), [Issue #76](https://github.com/engichang1467/softwhere/issues/76), historical replay and selector training on hold. No change to defaults or private-data permissions.
