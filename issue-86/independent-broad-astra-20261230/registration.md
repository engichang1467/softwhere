<!-- softwhere-broad-validation-20261230-v1 -->
# Issue #86 · Independent broad Astra routing validation

**Prospective primary question.** On fresh public photographs, does sending every eligible Luna conflict to Astra reduce total errors versus two-point Luna by a practically meaningful amount without excessive new false approvals or lost targets?

The [prior five-arm study](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8213906161) found 497 errors for broad Astra (E) and 545 for two-point Luna (B) on 9,216 offers. That comparison was exploratory. Its photos, outcomes and requests do not enter these estimates. The earlier registered narrow comparison failed and remains incomplete.

## Issue #86 · Sample and reference

**Locked before the first paid request.** We screened 6,700 fresh candidates in full sets of 100. The first five-agent pass retained 785. A different agent performed the second visual pass for each of those photos. All 465 passing photographs enter this validation, with 1,395 descriptions and 2,790 candidate boxes. We will neither expand the sample after dispatch nor drop difficult cases.

| Cohort | Frozen count |
|---|---:|
| Train, validation, test provenance | 425 / 8 / 32 |
| Two instances, group extremes, unlike classes | 98 / 354 / 13 |
| Original class set, additional classes | 379 / 86 |
| Boundary flag, interior, any occlusion | 285 / 180 / 344 |
| Horizontal, vertical, category, size | 803 / 91 / 26 / 10 |
| Ambiguous, absent, reversed relations | 411 / 41 / 13 |
| Distinct texts, largest repetition count | 411 / 59 |
| Perceptual minimum | 48 of 256 bits |

The available roster had fewer eligible original validation/test images and more repeated objects than intended. We expanded screening from 4,100 to 6,100 candidates and added 600 screened household, outdoor and other object examples from the same release. We excluded the last 77 candidates outside complete review batches. All selection preceded inference. We also searched [Localized Narratives](https://google.github.io/localized-narratives/) for timed location matches. None supplied wording distinct from the retained templates that cleared our checks. This tests constructed expressions only. Even with zero observed harm, the best possible upper bound here is **0.790%**. This panel can test the effect but cannot certify the 0.50% safety margin. We will not weaken the criterion.

- Use public [Open Images](https://storage.googleapis.com/openimages/web/download_v7.html) with manual xclick boxes, verified image-level categories, named coordinate checks and recorded license and attribution fields. Reject human or identifying material, unresolved category ambiguity, depictions, group regions and geometry violations. Keep partial occlusion and truncation when distinguishable. Preserve per-image credit and transformation records privately. Google LLC releases annotations under CC BY 4.0. Individual image listings indicate CC BY 2.0 subject to the [source disclaimer](https://storage.googleapis.com/openimages/web/factsfigures_v7.html).
- Exclude all 11,934 earlier downloaded Open Images candidates, their credited profiles and original digests. Compare processed and source digests and 256-bit perceptual fingerprints against 12,250 historical fingerprints and every other selected image. Require at least 33 different bits and one photo per credited profile. This checks our own collections only. Provider pretraining overlap remains unknown.
- Freeze two supported descriptions referring to opposite boxes and one unsupported challenge per photograph. A correct outcome on an unsupported description withholds both boxes. Supported references use class, visible position, class extremes or relative projected size. Use size only on an unoccluded pair with at least a 2.5× area ratio and larger box occupying at least 3.5% of the frame. Ambiguous references target a repeated class. Absence requires an explicit negative annotation. For unlike classes reverse the observed spatial relation. Preserve left/top inclusive, right/bottom exclusive coordinates. Randomize displayed candidate order by a frozen hash.
- The first visual reviewer and second visual reviewer differ on each enrolled photograph. These are automated visual checks by AI agents. Human object annotations predate this study and supply the reference boxes. There are no new human ratings. No private RefCLEF records, reviewer links, reserved panels, historical replay or training. Transfer to human-authored questions remains open.

## Issue #86 · Frozen comparison

Run the original two Luna unmarked Locate prompts and two single-box Luna Decisions Verify calls per description. The first location is visible at Verify for both models. The second point and Astra's point see no previous answer. Strict means explicit acceptance of the marked box and a separately obtained unique point inside it. A strict acceptance remains in every arm. An exact probability tie cannot supply a positive or a mismatch. No Describe endpoint is needed.

The eligible random pool contains all prompts with complete Luna responses, a unique second point and no strict acceptance. **Broad** requires that Luna nevertheless explicitly accepted a box away from that point. **Narrow** additionally requires both Luna points to be inside one rejected alternative Y, an explicit mismatch on Y and acceptance of the other box X. Neither reference annotations nor Astra outputs determine routing.

| Arm | Action when strict Luna returns no box |
|---|---|
| A · Strict Luna | Abstain. |
| B · Two-point Luna | Recover Y on narrow conflicts. Primary baseline. |
| C · Astra point veto | Require B plus an unmarked Astra point in Y. |
| D · Astra confirmation | Require C plus marked Astra approval of Y. |
| N · Narrow replacement | Use Astra's strict answer on narrow conflicts, allowing either side. |
| **E · Broad replacement** | **Use Astra's strict answer on all broad conflicts. Primary candidate.** |
| R · Uniform random | Same strict answer on K uniformly ranked eligible prompts. |
| P · Narrow plus random | Same strict answer on all narrow conflicts and fill remaining slots randomly to K. |
| F · Luna point only | On broad conflicts accept the box containing the unique second Luna point, if any. |
| U · Astra point only | On broad conflicts accept the box containing the unique Astra point, if any. |

K is the observed count of broad conflicts, fixed before any Astra calls. R ranks the full eligible pool by SHA-256 of the study prefix ‘softwhere-broad-v1’, tag `broad-uniform-v1`, seed 42 and blinded expression ID. P takes narrow conflicts plus the first remaining IDs in that same permutation up to K. Thus the P cases are a subset of the E and R union. A missed bundle always falls back to strict Luna. Use one shared three-call Astra bundle per distinct selected prompt. Dispatch broad conflicts first in blinded hash order, then remaining R prompts. Collect points and marked answers in separate passes. Cap unique bundles at 330. Publish blind allocation counts before Astra.

Compare E with N for wider coverage under an unchanged strict rule. E versus R and P holds call counts fixed. Show actual spend independently. Replay their frozen prefixes under a common dollar ceiling equal to the cheapest of the three routes, stopping before the next bundle exceeds that ceiling. This accounting sensitivity uses realized costs and cannot prescribe online stopping. U versus F compares clean-point behavior on the same Luna-conditioned conflicts. E versus U shows what the extra marked checks change. These secondary contrasts are descriptive and conditional on this allocation. No broad provider-superiority claim follows from them.

## Issue #86 · Inference and thresholds

The only primary contrast is **E minus B** in percentage points of error per candidate box. One false approval or one missed supported candidate costs one error. Include all offers, including abstentions. A negative difference favors E.

- Compute 20,000 paired whole-photograph bootstrap resamples stratified by original source split × truncation. Use sorted anonymous error vectors, Python Random(42), linear percentiles and six offers kept together. Report 95% and 97.5% intervals, per-photo win/tie/loss counts, exact directional sign probability and leave-one-photo-out extrema. The sign test is descriptive. Declare the effect threshold met only if the 97.5th percentile of E minus B is strictly below **−0.20 pp**. This minimum is about two fewer mistakes per thousand binary decisions.
- Count gross safety harms independently. A photo counts against safety if E newly approves any wrong candidate relative to B, even if another mistake on it is fixed. Separately count any photograph on which E withholds a supported B recovery. For each, require the one-sided 97.5% exact binomial upper bound among all enrolled photos **below 0.50%**. Also report conditional risk among routed photos. The per-photo margin limits each type of added harm to fewer than five affected photos per thousand. Production use requires a separate authorization.
- Require all three tests and complete delivery, no overflow, nonempty broad allocation, complete spend reconciliation and independent replay before recommending further progression. This is a conjunction. No secondary comparison can substitute for a failed requirement. At least 736 independent photographs are necessary to meet either harm margin even with no observed harms. A smaller population will test the direction of the effect and report the unresolved safety bound explicitly.
- Report source, truncation, occlusion, size, wording, original and supplementary categories, and the effect of dropping each repeated expression and connected group. Show 1×, 2×, 5× and 10× false-approval penalties and diagnostic comparisons. Shared model priors, repeated wording, difficult examples and AI screening restrict external validity. Keep independent development panels separate.

## Issue #86 · Budget and failure handling

**The approved cap is $8.00 across all arms.** Based on the preceding independent study, we expect 5,580 Luna requests at about $0.46, approximately 50 broad conflicts and 50 random selections before sharing overlaps. Estimated total for Luna plus broad Astra is **$1.23**. Adding the random control gives **$1.99** before overlap at $0.015307 per three-call Astra bundle. With 20% more conflicts and 20% greater token charges the projection is $2.76. Up to 6,570 paid requests fit the design limit, subject to the independent dollar ceiling. Infrastructure, taxes and agent work are excluded. Estimates are conditional on this new sample. The real allocation will be published before Astra dispatch.

Use [Standard short-context rates](https://developers.openai.com/api/docs/pricing) for GPT-6 Luna and GPT-6.3 Astra. Luna Decisions Verify is input-only. Other requests use synchronous Responses, low reasoning, `store=false`, a nonbillable input-count check, at most 4,096 input and 2,048 output tokens. Keep [standard data controls](https://developers.openai.com/api/docs/guides/your-data). No zero-retention claim. Use this study's separate private ledger and existing project credential. No private operational commitments, source identifiers or raw model outputs in public evidence.

Before each paid dispatch reserve the maximum possible charge including cache writes. Allow five workers and never exceed the single $8 authorization including unsettled calls. Never retry a paid or uncertain identity. The nonbillable input counter alone may be retried twice after transient errors. For an incomplete or invalid model answer with known usage, preserve that usage and the full maximum reserve. Preserve full reserves for transient transport losses. Withhold missing judgments, skip dependent marked calls without a screening response and exclude incomplete Luna evidence from switching. Require a complete Astra bundle for any Astra action, falling back to A when unavailable. Report missingness, deletion of affected photographs and an outer range for E minus B under up to four errors of movement per unavailable expression with fixed routing. No post-outcome changes to enrollment or thresholds.

Stop on model, ledger or request drift, unexpected failures, unauditable usage, budget risk, twelve unavailable responses, or three losses within a minute. On one transient cluster only, wait at least ten minutes and validate all settled identities and exposure before processing untouched tasks with two workers. Keep the original confirmation incomplete if any evidence is lost. The cutoff rules remain in force.

## Issue #86 · Next decisions

1. Verify the independent reference, all routes, all charges and the primary bootstrap stream. Publish every arm, all figures, failures and evidence for independent reproduction.
2. If the safety and effectiveness checks pass, investigate real-language transfer using a disjoint public dataset with human-written references, controlled negatives and verified usage rights. If only the benefit holds, examine gross harms and design a safety-focused replication. If the benefit fails, isolate which conflict types explain the shift and test a new hypothesis.
3. Keep [Issue #73](https://github.com/engichang1467/softwhere/issues/73) in control of private data decisions. [Issue #80](https://github.com/engichang1467/softwhere/issues/80) must validate both frozen readers before the independent [Issue #76](https://github.com/engichang1467/softwhere/issues/76) panel. [Issue #77](https://github.com/engichang1467/softwhere/issues/77) training and [Issue #74](https://github.com/engichang1467/softwhere/issues/74) replay remain paused.

## Issue #86 · Preflight and enrollment lock

Before any paid call the cloud runner sealed the membership, independent reference, source attribution, prompt and candidate order, programs, allocation seed and this protocol in private storage. It verified all **9,765** possible request templates offline. The checks include 268,912 policy examples and their left/right reversals, 48,600 additional exchange cases, 4,549 allocation scenarios and an independent mock replay of all ten rules and 21 contrasts. All five agents participated. This panel can validate effectiveness only. Overall progression is mathematically impossible at this sample size because even zero events cannot clear the prespecified safety limit. We will separately report the overlap between random fillers and broad conflicts outside the narrow list. No measured model outcome was available during registration.
