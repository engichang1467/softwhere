## Issue #86 · Five-arm Astra versus two-point Luna validation

**30 December 2026 · Hold the narrow Astra rule. Test broader routing independently.**

On the 35 prespecified photos, Astra prevented two false approvals and blocked two correct recoveries. Its one-error advantage over two-point Luna on the full panel came entirely from a second trigger on one photograph. The paired test gave p = 0.6875. Four missing Luna responses left confirmation incomplete. Broader Astra routing made 48 fewer errors than two-point Luna in an exploratory test. Training stays paused.

[16-page report](five-arm-astra-luna.pdf) · [All five arms](arms.csv) · [Ten paired comparisons](comparisons.csv) · [Full aggregate record](aggregate.json) · [Checksums](SHA256SUMS.txt)

[Preregistered protocol](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8211433364) · [Failure and prospective continuation](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8212080441) · [Allocation before Astra](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8213330695) · [Prior 1,408 photos](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8210534265) · [512-photo discovery study](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8193282196) · [Research tracker](https://github.com/engichang1467/softwhere/issues/73)

**Full-panel effect.** D made **544 errors** and B made **545** across 9,216 candidate offers. The difference was **−0.011 percentage points (pp)** with paired 95% interval **[−0.054, +0.033] pp**. Negative favors D. Advancement requires all preregistered conditions.

**Cost.** Estimated $3.93 before inference. Confirmed usage was **$4.0399680**. The conservative total, including any unresolved maximum charge, was **$4.0660800** under one $8 ceiling. The arms share requests. Costs exclude infrastructure, taxes and AI agent work.

**Original confirmation remains incomplete.** The Luna clean-point stage stopped after 5,145 attempts. Its validator rejected a response and the failure handler then failed to preserve the detailed reason or charge. We preserved the 10,289 original ledger entries and the unique failed identity, appended a terminal maximum debit to a separate verified copy and publicly committed the continuation before further inference. All original tasks were excluded from repeat dispatch. A missing point cannot justify switching boxes. It is recorded separately from abstention.

**Second interruption.** The [transport stop and reduced-concurrency plan](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8212724352) records three unavailable marked calls in one minute. Two returned HTTP 503. No response code was saved for the third. We checked the first 13,900 dispatches offline, kept their costs charged, waited at least ten minutes and reduced concurrency from six to two before processing only untouched requests. No previously attempted request was repeated. Internal operational identifiers and commitments remain private.

### Issue #86 · 1 · A fresh panel and three expressions per image

We screened 4,500 public [Open Images](https://storage.googleapis.com/openimages/web/download_v7.html) photographs after excluding 7,433 previous candidates and their credited profiles. The first automated visual screen retained 1,721. A different AI agent reviewed each retained photo in the second pass, leaving 1,601. We locked 1,536 photographs from distinct source profiles, including 429 from the original validation and test splits. The smallest perceptual distance was 36 bits against a 33-bit minimum. This cannot certify exclusion from model pretraining.

Every photo contributes **two supported descriptions and one unsupported challenge**. A supported description identifies one correct box. For an unsupported challenge both boxes should be rejected. We call an incorrect candidate a probe. Each description has two disjoint candidate boxes. There are 4,608 descriptions, 3,072 supported offers and 6,144 probes. The original source split names describe provenance. No training occurred.

| Wording | Descriptions | Reference |
|---|---:|---:|
| Horizontal or vertical | 2,701 | Position or extreme center |
| Category or size | 368 | Class or projected box area |
| Natural attribute | 3 | Exact phrase, timed pointer and visual screen |
| Ambiguous | 1,072 | Multiple instances |
| Absent | 301 | Explicit human negative |
| Reversed relation | 163 | Constructed contradiction |

The panel includes 1,003 photos with a source truncation flag and 533 interior photos. We allowed visibly distinguishable edge cases and partial occlusion. This is a deliberately challenging distribution. Only three phrases from [Localized Narratives](https://google.github.io/localized-narratives/) passed trace alignment and the full screen. The remaining language is constructed. These data cannot establish natural-language transfer or agreement with human reviewers.

![Figure 1. Freshness, source splits and the controlled challenge mix](01-panel.png)

### Issue #86 · 2 · The five arms

A strict approval requires explicit marked acceptance and a separate unmarked point inside the same box. A broad conflict requires a unique clean Luna point outside an approved offer and neither box retained. A narrow switch also requires both unmarked Luna points inside the other box Y, an explicit mismatch on Y and acceptance of the competing box X. The letters X and Y are determined without the reference key.

| Policy | Decision on eligible prompts |
|---|---:|
| A · Strict Luna | Strict geometric Luna approval |
| B · Two Luna points | Add Y on a narrow switch trigger |
| C · Astra clean point | B plus a unique Astra point inside Y |
| D · Astra point + Verify | C plus explicit marked Astra acceptance of Y |
| E · Broad replacement | Use strict Astra on the broad conflict pool |

All five keep prior strict approvals. B, C and D are nested. E can accept either side on a broad conflict, including cases where B would abstain. Both models see the first Luna point in their marked Verify calls. For the second Luna point and the Astra point, neither model sees any earlier answer. Shared evidence can correlate errors.

![Figure 2. How the five rules use the same observations](02-policy.png)

### Issue #86 · 3 · How many opportunities actually existed?

We found **164 broad conflicts**, **36 eligible switches** and **35 independent trigger photos**. We locked one trigger per qualifying photo using the registered hash before asking Astra. All triggers remain in the descriptive panel totals. The list of three-call bundles used 164 of 312 available bundle slots. All broad conflicts fit the allocation.

![Figure 3. Eligible conflicts, narrow triggers and independent units](03-allocation.png)

### Issue #86 · 4 · Measured results

| Policy | Missed targets | False approvals | Errors | Error rate | Recovered vs A | Added probes | Δ vs A (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · Strict Luna | 462 | 111 | 573 | 6.217% | 0 | 0 | 0.000 |
| B · Two Luna points | 430 | 115 | 545 | 5.914% | 32 | 4 | −0.304 |
| C · Astra clean point | 432 | 112 | 544 | 5.903% | 30 | 1 | −0.315 |
| D · Astra point + Verify | 432 | 112 | 544 | 5.903% | 30 | 1 | −0.315 |
| E · Broad replacement | 384 | 113 | 497 | 5.393% | 78 | 2 | −0.825 |

The reference loss assigns one error to each missed target and one to each false approval. All denominators include abstentions. A false approval on an unsupported request is an error even when it lands inside one of the displayed boxes.

![Figure 4. All five policies on the full panel](04-outcomes.png)

### Issue #86 · 5 · Primary decision on one trigger per photograph

Of the 35 preselected trigger cases, Astra D prevented **2 incorrect B approvals** and vetoed **2 supported B recoveries**. The remaining 31 decisions tied. The exact one-sided paired test gives **p = 0.6875** against the registered 0.025 threshold. This inference is conditional on eligible photos. It assumes independent discordant signs.

Across all 36 triggers, including repeat triggers on the same photograph, D prevented 3 incorrect proposals and blocked 2 supported proposals. The primary and full-panel totals answer different questions.

![Figure 5. Which decisions did Astra overturn?](05-discordance.png)

### Issue #86 · 6 · What did Astra Locate and Verify each add?

**Clean point.** C minus B changed the error count by -1 and the rate by −0.011 pp. Its descriptive 95% interval was [−0.054, +0.033] pp. The standalone added cost was $0.196912.

**Marked Verify.** D minus C changed the error count by 0 and the rate by 0.000 pp. Its descriptive 95% interval was [0.000, 0.000] pp. The standalone added cost was $0.346304.

Astra’s unmarked point accounted for all five vetoes. It rejected two ambiguous offers, one absent object and two supported alternatives. The extra marked step changed **zero decisions** across 36 triggers on 35 photos and added **$0.346304**. The one-sided 97.5% upper bound on any C–D disagreement per triggered photo was **10.00%**. Agreement here leaves room for differences on new photos.

![Figure 6. What did the marked Verify step add?](06-verification.png)

Of 32 supported B switches in the preselected sample, D withheld 2. The one-sided 97.5% upper bound for the probability of losing a supported switch was **20.81%**. To put the upper bound below 5% even with zero losses requires at least 72 independently supported proposals.

![Figure 7. Conditional harm bounds and precision limits](07-precision.png)

### Issue #86 · 7 · All paired comparisons

| First minus second | Δ errors | Δ pp | 95% interval (pp) | 97.5% interval (pp) | Improved photos | Worse photos |
|---|---:|---:|---:|---:|---:|---:|
| B-A | -28 | −0.304 | [−0.434, −0.184] | [−0.456, −0.174] | 31 | 3 |
| C-A | -29 | −0.315 | [−0.434, −0.206] | [−0.456, −0.184] | 30 | 1 |
| C-B | -1 | −0.011 | [−0.054, +0.033] | [−0.065, +0.043] | 3 | 2 |
| D-A | -29 | −0.315 | [−0.434, −0.206] | [−0.456, −0.184] | 30 | 1 |
| D-B | -1 | −0.011 | [−0.054, +0.033] | [−0.065, +0.043] | 3 | 2 |
| D-C | 0 | 0.000 | [0.000, 0.000] | [0.000, 0.000] | 0 | 0 |
| E-A | -76 | −0.825 | [−1.020, −0.640] | [−1.053, −0.608] | 76 | 2 |
| E-B | -48 | −0.521 | [−0.684, −0.369] | [−0.705, −0.347] | 50 | 3 |
| E-C | -47 | −0.510 | [−0.662, −0.369] | [−0.684, −0.347] | 48 | 1 |
| E-D | -47 | −0.510 | [−0.662, −0.369] | [−0.684, −0.347] | 48 | 1 |

Whole-photo resampling preserves both offers and all three descriptions. We used 20,000 paired draws within fixed source and truncation strata with seed 42 and linear percentiles. The exact D-versus-B decision is primary. Secondary comparisons do not override it.

![Figure 8. Ten paired comparisons with photograph-level resampling](08-intervals.png)

### Issue #86 · 8 · Coverage and sensitivity

| Subset | Photos | Prompts | Broad | Triggers | A errors | B errors | C errors | D errors | E errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cohort=edge | 1003 | 3009 | 104 | 30 | 416 | 392 | 391 | 391 | 364 |
| cohort=interior | 533 | 1599 | 60 | 6 | 157 | 153 | 153 | 153 | 133 |
| kind=absent | 301 | 301 | 13 | 1 | 13 | 14 | 13 | 13 | 13 |
| kind=ambiguous | 1072 | 1072 | 25 | 3 | 84 | 87 | 85 | 85 | 85 |
| kind=category | 163 | 324 | 15 | 3 | 59 | 56 | 57 | 57 | 49 |
| kind=contradiction | 163 | 163 | 6 | 0 | 13 | 13 | 13 | 13 | 14 |
| kind=horizontal | 1157 | 2276 | 81 | 19 | 326 | 307 | 308 | 308 | 273 |
| kind=narrative | 3 | 3 | 0 | 0 | 1 | 1 | 1 | 1 | 1 |
| kind=size | 44 | 44 | 4 | 3 | 5 | 2 | 2 | 2 | 2 |
| kind=vertical | 215 | 425 | 20 | 7 | 72 | 65 | 65 | 65 | 60 |
| part=test | 313 | 939 | 28 | 6 | 122 | 116 | 116 | 116 | 106 |
| part=train | 1107 | 3321 | 126 | 26 | 400 | 382 | 381 | 381 | 346 |
| part=validation | 116 | 348 | 10 | 4 | 51 | 47 | 47 | 47 | 45 |

Of 36 triggers, 26 were spatial, six involved class or size, and four came from unsupported prompts. None of the three human-authored phrases triggered. D made one fewer error than B on the source training split and tied on validation and test. The source, wording and edge blocks overlap. Subgroup effects are descriptive. See [all subsets](subgroups.csv) and [trigger transitions](triggers.csv) for the denominators.

![Figure 9. Where the selector triggered by wording and source](09-language.png)

The largest component linked by shared expression text contained 1369 photos. The D-minus-B range after deleting each photo in turn was [−0.022, 0.000] pp. The corresponding range after removing each expression with all its photographs was [−0.022, 0.000] pp. Repeated language can correlate outcomes even when every photographer differs.

**Delivery.** 4 photos were affected by missing evidence or uncovered routing. The complete-photo subset contains 1532 photos. Allowing four errors of movement for each of the three descriptions on every affected photograph gives a conservative D-minus-B range of [−0.532, +0.510] pp. The broad bound treats every description on each affected photo as uncertain. Dropping those four photos left the observed error counts unchanged. No missing response was imputed.

![Figure 10. Dependence, edge cases and missingness](10-robustness.png)

A tighter calculation uses the four individual missing responses. Even four new broad conflicts would fit the 312-bundle limit, so a missing expression can shift D minus B by at most one error. That puts the full-panel change between −0.054 and +0.033 pp. This happens to match the rounded bootstrap interval, but its meaning is different. Across 766 conservative possible primary tables, exact p ranged from 0.015625 to 1. The upper loss bound ranged from 10.28% to 36.44%, always above 5%. The [outer-bound report](missingness.json) allows a missing observation to change which trigger represents its photograph. It includes deliberately conservative states that may be impossible given other observations. The original confirmation cannot be restored by a sensitivity result.

### Issue #86 · 9 · How the cost of a false approval affects the decision

| Penalty for a false approval | A loss | B loss | C loss | D loss | E loss |
|---|---:|---:|---:|---:|---:|
| 1× | 573 | 545 | 544 | 544 | 497 |
| 2× | 684 | 660 | 656 | 656 | 610 |
| 5× | 1017 | 1005 | 992 | 992 | 949 |
| 10× | 1572 | 1580 | 1552 | 1552 | 1514 |

D prevented three false approvals and lost two targets across all 36 triggers. Its advantage grew from one unit at equal cost to 4, 13 and 28 units at 2×, 5× and 10×. E had the lowest loss at all four weights. A missed supported target costs one unit throughout. These sensitivities cannot change the original equal-weight primary decision.

![Figure 11. Changes under asymmetric error penalties](11-tradeoffs.png)

### Issue #86 · 10 · Estimated cost versus measured usage

| Arm | Additional Astra calls beyond A | Standalone maximum cost | Increment over A |
|---|---:|---:|---:|
| A · Strict Luna | 0 | $1.5557680 | $0.0000000 |
| B · Two Luna points | 0 | $1.5557680 | $0.0000000 |
| C · Astra clean point | 36 | $1.7526800 | $0.1969120 |
| D · Astra point + Verify | 108 | $2.0989840 | $0.5432160 |
| E · Broad replacement | 492 | $4.0660800 | $2.5103120 |

Actual unique Astra usage was **$2.5103120**, combined with **$1.5296560** for Luna. These standalone costs overlap. C reuses the same unmarked point reviewed by D and E. The measured D design records both marked offers per triggered case even though the corroboration rule uses the answer on Y. A two-call implementation would be a new comparison.

![Figure 12. Standalone arm cost and shared expenditure](12-cost.png)

The first and last dispatches were recorded at 05:45:50 UTC and 07:27:29 UTC. The client logged **18,924 attempts**, 18,920 priced receipts and 92 exact decision ties. An exact tie never authorizes an offer. The peak exposure including concurrent holds was **$4.2975760**. Reserved uncertainty was $0.0261120. No billable request was repeated.

| Stage | Attempts | Settled | Ties | Inputs | Outputs | Receipt USD |
|---|---:|---:|---:|---:|---:|---:|
| a_point | 164 | 164 | 0 | 94194 | 3892 | $0.9092320 |
| a_verify | 328 | 328 | 0 | 176940 | 4639 | $1.6010800 |
| point | 4608 | 4607 | 0 | 2629884 | 512751 | $0.5193639 |
| screen | 4608 | 4608 | 0 | 2552102 | 506945 | $0.5086827 |
| verify | 9216 | 9213 | 92 | 5016094 | 0 | $0.5016094 |

The API returned `gpt-6-luna`, `gpt-6.3-astra`. [Standard rates](https://developers.openai.com/api/docs/pricing) apply to synchronous Responses with separate cache read/write accounting. [Luna Decisions](https://openai.com/index/decisions-api/) charges input only. There was no separate Describe stage. These estimates do not establish a final invoice.

![Figure 13. Endpoint usage, losses and audit coverage](13-ledger.png)

### Issue #86 · 11 · Decision and next experiment

| Requirement | Measured | Registered condition | Result |
|---|---:|---:|---:|
| Exact one-sided test | 0.6875 | ≤ 0.025 | **unmet** |
| Supported losses | 2 | 0 | **unmet** |
| Upper loss bound | 20.81% | < 5% | **unmet** |
| Full-panel error change | −0.011 pp | < 0 pp | met |
| Delivery and coverage | Incomplete | Complete | **unmet** |

**What changed the result.** Astra blocked 2 of 32 supported two-point recoveries (6.25%). The estimated upper loss bound exceeded the 5% limit. Even four wins in four disagreements would give p = 0.0625. On this sample, the sole extra case on a photograph that triggered twice accounts for the full-panel difference between D and B. The result establishes neither superiority nor equivalence. The apparent one-error gain also disappears on the interior subset and reverses on photos flagged for occlusion. The zero losses recorded against strict A refer to approvals all five rules preserve by construction.

**Where to look next.** E recovered 78 targets and introduced two false approvals relative to A. It had 46 fewer misses and two fewer false approvals than B, costing about $0.0523 per additional error avoided on this panel. On the 128 broad conflicts outside the narrow rule, E recovered 48 of 88 targets while introducing one false approval on a reversed relation. Those cases account for the full 47-error difference between E and D. This points to the choice of cases to route. The comparison also changes how the answers are used and spends more. It cannot isolate a model effect. The exploratory result needs independent confirmation before any change to defaults.

**Next decision.** Validate broad Astra against two-point Luna and strict Luna on fresh photos. Match routing budgets, limit new false approvals in advance and include independently authored descriptions. Keep training paused.

![Figure 14. Preregistered decision and power limits](14-decision.png)

The five agents reviewed eligibility, policy logic, costs, statistics and interpretation. [Issue #73](https://github.com/engichang1467/softwhere/issues/73) retains the release decisions. [Issue #80](https://github.com/engichang1467/softwhere/issues/80), [Issue #76](https://github.com/engichang1467/softwhere/issues/76), [Issue #77 training](https://github.com/engichang1467/softwhere/issues/77) and [Issue #74 historical replay](https://github.com/engichang1467/softwhere/issues/74) remain on hold. No TPU training or replay ran. No private panel, review ballot, extra infrastructure or production default was changed.

### Issue #86 · 12 · Reproduction and evidence

Run these commands from the downloaded evidence directory with Python 3.11 or newer. They require only the standard library.

```bash
python3 verify.py
python3 five.py
python3 stats5.py
python3 missingness.py
```

The release checker reconstructs the second interruption total as 9,216 point calls plus 4,681 marked replies and three unavailable marked calls. An initial wording check expected the literal total in the interruption notice. That notice reported the components, so the final verifier checks their sum against 13,900. No scoring rule changed. The verifier checks the file hashes, all five error counts, ten interval estimates, primary bootstrap stream, statistical thresholds and ledger totals. The policy tests compare independent geometric implementations across 268,912 cases and their reversals. The missingness checker separately recomputes the effect and exact-test envelopes. The statistical fixtures cover exact probabilities, safety denominators and bootstrap order. The public histogram omits identifiers and supports aggregate reanalysis. Reconstructing individual provider requests requires restricted records.

[Software and methods](methods.md) · [Decision rule](decision.csv) · [Stage costs](stages.csv) · [Loss weights](error-weights.csv) · [Photo histogram](photo-counts.csv) · [Paired draw frequencies](paired-resamples.csv) · [Software checks](tests.json) · [Independent audit](independent-audit.json)

Open Images annotations by Google LLC and Localized Narratives by Pont-Tuset et al. are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Source records list [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) for individual photographs, subject to the [release disclaimer](https://storage.googleapis.com/openimages/web/factsfigures_v7.html). The source attribution and modification records are retained privately. No source image, individual expression, model response or personal identifier is published.
