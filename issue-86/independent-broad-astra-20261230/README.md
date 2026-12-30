## Issue #86 · Independent validation of broad Astra routing

**30 December 2026 · Effectiveness passed. Safety remains unresolved. Keep the defaults unchanged.**

Broad Astra reduced errors from 190 to 169 across 2,790 box decisions. It recovered 21 correct targets without introducing a false approval or losing any correct two-point Luna selection. Both matched-call controls made fewer errors than broad routing. With zero observed harms, the 97.5% upper limit is still 0.790% for each harm type, above 0.50%. Training stays paused.

[16-page PDF](independent-broad-astra.pdf) · [Results by policy](policies.csv) · [21 paired comparisons](paired-effects.csv) · [All aggregate evidence](aggregate.json) · [SHA-256 checksums](SHA256SUMS.txt)

[Prospective registration](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8214736866) · [Blind allocation before Astra](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8215224438) · [Previous five-arm results](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8213906161) · [Issue #73 research tracker](https://github.com/engichang1467/softwhere/issues/73)

**Primary effect.** E made **169 errors** and B made **190** across 2,790 candidate decisions. E minus B was **−0.753 percentage points (pp)**. The 95% paired interval was **[−1.075, −0.466] pp**. Negative changes favor E. We required the upper endpoint below −0.20 pp. Gross harm and complete data delivery were separate requirements.

**Budget.** Before inference we estimated $1.23 for Luna plus broad Astra, or $1.99 including the random route before sharing overlaps. Confirmed usage was **$2.299313**. Adding the maximum unresolved amount gives **$2.299313** under one **$8.00 cap**. The study did not use the private review pool or run TPU training.

### Issue #86 · 1 · What the new photographs test

This is a prospective comparison of two review policies. B uses two unmarked Luna locations in a narrow correction rule. E asks Astra to resolve a wider group of ambiguous cases. The reference comes from manual Open Images boxes and constructed spatial or category descriptions. This measures box decisions on a public development cohort. It cannot establish human-review agreement, RefCLEF validity or downstream TextAware accuracy.

We checked 6,700 public photographs after excluding 11,934 earlier Open Images candidates and their credited profiles. This included 600 candidates from additional eligible classes. The last 77 outside complete review sheets were excluded before rating. The minimum perceptual distance was 48 bits against a 33-bit floor, comparing the panel with itself and 12,250 prior fingerprints. We cannot check overlap with provider pretraining.

Five AI agents reviewed the set. The first pass retained 785 candidates. Each went to a different agent for the second pass. We enrolled all 465 that cleared both passes, one photograph per credited profile. These 465 represent 6.94% of screened photos. A second implementation checked the original named source columns and box coordinates.

| Feature | Composition |
|---|---:|
| Source splits | 425 train, 8 validation and 32 test |
| Scene types | 98 pairs, 354 extremes and 13 mixed-class scenes |
| Visibility | 285 boundary flags and 344 occlusions, overlapping |
| Supported descriptions | 803 horizontal, 91 vertical, 26 category and 10 size |
| Unsupported prompts | 411 ambiguous, 41 absent and 13 reversed relations |
| Distinct wording | 411 strings. The most repeated string appears 59 times. |

Each photograph contributes three descriptions, each with two disjoint boxes. One box is correct for each supported description. Both should be withheld on the unsupported challenge. We call any incorrect candidate a probe. In total, we tested 930 supported candidates and 1,860 probes. Original split names describe provenance. No new human answers were collected.

![Figure 1. Fresh cohort, review flow and composition](01-screening.png)

### Issue #86 · 2 · Rules and controls

Strict approval requires a marked acceptance plus a unique point inside that same box on an unmarked view. Both models’ Verify requests show the first Luna point. The second Luna point and unmarked Astra point see no previous answer. These shared priors can correlate mistakes. A tie cannot count as explicit acceptance or mismatch.

A broad conflict occurs when the second Luna point is unique, Luna accepts a box away from it, and no strict box survives. The narrow subset additionally requires both points in the other box Y and an explicit Luna mismatch on Y. The question and boxes are identical across rules. No reference label is used to decide which cases need Astra.

| Arm | Decision when strict Luna returns nothing |
|---|---:|
| A · Strict Luna | Abstain. |
| B · Two-point Luna | Recover Y on the narrow conflict. |
| C · Astra point veto | Require the B proposal and an Astra point in Y. |
| D · Astra point + Verify | Require C and an explicit Astra approval of Y. |
| N · Narrow replacement | Strict Astra replacement on narrow cases, allowing either box. |
| E · Broad replacement | Strict Astra replacement on all broad conflicts. |
| R · Uniform random | Same strict rule on K uniformly ranked eligible cases. |
| P · Narrow + random | Narrow conflicts plus random fillers up to K. |
| F · Luna point only | Only the second Luna point on broad conflicts. |
| U · Astra point only | Only the unmarked Astra point on broad conflicts. |

All policies retain existing strict Luna approvals. E versus B is the sole primary comparison. The other eight policies diagnose the contributions of routing, model choice, agreement and marked checking. We did not train a new reader or selector.

![Figure 2. Which cases each policy evaluates](02-rules.png)

### Issue #86 · 3 · Blinded routing and equal call budgets

The eligible pool had **194 prompts** with complete Luna responses, a unique second point and no strict approval. Of these, **K = 75** were broad conflicts on 69 photographs and 14 met the narrow rule. We froze the list and the uniform ordering before requesting any Astra result.

| Route | Selected | Overlap with E | Outside E |
|---|---:|---:|---:|
| E · Broad | 75 | 75 | 0 |
| R · Random | 75 | 28 | 47 |
| P · Narrow plus random | 75 | 34 | 41 |

The padded list shares 20 random fillers with the broad cases outside the narrow subset. Its entire list lies inside the E and R union. We dispatched 122 distinct bundles of three requests, with 0 assignments beyond the limit. Each bundle includes one unmarked location and two separately marked Verify judgments. The controls hold the number of planned Astra calls constant. Token counts and resulting prices can still vary.

![Figure 3. Frozen allocation and overlap](03-routing.png)

### Issue #86 · 4 · Measured errors on all candidate boxes

| Policy | Misses | False approvals | Errors | Error rate | Δ vs B (pp) | Recovered vs A | Added false vs A |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · Strict Luna | 156 | 48 | 204 | 7.312% | +0.502 | 0 | 0 |
| B · Two-point Luna | 142 | 48 | 190 | 6.810% | 0.000 | 14 | 0 |
| C · Astra point veto | 142 | 48 | 190 | 6.810% | 0.000 | 14 | 0 |
| D · Astra point + Verify | 142 | 48 | 190 | 6.810% | 0.000 | 14 | 0 |
| N · Narrow replacement | 142 | 48 | 190 | 6.810% | 0.000 | 14 | 0 |
| E · Broad replacement | 121 | 48 | 169 | 6.057% | −0.753 | 35 | 0 |
| R · Uniform random | 104 | 48 | 152 | 5.448% | −1.362 | 52 | 0 |
| P · Narrow + random | 102 | 48 | 150 | 5.376% | −1.434 | 54 | 0 |
| F · Luna point only | 141 | 49 | 190 | 6.810% | 0.000 | 15 | 1 |
| U · Astra point only | 114 | 48 | 162 | 5.806% | −1.004 | 42 | 0 |

Each withheld supported box costs one error. Each approved probe also costs one error. A wrong selection on a supported request can incur both. All denominators include abstentions. The lowest observed count was 150 for narrow plus random. With the same 75 bundles, random alone made 152 errors and broad Astra made 169. All three retained 48 false approvals. Their differences came from recovering missed targets.

![Figure 4. Error components and total errors by policy](04-arms.png)

### Issue #86 · 5 · Registered effect and whole-photo uncertainty

Across 465 photographs, E improved 21, worsened 0 and tied 444 relative to B. The descriptive exact one-sided sign probability was 4.76837e-07. This weighs each discordant photograph equally. The registered test concerns errors per candidate.

We used 20,000 paired bootstrap resamples, preserving all six decisions on each photograph within source split × boundary strata. Python Random(42) sampled sorted anonymous photo vectors. The 95% percentile interval was [−1.075, −0.466] pp. The 97.5% interval was [−1.147, −0.430] pp. A separate implementation reproduced the primary distribution from whole-photo differences. The previous study’s predictions were excluded.

![Figure 5. Prospective broad Astra versus two-point Luna](05-primary.png)

### Issue #86 · 6 · Gross harm and safety

| Change, E relative to B | Offers | Distinct photos | Rate per photo |
|---|---:|---:|---:|
| Recovered correct target | 21 | 21 | 4.516% |
| Prevented false approval | 0 | 0 | 0.000% |
| Withheld previously correct target | 0 | 0 | 0.000% |
| Introduced false approval | 0 | 0 | 0.000% |

One-sided 97.5% exact upper bounds over all enrolled photographs were **0.790%** for a new false approval and **0.790%** for losing a supported B target. Among photos with any broad conflict the respective limits were 5.206% and 5.206%. A recovered target cannot cancel an added harm in these checks.

As disclosed before dispatch, even zero events on this panel would imply a 0.790% upper bound. Both required bounds must be below 0.50%. **The current study cannot qualify a policy for progression.** This is a precision limitation even where no harm is observed. [Gross harms by subgroup](gross-harms.csv) · [Anonymous joint counts](harm-counts.csv)

![Figure 6. Added probes, lost targets and exact upper bounds](06-harms.png)

### Issue #86 · 7 · Case selection at a matched budget

| Policy | Astra requests | Standalone maximum | Bundles under common ceiling | Actual Astra spend at ceiling | Errors under ceiling |
|---|---:|---:|---:|---:|---:|
| E · Broad replacement | 225 | $1.588289 | 75 | $1.127240 | 169 |
| R · Uniform random | 225 | $1.596097 | 74 | $1.119920 | 153 |
| P · Narrow + random | 225 | $1.591913 | 74 | $1.116384 | 151 |

The common extra ceiling was $1.127240. Each route followed its frozen priority until the next bundle would exceed that amount. The comparison uses known token costs after inference. It is a spending sensitivity analysis, conditional on this particular sample and permutation. [Common-cost replay](replay-cost.csv)

On the 47 cases unique to each route, E recovered 18 targets and R recovered 35. But R missed eight targets B had recovered. P kept all 14 B recoveries and found 40 more. This comparison used one random allocation.

**Why total errors alone are insufficient.** In the observed narrow subset, B recovered 14 supported targets. R covered six, leaving eight of B’s correct recoveries unanswered. R gained 46 correct answers elsewhere, for a net 38 fewer errors. P kept all 14 and gained 40. No new false approvals occurred under E, R or P relative to B. These are descriptive decompositions using the [narrow subset and group totals](groups.csv). The controls used a single common permutation, so this result does not settle which policy would win after rerandomization.

![Figure 7. Random control and spending sensitivity](07-controls.png)

### Issue #86 · 8 · Why the policies differ

Of 61 broad conflicts outside the narrow rule, strict Astra recovered **21 targets** and introduced **0 false approvals**. E versus N holds the strict Astra rule constant, changing the route width. N versus D changes whether Astra can choose either box. D versus C isolates a marked veto on the narrower alternatives.

All 21 extra recoveries came from the 61 broad conflicts outside the narrow rule. Requiring a marked Astra check lost seven of the 42 targets recovered by its unmarked point alone. Neither rule added a false approval here.

F and U use unmarked points on the same Luna-selected broad cases. This isolates observed point behavior on that subset. Luna also created the subset, so the comparison cannot establish global model superiority. E and U test what the marked check does on the broader route. The controls share evidence and their errors can be correlated.

![Figure 8. Wider coverage and model checks](08-components.png)

### Issue #86 · 9 · All 21 paired comparisons

| First minus second | Δ errors | Δ pp | 95% interval, pp | 97.5% interval, pp | Photos improved | Photos worse |
|---|---:|---:|---:|---:|---:|---:|
| B-A | -14 | −0.502 | [−0.789, −0.251] | [−0.824, −0.215] | 14 | 0 |
| C-B | 0 | 0.000 | [0.000, 0.000] | [0.000, 0.000] | 0 | 0 |
| D-B | 0 | 0.000 | [0.000, 0.000] | [0.000, 0.000] | 0 | 0 |
| D-C | 0 | 0.000 | [0.000, 0.000] | [0.000, 0.000] | 0 | 0 |
| E-A | -35 | −1.254 | [−1.649, −0.860] | [−1.720, −0.824] | 35 | 0 |
| E-B | -21 | −0.753 | [−1.075, −0.466] | [−1.147, −0.430] | 21 | 0 |
| E-C | -21 | −0.753 | [−1.075, −0.466] | [−1.147, −0.430] | 21 | 0 |
| E-D | -21 | −0.753 | [−1.075, −0.466] | [−1.147, −0.430] | 21 | 0 |
| E-F | -21 | −0.753 | [−1.075, −0.466] | [−1.147, −0.430] | 21 | 0 |
| E-N | -21 | −0.753 | [−1.075, −0.466] | [−1.147, −0.430] | 21 | 0 |
| E-P | 19 | +0.681 | [+0.251, +1.111] | [+0.179, +1.183] | 10 | 29 |
| E-R | 17 | +0.609 | [+0.108, +1.147] | [+0.036, +1.219] | 18 | 34 |
| E-U | 7 | +0.251 | [+0.072, +0.466] | [+0.072, +0.502] | 0 | 7 |
| F-A | -14 | −0.502 | [−0.789, −0.251] | [−0.824, −0.215] | 15 | 1 |
| N-A | -14 | −0.502 | [−0.789, −0.251] | [−0.824, −0.215] | 14 | 0 |
| N-B | 0 | 0.000 | [0.000, 0.000] | [0.000, 0.000] | 0 | 0 |
| N-D | 0 | 0.000 | [0.000, 0.000] | [0.000, 0.000] | 0 | 0 |
| P-A | -54 | −1.935 | [−2.437, −1.470] | [−2.509, −1.398] | 53 | 0 |
| R-A | -52 | −1.864 | [−2.366, −1.362] | [−2.437, −1.326] | 50 | 0 |
| U-A | -42 | −1.505 | [−1.935, −1.075] | [−2.007, −1.039] | 42 | 0 |
| U-F | -28 | −1.004 | [−1.362, −0.645] | [−1.434, −0.609] | 28 | 0 |

The first policy has fewer errors if the change is negative. Only E minus B determines the prospective effectiveness result. The other intervals are descriptive and do not confer separate claims after selection. Bootstrap intervals condition on this assignment and realized model calls. [Draw counts](bootstrap.csv) · [Anonymous photo vectors](photo-counts.csv)

![Figure 9. Paired intervals and direction](09-contrasts.png)

### Issue #86 · 10 · Source, wording and visibility

| Subset | Photos | Prompts | Broad | Narrow | B errors | E errors | Δ pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| area=large | 413 | 1239 | 65 | 13 | 170 | 154 | −0.646 |
| area=small | 52 | 156 | 10 | 1 | 20 | 15 | −1.603 |
| cohort=edge | 285 | 855 | 52 | 12 | 144 | 130 | −0.819 |
| cohort=interior | 180 | 540 | 23 | 2 | 46 | 39 | −0.648 |
| domain=other | 219 | 657 | 30 | 6 | 87 | 80 | −0.533 |
| domain=structures | 206 | 618 | 38 | 7 | 83 | 73 | −0.809 |
| domain=trees | 40 | 120 | 7 | 1 | 20 | 16 | −1.667 |
| kind=absent | 41 | 41 | 1 | 0 | 3 | 3 | 0.000 |
| kind=ambiguous | 411 | 411 | 20 | 0 | 44 | 44 | 0.000 |
| kind=category | 13 | 26 | 1 | 0 | 2 | 1 | −1.923 |
| kind=contradiction | 13 | 13 | 0 | 0 | 1 | 1 | 0.000 |
| kind=horizontal | 406 | 803 | 49 | 14 | 127 | 109 | −1.121 |
| kind=size | 10 | 10 | 0 | 0 | 1 | 1 | 0.000 |
| kind=vertical | 46 | 91 | 4 | 0 | 12 | 10 | −1.099 |
| mode=diff | 13 | 39 | 1 | 0 | 3 | 2 | −1.282 |
| mode=extreme | 354 | 1062 | 69 | 13 | 151 | 132 | −0.895 |
| mode=pair | 98 | 294 | 5 | 1 | 36 | 35 | −0.170 |
| occlusion=False | 121 | 363 | 14 | 1 | 40 | 36 | −0.551 |
| occlusion=True | 344 | 1032 | 61 | 13 | 150 | 133 | −0.824 |
| part=test | 32 | 96 | 1 | 0 | 13 | 13 | 0.000 |
| part=train | 425 | 1275 | 74 | 14 | 177 | 156 | −0.824 |
| part=validation | 8 | 24 | 0 | 0 | 0 | 0 | 0.000 |
| supplement=False | 379 | 1137 | 72 | 14 | 167 | 147 | −0.880 |
| supplement=True | 86 | 258 | 3 | 0 | 23 | 22 | −0.194 |

The 21 additional recoveries all came from training-split photos. Only one of the 40 validation or test photos had a broad conflict. Spatial wording made up 894 of 930 supported prompts. We have no new human ratings. These subgroups overlap. The area flag uses 2% of the frame for the smaller box. Descriptive domains group records by their first annotated category. [All group counts, including errors by policy](groups.csv)

![Figure 10. Sources, scene types and expression groups](10-subgroups.png)

### Issue #86 · 11 · Dependence, missing outcomes and false-approval penalties

Leaving out any one photograph gives an E-minus-B range of [−0.754, −0.718] pp. Removing each expression with all its photographs gives [−0.812, −0.665] pp. A shared expression connects up to 59 photos directly. The largest transitive group contains 73 of 465 photographs. Dropping a connected group gives [−0.814, −0.638] pp. Repeated phrases and shared model biases can weaken independence assumptions. [Dependence checks](sensitivity.csv)

0 expressions on 0 photos were affected by unavailable evidence or missing route coverage. The 465 complete photographs give −0.753 pp. Holding routing fixed and allowing up to four errors of movement per affected expression gives [−0.753, −0.753] pp. No unavailable answer was imputed or reissued.

| False-approval penalty | A | B | C | D | N | E | R | P | F | U |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1× | 204 | 190 | 190 | 190 | 190 | 169 | 152 | 150 | 190 | 162 |
| 2× | 252 | 238 | 238 | 238 | 238 | 217 | 200 | 198 | 239 | 210 |
| 5× | 396 | 382 | 382 | 382 | 382 | 361 | 344 | 342 | 386 | 354 |
| 10× | 636 | 622 | 622 | 622 | 622 | 601 | 584 | 582 | 631 | 594 |

One unit per missed target throughout. Only the first row is registered for the primary comparison. [Error weights](tradeoffs.csv)

![Figure 11. Repeated language and asymmetric error costs](11-sensitivity.png)

### Issue #86 · 12 · Shared expenditure and standalone economics

| Rule | Astra calls / planned | Total exposure | Increment over A |
|---|---:|---:|---:|
| A · Strict Luna | 0 / 0 | $0.461049 | $0.000000 |
| B · Two-point Luna | 0 / 0 | $0.461049 | $0.000000 |
| C · Astra point veto | 14 / 14 | $0.535777 | $0.074728 |
| D · Astra point + Verify | 42 / 42 | $0.668633 | $0.207584 |
| N · Narrow replacement | 42 / 42 | $0.668633 | $0.207584 |
| E · Broad replacement | 225 / 225 | $1.588289 | $1.127240 |
| R · Uniform random | 225 / 225 | $1.596097 | $1.135048 |
| P · Narrow + random | 225 / 225 | $1.591913 | $1.130864 |
| F · Luna point only | 0 / 0 | $0.461049 | $0.000000 |
| U · Astra point only | 75 / 75 | $0.867169 | $0.406120 |

R shares 28 three-call bundles with E, avoiding $0.424024 at actual usage. The padded arm adds no unique request. Each shared receipt is charged once across the study and can enter multiple standalone estimates. Summing the estimates would count the same requests repeatedly.

Broad Astra spent $1.12724 beyond B for 21 fewer errors, about **$0.0537 per additional error avoided** on this panel. The point-only Astra control cost $0.86717 and made 162 errors. Narrow plus random cost $1.59191 and made 150. These differences are exploratory. The additional marked checks may trade recovery for protection against errors absent from this small sample.

![Figure 12. Standalone expense and shared requests](12-spending.png)

### Issue #86 · 13 · Receipt integrity, delivery and cost guard

Between 08:17:46 UTC and 08:41:45 UTC, the runner recorded 5,946 unique request attempts. The token-based price on settled receipts was $2.299313 with $0.000000 held as the worst-case debit for unavailable evidence. Peak exposure including simultaneous reservations reached $2.878985. No duplicate paid attempts were found.

| Stage | Attempts | Settled | Ties | Input tokens | Output tokens | p50 ms | p95 ms | Confirmed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Luna first point | 1395 | 1395 | 0 | 763595 | 152157 | 1199 | 2447 | $0.152438 |
| Luna second point | 1395 | 1395 | 0 | 787310 | 159000 | 1324 | 2674 | $0.158231 |
| Luna marked | 2790 | 2790 | 17 | 1503798 | 0 | 313.0 | 451 | $0.150380 |
| Astra point | 122 | 122 | 0 | 69351 | 2720 | 2004.5 | 2660 | $0.663608 |
| Astra marked | 244 | 244 | 0 | 130162 | 3334 | 1756.5 | 2324 | $1.174656 |

All 5,946 requests settled. Seventeen exact Luna ties were priced and left unresolved as decisions. No reply was lost or repeated. All 122 unique bundles were covered. The price is based on usage receipts and excludes infrastructure and taxes.

The models returned by the API were `gpt-6-luna`, `gpt-6.3-astra`. [Standard pricing](https://developers.openai.com/api/docs/pricing) uses distinct input, cached input, cache-write and output charges. [Luna Decisions](https://openai.com/index/decisions-api/) bills marked judgments on inputs only. Each other request uses Responses with low reasoning effort and storage disabled. No Describe requests. The totals exclude host charges, taxes and AI agent work. They are usage estimates, separate from the provider invoice. [Stage accounting](api-use.csv)

![Figure 13. API responses, delivery and integrity](13-integrity.png)

### Issue #86 · 14 · Decision and next steps

| Requirement | Observed | Required | Status |
|---|---:|---:|---:|
| Paired 97.5th percentile | −0.466 pp | below −0.20 pp | Met |
| New false approval upper bound | 0.790% | below 0.50% | **Unmet** |
| Lost target upper bound | 0.790% | below 0.50% | **Unmet** |
| Delivery, spend and coverage | Complete | Complete | Met |

**No promotion.** Test routing among eligible abstentions on fresh, independently described photographs. Use multiple frozen random draws and compare point-only checks with marked checks. Keep the 0.50% limits, production defaults and training hold.

**Planning only.** For a new cohort, the following calculations assume independent photographs with the stated event probability. They give the first sample size at which there is at least a 90% chance of clearing one upper risk bound. If both events have those marginal probabilities, a union bound gives at least an 80% chance of clearing both. The effectiveness test and delivery requirements need separate planning.

| Assumed rate for one harm | Independent fresh photos | Largest passing event count | Pass chance for that harm |
|---|---:|---:|---:|
| 0.000% | 736 | 0 | 100.000% |
| 0.050% | 1443 | 2 | 96.323% |
| 0.100% | 2046 | 4 | 94.319% |
| 0.200% | 4188 | 12 | 91.659% |
| 0.300% | 10656 | 39 | 90.572% |

[Exact planning calculations](replication-planning.csv) · [Acceptance tests](criteria.csv). No follow-up expenditure or additional infrastructure was launched.

![Figure 14. Decisions and further validation](14-next.png)

### Issue #86 · Recommended sequence after this report

1. **Resolve the routing question with no new requests first.** Review the common and exclusive cases separately. We already verified the 28 common, 47 broad-only and 47 random-only cases. The public group table shows 17 of 20 supported targets recovered on the common prompts, 18 of 34 on broad-only prompts and 35 of 39 on random-only prompts. The latter two groups differ in both opportunity and recovery rate. Use these observed counts to preregister separate follow-up strata. The random control is uniform among eligible Luna abstentions only. The 75 broad and 75 random rechecks leave 72 of 194 eligible prompts without Astra evidence. Do not reconstruct unobserved predictions or treat those 72 as failures.
2. **Preregister a fresh routing comparison.** Keep two-point Luna as the baseline. Compare broad rechecks, uniform routing among eligible abstentions, and a rule that keeps the two-point corrections and spends the saved calls on other abstentions. Include the narrow-plus-random control. Freeze several seeds before seeing Astra. Compare equal numbers of calls and a common spending limit. If feasible, measure the entire eligible pool once and reuse its responses across every permutation. Separate the rerandomization uncertainty from whole-photo sampling uncertainty.
3. **Isolate the Verify step.** Compare point alone with point plus marked acceptance on the same assigned examples. Also vary whether Verify sees the first Luna point. Compare gross false approvals and losses on genuinely ambiguous and absent descriptions. The marked step blocked seven useful broad recoveries in this sample. Establish its safety value independently before removing it.
4. **Plan a safety and transfer cohort before requesting more compute.** Verify the rights and independence of a new photo pool. Increase validation/test coverage and use independently written, non-spatial descriptions. Do not pool these development observations into a new confirmation set. At an assumed 0.10% true rate for each harm, the planning calculation gives 2,046 fresh photos. At current unit rates the same workload mix would cost about $10.12 for both routes or $6.99 for Luna plus broad routing alone. Both are projections. Full-pool evaluation, additional prompts and different rates would change the budget. No funds were committed.
5. **Reassess the evidence with the team.** Report the full panel and held-out source results separately. Require the prespecified error reduction, both gross-harm margins and complete delivery on the fresh panel. If any condition fails, document it and retain the prior defaults. A passing API policy would still need a distinct private-data decision and the frozen-reader tests.

**Research dependencies.** [Issue #73](https://github.com/engichang1467/softwhere/issues/73) retains control over data release. [Issue #80](https://github.com/engichang1467/softwhere/issues/80) must establish the visual pathway with both frozen readers. [Issue #76](https://github.com/engichang1467/softwhere/issues/76) must independently test the shared-layout oracle on both readers before any [Issue #77 training](https://github.com/engichang1467/softwhere/issues/77). [Issue #74 replay](https://github.com/engichang1467/softwhere/issues/74) remains a separate hold. No production defaults changed.

### Issue #86 · 15 · Independent verification

All five agents reviewed design, public-image eligibility and interpretation. Sagan checked statistics, Hegel routing, Descartes accounting, Carson language and sample limitations, and Planck progression criteria. A separately implemented scorer reproduced every arm and its cost. Public checks use only anonymous aggregates. The private study records retain the parsed model judgments, request membership, operational hashes, attribution and box mappings.

Run the following from a copy of the complete evidence directory with Python 3.11 or later. Only the standard library is required.

```bash
python3 verify.py
python3 routing.py
python3 five.py
python3 stats_broad.py
python3 future.py
```

[Independent check](audit.json) · [Routing implementation](routing.py) · [Statistical code](stats_broad.py) · [Verification code](verify.py) · [Preregistration copy](registration.md) · [Allocation copy](allocation.md)

Attribution and scope. [Open Images annotations](https://storage.googleapis.com/openimages/web/download_v7.html) by Google LLC and [Localized Narratives](https://google.github.io/localized-narratives/) by Pont-Tuset et al. are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Source records list [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) for individual photos, subject to the [release disclaimer](https://storage.googleapis.com/openimages/web/factsfigures_v7.html). We removed metadata, limited the long side to 640 pixels and marked one candidate at a time. No photographs, individual expressions, identifiers, or private ballots are distributed.
