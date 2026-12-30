## Issue #86 · Complete Astra coverage and offline routing across 20,000 seeds

**30 December 2026 · Carry Luna’s correct recoveries forward and test routing outside the conflict list. Training and the historical replay remain paused.**

We finished the remaining **72 bundles** on 61 previously enrolled photographs. Across all 194 eligible prompts, a wider search for useful recoveries beat spending the same quota on explicit conflict cases. The most promising strict rule targeted prompts **outside** that conflict list. This is exploratory development evidence and does not establish generalization or safety.

[12-page PDF](astra-routing-completion.pdf) · [Complete quota table](exact.csv) · [Analysis at 75](at-75.csv) · [All aggregate evidence](results.json) · [Checksums](SHA256SUMS.txt) · [Preregistration](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8215932547) · [Previous validation](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8215565630)

**Registered priority rule met.** H keeps the 14 two-point Luna corrections at no incremental cost, then selects 75 of the other 180 eligible prompts uniformly. H averages **145.83 errors** across 2,790 box decisions versus **169** under broad Astra (E). The H-minus-E expected difference was **−0.830 percentage points (pp)** with a paired whole-photo 95% interval **[−1.168, −0.496] pp**. The upper endpoint was below −0.20 pp. H cannot lose a B recovery by construction. This result selects a hypothesis for new data. It does not qualify a policy for release.

**Spending.** We projected $1.084877 before inference. All 216 calls settled for **$1.0782** against a separate $2.00 cap. No previous paid request was repeated. The combined panel cost is **$3.3775128**. All 20,000 schedules were generated offline.

### Issue #86 · 1 · What was new

The original study enrolled 465 Open Images photographs with 1,395 constructed prompts and two candidate boxes per prompt. The reference includes 930 supported targets and 1,860 incorrect candidates. Strict Luna approval (A) requires an explicitly accepted box and a unique unmarked point inside that same box. The fixed eligible pool contains 194 prompts on 148 photographs. In each, Luna returned a unique second point but no strict box survived.

The first Astra wave covered the union of two assignments of 75 prompts with 28 overlaps. That left 194 − 122 = 72. We verified those 72 identities and all 216 intended request bodies against the parent receipts, then registered the rules before issuing new calls. All new prompts were outside the broad conflict set.

| Wave | Prompts | Photos | Supported | Recovered | Unsupported | False approvals | Abstained | Supported recovery |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| First assignment | 122 | 107 | 93 | 70 | 29 | 0 | 52 | 75.3% |
| New complement | 72 | 61 | 57 | 51 | 15 | 1 | 20 | 89.5% |
| Total | 194 | 148 | 150 | 121 | 44 | 1 | 72 | 80.7% |

Of the 61 photographs in the new wave, 20 also occurred in the original Astra wave. Their 22 additional prompts recovered 14 of 16 supported targets. The remaining 50 prompts from 41 photos recovered 37 of 41. The one new false approval was on an ambiguous prompt. Across all 72, strict Astra restored 51 targets, made one false approval and abstained 20 times. No ground truth was inferred from model agreement.

![Figure 1. The 194-prompt pool and the 72 new measurements](01-pool.png)

### Issue #86 · 2 · Frozen policies and the role of the prior

B preserves A and restores a rejected alternative when both Luna points fall in it and the marked results explicitly endorse the competing box and reject that alternative. The 14 observed corrections all happened to be correct here. A deployment cannot know that in advance. A strict Astra bundle comprises an unmarked location and two separately marked checks, one box per request. Both marked checks see the first Luna point. A point-only action accepts only the box containing the unique point.

| Rule | Allocation at 75 slots |
|---|---:|
| A · Strict Luna | Strict Luna only. No Astra expense. 204 errors. |
| B · Keep corrections | Keep the narrow Luna recoveries. No extra calls. 190 errors. |
| E · Broad conflict | All 14 narrow and 61 additional broad conflicts, with strict Astra. |
| R · Uniform all | 75 prompts uniformly from all 194. It can miss narrow recoveries. |
| P · Narrow + random | Recheck the 14 narrow cases, then sample 61 of 180. |
| H · Keep + random | Keep B for free, then sample 75 of the remaining 180. Primary. |
| J · Conflict first | Keep B, recheck all 61 remaining conflicts, then 14 outside. |
| O · Outside first | Keep B, then sample 75 outside the broad list. |
| U · Keep + point | H’s same 75 prompts with only the unmarked Astra location. |

A slot is one prompt. Each strict route uses three requests per slot. Point-only U uses one. All strict policies use the same observed bundles wherever their choices overlap. Only the 72 new bundles incurred additional provider expenditure.

![Figure 2. Routing rules at 75 additional prompts](02-rules.png)

### Issue #86 · 3 · Where the useful recoveries were

| Region | Prompts | Supported | Correct | Hit rate | False / unsupported | Net gain per slot |
|---|---:|---:|---:|---:|---:|---:|
| Narrow, already correct | 14 | 14 | 14 | 100.0% | 0 / 0 | 1.000 |
| Other conflicts | 61 | 40 | 21 | 52.5% | 0 / 21 | 0.344 |
| Outside broad | 119 | 96 | 86 | 89.6% | 1 / 23 | 0.714 |
| Earlier outside | 47 | 39 | 35 | 89.7% | 0 / 8 | 0.745 |
| New outside | 72 | 57 | 51 | 89.5% | 1 / 15 | 0.694 |

**The complement corroborated the earlier outside-group recovery rate.** The prior outside sample recovered 35/39 supported targets (89.7%). The remaining 72 prompts recovered 51/57 (89.5%). Together that gives 86/96 (89.6%) outside broad conflicts versus 21/40 (52.5%) among the other broad conflicts. The outside group has both a larger share of supported targets and a higher recovery rate among supported targets.

The 14 narrow cases add zero benefit relative to B when rechecked. Reallocating those 14 slots to outside prompts saves 10 errors on average (J versus E). Sampling uniformly across the 180 residual prompts saves a further 13.17 expected errors (H versus J). Spending all 75 slots outside the conflict list improves the expectation by another 9.40 errors (O versus H), with more exposure to the one false approval.

![Figure 3. Yield inside and outside the conflict list](03-recovery.png)

### Issue #86 · 4 · Exact distributions and the earlier draws

| Policy | Exact errors | 20k mean | Central 95% of assignments | P(beat E) | New false, mean | P(any new false) | Astra USD, mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| E · Broad conflict | 169.000 | 169.000 | 169–169 | — | 0.000 | 0.00% | $1.12724 |
| R · Uniform all | 157.608 | 157.623 | 151–164 | 99.937% | 0.387 | 38.66% | $1.12750 |
| P · Narrow + random | 154.078 | 154.074 | 148–160 | >99.999% | 0.339 | 33.89% | $1.12559 |
| H · Keep + random | 145.833 | 145.840 | 139–152 | >99.999% | 0.417 | 41.67% | $1.12870 |
| J · Conflict first | 159.000 | 158.981 | 156–162 | >99.999% | 0.118 | 11.76% | $1.13015 |
| O · Outside first | 136.429 | 136.405 | 132–141 | 100.000% | 0.630 | 63.03% | $1.12766 |
| U · Keep + point | 142.917 | 142.910 | 136–149 | >99.999% | 0.833 | 66.11% | $0.40820 |

Exact errors may be fractional because they average over all permitted allocations without replacement. The cost column is the exact mean extra Astra expense. The common Luna pass costs $0.4610488 separately. The probability of any new false approval describes schedules selecting at least one observed harmful prompt. It is **not** a risk per new photograph.

R obtained 152 errors or fewer in **6.386%** of all allocations. P obtained 150 or fewer in **13.128%**. Both previous draws were favorable. The apparent gains shrink on averaging but persist against E. Uniform R omits an expected 8.59 previously correct B recoveries per draw. H, J, O and U retain them in every draw.

For a stratum of N prompts with K sampled, expected net recovery equals K/N times the sum of its gains. Restored targets contribute +1, incorrect approvals −1 and abstentions zero. We multiplied the numbers of possible selections from each gain class, then convolved across strata. This yields the exact error distribution independently of simulation. The public [probabilities](probabilities.csv) and [joint response counts](transitions.csv) support direct checks.

![Figure 4. Exact allocation distributions and the previous draws](04-allocation.png)

### Issue #86 · 5 · Assignment variation and photograph uncertainty

The 139–152 interval for H describes alternative 75-slot schedules on the observed responses. It does not estimate transfer to other photographs. H beat E in all 20,000 simulated draws, although rare draws in the exact distribution can tie or lose. The exact mean is 145.833 and the Monte Carlo mean is 145.840.

For paired photo inference we weighted each non-narrow strict gain by 75/180 for H and by its actual inclusion for E. Both retain the same narrow corrections. We then resampled whole photos, all six decisions together, 20,000 times within original source and boundary strata using seed 42. We held the policy inclusion probabilities fixed.

| Sensitivity | Units | Largest group | Lowest Δ pp | Highest Δ pp |
|---|---:|---:|---:|---:|
| connected | 83 | 73 | −0.921 | −0.772 |
| photo | 465 | 1 | −0.853 | −0.802 |
| wording | 411 | 59 | −0.899 | −0.788 |

The effect stayed negative after removing any one whole photo, any repeated expression with all its photos, or any connected wording group. Repeated prompts and shared model priors still restrict external inference. [Photo effect histogram](photo-histogram.csv) · [Bootstrap frequencies](bootstrap.csv) · [Deletion checks](sensitivity.csv)

![Figure 5. Primary effect and photo-level uncertainty](05-primary.png)

### Issue #86 · 6 · What happens as the budget changes?

| Astra slots | R | P | H | J | O | U |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 204.00 | 204.00 | 190.00 | 190.00 | 190.00 | 190.00 |
| 14 | 195.34 | 190.00 | 181.76 | 185.18 | 180.00 | 181.21 |
| 30 | 185.44 | 180.58 | 172.33 | 179.67 | 168.57 | 171.17 |
| 45 | 176.16 | 171.74 | 163.50 | 174.51 | 157.86 | 161.75 |
| 61 | 166.27 | 162.32 | 154.08 | 169.00 | 146.43 | 151.71 |
| 75 | 157.61 | 154.08 | 145.83 | 159.00 | 136.43 | 142.92 |
| 90 | 148.33 | 145.24 | 137.00 | 148.29 | 125.71 | 133.50 |
| 119 | 130.39 | 128.17 | 119.92 | 127.57 | 105.00 | 115.29 |
| 150 | 111.22 | 109.91 | 101.67 | 105.43 | 94.33 | 95.83 |
| 180 | 92.66 | 92.24 | 84.00 | 84.00 | 84.00 | 77.00 |
| 194 | 84.00 | 84.00 | — | — | — | — |

At 61 slots J can recheck all additional broad conflicts. It yields 169 errors, the same as E at 75 because the first 14 E checks reconfirmed the B recoveries. At the same 61 slots, H averages 154.08 errors. Keeping B leaves 180 eligible slots. At 194 slots only R and P are defined. The E reference remains fixed at 75. [All 63 defined combinations](exact.csv)

![Figure 6. Errors as the routing quota increases](06-curve.png)

### Issue #86 · 7 · Common spending ceiling

| Rule | Mean prompts | Mean extra USD | Mean errors | Central 95% range | Mean new false | Mean B losses |
|---|---:|---:|---:|---:|---:|---:|
| E | 75 | $1.12724 | 169.00 | 169–169 | 0 | 0 |
| R | 74.49 | $1.11971 | 157.94 | 151.00–165.00 | 0.377 | 8.626 |
| P | 74.63 | $1.11995 | 154.29 | 148.00–161.00 | 0.330 | 0.000 |
| H | 74.40 | $1.11961 | 146.19 | 140.00–153.00 | 0.406 | 0.000 |
| J | 74.19 | $1.11785 | 159.56 | 157.00–163.00 | 0.107 | 0.000 |
| O | 74.47 | $1.11955 | 136.79 | 132.00–142.00 | 0.616 | 0.000 |
| U | 180.00 | $0.97967 | 77.00 | 77.00–77.00 | 2.000 | 0.000 |

Each route used the longest affordable prefix in that seed under $1.127240, stopping before the next bundle would exceed the ceiling. No skipped cases. This is an offline replay using realized costs, so it cannot guarantee prospective pricing. Expected costs at 75 come from exact inclusion probabilities. Common-ceiling values are empirical averages across schedules.

At 75 slots, H spends $1.128700 beyond B and avoids 44.167 expected errors, about **$0.02556 per avoided error**. E spends $1.127240 to avoid 21, about **$0.05368 per avoided error**. The comparison excludes the common Luna stage. O has the lowest strict-rule mean at 75, with a 75/119 probability of selecting the one observed false approval. [Full matched-price sensitivity](matched-price.csv)

![Figure 7. Quality at matched Astra expenditure](07-ceiling.png)

### Issue #86 · 8 · How much protection did Verify provide?

| Group | Point correct | Strict correct | Point false | Strict false | Targets vetoed | False approvals prevented |
|---|---:|---:|---:|---:|---:|---:|
| Additional conflicts | 28 | 21 | 0 | 0 | 7 | 0 |
| Outside conflicts | 87 | 86 | 2 | 1 | 1 | 1 |
| All 180 remaining | 115 | 107 | 2 | 1 | 8 | 1 |
| Previously unmeasured 72 | 51 | 51 | 1 | 1 | 0 | 0 |

On all 180 remaining prompts, B plus unmarked points costs $0.979672 beyond Luna. It recovers 115 supported targets but introduces two false approvals, yielding 190 − 115 + 2 = **77 errors**. Full strict verification costs $2.708880 beyond Luna, recovering 107 while adding one false approval for **84 errors**. The full strict option exceeds the matched ceiling and is included only as a control.

All eight lost supported answers used horizontal wording. The one false approval prevented by Verify concerned an absent class. The false approval that survived was an ambiguous description in the new wave. If a missed target costs one unit, the two complete policies tie when a false approval costs eight units. This post hoc sensitivity relies on just one prevented approval and cannot be used to relax the safety rules.

At 75 slots, H can add the one observed false approval if it is drawn, which has probability 75/180 = 41.67%. O includes it with probability 75/119 = 63.03%. U can include either of two false approvals and has a 66.11% chance of including at least one. These are schedule-level probabilities on a fixed set. Underlying harmful cases are too rare to estimate fresh-data risk reliably.

![Figure 8. Point-only versus strict verification](08-verification.png)

### Issue #86 · 9 · Coverage, spending and independent reconstruction

| Astra stage | Requests | Input | Output | Reasoning | USD |
|---|---:|---:|---:|---:|---:|
| new_location | 72 | 40794 | 1611 | 83 | $0.390792 |
| new_marked | 144 | 76556 | 1874 | 64 | $0.687408 |
| prior_location | 122 | 69351 | 2720 | 136 | $0.663608 |
| prior_marked | 244 | 130162 | 3334 | 257 | $1.174656 |

The incremental charge was **$1.0782**, with **$0.9218** of the authorized ceiling unused. Maximum concurrent exposure was $1.4318. All earlier records remained unchanged. The two studies together cover 5,580 Luna and 582 Astra calls. The 17 earlier exact Luna ties retain their original status. No additional billable call failed or was retried.

The 72 bundles reused the same [standard Astra pricing](https://developers.openai.com/api/docs/pricing), unmarked prompt, one marked box per Verify request and first Luna point as prior. No new Luna calls, Describe calls, GPU or TPU runs were needed. All paid attempts used the existing SoftWhere project key. The usage arithmetic excludes infrastructure, agent work and taxes. It does not establish the final account invoice. [Stage costs](costs.csv) · [Receipt checks](receipt-audit.json)

![Figure 9. Usage, no-repeat audit and spending limits](09-receipts.png)

### Issue #86 · 10 · Subgroups, supporting evidence and limits

| Remaining prompts | Cases | Supported | Correct | Unsupported | False | Net gain per case |
|---|---:|---:|---:|---:|---:|---:|
| new_cohort=edge | 61 | 48 | 44 | 13 | 1 | 0.705 |
| new_cohort=interior | 11 | 9 | 7 | 2 | 0 | 0.636 |
| new_kind=absent | 4 | 0 | 0 | 4 | 0 | 0.000 |
| new_kind=ambiguous | 11 | 0 | 0 | 11 | 1 | −0.091 |
| new_kind=horizontal | 54 | 54 | 48 | 0 | 0 | 0.889 |
| new_kind=size | 1 | 1 | 1 | 0 | 0 | 1.000 |
| new_kind=vertical | 2 | 2 | 2 | 0 | 0 | 1.000 |
| new_mode=extreme | 62 | 49 | 44 | 13 | 1 | 0.694 |
| new_mode=pair | 10 | 8 | 7 | 2 | 0 | 0.700 |
| new_occlusion=False | 9 | 7 | 7 | 2 | 0 | 0.778 |
| new_occlusion=True | 63 | 50 | 44 | 13 | 1 | 0.683 |
| new_part=test | 6 | 4 | 4 | 2 | 0 | 0.667 |
| new_part=train | 66 | 53 | 47 | 13 | 1 | 0.697 |
| new_supplement=False | 66 | 53 | 47 | 13 | 1 | 0.697 |
| new_supplement=True | 6 | 4 | 4 | 2 | 0 | 0.667 |

The group rows overlap. Among the 72 newly measured prompts, 66 came from the source training split, 62 used scenes with multiple objects of the same class, and 63 carried an occlusion flag. All full-pool subgroup counts, conditional rates and costs are in the [group table](groups.csv). This public Open Images set uses human object annotations with constructed questions and two visual screening passes by AI agents. It cannot establish human review agreement, natural referring-expression transfer or trained TextAware accuracy.

### Issue #86 · 11 · Decisions and next experiment

**Prioritize H as registered.** Also carry O as the strongest strict challenger and U as the low-cost challenger. O is an especially interesting exploratory result because the 72 unmeasured prompts all belonged to the nonconflict group. Its superiority must be checked on a completely disjoint cohort.

1. **Freeze an independent comparison.** Compare H versus outside-first O, crossed with point-only and strict marked checking. Include B and E. Preserve the existing two-point correction rule, including any mistakes it makes on fresh data. Fix the routing quotas, common cost ceilings, paired contrasts and harm penalties before outcomes. Account for multiple comparisons.
2. **Recruit disjoint photographs and references.** Use independently written spatial and non-spatial descriptions with clear counterexamples, novel source profiles, absent classes, and genuine ambiguity. Check licensing, near duplicates and the role of the shared Luna prior. Preserve the private roster for its authorized purpose.
3. **Power safety separately.** Keep both one-sided 97.5% upper risk limits below 0.50%. Even zero events on 465 photos leaves 0.790%. At least 736 independent photos are required with no events. Under a 0.10% event-rate assumption, [prior planning](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8215565630) gives 2,046 for at least 90% probability of passing a single risk check. Recalculate the size and price for the new design before launch.
4. **Preserve the gates.** [Issue #73](https://github.com/engichang1467/softwhere/issues/73) retains responsibility for data release. [Issue #80](https://github.com/engichang1467/softwhere/issues/80) must validate both frozen readers, followed by the shared-layout oracle for [Issue #76](https://github.com/engichang1467/softwhere/issues/76). [Issue #77 training](https://github.com/engichang1467/softwhere/issues/77) and [Issue #74 replay](https://github.com/engichang1467/softwhere/issues/74) remain paused. No defaults, model weights or private access rules were changed.

![Figure 10. What to confirm on a fresh panel](10-decisions.png)

### Issue #86 · 12 · Reproduction and release verification

For seeds 0–19,999 we sorted each blinded ID by the registered SHA-256 priority and retained relative order across every eligible subsequence. Only the same underlying observed responses change assignment across policies. We ran two offline implementations, one vectorized and one scalar. Both verified the assignment counts, error distributions at 75, all quota means and matched-cost totals. The separate analytic distribution check passed all 63 combinations. [Seed frequencies](observed-seed-frequencies.csv) · [Paired seed contrasts](paired-seeds.csv) · [Independent validation](reconstruction.json)

| First minus second | Mean Δ errors | First better | Tied | First worse |
|---|---:|---:|---:|---:|
| H-B | −44.160 | 20000 | 0 | 0 |
| H-E | −23.160 | 20000 | 0 | 0 |
| H-J | −13.141 | 19999 | 1 | 0 |
| H-O | 9.434 | 7 | 21 | 19972 |
| H-P | −8.235 | 20000 | 0 | 0 |
| H-R | −11.784 | 20000 | 0 | 0 |
| H-U | 2.930 | 94 | 768 | 19138 |
| J-E | −10.019 | 20000 | 0 | 0 |
| O-E | −32.595 | 20000 | 0 | 0 |
| O-J | −22.576 | 20000 | 0 | 0 |
| P-E | −14.926 | 19999 | 1 | 0 |
| P-R | −3.549 | 19696 | 304 | 0 |
| R-E | −11.377 | 19990 | 6 | 4 |
| U-B | −47.090 | 20000 | 0 | 0 |

The five-agent review covered paired inference, routing mechanics, API cost and recovery, cohort bias and independent interpretation. Individual prompts, photo and provider identifiers, charge ledger and operational checksums stay private. The public histograms allow exact allocation probabilities, bootstrap intervals and aggregate spending to be checked. Exact private seed assignments need access to the restricted records.

From a complete local copy of this evidence directory, using Python 3.11 or later and only the standard library, run the following checks.

```bash
python3 verify.py
python3 inference.py
```

[Frozen registration](registration.md) · [Allocation and statistical code](inference.py) · [Public verification](verify.py). [Open Images](https://storage.googleapis.com/openimages/web/factsfigures_v7.html) annotations by Google LLC are licensed under CC BY 4.0. Individual images are listed under CC BY 2.0 subject to the source disclaimer. All media, source attribution and modification records remain restricted.
