## Issue #86 · Offline false-approval audit and abstention test

**30 December 2026 · Do not adopt the joint rule. Training remains paused.**

The [preregistered comparison](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8219936902) prevented **4 false approvals** while withholding **65 correct targets**. At full marked coverage, errors rose from 304 to 365 out of 12,276 candidate decisions. The paired change was **+0.497 percentage points** (nominal 95% interval +0.367 to +0.635). Every limited-budget arm deteriorated too. All three primary conditions failed.

**[12-page report](softwhere-abstention-audit.pdf)** · [All 102 baseline and veto rows](policy-metrics.csv) · [Error strata and observed signals](error-groups.csv) · [Sensitivity](deletions.csv) · [Aggregate bootstrap data](aggregate.json) · [Policies](policies.py) · [Verification](verify.py) · [SHA-256 checksums](SHA256SUMS.txt)

[Parent 2×2 evidence](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8219546038) · [Earlier registration](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8217788085) · [Service gaps](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8217962546) · [Blinded allocation](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8218938066) · [Audit protocol](preregistration.md)

**Incremental API cost was $0.00.** The work reused existing evidence on 2,046 Open Images photos. The scripts ran on the existing host in a network-disabled process with the original SQLite ledger open read-only. No model calls, paid retries, fresh images, private annotations, training steps, deployment or historical replay. The parent outcomes were already known before registration. This study measures the effect of withholding recorded decisions on this panel. It cannot validate a new policy on unseen cases.

### Issue #86 · 1 · Trace every false approval to its source

Each photo contributes two prompts with a correct target and one prompt for which both boxes should be declined. This gives 6,138 prompts, 4,092 true targets, 8,184 incorrect alternatives and 12,276 offered boxes. Each miss and each wrong approval counts once. Abstaining after selecting the wrong box on a supported prompt removes one false approval but leaves a miss. Every rule can keep the originally chosen box or abstain. It cannot switch boxes or reuse vacated slots.

| Disjoint source | Correct approvals | False approvals | Neither box valid | Wrong alternative |
| --- | ---: | ---: | ---: | ---: |
| Strict Luna A | 3,631 | 170 | 162 | 8 |
| Two-point Luna overrides only | 42 | 6 | 5 | 1 |
| Marked Astra additions only | 300 | 9 | 9 | 0 |
| Full marked M total | 3,973 | 185 | 176 | 9 |

Strict Luna required an explicit acceptance of a marked box and a second unmarked point inside it. The override rule retained A and restored 48 additional boxes. The resulting B policy produced 3,673 correct and 176 false approvals. On the remaining 518 eligible requests, M used an Astra point and an explicit marked approval of the same box. The point-only alternative P added 309 correct and 17 false approvals. The nine marked errors are a subset of those 17.

**Strict Luna accounted for 170 of 185 false approvals, or 91.9%.** Even an infeasible rule with the answer key, restricted to the two recovery stages, could remove only 15 errors while preserving all correct targets. This is a ceiling on recovery-only changes.

![Figure 1. The three approval sources and the maximum recoverable error count](01-flow.png)

### Issue #86 · 2 · What happened to the six inherited Luna errors

Both Luna points landed in the same candidate in every override. Luna had marked that candidate as a mismatch while accepting its rival. All six errors and all 42 valid recoveries share this pattern. No Astra response exists on any of these 48 requests. A proposed Astra veto at this stage is unmeasured.

| Request | Correct | False | B3 prevented | B3 correct lost | B10 prevented | B10 correct lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ambiguous class | 0 | 2 | 0 | 0 | 1 | 0 |
| Absent object | 0 | 2 | 1 | 0 | 1 | 0 |
| Contradicted relation | 0 | 1 | 0 | 0 | 0 | 0 |
| Size comparison | 2 | 1 | 1 | 1 | 0 | 0 |
| Category | 4 | 0 | 0 | 2 | 0 | 0 |
| Horizontal relation | 28 | 0 | 0 | 11 | 0 | 3 |
| Vertical relation | 8 | 0 | 0 | 4 | 0 | 1 |
| Human phrase | 0 | 0 | 0 | 0 | 0 | 0 |

The B3 distance test caught one absent-object approval and the wrong alternative on a supported size prompt. B10 caught the other absent-object mistake and one ambiguous prompt. Their false removals were disjoint. The other ambiguous prompt and the contradicted relation passed all four selective override checks. B0 simply cancels the whole override stage.

![Figure 2. All six inherited errors by request type alongside their 42 correct comparators](02-inherited.png)

### Issue #86 · 3 · Five tests on Luna overrides

B3 limits separation to 3% of the image diagonal. B25 uses 25% of the proposed box diagonal. B10 requires both points to lie at least 10% inside each edge of the box along the corresponding axis. BV vetoes if the rival’s recorded acceptance probability is at least 0.80. B0 withholds all 48 overrides. The original thresholds were frozen before joining the scoring labels.

In every table, **F** counts wrong approvals prevented and **L** counts correct answers lost. A positive change means more errors. Veto precision is F divided by the number of withdrawals. Coverage counts retained answers as a percentage of all 6,138 prompts. The following comparisons use B alone as their baseline.

| Policy | F | L | Δ errors | Δ pp | Nominal 95% interval | Veto precision | Coverage | Photos losing a target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B3 · image distance | 2 | 18 | +16 | +0.130 | [+0.065, +0.204] | 10.00% | 62.38% | 18 |
| B25 · box distance | 0 | 4 | +4 | +0.033 | [+0.008, +0.065] | 0.00% | 62.64% | 4 |
| B10 · inset | 2 | 4 | +2 | +0.016 | [−0.024, +0.057] | 33.33% | 62.61% | 4 |
| BV · rival probability | 0 | 1 | +1 | +0.008 | [0.000, +0.024] | 0.00% | 62.69% | 1 |
| B0 · withhold all | 6 | 42 | +36 | +0.293 | [+0.187, +0.407] | 12.50% | 61.93% | 42 |

Originally 42 of the 48 overrides were correct (87.50%). Of 28 overrides retained by B3, 24 were correct (85.71%). B10 retained 38 correct out of 42 (90.48%) but added two net errors. B25 and BV removed no false approval. The rule that withheld every override sacrificed seven correct answers for each false approval prevented.

| Subgroup of B | Correct | Wrong | B3 prevented | B3 correct lost |
| --- | ---: | ---: | ---: | ---: |
| Train | 38 | 5 | 2 | 16 |
| Validation | 2 | 1 | 0 | 1 |
| Test | 2 | 0 | 0 | 1 |
| Both boxes at least 2% of area | 42 | 6 | 2 | 18 |
| Smaller box below 2% | 0 | 0 | 0 | 0 |
| Occlusion flagged | 22 | 4 | 1 | 10 |
| No occlusion flag | 20 | 2 | 1 | 8 |
| Boundary flag | 22 | 3 | 2 | 11 |
| Interior | 20 | 3 | 0 | 7 |
| Two manual boxes | 23 | 3 | 1 | 12 |
| Mixed provenance | 19 | 2 | 1 | 6 |
| Verified proposals | 0 | 1 | 0 | 0 |

Subgroups overlap. All 48 overrides occurred on different photographs with both boxes at least 2% of the photograph. These data say nothing about overrides on the small-box stratum. [All signal and subgroup counts](error-groups.csv) include accepted and competing verdicts, prior location, source, visibility, veto combinations and the original wording families.

![Figure 3. How the five Luna override checks trade false approvals against correct targets](03-distances.png)

### Issue #86 · 4 · Primary comparison against full marked verification

J applies B3 to the 48 Luna overrides and R3 to Astra additions. R3 requires the first Luna point, the second Luna point and Astra’s unmarked point to hit the same candidate. M also requires the original marked Astra approval. J retains every strict A approval.

| Policy | Hits | Misses | False approvals | Errors | Error rate | Coverage | Approval precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M · unchanged | 3,973 | 119 | 185 | 304 | 2.476% | 67.74% | 95.55% |
| M + J | 3,908 | 184 | 181 | 365 | 2.973% | 66.62% | 95.57% |

| Source | F | L | Errors added | False remaining |
| --- | ---: | ---: | ---: | ---: |
| Strict A | 0 | 0 | 0 | 170 |
| B overrides | 2 | 18 | 16 | 4 |
| Astra additions | 2 | 47 | 45 | 7 |
| Total | 4 | 65 | 61 | 181 |

Three prevented errors were unsupported requests. The fourth was the size comparison. J withdrew 69 approvals, only four of which were wrong. That gives **5.80% veto precision**. The 95.57% retained-approval precision answers a separate question. It excludes the correct targets that the rule sacrificed.

Four photos improved, 65 worsened and 1,977 tied. No photo experienced both a repair and a lost hit. The two-sided exact sign probability on the 69 discordant photos is 3.115 × 10⁻¹⁵, in the direction of deterioration. Eighteen of the 42 supported overrides were lost (42.86%, exact one-sided 97.5% upper bound 59.04%).

![Figure 4. Primary joint veto compared with unchanged full marked verification](04-joint.png)

### Issue #86 · 5 · When three points agree on an invalid answer

R1 requires the second Luna location to corroborate Astra. R2 vetoes only an explicit first Luna hit on the rival. R3 requires both Luna points in Astra’s candidate. R4 additionally requires an explicit marked Astra mismatch on the rival and is available only under marked verification. These tests leave B intact.

| Policy | F | L | Δ errors | Δ pp | Nominal 95% interval | Veto precision | Coverage | Photos losing a target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M + R1 | 1 | 40 | +39 | +0.318 | [+0.220, +0.424] | 2.44% | 67.07% | 40 |
| M + R2 | 0 | 1 | +1 | +0.008 | [0.000, +0.024] | 0.00% | 67.73% | 1 |
| M + R3 | 2 | 47 | +45 | +0.367 | [+0.261, +0.481] | 4.08% | 66.94% | 47 |
| M + R4 | 1 | 2 | +1 | +0.008 | [−0.016, +0.041] | 33.33% | 67.69% | 2 |

| Policy | F | L | Δ errors | Δ pp | Nominal 95% interval | Veto precision | Coverage | Photos losing a target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P + R1 | 4 | 45 | +41 | +0.334 | [+0.228, +0.448] | 8.16% | 67.22% | 44 |
| P + R2 | 0 | 1 | +1 | +0.008 | [0.000, +0.024] | 0.00% | 68.00% | 1 |
| P + R3 | 5 | 53 | +48 | +0.391 | [+0.269, +0.513] | 8.62% | 67.07% | 52 |

| Unsupported prompt | Marked false | Remain with R3 | Point-only false | Remain with R3 |
| --- | ---: | ---: | ---: | ---: |
| Ambiguous | 4 | 2 | 6 | 3 |
| Absent | 2 | 2 | 5 | 5 |
| Contradicted | 3 | 3 | 6 | 4 |

**Seven of nine marked false approvals survived three-point agreement.** That includes every marked absent-object and contradicted-relation case. R3 withheld 47 of the 300 correct marked additions. The point-only version left 12 of 17 false approvals while losing 53 of 309 correct additions. Both marked reviewers could see the original Luna location. Correlated errors remain plausible. These records do not establish that the prior caused any specific mistake.

![Figure 5. Cross-model agreement on supported and unsupported requests](05-residuals.png)

### Issue #86 · 6 · A secondary result at the strict Luna stage

A1 requires the first Luna location to corroborate the second. A2 requires an explicit mismatch on the rival. A3 requires the acceptance probability of the selected candidate to reach 0.80. A4 requires A1, A2 and A3. The table applies each to the same strict decisions inside M, leaving all other recorded actions and assignments unchanged.

| Policy | F | L | Δ errors | Δ pp | Nominal 95% interval | Veto precision | Coverage | Photos losing a target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 · point agreement | 61 | 28 | −33 | −0.269 | [−0.424, −0.114] | 68.54% | 66.29% | 26 |
| A2 · rival mismatch | 85 | 553 | +468 | +3.812 | [+3.413, +4.211] | 13.32% | 57.35% | 477 |
| A3 · score threshold | 100 | 2091 | +1991 | +16.219 | [+15.665, +16.773] | 4.56% | 32.05% | 1497 |
| A4 · all three | 143 | 2305 | +2162 | +17.612 | [+17.041, +18.182] | 5.84% | 27.86% | 1596 |

| First Luna location | Correct before | Wrong before | Wrong prevented | Correct lost | Net error change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Same box | 3603 | 109 | 0 | 0 | 0 |
| No unique point | 10 | 55 | 55 | 10 | −45 |
| Outside both boxes | 17 | 2 | 2 | 17 | +15 |
| Rival box | 1 | 4 | 4 | 1 | −3 |

A1 lowered full marked errors from 304 to 271. It prevented 60 unsupported approvals and one wrong alternative while withdrawing 28 correct answers on 26 photographs. One photograph experienced both a repair and a loss. The one-sided 97.5% upper bound on photographs losing a hit was 1.856%. A1 leaves 109 false strict approvals despite agreement. This secondary comparison does not qualify for promotion.

The **no-unique-point** subgroup is the strongest lead. Of its 65 strict approvals, 55 were wrong. In contrast, when the first location fell outside both boxes, 17 of 19 were correct. The former is a recorded model response. An unavailable API reply is a separate condition. Treat the subgroup as a hypothesis selected from the decomposition, with fresh validation required.

![Figure 6. Different consequences of the first Luna location under the A1 rule](06-strict.png)

### Issue #86 · 7 · Sensitivity to unequal costs of mistakes

If a false approval costs w times as much as withholding a correct answer, weighted excess errors equal L − wF. Negative favors abstention. A dash means that the denominator is zero. These penalties represent research preferences, independent of API expense.

| Veto in M | 1× | 2× | 5× | 10× | Break-even weight |
| --- | ---: | ---: | ---: | ---: | ---: |
| J | +61 | +57 | +45 | +25 | 16.25 |
| B3 | +16 | +14 | +8 | −2 | 9.00 |
| B25 | +4 | +4 | +4 | +4 | — |
| B10 | +2 | 0 | −6 | −16 | 2.00 |
| BV | +1 | +1 | +1 | +1 | — |
| B0 | +36 | +30 | +12 | −18 | 7.00 |
| R1 | +39 | +38 | +35 | +30 | 40.00 |
| R2 | +1 | +1 | +1 | +1 | — |
| R3 | +45 | +43 | +37 | +27 | 23.50 |
| R4 | +1 | 0 | −3 | −8 | 2.00 |
| A1 | −33 | −94 | −277 | −582 | 0.46 |
| A2 | +468 | +383 | +128 | −297 | 6.51 |
| A3 | +1991 | +1891 | +1591 | +1091 | 20.91 |
| A4 | +2162 | +2019 | +1590 | +875 | 16.12 |

The joint rule has weighted change 65 − 4w. Even at a tenfold penalty, it adds 25 weighted errors. Break-even would require 16.25×. B10 breaks even at 2× but fails to preserve four valid overrides. These quantities cannot supersede a gross-loss safeguard.

![Figure 7. Weighted costs and break-even values](07-penalties.png)

### Issue #86 · 8 · Original routing lists and full coverage

The four limited assignments use seed 42 and exactly 215 prompts each. H sampled uniformly. O prioritized unresolved prompts outside explicit conflicts. M required the marked check and P used the unmarked point only. Each before-and-after comparison uses identical inputs. The final two rows include all 518 prompts. Every comparison deteriorated.

| Comparison | Before | After J | F | L | Δ pp | Nominal 95% interval | False additions remaining above B* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HM | 486 | 512 | 4 | 30 | +0.212 | [+0.122, +0.310] | 3 |
| OM | 453 | 474 | 3 | 24 | +0.171 | [+0.090, +0.253] | 3 |
| HP | 480 | 510 | 4 | 34 | +0.244 | [+0.147, +0.342] | 4 |
| OP | 452 | 472 | 4 | 24 | +0.163 | [+0.081, +0.253] | 4 |
| M | 304 | 365 | 4 | 65 | +0.497 | [+0.367, +0.635] | 7 |
| P | 303 | 367 | 7 | 71 | +0.521 | [+0.383, +0.668] | 12 |

*Last column counts photographs with a surviving incorrect Astra addition. It excludes the strict errors and the four surviving B-only mistakes. The original 2×2 retained every B approval. J explicitly relaxes that requirement as a diagnostic. Its results cannot retrospectively satisfy the earlier protocol.

![Figure 8. Errors increased under every original assignment and both complete-coverage comparisons](08-routes.png)

### Issue #86 · 9 · Sensitivity and limits

Use the paired error change 100 × (L − F) / 12,276 in percentage points. The calculations use 20,000 whole-photo bootstrap draws with NumPy PCG64 seed 42. For each comparison, we sorted joint counts of prevented and lost approvals within the original source split × boundary strata. We resampled photographs within each stratum and kept the six offers on each photograph together. Endpoints use linear 2.5th and 97.5th percentiles. Assignments and model outputs remain fixed. Only J versus M is primary. Secondary intervals are nominal and do not establish a selected winner.

| Unit omitted | Groups | Largest omission | Minimum Δ pp | Maximum Δ pp |
| --- | ---: | ---: | ---: | ---: |
| Photograph | 2046 | 1 | +0.489 | +0.505 |
| Wording | 675 | 131 | +0.443 | +0.521 |
| All phrases | 1375 | 131 | +0.443 | +0.521 |
| Component | 51 | 1897 | +0.486 | +0.783 |
| Incomplete | 1 | 2 | +0.497 | +0.497 |

The incomplete row drops the two affected photographs together, leaving 2,044. F and L remain 4 and 65, with Δ +0.497 pp (95% interval +0.367 to +0.636). Wording removes photographs containing each repeated phrase. All phrases also includes singletons. Component joins phrases transitively through shared photographs. These are sensitivity ranges. They do not provide independent replication.

The largest connected wording group spans 1,897 photographs. Only six prompts used human phrases aligned to localized traces. The other wording was constructed. Photograph independence may overstate precision. No effects on the TextAware selector, reader, answer accuracy or human-review accuracy were tested.

![Figure 9. Influence of missing responses and repeated wording](09-stability.png)

### Issue #86 · 10 · Acceptance, follow-up and controls

| Registered primary condition | Observed | Required | Status |
| --- | ---: | ---: | ---: |
| Upper endpoint of paired 95% error change | +0.635 pp | Below zero | Failed |
| Correct targets lost | 65, including 18 valid overrides | 0 | Failed |
| Photos losing a hit, one-sided exact 97.5% upper | 4.032% | Below 0.50% | Failed |

The observed proportion losing at least one correct target was 65/2,046 (3.18%). The binomial upper bounds assume independent photographs. The 42 valid override cases came from distinct photographs. Zero observed losses in that group would still admit an upper loss rate of 8.41% under the same sampling model.

**Next decision for Issue #86**

1. Keep the present workflow on hold. Do not adopt J or automatically suppress every disagreement.
2. Preregister the explicit non-unique first response separately from a unique point outside both candidates. Compare with unchanged A on a disjoint cohort of contributors and wording families. Include fresh independently authored requests and small objects. Measure lost valid hits before considering any net gain.
3. Treat the B overrides as a separate semantic ambiguity problem. An unseen Astra judgment cannot be inferred from these records. Any new call requires a separate study. Keep explicit abstention, missing evidence and a negative marked verdict distinct.
4. Return to [Issue #73](https://github.com/engichang1467/softwhere/issues/73) for release decisions. [Issue #80](https://github.com/engichang1467/softwhere/issues/80) and [Issue #76](https://github.com/engichang1467/softwhere/issues/76) remain gated. [Issue #77 training](https://github.com/engichang1467/softwhere/issues/77) and [Issue #74 replay](https://github.com/engichang1467/softwhere/issues/74) stay paused.

![Figure 10. Three unmet conditions and proposed next decisions](10-decision.png)

### Issue #86 · Reproduction, chronology and integrity

The [protocol](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8219936902) was published at 11:51:07 UTC on 30 December 2026. After correcting a local output-path collision on the cloud host, the audit saved the private commitment to all action masks at 11:54:19 UTC. The score join finished at 11:55:01 UTC. No outcome-dependent threshold adjustment or new inference followed. The original study remains unchanged.

The ledger contained 26,009 completed replies, 93 ties, one HTTP 503 and one schema failure. The two dependent marked requests skipped by the parent study remain absent. All 518 Astra bundles were complete. The ledger closed with no unsettled holds. The earlier reported token usage was $9.8202166, with $9.8230679 conservative exposure. Those figures belong entirely to the parent study. This audit issued zero API requests and added zero API cost. Existing host charges are separate.

The integrity checks covered receipt sequence and digests, frozen inputs and programs, budgets, no duplicate requests, candidate exchange, point containment on half-open intervals, tie and missingness behavior, reordering, and matching action implementations. Rule functions received geometry and eligible model signals, with no label or prompt inputs. An independent predicate implementation matched the masks. Point-only rules could not see Astra marks. We regenerated the original baselines and checked error changes by recomputing correct approvals, false approvals and misses separately.

Five AI agents contributed to design and review. Sagan checked inference, Hegel audited the six inherited errors, Descartes reconciled costs and counts, Carson examined evidence strata and transfer, and Planck reviewed interpretation and next tests. No new human annotations were collected.

To verify the public tables, use Python 3.11 or later with NumPy from a complete copy of the published folder.

```bash
python3 policies.py
python3 verify.py
```

The [policy code](policies.py) contains the abstention rules. The [verifier](verify.py) recomputes the paired aggregate estimates from [compressed photo counts and comparison results](aggregate.json). In [policy metrics](policy-metrics.csv), the field `precision` means veto precision. `A`, `B` and `R` column prefixes separate strict, override-only and Astra contributions. `F` counts prevented false approvals, `L` counts correct targets withdrawn, and `pp` is the signed change in percentage points. A blank ratio has a zero denominator. The [audit strata](error-groups.csv) group original approvals by source and evidence. There `B` denotes just the overrides, and `M` and `P` denote just the Astra additions. `prior` is the first Luna location relative to the approved box. `joint` records both locations. No identifying case data, private images, responses, prompts or operational hashes are released.

The source panel used [Open Images](https://storage.googleapis.com/openimages/web/factsfigures_v7.html) annotations by Google LLC and [Localized Narratives](https://google.github.io/localized-narratives/) by Pont-Tuset et al. under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [parent release](https://github.com/engichang1467/softwhere/tree/dc6eff3654be19a91e75c1552a11cb0e0a30c927/issue-86/factorial-2046-20261230) summarizes the source licensing and original image preparation. Rebuilding the decisions from individual receipts requires the restricted archive.
