## Issue #86 · Independent alternative-box validation on 1,408 fresh photos

**30 December 2026 · Original confirmation incomplete. Keep strict Luna and all training defaults unchanged.**

Across 5,632 offers, the descriptive fallback recorded **222 errors versus 242** under strict Luna. It recovered **20 supported targets** and added **no observed false approvals**. The 58 existing false approvals remained. The observed error change was **−0.355 percentage points**, with a paired 97.5% interval of **[−0.550, −0.195]**. Negative favors switching. The original registered decision cannot pass because at least one provider response was unavailable.

[18-page PDF](alternative-box-validation.pdf) · [Verification script](verify.py) · [Aggregate JSON](aggregate.json) · [Checksums](SHA256SUMS.txt) · [All policy results](policies.csv) · [Missingness analysis](missingness.csv)

[Preregistration](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8208990431) · [Interruption and prospective continuation](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8209164100) · [Blinded routing lock](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8210106241) · [512-photo discovery study](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8193282196) · [Earlier anchoring result](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8187664640) · [Research tracker](https://github.com/engichang1467/softwhere/issues/73)

**Cost and scope.** Estimated **$2.77** before collection. The 12,404 billable-endpoint attempts include 12,403 with priced receipts. These sum to **$2.9726995**. Permanent reservations for missing receipts add up to **$0.0015360**. The conservative cost bound is **$2.9742355** under the same $8 cap. This API and cloud CPU study used **0 training updates**. No TPU workload, W&B run or XProf capture was created for it.

### Issue #86 · 1 · Question and new evidence

The earlier registered same-box guard recovered only one target. A post hoc audit found nine useful alternatives and two probes on which both Luna points agreed. Astra approved the nine targets and vetoed the two probes. That observation motivated this registration. No earlier photo or response enters the effect estimate.

This fixed roster uses manually annotated [Open Images object boxes](https://storage.googleapis.com/openimages/web/download_v7.html) and explicit image labels that predate inference. Of 5,783 distinct staged source profiles, 1,677 passed a visual screen and 1,521 cleared a second automated check. Only 367 qualified for the absent-class condition. Reserving 352 for that condition allowed a balanced 1,408-photo panel. Participants, private review links, the 3,888 RefCLEF records and all reserves stayed outside the study.

| Stratum | Photos | Supported offers | Wrong or unsupported offers |
|---|---:|---:|---:|
| Ordinary | 704 | 1408 | 1408 |
| Ambiguous challenge | 352 | 352 | 1056 |
| Absent challenge | 352 | 352 | 1056 |
| **Total** | **1,408** | **2,112** | **3,520** |

The original Open Images split names were train (1,336), validation (16) and test (56). We used one photo per credited source profile. The panel excluded all 1,637 earlier staged Open Images candidates and their credited profiles. The minimum perceptual distance was 38 bits against a required 33. These checks cannot certify absence from model pretraining. The reference objects are independent of the prediction models. The expression templates and the two automated visual screens do not constitute independent human adjudication.

![Figure 1. Fresh photographs, prior exclusions and independent object references](01-cohort.png)

### Issue #86 · 2 · What changes a decision

Strict Luna approves an offer only when marked Verify returns an explicit acceptance and a separate prior-hidden clean point is inside it. A switch candidate requires two unique Luna points in the same alternative B, a marked mismatch on B, acceptance of A and neither offer retained. A and B are determined by geometry. Their letters never identify the correct target. The new rule restores B only if Astra independently points inside B and approves B.

Both models see the same Luna screening response during marked verification. The clean points are collected separately without the prior. The signals can still have correlated errors. A tie never becomes an acceptance. Neither policy must choose a box.

![Figure 2. The explicit contradiction and five decision rules](02-switch.png)

### Issue #86 · 3 · Opportunity funnel and routing

Across the attempted point and marked evaluations, we found **98 broad conflicts**. The stricter trigger identified **22 expressions across 22 photos**. Astra corroborated 20 expressions on 20 photos. Missing inputs never count as model abstentions. Unavailable decisions cannot create a new switch.

The complete broad list includes all triggers. The two matched controls were assigned 22 slots apiece. The original uniform order and four screening flags were sealed before outcome scoring. The union had 138 distinct allocations, of which 138 had sufficient Luna evidence to dispatch. Each dispatched bundle contains one unmarked point and two marked requests. Overlapping lists share the same provider receipts.

![Figure 3. How many conflicts became actionable switches](03-funnel.png)

| Alternative type | Proposed | Point agrees | Verify approves | Strictly corroborated |
|---|---:|---:|---:|---:|
| Supported target | 21 | 20 | 20 | 20 |
| Wrong object | 0 | 0 | 0 | 0 |
| Ambiguous description | 1 | 0 | 0 | 0 |
| Absent class | 0 | 0 | 0 | 0 |

![Figure 4. Supported alternatives, wrong boxes and unsupported prompts](04-verdicts.png)

### Issue #86 · 4 · Results for every rule

A withheld target and a false approval each cost one error. The first five rows share the narrow trigger comparison. The next four evaluate broad or matched routes. The final raw diagnostic can approve both offers. The primary policy preserves prior strict approvals by construction.

| Policy | Withheld | False approvals | Errors | Rate | New targets | Lost targets | New probes | Removed probes | Δ pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Strict Luna | 184 | 58 | 242 | 4.297% | 0 | 0 | 0 | 0 | +0.000 |
| Same-box guard on switches | 184 | 58 | 242 | 4.297% | 0 | 0 | 0 | 0 | +0.000 |
| Two Luna points alone | 163 | 59 | 222 | 3.942% | 21 | 0 | 1 | 0 | −0.355 |
| **Astra-corroborated switch** | 164 | 58 | 222 | 3.942% | 20 | 0 | 0 | 0 | −0.355 |
| Full Astra on switches | 164 | 58 | 222 | 3.942% | 20 | 0 | 0 | 0 | −0.355 |
| Same-box guard on all conflicts | 163 | 59 | 222 | 3.942% | 21 | 0 | 1 | 0 | −0.355 |
| Full Astra on all conflicts | 136 | 59 | 195 | 3.462% | 48 | 0 | 1 | 0 | −0.835 |
| Uncertainty first | 184 | 57 | 241 | 4.279% | 0 | 0 | 0 | 1 | −0.018 |
| Frozen uniform draw | 182 | 58 | 240 | 4.261% | 2 | 0 | 0 | 0 | −0.036 |
| Raw marked approval alone | 140 | 1255 | 1395 | 24.769% | 44 | 0 | 1197 | 0 | +20.472 |

![Figure 5. Paired errors across policies](05-effects.png)

### Issue #86 · 5 · Does Astra add value beyond point agreement?

Using two Luna points alone recovered 21 supported targets and incorrectly accepted one ambiguous alternative. Astra rejected that alternative and withheld one supported recovery. Both policies made **222 errors**. The difference was **0.000 pp**, with a descriptive 95% paired interval of [−0.053, +0.053] pp. Every trigger received a complete Astra bundle. The improvement over strict Luna does not establish an incremental benefit from the extra model.

![Figure 6. What Astra vetoed and what it retained](06-filter.png)

For every denominator below, harm means a photograph with at least one newly approved probe. The exact one-sided bounds assume independent photo risks within each denominator. They describe observed operational outcomes and exclude hypothetical harms on unavailable switches.

| Population | Photos | Observed harms | One-sided 97.5% upper bound |
|---|---:|---:|---:|
| Full roster | 1408 | 0 | 0.262% |
| Triggered | 22 | 0 | 15.437% |
| Changed | 20 | 0 | 16.843% |

![Figure 7. Harm risk conditional on a switch](07-risk.png)

### Issue #86 · 6 · Paired uncertainty and generalization

The operational rule made fewer errors on 20 photos and tied on the remaining 1,388. We kept both descriptions and all four candidate offers together and sampled whole photos within the three original strata 20,000 times using seed 42. The primary operational 95% interval was [−0.515, −0.213] pp. All secondary controls are descriptive, conditional on their frozen lists. The aggregate package includes all 18 paired comparisons.

![Figure 8. Whole-photograph uncertainty and the acceptance criteria](08-intervals.png)

| Population | Photos | Offers | Triggered | Recoveries | New probes | Δ pp |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary scenes | 704 | 2816 | 14 | 13 | 0 | −0.462 |
| Ambiguous scenes | 352 | 1408 | 3 | 2 | 0 | −0.142 |
| Absent scenes | 352 | 1408 | 5 | 5 | 0 | −0.355 |
| Non-spatial supported | 128 | 512 | 0 | 0 | 0 | +0.000 |
| Horizontal supported | 1131 | 3290 | 15 | 14 | 0 | −0.426 |
| Vertical supported | 149 | 422 | 6 | 6 | 0 | −1.422 |
| No occlusion flag | 725 | 2900 | 13 | 13 | 0 | −0.448 |
| Occlusion flag | 683 | 2732 | 9 | 7 | 0 | −0.256 |

Each block above examines a different partition. The directional and non-spatial subsets contain only supported expressions. The subgroup CSV also reports source split, candidate order, prompt type, layout and uncertainty score.

![Figure 9. Evidence by reference layout, occlusion and spatial wording](09-targets.png)

The observed changed expressions span 19 distinct wordings. The largest component connected by shared wording has 1,183 photos. Removing each wording with all of its photos yields a change range of [−0.364, −0.308] pp. Shared phrasing and model behavior limit the independence assumption even with different photographers.

![Figure 10. Sensitivity to repeated language and source clusters](10-dependence.png)

### Issue #86 · 7 · Matched control comparisons and expenditure

The switch list, uncertainty list and uniform list can be compared using full replacement on each list. The alternative-box rule adds a restriction to full replacement. One frozen uniform sample cannot identify the average effect of all other possible lists.

| Allocation | Assigned | Unfilled | Astra exposure alone |
|---|---:|---:|---:|
| All broad conflicts | 98 | 0 | $1.47560 |
| All narrow switches | 22 | 0 | $0.34408 |
| Uncertainty | 22 | 0 | $0.33507 |
| Uniform | 22 | 0 | $0.32582 |

![Figure 11. Uncertainty and random replacement at a matched quota](11-routing.png)

Exposure for a route is the sum over its own requested bundles. These totals overlap. The four standalone lists sum to $2.480576 because the same bundles occur more than once. Actual unique Astra usage was **$2.076680** for 138 cases. The shared Luna stage cost $0.8960195 in receipts, with a separate $0.001536 reserve. Neither matched control list contained any of the 22 triggers. We also matched complete prefixes without skipping a more expensive prompt. The two ceilings were the smallest matched-list cost and $0.50. The files specify realized requests and error changes per prefix.

![Figure 12. Costs by stage and budget-matched policy comparisons](12-budget.png)

### Issue #86 · 8 · Failure, missing evidence and sensitivity

The client stopped at a transport error after 792 initial attempts. We preserved 791 completed records and permanently reserved $0.001536 for the one uncertain attempt. The provider status and true cost of that request remain unknown. Both ledgers were checked for unique dispatches, budget exposure and valid task membership. The continuation opened after its public amendment, used only previously untouched tasks and never changed the roster. The unavailable screening answer prevented two dependent Verify calls. All 138 Astra bundles completed.

The [offline correction](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8210296422) fixed one independent assertion on missing Verify entries before any aggregate was written. Both geometric implementations agree on 392 complete or unavailable verdict combinations. The sealed source, decision rule and observations were unchanged.

![Figure 13. Original interruption and independent checks on the second ledger](13-interruption.png)

| Estimate | Photos | Offers | Δ errors | Δ pp | 97.5% interval, pp |
|---|---:|---:|---:|---:|---:|
| Complete expressions | 1408 | 5630 | −20 | −0.355 | [−0.550, −0.195] |
| Whole-photo deletion | 1407 | 5628 | −20 | −0.355 | [−0.551, −0.195] |
| Operational fallback | 1408 | 5632 | −20 | −0.355 | [−0.550, −0.195] |
| Favorable outer bound | 1408 | 5632 | −21 | −0.373 | [−0.568, −0.213] |
| Adverse outer bound | 1408 | 5632 | −19 | −0.337 | [−0.533, −0.160] |

One expression on one photograph lacked complete evidence. An unavailable expression can change the error difference by at most one in either direction. The full-panel change is bounded by **[−0.373, −0.337] pp**, with a conservative paired sensitivity envelope of **[−0.568, −0.160] pp**. New probe approvals could range from 0 to 1. No assumption of random missingness is needed for these outer limits.

The trigger quota could range from 22 to 23. Under the conservative screen alternatives, each control list could gain one slot without displacing an existing slot. A response on a hypothetical extra slot is unobserved. The original confirmation remains incomplete under every scenario.

![Figure 14. Complete observations, deletion and missing-response bounds](14-sensitivity.png)

### Issue #86 · 9 · Receipt accounting and decision criteria

The ledgers span dispatches from 03:45:23 UTC through 04:45:25 UTC. The highest reserved exposure including in-flight requests was **$3.4324115**. The model IDs returned on valid receipts were `gpt-6-luna`, `gpt-6.3-astra`. [Standard short-context pricing](https://developers.openai.com/api/docs/pricing) and [Decisions input-only pricing](https://openai.com/index/decisions-api/) were applied. Provider bills, taxes and host costs may differ from these usage estimates.

| Stage | Priced | Missing | Exact ties | Input | Output | Receipt USD |
|---|---:|---:|---:|---:|---:|---:|
| Luna wording | 728 | 0 | 1 | 127424 | 0 | $0.0127424 |
| Luna prior | 2815 | 1 | 0 | 1551315 | 260187 | $0.2852250 |
| Luna point | 2816 | 0 | 0 | 1599721 | 265618 | $0.2927811 |
| Luna Verify | 5630 | 0 | 42 | 3052710 | 0 | $0.3052710 |
| Astra point | 138 | 0 | 0 | 78449 | 3073 | $0.7505120 |
| Astra Verify | 276 | 0 | 0 | 147306 | 3693 | $1.3261680 |

![Figure 15. Receipt integrity, tie counts and measurement coverage](15-provenance.png)

The observed operational fallback met 5 of the five numerical conditions. The evidence product against a benefit of at most 0.05 pp was 814.04, with a minimum of 40. The statistical assumptions include independence of whole photos. Complete outcomes and reconciled usage were separate requirements.

| Criterion | Observed | Required | Check |
|---|---:|---:|---:|
| Improved photos | 20 | ≥ 13 | met |
| 97.5% upper endpoint | −0.195 | < 0 pp | met |
| Evidence product | 814.04 | ≥ 40 | met |
| New probe approvals | 0 | 0 | met |
| Lost supported approvals | 0 | 0 | met |
| Delivery and receipt completeness | Incomplete | Complete | **unmet** |

![Figure 16. Preregistered joint planning scenarios and decision limits](16-power.png)

### Issue #86 · 10 · Interpretation and next decision

**Keep strict Luna.** The change from 242 to 222 errors comes entirely from 20 fewer withheld supported targets. The 58 existing false approvals stayed in place. A separate implementation reconstructed all 80 counts across the nine policies and the raw diagnostic, as well as all 18 contrasts. Even assigning the missing expression its most adverse possible contribution leaves 19 fewer errors. That does not resolve the qualification failure or rule out one unobserved new harm.

**Astra changed the type of error.** Two agreeing Luna points alone produced 163 missed targets and 59 false approvals. Corroboration produced 164 missed targets and 58 false approvals. Each made 222 errors. If approving an unsupported box is costlier than withholding a correct one, the choice may matter. Those weights need to be specified before the next study. We cannot infer a general safety advantage from a single avoided false approval.

**The marked Astra check added no decisions on the 22 triggers.** Its 20 endorsements of B matched the same 20 prior-hidden Astra points. The clean point, the marked endorsement and their intersection therefore agree on this sample. Full Astra replacement also made exactly the same selections on these 22 cases. These observations motivate an ablation. They cannot establish equivalence on future cases.

**Generalization remains open.** All 20 recoveries occurred on the Open Images training split. Fourteen were horizontal and six vertical. The 128 mixed-category photos had 36 strict errors but no trigger. The 72 photos from validation and test had 16 errors and no trigger. Those subgroups provide evidence about the rule's limited reach. The axis rows above contain the 21 supported triggers, while the remaining trigger was ambiguous.

**Suggested next experiment, with separate authorization.** Make Astra versus two Luna points the primary comparison. On a new source-balanced set with independently adjudicated natural expressions, compare two points alone, an Astra clean point, and the clean point plus marked Verify. Enroll enough eligible hard negatives and non-spatial cases to observe actual disagreements. Keep an unselected cohort to estimate trigger frequency. Prespecify an asymmetric loss if needed, a minimum sample of discordant decisions and a verified missing-response plan. No further spending or training is initiated here.

[Issue #73](https://github.com/engichang1467/softwhere/issues/73) still owns the review decisions. Neither [Issue #80](https://github.com/engichang1467/softwhere/issues/80) nor [Issue #76](https://github.com/engichang1467/softwhere/issues/76) is cleared. [Issue #77 training](https://github.com/engichang1467/softwhere/issues/77) and the [Issue #74 historical replay](https://github.com/engichang1467/softwhere/issues/74) remain paused. This public proxy study does not authorize the release or use of the private RefCLEF roster.

### Issue #86 · 11 · Reproducibility

Download the files in this public evidence directory together. Run the checks in that directory. The three checks below use only the Python standard library. The first checks the file manifest, reconstructs all 18 paired 20,000-draw comparisons from anonymous photo counts, reconciles token charges and verifies the decision. The second tests the two policy implementations under 209,952 synthetic combinations. The third checks the missing-verdict correction. Individual model judgments cannot be reconstructed without restricted inputs.

```bash
python3 verify.py
python3 test_switch.py
python3 test_missing.py
```

[Intervals](intervals.csv) · [All subgroups](subgroups.csv) · [Signal by target type](eligibility.csv) · [Routing](routes.csv) · [Whole-bundle prefixes](prefixes.csv) · [Conditional risk](harm-bounds.csv) · [Decision](decision.csv) · [Stages](stages.csv) · [Influence](influence.csv) · [Photo histogram](photo-counts.csv) · [Paired draws](paired-draw-counts.csv) · [Cost and method commitments](audit.json) · [Study roles](responsibility.md)

| Commitment | SHA-256 |
|---|---:|
| Study | `324a2bc897210c9275a646dee1c9c0e3b7267679ca8475b14a3c67e4afb46491` |
| Prior ledger | `6d9725aaa59085fcb45d34b2515ea93b6793d511848f856b42c2092f0d7fef47` |
| Descriptive continuation | `6a34aa306fea3a001861336e2884e4eed5a7effd631c50f458b81ce528f9663f` |
| Blinded photos and tasks | `7a330674dd4d5699d415e0cb2dcf7adccf123ba6d1e4c4239359bccddb9767ea` |
| Sealed reference key | `0d6edb1c2e91172d59eb75b04eb49365be7e6606231344ce472f98146d6af4bb` |
| Blinded route | `51df6b8a5839d0faeffde4581adad4a8bcb78a5ef17c58de9293460eca669ebc` |
| Final ledger | `bfae495d1d2fc645d0fc9535d69adae1323c27551a610971a88e762b2a33c8ae` |
| Paired draws | `5254a284f7204c4ac1f948dc1f693301a8f584a5fe394cfa344daba462aab970` |
| 18-page PDF | `b3fcd166f365a1b09fb06a98a62103fe4303e3256d4d40f11deb8661987e5e3b` |

Google LLC provides the [Open Images annotations](https://storage.googleapis.com/openimages/web/factsfigures_v7.html) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Each source record lists [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) for the photo, subject to the release disclaimer. Credits and modifications are retained privately. Published graphics use abstract diagrams and aggregate counts. No image, source ID, expression, participant link or individual model response is distributed.
