## Issue #86 · Semantic ambiguity and abstention audit of 65 Luna approvals

**30 December 2026 · Keep the workflow on hold.** The primary rule removed 41 wrong approvals but withdrew eight of ten correct answers. It left 16 approvals, of which 14 were wrong. Full-workflow errors fell from 304 to 271 against keeping everything. Withholding all 65 yielded 259 errors. The primary rule passed **one of four** checks.

[12-page report](softwhere-semantic-abstention.pdf) · [Preregistration](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8220415931) · [Prior offline audit](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8220311759) · [Original 2×2 study](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8219546038) · [All nine policies](policies.csv) · [72 workflow rows](workflows.csv) · [Reanalysis data](aggregate.json) · [Checksums](SHA256SUMS.txt)

**Cost and scope**

Incremental OpenAI API spend was **$0.00**. This audit reused the 26,104 recorded attempts in the prior study, without inference, retries, new images, model training or human judgments. Scoring ran with networking disabled on the existing host. Infrastructure costs are separate. The six inherited override errors, all Astra assignments, training, the historical replay and data-release decisions remain unchanged.

**What we knew before registering**

The previous audit had exposed the 55 wrong and ten correct approvals. The new tests were frozen before inspecting the finer response and reference breakdown. Reuse of a selected subgroup makes this development evidence. It cannot establish accuracy on an unseen panel, certify automated replacement of human review or validate the TextAware visual pathway.

### Issue #86 · 1 · How the 65 approvals were selected

Of the 6,138 prompts on 2,046 public Open Images photographs, each supported prompt has one valid box, while both boxes for an unsupported request must be declined. Two unmarked Locate calls were recorded. In the strict rule A, the second point must lie inside a box that also received an explicit marked Luna acceptance. The first Locate response was visible during marking. The clean second point was generated without that context.

| First Locate | Prompts | Distinct photos | Strict approvals | Correct | Wrong | Audited |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| unique | 4390 | 2040 | 3736 | 3621 | 115 | 0 |
| multiple | 1232 | 1224 | 44 | 8 | 36 | 44 |
| unidentifiable | 511 | 507 | 21 | 2 | 19 | 21 |
| invalid | 4 | 4 | 0 | 0 | 0 | 0 |
| unavailable | 1 | 1 | 0 | 0 | 0 | 0 |

Of the 1,747 prompts with a completed non-unique response, only 65 (3.72%) passed strict verification. These 65 approvals occurred on 64 photographs. They account for 1.71% of the 3,801 strict approvals but 32.35% of the 170 strict false approvals. Their ten correct answers came from nine photographs. All 55 wrong approvals were on unsupported requests. No case received an Astra judgment. The single unavailable first response and a second missing location elsewhere were excluded from eligibility. Both photographs remain in the full denominator.

We tested whether to withhold the originally chosen candidate. A withdrawal cannot substitute the competing box, ask another model or free a slot for another request. All 12,276 offered boxes remain in the full-panel denominator. The previous full marked policy M comprises strict A, the 48 two-point overrides and all 518 eligible marked Astra bundles. M had **304 errors**. Strict A alone had **631**.

![Figure 1. All first responses, the strict approval filter and the 65 eligible cases](01-funnel.png)

### Issue #86 · 2 · When does “multiple” identify genuine ambiguity?

The reference distinguishes repeated-class ambiguity, an absent object and a contradicted spatial relation. All three require abstention. The first response is a model judgment and the reference is the frozen task label.

| All first responses | Supported | Ambiguous | Absent | Contradiction | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| unique | 4055 | 176 | 81 | 78 | 4390 |
| multiple | 30 | 1159 | 43 | 0 | 1232 |
| unidentifiable | 6 | 7 | 185 | 313 | 511 |
| invalid | 0 | 0 | 0 | 4 | 4 |
| unavailable | 1 | 0 | 0 | 0 | 1 |

| Within the 65 | Supported | Ambiguous | Absent | Contradiction | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| multiple | 8 | 35 | 1 | 0 | 44 |
| unidentifiable | 2 | 0 | 5 | 14 | 21 |
| invalid | 0 | 0 | 0 | 0 | 0 |

**Across all prompts**, 1,159 of 1,232 `multiple` responses matched an ambiguous reference (94.07%). Conversely, 1,159 of the 1,342 ambiguous prompts elicited `multiple` (86.36%). **Within the 65 approvals**, those fractions were 35/44 (79.55%) and 35/35 (100%). The strict verification filter changes the composition of these cases. Eight valid targets also elicited `multiple` in the selected group.

The 21 `unidentifiable` approvals included two valid targets, five absent-object mistakes and 14 contradicted relations. No `invalid` response reached strict approval. There is no evidence here to distinguish policies that differ solely on that label. [Full response counts](funnel.csv)

![Figure 2. First response against reference class in the selected subset and across the panel](02-ambiguity.png)

### Issue #86 · 3 · Why the competing-box check failed

The selected candidate had an explicit marked acceptance. Luna judged the competing box separately. A marked mismatch rejects that specific alternative. A tie provides no such evidence. The first response and subsequent checks come from the same model and can share errors.

| First response | Rival verdict | Count | Correct | Wrong | Retained by JOINT |
| --- | ---: | ---: | ---: | ---: | ---: |
| multiple | accept | 26 | 1 | 25 | 0 |
| multiple | mismatch | 17 | 7 | 10 | 0 |
| multiple | unresolved | 1 | 0 | 1 | 0 |
| unidentifiable | accept | 5 | 0 | 5 | 0 |
| unidentifiable | mismatch | 16 | 2 | 14 | 16 |
| unidentifiable | unresolved | 0 | 0 | 0 | 0 |
| invalid | accept | 0 | 0 | 0 | 0 |
| invalid | mismatch | 0 | 0 | 0 | 0 |
| invalid | unresolved | 0 | 0 | 0 | 0 |

Both candidates were separately accepted on 31 requests. Thirty such approvals were wrong. An explicit rival mismatch still left 24 errors among 33 approvals. The remaining rival verdict was a tie. The [144-cell table](cross-tab.csv) includes all zero-count combinations, first-response reasons, rival outcomes and eight reference families.

**The proposed exception behaved in the opposite direction to the hypothesis.** Among explicit rival mismatches, seven of 17 approvals after `multiple` were correct, compared with only two of 16 after `unidentifiable`. This difference is conditional on the observed reference mix. It does not justify reversing the rule after inspection.

![Figure 3. The type of rival judgment and the composition of the 16 retained approvals](03-rival.png)

### Issue #86 · 4 · Nine policies tested on identical decisions

KEEP retains all 65. ALL withholds them all. MULT, UNID and INV withhold only the corresponding first-response category. SEM withholds `multiple` or `invalid`. RIVAL retains only on an explicit rival mismatch. The preregistered primary policy **JOINT** requires both an `unidentifiable` first reply and an explicit rival mismatch to retain. SCORE also requires the selected candidate’s recorded acceptance probability to be higher than the rival’s by at least 0.25. Missing probabilities cannot pass that test.

F counts wrong approvals prevented. L counts previously correct targets lost. Veto precision is F divided by all withdrawals. Retained precision uses only the remaining approvals. A dash means a zero denominator.

| Rule | F | L | Correct kept | Wrong kept | Veto precision | Retained precision | Subset errors | Full M errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KEEP | 0 | 0 | 10 | 55 | — | 15.38% | 55 | 304 |
| ALL | 55 | 10 | 0 | 0 | 84.62% | — | 10 | 259 |
| MULT | 36 | 8 | 2 | 19 | 81.82% | 9.52% | 27 | 276 |
| UNID | 19 | 2 | 8 | 36 | 90.48% | 18.18% | 38 | 287 |
| INV | 0 | 0 | 10 | 55 | — | 15.38% | 55 | 304 |
| SEM | 36 | 8 | 2 | 19 | 81.82% | 9.52% | 27 | 276 |
| RIVAL | 31 | 1 | 9 | 24 | 96.88% | 27.27% | 25 | 274 |
| JOINT | 41 | 8 | 2 | 14 | 83.67% | 12.50% | 22 | 271 |
| SCORE | 41 | 8 | 2 | 14 | 83.67% | 12.50% | 22 | 271 |

RIVAL alone preserved nine of ten valid targets but kept 24 wrong approvals. Adding the first-response restriction prevented ten additional errors while sacrificing seven more valid targets. The score threshold did not change the primary result. KEEP and INV matched because no invalid request reached this stage. MULT and SEM matched for the same reason. Equal results on the same cases supply no independent replication.

![Figure 4. Gross error and retention counts under every registered policy](04-policies.png)

### Issue #86 · 5 · Both controls were required

With equal penalties the error change is L − F against KEEP and 45 + L − F against ALL. The second expression accounts for the 55 errors and ten correct answers already known at registration. Beating both requires at least 46 more prevented errors than valid losses. JOINT achieved 33.

| JOINT minus comparator | Δ errors | Δ pp | Paired 95% interval | Photos better | Worse | Tied | Exact two-sided sign p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KEEP | −33 | −0.269 | [−0.383, −0.163] | 41 | 8 | 1997 | 1.9647e-6 |
| ALL | +12 | +0.098 | [+0.033, +0.163] | 1 | 14 | 2031 | 9.7656e-4 |

Negative changes favor JOINT. Compared with ALL, both correct targets it restored came from **one** photograph. The 14 wrong approvals occurred on 14 others. That yields a one-photograph improvement and 14 losses. The sign test describes directions among non-ties. It does not test the mean magnitude of error.

| Workflow | Hits | Misses | False approvals | Total errors | Error rate | Prompt coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| KEEP | 3973 | 119 | 185 | 304 | 2.476% | 67.74% |
| ALL | 3963 | 129 | 130 | 259 | 2.110% | 66.68% |
| JOINT | 3965 | 127 | 144 | 271 | 2.208% | 66.94% |

M + JOINT gives 3,965 correct approvals, 144 wrong approvals and 127 misses. The same 33-error improvement applies to strict A (631 to 598) and to every frozen configuration in [the eight-workflow table](workflows.csv). The unchanged downstream actions force identical deltas. These rows are accounting checks on the same approvals.

![Figure 5. Paired change against keeping every approval and against withholding every approval](05-controls.png)

### Issue #86 · 6 · Gross losses and small denominators

| Rule | False removed / 55 | Valid retained / 10 | Photos losing a valid hit | 97.5% upper, all photos | 97.5% upper, at-risk photos |
| --- | ---: | ---: | ---: | ---: | ---: |
| KEEP | 0.00% | 100.00% | 0 | 0.180% | 33.63% |
| ALL | 100.00% | 0.00% | 9 | 0.833% | 100.00% |
| MULT | 65.45% | 20.00% | 8 | 0.769% | 99.72% |
| UNID | 34.55% | 80.00% | 1 | 0.272% | 48.25% |
| INV | 0.00% | 100.00% | 0 | 0.180% | 33.63% |
| SEM | 65.45% | 20.00% | 8 | 0.769% | 99.72% |
| RIVAL | 56.36% | 90.00% | 1 | 0.272% | 48.25% |
| JOINT | 74.55% | 20.00% | 8 | 0.769% | 99.72% |
| SCORE | 74.55% | 20.00% | 8 | 0.769% | 99.72% |

JOINT removed 41 of 55 errors in this group, 41/170 (24.12%) of strict Luna false approvals and 41/185 (22.16%) in the full marked workflow. It also removed eight of the 3,631 strict valid approvals (0.22%). Those eight represent **80% of the ten valid approvals at risk**. They were spread across eight of the nine photographs with a valid answer.

The gross harm rate was 8/2,046 (0.391%), with an exact one-sided 97.5% binomial upper bound of 0.769%. Among the nine at-risk photos, the corresponding observed rate was 88.89% with an upper limit of 99.72%. The numerical bounds assume independent photographs. There were nine at-risk photos, so ten separate Bernoulli trials would overstate the evidence. KEEP and INV preserve every answer by construction on the selected sample. Their upper limits are formula outputs for zero observed losses.

![Figure 6. Gross loss over all photos and over photos with a valid approval at risk](06-losses.png)

### Issue #86 · 7 · Sensitivity to the cost of a false approval

Each missed valid target costs one. If a false approval costs w, the excess error cost for JOINT is 8 − 41w against KEEP and 14w − 2 against ALL. Negative favors the row policy. These are penalty units, separate from the cost of running the API.

| Rule | 1× vs KEEP | 2× | 5× | 10× | 1× vs ALL | 2× | 5× | 10× |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KEEP | 0 | 0 | 0 | 0 | +45 | +100 | +265 | +540 |
| ALL | −45 | −100 | −265 | −540 | 0 | 0 | 0 | 0 |
| MULT | −28 | −64 | −172 | −352 | +17 | +36 | +93 | +188 |
| UNID | −17 | −36 | −93 | −188 | +28 | +64 | +172 | +352 |
| INV | 0 | 0 | 0 | 0 | +45 | +100 | +265 | +540 |
| SEM | −28 | −64 | −172 | −352 | +17 | +36 | +93 | +188 |
| RIVAL | −30 | −61 | −154 | −309 | +15 | +39 | +111 | +231 |
| JOINT | −33 | −74 | −197 | −402 | +12 | +26 | +68 | +138 |
| SCORE | −33 | −74 | −197 | −402 | +12 | +26 | +68 | +138 |

JOINT would outperform blanket withholding on these receipts only if a wrong approval cost less than one seventh of a missed target. Every registered penalty favors blanket withholding. That comparator still loses every valid hit and fails the separate protection requirement.

![Figure 7. Weighted differences for JOINT against the two prespecified controls](07-penalties.png)

### Issue #86 · 8 · Where the losses and repairs occurred

| Stratum | Level | Prompts | Photos | Right | Wrong | F | L | Δ errors vs KEEP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wording | absent | 6 | 6 | 0 | 6 | 5 | 0 | −5 |
| Wording | ambiguous | 35 | 35 | 0 | 35 | 35 | 0 | −35 |
| Wording | category | 7 | 7 | 7 | 0 | 0 | 7 | +7 |
| Wording | contradiction | 14 | 14 | 0 | 14 | 1 | 0 | −1 |
| Wording | horizontal | 2 | 1 | 2 | 0 | 0 | 0 | 0 |
| Wording | narrative | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Wording | size | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Wording | vertical | 1 | 1 | 1 | 0 | 0 | 1 | +1 |
| Layout | diff | 21 | 21 | 7 | 14 | 1 | 7 | +6 |
| Layout | extreme | 13 | 12 | 2 | 11 | 11 | 0 | −11 |
| Layout | pair | 31 | 31 | 1 | 30 | 29 | 1 | −28 |
| Source split | test | 6 | 6 | 2 | 4 | 4 | 2 | −2 |
| Source split | train | 58 | 57 | 8 | 50 | 37 | 6 | −31 |
| Source split | validation | 1 | 1 | 0 | 1 | 0 | 0 | 0 |
| Box source | manual | 30 | 29 | 4 | 26 | 20 | 2 | −18 |
| Box source | mixed | 33 | 33 | 6 | 27 | 21 | 6 | −15 |
| Box source | verified | 2 | 2 | 0 | 2 | 0 | 0 | 0 |
| Boundary | edge | 23 | 23 | 1 | 22 | 15 | 1 | −14 |
| Boundary | interior | 42 | 41 | 9 | 33 | 26 | 7 | −19 |
| Size | large | 62 | 61 | 10 | 52 | 38 | 8 | −30 |
| Size | small | 3 | 3 | 0 | 3 | 3 | 0 | −3 |
| Occlusion | False | 38 | 38 | 5 | 33 | 26 | 5 | −21 |
| Occlusion | True | 27 | 26 | 5 | 22 | 15 | 3 | −12 |
| Wording use | repeated | 54 | 53 | 9 | 45 | 40 | 7 | −33 |
| Wording use | singleton | 11 | 11 | 1 | 10 | 1 | 1 | 0 |

JOINT prevented all 35 ambiguous false approvals, five of the six absent-object mistakes and **only one of 14 contradicted spatial relations**. It withdrew seven correct category answers and one vertical answer. The two surviving answers both involved horizontal relations. Layout and wording strongly overlap. The distinct-class layout worsened by six errors while paired and extreme-position layouts together improved by 39.

The 65 approvals cover 52 distinct phrases. All 33 net improvements against KEEP occurred among phrases that appeared more than once across the panel. The 11 singleton prompts collectively broke even. Of 65 selected prompts, 58 came from the source training split. None used the six human phrases aligned to localized traces. The smaller candidate covered less than 2% of the image in only three cases. These counts cannot support broad generalization to independent natural-language grounding.

These rows are overlapping groupings. Box source distinguishes manual, mixed and human-verified automatic proposals. `diff`, `pair` and `extreme` identify distinct classes, paired layout and separated extremes. [Complete stratified counts](subgroups.csv) include the other policies, contributor and orientation flags, empty cells and photograph denominators.

![Figure 8. Ambiguity, absence, contradiction, supported losses and differences across layouts](08-strata.png)

### Issue #86 · 9 · Paired uncertainty and sensitivity checks

For each policy, each photograph contributes four counts (false prevented, correct withheld, wrong retained, correct retained). We resampled all 2,046 photographs within the frozen source split × boundary strata, retaining the six candidate decisions on each photo. The same 20,000 multinomial draws of sorted joint vectors were used for both control contrasts, with NumPy PCG64 seed 42 and linear percentiles. The reported intervals are nominal. Both primary upper endpoints were required below zero. Secondary comparisons are descriptive.

| Rule | Δ vs KEEP, pp | 95% interval | Δ vs ALL, pp | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| KEEP | 0 | [0, 0] | +0.367 | [+0.236, +0.497] |
| ALL | −0.367 | [−0.497, −0.236] | 0 | [0, 0] |
| MULT | −0.228 | [−0.334, −0.122] | +0.138 | [+0.065, +0.220] |
| UNID | −0.138 | [−0.220, −0.065] | +0.228 | [+0.122, +0.334] |
| INV | 0 | [0, 0] | +0.367 | [+0.236, +0.497] |
| SEM | −0.228 | [−0.334, −0.122] | +0.138 | [+0.065, +0.220] |
| RIVAL | −0.244 | [−0.334, −0.163] | +0.122 | [+0.033, +0.220] |
| JOINT | −0.269 | [−0.383, −0.163] | +0.098 | [+0.033, +0.163] |
| SCORE | −0.269 | [−0.383, −0.163] | +0.098 | [+0.033, +0.163] |

| Omit one unit | Groups | Largest group | Δ range vs KEEP, pp | Δ range vs ALL, pp |
| --- | ---: | ---: | ---: | ---: |
| Photograph | 2046 | 1 | −0.277 to −0.261 | +0.090 to +0.114 |
| Wording | 675 | 131 | −0.295 to −0.253 | +0.082 to +0.115 |
| All phrases | 1375 | 131 | −0.295 to −0.253 | +0.082 to +0.115 |
| Component | 51 | 1897 | −0.336 to −0.261 | 0 to +0.099 |
| Incomplete | 1 | 2 | −0.269 to −0.269 | +0.098 to +0.098 |

Repeated wording removes every photo sharing an expression. The all-phrases analysis includes singleton strings. Components link photographs through expressions transitively. One connected group spans 1,897 photos, making generalization to new wording particularly uncertain. The difference with ALL reached zero under component deletion. JOINT never produced fewer errors than ALL in these deletions.

Excluding both incomplete photos left 2,044 photographs, all 65 approvals and the same gross changes. The paired difference was −0.269 pp [−0.383, −0.163] against KEEP and +0.098 pp [+0.033, +0.163] against ALL. The original missing replies remain unavailable. [Sensitivity table](omissions.csv)

![Figure 9. Ranges under deletion of photos, repeated phrases, connected groups and incomplete records](09-robustness.png)

### Issue #86 · 10 · Registered decision and next experiment

| Primary condition | Observed | Required | Result |
| --- | ---: | ---: | ---: |
| Upper 95% endpoint vs KEEP | −0.163 pp | Below zero | Passed |
| Upper 95% endpoint vs ALL | +0.163 pp | Below zero | Failed |
| Correct approvals lost | 8 | 0 | Failed |
| Upper limit for photos losing a hit | 0.769% | Below 0.50% | Failed |

**Do not promote this rule.** The primary rule failed three conditions. Withholding all 65 had the fewest errors among these rules but lost all ten correct targets. The rival-only alternative spared nine correct targets but retained 24 false approvals. The two outcomes answer different questions. Neither currently supports a production change.

**Proposed next steps for review**

1. Test whether the presence of the first judgment changes verification. Use disjoint photographs, contributors and independently written wording. Assign prior visibility before the marked judgment, on prompts eligible from their first Locate response. Avoid conditioning enrollment on the outcome of verification. Within a photograph hold candidate geometry, wording and model revisions fixed.
2. Cross supported, ambiguous, absent and contradicted prompts with repeated and distinct classes. Preserve deliberately difficult yet valid examples and separately estimate the true frequency of non-unique first responses. Count valid losses and false approvals independently. Compare against both controls without using reference labels in policy logic.
3. Predeclare sufficient independent photos with valid targets and the maximum loss bound. No new inference or spending follows from this audit. Keep [Issue #73](https://github.com/engichang1467/softwhere/issues/73) in charge of the data decision. [Issue #80](https://github.com/engichang1467/softwhere/issues/80) and [Issue #76](https://github.com/engichang1467/softwhere/issues/76) remain gated. [Issue #77 training](https://github.com/engichang1467/softwhere/issues/77) and [Issue #74 historical replay](https://github.com/engichang1467/softwhere/issues/74) remain paused.

![Figure 10. Primary acceptance criteria and proposed next steps](10-decision.png)

### Issue #86 · Chronology, integrity and reproduction

Registration was published at 12:10:39 UTC on 30 December 2026. The private action commitment was saved at 12:12:01 UTC and the scored output at 12:13:17 UTC. Rule functions received the first Locate type, selected and rival verdicts and, only for SCORE, the two acceptance probabilities. They could not read the references, wording, identity, split, late results or Astra answers. We verified independent implementations, candidate and record-order reversal, ties, unavailable evidence, margin boundaries and invariance under perturbed reference labels. All 65 records were scorable.

The read-only ledger verified 26,009 complete replies, 93 ties, one transport error and one schema failure. The original receipt chain, group membership, decision masks, routing, historical charges and input and code commitments matched. The parent’s conservative usage estimate of $9.8230679 remains historical. No new OpenAI request was sent. No training, private review access or changes to production behavior occurred.

All five AI agents reviewed the proposal and results. Sagan checked inference, Hegel evaluated semantic contrasts, Descartes reviewed the accounting, Carson assessed transfer and Planck verified the decision. Their reviews supply no additional human ratings.

Use a complete copy of the public directory with Python 3.11 or later and NumPy. No API credentials are needed.

```bash
python3 semantic.py
python3 verify.py
```

The [policy and statistical module](semantic.py) and [verifier](verify.py) reproduce the public checks from anonymous vectors. In [policies.csv](policies.csv), `keep` and `all` columns are signed comparisons with the indicated control. `harm` and `repairs` count affected photos compared to KEEP. `valid_upper` uses nine photos and `upper` uses 2,046. The group-level [cross-tabulation](cross-tab.csv) reports the number of withdrawals by policy. SCORE uses continuous probabilities on restricted records. The public checks can verify the resulting counts and subset constraints. Reconstructing individual calls, exact scores and per-photo routing requires private data.

The original panel used [Open Images](https://storage.googleapis.com/openimages/web/factsfigures_v7.html) annotations by Google LLC and [Localized Narratives](https://google.github.io/localized-narratives/) by Pont-Tuset et al. under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [parent study](https://github.com/engichang1467/softwhere/tree/dc6eff3654be19a91e75c1552a11cb0e0a30c927/issue-86/factorial-2046-20261230) gives the image provenance and restrictions. All public results here are aggregate. The study used no private RefCLEF records, live reviewer links or reserved panel images.
