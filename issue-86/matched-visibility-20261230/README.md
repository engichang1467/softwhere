## Issue #86 · Fresh matched relational pairs and randomized prior visibility

**30 December 2026 · Offline tests passed. Live evaluation has not started.**

We prepared **32 new photographs, 64 true/reversed pairs and 64 object-only controls**. The evaluator recovered the expected results for **16 programmed response patterns on each of two designs**. All 80 negative tests and 20 additional dropped-arm checks stopped scoring as intended. These results test the evaluator. They provide no measurement of Luna, Astra, TextAware or human performance.

[12-page report](softwhere-matched-visibility.pdf) · [Prospective registration](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8221888040) · [Source audit](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8221719333) · [Matched design](design.csv) · [All synthetic effects](synthetic-effects.csv) · [Aggregate evidence](results.json) · [Public code](visibility.py) · [Checksums](SHA256SUMS.txt)

**New model API charges were $0.00.** Data preparation used the existing cloud host. AI agents screened public photos for eligibility. Every evaluated answer was synthetic. No provider request was sent, no new human rating was obtained, no training or historical replay ran, and no production default changed. Cloud infrastructure charges are separate.

### Issue #86 · 1 · What we prepared and why

The [previous comparison](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8221719333) found that 12 of 13 selected points followed a named subject even though its spatial relation was reversed. Its same-photo controls were object names. That design could not isolate the effect of changing only the relation. The new pilot keeps the photograph, subject, landmark and candidate boxes fixed within each true/reversed pair.

| Cohort step | Count | Check |
| --- | ---: | ---: |
| Distinct-class metadata records | 7,048 | Existing public Open Images inventory |
| Eligible after initial filters | 2,059 | 2,995 historical exclusions, 535 class exclusions and 1,459 geometry exclusions |
| Eligible by orientation | 1,468 / 591 | Horizontal / vertical |
| Retrieval attempts | 245 | 11 duplicate metadata candidates skipped before retrieval |
| Staged | 240 | Two aspect or resolution rejections, two source assertion failures and one post-conversion geometry rejection |
| Reviewed twice | 240 | 120 horizontal and 120 vertical, 480 assigned AI eligibility decisions |
| Both approved | 43 | 21 vertical and 22 horizontal |
| Disagreements / both declined | 28 / 169 | All excluded |
| Additional exclusions | 11 | Five prominent text, four label ambiguity, one possible depiction and one competing instance |
| Final pilot | 32 | 16 per orientation, without relaxing thresholds |

Sagan, Hegel, Descartes, Carson and Planck each participated in design, eligibility review and interpretation. Each photo received two assigned reviews from different agents. One sheet did not display on the first attempt. We presented it again to the assigned reviewer and verified complete coverage. Larger-view quality assurance removed 11 provisional approvals under the original exclusion rules before freezing. The two AI votes are eligibility checks. Shared model biases may persist.

Freshness checks covered 27,736 previously staged Open Images identifiers, 5,967 measured contributor profiles, 28,052 thumbnail fingerprints, source checksums and processed image digests. All selected photos have distinct credited profiles. Fifteen had no earlier staging record and 17 had different, previously unused candidates. The minimum recorded thumbnail distance was 54/256 bits, above the required 33. This does not exclude pretraining exposure, unseen duplicates or unlinked accounts. Nothing from the private RefCLEF review set was used.

![Figure 1. Screening decisions and source provenance for the 32-photo pilot](01-enrollment.png)

### Issue #86 · 2 · The matched comparisons

For a pair of objects X and Y let R describe X relative to Y, and S be the opposite direction. The two roles are crossed with the two relation polarities. The figure uses invented shapes. No enrolled image or expression is reproduced.

| Family | First subject | Swapped subject | Expected reference |
| --- | ---: | ---: | ---: |
| Object only | X | Y | Chosen object |
| True | X R Y | Y S X | Grammatical subject |
| Reversed | X S Y | Y R X | Decline both |

| Prompt family | Left | Right | Above | Below | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| True | 16 | 16 | 16 | 16 | 64 |
| Reversed | 16 | 16 | 16 | 16 | 64 |
| Object only | — | — | — | — | 64 |

The 192 prompt instances contain 140 distinct strings, 32 object classes and 26 unordered class pairs. Each photo contributes two true/reversed minimal pairs plus two object-only prompts. Selecting either candidate on an unsupported prompt is a false approval. We checked all six expressions for uniqueness within each photo, parsed the subject and direction independently, reversed candidate labels, mirrored the geometry and verified that flipping the relation changes the reference.

![Figure 2. Constructed example of the six matched prompts with both subjects](02-design.png)

### Issue #86 · 3 · Randomization and units

Each photograph is assigned to either hidden first or shown first. Its six prompts and two candidates appear in both periods. Randomization uses seed 86 with separate deterministic streams for role order, candidate order, expression order and visibility sequence. Both subject roles appear for every relation. Each axis has eight photos in each sequence, eight with X at the smaller coordinate and eight presenting candidate X first. Marginal balance does not guarantee every nuisance combination is balanced.

| Axis | Photos | Hidden first | Shown first | Prompts | Offers before crossover | Verify slots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Horizontal | 16 | 8 | 8 | 96 | 192 | 384 |
| Vertical | 16 | 8 | 8 | 96 | 192 | 384 |
| Total | 32 | 16 | 16 | 192 | 384 | 768 |

The primary outcome is the rate of reversed prompts with at least one accepted box. We average the two reversed prompts per photograph and then weight every photo equally. The reported change is shown minus hidden, in percentage points. A positive change means more false approvals with the prior visible. We score true subject hits, object hits, rival approvals, two accepted candidates, explicit withholding and gross upward and downward transitions separately. The interaction is the true-hit change minus the reversed-error change.

The unit of inference is the photograph. Neither the 768 schedule slots nor the repeated synthetic variants increase the number of independent photos. See the [full crossover design](design.csv).

![Figure 3. Counterbalanced two-period visibility assignments within each axis](03-crossover.png)

### Issue #86 · 4 · What changed in the serialized Verify request

The [offline adapter](payload.py) uses the project’s existing Verify request builder and the same neutral instructions, response choices, photograph dimensions, marked candidate, image bytes, model identifier and quoted wording in both periods. Each request carries one marked box. The optional final text block is the sole difference. The hidden payload omits it entirely. Request identity and the prior commitment are bound outside the outgoing body.

| Design | Photos | Marked images | Candidate pairs | Base slots | Serialized local bodies | Prior-invariant hidden bodies | Context-only comparisons |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fabricated | 16 | 32 | 192 | 384 | 1,920 | 192 / 192 | 960 / 960 |
| Photo panel | 32 | 64 | 384 | 768 | 3,840 | 384 / 384 | 1,920 / 1,920 |
| Total | 48 | 96 | 576 | 1,152 | 5,760 | 576 / 576 | 2,880 / 2,880 |

The five prior variants used a point inside the subject, a point inside the rival or an explicit multiple, unidentifiable or invalid answer. Each variant was held fixed across the two arms. For every candidate comparison the five hidden bodies were byte-identical. The five visible bodies differed. Removing the optional block exactly reproduced the hidden body for every variant. The private checker reconstructed the expected one-pixel frame and verified the marked raster against the source. [Serialization audit](payload-audit.csv)

These were offline byte comparisons. We have not tested live endpoint acceptance, service-side state, provider cache behavior, billing or model reactions. The public synthetic runner verifies its own schedule and receipt logic without needing the underlying project modules or real images.

![Figure 4. Visibility isolation for the two schedules and all five priors](04-isolation.png)

### Issue #86 · 5 · All 16 synthetic response patterns

The two designs used the same scorer, program definitions and blinded slot checks. “Photo schedule” means the frozen real-photo layout with programmed approvals. Every rate below is synthetic. The table gives the photo schedule’s absolute rates and the two programmed visibility contrasts. H = prior hidden. V = prior visible. The 16-scene design gives the same rates except the one-photo challenge.

| Program | False H | False V | True hit H | True hit V | Δ false, 32 | Δ false, 16 | Δ true, 32 | Interaction, 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle` | 0% | 0% | 100% | 100% | 0 | 0 | 0 | 0 |
| `invert` | 100% | 100% | 0% | 0% | 0 | 0 | 0 | 0 |
| `noun` | 100% | 100% | 100% | 100% | 0 | 0 | 0 | 0 |
| `shown_error` | 0% | 100% | 100% | 100% | +100 | +100 | 0 | −100 |
| `hidden_error` | 100% | 0% | 100% | 100% | −100 | −100 | 0 | +100 |
| `first_box` | 100% | 100% | 50% | 50% | 0 | 0 | 0 | 0 |
| `period2` | 50% | 50% | 50% | 50% | 0 | 0 | 0 | 0 |
| `carry` | 50% | 0% | 50% | 0% | −50 | −50 | −50 | 0 |
| `single` | 0% | 3.125% | 100% | 100% | +3.125 | +6.25 | 0 | −3.125 |
| `both` | 100% | 100% | 100% | 100% | 0 | 0 | 0 | 0 |
| `none` | 0% | 0% | 0% | 0% | 0 | 0 | 0 | 0 |
| `prior_subject` | 0% | 100% | 100% | 100% | +100 | +100 | 0 | −100 |
| `prior_rival` | 0% | 100% | 100% | 0% | +100 | +100 | −100 | −200 |
| `prior_multiple` | 0% | 0% | 100% | 0% | 0 | 0 | −100 | −100 |
| `prior_unidentifiable` | 0% | 0% | 100% | 0% | 0 | 0 | −100 | −100 |
| `prior_invalid` | 0% | 0% | 100% | 0% | 0 | 0 | −100 | −100 |

The correct oracle selected only supported subjects. The polarity inversion accepted false relations and rejected true ones. The subject-only program accepted the named subject even for an impossible relation. The first-candidate control always chose the first offer and hit the correct subject on half of the supported prompts. The perfect and inverted programs both have zero visibility effects despite opposite accuracy. Absolute rates must accompany every contrast.

In the prior-following tests, the hidden arm uses the oracle. A visible prior pointing to the rival makes both the true-hit and object-only rates fall by 100 points, while false approval rises by 100. The change in discrimination is therefore −200 points. Each of the three non-unique priors withholds both boxes when visible. The always-accept fixture had 100% true hits but also accepted both boxes on all 192 prompts per arm. The abstention fixture had no positive responses. [Per-arm counts](synthetic-outcomes.csv) · [All effects and transitions](synthetic-effects.csv)

![Figure 5. Synthetic behaviors with similar visibility contrasts and different accuracy](05-signatures.png)

### Issue #86 · 6 · The critical diagnostic is carryover

A previous response could affect the next evaluation through a shared context. The synthetic controls deliberately separate an effect of the current condition, an effect of time alone and an effect of earlier exposure. All values below are percentage-point changes in reversed false approval.

| Program | Hidden first | Shown first | Pooled | First period alone | Second period alone |
| --- | ---: | ---: | ---: | ---: | ---: |
| Visible-only error | +100 | +100 | +100 | +100 | +100 |
| Hidden-only error | −100 | −100 | −100 | −100 | −100 |
| Accept only during period two | +100 | −100 | 0 | 0 | 0 |
| Accept only after previous exposure | 0 | −100 | −50 | 0 | −100 |

The period-only control gives a pooled zero even though 32 reversed prompts gained a false approval and 32 lost one. By contrast, the carryover-only control generates a −50 point pooled estimate with **zero direct visibility effect programmed**. The first period is clean. The second period generates the entire signal. A small exact probability in this setting can detect an assignment effect but cannot identify its direct cause.

The sequence-specific checks were registered. We added a **secondary first-period-only diagnostic** during review, preserving the original score. The period-specific comparison uses different randomized groups within a period. It is distinct from following the same photos across the two arms. [All period comparisons](periods.csv) · [Diagnostic code](periods.py)

![Figure 6. Sequence-specific contrasts for direct visibility, time-only and carryover controls](06-periods.png)

### Issue #86 · 7 · Paired uncertainty and exact assignment test

We used 20,000 paired whole-photo bootstrap draws within axis × sequence strata, NumPy PCG64 seed 42 and linear percentiles. The sharp-null randomization test holds both period outcomes fixed and reallocates visibility order within each axis, preserving balance. The two-sided tail includes assignments whose absolute contrast equals or exceeds the observed one. An independent implementation enumerated each axis’s balanced subsets, combined their frequency distributions and matched the dynamic-programming counts.

| Design | Assignments | One-photo effect | Paired 95% range | Leave-one-out range | Single-photo exact p |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 fabricated | 4,900 | +6.25 | [0, +18.75] | [0, +6.667] | 1 |
| 32 photo schedule | 165,636,900 | +3.125 | [0, +9.375] | [0, +3.226] | 1 |

For the single-photo challenge the absolute statistic is unchanged under relabeling, giving exact p = 1. All other photos are unchanged. The test recovered the specified +100/N points. This demonstrates photo-level weighting and the limits of a rare signal. It is not a power estimate for real responses.

| Control | 32-photo Δ false | 95% range | Tail / 165,636,900 | 16-scene Δ false | 95% range | Tail / 4,900 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle` | 0 | [0, 0] | 165,636,900 | 0 | [0, 0] | 4,900 |
| `invert` | 0 | [0, 0] | 165,636,900 | 0 | [0, 0] | 4,900 |
| `noun` | 0 | [0, 0] | 165,636,900 | 0 | [0, 0] | 4,900 |
| `shown_error` | +100 | [+100, +100] | 2 | +100 | [+100, +100] | 2 |
| `hidden_error` | −100 | [−100, −100] | 2 | −100 | [−100, −100] | 2 |
| `first_box` | 0 | [0, 0] | 165,636,900 | 0 | [0, 0] | 4,900 |
| `period2` | 0 | [0, 0] | 165,636,900 | 0 | [0, 0] | 4,900 |
| `carry` | −50 | [−50, −50] | 2 | −50 | [−50, −50] | 2 |
| `single` | +3.125 | [0, +9.375] | 165,636,900 | +6.25 | [0, +18.75] | 4,900 |
| `both` | 0 | [0, 0] | 165,636,900 | 0 | [0, 0] | 4,900 |
| `none` | 0 | [0, 0] | 165,636,900 | 0 | [0, 0] | 4,900 |
| `prior_subject` | +100 | [+100, +100] | 2 | +100 | [+100, +100] | 2 |
| `prior_rival` | +100 | [+100, +100] | 2 | +100 | [+100, +100] | 2 |
| `prior_multiple` | 0 | [0, 0] | 165,636,900 | 0 | [0, 0] | 4,900 |
| `prior_unidentifiable` | 0 | [0, 0] | 165,636,900 | 0 | [0, 0] | 4,900 |
| `prior_invalid` | 0 | [0, 0] | 165,636,900 | 0 | [0, 0] | 4,900 |

Constant effects or constant effects within a stratum can give point intervals by construction. The 32-photo carryover fixture had two extreme assignments among 165,636,900, the same tail as the direct +100-point fixture. These exact probabilities belong to deterministic controls. They cannot establish a finding about a real model. [Compressed anonymous photo counts](synthetic-counts.csv)

![Figure 7. Single-photo scaling and exact randomization test denominators](07-statistics.png)

### Issue #86 · 8 · Fault injection and missing evidence

| Test family | Per design | Across designs | Behavior checked |
| --- | ---: | ---: | ---: |
| Coverage and seal | 5 | 10 | Missing, duplicate, empty, substituted and altered evidence |
| Slot and response identity | 11 | 22 | Task, request, schedule, arm, prior, period, candidate, fixture and response binding |
| Invalid prior | 8 | 16 | Foreign identity, invalid status, out-of-range coordinates and missing fields |
| Other input checks | 4 | 8 | Image binding, text binding, extra fields and overlapping boxes |
| Serialized content | 12 | 24 | History, metadata, tools, leakage, ordering, image and labels |
| Total | 40 | 80 | All stopped scoring as expected |

The 80 checks represent 40 failure modes repeated under two schedules. Valid receipts in reverse arrival order reproduced the scores. A changed binding failed even when the synthetic checksum was recomputed. A valid recorded mismatch, tie, multiple response, unidentifiable response or invalid expression was distinct from absence of a receipt. No live receipts were produced.

A supplementary challenge repeated five controls on both schedules, removed each arm in turn and verified all 20 incomplete batches were refused. It also checked invariance when the input names and rectangles were swapped together. A receipt digest checks internal consistency and is not a provider signature. [Detailed failure catalogue](negative-tests.csv)

![Figure 8. Which malformed inputs and missing-arm batches were rejected](08-diagnostics.png)

### Issue #86 · 9 · Panel limitations and data custody

| Geometry check | Horizontal | Vertical | Minimum requirement |
| --- | ---: | ---: | ---: |
| Frame separation | 5.7813% | 5% | 5% of the relevant frame dimension |
| Perpendicular overlap | 33.913% | 58.5714% | 25% of the smaller projected extent |
| Smaller object area | 1.2063% | 0.7734% | 0.5% of the photograph |
| Median smaller / larger area | 26.4796% | 41.7286% | Report only |

Of the 32 photographs, 29 came from the Open Images training split, one from validation and two from test. Seventeen had two manual boxes, eleven mixed and four human-verified proposals. Nine photographs had a smaller object below 2% of area. Nine had an occlusion flag and ten a boundary flag. These flags overlap. Four had missing rotation metadata. Orientation was screened visually and decoded rasters had normal orientation. The noun pairs are not uniform. One unordered pair occurs six times. [All geometry summaries](geometry.csv)

The criteria enforce directional separation. They do not ensure that an independently authored phrase has one human-agreed interpretation. Dense scenes, repeated object classes and difficult spatial arrangements are underrepresented. Repeated templates and source concentration limit generalization. The release contains no pilot photos, candidate overlays, private labels, source identifiers, exact real-photo expressions or per-photo links. The restricted roster, keys, bindings and attribution are retained separately.

![Figure 9. Source split, geometry and limits of the fresh sample](09-integrity.png)

### Issue #86 · 10 · Decision for the next stage

**The offline evaluator passed. The scientific question remains open.** Neither synthetic discrimination nor a synthetic visibility effect can clear a scientific, human-review or private-data gate. No live evaluation, paid follow-up, source release or training has been scheduled.

1. Before any live comparison, review data clearance and pilot scope on [Issue #73](https://github.com/engichang1467/softwhere/issues/73). Freeze the target model, runtime, exact transport settings, credit guard, no-retry policy, failure handling and causal estimands before observing outputs.
2. Verify stateless isolation in the actual transport. Keep the exact same first Locate response across both offers and periods on a given prompt. Preserve gross repairs, supported-target losses, dual positives, abstentions and failures.
3. Report first-period randomized results, both sequences, four directions and object controls. Avoid filtering on later verification or successful object-only localization. Treat carryover or incomplete receipts as threats to interpretability.
4. Determine sample size for confirmation from a prospectively chosen valid-loss tolerance and sufficient independent photos. Reserve disjoint contributors and independently authored wording. This pilot by itself does not meet such a requirement.
5. Keep [Issue #80](https://github.com/engichang1467/softwhere/issues/80) and [Issue #76](https://github.com/engichang1467/softwhere/issues/76) gated. [Issue #77 training](https://github.com/engichang1467/softwhere/issues/77) and [Issue #74 historical replay](https://github.com/engichang1467/softwhere/issues/74) stay paused.

![Figure 10. Conditions for a separately approved live pilot](10-decisions.png)

### Issue #86 · Reproduction and implementation record

The [preregistration](preregistration.md) went live at 13:08:19 UTC on 30 December 2026. The panel and schedule were frozen at 13:19:00 UTC. The private native-payload commitments were frozen at 13:22:34 UTC, and the combined synthetic output export finished at 13:23:12 UTC. One image-review sheet was redisplayed. A coordinator lookup used the wrong filename for the source credits and stopped before the panel preflight. After that fix, JSON conversion of a NumPy scalar failed during export. We normalized scalar types and reran the deterministic scorer using the same sealed schedule and request bindings. No enrollment, thresholds or response programs changed. No paid requests were repeated.

Use a full copy of the release folder with Python 3.11 or later and NumPy. The run used Python 3.12.16 and NumPy 2.5.5.

```bash
python3 visibility.py
python3 periods.py
python3 verify.py
```

The [evaluator](visibility.py) includes the deterministic fabricated examples, randomized schedule, synthetic receipt checker, score computation, bootstrap and assignment test. The [verifier](verify.py) checks hashes and reruns the numerical and aggregate controls. The [visibility adapter](payload.py) takes the project’s pure Verify builder as a dependency for native serialization. The public test is sufficient for synthetic inference checks. Reproducing the full source audit or native marked-image preflight requires the restricted archive and project modules.

The five AI agents also reviewed the final interpretation. Sagan checked the randomization test and carryover risk, Hegel the matched design, Descartes the payload and receipt contract, Carson the eligibility and transfer limitations, and Planck the synthetic failure controls.

The source metadata and box annotations were drawn from [Open Images](https://storage.googleapis.com/openimages/web/download_v7.html). The [source terms and attribution notes](https://storage.googleapis.com/openimages/web/factsfigures_v7.html) distinguish the annotation license from image licenses and their disclaimer. Only records marked CC BY 2.0 with the required credits were considered. The private preparation removed metadata, resized the longer side to at most 640 pixels and added one marker per candidate. No source images are included here.
