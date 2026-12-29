## Issue #86 · Offline point-inside-box replay

**29 December 2026 · Keep the review defaults unchanged.** With Luna, requiring the point to fall inside the proposed box removed 23 incorrect approvals while costing four supported approvals. With Astra, the same check changed no decisions. Neither workflow satisfied both criteria for an unqualified recommendation.

[11-page research PDF](offline-point-inside-box.pdf) · [All aggregate results](geometry.json) · [Offline verifier](public_reconcile.py)

[Registered replay protocol](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8188055792) · [Prior anchoring results](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8187664640) · [Original registration](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8185144179) · [Screening tie amendment](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8185295373)

**New API calls 0 · Incremental inference cost $0.00 · Training updates 0.** The five-agent study ran on the existing cloud VM. The live training job and full frozen replay stayed paused.

### Issue #86 · The decision in two numbers

| Model | Unique-point errors | Inside-box errors | Change per 100 offers | Adjusted 97.5% interval | New supported losses | Decision |
|---|---:|---:|---:|---:|---:|---|
| Luna | 27/256 | 8/256 | **−7.42** | [−11.33, −3.91] | **4** | Fewer errors, retention safeguard failed |
| Astra | 6/256 | 6/256 | 0.00 | [0.00, 0.00] | 0 | No evidence of further benefit |

The two requirements applied separately to each model. The upper bound for the error change had to fall below zero, and the stricter rule had to lose no additional supported approvals. We kept both requirements after seeing the results. The margin was deliberately strict. It is a decision rule on this sample, with no claim of population noninferiority.

### Issue #86 · 1. The three checks

We reused 64 CC0 development photographs, 128 expressions and the 2,304 receipts from the [earlier study](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8187664640). The previous raw and unique-point results were already known. We posted the replay protocol before computing the new geometric outcomes. These findings are retrospective and exploratory. AI-authored descriptions and rectangles provide the provisional references.

| Rule | Accept the box when |
|---|---|
| R · Raw approval | Verify explicitly approved it |
| U · Unique point | R passed and that model gave a unique point on its clean, unmarked image |
| G · Point inside | U passed and that point falls inside the offered rectangle |

The gate uses the model’s own unmarked, prior-hidden experimental point (`none0`). Verify had already seen the offered outline and the shared Luna prior. We kept those judgments fixed. We did not use the marked-image localization, the Luna screening point, an answer label or a different model’s point to decide containment. Coordinates are original integer pixels, with left and top included and right and bottom excluded. No clipping, dilation or nearest-box assignment was applied.

Each model judged two offers per expression. The 96 intended references were scored as supported. The 160 probes consisted of 96 distractors paired with positive expressions, 32 ambiguous offers and 32 absent-object offers. Withholding a supported offer and approving a probe each count as one error. Both offers always remain in the denominator. A rule can withhold an existing approval without changing the model’s answer.

![Figure 1. How one proposed pair moves through the three nested checks](01-rules.png)

### Issue #86 · 2. All three rules on both models

| Model | Rule | Supported kept /96 | Probes approved /160 | Total errors /256 | Error rate | Both boxes approved /128 | Photos with errors /64 |
|---|---|---:|---:|---:|---:|---:|---:|
| Luna | Raw | 94 | 50 | 52 | 20.31% | 30 | 34 |
| Luna | Unique | 94 | 25 | 27 | 10.55% | 20 | 20 |
| Luna | Inside | 90 | 2 | 8 | 3.13% | 0 | 8 |
| Astra | Raw | 94 | 3 | 5 | 1.95% | 0 | 5 |
| Astra | Unique | 90 | 0 | 6 | 2.34% | 0 | 5 |
| Astra | Inside | 90 | 0 | 6 | 2.34% | 0 | 5 |

The three decisions are nested on every offer. The unique-point requirement removed 25 Luna probe approvals while retaining all 94 supported approvals that raw Verify granted. For Astra, it removed three false approvals and four supported approvals. Astra already had zero approved probes at U. Any further containment changes could only have increased Astra’s errors.

The two rectangles on each image were disjoint. A single point can fit inside at most one of them. Zero double approvals under G therefore follow from the rule itself.

![Figure 2. Supported losses and incorrect approvals under each rule](02-errors.png)

### Issue #86 · 3. Where the improvements came from

| Model | Offer class | Raw | Unique | Inside | Inside minus unique |
|---|---|---:|---:|---:|---:|
| Luna | Supported | 94 | 94 | 90 | −4 |
| Luna | Distractors | 18 | 18 | 0 | −18 |
| Luna | Ambiguous | 29 | 7 | 2 | −5 |
| Luna | Absent | 3 | 0 | 0 | 0 |
| Astra | Supported | 94 | 90 | 90 | 0 |
| Astra | Distractors | 0 | 0 | 0 | 0 |
| Astra | Ambiguous | 3 | 0 | 0 | 0 |
| Astra | Absent | 0 | 0 | 0 | 0 |

The counts are approvals. We want to retain supported approvals and remove probe approvals. Luna retained 90/96 supported references instead of 94/96, a decline of **4.17 percentage points**. Its probe acceptance fell from 25/160 to 2/160, a decrease of **14.38 percentage points**. The two remaining false approvals were both ambiguous offers. The rule eliminated positive distractor approvals under these conditions, yet a click inside a box still does not show that an ambiguous expression has a unique answer.

![Figure 3. Supported offers, distractors, ambiguous offers and absent-object offers](03-offers.png)

### Issue #86 · 4. Paired changes on the same offers

| Model | Comparison | Correct in both | Errors repaired | New errors | Wrong in both | Net error change |
|---|---|---:|---:|---:|---:|---:|
| Luna | Raw → Unique | 204 | 25 | 0 | 27 | −25 |
| Luna | Unique → Inside | 225 | 23 | 4 | 4 | −19 |
| Luna | Raw → Inside | 200 | 48 | 4 | 4 | −44 |
| Astra | Raw → Unique | 247 | 3 | 4 | 2 | +1 |
| Astra | Unique → Inside | 250 | 0 | 0 | 6 | 0 |
| Astra | Raw → Inside | 247 | 3 | 4 | 2 | +1 |

For Luna, G versus U changed 27 offers on 24 expressions across 20 photographs. Repairs occurred on 19 photos and new losses on four, with three photos in both categories. **Seventeen photos improved on balance, 46 had the same error count and one became worse.** Counting only net-worse photos would conceal three of the four photos with lost supported references.

At the expression level, 22 had at least one repair and four had a new loss. Two experienced both. The number of positive expressions where Luna kept the intended box and rejected its distractor rose from 77 to 90 out of 96. Astra remained at 90 under U and G.

![Figure 4. Where repairs and losses coexist in the same expression or photograph](04-transitions.png)

### Issue #86 · 5. How much does a missed target cost?

For this panel, let a withheld supported offer cost *w* times as much as an approved probe. The change in Luna's weighted error from U to G is **4w − 23**. At equal weight it saves 19 errors. At weight five it saves three weighted units. At weight ten it costs 17 additional units. The break-even weight is **5.75**. This trade-off concerns the cost of a decision, independent of model pricing.

![Figure 5. How the relative cost of losing an intended match changes the decision](05-tradeoff.png)

### Issue #86 · 6. Same 32-expression Astra budget

We reused the frozen uncertainty and random lists from the original experiment. They agreed on 11 expressions. Both offers and the model-specific clean point travel together. The uncertainty rank used the earlier screening flags for nonunique points, low wording confidence, small probability margin and near-coincident points. No geometric result was used to re-rank a prompt.

| Rule | Luna alone | Astra alone | Ranked 32 | Frozen random 32 | Uniform expectation | Central 95% of random schedules |
|---|---:|---:|---:|---:|---:|---|
| Raw | 52 | 5 | 31 | 39 | 40.25 | 34–46 |
| Unique | 27 | 6 | 21 | 24 | 21.75 | 17–26 |
| Inside | 8 | 6 | 7 | 9 | 7.5 | 5–10 |

Counts are errors out of 256. Every expression has inclusion probability 32/128 under uniform selection. The expected error count under G is therefore 0.75 × 8 + 0.25 × 6 = **7.5**. Ranked routing kept 90 supported approvals and accepted one probe. The fixed random draw kept 89 and accepted two probes. The apparent two-error advantage over one draw falls to **half an error**, or 0.195 percentage points, against the uniform expectation.

Under G, replacing Luna with Astra improved seven expressions by one error, worsened five by one and left 116 unchanged. Two independent counting methods agreed on the exact distribution over all size-32 subsets. **24.98%** made fewer errors than the ranked policy, **24.74%** tied it and **50.29%** made more. The central range of 5–10 errors describes scheduling choices on these photos. It is neither a confidence interval across photographs nor a test of the router's generalization.

The comparison represents 96 Astra recheck calls per list in a prospective deployment. All judgments already existed. No recheck was purchased for this replay. Matching the number of calls need not equalize token costs.

![Figure 6. All size-32 random schedules and the frozen ranked and random lists](06-routing.png)

### Issue #86 · 7. Sensitivity to showing the earlier answer

For this registered secondary analysis we switched from `none0` to the same model’s unmarked, prior-displayed point (`none1`). The Verify offers and routing lists remained unchanged.

| Model or route | Hidden U | Hidden G | Displayed U | Displayed G |
|---|---:|---:|---:|---:|
| Luna | 27 | 8 | 21 | 6 |
| Astra | 6 | 6 | 5 | 7 |
| Uncertainty | 21 | 7 | 16 | 6 |
| Frozen random | 24 | 9 | 19 | 7 |

When the earlier answer was visible, Luna removed 18 false approvals and lost three supported approvals. Astra lost two supported approvals with no compensating repairs. Model and workflow effects remain entangled. Both models used Responses for pointing. Luna used Decisions and Astra used Responses for Verify. This experiment cannot isolate endpoint effects.

![Figure 7. Sensitivity to displaying the earlier Luna screening answer](07-prior.png)

### Issue #86 · 8. Post hoc checks of the four losses

**These checks were added after observing the registered result.** All four newly withheld Luna references had a unique point outside both proposed boxes. None fell exactly on an excluded right or bottom edge. None was one pixel outside the intended rectangle. Three lay within 1% of the image diagonal from the nearest included pixel and one was farther away. We did not adjust any box, tune a tolerance or evaluate an additional decision rule.

Astra retained all four references using its own geometric check. The frozen uncertainty list included one of the four, and the frozen random list also included one. The models shared one error under G. Luna alone made seven, while Astra alone made five. Always substituting Astra on cases identified after looking at the reference would leak outcome information. These counts describe overlap only.

![Figure 8. Post hoc analysis of boundary cases and cross-model disagreements](08-overlap.png)

### Issue #86 · 9. Confirmation checks on the analysis

| Error change in percentage points | Estimate | Nominal 95% | Adjusted 97.5% | Drop-one-photo range |
|---|---:|---|---|---|
| Luna · Inside − Unique | −7.42 | [−10.94, −4.30] | [−11.33, −3.91] | [−7.94, −6.75] |
| Astra · Inside − Unique | 0.00 | [0.00, 0.00] | [0.00, 0.00] | [0.00, 0.00] |

The two primary comparisons used 20,000 stratified paired whole-photo bootstrap draws with seed 42. Each draw retained 32 ordinary, 16 ambiguity and 16 absence photographs sampled with replacement. Repeated photos were counted at each occurrence. Every photo contributed both expressions, both offers and both model outcomes. We used linear percentile interpolation. The two-sided Bonferroni intervals use the 1.25th and 98.75th percentiles. Secondary intervals in the downloadable table are descriptive.

An independent implementation reproduced both registered intervals. As a further **post hoc numerical check**, we calculated exact percentiles of the empirical stratified resampling distribution from the [grouped change counts](paired-histogram.csv). For Luna they were [−11.33, −3.52] percentage points. The upper endpoint differs from the registered simulation by one offer out of 256. We retained the registered estimate. Astra’s pair differences were zero throughout. A constant empirical interval cannot demonstrate equivalence in a new population.

![Figure 9. Paired intervals, exact empirical quantiles and leave-one-photo-out changes](09-uncertainty.png)

### Issue #73 · Scientific decision and next experiment

**Keep the defaults.** Luna’s geometric gate prevented incorrect approvals on this panel while discarding supported references. Astra had no remaining false approvals to repair under U. This demonstrates a filtering trade-off. The model generated no new points or answers, and the exercise cannot establish better visual grounding, human accuracy or dataset-wide validity.

The recommended next test is a separately preregistered disagreement review. Flag a proposed approval when a clean point falls outside the box, before consulting the reference. Test whether an independent second opinion preserves supported offers at an equal call budget. Compare against these three frozen rules and uniform selection. Confirm the design on fresh independently established references before any scientific release.

[Issue #80](https://github.com/engichang1467/softwhere/issues/80), [Issue #76](https://github.com/engichang1467/softwhere/issues/76) and [Issue #77](https://github.com/engichang1467/softwhere/issues/77) remain on hold. This study changes no production thresholds or training defaults.

### Issue #86 · Evidence and reproducibility

- [Replay registration](preregistration.md) · [Full aggregate results](geometry.json) · [Post hoc diagnostics](diagnostics.json)
- [24 rule and route summaries](verification.csv) · [24 paired decision comparisons](changes.csv) · [96 offer-class breakdowns](offer-classes.csv)
- [36 paired contrasts](intervals.csv) · [Photo-change histogram](paired-histogram.csv) · [Routing comparisons](routing.csv) · [Exact random distributions](random-schedules.csv)
- [Decision rules and bootstrap](replay_rules.py) · [Aggregate verifier](public_reconcile.py) · [SHA-256 checksums](SHA256SUMS.txt)

Run the verification command from the evidence directory with Python 3.11+ and NumPy installed. The checks use no API key or external data.

```bash
python3 -B public_reconcile.py
```

The offline reader used immutable SQLite access and a process-level network and executable-launch block. It validated both sealed ledgers, the original 2,304-task schedule and the frozen routing commitment. The first 90 and remaining 2,214 receipts appeared once. We carried forward the single unresolved wording tie without inventing its answer. All 512 Verify calls were resolved. All eight earlier R and U counts across models and routes reproduced. The separate earlier 891-call calibration stayed untouched.

Two isolated executions returned identical aggregate bytes. Synthetic checks covered 367 geometry cases, 62 malformed inputs, 14 binding and integrity failures, 31 exact-routing comparisons and two bootstrap comparisons. The five agents contributed rule checks, independent implementations, integrity tests, routing calculations, statistical assessment and research review. Full reconstruction of provider decisions requires protected records. The public verifier reproduces both primary intervals and the exact random-schedule arithmetic from aggregate counts.

| Commitment | SHA-256 |
|---|---|
| Replay registration | `2a521ac487d688cd83792b9284d2f66b62c577035d9cb0c189a87c81238cf9a5` |
| Analysis file manifest | `6c3e7f6a76fc592294a9740b348387558a9cc5fb7e05d1cd4e4404cabd4bae3b` |
| Main results | `8c3c8b4a6f7b4eaaa38c0cfe4a25e0a6be5d5eb3af4a446c800b5245522ac04a` |
| 11-page PDF | `9ade2ff4a9ab945cb9c00f0f305d63a0794c0cfb84bd0ef7f8fa7208e9e9dde7` |
