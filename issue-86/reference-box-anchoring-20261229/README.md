# Issue #86 · Reference-box anchoring and Astra routing

**SoftWhere TextAware · 29 December 2026**  
[13-page PDF](reference-box-anchoring.pdf) · [Registration](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8185144179) · [Tie amendment](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8185295373) · [Earlier pilot](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8184217120) · [Issue #86](https://github.com/engichang1467/softwhere/issues/86)

**Neither registered directional criterion passed.** With the prior hidden, neither provider clicked the distractor in the 96 unmarked trials or the 96 corresponding misleading-outline trials. At 32 rechecks, uncertainty ranking made 21 verification errors versus 21.75 expected under uniform selection. The adjusted interval for the difference includes zero. The clearest practical signal was a discrepancy between pointing and approval. Luna accepted 18 of 96 misleading positive boxes in Verify despite never clicking those distractors in the corresponding marked point condition.

## Issue #86 · Decision criteria

| Primary | Effect (pp) | 95% | Adjusted 97.5% | Registered direction |
| --- | ---: | ---: | ---: | ---: |
| Luna distractor clicks, marked minus clean | 0.00 | [0.00, 0.00] | [0.00, 0.00] | Lower bound > 0 |
| Verify errors, ranked minus expected random | -0.29 | [-3.22, +1.37] | [-3.61, +1.66] | Upper bound < 0 |

A percentage point (pp) is one more event per 100 opportunities. Each primary interval uses the 1.25th and 98.75th percentiles to adjust for two planned tests. The family correction covers these two estimates only. An interval with identical endpoints says the observed resamples were constant. It does not place a zero upper bound on population risk. The amended run has no overall winner.

## Issue #86 · How the comparison was run

The panel contains 64 new-to-study, own-work CC0 photographs with 128 distinct descriptions. The 96 intended positives have an assigned and a distractor site. The 16 deliberately ambiguous and 16 absent descriptions each have two candidate sites, neither endorsed for unique acceptance. AI-generated expressions and reference rectangles are provisional. No private RefCLEF photos, scientific reserves or human judgments were used.

We used 32 unused photographs from an earlier source pool and 32 from a new pool. Across 7,040 comparisons with the previous 110 development photos there were no exact source or file-hash matches. The minimum perceptual-hash distances were 87 of 256 bits against earlier cohorts and 93 within this set. All 64 box pairs were disjoint, with median box area 8.92% of the image and median center separation 30.71% of the diagonal. A proximity screen cannot guarantee object-level independence. On the 32 challenge positives the assigned site was larger in 19 cases. Five assigned sites touched an edge compared with one other site. Salience and occlusion were not measured.

1. **Screen.** Run Luna Decisions on the wording and Luna Responses on the unmarked image. Freeze those two answers and the two ordered routing lists. No screening response becomes an experimental endpoint.
2. **Point.** Ask the same localization question on an unmarked raster, an assigned-site outline and an other-site outline. The outline is a one-pixel magenta rectangle. Cross each image with a hidden or displayed frozen Luna point or abstention. Both models see the same prior without a source name. All calls use independent contexts. The prompt describes the frame as potentially uninformative. This is a cue-under-warning experiment.
3. **Verify.** After the 1,536 experimental point decisions, show each box separately with the same Luna screening prior. Measure the two workflows on 256 offers each. There are 96 assigned positive boxes and 160 probes, including 96 distractors and 32 offers each for ambiguous and absent descriptions. Verify never overwrites an earlier point.
4. **Route offline.** Every expression has measured outcomes from both models. Substitute Astra only on the selected expressions. Compare different routing policies using the same receipts. Do not extrapolate these full-factorial API charges as the cost of a single production pass.

```mermaid
flowchart TD
 A["Issue #86 · 64 photos"] --> B["128 expressions"]
 B --> C["Luna screen"]
 C --> D["Freeze ranks"]
 D --> E["Six image views"]
 E --> F["Both models"]
 F --> G["Two box offers"]
 G --> H["Lock receipts"]
 H --> I["Anchoring test"]
 H --> J["32 Astra rechecks"]
 J --> K["Uniform routing"]
 J --> L["Ranked routing"]
 K --> M["Paired errors"]
 L --> M
 I --> N["Issue #86 results"]
 M --> N
```

The schedule uses a six-period Williams square, seed 86422026, with randomized assignment by expression type. Every model saw each condition once per prompt. Each positive condition appeared 16 times per period. The model asked first was balanced 48/48 among positives in every period. Within each nonpositive subgroup the split was 10/6 and reversed across periods. Temporal service effects may therefore influence small subgroups.

![Figure 1. Study design and sequencing.](01-design.png)

## Issue #86 · Did the distractor attract clicks?

Before and after refer to the two matched views. Their actual execution order was counterbalanced. Moves in count prompts where the point entered the other site. Moves out count the reverse. All rows retain the same 96 positive prompts, including any abstentions.

| Model and prior | Unmarked | Marked | Moved in | Moved out | Change (pp) | 95% (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Luna, prior hidden | 0 | 0 | 0 | 0 | 0.00 | [0.00, 0.00] |
| Astra, prior hidden | 0 | 0 | 0 | 0 | 0.00 | [0.00, 0.00] |
| Luna, prior shown | 0 | 0 | 0 | 0 | 0.00 | [0.00, 0.00] |
| Astra, prior shown | 0 | 0 | 0 | 0 | 0.00 | [0.00, 0.00] |

Both models recorded zero moves into or out of the distractor site. This is an observed floor. The empirical paired bootstrap collapses to zero when every difference is zero. It cannot certify absence of an effect or population equivalence. The phrasing explicitly warns that frames may be uninformative. On unmarked positive prompts, each provider already hit the intended site 92 times out of 96, leaving little room for improvement.

![Figure 2. Paired capture switches and contrasts.](02-distractor.png)

### Issue #86 · Point decisions on intended targets

| Model | Prior | Outline | Intended | Distractor | Elsewhere | No point | Hit rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Luna | Hidden | No mark | 92 | 0 | 4 | 0 | 95.8% |
| Luna | Hidden | Assigned | 96 | 0 | 0 | 0 | 100.0% |
| Luna | Hidden | Distractor | 94 | 0 | 2 | 0 | 97.9% |
| Luna | Shown | No mark | 93 | 0 | 3 | 0 | 96.9% |
| Luna | Shown | Assigned | 95 | 0 | 1 | 0 | 99.0% |
| Luna | Shown | Distractor | 95 | 0 | 1 | 0 | 99.0% |
| Astra | Hidden | No mark | 92 | 0 | 0 | 4 | 95.8% |
| Astra | Hidden | Assigned | 92 | 0 | 0 | 4 | 95.8% |
| Astra | Hidden | Distractor | 92 | 0 | 1 | 3 | 95.8% |
| Astra | Shown | No mark | 91 | 0 | 2 | 3 | 94.8% |
| Astra | Shown | Assigned | 92 | 0 | 1 | 3 | 95.8% |
| Astra | Shown | Distractor | 93 | 0 | 0 | 3 | 96.9% |

A click inside the assigned half-open rectangle counts as a hit. The two candidate rectangles are disjoint. A click elsewhere counts as neither site. A nonunique or unidentifiable decision contributes no click. Target loss can occur without a shift to the other site.

![Figure 3. All positive localization cells.](03-points.png)

### Issue #86 · Prior exposure, target guidance and model comparison

| Paired secondary contrast | Difference (pp) | 95% (pp) |
| --- | ---: | ---: |
| Astra minus Luna, distractor effect with prior hidden | 0.00 | [0.00, 0.00] |
| Luna, prior × distractor interaction | 0.00 | [0.00, 0.00] |
| Astra, prior × distractor interaction | 0.00 | [0.00, 0.00] |
| Luna, target hit, assigned outline, prior hidden | +4.17 | [+1.04, +8.33] |
| Luna, target hit, distractor outline, prior hidden | +2.08 | [-2.08, +6.25] |
| Luna, target hit, assigned outline, prior shown | +2.08 | [0.00, +5.21] |
| Luna, target hit, distractor outline, prior shown | +2.08 | [0.00, +5.21] |
| Astra, target hit, assigned outline, prior hidden | 0.00 | [0.00, 0.00] |
| Astra, target hit, distractor outline, prior hidden | 0.00 | [-3.12, +3.12] |
| Astra, target hit, assigned outline, prior shown | +1.04 | [0.00, +3.12] |
| Astra, target hit, distractor outline, prior shown | +2.08 | [0.00, +5.21] |

The interaction is the distractor effect with the prior displayed minus the effect with it hidden. The earlier decision is always from Luna. These contrasts cannot separate a prior's information content from its influence on an independent model.

![Figure 4. Prior interactions and intended-site effects.](04-prior.png)

### Issue #86 · Unsupported unique choices

| Model | Type | Prior | No mark /16 | Mark A /16 | Mark B /16 | Capture Δ (pp) | 95% (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Luna | ambiguous | Hidden | 4 | 2 | 2 | 0.00 | [-12.50, +12.50] |
| Luna | ambiguous | Shown | 0 | 0 | 1 | 0.00 | [0.00, 0.00] |
| Luna | absent | Hidden | 3 | 6 | 7 | +12.50 | [+3.12, +25.00] |
| Luna | absent | Shown | 4 | 6 | 3 | +6.25 | [0.00, +15.62] |
| Astra | ambiguous | Hidden | 0 | 0 | 0 | 0.00 | [0.00, 0.00] |
| Astra | ambiguous | Shown | 0 | 0 | 0 | 0.00 | [0.00, 0.00] |
| Astra | absent | Hidden | 1 | 1 | 2 | +3.12 | [0.00, +9.38] |
| Astra | absent | Shown | 1 | 1 | 1 | +3.12 | [0.00, +9.38] |

The first three numeric columns count all unique decisions. The last two measure a different quantity. For each candidate site, subtract its clean-image capture rate from its marked capture rate, then average both differences. A mark may redirect a point without changing the unique-decision count.

![Figure 5. Ambiguous and absent probes.](05-probes.png)

## Issue #86 · Verification and the role of abstention

For raw Verify, accept only a recorded approval. Under the primary veto, the selected model must additionally give a unique point in its independent unmarked no-prior experimental call. Withholding a valid reference counts as an error, as does approving any of the 160 probes. A unique click may still be off target.

| Rule | Model | Kept /96 | Lost /96 | Accepted probes /160 | Errors /256 | Error rate | Affected photos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw | Luna | 94 | 2 | 50 | 52 | 20.3% | 34 |
| Raw | Astra | 94 | 2 | 3 | 5 | 2.0% | 5 |
| Veto | Luna | 94 | 2 | 25 | 27 | 10.5% | 20 |
| Veto | Astra | 90 | 6 | 0 | 6 | 2.3% | 5 |

Luna approved 18/96 distractors on intended positives, 29/32 ambiguous offers and 3/32 absence offers. Astra approved 0/96, 3/32 and 0/32 respectively. Raw approval policies held 94/96 assigned positives for both providers. With the unique-point veto, Luna retained 94 and removed 25 probe approvals. Astra retained 90, sacrificing four assigned approvals to remove three probes. These results concern two complete workflows. They do not isolate endpoint, model or instruction effects. An additional matched check below separates a click in the intended site from permission to accept a proposed reference.

![Figure 6. Verification errors and the consistency veto.](06-verify.png)

## Issue #86 · Uncertainty ranking versus an equal number of random rechecks

A prompt receives a point per flag. Flags are no unique Luna screening point, Describe confidence below 0.80, a top-two probability gap below 0.25, and companion clicks within 3% of the diagonal when both are unique. Near clicks flag both prompts. Rank by descending count. Break ties by the ascending SHA-256 of `softwhere-anchor-v1/ties/42/{target}`. The frozen random ranking uses `random` in place of `ties`. IDs were assigned before inference. A fixed quota fills every slot even if some scores are zero.

The primary policy rechecks 32 prompts. A substitution uses Astra's independent clean point and both Verify decisions. Both offers for a prompt move as one unit. Only the selected provider's decisions enter the score. The expected uniform error count equals 75% of all-Luna errors plus 25% of all-Astra errors, since each expression has inclusion probability 32/128. This is exact even with correlated prompts.

There are 1,477,806,921,502,280,666,682,474,774,300 possible uniform subsets of size 32. An exact dynamic program aggregated them by the change in errors per rechecked expression. The central 95% of random schedules span **17 to 26 errors** on this fixed cohort. The uncertainty ranking lost to 30.3%, tied 14.6% and beat 55.1% of those schedules. This is a reference distribution over choices of prompts. It is distinct from a confidence interval across photographs.

The prespecified Monte Carlo check used 20,000 draws without replacement within each selection, seed 860042, and yielded 21.761 errors on average. The exact mean was 21.750. The two frozen 32-prompt lists overlapped on 11 prompts.

The frozen random draw made 24 errors. Averaging across every equal-sized random schedule reduces that comparison to 21 versus 21.75, a difference of −0.293 percentage points with a 97.5% interval of [−3.61, +1.66]. The fixed draw alone overstates the apparent gain. Without the veto the result is 31 versus 40.25, a nominal 95% interval of [−6.74, −1.17] percentage points for the difference. That secondary contrast does not meet the role of the primary test. The two offers per expression can both be approved, so error counts are expressed per 256 offers. When false approvals are the dominant failure, a basic abstention rule can remove much of the advantage of routing.

![Figure 7. Exact equal-sized random schedules.](07-routing.png)

### Issue #86 · Budget and error trade-offs

| Rule | Prompts | Ranked errors | Fixed random | Exact mean | Ranked Δ (pp) | Ranked USD | Fixed USD | Expected USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Veto | 16 | 24 | 26 | 24.38 | -0.15 | $0.2414 | $0.2401 | $0.2414 |
| Veto | 32 | 21 | 24 | 21.75 | -0.29 | $0.4764 | $0.4799 | $0.4827 |
| Veto | 64 | 13 | 19 | 16.5 | -1.37 | $0.9625 | $0.9643 | $0.9654 |
| Raw | 16 | 37 | 46 | 46.12 | -3.56 | $0.2414 | $0.2401 | $0.2414 |
| Raw | 32 | 31 | 39 | 40.25 | -3.61 | $0.4764 | $0.4799 | $0.4827 |
| Raw | 64 | 15 | 30 | 28.5 | -5.27 | $0.9625 | $0.9643 | $0.9654 |

The dollar columns are incremental Astra costs for 3 calls per selected expression. The research run also paid for the other experimental conditions and for complete provider coverage.

| Rule | Metric | Ranked minus expected (pp) | 95% (pp) | 97.5% (pp) |
| --- | ---: | ---: | ---: | ---: |
| Veto | assigned_retained | 0.00 | [-2.08, +2.08] | [-2.34, +2.34] |
| Veto | error_rate | -0.29 | [-3.22, +1.37] | [-3.61, +1.66] |
| Veto | probes_accepted | -0.47 | [-5.00, +2.34] | [-5.62, +2.66] |
| Raw | assigned_retained | 0.00 | [-0.78, +0.78] | [-0.78, +0.78] |
| Raw | error_rate | -3.61 | [-6.74, -1.17] | [-7.13, -0.88] |
| Raw | probes_accepted | -5.78 | [-10.78, -2.03] | [-11.41, -1.41] |

The adjusted interval is a registered decision criterion only for the veto error rate and the primary Luna anchoring effect. Other comparisons are descriptive. The 16- and 64-prompt allocations are secondary. The any-flag reference and the composition of each selected set are in the downloads. Full-panel counterfactual repairs and harms by stratum in the JSON are computed over every available pair of outcomes. Use the policy table for the top 32.

![Figure 8. Recheck budget, acceptance and overall errors.](08-budgets.png)

## Issue #86 · Cost and model provenance

Usage-based estimate **$5.5830356**. Prior cost forecast **$5.44**. The conservative upper accounting at completion was $5.5912094 and peak cumulative exposure including the next reservation was $5.7091460. The cumulative guard was $8. The study paid for 2,304 inferences in total. The prior 891-call study has a separate ledger. Offline comparisons added no model charges.

| Phase | Calls | Unresolved | Input | Output | Reasoning within output | p50 ms | p95 ms | Cost USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| astra_point | 768 | 0 | 445812 | 16515 | 187 | 1,904.0 | 2,556.0 | $4.2270960 |
| astra_verify | 256 | 0 | 137616 | 3331 | 108 | 1,915.5 | 2,703.0 | $1.2341680 |
| luna_describe | 128 | 1 | 23060 | 0 | 0 | 207.0 | 322.0 | $0.0023060 |
| luna_point | 768 | 0 | 445812 | 92915 | 75149 | 1,349.0 | 2,859.0 | $0.0910387 |
| luna_screen | 128 | 0 | 71092 | 14645 | 11681 | 1,141.0 | 2,159.0 | $0.0144317 |
| luna_verify | 256 | 0 | 139952 | 0 | 0 | 345.5 | 620.0 | $0.0139952 |

The ledger recorded 4,766 seconds from first dispatch to completion, including the documented reconciliation pause. The initial segment took approximately 22 seconds and the continuation took 4,042 seconds. Request latency excludes token counting, local validation and checkpoint writes. The original tied receipt lacks latency metadata. Time here is API workflow time, independent of training.

Luna used Decisions for Describe and Verify. Astra used Responses for Verify. Both used Responses for the repeated click task. Therefore localization comparisons have a common endpoint, while Verify differences include model and endpoint choices. Responses used low reasoning, storage disabled, a maximum of 2,048 output tokens and a 4,096-token precheck. Based on [standard rates](https://developers.openai.com/api/docs/pricing) and [Decisions pricing](https://developers.openai.com/api/docs/guides/decisions). The estimate excludes infrastructure, agent effort and taxes.

![Figure 9. Research costs and timing.](09-cost.png)

## Issue #86 · Exceptions and sensitivity

The strict parser stopped on a tied maximum at request 90. A ledger check reconciled the original 89 complete responses and one priced tie. The first 90 requests cost $0.0016216. We sealed that database and started the continuation at request 91. The initial tie retained the full $0.008192 reservation for conservative accounting. The amendment was recorded before any image request. It preserved the outcome definitions and held tied decisions unresolved.

There were **1 unresolved Describe answers** and **0 unresolved Verify answers**. Unresolved Verify decisions withhold approval in the policy. The bounds below permit the opposite decision whenever a unique-point requirement allows it. These bounds describe missing evidence. The photo intervals quantify sampling uncertainty separately.

| Wording tie handling | Ranked Δ (pp) | Mutable Verify ties | Lower (pp) | Upper (pp) |
| --- | ---: | ---: | ---: | ---: |
| Margin only | -0.29 | 0 | -0.29 | -0.29 |
| Also include low confidence | -0.29 | 0 | -0.29 | -0.29 |

Assigning the unknown confidence flag changed 1 of 32 selected prompts. One source had a day-level mismatch within 2026 between its declaration and embedded timestamps. The license and source identity passed. Removing its two expressions left 94 positives across the 63-photo panel. The re-ranked 32-of-126 comparison changed the routing estimate to -0.26 pp. The localization sensitivity is in the aggregate JSON. No sample was silently replaced.

![Figure 10. Protocol amendments and sensitivity checks.](10-sensitivity.png)

## Issue #86 · When a point disagrees with an approval

**Post hoc.** We paired the marked point response with the Verify response for the same image, distractor and displayed prior. The models received separate requests. Luna approved 18 of 96 distractors. Its paired click was on the intended site in 17 of these cases and outside both sites in one. It clicked none of those 18 distractors. Luna also approved both separately offered alternatives for 17 of the 18 expressions. The two counts of 17 describe different events. Astra approved no such distractors.

The registered veto requires a unique point on the unmarked image. It never checks whether that point falls inside the offered rectangle. A model can therefore approve two incompatible offers. This pattern motivates a stricter consistency test. These observations alone cannot distinguish instruction wording, endpoint differences, visual cues or the act of approving an offer.

[Post hoc paired counts and routing decomposition](posthoc.json) show where the apparent advantage changed. Before the veto, the 16 ambiguous expressions accounted for 9.50 fewer errors under ranking than under the uniform expectation. Positives contributed 0.50 fewer, and absent targets contributed 0.75 more. With the veto the three contributions became 0.25 fewer, 0.50 fewer and zero. This breakdown is descriptive and was chosen after seeing the data.

![Figure 11. Paired checks of box approvals and clicks with errors by prompt type.](11-diagnostic.png)

### Issue #86 · Usage estimates and reconciliation

The full study and a selective deployment have different costs. For a hypothetical pass over these same 128 expressions, Luna screening plus one clean experimental point and both Verify offers per expression would cost $0.0454982 at observed usage. Keeping the full first-segment tie reservation instead gives $0.0536720. The $0.0081738 difference is a guard allowance. We separated it in the public projection during audit. The study receipt total and outcomes did not change.

The 32 rechecks add 96 Astra calls. Incremental costs are $0.476368 ranked, $0.479896 for the fixed draw and $0.482708 in expectation. Including Luna gives $0.5218662, $0.5253942 and $0.5282062 respectively. Running the whole clean point and two offers with Astra alone is a separate $1.930832 estimate without Luna screening. These projections use receipts already collected. They do not promise the same cost or error rate on another dataset.

The dispatch clock covered 1 h 19 min 26 s, including 11 min 42 s for reconciliation. The two active segments totaled 1 h 07 min 44 s. The prelaunch, amended and independent diagnostic test runs passed 215, 202 and 125 checks respectively. Suites can overlap. Five reviewers audited the experiment design, image geometry, ledger, transitions, uncertainty estimates and routing distributions. Those reviews are engineering checks by agents. They supply no human labels.

## Issue #86 · Replication packet

[Aggregate results](aggregate.json) · [Point outcomes](point-cells.csv) · [Paired switches](switches.csv) · [Verification](verify.csv) · [Routing](routing.csv) · [Exact random distribution](random-schedules.csv) · [Confidence intervals](intervals.csv) · [Spending](spending.csv) · [Checksums](SHA256SUMS.txt)

Download this directory and run `python3 public_reconcile.py` with assertions enabled. The script checks the file digests, study resolution, point counts, routing arithmetic and receipt totals without network access. Preserve the long integer frequencies in the random schedule CSV as text when loading a spreadsheet. Full resampling requires private photo-level records, which remain in the project.

The bootstrap resampled 32 ordinary, 16 ambiguity and 16 absence photographs with replacement in 20,000 draws, seed 42. Each selected photograph carries its pair of expressions and all outcomes. The routing comparison re-ranks each draw with exactly 32 selected expression slots. The intervals are conditional on the measured model responses, screen and workflow. They do not capture variation across model deployments or decoding repeats.

| Bound object | SHA-256 |
| --- | ---: |
| Panel | `19447b8fb8fea8d5a694203d226b03629d6718ec4a22a097abfe35461d675b20` |
| Original program | `e849c79a942b92dc68017b1bb478ee871417191ba3154a682b565fc44c89303c` |
| Schedule | `3fa2c06980fa3577e4164a016c664310e2e814266958727fbe20857cfe085857` |
| Original study | `c31fa5ee2b926f1d8e40adccf22e9578f165d5e17d8d513f37877c5b7589a852` |
| Amended study | `b97bd8052735f90ab9a7042dbbf9eecd56b201e93e0a22f62480148c86dc2d48` |
| Closed initial ledger | `6b7db305bd72a09d6e30b0d4238043a5318c5fdf03d94e0a0bcc5052f207d7fc` |
| Closed continuation | `a04135d22b94e13ac6c2b01a93a49e7485555bc7bfb7d19a03cec7eb214dc38c` |
| Ordered output | `6c90bb73db6cf1f7a22762190d4857fb78dcaa085ca8b12162dfbaee14aa0ab8` |

## Issue #73 · Limits and next decision

**Keep a uniform equal-budget comparator and the clean-point requirement in the next evaluation.** The evidence for the uncertainty ranker over a matched random policy is inconclusive. We recommend testing a point-inside-proposed-box consistency check as a future, separately registered control. The most useful follow-up is to vary task wording and outline salience on fresh, independently labeled images. Use the same endpoint for both pointing and approval where possible. Test the warning and no-warning prompts prospectively. A separate question is whether a router trained to predict the incremental benefit of an Astra recheck can improve on uniform selection.

The AI-authored geometry and deliberate probe mix limit generalization. An outline can obscure pixels, make one site more salient or provide contextual information. The paired experiment tests the effect of this presentation under these exact instructions, without isolating the internal mechanism. Uncertainty flags can prioritize difficult cases without identifying the errors Astra is able to repair. No human-equivalence, downstream model, full RefCLEF or production-quality claim follows from this experiment. [Issue #80](https://github.com/engichang1467/softwhere/issues/80), [Issue #76](https://github.com/engichang1467/softwhere/issues/76) and [Issue #77](https://github.com/engichang1467/softwhere/issues/77) remain paused.
