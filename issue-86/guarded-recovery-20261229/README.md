## Issue #86 · Guarded recovery on 512 fresh photographs

**29 December 2026 · Hold the current defaults.** Strict Luna made **67 errors in 2,048 offers**. Guarded recovery made **66**. It restored 1 supported box, lost 0 and added 0 false approvals. The preregistered rule improved **1 of 512 photos**, below the required 11. Its opportunity was limited to four of the 45 missed supported targets. The secondary full-replacement comparison warrants a different experiment.

[14-page PDF](guarded-recovery.pdf) · [Aggregate results](aggregate.json) · [Checksums](SHA256SUMS.txt)

[Prospective registration](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8192365846) · [Routing lock before Astra](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8192902905) · [Earlier 64-photo replay](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8191440715) · [Reference-box study](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8187664640) · [Issue #73 research tracker](https://github.com/engichang1467/softwhere/issues/73)

**4,682 billed requests · $1.2879757 estimated API cost · $8.00 study cap · 0 training updates.** The study used the existing cloud host for coordination and CPU analysis. No new TPU benchmark, W&B run or XProf trace was generated. The reserved RefCLEF panels, participant responses and historical replay were untouched.

### Issue #86 · 1. What independent validation means here

The earlier four known recoveries motivated the hypothesis. This panel used 512 different Open Images photographs from 512 credited source profiles. The [manual object annotations and explicit negative labels](https://storage.googleapis.com/openimages/web/factsfigures_v7.html) predate the models’ judgments. We derived spatial descriptions, semantic challenges and scoring keys before inference. The object references are independent of Luna and Astra. The constructed language has no separate human adjudication.

We started with 1,405 staged candidates across the [official metadata](https://storage.googleapis.com/openimages/web/download_v7.html) and [CVDF image mirror](https://github.com/cvdfoundation/open-images-dataset). Annotation checks excluded 35, the visual and semantic screen excluded another 846, and 12 eligible candidates went unused. We compared normalized hashes and perceptual fingerprints with the previous public pools, including all 174 earlier study photos. We did not inspect private rosters or pretraining data for overlap.

Each photograph contributes two expressions and each expression two disjoint candidate boxes. 768 offers have a supported target. The remaining 1,280 comprise 768 wrong boxes, 256 ambiguity probes and 256 absence probes. Each withheld target or approved probe costs one error. Abstentions stay in the denominator.

![Figure 1. Cohort screening, the independent annotation source and all 2,048 offers](01-cohort.png)

### Issue #86 · 2. The decision rule

**Strict Luna** accepts a box only after a raw Verify approval and a unique point inside it on a separate clean, prior-hidden call. **Guarded recovery** preserves every such approval. An expression can be rechecked only if Luna gave a unique point, approved at least one box outside that point and kept neither box. Restore only the same raw-approved box when Astra independently points inside it and also approves it. No alternate box, forced choice or abstention reversal is allowed.

Coordinates are native pixels, inclusive at top and left, exclusive at bottom and right. The two models’ Verify calls see the same earlier Luna screening prior, which can correlate their decisions. Individually hidden free points do not make the entire review independent. The guard retains existing approvals by construction. Its empirical safety test is the number of new false approvals.

![Figure 2. The same-box recovery rule and its three possible paths](02-mechanism.png)

### Issue #86 · 3. Eligibility, matched lists and routing cost

Luna produced 809 unique points. There were **183** conflicts, of which 161 already had another retained box. That left **22 eligible expressions** across 22 photographs. Each list received 22 slots and left 90 unused. We used the union of the guard, uncertainty and frozen uniform lists once, for 63 distinct Astra bundles or 189 paid calls. Sharing across arms avoided 9 repeat calls.

Uncertainty used the original four flags from screening only. The uniform comparator was a single frozen permutation. Independent reconstruction checked all 1,024 eligibility decisions and both control rankings before Astra. Only the prespecified Luna screen features informed the uncertainty ranking. Neither Astra outputs nor correctness informed any selection. All cases where recovery could intervene were observed.

![Figure 3. Eligibility, unused slots, overlap and unique Astra calls](03-routing.png)

### Issue #86 · 4. Did the guard improve verification?

| Comparison | Retained /768 | Withheld | Wrong | Ambiguous | Absent | Errors | Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Strict Luna | 723 | 45 | 1 | 13 | 8 | 67 | 3.271% |
| Guarded recovery | 724 | 44 | 1 | 13 | 8 | 66 | 3.223% |
| Replace both on guard list | 733 | 35 | 1 | 13 | 8 | 57 | 2.783% |
| Luna Verify without point check | 734 | 34 | 163 | 228 | 76 | 501 | 24.463% |

The primary change is **−0.049 percentage points** (guarded minus strict, lower is better). 1 photographs improved, 0 worsened and 511 tied on total errors. The guard changed at least one decision on 1 distinct photographs. The corrected photo came from the ordinary stratum, with a same-class pair and no occlusion flag. It was the only gain. The guard retained 724 of 768 supported boxes, and still approved 22 probes. Full replacement on the same 22 expressions retained 733, also with 22 probe approvals.

![Figure 4. Primary errors, recovered targets and added false approvals](04-effects.png)

### Issue #86 · 5. Safety and the prospective decision

| Registered requirement | Observed | Result |
| --- | ---: | ---: |
| At least 11 improved photographs | 1 | Missed |
| 97.5% interval ends below zero | 0.000 pp | Missed |
| Bounded-mean product ≥40 | 1.5 | Missed |
| Zero new probe approvals | 0 | Pass |
| Zero lost supported approvals | 0 | Pass |
| All eligible within cap 112 | 22 | Pass |

Zero observed harm gives a one-sided 97.5% upper limit of 0.72% per photo across the entire sample under independent sampling. The corresponding limits are 15.44% among eligible photos and 97.50% among changed photos. A missing denominator yields no bound. Small conditional denominators limit safety claims.

The sparse corroboration statistic multiplies one minus half the error difference on each photograph. Under independent photo outcomes and a nonnegative mean change its expectation is at most one. The registered threshold is 40. Common wording, context and model behavior can weaken the independence assumption. The [planning scenarios](power.csv) were sensitivity calculations, not an expected improvement.

![Figure 5. Harm denominators, risk bounds and planning sensitivity](05-safety.png)

### Issue #86 · 6. What changes under matched rechecks?

| Policy | Repairs | New losses | New false accepts | Errors | Workflow USD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Strict Luna | 0 | 0 | 0 | 67 | $0.32597 |
| Guarded recovery | 1 | 0 | 0 | 66 | $0.66435 |
| Replace both on guard list | 10 | 0 | 0 | 57 | $0.66435 |
| Uncertainty list · replace both | 0 | 0 | 0 | 67 | $0.65855 |
| Uniform draw · replace both | 3 | 0 | 0 | 64 | $0.66102 |
| Uncertainty list · guard | 0 | 0 | 0 | 67 | $0.65855 |
| Uniform draw · guard | 0 | 0 | 0 | 67 | $0.66102 |

Repairs include both restoring a withheld target and removing a false approval. A loss is a formerly retained target that becomes rejected. Full replacement uses both of Astra’s decisions. No prior approval could be lost on the guard list because it only contains expressions with neither box retained. The two control lists allow withdrawals. Each modeled workflow pays the common Luna cost and only its own rechecks. The experimental bill counts the union once.

With the same guard, exactly 22 uniformly sampled slots would give **66.9785 expected errors** on this panel. Ineligible expressions cannot change, so this expectation is mechanically diluted. Astra outcomes for unmeasured expressions are unknown. The study cannot identify a full-Astra score or the exact uniform full-replacement expectation.

![Figure 6. Equal-sized recheck lists under replacement and guarded recovery](06-matched.png)

### Issue #86 · 7. Paired uncertainty

| Guard minus comparator | Change, pp | 95% interval | 97.5% interval | Omit one photo |
| --- | ---: | ---: | ---: | ---: |
| Strict Luna | −0.049 | [−0.146, 0.000] | [−0.195, 0.000] | [−0.049, 0.000] |
| Replace both on guard list | +0.439 | [+0.195, +0.732] | [+0.146, +0.781] | [+0.391, +0.440] |
| Uncertainty list · replace both | −0.049 | [−0.146, 0.000] | [−0.195, 0.000] | [−0.049, 0.000] |
| Uniform draw · replace both | +0.098 | [−0.098, +0.293] | [−0.098, +0.342] | [+0.049, +0.147] |
| Uncertainty list · guard | −0.049 | [−0.146, 0.000] | [−0.195, 0.000] | [−0.049, 0.000] |
| Uniform draw · guard | −0.049 | [−0.146, 0.000] | [−0.195, 0.000] | [−0.049, 0.000] |

The primary comparison uses all 512 photographs. Whole-photo resampling kept companion expressions and both offers together. We used 20,000 stratified draws with seed 42 and linear percentiles. Two implementations reproduced the full primary draw sequence and two isolated scoring passes produced byte-identical aggregates. List comparisons are conditional on the sealed lists and descriptive. A constant interval cannot establish equivalence.

![Figure 7. Whole-photo uncertainty and omission of individual photos](07-intervals.png)

### Issue #86 · 8. Where the result holds and where it may change

| Subset | Photos | Eligible expressions | Strict errors | Guard errors | Change, pp |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 256 | 7 | 29 | 28 | −0.098 |
| Ambiguity | 128 | 2 | 21 | 21 | 0.000 |
| Absence | 128 | 13 | 17 | 17 | 0.000 |
| Two of one class | 435 | 20 | 58 | 57 | −0.057 |
| Outermost objects | 45 | 1 | 3 | 3 | 0.000 |
| Distinct classes | 32 | 1 | 6 | 6 | 0.000 |
| Unoccluded | 424 | 15 | 52 | 51 | −0.059 |
| Partial occlusion | 88 | 7 | 15 | 15 | 0.000 |
| Validation source | 121 | 3 | 11 | 11 | 0.000 |
| Test source | 391 | 19 | 56 | 55 | −0.064 |

These are intersecting partitions. The sample favors spatial references and includes only 32 photos with two different categories. **Exploratory wording check.** Of 397 distinct wordings, 178 appeared on more than one photo. The largest connected group sharing wording contains 318 photographs. Dropping all photos containing one wording at a time gave changes of [−0.052, 0.000] pp. This sensitivity does not replace the registered interval or resolve language dependence.

![Figure 8. Partial occlusion, source split, layout and shared wording](08-subsets.png)

### Issue #86 · 9. Actual expenditure and dollar-matched sensitivity

The prospective illustration was **$2.90** at 56 eligible prompts without overlap. The maximum-list projection was $5.43 at historical token use or $6.52 with 20% higher usage. After Luna, the union predicted **$1.2763** total. Reconciled inference was **$1.2879757**, including $0.3259677 for Luna and $0.9620080 for Astra. Peak exposure including in-flight reservations was $1.7556237. The unused portion of the study ceiling was $6.7120243. These are token-ledger estimates, excluding tax, hosting and agent labor. They do not measure account balance.

| Policy | Low cap used | USD spent | Errors | At $1.69 used | USD spent | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Guarded recovery | 21 | $0.32270 | 67 | 22 | $0.33838 | 66 |
| Replace both on guard list | 21 | $0.32270 | 58 | 22 | $0.33838 | 57 |
| Uncertainty list · replace both | 22 | $0.33258 | 67 | 22 | $0.33258 | 67 |
| Uniform draw · replace both | 21 | $0.31997 | 64 | 22 | $0.33505 | 64 |

The lower incremental cap is $0.3325840. Both sensitivities take the longest prefix of complete three-call Astra bundles in frozen order without skipping expensive expressions. Every sensitivity retains all 2,048 decisions in the denominator.

![Figure 9. Physical costs, modeled policy costs and matched spending](09-spend.png)

### Issue #86 · 10. Execution and reconciliation

| Model and stage | Billed requests | Input tokens | Output tokens | Reasoning included | Ties | USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Luna Describe | 397 | 69,481 | 0 | 0 | 2 | $0.0069481 |
| Luna screen point | 1,024 | 567,336 | 91,475 | 67,825 | 0 | $0.1024711 |
| Luna blind point | 1,024 | 584,744 | 93,041 | 69,397 | 0 | $0.1049949 |
| Luna Verify | 2,048 | 1,115,536 | 0 | 0 | 13 | $0.1115536 |
| Astra blind point | 63 | 36,384 | 1,374 | 33 | 0 | $0.3460320 |
| Astra Verify | 126 | 68,382 | 1,723 | 128 | 0 | $0.6159760 |

Models recorded or bound to the request were `gpt-6-luna`, `gpt-6.3-astra`. [Luna Decisions](https://developers.openai.com/api/docs/guides/decisions) handled Describe and Luna Verify. Synchronous Responses handled the clean points and Astra Verify. We used low reasoning, a 4,096-input check and a 2,048-output maximum. Images were sent inline without the Files API, shared chat history or training. [Standard rates](https://developers.openai.com/api/docs/pricing) were applied to received counts. 2,237 additional input-count checks are separate from billed requests.

All 4,682 billable reservations settled. 15 exact decision ties were charged once and withheld. Repeated wording reused 397 text-only replies across 1,024 expressions, saving 627 duplicate calls. The first-to-last dispatch span was 20.9 minutes including the routing pause. All 15 exact ties came from Luna, two on Describe and 13 on Verify. No paid call was repeated. Billing was reconstructed from every ledger transition and checked independently before outcome analysis.

![Figure 10. Per-stage receipt and input-count reconciliation](10-ledger.png)

### Issue #86 · 11. Exploratory diagnosis of missed supported targets

| First applicable rule | Targets |
| --- | ---: |
| No unique Luna point | 7 |
| No raw Luna approval on the target | 34 |
| The other box had already survived | 0 |
| Outside the recheck quota | 0 |
| Astra withheld approval | 1 |
| Astra did not give a unique point | 2 |
| Astra’s point missed the target | 0 |
| Restored by the guard | 1 |

Only **4 of 45** originally withheld targets could be recovered by this trigger before the call cap. The counts are mutually exclusive in the order shown. Multiple conditions can fail on one target. This additional explanation was defined after registration and has no role in the decision.

![Figure 11. Exploratory first blocking condition for each missed target](11-diagnosis.png)

### Issue #86 · 12. Why replacement recovered nine more targets

**Post hoc, audited against all 22 eligible expressions.** Thirteen expressions had a supported target and nine were ambiguity or absence challenges. Luna had approved the correct box before containment on only four of the thirteen. The guard recovered one of these four. Full replacement recovered the same one plus all nine supported boxes for which Luna had explicitly marked the target as a mismatch.

Both Luna point requests landed inside the supported box in **all nine extra gains**. Luna Verify instead approved the other box. No tie explains these reversals. The nine gains came from nine photos, eight distinct wordings and only same-class pairs. This is direct evidence of disagreement between point selection and verification on this panel. It leaves open whether the cause lies in the marking convention, prompt, visual resolution, response variation or model behavior.

Across the full eligible list, the two Luna points agreed on the previously rejected alternative in **11 cases**. Nine of those alternatives were supported. Two were probes, one absent and one wrong box. Astra corroborated the nine supported alternatives and neither probe. Trusting the two Luna points without verification would have accepted those two probes. We discovered this pattern after scoring, so the 9/11 split cannot validate a policy designed around it.

The secondary replacement arm made 57 errors vs 67 for strict Luna (−0.488 percentage points, conditional 97.5% interval [−0.879, −0.195]). Compared directly with the guard the change was −0.439 percentage points [−0.781, −0.146]. These are descriptive interval estimates from the same data. Replacement improved 10 photos, one short of the primary rule’s minimum even before accounting for the secondary selection. Nine of its gains remained under the smaller dollar cap. The guard’s sole recovery disappeared under that cap.

![Figure 12. After scoring, every case in which both Luna points supported the other box](12-switches.png)

### Issue #73 · Next decision and limits

**Recommendation for discussion.** Retire this specific same-box recovery rule as a promotion candidate. Preregister a new, separate test of corroborated switching on disjoint photographs before adopting it. Freeze the trigger, the meaning of an explicit mismatch, independent reference construction, target gain and tolerable new probe rate. Compare a strict baseline, the original guard, the alternative-box rule, full replacement and matched controls. Count every false switch on ambiguous and absent examples, and include harder non-spatial descriptions. Estimate joint power from eligible cases and harms before approving further calls. This is a proposed next step, with no new dispatch.

No gate changes follow automatically. [Issue #80](https://github.com/engichang1467/softwhere/issues/80) and [Issue #76](https://github.com/engichang1467/softwhere/issues/76) still require separately authorized evidence. [Issue #77 training](https://github.com/engichang1467/softwhere/issues/77) and [Issue #74 historical replay](https://github.com/engichang1467/softwhere/issues/74) remain paused. The development result cannot replace independent human votes or validate language grounding on private RefCLEF data.

### Issue #86 · Reproduction and provenance

Five agents contributed to the cohort and protocol audit, cost controls, two geometric implementations, paired statistics and scientific review. A synthetic preflight caught a bootstrap draw-order difference. It was corrected and tested before registration. The registered inputs and code were unchanged during collection. Reconciliation included 1,024 synthetic geometric cases and their swaps, tie and unknown-spend cases, quota tests, stage/receipt hashes, independent price calculations and an independent decision replay.

Run these commands inside the extracted evidence folder. The first uses only the Python standard library and checks all file hashes, published policy counts, routing, cost, intervals and the gate. The second checks the two geometric implementations. Individual photos, wording, provider responses and evaluation keys are excluded, so the public package supports an aggregate audit. Reconstructing individual model calls requires the restricted inputs.

```bash
python3 verify.py
python3 test_rules.py
```

[Policy results](policies.csv) · [Paired intervals](intervals.csv) · [All subsets](sensitivity.csv) · [Usage](stages.csv) · [Budget prefixes](budgets.csv) · [First blocking condition](attribution.csv) · [All-eligible switch audit](switches.json) · [Bootstrap frequencies](bootstrap-counts.json) · [Anonymous photo histogram](photo-counts.json) · [Policy code](rules.py) · [Independent checks](independent.py)

The photo histogram groups records by stratum, recoveries, new probe approvals, eligibility and error totals for strict Luna, guard, full replacement, uncertainty, random, uncertainty with guard and random with guard, followed by group count. No photo IDs, expressions, source URLs or raw predictions are included.

| Commitment | SHA-256 |
| --- | ---: |
| Study | `5a3baae50b0f30542361d8fe81b03c12b2d6d5ff3c0c03a54ef48d41f3e16895` |
| Blinded panel | `604098c1eb62c7dfdeda03bfcda054916351f265c7499c60e62ac44e2ca140ee` |
| Independent reference key | `6443292e5aac08305c98036f35cfe61ecd1b186b3ab546016a6ff7ebfa4d939f` |
| Code manifest | `1a8f4d5e0e59620a5841921ce1fc6a93637b4e7bb4fc619bb470e38742fb5d92` |
| Luna screening orders | `0e542b099164d6186b11bb6ff38a3b98005d89a817509e798f790ac19a387b88` |
| Frozen routing | `105016ac01fa102ed0f6c83990ddf4107daab78d83881454173fdb25e6287c46` |
| Receipt ledger tip | `af361dcad017a03149a3296d1de277f4c7633927ff3ce015a39ead4f0ee066d2` |
| Paired primary draws | `ad85e0645fd4af313f5c269098df82c4e3ec45e7eb4e0a865997d9d1ae03d070` |

Credit for the annotations belongs to Google LLC under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Every source record listed [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) for the photograph. The release metadata provides no independent warranty of rights. We kept the attribution manifest privately, stripped metadata, resized the rasters and drew one border per Verify request. The published diagrams contain no source photographs.
