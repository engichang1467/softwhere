<!-- softwhere-issue86-alternative-box-registration-20261230 -->
## Issue #86 · Prospective validation of Astra-corroborated alternative-box selection

**30 December 2026 · Frozen before paid inference.** This tests a single research claim on fresh public photographs. When Luna's two unmarked points agree with each other but contradict its marked decisions, can an Astra cross-check recover the rejected location without causing false approvals?

In the [previous 512-photo validation](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8193282196), the registered same-box guard recovered only one target. An analysis after scoring found 11 eligible alternatives, nine supported and two probes. Astra corroborated the nine and vetoed both probes. All nine supported gains came from same-class pairs. These observations only generated the hypothesis. They do not enter today's estimates.

### Issue #86 · Frozen rules

For each expression present two disjoint rectangles one at a time. A point is valid only after a unique Locate answer. Pixels include the upper and left edges and exclude the lower and right. **Strict** approval requires both an explicit `accept` on a marked offer and a separate clean point inside it.

- **Broad conflict.** Luna supplied a unique clean point and approved a box away from it. Neither box survived strict Luna.
- **Switch trigger.** In a broad conflict, both the initial screening point and the separate clean point must land inside the same alternative box B. Luna Verify must explicitly say `mismatch` for B and `accept` for the other box A. The two pixels can differ. Missing or tied judgments, generic rejection, outside-both clicks and nonunique points cannot trigger a switch.
- **Astra corroboration.** Astra returns a unique clean point inside B and an explicit approval of B. Astra may have approved both marked offers, but only its point-consistent box survives. Do not use labels to choose A or B.

| Rule | Choice on a triggered expression |
|---|---|
| Strict Luna, reference | Approve neither |
| Same-box guard | A only if Astra strictly approves A |
| Two Luna points alone | B automatically |
| **Corroborated alternative, primary** | **B only if Astra strictly approves B** |
| Full Astra replacement | Astra's strict choice, including neither |

At all other prompts these five retain strict Luna. The same-box and corroborated additions are disjoint and jointly equal the full replacement additions on trigger cases. We also replay the original guard and full replacement on the entire broad list and full replacement on the two control lists. Raw Luna is a descriptive diagnostic. No model is forced to choose.

### Issue #86 · Data and independence

**The final panel contains 1408 photographs**, each from a different credited source profile. The original Open Images source splits contribute 1,336 training, 16 validation and 56 test photos. There are 1,020 simple same-class pairs, 260 same-class extreme pairs and 128 non-spatial mixed pairs. 683 photos carry an occlusion flag. Of 5,783 staged photos, 1,677 passed the first visual screen and 1,521 cleared both passes. We chose the largest balanced multiple of 64 up to three times the previous sample that the eligible references could support. Of the 1,521 candidates, 367 qualified for the same-class absent condition. A 1,472-photo panel would have needed 368. We reserved up to 128 mixed-class controls and required at least one mixed scene per 16 photos. We reduced the initial 2,048-photo planning target to preserve eligibility and balance.

| Stratum | Photos | Supported expressions | Challenge expressions |
|---|---:|---:|---:|
| Ordinary, including 128 mixed-class scenes | 704 | 1408 | 0 |
| Ambiguous | 352 | 352 | 352 |
| Explicitly absent | 352 | 352 | 352 |
| **Total** | **1408** | **2112** | **704** |

The 2816 expressions yield 5632 binary offers. Of these, 2112 have a supported target. The 3520 probes include wrong boxes and both offers on each ambiguous and absent expression.

Use fresh public photographs from [Open Images](https://storage.googleapis.com/openimages/web/download_v7.html) via the [CVDF mirror](https://github.com/cvdfoundation/open-images-dataset). The source's split name records the provenance of an image. No model is trained in this study. Google LLC licenses the annotations under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Each retained record lists [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) and attribution details. The [release](https://storage.googleapis.com/openimages/web/factsfigures_v7.html) does not independently warrant each photo's license. Keep attribution and transformations in the restricted manifest and publish aggregates only.

1. Require two disjoint manual `xclick` boxes, verified positive image labels, no groups, depictions, truncation, inside flags or conflicting subclasses. Include partially occluded cases and report an unoccluded sensitivity. Absent prompts require an explicit human-confirmed negative image label. Never infer absence from an unlabeled category.
2. Exclude the 1,637 previously downloaded Open Images candidates, their credited profiles and source digests. Check image hashes and 256-bit perceptual fingerprints against the earlier public pools, including all 174 earlier development photos. Require Hamming distance at least 33. The minimum observed across the selected set and historical fingerprints was 38. Use one new photograph per distinct credited profile. This cannot establish disjointness from proprietary pretraining data or unseen private rosters.
3. A first metadata scan found an axis-order bug before fetching candidates. It was discarded and corrected. Independently reread the named columns for all 5,783 staged photos. After metadata and sensitive-content filters, retain only suitable references from two automated visual checks, with a different reviewer on each pass. These agents screened eligibility before inference. They did not supply independent human votes.
4. Derive descriptions deterministically. Use left/right or upper/lower for separated same-class pairs, separated extremes for larger groups and object names for mixed pairs. Each ordinary photo has two supported descriptions. Each challenge photo has one supported description and either an underspecified repeated category or an explicitly absent class. For an unsupported expression, both offers must be withheld. Keep each description's randomized offer order, photo commitments and independent reference key separate from routing.
5. Strip metadata, scale to a maximum edge of 640 pixels and render one magenta outline for marked Verify. Use only the public task raster and constructed text. No direct image URLs, identifiers, protected review photos, private ratings or scientific release panels are sent. Use synchronous endpoints, Responses `store=false` and standard [data controls](https://developers.openai.com/api/docs/guides/your-data). No guarantee of zero retention or geographic processing.

### Issue #86 · Blinding, controls and resource allocation

Luna Describe is shared within this study across identical wording. Get one unmarked Luna screening point, then a separate unmarked point without showing the first. Both models' marked Verify calls receive the same Luna screening response. Astra's clean point sees no prior and no frames. Independent calls can share model errors and common evidence. This comparison measures a decision rule, not independence of the two models.

Freeze the uncertainty and uniform rankings after screening, before the clean Luna points and marked decisions. Score four original flags, one each for a nonunique screening point, wording confidence below 0.80, probability margin below 0.25, and two unique screening points within 3% of the diagonal for a photo. An exact wording tie contributes the low-margin flag only for wording. Break ties by a seeded SHA-256 rank and use a separate uniform permutation. No reference answer, cost or Astra output can enter a ranking.

After Luna, let **K** equal the exact number of switch triggers. Freeze the entire broad conflict list, the trigger list, the top K uncertainty cases and the first K uniform cases. Independently verify all selections and publish their counts and commitments before Astra. Collect one clean Astra point and two marked Astra Verify responses once per expression in the union. Never pad a list, skip expensive cases or rerank after a response. If the union exceeds 312 bundles, stop before Astra and report an incomplete study.

Report the five primary-list policies, the two broad policies and both matched controls. For dollar matching use whole-bundle prefixes of the switch, uncertainty and uniform schedules at the smallest realized list price and at $0.50, each capped at K. Report unsupported switches averted and supported targets vetoed relative to Luna point consensus. Compare the independent Astra point and marked approval components separately without extra queries. A single frozen permutation cannot estimate the expected response to arbitrary unobserved routes.

### Issue #86 · Statistical decision

The **sole primary contrast** is corroborated minus strict Luna errors per offer, expressed in percentage points. A missed supported offer or a false approval each cost one. Negative favors switching. All photos and offers stay in the denominator, including abstentions. Controls are secondary and cannot rescue a failed primary comparison.

Resample whole photographs in their original stratum sizes, with both expressions and all four offers kept together. Use 20,000 draws with Python Random(42), fixed order ordinary, ambiguous, absent, and linear percentile intervals at 95% and 97.5%. Sort within each stratum by the anonymous policy error and transition vector to enable exact public reconstruction. Recompute the same draws in a second implementation. Report one-sided 97.5% exact binomial harm bounds over all photos, triggered photos and changed photos. They assume independent photo-level risks in each population. A small conditional denominator limits the safety claim.

To advance this rule to another study require **every** condition below.

- Improve at least 13 distinct photos, targeting a net reduction of at least 0.20 percentage points, equivalent to one saved error per 500 offers. No newly approved wrong, ambiguous or absent offer and no loss of an existing supported approval. With zero harms and one repair per improved photo, 13 repairs also clear the bounded-mean threshold. Preserving existing approvals is a structural check.
- The 97.5% bootstrap interval ends strictly below zero. Also require a bounded-mean evidence product of at least 40 against a benefit of at most 0.05 percentage points. For photo-level error difference D from −2 to 2 use the product of (1 − D/2) / 1.001 over photos. Under independent units with average expected D at least −0.002, the product has expectation at most one by the arithmetic–geometric mean inequality. This gives a one-sided 0.025 check. Dependence between repeated wordings can weaken that argument.
- No overflow, missing outcomes, unresolved charges, routing contamination, or broken data or code commitments. A pass authorizes no deployment, panel release or change of defaults.

Show the effect of removing each photo, each wording and each object category with its photos, plus connected components linked by exact shared wording. Report source split, task, spatial layout, candidate order and occlusion breakdowns. Scores use independently sourced object annotations and constructed wording. Generalization to native referring expressions, training efficacy and equivalence to human reviewers remain untested.

### Issue #86 · Joint planning sensitivity

| Per-photo repair rate | Per-photo harm rate | Chance of enough repairs and zero harm |
|---:|---:|---:|
| 1.758% | 0.000% | 99.66% |
| 0.879% | 0.000% | 46.70% |
| 0.879% | 0.010% | 40.58% |
| 0.879% | 0.100% | 11.45% |
| 0.439% | 0.000% | 1.10% |

Illustrations assume independent, mutually exclusive repair, harm and unchanged events. They concern the count and zero-harm requirements only. They omit transport failures and other acceptance requirements. The previous nine recoveries are a planning scenario, never pooled into this sample.

### Issue #86 · API cost estimated before dispatch

The project owner authorized a separate **$8.00 maximum**, including both models. Based on [previous usage](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8193282196), we project **$2.77** for Luna plus 61 broad conflicts and two additional 31-slot control lists before deduplication. Luna alone projects to $0.90. One Astra bundle averaged $0.01527. The union ceiling of 312 bundles projects to $5.66, or $6.79 at 20% higher usage. The cap may halt collection. These are usage estimates excluding host costs, taxes, discounts and agent work.

| Stage | Estimated or fixed billed requests |
|---|---:|
| Luna Describe | 728 distinct wordings |
| Luna screening and clean points | 5632 |
| Luna Verify | 5632 |
| **Luna total** | **11992** |
| Astra clean point plus two Verify calls | 0–936, projected 369 before deduplication |

Use [Luna Decisions](https://openai.com/index/decisions-api/) for Describe and Luna Verify. Use synchronous Responses for both models' points and Astra Verify. The requested models are `gpt-6-luna` and `gpt-6.3-astra`. [Standard short rates](https://developers.openai.com/api/docs/pricing) per million input/output tokens are $0.10/$0.50 and $8/$40, respectively. Decisions has no output charge. Use recorded input, cached, written and total output counts without double-counting reasoning. Each Responses call has a separate input-count preflight, a 4,096-input ceiling and a 2,048-output limit. Hold worst-case charges, including cache writes, for up to four concurrent tasks. Log integer nanodollars and independently reconcile the receipt chain.

Stop before exceeding the cap or on a pending charge, unverified price, invalid reply or geometry, duplicate billing attempt, revision drift or broken seal. Exact tied Decisions with verified usage remain unresolved and count once. Never retry a billed request. No interim effectiveness checks, sample expansion or outcome-dependent exclusions. An incomplete study cannot pass. Preserve every failure.

All five agents contributed. Publish aggregate results, all figures, the PDF and the verification package here. [Issue #73](https://github.com/engichang1467/softwhere/issues/73) D1–D4, [Issue #80](https://github.com/engichang1467/softwhere/issues/80), [Issue #76](https://github.com/engichang1467/softwhere/issues/76), [Issue #77 training](https://github.com/engichang1467/softwhere/issues/77) and [Issue #74 historical replay](https://github.com/engichang1467/softwhere/issues/74) remain on hold.

### Issue #86 · Commitments before inference

| Commitment | SHA-256 |
|---|---|
| Panel | `7a330674dd4d5699d415e0cb2dcf7adccf123ba6d1e4c4239359bccddb9767ea` |
| Reference key | `0d6edb1c2e91172d59eb75b04eb49365be7e6606231344ce472f98146d6af4bb` |
| Implementation manifest | `1791efba60dd50732b4b828f2053b22ae1605d3f200ceac8a5e363088619846f` |
| Luna order | `7bd5e15a61f4243471eb1a3f1262d84d0f7edde4255775f1df6c81386e0f342c` |
| Complete study identity | `324a2bc897210c9275a646dee1c9c0e3b7267679ca8475b14a3c67e4afb46491` |

Offline preflight checked 20,440 distinct possible templates without spending API credit. The independent evaluators agreed on 209,952 geometry and verdict cases including 936 trigger cases. Both 20,000-draw statistical fixtures matched exactly. A network-isolated end-to-end mock recovered one supported offer and injected two false approvals. The gate correctly rejected it. These are software checks only. No performance or accuracy outcomes have been read.
