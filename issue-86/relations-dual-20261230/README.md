## Issue #86 · Where Luna went wrong on spatial relations and competing boxes

**30 December 2026 · Keep training paused.** In 12 of 13 surviving reversals, the clean point landed on the named object even though the requested relation was false. A dual marked acceptance was wrong in 30/31 cases after a non-unique first response, versus 50/547 after a unique first response. Rejecting every dual acceptance would raise errors from **304 to 722**. No tested policy qualified.

[12-page report](softwhere-relations-dual.pdf) · [Preregistration](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8221291451) · [Earlier semantic audit](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8220763976) · [Original 2×2 study](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8219546038) · [Denominators](flow.csv) · [All policies](policies.csv) · [Reanalysis inputs](aggregate.json) · [Checksums](SHA256SUMS.txt)

**Cost and scope**

New API usage was **$0.00**. We used the frozen original receipts, candidate geometry, recorded descriptions, assignment manifests and existing scoring references. No new inference, image inspection, annotation, training, historical replay or access to private RefCLEF panels. Host costs are separate. All group definitions and several error totals were known from the previous audit. This is a retrospective mechanism study.

### Issue #86 · 1 · Two questions and their denominators

Luna first tried to locate a unique referent. It later judged each marked candidate separately with its first response visible. A second unmarked location was obtained without that context. Strict Luna A approves a box only if the second point lands inside it and that box receives an explicit acceptance. At most one final box is selected per request. Dual acceptance means that both separate marked checks returned accept.

**C13 asks which object Luna chose.** Of 395 reversed relations, 30 passed strict verification and 14 of those had a non-unique first response. The previous JOINT rule retained 13 of the 14 after an unidentifiable first response and explicit mismatch on the rival. The other 16 strict reversals began with a unique location and were outside JOINT’s scope.

**D31 asks when accepting both boxes is a useful warning.** Among 3,801 strict approvals, 65 followed an explicit non-unique first response. Of those, 31 had dual acceptance and 34 did not. C13 belongs to those other 34. The 14th non-unique reversal was in D31. A rival cannot be both an explicit mismatch and an acceptance, so the target prompt sets must be disjoint. Separately, they shared zero photographs. The two targets cover 44 photos.

| Group | Prompts | Distinct photos | Strict approvals | First non-unique and strict | Dual marks | Wrong strict approvals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All prompts | 6138 | 2046 | 3801 | 65 | 1539 | 170 |
| C395 | 395 | 395 | 30 | 14 | 49 | 30 |
| C30 | 30 | 30 | 30 | 14 | 5 | 30 |
| C14 | 14 | 14 | 14 | 14 | 1 | 14 |
| C13 | 13 | 13 | 13 | 13 | 0 | 13 |
| Other17 | 17 | 17 | 17 | 1 | 5 | 17 |
| All65 | 65 | 64 | 65 | 65 | 31 | 55 |
| D31 | 31 | 31 | 31 | 31 | 31 | 30 |
| Other34 | 34 | 33 | 34 | 34 | 0 | 25 |

The rows overlap. The 13 confirmations of incorrectness follow directly from the selection rule and the constructed references. The new evidence concerns object identity, same-photo comparisons, score distributions and the effect of withdrawing prior approvals.

![Figure 1. Separate paths into the 13 reversed-relation cases and 31 dual acceptances](01-paths.png)

### Issue #86 · 2 · Which object did the point follow?

For each reversal, the subject is the object named first. The landmark is the object whose location defines the relation. We recovered subject identity from the frozen generation and candidate permutation, independently checked it against the supported object names and matched physical rectangles across all three descriptions. All 395 pairs resolved. Each request reverses the order of two separated boxes on the chosen axis.

| Group | N | First subject / landmark / neither / no point | Second subject | Second landmark | Neither | No unique second | Beyond requested edge |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C395 | 395 | 43 / 13 / 22 / 317 | 38 | 10 | 25 | 322 | 10 |
| C30 | 30 | 13 / 3 / 0 / 14 | 26 | 4 | 0 | 0 | 0 |
| C14 | 14 | 0 / 0 / 0 / 14 | 13 | 1 | 0 | 0 | 0 |
| C13 | 13 | 0 / 0 / 0 / 13 | 12 | 1 | 0 | 0 | 0 |
| Other17 | 17 | 13 / 3 / 0 / 1 | 14 | 3 | 0 | 0 | 0 |
| C16 unique | 16 | 13 / 3 / 0 / 0 | 13 | 3 | 0 | 0 | 0 |
| C1 other | 1 | 0 / 0 / 0 / 1 | 1 | 0 | 0 | 0 | 0 |
| C365 outside A | 365 | 30 / 10 / 22 / 303 | 12 | 6 | 25 | 322 | 10 |

C13 has 12/13 subject hits and 1/13 landmark hit. The 17 other strict reversals have 14/17 subject hits. Across all 395, only 73 produced a clean point. Of those, 38 hit the subject, ten the landmark and 25 neither. The 322 non-unique second replies stay in the denominator. Strict approval conditions on containment, so subject frequency among approvals must be read alongside these counts.

| Group | Gap in pixels, median [Q1, Q3] | Gap / axis length, median | Directions positive / zero / negative | Point displacement, median [Q1, Q3] |
| --- | ---: | ---: | ---: | ---: |
| C395 | 69.000 [37.000, 116.000] | 0.122 | 24 / 0 / 49 | −0.265 [−0.453, 0.059] |
| C30 | 69.500 [28.250, 100.250] | 0.114 | 3 / 0 / 27 | −0.396 [−0.482, −0.330] |
| C14 | 73.500 [43.500, 118.250] | 0.118 | 0 / 0 / 14 | −0.471 [−0.490, −0.403] |
| C13 | 75.000 [51.000, 124.000] | 0.120 | 0 / 0 / 13 | −0.477 [−0.491, −0.406] |
| Other17 | 67.000 [24.000, 91.000] | 0.105 | 3 / 0 / 14 | −0.359 [−0.390, −0.314] |
| C16 unique | 67.500 [25.500, 92.750] | 0.108 | 3 / 0 / 13 | −0.358 [−0.395, −0.272] |
| C1 other | — | — | 0 / 0 / 1 | — |
| C365 outside A | 69.000 [38.000, 116.000] | 0.123 | 21 / 0 / 22 | −0.033 [−0.319, 0.126] |

Displacement is the centered clean coordinate relative to the landmark, multiplied by the requested sign and divided by frame width or height. Positive follows the requested direction. We checked crossing the facing edge separately. Of 73 points, 24 had positive displacement and ten cleared the facing edge. **Zero edge crossings among strict reversals is structurally forced.** The subject lies on the opposite side and a landmark click remains inside the landmark. The counts do not independently demonstrate that Luna ignored the relation.

[Geometry and locations](geometry.csv) · [Direction by stage](directions.csv) · [Full marked verdict counts by object role](role-verdicts.csv). Continuous location summaries are omitted for groups with fewer than three observations.

![Figure 2. Named-object, landmark and outside-box selections across the entire reversal panel](02-geometry.png)

### Issue #86 · 3 · Same-photo supported controls

Each photo supplies two supported controls for the same pair. We aligned the box coordinates, since the candidate array was independently permuted for each prompt. Across the 790 supported controls, 785 used the category and five used trace-aligned narrative text. All 26 C13 controls used object names.

| Group | Subject point hits | Subject strict hits | Landmark point hits | Landmark strict hits | Both strict hits | Chosen rectangle correct on its own control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C395 | 373 | 349 | 379 | 346 | 302 | 29 / 30 |
| C30 | 29 | 29 | 27 | 25 | 24 | 29 / 30 |
| C14 | 13 | 13 | 14 | 13 | 12 | 14 / 14 |
| C13 | 12 | 12 | 13 | 12 | 11 | 13 / 13 |
| Other17 | 17 | 17 | 14 | 13 | 13 | 16 / 17 |
| C16 unique | 16 | 16 | 13 | 12 | 12 | 15 / 16 |
| C1 other | 1 | 1 | 1 | 1 | 1 | 1 / 1 |
| C365 outside A | 344 | 320 | 352 | 321 | 278 | — |

For C13, the same physical rectangle was correctly selected on the corresponding supported prompt in all 13 cases. Both objects were correctly approved on 11 of 13 photos. Across all 395 reversals the marked subject was accepted independently on 249 requests and the landmark on 68. Forty-nine had both positive marks. The clean location requirement reduced strict false approvals to 30. These are different stages and must not be added.

This pattern is consistent with identifying an object while accepting an invalid description. Alternative explanations include a fallback to the named object when no valid answer exists, and correlated mistakes between the two marked checks. A category-only control does not supply a matched true relational sentence.

![Figure 3. Matching the two physical boxes across reversed and supported descriptions](03-same-photo.png)

### Issue #86 · 4 · How frequently did both candidates get approved?

There were 12,274 recorded marks for 6,137 prompts. The 93 within-request ties affected 91 prompts, so two prompts had ties on both marks. Exactly 6,046 pairs had two resolved verdicts. There were 1,539 pairs of positive marks (25.45% of resolved pairs). Of those, 961 did not result in strict approval and 578 did. A missing first location prevented both marks on one prompt.

| Strict approval group | N | Wrong | Wrong share | Ambiguous | Absent | Reversed | Wrong box, supported | Rival ties |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All strict | 3801 | 170 | 4.47% | 118 | 14 | 30 | 8 | 32 |
| Dual strict | 578 | 80 | 13.84% | 64 | 8 | 5 | 3 | 0 |
| Other strict | 3223 | 90 | 2.79% | 54 | 6 | 25 | 5 | 32 |
| D31 | 31 | 30 | 96.77% | 24 | 5 | 1 | 0 | 0 |
| Other34 | 34 | 25 | 73.53% | 11 | 1 | 13 | 0 | 1 |
| Other dual | 547 | 50 | 9.14% | 40 | 3 | 4 | 3 | 0 |
| Other single | 3189 | 65 | 2.04% | 43 | 5 | 12 | 5 | 31 |

“Other dual” is the 547 dual approvals with a unique first point. “Other single” is the 3,189 remaining strict approvals with a unique first point, including unresolved rival votes. Among the non-unique approvals, D31 was wrong on 96.77% and the other 34 on 73.53%. Among the unique-first approvals those rates were 9.14% and 2.04%.

D31 contained 30 requests where neither box was valid and one valid request. The other 547 dual approvals contained 500 supported requests, with 497 correct selections. That large composition difference precludes treating these error rates as the causal effect of the initial judgment. In particular, the 30/31 result does not estimate the reliability of dual acceptance on arbitrary prompts.

![Figure 4. Dual acceptance risk inside and outside the selected 65](04-dual.png)

### Issue #86 · 5 · What did Luna’s scores say?

Each acceptance probability comes from a different single-box request. Acceptance can win a multi-class vote without a majority. A winning margin is the highest class probability minus the runner-up within one request. The confidence field is reported separately. All score comparisons below use paired requests with two available probability vectors. Within-request ties are excluded from paired summaries. Equality of two valid across-box probabilities is a different event.

| Group | Score | Selected median [Q1, Q3] | Rival median [Q1, Q3] | Paired difference median [Q1, Q3] |
| --- | ---: | ---: | ---: | ---: |
| C13 | Acceptance | 0.710 [0.620, 0.800] | 0.220 [0.100, 0.260] | 0.550 [0.380, 0.620] |
| C13 | Winning margin | 0.480 [0.380, 0.670] | 0.410 [0.230, 0.580] | 0.070 [−0.190, 0.210] |
| C13 | Confidence | 0.640 [0.520, 0.750] | 0.590 [0.430, 0.680] | 0.090 [−0.070, 0.180] |
| Other17 | Acceptance | 0.700 [0.620, 0.790] | 0.270 [0.220, 0.460] | 0.350 [0.230, 0.520] |
| Other17 | Winning margin | 0.490 [0.330, 0.630] | 0.290 [0.160, 0.430] | 0.160 [−0.040, 0.270] |
| Other17 | Confidence | 0.620 [0.520, 0.740] | 0.470 [0.370, 0.600] | 0.140 [0.020, 0.220] |
| D31 | Acceptance | 0.750 [0.600, 0.880] | 0.620 [0.480, 0.765] | 0.070 [−0.005, 0.305] |
| D31 | Winning margin | 0.560 [0.340, 0.825] | 0.370 [0.145, 0.630] | 0.080 [−0.015, 0.495] |
| D31 | Confidence | 0.690 [0.500, 0.850] | 0.520 [0.350, 0.705] | 0.080 [−0.005, 0.385] |
| Other34 | Acceptance | 0.720 [0.600, 0.870] | 0.220 [0.170, 0.320] | 0.510 [0.340, 0.610] |
| Other34 | Winning margin | 0.560 [0.380, 0.790] | 0.310 [0.190, 0.490] | 0.160 [−0.020, 0.470] |
| Other34 | Confidence | 0.650 [0.500, 0.840] | 0.440 [0.390, 0.590] | 0.140 [−0.040, 0.360] |
| Other dual | Acceptance | 0.730 [0.600, 0.850] | 0.510 [0.465, 0.590] | 0.190 [0.070, 0.320] |
| Other dual | Winning margin | 0.550 [0.310, 0.750] | 0.150 [0.060, 0.275] | 0.350 [0.140, 0.580] |
| Other dual | Confidence | 0.660 [0.500, 0.810] | 0.390 [0.335, 0.490] | 0.240 [0.090, 0.400] |
| Dual strict | Acceptance | 0.730 [0.600, 0.850] | 0.510 [0.470, 0.590] | 0.190 [0.060, 0.320] |
| Dual strict | Winning margin | 0.550 [0.310, 0.750] | 0.150 [0.060, 0.290] | 0.330 [0.130, 0.570] |
| Dual strict | Confidence | 0.660 [0.500, 0.810] | 0.390 [0.340, 0.490] | 0.235 [0.080, 0.400] |

| Group | Paired | Selected higher | Equal | Selected lower | Both >0.50 | Both ≥0.80 | Gap ≥0.25 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C13 | 13 | 13 | 0 | 0 | 0 | 0 | 13 |
| Other17 | 17 | 17 | 0 | 0 | 2 | 0 | 11 |
| D31 | 31 | 21 | 2 | 8 | 20 | 5 | 10 |
| Other34 | 33 | 33 | 0 | 0 | 0 | 0 | 31 |
| Other dual | 547 | 466 | 8 | 73 | 265 | 3 | 219 |
| Dual strict | 578 | 487 | 10 | 81 | 285 | 8 | 229 |

In C13, the selected score exceeded its rival by at least 0.25 in all 13 cases. The median paired gap was 0.55. The group was selected for an explicit rival mismatch, so large gaps must be interpreted conditionally. In D31, both acceptance probabilities were greater than 0.50 in 20 cases. Five had both at least 0.80. The median paired difference, 0.07, is computed before aggregation. The two box scores do not have to sum to one. [All score distributions](scores.csv) · [Direction and threshold counts](score-counts.csv)

![Figure 5. Paired probability differences with interquartile ranges](05-scores.png)

### Issue #86 · 6 · Candidate order, visual prominence and controls

| Group | Cases | Larger | Nearer center | First listed | Chosen control hit | Rival control hit | Both hit | Chosen self-comparison |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C13 | 13 | 7 | 5 | 6 | 13 | 11 | 11 | 0 |
| Other17 | 17 | 8 | 14 | 8 | 16 | 14 | 13 | 0 |
| D31 | 31 | 19 | 18 | 16 | 28 | 29 | 26 | 1 |
| Other34 | 34 | 22 | 19 | 15 | 34 | 24 | 24 | 9 |
| Other dual | 547 | 269 | 282 | 288 | 546 | 506 | 505 | 497 |

D31 selected the larger rectangle in 19 of 31 cases and the more central one in 18. The other 34 had 22 larger and 19 more central. The C13 counts were seven larger, five more central and six first-listed. Area is measured in native pixels. Centrality uses squared center-to-frame-center distance. List position alone does not identify elapsed order. The [control table](controls.csv) includes ties and self-comparisons.

In D31, the selected rectangle was approved correctly on its supported control in 28 cases, including one identical prompt. Removing that mechanical match leaves 27 hits out of 30 distinct supported comparisons. The rival was correctly selected on 29 of 31. These comparisons share photos and model behavior. In the unique-first dual group, 497 chosen control rows repeat the selected supported prompt itself. Their agreement is not independent corroboration.

![Figure 6. Area, centrality, list order and supported control outcomes](06-controls.png)

### Issue #86 · 7 · What if we withhold dual acceptances?

KEEP leaves every decision unchanged. ALL65 withholds all 65 original non-unique strict approvals. JOINT retains only unidentifiable plus an explicit rival mismatch within those 65. RIVAL requires only the rival mismatch within those 65. DUAL65 withdraws only dual acceptance in that group. DUAL applies that veto everywhere in strict A. WEAK withdraws a selected score at or below 0.50 within the 65. UNION is DUAL or WEAK.

F counts prevented false approvals. L counts correct hits lost. Net change against KEEP is L − F. Preventing a wrong supported alternative still leaves its missed target. Each withdrawal applies once. All other answers are frozen, including B overrides and any Astra checks, with no replacement, rerouting or refilling. The parent’s strict A and full marked M are scored separately.

| Rule | F | L | C13 removed | D31 removed | Veto precision | A errors | M errors | M coverage | M approval precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KEEP | 0 | 0 | 0 | 0 | — | 631 | 304 | 67.74% | 95.55% |
| ALL65 | 55 | 10 | 13 | 31 | 84.62% | 586 | 259 | 66.68% | 96.82% |
| JOINT | 41 | 8 | 0 | 31 | 83.67% | 598 | 271 | 66.94% | 96.50% |
| RIVAL | 31 | 1 | 0 | 31 | 96.88% | 601 | 274 | 67.22% | 96.27% |
| DUAL65 | 30 | 1 | 0 | 31 | 96.77% | 602 | 275 | 67.24% | 96.24% |
| DUAL | 80 | 498 | 0 | 31 | 13.84% | 1049 | 722 | 58.33% | 97.07% |
| WEAK | 5 | 2 | 1 | 3 | 71.43% | 628 | 301 | 67.63% | 95.66% |
| UNION | 82 | 500 | 1 | 31 | 14.09% | 1049 | 722 | 58.26% | 97.12% |

The DUAL65 veto prevented 30 wrong approvals and sacrificed one valid target. M fell from 304 to 275 errors. Extending the veto to the remaining 547 cases prevented 50 additional errors but lost 497 valid hits. The extra 447 net errors brought M to 722. The apparent gain in retained precision excludes the cost of unanswered valid requests.

The seven weak cases comprised five false and two correct approvals. Three overlapped DUAL and all three were wrong. The remaining four contributed two repairs and two losses. That explains why DUAL and UNION have equal net errors but different gross costs. Only one C13 case was removed by the weak-score test. [Policy metrics](policies.csv) · [All 64 workflow comparisons](workflows.csv)

![Figure 7. The cost of extending a veto outside its original subgroup](07-vetoes.png)

### Issue #86 · 8 · Paired inference, harm and error costs

| Rule | Δ vs KEEP, pp | 95% interval | Δ vs ALL65, pp | 95% interval | Photos losing a hit | Loss upper | Qualifies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KEEP | 0 | [0, 0] | +0.367 | [+0.244, +0.497] | 0 | 0.180% | No |
| ALL65 | −0.367 | [−0.497, −0.244] | 0 | [0, 0] | 9 | 0.833% | No |
| JOINT | −0.269 | [−0.383, −0.163] | +0.098 | [+0.033, +0.171] | 8 | 0.769% | No |
| RIVAL | −0.244 | [−0.334, −0.155] | +0.122 | [+0.024, +0.220] | 1 | 0.272% | No |
| DUAL65 | −0.236 | [−0.326, −0.155] | +0.130 | [+0.033, +0.228] | 1 | 0.272% | No |
| DUAL | +3.405 | [+3.022, +3.780] | +3.772 | [+3.389, +4.154] | 428 | 22.747% | No |
| WEAK | −0.024 | [−0.065, +0.016] | +0.342 | [+0.220, +0.464] | 2 | 0.353% | No |
| UNION | +3.405 | [+3.030, +3.788] | +3.772 | [+3.389, +4.154] | 430 | 22.847% | No |

Negative change favors the row policy. A research signal required both upper endpoints below zero, zero valid answers lost and a one-sided exact 97.5% binomial upper bound below 0.50% on photographs losing any valid hit. DUAL65 met the numerical harm margin at 0.272%, but lost one correct answer and made 16 more errors than ALL65. None of the eight rows passed every requirement. The harm limits presume independent photographs. KEEP has zero withdrawals by construction.

| Rule | Photos better / worse / tied vs KEEP | Two-sided sign p | Photos better / worse / tied vs ALL65 | Two-sided sign p | Both a repair and loss vs KEEP |
| --- | ---: | ---: | ---: | ---: | ---: |
| KEEP | 0 / 0 / 2046 | — | 9 / 55 / 1982 | 3.542e-9 | 0 |
| ALL65 | 55 / 9 / 1982 | 3.542e-9 | 0 / 0 / 2046 | — | 0 |
| JOINT | 41 / 8 / 1997 | 1.965e-6 | 1 / 14 / 2031 | 9.766e-4 | 0 |
| RIVAL | 31 / 1 / 2014 | 1.537e-8 | 8 / 24 / 2014 | 7.000e-3 | 0 |
| DUAL65 | 30 / 1 / 2015 | 2.980e-8 | 8 / 25 / 2013 | 4.551e-3 | 0 |
| DUAL | 54 / 408 / 1584 | 2.591e-68 | 40 / 434 / 1572 | 1.093e-84 | 26 |
| WEAK | 5 / 2 / 2039 | 4.531e-1 | 7 / 50 / 1989 | 4.237e-9 | 0 |
| UNION | 55 / 409 / 1582 | 6.201e-68 | 38 / 433 / 1575 | 5.568e-86 | 27 |

We drew 20,000 paired whole-photo bootstrap samples with PCG64 seed 42. Each original source split × boundary stratum was resampled using sorted joint count vectors. Each photograph retains its six offers and all eight policies in the same draw. Signed changes use 12,276 offered boxes. The linear 2.5th and 97.5th percentiles give nominal intervals. Using joint vectors for eight rules can change bootstrap endpoints slightly relative to earlier runs. Exact sign tests describe directions on non-tied photographs. They do not measure mean magnitudes. This exploratory study does not adjust for selecting the cohorts or multiple hypotheses.

| Policy | 1× vs KEEP | 2× | 5× | 10× | 1× vs ALL65 | 2× | 5× | 10× |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KEEP | 0 | 0 | 0 | 0 | +45 | +100 | +265 | +540 |
| ALL65 | −45 | −100 | −265 | −540 | 0 | 0 | 0 | 0 |
| JOINT | −33 | −74 | −197 | −402 | +12 | +26 | +68 | +138 |
| RIVAL | −30 | −61 | −154 | −309 | +15 | +39 | +111 | +231 |
| DUAL65 | −29 | −59 | −149 | −299 | +16 | +41 | +116 | +241 |
| DUAL | +418 | +338 | +98 | −302 | +463 | +438 | +363 | +238 |
| WEAK | −3 | −8 | −23 | −48 | +42 | +92 | +242 | +492 |
| UNION | +418 | +336 | +90 | −320 | +463 | +436 | +355 | +220 |

A false approval costs the specified weight while a missed correct answer costs one. Negative values lower total cost. The universal dual veto costs 418 extra errors at equal weights. It saves 302 weighted error units against KEEP at 10×, while still costing 238 more than ALL65. The safety requirements remain binding. These weights are unrelated to API prices.

![Figure 8. Paired uncertainty and gross loss against both registered controls](08-uncertainty.png)

### Issue #86 · 9 · Where the findings might fail to transfer

| Requested direction | Reversals | Point on subject | Point on landmark | Strict approvals | C13 | C13 subject hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| right | 146 | 4 | 7 | 7 | 1 | 0 |
| left | 101 | 16 | 0 | 15 | 10 | 10 |
| below | 68 | 5 | 2 | 1 | 0 | 0 |
| above | 80 | 13 | 1 | 7 | 2 | 2 |

| Dimension | Level | C13 cases | C13 subject | D31 cases | D31 wrong |
| --- | ---: | ---: | ---: | ---: | ---: |
| cohort | edge | 7 | 6 | 9 | 9 |
| cohort | interior | 6 | 6 | 22 | 21 |
| mode | diff | 13 | 12 | 2 | 1 |
| mode | extreme | 0 | 0 | 8 | 8 |
| mode | pair | 0 | 0 | 21 | 21 |
| occlusion | False | 7 | 6 | 19 | 18 |
| occlusion | True | 6 | 6 | 12 | 12 |
| part | test | 0 | 0 | 2 | 2 |
| part | train | 12 | 11 | 29 | 28 |
| part | validation | 1 | 1 | 0 | 0 |
| smaller | large | 13 | 12 | 28 | 27 |
| smaller | small | 0 | 0 | 3 | 3 |
| source_type | manual | 6 | 5 | 14 | 14 |
| source_type | mixed | 5 | 5 | 17 | 16 |
| source_type | verified | 2 | 2 | 0 | 0 |
| wording | repeated | 4 | 4 | 31 | 30 |
| wording | singleton | 9 | 8 | 0 | 0 |

Twelve C13 and 29 D31 photos came from the source training split. There were 13 distinct C13 phrases and 25 D31 phrases. Every D31 expression was repeated somewhere on the panel. The small flag means the smaller box covers under 2% of its image. The occlusion and boundary flags describe the scene and do not identify which candidate was obscured. [All strata, including empty cells](strata.csv)

Ten C13 prompts requested the left side. Removing those leaves two subject hits and one landmark hit on three cases. There was no C13 example requesting below. Removing 24 ambiguous D31 cases leaves six wrong approvals on seven prompts. [Target omissions](target-omissions.csv) include all four requested directions and reference families.

| Rule | Comparator | Drop one photo | Repeated wording | Connected component | Both incomplete photos |
| --- | ---: | ---: | ---: | ---: | ---: |
| DUAL65 | KEEP | −0.244 to −0.228 | −0.249 to −0.222 | −0.239 to −0.112 | −0.236 |
| DUAL65 | ALL65 | +0.122 to +0.147 | +0.107 to +0.148 | +0.122 to +0.224 | +0.130 |
| DUAL | KEEP | +3.390 to +3.415 | +3.290 to +3.509 | +3.389 to +3.579 | +3.408 |
| DUAL | ALL65 | +3.757 to +3.790 | +3.666 to +3.876 | +3.753 to +3.915 | +3.775 |
| UNION | KEEP | +3.390 to +3.415 | +3.290 to +3.509 | +3.389 to +3.579 | +3.408 |
| UNION | ALL65 | +3.757 to +3.790 | +3.666 to +3.876 | +3.753 to +3.915 | +3.775 |

The entries show ranges of signed percentage-point changes after leaving out the indicated unit. Wording removal drops all photos with a repeated phrase, and components connect photos sharing wording transitively. The largest component spans 1,897 photographs. The two missing replies remain unavailable. Dropping both photos leaves 2,044. The identical rounded endpoints of DUAL and UNION in some rows concern net changes and do not imply identical withdrawals. [Complete sensitivity table](robustness.csv)

![Figure 9. Requested directions, source imbalance and sensitivity to removing groups](09-robustness.png)

### Issue #86 · 10 · Decision and next falsifiable experiment

**Keep current defaults and the training pause.** The first result is consistent with recognizing the subject while failing to enforce the relation. The second indicates that accepting both boxes has a different risk profile after a unique first response. Neither finding establishes a causal effect of showing the prior. There is no matched true relational sentence in the original design. Reference geometry is used only for diagnosis.

**Proposed next study, pending a separate decision**

1. Use previously unseen photographs and independently written descriptions. Within each image, test object-only naming, a true relationship, the same sentence with just the relation reversed, and a subject–landmark swap. Counterbalance left, right, above and below, object size, centrality and candidate order.
2. Randomize whether the marked verifier sees the original Locate response. Keep the other inputs fixed. Assign conditions before the marked outcome. Enroll all prompts before verification and report common denominators.
3. Preregister false approval on reversed relations, correct retention on true relations and interaction with first-location uniqueness. Report paired whole-photo uncertainty and gross losses against unchanged and blanket-withholding controls. Keep references out of policy decisions.
4. Use [Issue #73](https://github.com/engichang1467/softwhere/issues/73) to determine data permissions and scientific progression. [Issue #80](https://github.com/engichang1467/softwhere/issues/80) and [Issue #76](https://github.com/engichang1467/softwhere/issues/76) remain gated. [Issue #77 training](https://github.com/engichang1467/softwhere/issues/77) and [Issue #74 historical replay](https://github.com/engichang1467/softwhere/issues/74) remain paused. No further calls or spending are scheduled by this report.

![Figure 10. A prospective matched-relation design with randomized prior disclosure](10-decision.png)

### Issue #86 · Integrity and reproduction

The [registration](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8221291451) was published at 12:45:36 UTC on 30 December 2026. We froze the private decision masks and evidence commitments at 12:47:14 UTC. The scored evidence was recorded at 12:49:55 UTC. The [archived registration](preregistration.md) accompanies the public tables.

The parent ledger reconciled 26,104 attempts, comprising 26,009 completed replies, 93 tied marks and two unavailable replies. Original commitments, stage hashes, request uniqueness, known reservations, probability normalization, unique winning decisions and earlier control outputs were verified on the host. We did not regenerate missing replies or reconstruct missing vectors. Policy masks agreed under a second implementation, candidate reversal, record reversal and perturbed reference keys. The rules require only recorded decision fields and prior strict eligibility. They cannot access category, reference identity, wording, geometric truth or Astra evidence. No re-billing was needed.

Sagan reviewed uncertainty and gross harm, Hegel reviewed physical box matching, Descartes checked scores and ledger accounting, Carson examined selection and transfer, and Planck reviewed the decision. All five are AI agents. No additional human judgments were collected.

To reproduce the public checks in a complete copy of the release directory, use Python 3.11 or later and NumPy.

```bash
python3 diagnostic.py
python3 verify.py
```

The [analysis module](diagnostic.py) and [verifier](verify.py) check the aggregate evidence and reproduce paired estimates. In the CSV files, “Other17” excludes C13 from all 30 strict reversals, “Other34” excludes D31 from the 65, “Other dual” denotes dual acceptance with a unique first location, and “Other single” includes unresolved rival votes. “First” in control position counts means index zero in the frozen candidate list. Exact coordinates, individual scores, private hashes and original responses stay in the restricted archive. The public tables permit count and interval checks. They cannot independently prove the underlying visual references.

The parent panel used [Open Images](https://storage.googleapis.com/openimages/web/factsfigures_v7.html) annotations by Google LLC and [Localized Narratives](https://google.github.io/localized-narratives/) by Pont-Tuset et al. under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [original release](https://github.com/engichang1467/softwhere/tree/dc6eff3654be19a91e75c1552a11cb0e0a30c927/issue-86/factorial-2046-20261230) documents source limitations. The current release contains no photographs, marked images, exact prompt strings, identities, credentials or case-level receipts.
