## Issue #86 · Independent 2×2 routing and verification on 2,046 fresh photos

**30 December 2026 · Neither primary effect met its target**

Prioritizing requests without a Luna conflict reduced the candidate error rate by 0.179 percentage points. The adjusted upper bound was −0.108, short of the required −0.20. Skipping marked verification changed error by +0.003 points. All four policies exceeded the safety limit on the adjusted upper bound. Two unavailable Luna responses also failed the delivery requirement. Keep the existing rules and training pause.

[16-page PDF](softwhere-factorial-2046.pdf) · [Four-arm table](arms.csv) · [Main effects and intervals](effects.csv) · [Safety](safety.csv) · [Complete aggregate data](aggregate.json) · [Checksums](SHA256SUMS.txt)

[Enrollment](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8216582222) · [Prospective registration](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8217788085) · [Delivery incident](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8217962546) · [Blind allocation](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8218938066) · [20,000-seed development study](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8216335831) · [Preceding broad test](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8215565630) · [Five-arm discovery](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8213906161)

**Qualification remains on hold.** 2 prompts on 2 photos had unavailable evidence. The first HTTP 503 was logged before any accuracy analysis. The study retained every enrolled photo and applied the original fallback. The complete-delivery requirement cannot be met. No unavailable or billed attempt was repeated. The effect estimates below describe this cohort. No defaults, data releases, historical replays or training states changed.

**Budget.** The initial $14.86 estimate included every historical type of recheck. Keeping the two-point recoveries reduced the registered projection to $13.94. Usage on valid or tied receipts was **$9.8199959**. Including reported usage for any invalid response gives **$9.8202166** in known usage. Replacing unavailable responses by their maximum charges gives **$9.8230679** against the shared $20.00 ceiling. Charges exclude infrastructure, taxes and agent work. The provider invoice may differ from these usage estimates.

### Issue #86 · 1 · Independence, enrollment and visual checks

We screened 9,000 candidates and kept 3,011 for a second visual review. Each enrolled image had two different AI agents assess eligibility. We presented incomplete sheets again, checked for out-of-range decisions and conservatively discarded three unreliable sheets containing 234 positions. Among 2,160 photos that passed both reviews, we enrolled exactly 2,046 in the predetermined order, leaving 114 unused. No paid study outcome entered enrollment.

The audit excluded 18,718 previously stored Open Images photos and all 3,921 profiles represented in earlier measured panels. Each enrolled photo has its own credited profile. The minimum thumbnail fingerprint distance was 33 of 256 bits against the enrolled and historical pool. The prior index contained 19,034 fingerprints. These checks cannot establish complete identity independence or exclude proprietary pretraining exposure.

| Audit dimension | Cohort |
|---|---:|
| Credited profiles | 720 never staged, 1,326 seen only on unused candidates |
| Source train / validation / test | 1,793 / 61 / 192 |
| Manual / mixed / verified automatic boxes | 1,051 / 909 / 86 |
| Pair / separated extremes / distinct classes | 935 / 716 / 395 |
| Boundary / occlusion flags | 761 / 1,041, overlapping |
| Orientation metadata missing | 422, checked visually and for normal raster orientation |

The source is [Open Images](https://storage.googleapis.com/openimages/web/download_v7.html). We required image-level positives, usable individual boxes and distinct locations. The audit cross-checked original column names, licensing records, raster digests, source identities, annotations and the second-review records. Box annotation methods differ in localization precision. We report source-specific results below.

![Figure 1. Enrollment and double review of fresh public photos](01-roster.png)

### Issue #86 · 2 · What the 12,276 decisions represent

Every photo supplies two supported prompts and one unsupported prompt. Each has two nonoverlapping candidate boxes. A supported prompt has one correct answer. Both boxes must be withheld on a challenge. We score 4,092 supported candidates and 8,184 probes. An approved probe and a missed correct target each cost one error. A wrong selection can cost two. All denominators include abstentions.

| Supported prompts | Count |
|---|---:|
| Horizontal relation | 2805 |
| Vertical relation | 403 |
| Class | 785 |
| Projected size | 93 |
| Trace-aligned human phrase | 6 |

| Unsupported prompts | Count |
|---|---:|
| Ambiguous repeated class | 1342 |
| Explicitly absent object | 309 |
| Contradicted spatial relation | 395 |

Only six normalized phrases from [Localized Narratives](https://google.github.io/localized-narratives/) passed the trace-to-box check and all five agent reviews. All other wording was constructed. A trace needed at least three samples, at least 65% inside its target and no sample inside the other box. The panel has 1,375 distinct strings, with 131 occurrences of the most common wording. No new human response was collected. This study tests box review and cannot demonstrate natural-language grounding or trained-selector quality.

![Figure 2. Annotation, contributor history and language coverage](02-sources.png)

### Issue #86 · 3 · What changed between arms

The shared A baseline requires explicit marked Luna acceptance plus an unmarked point in the same box. B also restores an alternative if both Luna points land in it, it received an explicit mismatch, and the competing box was accepted. All four arms preserve every B decision, including any incorrect one. A valid marked tie counts as a response without supplying a positive or a mismatch.

A residual prompt has complete Luna evidence, a unique second point and no B approval. D is an additional conflict when Luna marked a box away from that point as acceptable. O is an eligible abstention without this conflict. Uniform routing samples from both. Outside-first routing uses O before spending any remaining slots on D. Neither sees the answer key.

| Policy | Routing | Acceptance |
|---|---:|---:|
| HM · Uniform + marked | Uniform | Astra point in box and marked acceptance |
| OM · Outside first + marked | Outside first | Astra point in box and marked acceptance |
| HP · Uniform + point | Uniform | Astra point in box only |
| OP · Outside first + point | Outside first | Astra point in box only |

Both routing arms use the same ordering within groups. Each unmarked Astra call sees the original photo without a previous answer. Each marked call sees one candidate and the first Luna point. All arms share model receipts where prompts overlap. The two verification levels differ in the information used and the number of calls needed for deployment.

![Figure 3. The two routing rules crossed with two verification rules](03-design.png)

### Issue #86 · 4 · Blinded allocation

Luna produced 566 strict empty cases with unique second points and complete evidence. B recovered 48, leaving 518 eligible requests, split into 139 additional conflicts and 379 outside cases. The registered quota was **215 per arm**. K is the floor of five twelfths of the eligible count, capped at 330 and at least one for a nonempty pool.

The two seed-42 lists shared 165 prompts. Their union had 265. We scheduled 518 distinct bundles with 0 outside the 990-bundle cap. The original roster was held fixed. All eligible prompts were assigned, enabling the full offline allocation analysis.

![Figure 4. The blinded allocation and four-arm overlap](04-allocation.png)

### Issue #86 · 5 · Arm-level results

The first column of error rates uses exact probabilities over assignments. The other columns show the realized seed-42 deployment. Counts for A and B are shared by every schedule. We score each candidate decision individually.

| Policy | Primary error rate | Seed-42 rate | Misses | False approvals | Errors | Restored vs B | Added wrong vs B | Lost vs B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A · Strict Luna | 5.140% | 5.140% | 461 | 170 | 631 | 0 | 0 | 42 |
| B · Two-point Luna | 4.847% | 4.847% | 419 | 176 | 595 | 0 | 0 | 0 |
| HM · Uniform + marked | 3.863% | 3.959% | 305 | 181 | 486 | 114 | 5 | 0 |
| OM · Outside first + marked | 3.678% | 3.690% | 273 | 180 | 453 | 146 | 4 | 0 |
| HP · Uniform + point | 3.860% | 3.910% | 298 | 182 | 480 | 121 | 6 | 0 |
| OP · Outside first + point | 3.687% | 3.682% | 270 | 182 | 452 | 149 | 6 | 0 |

B retained all strict A approvals. Its additional narrow rule recovered 42 supported targets and introduced 6 new false approvals relative to A. The review policy retains these decisions in every arm. At 215 slots, outside-first with marking had the lowest expected count at 451.48 errors. On seed 42 alone, outside-first point-only led by one error. All four carried forward six new mistakes from the two-point rule.

| Policy at 215 slots | Expected errors | Expected new false vs B | Expected extra Astra USD |
|---|---:|---:|---:|
| HM · Uniform + marked | 474.22 | 3.74 | $3.258693 |
| OM · Outside first + marked | 451.48 | 4.54 | $3.256536 |
| HP · Uniform + point | 473.80 | 7.06 | $1.179678 |
| OP · Outside first + point | 452.61 | 7.94 | $1.177914 |

These expectations average over assignments on the same 518 recorded cases. The best expected error count and the fewest expected false additions belong to different policies.

![Figure 5. Primary error rates and the fixed paired deployment](05-results.png)

### Issue #86 · 6 · Registered marginal effects and interaction

The routing effect averages OM − HM and OP − HP. The point effect averages HP − HM and OP − OM. Interaction is (OP − OM) − (HP − HM). Negative main effects favor outside-first or point-only respectively. All entries are percentage points of candidate error. A smaller number is better.

| Contrast | Δ pp | Nominal 95% interval | Protected upper pp | Effect check |
|---|---:|---:|---:|---:|
| Outside first minus uniform | −0.179 | [−0.237, −0.126] | −0.108 | Unmet |
| Point only minus marked | +0.003 | [−0.023, +0.029] | +0.039 | Unmet |
| Interaction | +0.013 | [−0.006, +0.032] | — | Descriptive |
| Routing with marking | −0.185 | [−0.244, −0.133] | — | Descriptive |
| Routing with point | −0.173 | [−0.233, −0.118] | — | Descriptive |
| Point effect, uniform | −0.003 | [−0.030, +0.024] | — | Descriptive |
| Point effect, outside first | +0.009 | [−0.019, +0.038] | — | Descriptive |

The two main effects and four deployment safety tests share one-sided familywise alpha 0.025 using Bonferroni. A primary effect required the 99.5833rd percentile strictly below −0.20 pp, equivalent to an improvement exceeding 24.552 errors over the full panel. The interaction and simple effects are descriptive. Neither can replace a primary result.

With full coverage, the uniform weight is K/R. Outside-first allocates up to K to O and then spends the balance on D. The 20,000 stratified draws resample whole photos and keep all six offers together. We recompute counts, quota and inclusion weights on every draw. Source split × boundary is the stratum. We sampled sorted anonymous vectors with PCG64 seed 42 and linear percentiles. The observed routing benefit amounts to about 22 fewer errors per 12,276 candidate decisions. The point-only interval spans improvements and losses. This study did not establish equivalence. [Fixed-deployment contrasts](fixed-effects.csv) · [Anonymous bootstrap inputs](photo-weights.csv)

![Figure 6. Routing, verification, interaction and paired uncertainty](06-effects.png)

### Issue #86 · 7 · Gross safety, independent of the net gains

A new false approval affects a photograph even if the policy also restores a correct answer on it. The denominator is always 2,046 photographs. A separate check requires zero B withdrawals. A policy can preserve all B recoveries yet introduce new mistakes.

| Deployment | Affected photos | Rate | Nominal upper | Protected upper | Below 0.50% |
|---|---:|---:|---:|---:|---:|
| HM · Uniform + marked | 5 | 0.244% | 0.569% | 0.703% | Unmet |
| OM · Outside first + marked | 4 | 0.196% | 0.500% | 0.627% | Unmet |
| HP · Uniform + point | 6 | 0.293% | 0.637% | 0.777% | Unmet |
| OP · Outside first + point | 6 | 0.293% | 0.637% | 0.777% | Unmet |

| Allocation-independent envelope | Affected photos | Protected upper | Below 0.50% |
|---|---:|---:|---:|
| All marked opportunities | 9 | 0.990% | Unmet |
| All point-only opportunities | 17 | 1.518% | Unmet |

The first table uses the actual seed-42 assignments. A fixed quota links the assignment of different photos. The second table therefore counts any photograph with a potential false approval across the entire eligible set, even if it was never drawn in the first table. It also treats any unobserved residual as a potential harm. This removes the allocation dependence. The exact binomial limits remain model-based and presume independent photos. Two events yield a protected upper bound of 0.4634%, and three give 0.5472%. Even the lowest protected upper bound was 0.627% on four affected photos. The limit was 0.50%. Removing the two incomplete photos leaves both primary effects below the required improvement.

![Figure 7. Added false approvals, protected bounds and preservation of B](07-safety.png)

### Issue #86 · 8 · Separating opportunity from the marked veto

| Pool | Eligible | Complete | Supported | Point hits | Marked hits | Point false | Marked false | Good hits blocked | False prevented |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D · Additional conflicts | 139 | 139 | 72 | 44 | 39 | 3 | 1 | 5 | 2 |
| O · Outside conflicts | 379 | 379 | 288 | 265 | 261 | 14 | 8 | 4 | 6 |

Across all 518 opportunities, marked verification prevented eight false approvals and blocked nine correct recoveries. All 17 point-only false additions concerned unsupported requests. Nine still passed the marked check. These use the same unmarked responses on complete pairs. The comparison cannot separate the effect of seeing a box from the shared previous Luna location. A future experiment would need to randomize prior visibility explicitly. [Per-group recovery counts](recovery.csv)

![Figure 8. Targets recovered and false approvals prevented by verification](08-recovery.png)

### Issue #86 · 9 · Routing seeds and quota sensitivity

| Arm | Exact expected errors | Mean across seeds | Central 95% of schedules | Seed-42 errors | Schedules adding any false approval |
|---|---:|---:|---:|---:|---:|
| HM · Uniform + marked | 474.22 | 474.23 | 463.0–486.0 | 486 | 99.275% |
| OM · Outside first + marked | 451.48 | 451.51 | 442.0–461.0 | 453 | 99.920% |
| HP · Uniform + point | 473.80 | 473.83 | 461.0–486.0 | 480 | 99.995% |
| OP · Outside first + point | 452.61 | 452.66 | 442.0–463.0 | 452 | 100.000% |

| Assigned prompts | HM | OM | HP | OP |
|---|---:|---:|---:|---:|
| 0 | 595.00 | 595.00 | 595.00 | 595.00 |
| 51 | 566.35 | 560.96 | 566.25 | 561.22 |
| 129 | 522.53 | 508.89 | 522.28 | 509.57 |
| 215 | 474.22 | 451.48 | 473.80 | 452.61 |
| 259 | 449.50 | 422.11 | 449.00 | 423.47 |
| 330 | 409.61 | 374.71 | 408.98 | 376.45 |
| 388 | 377.03 | 339.54 | 376.28 | 341.35 |
| 518 | 304.00 | 304.00 | 303.00 | 303.00 |

After computing one blinded SHA-256 permutation per seed from 0 to 19,999, we stably moved O before D for outside-first routing. All policies used shared evidence. Central 95% schedule ranges describe assignment variation on this exact response pool. They are distinct from population uncertainty and do not add independent photographs. The routing effect must vanish at full coverage in each mode, which we verified. [Full quota grid](quotas.csv) · [Schedule histogram](seed-frequency.csv) · [Assignment-level contrasts](assignment-effects.csv)

![Figure 9. Allocation variability and physical quota sensitivity](09-assignments.png)

### Issue #86 · 10 · Matching prompt count versus money

| Policy | Astra calls at seed 42 | Additional cost | Including Luna | Expected extra cost |
|---|---:|---:|---:|---:|
| HM · Uniform + marked | 645 | $3.264032 | $5.235924 | $3.258693 |
| OM · Outside first + marked | 645 | $3.265432 | $5.237324 | $3.256536 |
| HP · Uniform + point | 215 | $1.182088 | $3.153980 | $1.179678 |
| OP · Outside first + point | 215 | $1.181152 | $3.153044 | $1.177914 |

The common incremental ceiling is $3.256536, the lower of the two expected marked-policy prices at the primary quota. Take the longest affordable prefix in frozen order. Do not skip a request based on cost. These offline costs are known after inference. A live service cannot necessarily predict each request price.

| Policy | Mean assigned | Mean extra cost | Mean errors | Mean new false |
|---|---:|---:|---:|---:|
| HM · Uniform + marked | 214.35 | $3.248967 | 474.59 | 3.708 |
| OM · Outside first + marked | 214.50 | $3.248949 | 451.85 | 4.521 |
| HP · Uniform + point | 518.00 | $2.842200 | 303.00 | 17.000 |
| OP · Outside first + point | 518.00 | $2.842200 | 303.00 | 17.000 |

At equal quotas, point-only saved about 64% of additional Astra costs. At equal spend it could cover all 518 cases for $2.8422, but introduced 17 false approvals. Route order has no effect at full coverage. All arms share the same underlying requests. Adding the standalone prices would double-count costs. [Common ceiling estimates](matched-price.csv)

**Equal coverage check.** Using the complete 518-case pool, marking recovered 300 correct targets and added nine false approvals, for 304 errors at $7.851176 in Astra usage. Point-only recovered 309 and added 17 false approvals, for 303 errors at $2.842200. Counting missed targets and added false approvals equally masks the safety difference.

![Figure 10. Matched-spend quality and coverage](10-economics.png)

### Issue #86 · 11 · Sources, visibility and wording

| Group | Photos | Prompts | D | O | HM | OM | HP | OP | Route pp | Point pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| area=large | 1929 | 5787 | 126 | 356 | 449 | 414 | 443 | 413 | −0.281 | −0.030 |
| area=small | 117 | 351 | 13 | 23 | 37 | 39 | 37 | 39 | +0.285 | 0.000 |
| cohort=edge | 761 | 2283 | 55 | 184 | 211 | 193 | 210 | 194 | −0.372 | 0.000 |
| cohort=interior | 1285 | 3855 | 84 | 195 | 275 | 260 | 270 | 258 | −0.175 | −0.045 |
| kind=absent | 309 | 309 | 11 | 46 | 17 | 17 | 18 | 18 | 0.000 | +0.162 |
| kind=ambiguous | 1342 | 1342 | 41 | 18 | 122 | 121 | 122 | 121 | −0.037 | 0.000 |
| kind=category | 395 | 785 | 9 | 55 | 77 | 68 | 77 | 68 | −0.573 | 0.000 |
| kind=contradiction | 395 | 395 | 15 | 27 | 33 | 33 | 33 | 34 | +0.063 | +0.063 |
| kind=horizontal | 1443 | 2805 | 54 | 212 | 197 | 174 | 190 | 171 | −0.374 | −0.089 |
| kind=narrative | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000 | 0.000 |
| kind=size | 93 | 93 | 1 | 0 | 4 | 5 | 4 | 5 | +0.538 | 0.000 |
| kind=vertical | 208 | 403 | 8 | 21 | 36 | 35 | 36 | 35 | −0.124 | 0.000 |
| mode=diff | 395 | 1185 | 24 | 82 | 110 | 101 | 110 | 102 | −0.359 | +0.021 |
| mode=extreme | 716 | 2148 | 86 | 176 | 181 | 166 | 176 | 163 | −0.326 | −0.093 |
| mode=pair | 935 | 2805 | 29 | 121 | 195 | 186 | 194 | 187 | −0.143 | 0.000 |
| occlusion=False | 1005 | 3015 | 63 | 173 | 246 | 230 | 243 | 228 | −0.257 | −0.041 |
| occlusion=True | 1041 | 3123 | 76 | 206 | 240 | 223 | 237 | 224 | −0.240 | −0.016 |
| part=test | 192 | 576 | 9 | 43 | 41 | 38 | 41 | 38 | −0.260 | 0.000 |
| part=train | 1793 | 5379 | 127 | 329 | 433 | 404 | 427 | 403 | −0.246 | −0.033 |
| part=validation | 61 | 183 | 3 | 7 | 12 | 11 | 12 | 11 | −0.273 | 0.000 |
| returning=False | 720 | 2160 | 56 | 109 | 155 | 147 | 153 | 147 | −0.162 | −0.023 |
| returning=True | 1326 | 3978 | 83 | 270 | 331 | 306 | 327 | 305 | −0.295 | −0.031 |
| source_type=manual | 1051 | 3153 | 81 | 224 | 263 | 239 | 259 | 237 | −0.365 | −0.048 |
| source_type=mixed | 909 | 2727 | 54 | 145 | 200 | 191 | 198 | 192 | −0.138 | −0.009 |
| source_type=verified | 86 | 258 | 4 | 10 | 23 | 23 | 23 | 23 | 0.000 | 0.000 |
| unknown=False | 1624 | 4872 | 108 | 301 | 402 | 378 | 397 | 378 | −0.221 | −0.026 |
| unknown=True | 422 | 1266 | 31 | 78 | 84 | 75 | 83 | 74 | −0.355 | −0.039 |

These are descriptive error counts and changes under the single seed-42 assignment. Rows in different groups overlap. The returning flag means that a different image by that contributor appeared only as an unused candidate. Unknown indicates missing source rotation. A small pair has a smaller candidate under 2% of the photo. Only six prompts used trace-aligned human wording. None reached Astra. Under seed 42, marked outside-first saved 35 errors on large targets but added two on small ones. Subgroup counts are descriptive. [All group counts](groups.csv)

![Figure 11. Source, language and eligibility differences](11-subsets.png)

### Issue #86 · 12 · Robustness, standardization and service gaps

| Delete one unit | Units | Largest group | Routing Δ pp range | Point Δ pp range |
|---|---:|---:|---:|---:|
| component | 51 | 1897 | −0.181 to −0.064 | 0.000 to +0.003 |
| photo | 2046 | 1 | −0.183 to −0.171 | −0.001 to +0.007 |
| wording | 1375 | 131 | −0.187 to −0.165 | −0.001 to +0.007 |

Wording deletion removes all photographs sharing each string. Connected deletion also removes transitively linked photographs. We recomputed the effects after each deletion. Repeated language and shared provider behavior can still limit independence.

| Standardize over | Shared-support prompts | Marked D | Marked O | Point D | Point O |
|---|---:|---:|---:|---:|---:|
| scene | 518 | 0.280 | 0.669 | 0.302 | 0.665 |
| support | 518 | 0.372 | 0.603 | 0.411 | 0.593 |
| support_layout | 518 | 0.380 | 0.602 | 0.417 | 0.594 |
| wording | 517 | 0.372 | 0.596 | 0.414 | 0.589 |

These values are net hits per eligible case, weighted to the same observed composition within categories present in both routing groups. They are descriptive and cannot substitute for the registered full-panel effects. Shared wording connected 1,897 photos. Omitting a connected group reduced the estimated routing gain to as little as 0.064 points. The direction persisted across deletions, with substantial uncertainty about transfer. [Standardized yields](standardization.csv) · [Deletion ranges](sensitivity.csv)

**Delivery audit.** 2 prompts on 2 photos had missing evidence. The additional complete-photo analysis includes 2,044 photos. No missing output was replaced. We announced these checks [before examining accuracy](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8217962546).

| Contrast | All photos | Complete photos | Complete-photo 95% interval | Fixed-rule sensitivity, pp |
|---|---:|---:|---:|---:|
| Outside first minus uniform | −0.179 | −0.179 | [−0.236, −0.126] | [−0.244, −0.114] |
| Point only minus marked | +0.003 | +0.003 | [−0.023, +0.030] | [−0.062, +0.068] |
| Interaction | +0.013 | +0.013 | [−0.006, +0.032] | [−0.118, +0.143] |

For each unavailable expression a new eligible case could add one assignment or exchange one case in a ranked prefix. We allow up to four errors of movement per affected expression for each main contrast and eight for the interaction, with other recorded replies held fixed. These ranges vary the unavailable expressions while holding the ranking rule and other replies fixed. Eligibility and quota could change. The ranges describe sensitivity of the point estimate, without sampling uncertainty. If the census is incomplete, the ranges are withheld.

Counting every affected photograph as potentially harmful, including unavailable Luna cases, yields protected upper limits of 1.126% for marked verification and 1.645% for point-only. These diagnostics cannot restore qualification. [Sensitivity evidence](robustness.json)

![Figure 12. Omission checks, common support and case mix](12-robustness.png)

### Issue #86 · 13 · Usage, missing receipts and reconciliation

| Stage | Attempts | Priced | Ties | Unavailable | Input tokens | Output tokens | Median ms | p95 ms | Confirmed USD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Luna first point | 6138 | 6137 | 0 | 1 | 3376645 | 613585 | 1038 | 2052 | $0.6444570 |
| Luna clean point | 6138 | 6137 | 0 | 1 | 3480977 | 623266 | 1132 | 2235 | $0.6597307 |
| Luna Verify | 12274 | 12274 | 93 | 0 | 6646322 | 0 | 331.0 | 503 | $0.6646322 |
| Astra clean point | 518 | 518 | 0 | 0 | 296235 | 11808 | 2088.0 | 2920 | $2.8422000 |
| Astra Verify | 1036 | 1036 | 0 | 0 | 556282 | 13968 | 1842.5 | 2666 | $5.0089760 |

| Role | Stage | Error category | HTTP if retained | Attempts |
|---|---:|---:|---:|---:|
| luna | locate | transport | 503 | 1 |
| luna | locate | schema | Unavailable | 1 |

The ledger recorded **26,104 unique dispatches**, starting at 10:23:33 UTC and ending at 11:22:17 UTC. Peak exposure, including simultaneous reservations, reached $10.5173559. Final conservative exposure was $9.8230679 against $20.00. The unused study ceiling was $10.1769321. This does not measure an account balance. One Luna location request returned HTTP 503. A second response failed schema validation. Two dependent checks were skipped. All 518 Astra bundles were complete. No paid request was retried.

The table prices valid and tied responses. Invalid responses reported $0.0002207 in token usage. We retained a $0.0015360 maximum for them and $0.0015360 for transport losses. Reported charges for invalid responses are included in that maximum. They are never added again to the conservative exposure.

Model identifiers were `gpt-6-luna`, `gpt-6.3-astra`. [Standard pricing](https://developers.openai.com/api/docs/pricing) separates cached reads and writes. [Luna Decisions](https://openai.com/index/decisions-api/) used input-only pricing for marked checks. Other calls used synchronous Responses, low reasoning, storage disabled and a nonbillable input-token preflight. We never retried a paid or uncertain assignment. No separate Describe call was made. [Stage expense ledger](api-stage-costs.csv)

![Figure 13. Delivery and API accounting](13-receipts.png)

### Issue #86 · 14 · Research decision and next steps

| Registered requirement | Observed | Condition | Decision |
|---|---:|---:|---:|
| Routing effect | −0.108 pp | upper < −0.20 pp | Unmet |
| Point-only effect | +0.039 pp | upper < −0.20 pp | Unmet |
| Worst seed-42 upper bound | 0.777% | all four < 0.50% | Unmet |
| Worst any-route upper bound | 1.518% | both < 0.50% | Unmet |
| Losses of correct B targets | 0 | 0 | Met |
| Complete delivery and coverage | Incomplete | required | Unmet |

**The registered qualification did not pass.** Audit unsupported prompts and the six errors inherited from the two-point rule using existing receipts. Freeze a rule for abstaining before any new validation. Require independent safety evidence before changing the workflow.

**Next decisions for Issue #86**

1. **Inspect the existing mistakes offline.** Separate ambiguous, absent and contradicted requests. Trace the six errors inherited from the two-point rule separately from the nine marked and 17 point-only additions. The marked additions form a subset of the 17. Use labels for this audit only.
2. **Design a prospective abstention rule.** Use only evidence available at inference, such as disagreement between independent locations, an uncertain marked decision or a missing reply. Compare against retaining B untouched. Randomize whether a verifier sees the prior location to isolate the influence of that cue.
3. **Plan a fresh confirmation.** Hold out contributors and wording families, increase small-target and independently written prompts, and power the study for new false approvals at the photograph level. Specify how to handle unavailable replies before dispatch. Keep the original margins for the current study.
4. **Return to Issue #73 for a decision.** No new spend, access to protected panels, reviewer substitution or training follows from this result. The proposed diagnostic uses the existing public-study records.

The [research tracker, Issue #73](https://github.com/engichang1467/softwhere/issues/73), governs further decisions. [Issue #80](https://github.com/engichang1467/softwhere/issues/80) must validate both frozen visual pathways before the independent [Issue #76](https://github.com/engichang1467/softwhere/issues/76) pilot. [Issue #77 training](https://github.com/engichang1467/softwhere/issues/77) and [Issue #74 historical replay](https://github.com/engichang1467/softwhere/issues/74) remain paused. Private RefCLEF photos, reviewer links, ballots and reserved evaluation panels were not used. No defaults changed.

![Figure 14. Acceptance criteria and research decisions](14-decision.png)

### Issue #86 · 15 · Reanalysis and audit

Sagan reviewed inference, Hegel checked routing and preservation, Descartes audited cost and failure handling, Carson reviewed source and wording limits, and Planck assessed the decision criteria. All five are AI agents and participated in visual eligibility screening. Their work does not supply independent human ratings.

We validated 42,966 proposed request templates with networking disabled. The full-size synthetic fixture tested a missing reply, the four factorial cells, both Luna controls and independent reconstruction. The final request trace was separately matched to the registered identities, prices, assignments and code before publication. No synthetic output appears in this release.

Run these commands in a complete copy of the released directory using Python 3.11 or newer and NumPy. The public scripts use no API keys and perform no inference.

```bash
python3 verify.py
python3 factorial.py
```

[Analysis module](factorial.py) · [Public verifier](verify.py) · [Decision table](decision.csv) · [Independent check](verification.json) · [Bootstrap vectors](photo-weights.csv) · [Protocol](preregistration.md) · [Allocation](allocation.md) · [Delivery note](delivery-note.md). The public photo-count histogram omits all identifying information. It can reproduce the paired primary uncertainty. Individual API requests, operational ledger hashes, exact prompt assignments and image-level cost replays require restricted records.

[Open Images](https://storage.googleapis.com/openimages/web/factsfigures_v7.html) annotations by Google LLC and [Localized Narratives](https://google.github.io/localized-narratives/) by Pont-Tuset et al. are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original image records list [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) subject to the source disclaimer. The workflow capped the long side at 640 pixels, removed metadata and drew one magenta frame per marked offer. No photographs, exact expressions or individual answers are distributed.
