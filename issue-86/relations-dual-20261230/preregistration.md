<!-- softwhere-contradiction-dual-protocol-v1-20261230 -->
## Issue #86 · Preregistration for the 13 surviving spatial contradictions and 31 competing-box acceptances

**Incremental API cost is $0.00.** This is a retrospective mechanism audit on the same 26,104 recorded attempts. No provider calls, retries, image inspection, new annotations, model fitting, default changes, private reviewer access, historical replay or training. Use the existing host, a read-only ledger and network-disabled analysis. Publish de-identified counts, figures, a report and aggregate checks here.

### Issue #86 · Freeze what is already known

The [semantic audit](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8220763976), [prior veto audit](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8220311759) and [parent 2×2 study](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8219546038) exposed the following counts. We reviewed their design and the frozen prompt generator before specifying this analysis. Neither subgroup is an independent validation set.

- There are 2,046 photographs, 6,138 prompts, 12,276 box decisions and 3,801 strict Luna approvals (A). A requires a clean second point in a candidate and explicit marked acceptance of it. The original full marked workflow M had 304 errors. A alone had 631.
- There are 395 constructed spatial contradictions. Thirty reached A. Fourteen of those appear among the 65 approvals following a completed first response of multiple, unidentifiable or invalid. Prior JOINT retained 13 of the 14. It required an unidentifiable first result and explicit mismatch on the rival. Call these 13 **C13**.
- Of the same 65 approvals on 64 photographs, **D31** contains the 31 where both candidates separately received an explicit marked acceptance. Thirty were wrong and one correct. One of those 30 was the other non-unique contradiction. The two marked requests share a prior but do not constitute one forced choice. Their scores need not sum to one.
- C13 and D31 cannot overlap on a prompt because their rival verdicts are mutually exclusive. Verify the prompt and photograph intersections separately. A selected case contributes at most one final box. Do not count both positive marks as two approved outputs.
- The group definitions already constrain the outcomes. The primary questions below are descriptive. The new measurements concern geometry, same-photo control behavior, continuous scores and transfer of fixed abstention rules. We will not present the known error counts as discoveries.

### Issue #86 · A. Which object did the clean point follow?

Independently reconstruct the named subject and landmark for every contradiction using the frozen candidate permutation, the generation rule and supported descriptions. Match physical rectangles across each photograph’s three prompts even when their left-to-right list order differs. Verify that the wording describes the reverse of the actual relation on the separated axis. Flag any discrepancy and leave the pair unresolved if its identity is uncertain. Use half-open native rectangles. A positive x direction is right, a positive y direction is down.

1. **Primary spatial readout.** Count whether the clean second point and final A choice followed the named subject or the landmark on C13. Describe the other 17 strict contradictions separately, splitting the one other non-unique case from the 16 unique-first cases. Include the 365 without A approval. For all 395, distinguish subject, landmark, neither, no unique point and missing. Report the first and second locations, both marked verdicts, and the full path through A, eligibility and prior JOINT. JOINT was only in scope on the original 65.
2. Report direction, axis, native separation and signed displacement of the clean point from the landmark center along the requested axis, divided by image width or height. Positive follows the requested direction, zero is a center tie. Measure separately whether the point lies beyond the landmark’s facing edge. Do not interpret overlap with the landmark itself as satisfying the relation. Use medians, interquartile ranges and counts. Use the first and second physical box order as a consistency check.
3. **Same-photo controls.** Pair each contradiction with the two supported prompts on its photo. Score the clean point and A hit for the corresponding supported subject and landmark. Compare whether Luna selected the same physical box on the supported prompt for the box chosen under contradiction. Identify category-only versus narrative substitutions. Include both the surviving subset and the full 395-photo denominator. Describe size, relative centrality, truncation, occlusion, annotation provenance, wording repetition and source split. Larger means strictly greater pixel area. Nearer center means smaller squared distance from box center to raster center. Show ties.
4. The false prompts were generated from known geometry. No positive counterpart with the same relational syntax was guaranteed. A negative signed displacement for a point inside the named subject can be forced by construction. This is a diagnostic of what was selected. It cannot establish language neglect or scene truth beyond the annotated pair. Do not use the source labels, syntax or generated direction as a policy.

### Issue #86 · B. Can both competing approvals look decisive?

**Primary dual readout.** Tabulate dual marked acceptance across all prompts with scorable paired marks, the 3,801 A decisions, the 65 non-unique A approvals and the remaining 3,736 A approvals. Within those strata compare dual and non-dual groups with support, false approvals, wrong alternatives and gross denominators. Keep ties, missing replies and no A decision distinct. Contrast D31 against the other 34, and separately the unique-first stratum. Report raw rates and counts without treating the strata as exchangeable.

- On D31, compare the selected and rival acceptance probabilities, the selected-minus-rival gap, each winning margin over its runner-up and the recorded confidence fields. Report medians, quartiles and direction counts for paired gaps, including strict equality. Describe both probabilities above 0.50 and both at least 0.80. Use the same summaries for dual approvals outside the 65, and compare C13 with other accepted contradictions where defined. Each score comes from a separate single-box request. Pairwise calibration is unknown.
- Report how often the clean point selected a larger, more central or first-listed candidate. Compare its two same-photo supported controls. Check first-response reason, rival verdict, reference family, source, layout, visibility and template effects. Do not infer causal order from a box index or infer reviewer intent from a score.
- The non-unique cohort had no Astra rechecks. Use only the recorded Luna evidence for the two marked decisions. Do not reconstruct missing vectors. The selected marked verdict must be a unique maximum. Count discarded probability ties separately. The confidence field and peak probability are separate fields.

### Issue #86 · C. Offline policy stress test

These are fixed secondary diagnostics. Every rule removes approvals only. No rerouting, switching, new acceptance, replacement or downstream model work. Freeze the original eight workflows (A, B, M, P, HM, OM, HP, OP). Apply a veto only where the original action was A. Preserve the six extra B mistakes, routing lists and all other actions. Report the A and M totals and supply all workflow counts. Lock observable masks before joining labels or computing spatial diagnoses.

| Rule | Withdraw an existing A approval when |
|---|---|
| KEEP | Never |
| ALL65 | It is one of the 65 non-unique approvals |
| JOINT | The preceding semantic rule would withhold it, within the 65 only |
| RIVAL | Rival verdict is anything except explicit mismatch, within the 65 only |
| DUAL65 | Both boxes were accepted, within the 65 only |
| DUAL | Both boxes were accepted, anywhere in A |
| WEAK | Selected acceptance probability is at most 0.50 within the 65 |
| UNION | DUAL or WEAK |

No references, template, geometry-derived target, source, group label, later replies or case identity can enter the new vetoes. Non-unique status is the observed response category and membership in A. Required positive verdicts must be present. The probability cutoff is a fixed absolute majority diagnostic. No score search. Count overlaps without double charging any withdrawal.

Let F and L be false approvals prevented and valid targets lost versus KEEP. Report gross transitions, coverage, veto precision F/(F+L), retained precision, losses within and outside the 65, and error change L − F. A wrong alternative withdrawn on a supported request still leaves a miss. Against ALL65, total error change is 45 + L − F. Use 12,276 as the percentage-point denominator. Undefined ratios remain blank. Compare costs of 1, 2, 5 and 10 per false approval, charging one per miss.

Compare every policy on paired whole photographs against KEEP and ALL65. Preserve all six offers in a photograph, including gross harm on photographs with simultaneous corrections. Use 20,000 shared draws of sorted joint count vectors within source split × boundary strata, NumPy PCG64 seed 42 and linear 2.5th and 97.5th percentiles. Describe two-sided exact sign tests on non-tied photos separately. For each policy report the one-sided 97.5% exact binomial upper limit on photos losing any valid target versus KEEP out of 2,046. Show the effect of dropping both incomplete photos together, and of dropping one repeated wording or connected wording component at a time on DUAL65, DUAL and UNION. For both target groups report omission sensitivity by available relation direction or reference family. Keep empty strata visible. Intervals are descriptive and do not correct for selecting the original subgroups.

A useful follow-up signal would need negative upper endpoints against both controls, zero valid withdrawals and a gross loss upper bound below 0.50%. No result authorizes promotion. Predetermined negative controls include candidate-order reversal, invariance of actions to permuted labels, strict and full workflow reproduction, withdrawal accounting and no effect of later-stage evidence. Verify the source hashes, response ledger, reservations, paired scoring keys and scope before release.

All five AI agents participate. Sagan reviews inference, Hegel spatial diagnostics, Descartes receipt integrity, Carson transfer and Planck the decision. [Issue #73](https://github.com/engichang1467/softwhere/issues/73) retains control of any private data decision. [Issue #80](https://github.com/engichang1467/softwhere/issues/80) and [Issue #76](https://github.com/engichang1467/softwhere/issues/76) remain gated.
