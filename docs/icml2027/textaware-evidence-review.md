# TextAware evidence review for the ICML 2027 authors

Working copy, 1 January 2027. Keep this ledger outside any anonymous upload.
[Issue #73](https://github.com/engichang1467/softwhere/issues/73) records the
scientific decisions. The separate [draft passages](textaware-disclosure.md)
are for human verification before reuse.

**Current decision.** Hold the method claim. The work establishes engineering
controls and a data shortfall. It does not establish that reading the question
improves the acquisition of useful high-resolution evidence. The project
requires a reproducible improvement in accuracy and measured inference speed.

## Which evidence can support which claim?

| Observation | Permitted interpretation | Missing evidence |
|---|---|---|
| [Grid and matched suppression](https://github.com/engichang1467/softwhere/pull/25#issuecomment-7667373543) | Spacing is an important control in this setting | A learned-selector advantage under matched compute |
| [Historical replay disposition](https://github.com/engichang1467/softwhere/issues/74#issuecomment-8258755853) | The 396 saved receipts document an incomplete 5,072-receipt design | Complete registered coverage. Do not restart, impute, pool or treat the partial run as confirmation |
| [Machine screen](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8226889234) and [counts](https://github.com/engichang1467/softwhere/blob/941e21fd67e9ad9329a0bcba71913781757780ac/issue-86/refclef-machine-20261230/counts.json) | Model-conditioned retention and model disagreement | Human validity, population accuracy or independent ground truth |
| [Retirements](https://github.com/engichang1467/softwhere/pull/124#issuecomment-8261055936) | 1,393 remaining machine-screened photos against 3,456 places | 2,063 more photos even before independent eligibility and pairing |
| [4B decoder](https://github.com/engichang1467/softwhere/pull/122#issuecomment-8261057423) and [proposed controls](https://github.com/engichang1467/softwhere/issues/130) | Original prompts produced 0/12 valid boxes and explicit formatting produced 5/12. Both wording and length changed | Original fitted 4B adapter or a separately authorized replication with visual evidence |
| [Reader record audit](https://github.com/engichang1467/softwhere/pull/123#issuecomment-8261058871) | Checks can reject corrupted or inconsistent records | Both real 4B readers, verified recovery, scalar repeatability and unchanged image-only patch choices |
| [Synthetic confirmation](https://github.com/engichang1467/softwhere/pull/121#issuecomment-8259438533) | The analysis can reject an apparent advantage caused by damaging swapped outputs | Trained selectors, paired inference and independent confirmation |
| [Independent data supply](https://github.com/engichang1467/softwhere/issues/129) | The training annotation index supports counting candidate geometries | New data terms, semantic checks, masks and independent duplicate-safe blocks |

Preserve the distinction between the exploratory [100-photo automation study](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8182419180)
and the subsequent complete machine screen. The former changed protocol after
initial inference. Its 1,200 Codex judgments and zero human responses cannot be
presented as an independent reference. Archived API cost estimates belong in
the operational ledger. A receipt or confidence score cannot certify a label.

## Release sequence for the research team

1. **Reader and data prerequisites in parallel.** Keep Qwen3-4B-Instruct-2507
   fixed. Review [Issue #131](https://github.com/engichang1467/softwhere/issues/131)
   and pin a new preparation decision separately. Keep the two-update smoke,
   prior Qwen3-1.7B and alternative architectures out of both primary gates.
   Verify 154/518 inputs, K72 and the image-only B42/B43 readers at update 128.
   Verify both checkpoint digests, trainable tensors, scalar decoding and
   reproducibility. Independently freeze disjoint role rosters, masks and
   donor identities. Keep retired photos, tuning and confirmation separate.
2. **[Issue #80](https://github.com/engichang1467/softwhere/issues/80#issuecomment-8151592182).**
   Under identical reader, recipient prefix, ordering, site geometry and question,
   require a positive accuracy lower bound for own versus donor pixels on 1,600
   reciprocal blocks, and targeted versus random additions on 3,200 whole photos.
   Both readers must pass both tests. Geometry alone cannot establish either.
3. **[Issue #76](../textaware-menu-checks.md).** Use 256 distinct photos in 128
   reciprocal blocks. Per reader require the separate oracle to beat default
   and random by more than 1 percentage point and the best shared layout by
   more than zero. Require positive image-margin lift and targeted-addition gain.
   Resample 128 blocks for image-margin lift and 256 whole photos for each
   other effect. A valid box with IoU ≥ 0.5 is a hit. Invalid outputs score zero.
   All ten bounds must clear. For both issues keep 20,000 paired bootstrap
   draws, seed 42, prespecified units, one-sided 95% lower bounds, strict
   inequalities and invalid strings in the denominator.
4. **[Issue #77](https://github.com/engichang1467/softwhere/issues/77) and
   [Issue #79](https://github.com/engichang1467/softwhere/issues/79).** Only after
   both passes consider a separately approved selector pilot. Freeze the menu,
   scoring rule, source and direction of every contrast before opening confirmation.
   Require a signed plan, adequate independent data and at least 80% joint
   power under the prespecified alternative or stop at exploration. Follow
   [the confirmation decision](https://github.com/engichang1467/softwhere/issues/79#issuecomment-8151599196)
   with B42 primary, B43 reported separately, six selection contrasts and
   two additional four-patch contrasts for the stronger fine-detail claim.
   Report power separately for six and eight components. Preserve the separate
   eight-comparison Holm family and confirmation-specific resampling.
   Hold the answer question fixed when swapping patch selections. Report accuracy
   in each arm and gains against matched controls. A loss confined to the swapped
   arm cannot establish useful acquisition. Do not count seed repeats as new photos.
5. **Transfer and efficiency.** Preserve grid, matched LookWhere suppression,
   question-blind and donor controls. Compare matched physical K first, then a
   separately declared smaller K. Retain the strongest valid comparator for each
   claim. Use identical hardware, precision, output constraints, decoding length
   accounting and hardware synchronization. Time the whole image-to-box path
   including preview, selector, patch transfer, projection, connector and generation.
   Record compilation, warm batch-one latency, tails, valid output rate and total
   throughput separately. Report profiler overhead outside the timed trials.
   Measure matched accuracy on the same held-out photos. No present result supports
   a faster end-to-end method.

## Author actions

The [conference dates](https://icml.cc/Conferences/2027/Dates) list January 8
for opening, January 14 AoE for the abstract and January 22 AoE for the paper.
Use January 12 as an internal evidence decision. Do not write an anticipated
result into the abstract. Check authorship, OpenReview readiness, reciprocal
review requirements, subject area and the [submission fee or waiver](https://icml.cc/Conferences/2027/CallForPapers)
with the human authors. The supplement shares the paper deadline.

- [ ] Check the [author instructions](https://icml.cc/Conferences/2027/AuthorInstructions)
  and the [generative AI policy](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors)
  at submission time. Place the unnumbered disclosure before references.
  Describe any algorithmic use of models in the main methods as well.
- [ ] Reconcile provider revisions, prompt hashes, decoding options, refusal and
  replacement counts, routing, automation and any work omitted from the draft.
  Cite the original datasets and baselines. Record independent human verification
  of claims only after it happens.
- [ ] Build a clean anonymous supplement from allowlisted source files and
  aggregate fixtures. Remove repository and account URLs, names, commit metadata,
  local paths, API and storage identifiers, private prompts with real examples,
  private model artifacts, image files and author metadata. Supply neutral prompt
  templates, model revisions and reproduction scripts where permitted.
- [ ] Re-run synthetic controls in a clean environment. Have another author check
  results against the frozen ledgers, inspect figures and metadata, confirm
  permissions and check citations. Preserve adverse outcomes. No automated
  submission, OpenReview changes or claims of signed approval.
