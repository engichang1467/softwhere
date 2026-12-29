# Issue #86 · Automated three-stage review and model bias

**SoftWhere TextAware | 29 December 2026**  
[Combined 13-page PDF](softwhere-automated-calibration.pdf) · [Provider results](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8183354538) · [Original registration](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8181941584) · [AI-only amendment](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8182419180)

**A simple rule explained much of the improvement in verification.** Luna's raw Verify decisions produced 31 proxy errors on 200 prompts. Withholding acceptance whenever Luna had declined to place a unique point reduced that to 14 without losing any of the 135 assigned references it had retained. This change required no additional inference. Applying the same rule after targeted substitution produced 10 errors. Its incremental effect was −2.0 percentage points, with a paired 95% interval of [−4.5, 0.0]. The extra benefit of routing remains uncertain against this stronger baseline.

**Keep localization, verification and wording separate.** Both the original Luna and targeted workflows placed 157 of 160 intended positive points inside the provisional boxes. Requiring the targeted workflow and both Codex judgments to each place a unique point and accept the box retained 136/140 intended boxes and accepted 0/60 constructed probes. Adding a requirement for identical Describe classes discarded another 17 intended boxes. One of the retained provider clicks lay outside the assigned box under every rule. Zero observed probe acceptances therefore cannot establish perfect grounding.

[AI summary](ai-aggregate.json) · [Policy counts](policy-counts.csv) · [Paired differences](paired-effects.csv) · [Transition counts](workflow-transitions.csv) · [Aggregate checks](reconcile_aggregates.py) · [Checksums](SHA256SUMS.txt) · [Provider data](https://raw.githubusercontent.com/engichang1467/softwhere/6c18e3593d2b1b1304ef25c5900f72464baa7307/issue-86/calibration-100-20261229/aggregate.json)

## Issue #86 · How the pipeline works

Two hundred expressions describe 100 external CC0 photographs. An AI agent prepared the wording and provisional boxes in advance. The photos were divided equally between ordinary and challenging scenes. The prompts included 160 intended positives, 20 deliberately ambiguous references and 20 deliberately absent targets. Twenty positive expressions displayed a companion object's box during Verify. We counted the other 140 positives as intended assigned references under the provisional scoring rule.

1. **Describe** classifies the wording of one expression using text alone. The categories are neither cue, fine detail, spatial information and both. A size word alone does not count as a fine cue.
2. **Locate** shows the clean photo. A reviewer can mark one original-pixel point or choose multiple plausible objects, unidentifiable or invalid. A unique click inside the intended half-open rectangle counts as a positive hit. An abstention on a positive is a miss. Any unique click on an absent or ambiguous prompt counts as false uniqueness.
3. **Verify** shows a marked box and that reviewer's own frozen Locate answer. The choices are accept, multiple, unidentifiable, mismatch and invalid. The original click or abstention is immutable. A response can therefore accept the offered box even after declining to identify a unique referent.
4. **Combine and audit.** Preserve disagreements and shared errors. A separate analysis measures what changes if a decision rule withholds a tentative acceptance. An acceptance is an analytical outcome. Every scientific release flag stays false.

The registered provider pass used Luna Decisions for Describe and Verify, Luna Responses for Locate and Astra Responses for all routed rechecks. Each of the 97 flagged prompts received a blind second model opinion. The screen triggered on nonunique Locate, Describe confidence below 0.80, a probability gap below 0.25 or two unique companion clicks at most 3% of the image diagonal apart. Both providers finished 594 blind decisions before 297 Verify calls. The combined PDF includes the original four figures. The first report contains the [four original figures, stage costs, routing counts and exact denominators](https://github.com/engichang1467/softwhere/tree/6c18e3593d2b1b1304ef25c5900f72464baa7307/issue-86/calibration-100-20261229).

Following the provider pass, an amendment specified an AI-only reviewer audit. This phase is exploratory. Three existing Codex contexts covered 66, 67 and 67 whole photos, assigning two contexts to each image and therefore to each expression. The two expressions of a photo appeared in different passes through a context’s queue. Its input at each stage excluded the provider responses, reference labels, route flags and other contexts' answers. The contexts performed visual judgments on the images. Two other agents implemented and independently checked the statistics and policy rules.

All 400 wording judgments were frozen before the clean images. All 400 Locate decisions were locked before the first marked image, followed by 400 Verify decisions. Independent digests cover the three AI-only records. The coordinator checked all 800 image packets against the frozen clean and marked images and checked each Verify prior against the corresponding Locate record. No agent submitted a private review form. No human response contributed to a label or score.

```mermaid
flowchart TD
  A["Issue #86 / CC0"] --> B["100 photos"]
  B --> C["Luna D + L"]
  C --> D["97 routed"]
  D --> E["Astra D + L"]
  C --> F["Blind lock"]
  E --> F
  F --> G["Provider Verify"]
  B --> H["Two AI opinions"]
  H --> I["400 Describe"]
  I --> J["400 Locate"]
  J --> K["Blind lock"]
  K --> L["400 Verify"]
  G --> M["Offline pairing"]
  L --> M
  M --> N["Bias measures"]
  M --> O["Six policies"]
  N --> P["Issue #86 report"]
  O --> P
```

The provider branch was sealed first. The Codex branch was added later and used its own lock. D and L stand for Describe and Locate.

## Issue #86 · Agreement and disagreement

| Decision | Two Codex contexts | Codex pair and targeted workflow | Codex vs Luna | Codex vs Astra on rechecked prompts |
|---|---:|---:|---:|---:|
| Describe | 192/200 (96.0%) | 176/200 (88.0%) | 77.8% | 93.3% |
| Locate | 200/200 (100.0%) | 192/200 (96.0%) | 95.0% | 99.0% |
| Verify | 186/200 (93.0%) | 171/200 (85.5%) | 78.0% | 86.6% |

For Locate, every unique point is the same category. Among 158 expressions where both contexts gave a unique point, 2 had identical coordinates. The median distance was 0.63% of the photo diagonal and the 95th percentile was 3.64%. A nonzero distance may represent two clicks on the same object.

**Shared blind spots.** The two agent contexts agreed on all 200 Locate categories. Only 2 of 158 pairs of unique clicks identified exactly the same pixel. They shared two positive misses with Luna. High agreement may reflect correlated judgments or a limitation of the provisional reference.

The provider columns average the two comparisons per prompt. The Luna column covers 200 prompts. The Astra column covers the selected 97 prompts. These percentages cannot rank providers across the entire population.

![Figure 5. Agreement by stage, point displacement and disagreement across the routed and unrouted sets.](calibration_100_05_agreement.png)

### Issue #86 · What the reviewers chose

| Source | Decisions per stage | Describe · neither / fine / spatial / both | Locate · point / multiple / unidentified / invalid | Verify · accept / multiple / unidentified / mismatch / invalid |
|---|---:|---|---|---|
| Luna | 200 | 3 / 18 / 64 / 115 | 168 / 17 / 15 / 0 | 161 / 0 / 0 / 39 / 0 |
| Targeted | 200 | 1 / 23 / 45 / 131 | 166 / 17 / 17 / 0 | 143 / 16 / 3 / 38 / 0 |
| Astra on routed | 97 | 0 / 7 / 17 / 73 | 63 / 17 / 17 / 0 | 55 / 16 / 3 / 23 / 0 |
| Codex judgments | 400 | 2 / 53 / 63 / 282 | 316 / 42 / 42 / 0 | 278 / 42 / 28 / 52 / 0 |

The targeted workflow is a counterfactual substitution computed from the existing receipts. It uses Astra on the 97 rechecked expressions and Luna elsewhere. Codex counts here are 400 individual judgments per stage. In all paired estimates the unit remains the photograph.

## Issue #86 · Errors shared by automated reviewers

| Provisional error | Both Codex contexts | 95% interval (%) | Luna alone | Both Codex contexts and Luna | Affected photos, both Codex |
|---|---:|---:|---:|---:|---:|
| Missed positive | 2/160 (1.3%) | [0.00, +3.14] | 3/160 | 2/160 | 2/100 |
| Unique on ambiguous | 0/20 (0.0%) | [0.00, 0.00] | 3/20 | 0/20 | 0/20 |
| Unique on absent | 0/20 (0.0%) | [0.00, 0.00] | 6/20 | 0/20 | 0/20 |
| Accepted a swapped box | 0/20 (0.0%) | [0.00, 0.00] | 5/20 | 0/20 | 0/20 |
| Rejected an assigned box | 1/140 (0.7%) | [0.00, +2.19] | 5/140 | 1/140 | 1/100 |

The table uses the same eligible prompts in each row. Two misses can differ in their coordinates or abstention type. A stricter check below requires all three workflows to give the same category.

- With targeted substitution, 51/200 prompts had at least one categorical disagreement across the two Codex contexts and the targeted workflow.
- At least one same-category Locate or Verify error occurred on 1 prompts, including 0 prompts with unanimous categories at all three stages.
- The union of disagreements and shared proxy errors includes 51 distinct prompts across 43 photos. We kept the private flag register separate from the source judgments. No individual photo, phrase, label, link or credential appears in this report.

![Figure 6. Errors shared by two Codex contexts and by those contexts with Luna.](calibration_100_06_shared.png)

## Issue #86 · Does showing a box change the answer?

| Workflow | Judgments | Accept after abstention | Accept ambiguous | Accept absent | Accept swapped | Accept assigned |
|---|---:|---:|---:|---:|---:|---:|
| Luna | 200 | 17/32 (53.1%) | 19/20 (95.0%) | 2/20 (10.0%) | 5/20 (25.0%) | 135/140 (96.4%) |
| Targeted | 200 | 1/34 (2.9%) | 4/20 (20.0%) | 1/20 (5.0%) | 2/20 (10.0%) | 136/140 (97.1%) |
| Luna on routed subset | 97 | 17/32 (53.1%) | 17/18 (94.4%) | 1/16 (6.3%) | 3/8 (37.5%) | 52/55 (94.5%) |
| Astra on routed subset | 97 | 1/34 (2.9%) | 2/18 (11.1%) | 0/16 (0.0%) | 0/8 (0.0%) | 53/55 (96.4%) |
| Codex judgments | 400 | 0/84 (0.0%) | 0/40 (0.0%) | 0/40 (0.0%) | 0/40 (0.0%) | 278/280 (99.3%) |
| Codex on routed subset | 194 | 0/70 (0.0%) | 0/36 (0.0%) | 0/32 (0.0%) | 0/16 (0.0%) | 108/110 (98.2%) |

**Same-prompt check.** Luna declined a unique point on 32 prompts across 31 photos. All were routed. On those same prompts, Luna accepted 17/32 proposed boxes, Astra accepted 1/32, and the Codex contexts accepted 0/64 individual judgments. The matched comparison conditions on Luna's earlier decision. It differs from measuring each reviewer's own abstentions.

Among the routed prompts, Luna used only accept or mismatch in Verify. Astra declined 20 Luna acceptances and accepted two that Luna had rejected. Fifteen of the 20 changes from accept went to multiple. In Describe, 22 spatial-only classifications from Luna became both spatial and fine detail in Astra's output. Five moved the other way. The category shift could reflect how the interfaces or prompts elicit wording cues, and there is no independent wording gold standard.

Acceptance after abstention is compatible with sensitivity to a proposed reference. A displayed box can also supply information that resolves a vague expression. We did not randomize the presence of the overlay or prior response. Model and interface differences, earlier decisions, the sampling rule and the prompt itself may all contribute.

![Figure 7. Within-workflow changes, matched checks on Luna's abstentions and invalid probes.](calibration_100_07_switches.png)

## Issue #86 · Six decision policies

The decision rules use judgments only. Reference categories enter the scoring step. Synthetic label permutations leave the decisions unchanged.

| Rule | Accept | Withhold | Assigned kept | Wrong box accepted | Ambiguous accepted | Absent accepted | All probe accepts | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Luna | 161 | 39 | 135/140 | 5/20 | 19/20 | 2/20 | 26/60 | 31/200 |
| Targeted | 143 | 57 | 136/140 | 2/20 | 4/20 | 1/20 | 7/60 | 11/200 |
| Luna + veto | 144 | 56 | 135/140 | 5/20 | 3/20 | 1/20 | 9/60 | 14/200 |
| Targeted + veto | 142 | 58 | 136/140 | 2/20 | 3/20 | 1/20 | 6/60 | 10/200 |
| Three points + accepts | 136 | 64 | 136/140 | 0/20 | 0/20 | 0/20 | 0/60 | 4/200 |
| Three + same Describe class | 119 | 81 | 119/140 | 0/20 | 0/20 | 0/20 | 0/60 | 21/200 |

- **Luna and Targeted** use the corresponding raw Verify acceptance.
- **Veto** requires a unique point from the very same path before it may accept. It uses no reference geometry. A unique point can still be in the wrong place.
- **Three points + accepts** requires the targeted workflow and both Codex contexts to independently supply a point and accept the reference.
- **Three + same Describe class** additionally requires an identical wording category. That tests whether a wording disagreement is useful as a filter.

For these policy comparisons, an error means rejecting an assigned reference or accepting a wrong, ambiguous or absent probe. The analysis gives each prompt equal weight. A withheld assigned reference counts against the rule. The metric depends on the constructed 140-to-60 class balance. It is not a deployment prevalence estimate.

Luna's veto removed 17 of the 26 accepted probes. Sixteen were ambiguity probes and one was an absence probe. It did not remove any of the five accepted swapped boxes. A missing point can veto an inconsistent acceptance, while a confident point on the wrong object can still pass. The targeted veto removed one of seven probe acceptances.

The three-way rule prevented the six remaining probe acceptances without losing another assigned reference on this set. That is a 3.0 percentage-point reduction in overall Verify errors relative to targeted + veto, with an exploratory 95% interval of [−5.5, −1.0]. Requiring the same wording category increased overall Verify errors by 8.5 percentage points [5.0, 12.5]. The filters were analyzed after the original provider run. Choosing the best on this development panel and quoting that performance as a new-benchmark result would be optimistic.

Even with 60 independent, identically distributed trials, zero observed failures would allow a one-sided 95% upper failure probability of about 4.9%, calculated as 1 − 0.05^(1/60). The deliberately mixed probe types and shared model assumptions limit that illustration. It is not a deployment bound.

![Figure 8. Valid references kept, invalid probes accepted and uncertainty for rule changes.](calibration_100_08_policies.png)

### Issue #86 · Composition of the accepted set

| Rule | Probes among accepts | Assigned accepted with off-box primary click | Assigned accepted without primary point | Distinct photos with a Verify error |
|---|---:|---:|---:|---:|
| Luna | 26/161 (16.1%) | 1 | 0 | 30/100 |
| Targeted | 7/143 (4.9%) | 1 | 0 | 11/100 |
| Luna + veto | 9/144 (6.3%) | 1 | 0 | 14/100 |
| Targeted + veto | 6/142 (4.2%) | 1 | 0 | 10/100 |
| Three points + accepts | 0/136 (0.0%) | 1 | 0 | 4/100 |
| Three + same Describe class | 0/119 (0.0%) | 1 | 0 | 19/100 |

The fraction of accepted prompts that are probes uses the accepted set as its denominator. The earlier probe acceptance rate divides by all 60 probes. The primary click comes from Luna or the substituted provider. A missing point is counted separately from a click outside an assigned box.

### Issue #86 · Paired changes in percentage points

| Change | Valid retained (higher is better) | Invalid accepted (lower is better) | All Verify errors (lower is better) |
|---|---:|---:|---:|
| Luna + veto minus Luna | 0.00 [0.00, 0.00] | −28.33 [−40.00, −17.24] | −8.50 [−12.00, −5.50] |
| Targeted + veto minus Luna + veto | +0.71 [−1.45, +2.96] | −5.00 [−11.29, 0.00] | −2.00 [−4.50, 0.00] |
| Targeted + veto minus Targeted | 0.00 [0.00, 0.00] | −1.67 [−5.26, 0.00] | −0.50 [−1.50, 0.00] |
| Targeted minus Luna | +0.71 [−1.45, +2.96] | −31.67 [−43.86, −20.34] | −10.00 [−14.00, −6.00] |
| Three + same Describe class minus Three points + accepts | −12.14 [−17.99, −7.04] | 0.00 [0.00, 0.00] | +8.50 [+5.00, +12.50] |
| Three points + accepts minus Targeted + veto | 0.00 [0.00, 0.00] | −10.00 [−18.46, −3.28] | −3.00 [−5.50, −1.00] |

## Issue #86 · Matched differences by model

The agent percentage averages both judgments for a prompt. Each difference is the agent mean minus the named provider, in percentage points. Each row includes its eligible prompt and photograph counts. A higher positive hit rate is better. Lower error rates are better.

### Issue #86 · All prompts with Luna

| Metric | Eligible | Photos | Codex mean | Luna | Difference | 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Positive hit | 160 | 100 | 98.8% | 98.1% | +0.63 | [0.00, +1.92] |
| Unique on ambiguous | 20 | 20 | 0.0% | 15.0% | −15.00 | [−32.00, 0.00] |
| Unique on absent | 20 | 20 | 0.0% | 30.0% | −30.00 | [−51.85, −10.53] |
| Accept swapped | 20 | 20 | 0.0% | 25.0% | −25.00 | [−45.45, −6.67] |
| Reject intended | 140 | 100 | 0.7% | 3.6% | −2.86 | [−5.84, −0.69] |

### Issue #86 · Routed prompts with Astra

| Metric | Eligible | Photos | Codex mean | Astra | Difference | 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Positive hit | 63 | 57 | 98.4% | 98.4% | 0.00 | [0.00, 0.00] |
| Unique on ambiguous | 18 | 18 | 0.0% | 5.6% | −5.56 | [−18.75, 0.00] |
| Unique on absent | 16 | 16 | 0.0% | 0.0% | 0.00 | [0.00, 0.00] |
| Accept swapped | 8 | 8 | 0.0% | 0.0% | 0.00 | [0.00, 0.00] |
| Reject intended | 55 | 51 | 1.8% | 3.6% | −1.82 | [−6.12, 0.00] |

![Figure 9. Paired estimates relative to Luna and agreement on the routed subset.](calibration_100_09_contrasts.png)

## Issue #86 · All paired response transitions

The [matrix data](workflow-transitions.csv) contain all category combinations, including zero cells, for each stage. Read the first workflow as rows and the second as columns. Provider-to-Codex comparisons contain two correlated judgments per prompt. On the same 97 routed prompts, Luna and Astra disagreed on 33 Describe categories, 2 Locate categories and 25 Verify categories.

![Figure 10. Paired Luna and Astra Verify decisions on the rechecked subset, with per-stage disagreement rates.](calibration_100_10_transitions.png)

## Issue #86 · Statistical and engineering record

- The confidence intervals are two-sided empirical percentile intervals using 20,000 paired draws of whole photographs, seed 42. The sampler preserves 50 photos in each stratum with replacement and keeps both expressions, both assigned reviewers and all matched providers together. Eligible denominators are recalculated within each draw. Undefined draws are excluded and counted in the aggregate.
- These are post hoc diagnostics. There is no correction for multiple comparisons, no confirmation set and no inference over an independent population of reviewers. Model contexts share a family and tooling. A degenerate bootstrap interval means the observed resamples gave a constant contrast. It offers no population equivalence guarantee.
- The original provider ledger has 891 paid receipts, 600 Luna and 291 Astra. The usage estimate was **$1.1743333** against an $8 client cap. The 100-photo provider pass took 17 minutes 40 seconds. The audit used an offline copy of the closed ledger with zero reissued provider calls. The additional 1,200 judgments represent Codex work. Their cost and the hosting cost are outside this API figure.
- The CPU suite for the original worker had 8,879 passes, 9 skips and 27 warnings. The follow-up suite includes policy invariance, shared-error, bootstrap and selective-abstention checks. All 112 follow-up tests passed. The network-disabled scoring job processed the original 891 receipts offline. The SHA-256 of the original usage ledger was identical before and after the audit.
- Independent source records remain private. The public packet contains counts, transitions and intervals. The audit rejects optimized Python execution that would disable integrity checks. To check the public arithmetic and hashes, download this directory and run `python3 reconcile_aggregates.py` with assertions enabled. This uses the Python standard library. Recomputing the bootstrap requires the protected per-photo records.

| Provenance | SHA-256 |
|---|---|
| Panel | `68938af1554e6fcc6da96650dc1bacbb885f8d39cb769182f592d5d8a16b1714` |
| Study | `d49c84a41326254e6f88362a06a572a1a5e576833b188e19aeeaa88d2034bf35` |
| Original provider aggregate | `7d9d011909d55583efa485cd2df20b3de530231daaadc65eb86bbd18b1dfb579` |
| Describe | `af82ecdedb3f002628d2e4b1b3e73da07c9a12e3fd56100c5cc8ddabd45ea301` |
| Locate | `632c6b835587e352fc12c105ec9a0c58f2e98baf3f7d32c6257e30711aaa911a` |
| Verify | `e73f9c654a484ec6cf94fff1f34d0805a8891b52e4906ec50572f5d16f8b16f6` |
| Merged records | `ab00911a7ac7691e938cf0c31bc733f83ff275b488e81aaef0058b1b2ecac0ce` |
| Conflict register | `f39314311e0058aab15450479d99a170996276f77334314abf3b53783d030b92` |

## Issue #86 · Audit timeline and checks

The Describe record was sealed at 10:30:38 UTC. Locate ran after an interruption, with saves from 11:02:17 to 11:13:14 UTC and the complete stage seal at 11:13:47 UTC. Verify records were saved between 11:15:25 and 11:31:01 UTC. These are the first and last stored responses, excluding before-stage preparation. The elapsed span includes coordination and interruptions. No new training or data release occurred.

The five-agent review reconciled 12 paired response matrices, 18 policy contrasts and all six provider-stage charges. A reporting fix separated actual off-box clicks from abstentions. The underlying blind decisions were immutable. The record validator required 1,200 AI entries with the expected stage, context, position, identifier and packet hash. It checked all 800 visual inputs and 400 prior decisions. Only the anonymized aggregate counts and hashes are included here.

## Issue #73 · Interpretation for the paper

The study characterizes a fully automated annotation procedure and its disagreements on purposively selected external photos. It cannot establish human equivalence, generalization to RefCLEF, correct object masks or improvements in a downstream vision model. Agreement is informative about consistency. The reference agent can share biases with the reviewers. No human score or labor-saving estimate is available.

The next discriminating test would hold the image and expression fixed and randomize the displayed box and prior answer in separate contexts. Compare a correct box, an equally plausible wrong box and a neutral control. Separately compare routed rechecks with an equal-budget random sample. These are future designs. The study issued no new provider calls, and no training was launched during this audit.

[Issue #80](https://github.com/engichang1467/softwhere/issues/80), [Issue #76](https://github.com/engichang1467/softwhere/issues/76) and [Issue #77](https://github.com/engichang1467/softwhere/issues/77) stay on hold. The full replay and training remain paused.
