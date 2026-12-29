## Issue #86 · Disagreement-based Astra routing

**29 December 2026 · Hold the default.** Sending Luna’s conflicting decisions to Astra first left **3 errors in 256 offers**, versus **7** for uncertainty routing and **7.5 expected** under uniform routing. It recovered all four previously lost supported offers but discarded two different supported offers. Both adjusted comparisons also missed the strict statistical threshold.

[11-page report](disagreement-routing.pdf) · [Complete results](routing.json) · [Verification utility](verify.py)

[Registration](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8191026948) · [Frozen code and routing lists](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8191131740) · [Prior geometric replay](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8188489764) · [Original 64-photo study](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8187664640)

**Zero new inference calls. $0.00 incremental inference. Zero training updates.** This is a registered exploratory analysis of previously studied data. The original four recovery cases were already known. The two RefCLEF panels, human review journal and the paused historical model replay were untouched.

### Issue #86 · 1. What qualifies for a second opinion?

We used the 64 previously studied CC0 photos, 128 expressions and two candidate boxes per expression. There were 96 provisionally supported offers and 160 probes. Probes comprised 96 distractors, 32 ambiguous offers and 32 absent-object offers. References were AI-authored. We scored a missed supported offer and an approved probe as one error each.

**Trigger.** Luna must give a unique point on its own unmarked, prior-hidden experimental call and approve at least one candidate excluding that point. Two approvals can create a conflict even when one remains valid after the geometric check. An abstention does not trigger a conflict. Both offers travel together.

- **Primary replacement.** Rank conflicts first, preserving the old random ordering within each group. Fill to exactly 32 expressions. For the selected expressions, use both of Astra’s geometric decisions, including withdrawals. Keep Luna’s geometric decisions everywhere else.
- **Secondary hybrid.** Use the same conflict priority with the frozen uncertainty ranking for ties and remaining slots.
- **Secondary guarded rescue.** Preserve existing Luna approvals. If neither box survived and a unique point contradicted Luna’s raw approval, restore that same offer only when Astra also approved it and pointed inside it. An abstention cannot be overridden.

Both models originally saw the common Luna screening prior during Verify. The clean points used by the gate were independent requests with that prior hidden. The corresponding boxes use half-open native pixel bounds. Neither the assigned box role nor an Astra response, correctness flag, panel stratum or price was available to the ranker. Reversing the box order left all flags unchanged.

![Figure 1. The trigger and the two ways of using Astra](01-routing.png)

### Issue #86 · 2. The equal-budget comparison

Every 32-expression list represents 96 Astra calls, one clean point and two Verify decisions per expression, priced from existing receipts. The exact expected uniform result averages every subset of 32 distinct expressions. The individual random list is the draw frozen in the earlier study.

| Replacement route | Supported retained /96 | Probes accepted /160 | Errors /256 | Error rate |
|---|---:|---:|---:|---:|
| Luna only | 90 | 2 | 8 | 3.13% |
| Astra only | 90 | 0 | 6 | 2.34% |
| Conflict first (primary list) | 93 | 0 | 3 | 1.17% |
| Frozen uncertainty | 90 | 1 | 7 | 2.73% |
| Frozen random | 89 | 2 | 9 | 3.52% |
| Conflict + uncertainty | 94 | 0 | 2 | 0.78% |
| Uniform expectation | 90 | 1.5 | 7.5 | 2.93% |

The standalone controls use different budgets. The recorded raw, unique-point and geometric error counts were 52, 27 and 8 for Luna and 5, 6 and 6 for Astra. We reproduced all controls from the sealed responses.

The hybrid had the lowest observed error count, with **2 errors**, but newly withheld one previously supported offer. It is a secondary analysis. It did not supersede the registered primary policy.

![Figure 2. Errors and retained offers across policies](02-policies.png)

### Issue #86 · 3. Who was selected?

Twenty-four expressions triggered the rule. Seventeen had one surviving offer. Seven had none. There were 27 off-box approvals across those expressions. Each expression could occupy only one recheck slot.

| Frozen priority list | Flagged | Unflagged | Shared with primary |
|---|---:|---:|---:|
| Conflict first (primary list) | 24 | 8 | 32 |
| Frozen uncertainty | 7 | 25 | 10 |
| Frozen random | 5 | 27 | 13 |
| Conflict + uncertainty | 24 | 8 | 25 |

The two conflict-first lists agreed on all 24 flagged expressions and one additional expression. Their difference on this panel comes entirely from the remaining seven slots per list. The old uncertainty scores used Luna screening signals available before an Astra recheck. No prompt was re-ranked using the results.

![Figure 3. Which prompts triggered and which filled the quota](03-flow.png)

### Issue #86 · 4. What changed relative to Luna alone?

| Full replacement group | Rechecks | Repairs | New errors | Supported gained | False approvals removed | Net change in errors |
|---|---:|---:|---:|---:|---:|---:|
| Flagged only | 24 | 7 | 1 | 5 | 2 | -6 |
| Extra slots | 8 | 0 | 1 | 0 | 0 | +1 |
| All selected | 32 | 7 | 2 | 5 | 2 | -5 |

The 24 flagged expressions accounted for all seven repairs. They also contained one newly lost supported offer. The eight extra expressions contributed no repairs and one additional loss. The total was **8 − 7 + 2 = 3 errors**. Seven photographs improved, two became worse and 55 tied.

If we count the flagged group alone, there are two errors after 24 replacements. This was a registered attribution check with a smaller budget. It still has one new supported loss. Filling the remaining slots was necessary for a fair fixed-quota comparison.

![Figure 4. What routing repaired and what it lost](04-transitions.png)

### Issue #86 · 5. Statistical decision

Each contrast is 100 × (primary errors − comparator errors) / 256, in percentage points. Negative favors conflict-first replacement. The two primary tests use Bonferroni 97.5% intervals. Each upper endpoint had to be strictly negative.

| Comparator | Difference | Nominal 95% | Adjusted 97.5% | Leave-one-photo-out range |
|---|---:|---|---|---|
| Uniform expectation | −1.76 | [−3.71, −0.20] | [−4.00, 0.00] | [−2.08, −1.49] |
| Frozen uncertainty | −1.56 | [−3.52, +0.39] | [−3.52, +0.39] | [−1.98, −1.19] |

The adjusted upper endpoint against the uniform expectation was exactly zero. Against frozen uncertainty it was +0.39 percentage points. Neither comparison met the registered threshold.

Each of 20,000 paired bootstrap draws resampled 32 ordinary, 16 ambiguity and 16 absence photographs within strata using NumPy seed 42. Every selected photo kept both expressions, both offers and both model outcomes. Both rankers filled 32 slots within each draw. Uniform expectation was recomputed using the corresponding inclusion probability. Two implementations agreed on every primary draw. We used linear percentile interpolation.

All 64 single-photo deletions favored the primary over both comparators, with quota 32/126 and 252 offers per deletion. This checks sensitivity to one omitted photograph. Broader resampling uncertainty and the two observed losses still matter.

![Figure 5. Paired uncertainty for the registered comparisons](05-intervals.png)

### Issue #86 · 6. Separating assignment luck from photo uncertainty

Of the 128 possible Astra substitutions, seven improved an expression, five worsened one and 116 were neutral. The exact uniform mean is 8 + (32/128) × (5 − 7) = **7.5 errors**. The central 95% of random schedules spans 5 to 10 errors. Just **0.337%** of schedules matched or beat the primary’s three errors on this fixed panel.

If the 24 conflicts are already selected, the remaining 104 expressions contain four harmful substitutions and 100 neutral ones. The expected total is 2 + 8 × 4/104 = **2.308 errors**. Across these filler sets, 72.25% have fewer than three errors, 24.86% have three, and 2.90% have more. Rounded percentages may not sum to 100%.

An exact dynamic program and a grouped binomial calculation agreed. These frequencies describe the choice of rechecks with the same observed outcomes. They are not evidence of significance on unseen photographs. The [paired photo intervals](contrasts.csv) govern the decision.

![Figure 6. Uniform routing and random filling distributions](06-random.png)

### Issue #86 · 7. Recovery and safety

These checks compare the identities of offers against Luna’s geometric rule. The earlier study identified four supported approvals lost when Luna moved from the unique-point veto to geometric containment. Equal totals can obscure which approvals changed.

| Method and list | Restored /4 | New supported losses | New probes | All three safeguards |
|---|---:|---:|---:|---|
| Replace · Conflict first | 4 | 2 | 0 | Missed |
| Replace · Frozen uncertainty | 1 | 1 | 0 | Missed |
| Replace · Frozen random | 1 | 2 | 0 | Missed |
| Replace · Conflict + uncertainty | 4 | 1 | 0 | Missed |
| Guard · Conflict first | 4 | 0 | 0 | Met |
| Guard · Frozen uncertainty | 1 | 0 | 0 | Missed |
| Guard · Frozen random | 1 | 0 | 0 | Missed |
| Guard · Conflict + uncertainty | 4 | 0 | 0 | Met |

**Full replacement recovered all four, plus one other supported offer.** It removed Luna’s two incorrect probe approvals and accepted no new probes. However, two other supported offers were newly withheld. The safety limit was zero. The primary result fails that safeguard independently of the confidence intervals.

![Figure 7. Recovery of supported offers and safety criteria](07-safeguards.png)

### Issue #86 · 8. Cost of a comparable live workflow

There was no charge for this replay. The following USD projections use the historical token receipts. Luna’s screening, clean point and two Verify decisions per expression cost an estimated $0.0454982 over the full panel. Projected totals add the specific selected Astra calls. Rerunning on new data could produce different token usage and costs.

| Strategy | Expressions sent | Astra calls | Incremental Astra | Whole workflow |
|---|---:|---:|---:|---:|
| Luna alone | 0 | 0 | $0.000000 | $0.0454982 |
| Conflict first (primary list) | 32 | 96 | $0.484912 | $0.5304102 |
| Frozen uncertainty | 32 | 96 | $0.476368 | $0.5218662 |
| Frozen random | 32 | 96 | $0.479896 | $0.5253942 |
| Conflict + uncertainty | 32 | 96 | $0.484840 | $0.5303382 |
| Uniform expectation | 32 | 96 | $0.482708 | $0.5282062 |
| Triggered only | 24 | 72 | $0.365344 | $0.4108422 |
| Guard-eligible only, post hoc | 7 | 21 | $0.109232 | $0.1547302 |

The conflict-only row is a smaller-budget diagnostic. The seven-expression row is post hoc arithmetic for the only cases where the guard can change an outcome. It was not an equal-budget contender. No new image inputs or inference were requested. The earlier 2,304-call experiment’s $5.5830356 usage estimate is separate. These estimates exclude compute, agent effort, hosting and taxes.

![Figure 8. Historical receipt costs at matched call counts](08-cost.png)

### Issue #86 · 9. Guarded recovery deserves a fresh test

The secondary guard produced **4 errors** with conflict-first routing, compared with **7** for uncertainty, **7** in uniform expectation and **7** for the fixed random draw under the same guard. It restored all four previously lost supported offers, withdrew no existing approvals and added no probes. It retained two ambiguous approvals and missed two supported references. The hybrid and conflict-first guard selected the same effective conflicts.

Retaining existing approvals follows from the guard’s construction. Avoiding new false approvals is an observation specific to this panel. Its descriptive 97.5% intervals reach zero against both principal comparators. It cannot replace the registered primary result.

**Post hoc decomposition.** Of 24 flags, 17 already had another retained offer. Only the remaining seven could change under the guard. For those seven prompts, replacement gained five supported approvals and guarded rescue restored four. Across the other 17, replacement removed two incorrect approvals and lost one supported reference. The guard left those 17 unchanged. No extra unflagged recheck could change a guarded decision. We did not train a router or fit a threshold to these groups.

![Figure 9. Secondary guarded rescue and its interpretation](09-guard.png)

### Issue #73 · Next research decision

**Retain the defaults and the existing holds.** The trigger concentrated beneficial rechecks on this development panel, but the registered policy did not establish both superiority and retention. The recovery examples helped motivate the method and cannot independently confirm it.

1. **D1 · Reference quality.** Agree on a fresh, disjoint confirmation panel with independent reference provenance. Separate human and assisted review records. Handle ambiguous and absent cases prospectively.
2. **D2 · Routing.** Decide whether to test guarded recovery only when neither offer survived. Use a predeclared maximum quota and permit unused slots. Compare with full replacement, unchanged Luna, uncertainty and uniform routing at matched actual usage. Freeze the maximum allowed supported losses, new probe approvals, quota ties, minimum relevant effect, power and stop rule first. A new paid pilot requires a separate decision on data use, retention and spending.
3. **D3 and D4 · Readers and historical replay.** The earlier reader validation requirements and [historical replay hold](https://github.com/engichang1467/softwhere/issues/74) remain. This study cannot decide them.

[Project 2](https://github.com/users/engichang1467/projects/2/views/9) · [Team tracker](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8178437675) · [Issue #80](https://github.com/engichang1467/softwhere/issues/80) · [Issue #76](https://github.com/engichang1467/softwhere/issues/76) · [Issue #77](https://github.com/engichang1467/softwhere/issues/77)

### Issue #86 · Audit trail and downloads

- [Registered analysis](registration.md) · [Complete aggregates](routing.json) · [Post hoc groups](posthoc.json)
- [Standalone controls](controls.csv) · [Routing outcomes](policies.csv) · [Paired transitions](transitions.csv) · [Flagged and filler contributions](components.csv) · [Cost projections](quota-costs.csv)
- [16 paired contrasts](contrasts.csv) · [Bootstrap frequencies](bootstrap-frequencies.csv) · [Exact schedule frequencies](assignment-frequencies.csv)
- [Policy code](policy.py) · [Independent algorithms](crosscheck.py) · [Offline verification](verify.py) · [SHA-256 manifest](SHA256SUMS.txt)

From the downloaded directory, run the following with Python 3.11 or later and NumPy installed.

```bash
python3 -B verify.py
```

The verifier checks the bundle, quota arithmetic, transitions, decision criteria, exact schedule distributions and intervals from aggregated draw frequencies. Each quarter-error unit equals 0.25 errors across 256 offers. Preserve large integer schedule counts as text in spreadsheet software. Independent reconstruction of raw decisions requires the private paired records. No photos, raw prompts, coordinates, per-case answers or routing lists are in the public evidence.

The isolated reader validated the original 90 and 2,214 receipts, the input manifest and both earlier rank orders. The one unresolved wording tie stayed frozen. All 512 Verify responses were present. No new model calls, W&B runs, XProf captures or training updates were needed. Synthetic checks included 1,024 response and geometry pairs, 45 rank panels, 145 invalid-input rejections and 23 exact distribution checks. Five agents contributed design review, independent implementations and verification.

**Execution note.** The first attempt stopped before writing a result because the output metadata name `SEALS` was missing. A separate launcher supplied that import. We verified all precommitted file hashes before two isolated reruns. Both produced identical aggregate bytes. The routing lists, metrics, safeguards and decision thresholds remained frozen.

| Evidence | SHA-256 |
|---|---|
| [Frozen code manifest](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8191131740) | `3a6b2eac7e10862a41a972b929e7c6f51bfcbba89d04e537d80679cad425ebd5` |
| Private schedule commitment | `9250b62f30a2a7d307a2ba637539e6a72b836261c6d1246ce5361524416693f0` |
| Metadata launcher | `71b059bb66f41b74f921a7c11ceacb2d72a6d29b3ab2d9f2d87c313b753760e9` |
| Main aggregate | `a3c552b3daa5dc10a557ef2533eef7d2ab9ba5905d894099e66973b1622dcf49` |
| Post hoc groups | `7e7ee793b6e4e778d9ccb323639e52c7a30583aa8c96695ce0e640bf9c4548cf` |
| 11-page PDF | `06df0845bdbc68bc26cffb7cf6bd66f3d8bba39ec4848cc7f530e7c514c801f7` |
