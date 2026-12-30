<!-- softwhere-semantic65-protocol-20261230 -->
## Issue #86 · Offline semantic ambiguity and abstention · Preregistration

**Additional API cost $0.00. No training or new inference.** The [prior audit](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8220311759) identified 65 strict Luna approvals following a valid first Locate with no unique point. Ten were correct and 55 were wrong on requests with neither candidate supported. We already know those totals and the result of withholding all 65. We are freezing the finer tests before seeing the distribution by response subtype, competing verdict or reference family. This is exploratory development on an already studied panel.

### Issue #86 · Question and denominators

Can the *reason* Luna initially withheld a point, combined with what it said about the other box, rescue valid targets without accepting too many unsupported requests? A response of “multiple” indicates competing matches. “Unidentifiable” might reflect insufficient evidence before a box was shown. “Invalid” indicates an unusable expression. These are model judgments. We will test their correspondence to the existing reference separately.

Use the same [2×2 panel](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8219546038), 2,046 photographs, 6,138 prompts and 12,276 candidate decisions. Each photograph has two supported requests and one challenge with neither box valid. The private ledger contains 26,104 existing attempts. There is no new Describe, Locate or Verify work. No private review panels, raw images, new human annotations, API keys, new providers or fresh model outputs enter this audit.

1. Reconstruct all 3,801 strict A approvals. The second independent unmarked Luna location must be unique, inside the candidate, and that candidate must have an explicit marked acceptance. Reconcile 3,631 correct and 170 wrong approvals and the earlier action commitment.
2. Select exactly the same 65 approvals where the first Locate completed with `multiple`, `unidentifiable` or `invalid`. Distinguish all three explicitly. A valid point outside the candidates is a different condition. Missing or malformed replies and Verify probability ties remain separate. Stop the analysis if any discrepancy changes the cohort.
3. Use the original full marked M workflow as the reporting baseline. M contains all A approvals, the 48 B overrides and the 518-case marked Astra stage. It had 304 errors (119 misses plus 185 false approvals). No one in these 65 received an Astra judgment. Leave all other actions, the six B errors and the existing routing lists untouched. No new approval, box substitution, slot refill or inference from unevaluated alternatives.
4. Show the full first-response funnel, including valid first responses that never became A approvals. Within the 65, cross-tabulate reason, rival verdict and reference class. Split unsupported references into ambiguous, absent and contradicted relation. Preserve the supported wording families, empty cells, distinct photographs and small denominators. Explicit ambiguity is only one kind of unsupported request.

### Issue #86 · Frozen policies

Each policy only chooses whether to withhold a previously approved box within the 65. The original marked check sees the first Locate response. The later clean point does not. There is no causal randomization of that context.

| Code | Withhold the approval when |
|---|---|
| KEEP | Never. Unchanged parent |
| ALL | Always. Known blanket comparator |
| MULT | First response is multiple |
| UNID | First response is unidentifiable |
| INV | First response is invalid |
| SEM | First response is multiple or invalid |
| RIVAL | Competing box has any verdict other than explicit mismatch |
| **JOINT** | **SEM or RIVAL. Retain only after an unidentifiable first response and explicit mismatch on the competing box** |
| SCORE | JOINT would withhold, or the chosen acceptance probability minus the rival acceptance probability is below 0.25. Missing probabilities cannot qualify. The fixed margin is an exploratory check |

JOINT is the only primary policy. A mismatch on the rival alone cannot prove that a valid referent exists. The test asks whether the two signals together are more selective. The rule functions may see only the recorded first reason, the ordered marked verdicts and, for SCORE, their acceptance probabilities. No label, original text, wording, source, position in the list, later-stage result, photograph identity or dataset membership may determine abstention. No fitting or threshold search.

### Issue #86 · Scoring and statistical commitments

Let F be wrong approvals prevented and L be correct targets withheld relative to KEEP. Within these 65 the new error count is 55 − F + L. At equal costs, the change versus KEEP is L − F and versus ALL is 45 + L − F. Beating both requires F − L ≥ 46. The full-panel percentage-point change is 100 times the respective difference divided by 12,276. Preserve a missed target even if a wrong alternative was withheld.

- Report gross gains and losses, remaining errors, retention out of ten, false removals out of 55, veto precision, precision among retained approvals, prompt coverage, full M and strict A counts, and photos improved, worsened, tied or losing a correct hit. Undefined ratios remain blank. Show penalties of 1, 2, 5 and 10 per false approval against both controls. Count weighted errors as misses plus the penalty times false approvals.
- Use 20,000 paired resamples of whole photographs with NumPy PCG64 seed 42. Within original source split × boundary strata, sample sorted joint count vectors with replacement. Preserve all six offers and the same draws for both contrasts. Use linear 2.5th and 97.5th percentiles. Also show the exact two-sided sign probability for non-tied photos as a directional diagnostic, distinct from mean error inference.
- **A research signal requires every condition.** Both paired 95% upper endpoints for JOINT must be below zero, all ten correct approvals must survive and the exact one-sided 97.5% upper limit on the fraction of the 2,046 photos losing any valid hit must be below 0.50%. Both controls must be beaten in a conjunctive test. Report the small-sample upper limit on losing correct approvals separately. Check the number of distinct supporting photos before interpreting a binomial rate. Other comparisons are descriptive. No secondary winner can replace JOINT.
- For semantic interpretation, measure how often an explicit multiple response corresponds to an ambiguous reference within the 65, with denominators in both directions. Also examine the first response on the full panel. These conditional frequencies do not establish general semantic competence. Audit source, annotation method, layout, boundary, occlusion, target size and wording. Omit each photo, repeated wording and connected wording group in turn and repeat after dropping the two incomplete photographs. Keep vacancies and correlations visible.

### Issue #86 · Integrity and decision

Verify study hashes, ledger sequence, missingness, stage scope, prompt counts and the original materialized approvals on the existing host. Freeze a private commitment to the new action masks before the scoring join. Test independent rule implementations, reversals of candidate and record order, label independence, tie handling, missing score handling and no access to later judgments for policy decisions. Run offline with the original ledger read-only. Provide anonymous aggregate tables, reanalysis checks, figures and a report here. Individual links, prompts, identities, photos, boxes and receipts stay private.

Sagan reviews statistics, Hegel semantic controls, Descartes ledger integrity, Carson transfer and Planck the decision. All five are AI agents. No human validation is claimed. No result changes defaults, releases data, reopens the historical replay or starts training. [Issue #73](https://github.com/engichang1467/softwhere/issues/73) retains the decision for [Issue #80](https://github.com/engichang1467/softwhere/issues/80) and [Issue #76](https://github.com/engichang1467/softwhere/issues/76).
