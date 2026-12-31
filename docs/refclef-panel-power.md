# RefCLEF panel capacity and statistical power

## Issue #73 · Preregistration for the offline power audit

**Before joining the reviewed photos to their study roles.** [Issue #86](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8226889234) already reported 1,793 qualifying pairs out of 3,888. The open question is how many of those are in each frozen panel and how many still have their original donor. The proposed work is offline. No scoring, retraining, new model calls, replacement, re-pairing or panel release.

### Eligibility and dependence

Verify the [original reservation and geometry commitments](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8112777230) and the completed PR #96 ledger. Join on private ticket, native image and both ordered targets. Preserve the withheld refusal and all original failures. Reconcile all four roles to the global counts. Tabulate zero, one and two qualifying expressions per photograph and zero, one and two qualifying photographs per fixed reciprocal block. Keep reserves separate. Equal-letterbox counts are a sensitivity check only.

Report current primary capacity, original targets and a mechanical ceiling counting intact reserves in the same study. Only the first describes survivors of the original primary assignment. Keep qualified singletons for photo-only contrasts. Donor contrasts need both endpoints. No model judgment constitutes independent human clearance.

### Prospective sensitivity, with no reader scores

* **Issue #80.** Per B42 and B43, require positive one-sided 95% lower bounds on both the fixed-recipient-prefix donor effect (whole reciprocal blocks) and the four targeted versus seeded random additions (whole photographs). Reproduce the [previous planning sensitivities](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8112324470) at standard deviations of 12/16 and 16/20 percentage points and a +1 pp true effect. Sweep zero through +5 pp. Show marginal power, a dependence-robust floor and upper bound on all four passing, and effects needed for 80% and 90% power. Check discreteness using synthetic paired differences at fixed counts.
* **Issue #76.** Preserve the [shared-layout amendment](https://github.com/engichang1467/softwhere/issues/76#issuecomment-8111382248). The separate oracle gains 0.5 per photograph exactly when both sets of successful layouts are nonempty and disjoint. Use conflict frequencies from 0% to 10%, retain ties and failures, and compute the probability of a strictly positive lower bound per reader and for both. Model the strict +1 pp default/random thresholds separately with nonnegative photo gains of 0.5 or 1. Retain the image-margin and targeted-addition checks. No estimate of full gate power from conflict counts alone.
* Use seed 42 and 20,000 draws for synthetic sampling and bootstrap sensitivity. Show Monte Carlo uncertainty near decision boundaries. No saved outcomes are reader evidence. Do not infer an empirical reader variance, resample individual expressions or pool seeds.
* Quantify the deficit and sensitivity to future eligible-block yield. The 8,780 protected photos stay sealed. Any change to the design requires a separate decision before scoring.

Publish aggregate tables, assumptions, code, uncertainty and every figure here and on the draft PR. Keep training and the original replay paused.

## Aggregate audit results

[Preregistered analysis](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8227249496) · [Original allocation](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8112777230) · [Machine screening](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8226889234)

The review qualified 1,793 photographs. Within the 1,944 original donor blocks, 404 retained both photos, 985 retained only one and 555 retained neither. The 985 singletons can contribute to photo-only planning. Using them as independent donor blocks would overstate precision.

| Issue and role | Photos | Both expressions passed | Intact / original blocks | Intact, equal letterbox |
|---|---:|---:|---:|---:|
| #80 primary | 3,200 | 1,471 | 329 / 1,600 | 329 |
| #80 reserve | 400 | 183 | 42 / 200 | withheld |
| #76 primary | 256 | 119 | 26 / 128 | 26 |
| #76 reserve | 32 | 20 | 7 / 16 | withheld |

Only the primary letterbox sensitivity is given. Reserve subgroups are too small for cross-tabulation. Both primaries fall short. Even counting the intact reserves in each study would leave 1,229 and 95 missing blocks respectively. No reviewer, reader, release or training policy changed.

### Interpretation

At a common +1 pp true difference and 12/16 pp block/photo SDs, the upper bound on the probability that all four Issue #80 tests pass is 44.7% with primary survivors, or 48.4% if every qualifying reserve also counted. The 85.0% lower bound often cited in planning applied to 1,600 blocks and 3,200 photographs. At the higher 16/20 pp SDs even the original design has a lower bound of 37.1%. These are prospective assumptions, not estimates of measured reader behavior.

For Issue #76 the menu comparisons have at most 119 qualified primary photographs. The reciprocal image-margin sensitivity uses 26 intact blocks. At a hypothetical true shared-layout conflict frequency of 2%, the finite-bootstrap planning probability for one reader is 40.9% at 119 photographs and 85.7% at 256. This covers only one required check per reader.

## Statistical specification

For each contrast with true gain d, assumed cluster standard deviation s and m independent units, the one-sided normal approximation is Φ(d√m/s − 1.644854). Treat the two B readers separately. The intersection probability for marginals p is bounded below by max(0, 1 − Σ(1 − p)) and above by min(p). The floor is a guarantee under the assumed marginals. A floor of zero does not imply zero power. Do not condition on observed pass/fail scores.

The discrete check generates 20,000 hypothetical experiments with one signed success change at a time. Per block that changes the mean by 25 pp and per photo by 50 pp. Match both assumed moments with a three-point distribution. For each simulated histogram, integrate the empirical bootstrap probability of a nonpositive mean using a binomial mixture over nonzero units. Report Monte Carlo standard errors and bounds for the two adjacent order statistics surrounding the 5th percentile in 20,000 resamples. A simulation checks sensitivity to the assumed law, never reader performance.

For the shared oracle, a photograph contributes 50 pp only when both winning sets are nonempty and disjoint. The exact bootstrap mass at zero for k conflicts among n photos is (1 − k/n)^n. The other two oracle comparisons require strictly more than 1 pp. Model the cases of all positive gains being 50 or 100 pp separately. Compute the finite-draw pass probability with the same linear interpolation rule as the synthetic evaluator. The seeded binomial check reproduces the distribution of the number of events. It does not replay the evaluator’s exact stream of photograph indices. The linear quantile uses integer arithmetic for the strict boundary. The margin and target-versus-random tests are additional requirements. Reciprocal image-margin grouping is a prospective correction to the all-photo synthetic implementation. Register that choice before real scoring.

Expansion scenarios assume a constant probability that a new, preassigned block survives. The negative binomial calculation gives the number of new candidate photos in preassigned pairs needed to reach each shortfall with 90% probability. This is a conditional planning scenario. It does not establish that unseen data will have the same yield or that the remaining protected population is available.

## Reproduction from public counts

Use the repository's locked CPU environment. Download the aggregate `capacity.json` linked in the PR results. No raw records, model weights or service credentials are needed for the power analysis.

```bash
uv run --no-sync python -m pytest -q tests/test_refclef_capacity_power.py
uv run --no-sync python -m tools.refclef_power capacity.json > reproduced.json
```

The command checks the exact digest of the reviewed count file, including the original newline. The private count audit uses the immutable original reservations, an externally checked PR #96 journal and its previously published controls. Only aggregates are exported. Operational processing and adjudication remain separate from scientific scoring. No research data have been reassigned.
