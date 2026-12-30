# Offline donor reconstruction and sample design

[Issue #73 preregistration](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8228250395) · [Fixed panel audit](https://github.com/engichang1467/softwhere/pull/98#issuecomment-8227813622) · [PR #99](https://github.com/engichang1467/softwhere/pull/99)

## Decision

Keep the reader and selector studies on hold. The frozen sample and assignments remain authoritative. Matching compatible singletons in a **hypothetical new design** could substantially improve donor coverage. It would also change the intervention, including the distribution of donor images. No reconstructed edges were written or used for inference.

| Study | Original primary blocks | With exact-geometry recovery | Recovered ceiling including reserves | Original target |
|---|---:|---:|---:|---:|
| Issue #80 | 329 | 734 | 824 | 1,600 |
| Issue #76 | 26 | 58 | 67 | 128 |

The ceiling sums the independently computed primary and reserve capacities. Do not pair a leftover primary with a reserve. Qualified photograph counts for the menu and addition tests stay unchanged. Neither equal support nor geometry matching certifies semantic validity.

## Historical variance evidence

For an interval [L,U] on n clusters with critical multiplier c, use (U-L) times sqrt(n) divided by 2c as an approximate SD in percentage points. The audit uses these aggregate references.

- [PR #70 B42/B43](https://github.com/engichang1467/softwhere/pull/70#issuecomment-8082299759) used 769 reciprocal blocks and simultaneous intervals with multiplier 3.717. It used a fixed cache and the wrong-image condition also changed the global prefix.
- [PR #72 donor controls](https://raw.githubusercontent.com/engichang1467/softwhere/a8fa43a7ba3b0e4e76a6e6d23aca74050b58fb1c/pr-72/visual/visual.json) used 769 reciprocal blocks and scalar D readers. The intervention replaced both the image and prefix.
- [PR #72 site swaps](https://raw.githubusercontent.com/engichang1467/softwhere/2e6513cd222558becb76f3c51caa7ce13e776f4e/pr-72/decision/results.json) used 1,538 photo averages for scalar C and D. Within-photo swapping differs from comparing targeted and random additions. The #72 intervals are nominal 95% bootstrap percentiles. The factor 1.96 gives a normal-equivalent scale only.

These RefCOCO proxies do not identify the variance of the RefCLEF fixed-prefix B-reader tests. The width calculation also inherits rounding, variable numbers of pairs per historical photo and differences in decoder behavior. The interrupted #74 study supplied no selection outcomes.

## Interpretation and limitations

The 12/16 pp scenario gives an upper bound of 73.0% for all four Issue #80 tests at a common +1 pp on reconstructed primaries. Even an arithmetic ceiling of 826 role-separated blocks puts the upper bound at 77.3%. Changing pairings cannot increase the 119 primary photographs for the Issue #76 menu. The margin sensitivity retains block-level resampling.

The forecast samples intact, empty and geometry-specific singleton block types from the observed distribution with replacement. New candidates are disjoint from existing data. The simulation samples counts rather than real photographs. All fresh blocks contribute two candidate photos. Thinning drops each eligible singleton independently with probability 0.25 in the stress case. It never drops an intact pair. A fixed seed and nested draws ensure supply is monotone across candidate counts. A 95% fill target per issue implies a 90% joint floor only under the assumed marginal model. Monte Carlo intervals describe simulation noise. They do not measure population drift.

The variance-only pilot calculation uses an upper chi-squared confidence limit for approximately Gaussian independent cluster differences and a 0.05/4 tail probability across four endpoints. Sparse discrete outcomes can violate this approximation. A pilot needs independent approval, external data, sealed means, prespecified uncertainty checks and permanent separation from confirmation. No pilot was run.

## Reproduction

Use the same frozen Python 3.12 CPU environment as PR #98. Public results contain only aggregate counts, estimates and code. The paired reconstruction and empirical cohort projection depend on the approved original evidence in its controlled environment. No private donor identity, dimension, ticket, prediction, vote or image is needed to rerun the public variance analysis.

```bash
uv run --no-sync python -m pytest -q tests/test_donor_feasibility.py tests/test_refclef_capacity_power.py
uv run --no-sync python -m tools.donor_variance counts.json > reproduced-variance.json
```

Use the released `counts.json` and compare the output with the published variance file. The separate figure and report scripts use only the public JSON files. The original preregistration is retained in `docs/refclef-donor-feasibility.md`. No change to defaults, authorization or panel membership is implied.
