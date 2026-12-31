# Issue #79 | Confirmation checks on invented outcomes

[Issue #79](https://github.com/engichang1467/softwhere/issues/79) · [Four-addition attribution rule](https://github.com/engichang1467/softwhere/issues/79#issuecomment-8111387963) · [Current reader decision](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8258777776)

## Scope and reproduction

These tests use five scripted cases of 100 artificial photographs. The command has no input or release path. It uses no real identities, readers, images, split information or trained weights.

```bash
python -m pytest -q tests/test_synthetic_confirmation.py tests/test_synthetic_stats.py
python -m tools.synthetic_confirmation --synthetic
```

Each record represents one direction of an expression pair at a fixed photo, reader and scorer seed. Decode validity and box IoU determine success. Invalid means zero. Within the synthetic table only, every arm uses the same cell order and every seed and reader must have the same keys. Two directions are averaged first, then pairs within photo, then scorer seeds 42, 43 and 44. Different numbers of pairs do not change photo weights. This is separate from the historical reciprocal-donor analysis.

## Decision arithmetic

H uses the original patches. R replaces the high-resolution view with the enlarged preview. R4 replaces only the four additions. Each has own and swapped layouts. B is own accuracy and D is own minus swapped. T is D on H minus D on R. Count individual repairs and harms before averaging.

The primary B42 decision is the intersection of six comparisons. They are H own versus ordinary and half replay, D on H, own H minus R, T, and T minus ordinary T. Attribution to the four additions also requires own H minus R4 and D on H minus D on R4. Report B43 separately. Never substitute one reader for another.

Use 10,000 common bootstrap draws of whole photographs with seed 42, implemented as multinomial counts. The fifth percentiles are one-sided **marginal** lower bounds. Every required bound must be strictly positive. Check the complete scripted photo and pair roster independently of the supplied rows. Flag constant photo contrasts as inconclusive. Use an absolute tolerance of 1e−14 in fraction units for floating-point noise at equality, including zero lower bounds and ties. The separate eight matched comparisons use centered one-sided bootstrap tails with a plus-one correction and Holm adjustment at 0.05. Results are fractions. Multiply differences by 100 for percentage points.

| Scripted case | Expected behavior |
|---|---|
| Positive | All eight pass for each artificial table |
| Zero interaction | 60% versus 55% and 58% versus 53% give two five-point gaps but zero interaction |
| No four-patch effect | Six pass and the two R4 requirements fail |
| Swap damage | Matched accuracy stays fixed while swapped accuracy drops. Withhold the claim |
| Primary failure | B43 cannot replace a failing B42 |

## Stop

The tests exercise statistical arithmetic only. They cannot verify checkpoint identity, recipient prefixes, ordered site IDs, identical layouts, disjoint splits or eligibility from outcome matrices. A real protocol would require those checks before analysis. Require qualified Qwen3-4B-Instruct-2507 B readers, Issues #80 and #76, separately cleared Issue #77 pilot vectors, a fresh inventory and a locked analysis before confirmation. Power is deliberately unset. No extension of the 128-update schedule, protected scoring or 2,000-update training is authorized.
