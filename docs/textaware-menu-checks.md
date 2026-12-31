# Issue #76 · Synthetic menu feasibility checks

The question is whether two requests about the same photograph could benefit from different patch layouts. A layout oracle can use the answers after evaluation. A deployable selector must make its choice before seeing those answers. Keep that distinction when reading the numbers.

## Issue #76 · Exercise three control cases

Use the frozen CPU environment. These commands only use invented records. There is no panel, checkpoint, provider or training argument.

```bash
for fixture in positive no_headroom one_reader_failure; do
  uv run --offline --no-sync --no-env-file python -m tools.synthetic_menu \
    --synthetic --fixture "$fixture" --seed 42 --check
done
uv run --offline --no-sync --no-env-file python -m pytest -q tests/test_synthetic_menu.py
```

| Fixture | B42 | B43 | What should happen |
|---|---|---|---|
| `positive` | Pass | Pass | Enumerate all 16 × 16 pairs of possible success sets |
| `no_headroom` | Hold | Hold | All options agree within each request |
| `one_reader_failure` | Pass | Hold | B43 has no gain over the best layout shared across requests |

A CLI success means the software made all expected decisions, including the expected holds. It cannot release a gate.

## Issue #75 · Match the four layouts

The fixture builds the registered menu on a fabricated 37 × 37 grid. Keep 68 common sites and four additions per option. H denotes original pixels, R the full preview replay and R4 a preview replay of just the four additions. These are symbolic outcomes. The synthetic evaluator reuses an outcome when the request, pixel sources and ordered sites are identical, including a coverage control that collapses onto the default H layout. It retains invalid decodes, tied winners and all-failed requests.

For 256 invented photographs per reader, four layouts and two expressions, H and R imply 2,048 encodes, 8,192 string scores and 4,096 scalar generations. The [R4 amendment](https://github.com/engichang1467/softwhere/issues/76#issuecomment-8111382248) increases those counts to 3,072, 12,288 and 6,144 before extra controls. These counts describe the workload a real reader would execute. This fixture makes zero model calls.

## Issue #76 · Compute feasibility without breaking ties

Let A and B contain **all** H options that produce a valid box with IoU at least 0.5 for the two requests. The separate oracle scores half a point for each nonempty set. A shared layout can satisfy both requests if the sets intersect. A photograph contributes exactly 0.5 to the separate-over-shared advantage when the sets are disjoint and both nonempty, and zero otherwise. A single conflict contributes 100 × 0.5 / 256 = 0.1953125 percentage points to the mean.

Use 20,000 draws with seed 42. Resample 256 photographs for within-photo effects and 128 intact reciprocal blocks for the mismatched-image margin. Keep both requests together. Use the one-sided 95% lower bound separately in each reader. The thresholds below are strict. Equality fails.

| Difference | Required lower bound |
|---|---:|
| Separate oracle minus unchanged option zero | > +1 percentage point |
| Separate oracle minus seeded random option | > +1 percentage point |
| Separate oracle minus best shared option | > 0 percentage points |
| Correct-image minus mismatched-image reference-to-foil margin | > 0 nats |
| Reference-targeted minus random four additions | > 0 percentage points |

For each of the six option pairs compute the half-difference between the requests' margin advantages for the first option over the second. Report the changes from H to H − R and H − 0.5R, including zero endpoints and strict sign reversals. Retain non-reversals. Shortfalls, saturation, invalidity, unequal string lengths and small targets remain visible. R4 is diagnostic here and still required for a later fine-detail claim.

## Resampling units for the synthetic check

The mismatched-image margin averages the two expressions in each photo, then averages both photos in the reciprocal pair before resampling. Its block count is half the photo count. All records here are invented. A real donor contrast must keep each reciprocal donor pair together in the same bootstrap draw. Verify the donor identities and complete blocks first. Resampling the two donor directions as independent photos would misstate uncertainty. Preserve the original photo unit for comparisons that do not use a donor.

## Issue #80 and Issue #77 · Boundaries

Use the [same addition rule and paired statistics](textaware-reader-checks.md) as the reader checks. Keep targeted additions separate from the four deployable choices. The 256 artificial cases have no relationship to the reserved independent 256-photo panel beyond the intended structure. Real evaluation still requires the four reader bounds, independent release, frozen handoffs and controls under [Issue #73](https://github.com/engichang1467/softwhere/issues/73). A subsequent fit requires both real gates and a separate decision.
