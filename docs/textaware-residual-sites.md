# Do four additional sites have room to help?

[Issue #80](https://github.com/engichang1467/softwhere/issues/80) · [Registration](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8272195402) · [Synthetic comparison](https://github.com/engichang1467/softwhere/pull/125#issuecomment-8261058848)

The 32 previously used engineering photos had geometric headroom. None of
their 74 distinct targets ran out of overlapping sites. The outcome says
nothing about whether reading those sites improves an answer. No language
model, protected evaluation role, training, API call or pixel perturbation
was used in this audit.

## Reproduce

Use the previously inspected engineering-only directory, original audit and
manifest, and frozen LookWhere DINOv2 checkpoint. The code verifies the
teacher, split and every image by SHA-256. It never exports photograph records.
Stdout can contain startup messages. Read the last line as aggregate JSON.

```bash
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
uv run --no-sync python -m tools.audit_engineering_coverage --engineering "$ENGINEERING" --teacher "$TEACHER"
uv run --no-sync pytest -q tests/test_engineering_coverage.py
```

Generate the question-blind preview and frozen teacher scores. Build the
existing K68 core before examining any target. Use only nonpadding 14-pixel
sites on the 518-square canvas. For each box keep exact fractional overlap,
including reference area in inaccessible boundary sites in the denominator.
Positive intersection defines support. Rank residual sites by decreasing
overlap with raster-index ties. The oracle takes four sites including any
zero-weight fillers. Compare the default four from the menu, a seeded random
four (seed 42, domain `engineering-coverage`) and the exact uniform expectation
of four times the total residual overlap divided by unused site count.

Separate absence of supported sites, complete coverage by the core and
fewer than four useful additions. A target with at least 72 supported sites
always has four available after any 68-site core. The converse need not hold.

## Results

The 205 expressions resolve to 74 unique references with unique image and
annotation identities. First average over references. Separately average
within each photo and weight all 32 photos equally. These are deterministic
descriptions of a reused fixture, without inferential intervals.

| Share of original box area | Each target equally | Each photo equally |
|---|---:|---:|
| Already covered by core | 10.195% | 10.529% |
| Additional coverage from default four | 0.585 pp | 0.596 pp |
| Additional coverage from random four | 0.351 pp | 0.371 pp |
| Expected increment under random choice | 0.411 pp | 0.409 pp |
| Additional coverage from oracle four | 2.814 pp | 2.731 pp |
| Outside fully supported sites | 1.551% | 1.420% |

Here pp means percentage points of covered box area. Overlap describes
geometry, not the fraction of visible foreground pixels.

- No unsupported target, saturation or shortfall occurred. Of 74 targets,
  70 had at least 72 supported sites. The actual core left at least four
  opportunities on the remaining four as well.
- The two targeted four-site sets differed for all 85 historical pairs.
  Only 34 pairs had zero reference overlap. All 34 yielded distinct additions.
  The 85 pairs cannot be treated as 85 independent photographs or as a new
  Issue #76 population.
- No box fell below 9,216 square pixels at original resolution. A post hoc
  check after projection found just one below that threshold. Both projected subgroups disclose counts only.
  This prevents reconstructing singleton measurements from a complement. That single observation cannot settle the small-target
  question.
- In the earlier artificial corner fixture, 11 of 12 targets saturated and
  all 12 had shortfalls. The change in target size and placement prevents
  extrapolation between these fixtures. Preserve both negative and positive
  geometry observations.

The reference-assisted oracle is an upper bound unavailable to a deployed
selector. Neither donor-pixel dependence nor question-specific gains have
been evaluated. Retain the two independent reader gates and unchanged defaults.
