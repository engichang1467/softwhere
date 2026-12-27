# What can be automated in the blinded RefCLEF review?

**All 3,888 image pairs and 7,776 target masks passed the private mechanical check.** The two independently implemented text rules agreed on 7,640 of 7,776 descriptions. No human judgments are included. Keep the existing review requirement, both frozen-reader gates and the training hold intact.

[Study tracker](https://github.com/engichang1467/softwhere/issues/73) · [Reserved panels](../panels/README.md) · [Verified mask lookup](../review/README.md) · [Offline reviewer guide](reviewer/README.md) · [Derived public counts](counts.json)

## Completed work

The two checks received only expression text and a private ordering key. They had no access to candidate ranks, model outputs, panel roles or donor assignments. The first rule reproduced 778 broadly flagged pairs, 39 pairs for closer attention and 3,094 pairs containing spatial words. It found no identical normalized descriptions. The second rule uses a different vocabulary and flag taxonomy. Neither score indicates a ground-truth failure.

| Description label | Rule A | Rule B |
|---|---:|---:|
| Fine attribute only | 411 | 411 |
| Coarse location only | 3,765 | 3,779 |
| Both | 682 | 719 |
| Neither | 2,918 | 2,867 |
| Total | 7,776 | 7,776 |

![Counts crossing two automatic text checks on the mixed queue](wording.svg)

Agreement was 98.958% for fine cues, 99.293% for location cues and 98.251% for the four-way label. The corresponding descriptive kappa values are 0.95749, 0.98553 and 0.97158. There were 136 disagreements across 135 photographs. Both targets differed on one photograph. High agreement between related text heuristics does not establish visual correctness. A color or position may describe a landmark, appear in a negation, or apply to several objects.

An independent join verified one-to-one coverage and the original file commitments. The operator ran the native checker on the complete mixed queue using the sealed RLE masks, original pixel orientation and pinned JPEGs. Every entry and mask passed. The check reads no model output and creates no votes. No new exclusions, allocations, scoring clearances or training releases were issued. No reviewer-facing disagreement list was produced.

## What the evidence supports

- [ReferItGame](https://aclanthology.org/D14-1086/) uses a separate listener who points to the intended region. This motivates asking for the referent before displaying its box or mask.
- [Chen et al. on referring-expression evaluation](https://arxiv.org/html/2406.16866) distinguish ambiguous descriptions, inaccurate boxes and target mismatch. Matching a stored box to its own mask cannot establish uniqueness.
- [GroundingSuite](https://openaccess.thecvf.com/content/ICCV2025/html/Hu_GroundingSuite_Measuring_Complex_Multi-Granular_Pixel_Grounding_ICCV_2025_paper.html) illustrates model-assisted data filtering. Screening a confirmatory panel with a reader related to the tested model would risk selecting cases that favor that reader. That intervention was not used.
- [Klie et al. on annotation sampling](https://aclanthology.org/2024.acl-long.837/) motivate a finite-population quality audit. [Confidence-driven inference](https://aclanthology.org/2025.naacl-long.179/) and [prediction-powered inference](https://arxiv.org/abs/2301.09633) address uncertainty in aggregate estimates with labeled checks. A population-level estimate still leaves individual cases unverified.

The literature search used public research terms. No queue rows, prompts, candidate images or item-level judgments went to a search engine. The review code and this report are specific to this experiment. The papers do not prescribe the numerical choices below.

## Human validation still required

Provide independent reviewers only the controlled loopback interface. The [tool](reviewer/README.md) separates text coding, unmarked object identification and annotation reveal. It verifies source hashes and binds each reviewer to a private resumable journal. Both reviewers must remain blind to peer ratings and to the automated flags. Retain original judgments and use independent adjudication for unresolved disagreements. Do not release panels based on the two classifiers. Do not replace a failed prediction.

## Optional change to the protocol, pending a new decision

**No sample was selected.** Under the current protocol review the entire mixed queue, including all 432 alternates. If the scientific requirement changes from individual adjudication to bounding aggregate label error, independently register a random audit first. Here is a sensitivity calculation for that different aim.

Assume a defective photo is one with at least one defective target. Sample whole photos uniformly within each primary panel without replacement. Have independent people review both descriptions. Require zero observed defects after adjudication. Escalate to full review on any defect. This assumes defect detection is reliable. The rule would need a new, prospective definition of defects and missing judgments. The same protocol must apply to any replacement set.

| Hypothetical defect rate | #80 of 3,200 | #76 of 256 | Photos in total | Two-reviewer target checks |
|---|---:|---:|---:|---:|
| 0.5% | 658 | 216 | 874 | 3,496 |
| 1% | 347 | 181 | 528 | 2,112 |
| 2% | 178 | 117 | 295 | 1,180 |

![Audit sample sizes depend on the minimum detectable defect rate](sampling.svg)

For a population of N photos with D defects and a sample of n, the probability of missing every defect is `C(N−n,D) / C(N,D)`. Use the smallest n for which the probability is at most 0.025 at `D = ceil(rate × N)`. The union bound is at most 0.05 across the two panels. The 1% example uses 32 defects in #80 and three in #76. This describes a bad population escaping a random audit. It gives no guarantee about any particular photo. The calculation excludes alternates. Given that #76 uses a one-percentage-point effect threshold, a 1% error-rate allowance could itself be important. Preserve the full check for claim-bearing comparisons unless an amendment addresses that risk.

## Reproduce

The count comparison used 45 tests of rule A, 47 tests of rule B and 20 tests of the independent join. The native interface passed 23 tests with no skips. NumPy raised a known copy-keyword deprecation warning through pycocotools. The audit planner passed 26 tests, including exhaustive enumeration on tiny populations. It cannot select tickets or grant approval.

Use the locked CPU environment in a private area. Keep `RELEASE` and `QUEUE` as absolute paths, and `WORK` as a fresh directory on approved storage. Place reviewer workspaces outside the analysis directory. None of the following runs the readers or trains a model.

```bash
set -eu
umask 077
export SOFTWHERE_BACKEND=cpu PYTHONDONTWRITEBYTECODE=1
mkdir -m 700 "$WORK"
cp "$RELEASE"/checks/*.py "$WORK/"
cd "$WORK"
export PYTHONPATH="$PWD"
py() { uv run --offline --no-project --no-env-file --python "$UV_PROJECT_ENVIRONMENT/bin/python" python -B "$@"; }
py -m pytest --rootdir="$PWD" --confcutdir="$PWD" -o pythonpath= -p no:cacheprovider -q
pin=82cedcc5471bcf4bde4db39d63165b7f69b44f0433b4bbf0a50b4bd7bcfc9035
py blind74_triage.py --queue "$QUEUE" --sha256 "$pin"
py blind74_triage.py --queue "$QUEUE" --sha256 "$pin" --check
py lexical_review_b.py --queue "$QUEUE" > internal-counts-audit.log
py lexical_review_b.py --queue "$QUEUE" --verify >> internal-counts-audit.log
py compare.py --a "$PWD/triage.jsonl" --b "$PWD/flags-b.jsonl" > internal-comparison.log
py audit_size.py
```

The [sampling calculator](checks/audit_size.py) also runs independently using only the Python standard library. Keep all per-target records, review flags, journals and signed decisions private. Only the derived aggregate table and design calculations are public.
