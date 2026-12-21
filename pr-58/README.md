# SoftWhere PR 58 · K72 local placement

The 8 × 9 layout can reach 6,887 of 8,489 crowded components with label-assisted placements. Both live score rules perform better than shifting their own offsets by four rows. Neither satisfies the quality requirements for timing. Keep the original policies as controls.

## What is in this release

* [Study and discussion](https://github.com/engichang1467/softwhere/pull/58) · [protocol](https://github.com/engichang1467/softwhere/blob/b44cac98580919927d5509aea25675eaf7cb569c/docs/tile-placement.md) · [reproduction guide](https://github.com/engichang1467/softwhere/blob/b0d564b7e6e4566c6b0c8fbc1ddd3370802d6fd9/docs/tile-placement-guide.md).
* The eight-page [report](tile-placement.pdf) and figures 01–08 cover feasibility, placement, quality, throughput and profile counters. [Scores](scores.csv), [geometry](geometry.csv), [offsets](offsets.csv), [paired differences](paired.csv), [decision inputs](gates.csv) and [decisions](decision.csv) retain unrounded values.
* [Run identities and hashes](runs.csv), [timing](performance.csv), [per-chip XProf](profiles.csv), [trace diagnostics](trace-checks.csv), [profile audit](profile-audit.json) and [W&B verification](receipts.json) cover two smoke checks and fourteen full evaluations. The four PNGs per run show the monitor, the four-rank profile, the dashboard and the roofline. The two excluded grid launches are documented separately with their own captures and artifact links. Neither enters any estimate.
* [Aggregate report](study.json.gz), [independent numerical check](independent-check.json), [PDF rendering check](pdf-check.json) and [integrity manifest](SHA256SUMS). Verify a complete download with `sha256sum -c SHA256SUMS` from this folder.

## Interpretation

All comparisons reuse 2,019 development images in 2,010 scene groups. Crowded recall pools 8,489 eligible patch-mode components across 810 images. Bootstrap whole scenes in pairs 20,000 times with seed 42. Only the four contrasts flagged primary in paired.csv use the adjusted 98.75% intervals for decisions. The 95% intervals for the remaining comparisons are exploratory. The identical teacher selections across seeds check determinism. The fitted readouts differ.

Grid versus local tests the choice of position within a cell. Moving the offsets changes upper and lower scene context while preserving their histogram. The graph ceiling uses target labels and cannot predict deployment behavior. Scoring time includes input processing, independent checks and output writes. Rank captures use a separate prepared window. No latency, training or unseen-data improvement follows from this development replay. No official validation data, COCO-Stuff or TextAware training examples enter the study.

Only aggregate evidence is provided. Licensed inputs, labels, per-image arrays, fitted weights and credentials remain private. Artifact links require project access.
