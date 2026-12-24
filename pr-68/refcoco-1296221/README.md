# RefCOCO UNC K72 • PR 68 CUDA snapshot

These pages reproduce the [published tables](https://github.com/engichang1467/softwhere/blob/129622197be88a2508ed7be2cde5906f4a9ce914/docs/textaware-refcoco-pilot.md).
Only update 128 has paired development outcomes. At the December 24 cutoff,
six of ten fits had finished training. Official validation and tests were
reported sealed. No model, original checkpoint, private prediction, W&B run
or XProf trace was accessed to build these figures.

## Reading the tables

- A and B select from the image alone. C and D use the recipient expression.
  A, C and X use an MLP. B and D use gated cross-attention. X used the donor
  expression for training and the recipient for matched evaluation.
- Development means weight images equally after averaging recipients within
  each image. The 506,800 records span ten checkpoints and five conditions.
  There are 1,538 images, 5,068 pairs and 10,136 recipient expressions.
- effects.csv preserves the published deltas and two-sided intervals in
  percentage points. Each connector has four tests. Planning counts are
  estimates for a five-point effect per contrast. No bootstrap was repeated.
  controls.csv preserves the reported donor and raster contrasts.
- The two difference CSVs use displayed means. Percentages become percentage
  points when subtracted. Fraction differences retain fraction units unless
  marked pp. Five comparisons differ by 0.01 pp after rounding. The signed
  discrepancies in reported.json subtract reconstructed from reported values.
- The first training table covers 128 updates. The snapshot uses last-50
  training means at each recorded step. Blank fields mean unavailable or
  inapplicable. The first and second phases used different precision recipes.
  The documentation reports source revisions, without verifying local changes.

## Interpretation and transcription checks

One primary estimate was positive (43/C-swap, +0.13 pp). Zero of four
adjusted lower bounds were positive. Both gated D-minus-B estimates favored D.
Neither gated swap interval excluded zero. Text-only performance suggests a
possible shortcut, but the text-only prompt also removes the image marker.
The adapter's causal contribution remains unresolved. The table gives
text-only accuracy, which alone cannot verify the separate claim about
invalid text-only boxes. A decode reaching its token limit may include
a natural stop on the last token.

A high one-site box hit rate does not demonstrate usable spatial evidence.
For individual equal-size layouts the replaced fraction is (1−J)/(1+J).
The published mean Jaccard J cannot recover the average replaced fraction.

Seed 42 CE changed ordering only for C versus A. D was already below B at 128
(1.3381 versus 1.3467). Later gate values cannot isolate a precision effect
without a matched continuation. No update-2,000 localization metric is inferred.

## Reproduction

Use the same rendering environment and the Markdown at revision 129622197be88a2508ed7be2cde5906f4a9ce914.
Run `python -m tools.report_refcoco_pilot --output NEW` from the checkout
containing the renderer. If the document has changed, provide the original via
`--source SNAPSHOT`. Use `--verify NEW` to rebuild in memory and compare every
byte. File hashes cover all exports except SHA256SUMS itself. The digest
inventory authenticates the Markdown and identifies the reported inputs.
The original input files have not been independently rehashed.

wandb_summary.json contains offline scalar values for an aggregate report.
No upload or original-run verification is implied. Each PNG is also one PDF
page, in manifest order.
