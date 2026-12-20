# Do the dense and spatial effects of live credit occur on the same images?

This is an exploratory decomposition of PR55. The main estimates and
earlier diagnostics are known. This protocol fixes the partitions, contrasts
and checks before examining these allocations. The registered result is
unchanged. Reuse the original 2,019 development images, both seeds and all
eight saved policies including all five fitted arms. No new inference,
model calls, accelerator use, data staging, training, hyperparameter
selection or holdout access. Every input comes from the receipts used by
the original PR55 report and is processed offline on the same host.

## Fixed grouping

Before considering policy-dependent metrics, group the images by the
number of distinct eligible patch-grid components in the fixed labels.
Use the two thresholds already used for coverage metrics. This produces
three disjoint groups with 0–2, 3–5 and 6 or more components respectively.
They include 663, 546 and 810 images. Eligibility is the previously defined
3–25 cell convention, and the crowded group has 8,489 components.
The pooled panel has 488,668,796 valid pixels. These components are
regions in a label grid. One physical object may have multiple regions.

## Score and pair definitions

For each of 150 classes sum pixel intersection and union across the
selected predictions before dividing. Use the same macro-average over
classes with nonzero union as the original study, independently for every
policy, subset and bootstrap draw. Report percentages. Never weight an
average of subgroup mIoUs by subgroup size to reconstruct full mIoU.

Compute the following differences in percentage points for both seeds.

* Live replay minus live exchange.
* Frozen-pair replay minus frozen-pair exchange.
* The interaction of refresh and replay, defined as live minus frozen
  for the two differences above, paired within each resample.
* Live replay minus task-only training, untouched initialization, uniform
  grid and matched LookWhere D2 in turn.

Only the first three relate directly to the registered mechanism tests.
All new group effects are descriptive. The original decision is unchanged.

## Full metric decomposition

For each pair, begin with all base predictions. Substitute the candidate's
counts for each subset of the three fixed groups. The eight cases are fully
defined by observed pixel intersections and unions. No model runs on a
mixed input. This is a mathematical allocation and does not describe
an inference-time routing policy.

For each group, average its contribution to full mIoU when substituted
next across all six orders of replacement. Equivalently weight a subset of
the other two groups by 1/3 when empty, 1/6 for each singleton and 1/3
when both are present. Check results by independent enumeration. Sum to the
original full mIoU gap at observed counts and on every paired draw. Also
report the standalone subgroup scores with denominators explicit. Their
difference can have a different sign from the group's contribution.

Use the same 20,000 linked-scene paired bootstrap draws within each
seed with PCG64 seed 42, sampling 2,010 scene groups with replacement.
Keep linked images together even if they fall in different groups.
Recompute macro-averages, all allocations and the paired interaction
within each draw. Display nominal two-sided 95% percentile intervals.
Also retain 98.75% intervals for checking the original primary endpoints.
The latter do not give family-wise coverage across the new diagnostics.
Do not pool seeds or treat hypothetical policies as replications.

## Spatial overlap and arithmetic sensitivity

Use a second decomposition at full support, holding the active class set
fixed and requiring the same support for each endpoint. For each class
write the full totals as I and U for the candidate A and comparator B.
For an image or subset use its signed changes dI and dU. Attribute

    0.5 dI (1/U_A + 1/U_B) - 0.5 dU (I_A + I_B)/(U_A U_B)

then average over the common active classes and multiply by 100. This
symmetric split of a ratio change sums exactly to the full gap. Compare
with grouped replacement. The second decomposition is a sensitivity
analysis because intermediate ratio allocations are not unique.

Within crowded images alone, report how many changed predictions on
more, fewer, or the same number of correct pixels. Split these counts
by four mutually exclusive kinds of component change. Compare more hits,
fewer hits, equal totals with a different hit set, and identical hit sets.
A hit counts at most once for each component even when several selected
tokens visit it. Report distinct gains and losses, net pixels, valid
support and symmetric contributions. Verify all margins. The classification
of these images by hit changes depends on the fitted selectors. It cannot
establish what changing coverage alone would do. Changes on the same image
need not concern the same object or the same pixels.

## Interpretation

Questions concern whether dense mIoU moves chiefly on crowded scenes,
whether its direction differs elsewhere, and whether a tradeoff remains
visible at image level. Differences across estimands should be reported
even when signs disagree. A lower-dimensional diagnostic cannot replace the
primary comparison, confer statistical independence on reused data or
demonstrate the accuracy and latency advantage required for promotion.
