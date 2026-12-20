# PR 55 · Choosing one of five saved outputs from patch positions alone

This is an exploratory follow-up to the label-assisted feasibility calculation. This protocol fixes choices before this analysis, after the main results and previous analyses were known. It does not change any registered test or acceptance gate. No new model run, fitting, accelerator work, data partition or supervision.

## Question and unit

Can positions alone make a more useful choice than assigning the same arm frequencies independently of the image? Use the same authenticated ADE20K calibration rows and all seeds in PR 55. There are 2,019 images in 2,010 linked scenes per seed. For each image in each seed choose one whole saved prediction, never individual pixels or patches. The candidates in default tie order are the task-only control, frozen exchange, frozen replay, live exchange and live replay. Each has 72 distinct sites on a 37 by 37 grid. The original untouched head and the grid serve as references. No arm is fitted, discarded or weighted based on these results.

## Decisions

1. Retain is the main diagnostic. Pick the arm sharing most distinct sites with the initial selector.
2. Medoid picks the arm with the largest sum of pairwise site intersection sizes against the four other arms.
3. Spread picks the arm minimizing the sum over all 1,369 locations of squared ordinary Euclidean distance to the nearest selected site. No wrapping, weights, masks, scores or image content.

Use lower arm index for equal scores. Count tied rows, enumerate all 120 global tie orders for each rule and report the range of the contrasts. Never select a tie order for performance. Check scores independently, including all distances. Hash each primary decision vector in seed-42 image order before reducing any outcome by the chosen arm. The decision functions receive only layouts. The input verifier also checks the original outcome totals. No additional use of the reference labels is allowed in making decisions.

## Metrics and comparisons

Use the mean of pooled intersection over pooled union across 150 classes in percent. Compute crowded recall as pooled hits over 8,489 eligible components in the 810 images with at least six components, in percent. Compute differences in percentage points. Give raw effects against grid and initial selector. Check whether the same rule clears grid mIoU and stays within 0.50 points of initial crowded recall in both seeds as a descriptive comparison with the earlier arithmetic witness. The label-assisted assignment shared one choice across both seeds and linked scenes. These per-seed rules have the looser per-image choice, so that earlier witness is not a bound on them.

Neutral assignment shuffles the selected arms uniformly across all images, conditional on their frequency. Compute mIoU from expected pooled counts, weighting each arm's entire class intersection and union by its fraction of choices. This is a ratio of expectations, not a mean over random mIoUs. The corresponding expected crowded hits are the sum of the same fractions times total arm hits. The question concerns matching choices to images, distinct from simply using more of a generally strong arm. Compare each rule to this frequency-matched reference. Retain is of interest for crowded recall. Medoid and spread probe consensus and uniform coverage.

## Uncertainty and scope

For each of 20,000 PCG64(42) percentile resamples, draw 2,010 whole scenes with replacement, retaining every linked row and using the same draws across methods and seeds. Recompute both the choices' pooled totals and neutral fractions using the resampled images. Average over common positive-union classes within each draw and record incomplete-support draw counts. Report paired nominal 95% intervals and Bonferroni intervals over all 12 rule by metric by seed contrasts. Report two-sided linear quantiles. Count agreement of selected arm names between seeds descriptively. No inference over new training seeds, no claim of independent confirmation.

Do not train a router or optimize thresholds. These retrospective rules require candidate layouts from multiple models. They offer no inference speed evidence and cannot gain promotion. No official ADE20K validation images or COCO-Stuff. Publish aggregate evidence and code only.
