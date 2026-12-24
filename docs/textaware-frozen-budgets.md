# Does selecting fewer patches make the choice matter?

The [RefCOCO pilot](textaware-refcoco-pilot.md) found that image-only selection at K72 already touched nearly every paired target. This study separates physical sparsity from training at a different budget.

## Frozen protocol

Keep the training identity at K72. Restore the same checkpoint in each arm and seed. Verify native K72 against replay before evaluating smaller budgets. On the same development images recompute maps, NMS and spatial features with four maps, D2 and 4, 8 or 18 sites per map for K16, K32 or K72. Require exactly K distinct in-range IDs and verify sequence length. Truncating the K72 vector is invalid.

Use K16 as the primary scarcity diagnostic, K32 as sensitivity and K72 as the reference. For seeds 42 and 43 compare A, C, X and gated B, D. Preserve matched and swapped sites under the same expression, raster ordering controls and text-only checks. Changing the MLP input length can change language positions. Estimate the matched-minus-swapped contrast within each K and its paired difference between K16 and K72.

Report IoU ≥ 0.5 accuracy, invalid and truncated outputs, mean IoU, padding fraction, target and donor hits, overlap and target size from original annotations. Include both recipients. Define strata before scoring. Validate all image identities and quotas. Pair whole images across arms, conditions, seeds and budgets for 20,000 bootstrap draws with seed 42. Label reduced samples and newly trained TPU models independently from the original CUDA pilot.

## Interpretation

A change in geometry alone is insufficient evidence of useful question conditioning. Check whether keeping the right sites improves the decoded answer and whether the result survives donor, image-only and ordering controls. If predictions ignore the image, prioritize [the reader intervention](textaware-visual-pathways.md). Keep validation and test data sealed. This is exploratory transfer at inference time. A positive result would require fresh matched training and independent confirmation before changing defaults.
