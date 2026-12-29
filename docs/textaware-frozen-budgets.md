# Does selecting fewer patches make the choice matter?

The [RefCOCO pilot](textaware-refcoco-pilot.md) found that image-only selection at K72 already touched nearly every paired target. This study separates physical sparsity from training at a different budget.

## Frozen protocol

Keep the training identity at K72. Restore the same checkpoint in each arm and seed. Verify native K72 against replay before evaluating smaller budgets. On the same development images recompute maps, NMS and spatial features with four maps, D2 and 4, 8 or 18 sites per map for K16, K32 or K72. Require exactly K distinct in-range IDs and verify sequence length. Truncating the K72 vector is invalid.

Use K16 as the primary scarcity diagnostic, K32 as sensitivity and K72 as the reference. For seeds 42 and 43 compare A, C, X and gated B, D. Preserve matched and swapped sites under the same expression, raster ordering controls and text-only checks. Changing the MLP input length can change language positions. Estimate the matched-minus-swapped contrast within each K and its paired difference between K16 and K72.

Report IoU ≥ 0.5 accuracy, invalid and truncated outputs, mean IoU, padding fraction, target and donor hits, overlap and target size from original annotations. Include both recipients. Define strata before scoring. Validate all image identities and quotas. Pair whole images across arms, conditions, seeds and budgets for 20,000 bootstrap draws with seed 42. Label reduced samples and newly trained TPU models independently from the original CUDA pilot.

## Interpretation

A change in geometry alone is insufficient evidence of useful question conditioning. Check whether keeping the right sites improves the decoded answer and whether the result survives donor, image-only and ordering controls. If predictions ignore the image, prioritize [the reader intervention](textaware-visual-pathways.md). Keep validation and test data sealed. This is exploratory transfer at inference time. A positive result would require fresh matched training and independent confirmation before changing defaults.

## Fixed-shape sensitivity protocol

An engineering run on four ranks repeated a single pair. The static-cache decoder and scalar decoder emitted different coordinates for one of the two expressions. Both assigned the same IoU-threshold outcome on that pair. This observation rules out treating the two decoders as interchangeable.

Preserve the default exact scalar check. The optional `--decoder batched --scalar-shadow` protocol estimates a separate fixed-shape diagnostic. Use a common prompt width of 128, the same pairs per batch within each comparison and the same arms, budgets and recipients as above. Decide the batch size by memory safety and unprofiled speed before opening development scores. Keep one fixed batch shape for each physical K. Discard padding from all estimates. Freeze the first pair on every rank to record scalar disagreement for both matched and swapped conditions, including token, box, IoU and assignment changes. Check residual, site and image-only invariants independently. A separate broader scalar audit may quantify sensitivity. No scalar parity claim follows from this protocol.

Use `--parallel-score` to execute disjoint shards together on one host. Bind all settings to a private registration and verify resumed batches against that registration. Collect XProf in a separate invocation with the hardware counters isolated. Keep the strict training restart discrepancy and the previously published CUDA evidence separate from this evaluation.

The optional `--reuse-vision` path checks independent uncached preparation at every restore. Reuse requires identical source, donor role and ordered sites. Independently compute both question selections and the sham extraction. Recompute and validate each budget. Bind the helper code and options to the registration. Do not pool roots with different decoder settings.
