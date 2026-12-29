# Which visual evidence improves the decoded box?

This frozen-checkpoint diagnostic follows the [precision audit](textaware-precision-recovery.md). The CUDA report in [PR #68](https://github.com/engichang1467/softwhere/pull/68) found a gated D versus B gain with little change when sites were swapped. Its text-only prompt also changed the marker and token positions. That comparison alone cannot identify an attention effect.

## Intervention

Use image-only B and question-aware D at K72 for seeds 42 and 43. Keep the recipient expression, learned marker, decoder indices, prefix, output budget, model, checkpoint and prompt constant. Independently enable and disable the visual attention residual and the learned feed-forward residual. For each combination compare own sites, sites from the paired expression and a deterministic wrong image. Check the unmodified forward path first. Report text-only prompts separately.

Require an identity control with both residuals disabled. Validate that the marker and the number of decoder positions stay fixed. A change caused by language adaptation alone is insufficient. Measure decoded top-1 at IoU ≥ 0.5, IoU with invalid predictions scored zero, box validity and matched-minus-donor differences. Include teacher-forced margins as diagnostics where available.

## Decision

Freeze the model before inspecting interventions. Use paired development photos and preserve both directions of each eligible pair. Score recipients before averaging within images. Use 20,000 paired whole-photo draws with seed 42 for intervals and report the tested family. A subsample, a forced-answer score or a difference between two models cannot establish a selection benefit. Compare changes within the same model and verify both seeds. Reserve original validation and test images. If correct pixels fail even with a favorable layout, diagnose the visual reader before training a new selector.

Log hardware, model and checkpoint digests, exact counts, failures and any restricted runs. Keep profiling outside throughput timing. Raw photos, expressions, masks, private rows and credentials stay outside Git and public artifacts.

## Fixed-shape sensitivity protocol

An engineering run on four ranks repeated a single pair. The static-cache decoder and scalar decoder emitted different coordinates for one of the two expressions. Both assigned the same IoU-threshold outcome on that pair. This observation rules out treating the two decoders as interchangeable.

Preserve the default exact scalar check. The optional `--decoder batched --scalar-shadow` protocol estimates a separate fixed-shape diagnostic. Use a common prompt width of 128, the same pairs per batch within each comparison and the same arms, budgets and recipients as above. Decide the batch size by memory safety and unprofiled speed before opening development scores. Keep one fixed batch shape for each physical K. Discard padding from all estimates. Freeze the first pair on every rank to record scalar disagreement for both matched and swapped conditions, including token, box, IoU and assignment changes. Check residual, site and image-only invariants independently. A separate broader scalar audit may quantify sensitivity. No scalar parity claim follows from this protocol.

Use `--parallel-score` to execute disjoint shards together on one host. Bind all settings to a private registration and verify resumed batches against that registration. Collect XProf in a separate invocation with the hardware counters isolated. Keep the strict training restart discrepancy and the previously published CUDA evidence separate from this evaluation.
