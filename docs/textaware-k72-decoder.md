# TextAware K72 decoder reproducibility

## Experiment 5 and the decision before training

[The physical budget study](https://github.com/engichang1467/softwhere/pull/71#issuecomment-8040637711) found sign changes on a deterministic 32-photo subset. Those inputs overlap the present study and do not supply an independent confirmation. This registration precedes the full comparison. It asks whether fixed-cache generation changes the estimated value of selecting patches for the intended expression. Preserve the unpadded singleton decoder as reference. No parameter updates, production default changes or official validation and test images belong to this study.

### Inputs and endpoints

Use the #71 source at `7d262bbef5d180a8e9ff75a27f5cdebb8d4bd94c`, including its RefCOCO UNC development split, K72 score registration, batch order, visual preparation, box codec and update-128 pilot weights. Resolve fingerprints for every input before scoring. The original TPU reruns of the gated reader and the recovered MLP reader have different histories. Estimate effects within a checkpoint. Keep the historical CUDA results separate.

| Seed | Arm | Checkpoint SHA-256 |
| --- | --- | --- |
| 42 | C | `2557bb3d4043cd55a559bd0498a73b49cd95b6ece0c3da53953beabfa42bc85d` |
| 42 | D | `52c180eca7fbb4ff33b9bb65372d00fb6376394bafbf3fb49255f386c5c95ab5` |
| 43 | C | `c4a4aa05ab8d500ba5d267bce9f2639ec0fed3fc8133ecda267a6138b1c72501` |
| 43 | D | `1639ff39699e40d8c38b3dd06f8d04714347d4213916a613f68e4f33b22485fa` |

- **C** uses a conditioned selector and MLP connector. **D** uses a conditioned selector and gated cross-attention. Keep the Qwen3-1.7B and ViT-B/14 settings, four maps, 18 sites per map and distance 2. Restore the checkpoint's precision policy. Validate 72 physical sites and the original recipient and donor order.
- Each of 1,538 photos contributes every eligible pair, 5,068 pairs in total. Use both directions, 10,136 recipients per condition. A matched answer and its swapped control share the same photo and expression. Only the selection comes from the other expression on the same photo. Share the prepared visual tensor for each scalar and fixed comparison.
- **Scalar** runs greedy singleton generation without padding or a cache. **Fixed** uses the original batch layout of 64 pairs per rank, including its companions and tail padding, 128 prompt positions and a static cache. Greedy decoding has the same stop tokens, suppression rules and 24-token limit. Exclude repeated padding rows. Retain invalid boxes as errors. Count stopping at token 24 both as stopping and reaching the cap.
- Run one four-rank workload on a single v6e-4 host. Score both conditions independently for four fits. Require 81,088 paired comparisons, or 162,176 generated answers. Verify each receipt and compare fresh fixed outputs to the saved #71 correctness, box validity and overlap for the same directed recipients. Distinguish token parity from agreement in aggregate. Report any drift instead of replacing either observation. Use private, digest-bound atomic batch checkpoints and an explicit compatible resume.

### Primary inference

1. Score a prediction as correct at box IoU ≥ 0.5. Average the two directions of each pair and then all pairs in each photo. Give every photo the same weight, including those with invalid outputs.
2. Within each fit and decoder, calculate the matched minus swapped accuracy in percentage points. The primary contrast is **fixed effect minus scalar effect** on the same photograph. Report all four fits even if results disagree. Never pool seeds or count questions as independent samples.
3. Resample 1,538 whole photos with replacement 20,000 times using NumPy's default generator and seed 42. Reuse every draw across both conditions, both decoders and all checkpoints. Compute two-sided 95% and Bonferroni 98.75% percentile intervals. The simultaneous 95% family covers the four primary changes. Secondary intervals are descriptive.
4. Require all four adjusted intervals strictly inside **±0.25 percentage points** for practical stability. This conservative design choice limits a decoder shift to half a 0.50-point effect of interest. Report the ±0.50-point sensitivity analysis separately and the smallest supported margin. Intervals entirely beyond the tolerance indicate material drift. Intervals touching or crossing a boundary leave equivalence unresolved. Statistical non-significance alone cannot establish equivalence.
5. Reserve exact parity for equality of all emitted tokens through the first stop. Report token, stopping, limit, parsed box, validity, IoU and correctness differences, gains and losses, first differing positions and sign changes. Exact token parity, practical stability and usefulness of selection are separate claims. Report evidence against each when appropriate.

### Diagnosing divergence

Use a separate bounded panel drawn in advance from the first original batch per rank, covering both conditions and all four fits. Use the first eligible recipient per rank as the fixed probe and report its coverage. Additional divergence-selected probes, if needed, are exploratory. Hold the generated prefix fixed when comparing next-token logits. Inspect the first disagreement before interpreting later trajectory changes.

Bridge ordinary generation to a manual full-prefix call, then vary padding, batch shape and cache use individually where supported. Preserve logical token positions, visible keys, visual markers, EOS, logit suppression and batch neighbors. Record winning margins and masked or inactive positions. Where possible test a fresh-cache replay or an alternative order to detect interactions. The cache path may also change attention shape. A first differing link in a chain does not prove a unique cause. Check [batch numerics](https://docs.pytorch.org/docs/2.16/notes/numerical_accuracy.html) and [cache semantics](https://huggingface.co/docs/transformers/cache_explanation) against the installed implementation. Do not infer a TPU defect from other backends.

### Reader diagnostics and reporting

Review pre-clip norms across the four independent gated reruns, threshold, implied scale and time course. Post-update answer probes and the pre-clip accumulated loss gradients differ in timing and objective. Frequent clipping by itself cannot establish gradient starvation. Compare the [wrong-image and pathway controls](https://github.com/engichang1467/softwhere/pull/70#issuecomment-8082299759) against matched inputs separately from within-photo selection. Make the decoder used for each comparison explicit.

Profile representative scalar and fixed calls separately from scoring with three warmups and five active steps. Disclose startup overhead, incomplete traces and sampling limitations. Keep raw photos, private inputs, model outputs and checkpoints out of Git and public artifacts. Back up private evidence to EigenExos7E10. Publish the tested commits, commands, counts, paired intervals, diagnostics, failures, all reviewed figures, W&B readbacks and downloadable XProf evidence in the PR discussion.

**No scale-up in this PR.** Resolve implementation defects or uncertainty about the decoder before relying on the accelerated path. A larger study would additionally require reproducibly positive scalar evidence across both seeds and independent visual dependence, followed by confirmation on unseen data. A negative or inconclusive result is a valid outcome.
