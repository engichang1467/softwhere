# Do the frozen Qwen3-4B readers use patch content?

**Issues #130 and #80 · Experiment 5 engineering diagnostic · No model updates**

The [PR #138 terminal checks](https://github.com/engichang1467/softwhere/pull/138#issuecomment-8280329922) demonstrated correct formatting and replay parity on six prompts from one photo. This study tests whether changing visual information changes which object is localized. This is a new engineering comparison, independent of the missing historical PR #104 adapter.

## Population and controls

Use the exact [PR #136 engineering fixture](https://github.com/engichang1467/softwhere/pull/136#issuecomment-8274115491) of 32 previously used photographs, 205 expressions and 74 targets. Keep all expressions. The 85 recorded pairs and their 34 zero-overlap pairs are different denominators. Never promote these photographs into development or confirmation panels. No new photographs or external labeling. No protected fit, pilot, confirmation or transfer scoring.

Freeze B42 and B43 at update 128 with independently pinned checkpoints, pointers, frozen image-only selector heads and the original backbone. Use unpadded scalar greedy generation, batch one per rank, 24-token cap and no text KV cache. Use the same text, raster order and marker within a comparison. Keep loss, optimizer and training paths unreachable.

| Arm | Intervention |
|---|---|
| A | Native K72 recipient patches and recipient prefix |
| B | Donor content at the same recipient sites, recipient prefix |
| C | Recipient content at the same sites, donor prefix |
| D | Donor content at the same sites, donor prefix |
| E | Historical teacher K68 plus four seeded random unused full sites |
| F | Identical K68 plus four reference-assisted sites from the PR #136 coverage ranking |
| G | Replace high-resolution evidence with the upscaled recipient preview at A sites while retaining its prefix |
| H | Bypass both inserted visual residuals, with the same text and marker |

Freeze reciprocal donors by exact layout without model outputs. Restrict A/B/C/D contrasts to identical eligible endpoints and disclose odd remainders or missing donors. Do not manufacture donors by relaxing the layout rule. Keep E/F separate from native A. No target-dependent choice in A, B, C, D, E, G or H. F is a label-assisted upper bound.

## Measurements and inference

- Primary descriptive contrasts per reader are A minus B with prefix fixed, F minus E with common core, A minus G for original detail and A minus H for visual pathway dependence. Also report C, D and the factorial interaction. No early exclusion for validity, saturation or adverse effects.
- Report frame validity, mean IoU and IoU at least 0.5, counting invalid predictions as zero. Separate reference-minus-foil log probability for prespecified unambiguous pairs, output repetition, gate magnitudes and visual-pathway diagnostics. Report the denominator with every contrast and average within photos before comparing. Use paired whole-photo resampling or intact reciprocal donor blocks, 10,000 resamples with seed 42 for descriptive 95% intervals. No claim of independent confirmation.
- Measure wall time, synchronized unprofiled batch-one latency, per-chip HBM and utilization on one four-chip v6e host. Keep profiling separate with three warmup and five active steps. Publish reviewed aggregate W&B and XProf evidence with every figure. No prompts, predictions, source images, masks or credentials in uploaded artifacts.
- Stop on a mismatch of reader pins, frozen tensors, roster, layout, replay invariants or invalid instrumentation. Keep attempted runs visible. No scope expansion and no training after a successful diagnostic. Issue #80 requires an independent 1,600-block panel and four positive bounds. Issue #76 remains separately blocked.
