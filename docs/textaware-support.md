# Is the decoder responding to the selected sites or to their order?

## Why this test

In [the frozen caption replay](https://github.com/engichang1467/softwhere/pull/60#issuecomment-7921860286), changing the ordered site list changed 55 and 51 normalized responses out of 128 for C, but no native color answer was correct. A changed prediction alone says little about the mechanism. [Faithful and plausible visual grounding](https://aclanthology.org/2023.findings-emnlp.206/) motivates separate interventions and localization metrics. [Winoground](https://arxiv.org/abs/2204.03162) motivates hard paired alternatives. These studies do not validate this selector or this score.

Run only on failure to establish useful routing in the [localized development comparison](https://github.com/engichang1467/softwhere/pull/61). The [systems comparison](https://github.com/engichang1467/softwhere/pull/62) goes first. This is an exploratory diagnostic with frozen weights and zero optimization steps. It cannot unlock any scaling gate.

## Locked population and estimand

Use the original 64 twice-screened color pairs from ADE20K **training**. The ordered manifest SHA-256 is `4ea9ef758fc1d7823ea81bc45b7d55ac667eaa9e31f9aa86e68b7bc86735d532`. No relation panel, official validation, COCO or confirmation examples. Use LA, LC and LX from localized update 128, separately at seeds 42 and 43, in the same order as training. Restore all six with the original model, crop, tokenizer, teacher and checkpoint checks. Keep 72 sites, four maps, distance two, the same MLP, Qwen3-1.7B weights and frozen DINOv2 encoder, BF16 forward and FP32 log-softmax.

For each image, the questions have different correct color strings. For each recipient, score both its true answer and the other region's answer under **the same recipient prompt**. Sum the autoregressive log probabilities of all answer tokens including the first and excluding EOS. Do not feed either reference to the selector. Use the margin in nats, true score minus alternative score. The pair reverses the two labels so an additive answer-only bias cancels in its mean. This does not control question-specific language priors. Retain all ties, identical ordered layouts and identical site sets.

| Code | Site assignment | Decoder order |
|---|---|---|
| MN | Recipient question | Native |
| SN | Other question | Native |
| MR | Recipient question | Ascending flat patch ID |
| SR | Other question | Ascending flat patch ID |
| T | Text only | No image marker |

Keep the recipient's prompt, crop and low-resolution prefix fixed in the visual arms. Swap before extraction. Reorder **after** extraction and projection so the same embedding values occupy new decoder positions. Verify the inverse permutation exactly. Require all 72 native IDs, native true-answer scores and token lengths to match the earlier replay. Check the text-only reference against the same checkpoint. LA must be invariant to swapping under both orders. LX received donor selector prompts in training only. All inference uses recipient questions before any intervention.

## Analysis fixed before scoring

First take the mean over the two recipient questions in each image. Share 20,000 whole-image bootstrap draws with random seed 42 across all conditions, checkpoints and both training seeds. Do not pool the two fits.

| Contrast on margins | Interpretation |
|---|---|
| N = MN − SN | Native matched advantage |
| S = MR − SR | Matched advantage after imposing a common order rule |
| O = N − S | Dependence of that contrast on the choice of ordering rule |
| V = MR − T | Visual lift relative to the text-only prompt |

The four primary contrasts are S for LC and S for LC minus S for LX, in each seed. Report two-sided 98.75% Bonferroni intervals and nominal 95% intervals. Pursue a support-specific mechanism only if all four adjusted lower bounds exceed zero. Report other effects descriptively, with wins and ties in 128 questions per checkpoint, set and order changes and mean Jaccard. If the result is mixed, inspect those limitations before adding training or increasing compute.

This design fixes the **ordering rule**. Absolute positions can still vary. Different sets can move a shared patch to a different slot. The extractor still contextualizes the selected tokens with one another and with the scene. Sorting can produce an unfamiliar presentation. A positive margin can coexist with incorrect free answers. No contrast here proves object mediation, generalization, serving speed or an accuracy gain.

## Resource and evidence boundaries

One existing four-chip host under the study lock. Split image indices round-robin into four shards of 16 and verify every shard. Keep all per-example scores, labels, IDs and image paths private. Report elapsed scoring time separately from any synchronized profiles. In a separate job, profile two true-answer reference scores per rank on that rank’s first matched, rasterized pair. Prepare the prompt and media once outside the timed markers. Verify all three warmup and five synchronized active repetitions against the unprofiled score. These measurements include reference tokenization and score readback. They exclude extraction, greedy generation and serving overhead. Publish checkpoint digests, aggregate estimates, all figures, W&B readback, XProf files, limitations and any failed attempts. Keep the independent panel sealed.

## Reproduction

Check out this branch and use the locked TPU environment from the localized study with `PILOT`, `DATA`, `CACHE`, `TEACHER`, `OFFLINE`, `STUDY_LOCK`, `MONITOR_PANE`, `PY`, `TORCHRUN` and the separate CPU interpreter `CPU`. Use the localized output as `LOCALIZED` and a fresh private scratch directory as `SUPPORT`. The input and output directories contain private data. Keep the receipt tree and source checkpoints immutable.

Run only after reviewing both preceding studies and verifying that the eight development tests did not all clear. Each call takes the existing exclusive study lock. Stop on the first failure. No concurrent TPU jobs.

```bash
set -euo pipefail
umask 077
export PYTHONPATH="$PWD:$PWD/lookwhere"
for mode in score profile; do
    for tag in LA42 LC42 LX42 LX43 LC43 LA43; do
        bash tpu/run_textaware_support.sh "$tag" "$mode"
    done
done
export SOFTWHERE_BACKEND=cpu TORCH_DEVICE_BACKEND_AUTOLOAD=0 TPU_VISIBLE_CHIPS=""
"$CPU" -m tools.report_textaware_support --jobs "$SUPPORT/score" \
    --earlier "$LOCALIZED/main1" --receipts "$LOCALIZED/receipts" \
    --manifest "$OFFLINE/private/locked/color.jsonl" --pilot "$PILOT" \
    --output "$SUPPORT/summary.json"
"$CPU" -m tools.plot_textaware_support "$SUPPORT/summary.json" --output "$SUPPORT/figures"
for tag in LA42 LC42 LX42 LX43 LC43 LA43; do
    "$PY" -m tools.textaware_profile_figures "$SUPPORT/profile/$tag" \
        --arm "${tag:0:2}" --seed "${tag:2:2}" --output "$SUPPORT/figxp/$tag" --plot-data
done
```
