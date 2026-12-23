# Do localized questions teach the selector to route visual evidence?

This is a development test of the TextAware query-conditioning hypothesis. Run only after the [eight-checkpoint replay](https://github.com/engichang1467/softwhere/pull/60) if either seed lacks a positive matched-selection gain in target hits or exact answers. The caption pilots stopped after 128 updates. The intervention changes the mix of supervision at that exposure. It does not finish any of the 2,000-update schedules.

## Hypothesis and disambiguating control

Short caption prompts may reward generic image descriptions without teaching the selector which region matters. If supervised localized answers teach routing, matching the selector to the recipient question should improve **both** target hits and answers, including when we swap only the selected sites at inference. The [HINT study](https://openaccess.thecvf.com/content_ICCV_2019/html/Selvaraju_Taking_a_HINT_Leveraging_Explanations_to_Make_Vision_and_Language_ICCV_2019_paper.html) and [counterfactual VQA work](https://openaccess.thecvf.com/content_CVPR_2020/html/Chen_Counterfactual_Samples_Synthesizing_for_Robust_Visual_Question_Answering_CVPR_2020_paper.html) motivate testing the grounding mechanism directly. We do not train on masks or target coordinates in this test.

| Code | Stage 2 data | Selector prompt on localized images | Decoder |
|---|---|---|---|
| A | Original captions, archived | Image only | Recipient |
| C | Original captions, archived | No localized inputs | Recipient |
| LA | Three caption batches per localized batch | Image only | Recipient |
| LC | Same mixed order | Recipient | Recipient |
| LX | Same mixed order | Other question on this image | Recipient |

The original [caption controls](https://github.com/engichang1467/softwhere/pull/59#issuecomment-7918092376) are historical. Use the existing replay records without repeating or selecting favorable baselines. Only LX receives the donor prompt during localized training. Every caption keeps the original input. The prompt-only selector path cannot see the answer. At inference, LX also receives its own question and is tested with a patch swap. LA uses the unconditioned architecture. LC and LX must start with identical trainable tensors and optimizer settings within each seed. Record initialization and sample-order digests. Test the same Stage 1 source, first-update checkpoint recovery, prompt-only tokens, clipping, answer-only gradient paths, nonfinite values, patch validity and one complete four-rank history per arm. Check every input before training. Stop on any mismatch.

## Locked data and exposure

Use the [frozen development split](https://github.com/engichang1467/softwhere/pull/60#issuecomment-7920577186). It excludes the smoke scenes and known caption duplicates, enforces separate ADE scene groups and requires two automated reviews. These are generated development pairs. No independent human review is implied. The original vision studies had access to training images. Do not use official ADE validation, COCO-Stuff or a future confirmation set.

| Manifest | Paired scenes | SHA-256 |
|---|---:|---|
| fit-color | 117 | `7a37ec945b5cf779355ec4868cc6a1dd0ba15b58eabc2e6e6a277aa71c380b71` |
| fit-relation | 115 | `4585350e543bdc35c11a804410d2ccc335beda23e3f736a07910ff2a34a0d11b` |
| color | 64 | `4ea9ef758fc1d7823ea81bc45b7d55ac667eaa9e31f9aa86e68b7bc86735d532` |
| relation | 16 | `a56cf15fa69a0129c75fe362f4c83b97e7342b569deb62ab098af5aa78eb16f9` |

Within each seed, keep the original first-epoch caption order and replace microbatches 4, 8, 12 and so on with two images, each with both questions. Shuffle paired fit images at every full pass. A global update has 192 captions and 64 localized examples. Over 128 updates each new arm consumes 24,576 captions and 8,192 localized examples from 464 unique localized questions. Each localized question is repeated 17 or 18 times. These repetitions do not create extra independent images. This mix can teach answer formatting or class priors. Test both explanations.

- Use one four-chip v6e host. Acquire the project study lock. Seed 42 runs LA, LC, LX. Seed 43 reverses that order. Always start from the seed's completed 600-update selector with fresh Stage 2 initialization.
- Match the frozen Qwen3-1.7B revision, sparse DINOv2, 518-pixel center crop, question-conditioned or image-only four-map selector and MLP connector. Use K72, D2, max aggregation, fixed 128 text slots, four examples per global microbatch, 64 accumulation steps and 256 examples per update.
- Optimize answer CE plus spatial KL with unit weights. Keep AdamW, LR 0.0001, 3% warmup on the 2,000-update horizon, cosine decay, 1% LR floor, no weight decay, clipping at 1 and existing BF16 autocast. Use the same loss normalization as the caption pilot. Record non-ignored label tokens, per-source losses, pre-clip norms, throughput and answer-only gradients. Stop at update 1 for a cold restore, then at 128. Save every 32 updates.
- Profile separately after checkpointing. Replay three warmup and five synchronized active mixed forward/backward microbatches, including two active localized batches, with no optimizer updates. Distinguish training wall time from synchronized markers, memory and duty cycle.

## Estimands and decisions

On the 64 color images compare **LC with LA** and **LC with its own swapped layout**, for target-hit rate and normalized exact greedy accuracy, separately by seed. Within a swap, keep image, question, reference, low-resolution prefix and decoder fixed. Replace only the ordered sites. Score unchanged layouts, and count blank answers as failures. Use the identical 16-token maximum, K72, question-only and full-raster controls. Report likelihood and layout sensitivity as secondary analyses.

Use 20,000 paired whole-image bootstrap draws with seed 42 shared across all arms. Report nominal 95% and two-sided 99.375% limits for the eight primary comparisons. A useful routing result requires positive effects in all eight cells plus evidence of specificity against LX. Reserve strong statistical claims for the independently powered, fresh and fully trained study. An observed zero-discordance interval cannot establish equivalence. Do not pool seeds or treat the 16 separate relation pairs as additional color examples. Keep LC versus LX, historical comparisons and changes in swap effects secondary.

If both LA and LC improve while swaps leave exact answers unchanged, report improved answering without demonstrated routing. If swaps change answers without a consistent advantage, distinguish sensitivity from utility. If layouts barely change, investigate whether the conditioning signal reaches the selected support before adding more caption steps. Do not scale the gated arms, the schedule, vLLM serving or reinforcement learning merely because caption loss falls.

## Reproduce on one four-chip TPU host

Use the same offline teacher cache, original pilot, LLaVA directory, locked manifests and monitored tmux pane as [the offline replay](textaware-offline.md). Set `PILOT`, `CACHE`, `TEACHER`, `DATA`, `CPU`, `OFFLINE`, `TRIALS_ROOT`, `STUDY_LOCK` and `MONITOR_PANE`. Keep the data and receipt directories private. Run the CPU preflight first. Every training and replay command must finish and pass its receipt check before continuing.

```bash
set -euo pipefail
umask 077
export PYTHONPATH="$PWD:$PWD/lookwhere" HF_HUB_OFFLINE=1
cpu=(env SOFTWHERE_BACKEND=cpu TORCH_DEVICE_BACKEND_AUTOLOAD=0 TPU_VISIBLE_CHIPS="" OMP_NUM_THREADS=1 "$CPU")
"${cpu[@]}" -m tools.check_textaware_region_input \
    --pilot "$PILOT" --panels "$OFFLINE/private/locked" --root "$OFFLINE/private/ade" \
    --captions "$DATA" --cache-dir "$CACHE" --lookwhere-checkpoint "$TEACHER" \
    --output "$TRIALS_ROOT/fits" --preflight "$TRIALS_ROOT/preflight"
tags=(LA42 LC42 LX42 LX43 LC43 LA43)
for tag in "${tags[@]}"; do
    bash tpu/run_textaware_regions.sh "$tag" fit 1
    bash tpu/run_textaware_regions.sh "$tag" smoke 1
    bash tpu/run_textaware_regions.sh "$tag" fit 128
done
for mode in color relation profile; do
    for tag in "${tags[@]}"; do
        bash tpu/run_textaware_regions.sh "$tag" "$mode" 128
    done
done
```
