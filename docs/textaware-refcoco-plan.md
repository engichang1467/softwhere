# Replace LLaVA-Pretrain with RefCOCO in TextAware

## Implementation status

The local pipeline now defaults to RefCOCO. See the [run instructions](../README.md#prepare-the-inputs) for preparation, resuming and scoring. The design below records the original experiment plan. The CPU checks exercise the pipeline at a much smaller budget than the proposed TPU pilot.

### Local input audit

The [pinned UNC archive](https://web.archive.org/web/20220413011718id_/https://bvisionweb1.cs.unc.edu/licheng/referit/data/refcoco.zip) contains 50,000 references on 19,994 photos. The byte check found one duplicate across fit and validation despite different COCO IDs. The fit copy was excluded before distillation and alignment. No other cross-split matches were flagged by the thumbnail screen. Each manifest groups expressions and pair indices under one image. Counts below are after quarantine. A pair contributes two recipients.

| Partition | Images | References | Expressions | Pairs |
| --- | ---: | ---: | ---: | ---: |
| Fit | 15,262 | 38,134 | 108,472 | 46,717 |
| Engineering | 32 | 74 | 205 | 85 |
| Development | 1,699 | 4,194 | 11,941 | 5,068 |
| Validation | 1,500 | 3,811 | 10,834 | 4,678 |
| testA | 750 | 1,975 | 5,657 | 2,437 |
| testB | 750 | 1,810 | 5,095 | 2,190 |

The fit sequence audit found a maximum of 100 text positions, including up to 19 supervised positions, with the pinned Qwen3 tokenizer. The 128-position training limit and 24-token decode budget accommodate every fit target. Mean IoU after box encoding and decoding alone was 0.99694. The full audit SHA-256 is `363db62b2077d500db8fd3f08950192fd0b721093b03ddeff7c42e40fdd5b08d`.

The four [LMMS val shards](https://huggingface.co/datasets/lmms-lab-encoder/RefCOCO/tree/a5dff0b3194715fda69b2d6a0d2aaafb41eaa407/data) yielded 4,223 box matches on UNC train, 4,204 on val, 193 on testA and 189 on testB. Two boxes were unresolved. These are row counts, including repeats. We excluded the entire LMMS panel from scoring. No development, validation or test predictions were made.

### Local smoke checks

Using the working tree based on `c46277e`, CPU FP32, seed 42, K72, DINOv2, Qwen3-1.7B and effective batch one, two spatial KL updates produced a common selector on the engineering partition. A, C and X each saved after one update and resumed to two. All answer-only head probes were positive. The minimum observed question projection gradient norm was 0.00973. W&B was disabled and there was no accelerator profiling.

On the first eligible engineering photo, C passed the native versus replay site, feature and first-logit checks. All six matched generations reached the 24-token limit without a valid box. All six hit the target with at least one site. Swapped, raster and text-only generations also produced zero valid boxes. This isolates an output-format failure at two updates. It gives no estimate of generalization or of the advantage of matched selection.

**The one-pair overfit check failed.** A fresh C fit used only the first engineering pair, two distillation updates and 32 alignment updates with effective batch one. Both targets were seen 16 times. Training loss fell from 6.20 to 1.69 and all 32 pre-clip gradient norms exceeded one. At IoU ≥ 0.5 the model scored 0/2 versus 1/2 for the central half-width, half-height box. Mean IoU was 0.0030 with invalid output counted as zero. Both selections had a patch center in the correct box. About 40% of selected sites fell in padding on this photo.

A diagnostic replay of the same checkpoint (`c9407b17eb4058e976a6f03f4ce77c713c0d89f4df9ef863629f37c6d4fa326a`) reproduced those outcomes. One prediction failed the strict syntax check. The other had IoU 0.0060. Neither exhausted the generation budget. The test used a single photo and a short schedule. Investigate box generation and localization separately before the 128-update comparison. The question-conditioning hypothesis remains untested on held-out RefCOCO images.

## Decision

Make **referring expression comprehension** the default TextAware task. Given an unmarked image and a phrase such as “woman in gray on the right”, the model predicts one bounding box. Use RefCOCO training images for shared selector distillation and RefCOCO expressions for all alignment updates. A clean run should need no LLaVA-Pretrain files, caption checkpoint or ADE training pairs.

This is a proposed change to the task as well as the data. The central question is whether selecting 72 patches for the right expression improves localization over image-only selection and over the other object's patches in the same image. Keep the existing MLP connector. Its LLaVA architecture name is independent of the training corpus.

## What the five studies establish

| Results comment | Finding | Design consequence |
| --- | --- | --- |
| [#59 · real captions](https://github.com/engichang1467/softwhere/pull/59#issuecomment-7918092376) | At 128 of 2,000 updates, MLP caption loss changed by −0.00627 and +0.25070 nats for C minus A across seeds. Spatial KL rose in all four comparisons. | Use object-specific language and held-out downstream scores. Monitor the competition between answer gradients and teacher KL. |
| [#60 · frozen caption replay](https://github.com/engichang1467/softwhere/pull/60#issuecomment-7921860286) | C changed ordered sites on 64/64 color images per seed. Matched minus swapped hits were −0.78 percentage points in both seeds. Native K72 exact answers stayed at zero. | Test the output format early. Measure hits, selection changes and decoded accuracy separately. |
| [#61 · localized supervision](https://github.com/engichang1467/softwhere/pull/61#issuecomment-7932468034) | With 25% localized exposures, LC answered 51/128 and 43/128 correctly versus LA's 39 and 38. Swapping LC sites gave 52 and 41. None of eight adjusted comparisons passed. | Use 100% expression supervision, retain a donor-expression control and test swaps within each checkpoint. |
| [#62 · training throughput](https://github.com/engichang1467/softwhere/pull/62#issuecomment-7934762562) | Ray reduced input wait about 96% but cleared the throughput target in 0/12 windows. Width two changed ordered sites on 215 and 223 of 256 examples. | Start with native loading and one example per chip. Reprofile on RefCOCO before changing delivery or batch shape. |
| [#63 · site order](https://github.com/engichang1467/softwhere/pull/63#issuecomment-7934862362) | With projected tokens sorted by patch ID, LC's matched minus swapped correct-versus-foil margin was −0.008 and +0.228 nats. All four adjusted intervals included zero. | Separate site membership from presentation order. Retain text-only and foil scores as diagnostics. |

These were short development studies. They do not establish that caption data caused the weak routing effects. RefCOCO box accuracy and ADE color accuracy have different denominators and targets. For a direct corpus comparison, train a separate matched caption-initialization control and evaluate both on the same RefCOCO task. Keep that outside the replacement pipeline.

## 1. Establish the training source and split boundaries

The requested [lmms-lab-encoder/RefCOCO release](https://huggingface.co/datasets/lmms-lab-encoder/RefCOCO/raw/main/README.md) has **no train split**. It lists 8,811 val, 5,000 test, 1,975 testA and 1,810 testB rows. The [viewer](https://huggingface.co/datasets/lmms-lab-encoder/RefCOCO) shows a generic region-captioning question and a list of referring expressions in `answer`. Feeding those columns through the caption trainer would hide the object description from the selector.

1. Use [RefCOCO with the UNC split](https://github.com/lichengunc/refer) as the source of truth. Join `refs(unc).p` to `instances.json` by annotation and image ID, then load the original COCO train2014 photo by image ID. The [reference loader](https://github.com/lichengunc/refer/blob/master/refer.py) specifies the files and pixel `[x,y,width,height]` format. Pin and verify trusted inputs before conversion. Keep pickle out of the trainer. A possible Parquet alternative is [jxu124/refcoco](https://huggingface.co/datasets/jxu124/refcoco), which lists [42,404 training references](https://huggingface.co/datasets/jxu124/refcoco/raw/main/README.md) and needs separate photos. Require ID, split and box parity before substituting it.
2. Use the requested release for an **evaluation cross-check**. Map its expressions, suffixed filenames and boxes to canonical references. Compare IDs, counts, coordinate conventions and split intersections before scoring. Never assume its combined labels are independent or equivalent to UNC. Report unmatched rows and keep scores separate. Use original photos throughout to exclude potential target markings. Avoid relying on flattened masks given the [reported multipart issue](https://huggingface.co/datasets/lmms-lab-encoder/RefCOCO/discussions/3).
3. Split UNC train by image before expanding expressions. Reserve a deterministic 10% for development and a small disjoint engineering subset for smoke tests. Freeze the remaining fit IDs. Keep official validation for the frozen recipe and testA/testB sealed until final reporting. Check image IDs, content hashes and near duplicates across partitions. Quarantine conflicts and fail on unresolved leakage. The directory name `train2014` conveys no RefCOCO split information.
4. Add `tools/prepare_refcoco.py`, `make prepare-refcoco` and `REFCOCO_DIR` (default `/mnt/data/refcoco`). Produce a unique fit-image manifest, per-split expression manifests, deterministic pair indices, and a versioned audit with source revisions, hashes, image/reference/expression/pair counts and exclusions. Include relative image path, dimensions, image/ref/annotation/sentence IDs, expression and pixel box. Validate decoding, joins, finite positive boxes and token lengths offline. Use the existing Arrow, datasets and Pillow dependencies.

**Acceptance.** Two preparations give identical manifests. Missing training data, ambiguous mappings used for scoring, duplicate cross-split photos and invalid schemas raise actionable errors. A fixture with two objects and multiple descriptions proves that sentence expansion cannot multiply the distillation images.

## 2. Replace both data paths

The checkout at `c46277e` ends at #58. All five reviewed PRs were open at review time. Land preparation and geometry tests independently. Reconcile the trainer with [#59](https://github.com/engichang1467/softwhere/pull/59), reuse the independent selector prompt from [#61](https://github.com/engichang1467/softwhere/pull/61), and adapt replay from [#60](https://github.com/engichang1467/softwhere/pull/60) and [#63](https://github.com/engichang1467/softwhere/pull/63) once integrated, or port those pieces with tests. The Ray experiments in #62 are optional. Avoid importing modules absent from the chosen base.

| Change | Implementation and check |
| --- | --- |
| Geometry in new `textaware/refcoco.py` | Replace the sparse path's center crop for this task with deterministic aspect-preserving resize and symmetric padding to 518 × 518. Save actual rounded scales and offsets. Transform image and box together, with no flip or target-dependent crop. Use the same frame in both stages and replay. Test wide, tall, border and tiny boxes, odd padding and inverse mapping. |
| Shared selector in `textaware/pilot.py` | Replace the hardcoded BLIP JSON in `run_pilot` and the implicit transform in `Images`. Distill from unique fit photos only, once per seed, with the existing frozen LookWhere teacher and spatial KL. Log passes over the smaller dataset and development KL. Share the verified completed head across arms. |
| Alignment in `textaware/data.py` | Extract shared chat rendering and masking from `AlignmentDataset`. Build one example per sentence. Use one image marker, a fixed instruction and the expression. Pool only expression tokens for selection. Keep coordinates exclusively in the assistant target. Mask prompt, image positions and padding from CE. Reject truncation and ambiguous spans. |
| Trainer in `textaware/train.py` | Replace the unconditional caption dataset constructor in `run_alignment` and route both standalone and pilot data through the same factory. Use fixed padding after auditing actual tokenizer lengths. Make the pilot's MLP path explicit. Keep native distributed sampling, rank-safe metrics, optimizer-boundary resume and CPU-portable checkpoints. |
| Identity and cutover | Pin task, manifests, image hashes, transform, template, tokenizer revision, box codec, sampling order, seed, head, schedule and arm in protocol and checkpoints. Reject cross-task or changed-data resumes before updating. Put runs under a fresh RefCOCO directory. Update README, CLI help, Makefile and tests. Retain the old downloader and caption mode only for explicit historical reproduction. Never fall back to captions. |

**Proposed codec.** Render the assistant response as four zero-padded integers, for example `[125,250,630,875]`, in left, top, right, bottom order on a 0–999 scale in the padded frame. Round consistently and preserve positive extent. Use existing tokenizer tokens. Audit quantization-only IoU by object size before freezing the format. Decode greedily with a fixed, verified token budget. Require exactly one legal box, undo padding and scaling, and compute IoU against the original unquantized annotation. Count malformed, reversed, empty and out-of-range predictions as misses with zero IoU. Log validity and truncation separately.

### Proposed command interface

Introduce `--dataset refcoco` behind an explicit flag during development, then make it the default at cutover. Reserve `--dataset llava-pretrain` for reproduction. Extend the pilot's arm registry and validation to accept X only for paired RefCOCO training. Make the evaluation command load the codec and transform from the checkpoint protocol. The following examples describe the intended interface after implementation.

```bash
make prepare-refcoco REFCOCO_DIR=/mnt/data/refcoco COCO_TRAIN2014_DIR=/mnt/data/coco/train2014 REFCOCO_FLAGS=--quarantine-cross-split
torchrun --nproc_per_node=4 -m textaware.train \
    --dataset refcoco --data-dir /mnt/data/refcoco \
    --lookwhere-checkpoint lookwhere/lookwhere_dinov2.pt \
    --output-dir personal/textaware/refcoco --seed 42 --arms A C X \
    --batch-size 4 --grad-acc-steps 64 --max-seq-len 128 --fixed-padding \
    --distill-steps 600 --max-steps 2000 --stop-after-updates 1 --save-steps 32
```

After the recovery check, repeat with `--stop-after-updates 128` and run the same sequence for seed 43. Save a checkpoint at the explicit stop even when it falls between regular saves. Validate the fixed length before launching. Reuse the repository's distributed launcher on TPU.

## 3. Run a controlled grounding pilot

First fit a tiny engineering set through the real tokenizer, model, generation and parser. Require valid boxes and better localization than a constant-box baseline on that set before spending the pilot budget. Verify that changing the answer alone leaves selected sites unchanged, gradients reach the selector through answer CE alone and the image-only arm is invariant to prompt changes.

For the paired study, freeze eligible same-image pairs with distinct annotations, different expressions and box IoU below 0.5. Select donors deterministically. Keep both directions, match recipients across arms and report exclusions. Use the same eligible training subset for all three arms. Keep the full expression manifest for ordinary training and report full-development scores separately from the paired subset.

| Arm | Selector during training | Decoder and target |
| --- | --- | --- |
| A | Image only | Recipient expression and its box |
| C | Recipient expression | Same recipient and box |
| X | Another object's expression from the same image | Same recipient and box |

At inference X receives the recipient before intervention. Match C/X initialization exactly. For each seed, hold the shared head, common weights, example order, optimizer and label counts fixed. Reverse launch order for seed 43.

- Keep frozen DINOv2 and Qwen3-1.7B, the MLP connector, four v10 maps, max aggregation, K72 and per-map NMS distance 2. Use native batch one per rank on four v6e chips, 64 accumulation steps, effective batch 256 and BF16. Start with a 128-token text budget subject to preflight.
- Keep 600 distillation updates and stop alignment at update 128 of a 2,000-update schedule, giving 32,768 exposures per arm. Preserve warmup and decay by separating stop and schedule flags. Use AdamW at 1e-4, 3% warmup, zero weight decay, norm clip 1, answer CE plus unit teacher KL and zero diversity weight. Log pre-clip norms, clipping frequency, actual parameter changes and both losses.
- Cold-restore at update 1. Verify checkpoints at 32, 64, 96 and 128, including next IDs, optimizer, scheduler and history. Compare warmed repeats separately from cold-start numerical drift. Measure examples/s, seconds/update and peak memory. Capture XProf separately from timing and verify W&B evidence.

## 4. Decide whether the selected patches help

1. **Primary task metric** is the fraction of expressions with decoded box IoU ≥ 0.5. Also report mean IoU, valid-box rate and results by object size. On the paired panel, compute each image's mean over both recipients before averaging images.
2. **Intervention.** Hold image, low-resolution prefix, decoder expression and weights fixed. Swap only the selected site IDs between recipients and re-extract visual features. Keep unchanged sets and ties. Score native order first. Repeat with projected embeddings sorted by flat patch ID after extraction. Verify inverse permutation and image-only invariance. Include text-only scores and true-box versus donor-box log-probability margins, excluding EOS.
3. **Mechanism.** Separately report target hit rate, fraction of K72 patch centers inside the target versus donor, normalized by area where appropriate, and set Jaccard. Inspect padding selections and center bias. A coverage gain alone cannot establish downstream benefit, consistent with [the proposal, sections 7–8](../SoftWhere_Proposal.pdf).
4. **Proposed decision rule.** Freeze two native accuracy contrasts per seed, C minus A and C matched minus C swapped. Adapt `textaware/paired_stats.py` for four tests. Use 20,000 shared whole-image bootstrap draws, seed 42, nominal 95% and Bonferroni 98.75% intervals. Require all four adjusted lower bounds above zero to advance to independent validation. Report X's swap effect and the C minus X difference in swap effects. If X behaves similarly or raster ordering reverses the result, qualify attribution and investigate before scaling. Estimate confirmation sample size from RefCOCO discordance before opening validation.
5. **If the pilot stalls**, address invalid output first. If boxes decode but selection misses the target, test a separate auxiliary loss on differentiable pre-NMS scores in `textaware/vision.py` using a normalized box–patch overlap distribution. Compare weight zero against a prespecified positive weight with matched controls. Never pass boxes to selection at inference. If hits improve without decoded gains, report the gap and hold longer schedules, gated arms and RL.

## 5. Release checks

- Run offline fixture tests for split safety, transforms, codec, expression-only masks, donor isolation, stream determinism, resume rejection, swap invariance, parser failures and bootstrap denominators. Run the CPU suite and CPU plus TextAware suite, shell and Python syntax checks and all three frozen hardware dry runs. Regenerate the lock only if dependencies change.
- Smoke-test the end-to-end path with LLaVA files absent, first on CPU fixtures, then one and four Spot TPU chips. Verify native versus replay parity on sites, projected media, first logits and decoded boxes before measuring effects.
- Switch the documented default after the clean-run and recovery checks pass. Keep image-only selection as the baseline until the comparison supports a change. Publish the split audit, tested revision, commands, settings, per-seed outcomes, failures, plots, W&B and XProf evidence in the experiment PR. Keep images, expressions and checkpoints private.
