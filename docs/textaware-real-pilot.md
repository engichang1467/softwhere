# Can the four-chip TextAware pilot run on real captions?

## Decision before model measurements

This is an engineering pilot for proposal experiments 4 and 5. The [synthetic capacity study](https://github.com/engichang1467/softwhere/pull/57#issuecomment-7902765224) established that short, fixed-shape updates fit. We now test whether real images and answers reach the selector through the native training pipeline, whether Ray preserves the inputs, and whether the planned setup can sustain a full schedule. The [K72 vision study](https://github.com/engichang1467/softwhere/pull/58) is independent.

## Reproducing the caption pilot

The training entry point defaults to [RefCOCO](textaware-refcoco-plan.md) since [PR #65](https://github.com/engichang1467/softwhere/pull/65). For the [recorded caption runs](https://github.com/engichang1467/softwhere/pull/59#issuecomment-7918092376), pass `--dataset llava-pretrain` to `textaware.train` for both stages. Use the original caption data and a separate output directory. The A, C, B and D checkpoints stopped at 128 alignment updates on a 2,000-update schedule. The question-conditioned models improved caption loss in only one seed. These runs provide no RefCOCO accuracy evidence.

## Inputs

- Use the training captions and images from [LLaVA-Pretrain](https://huggingface.co/datasets/liuhaotian/LLaVA-Pretrain/tree/70f9d1e5e1a697fe35830875cfc7de1dd590d727). Check all 558,128 manifest entries against pinned file hashes, image decoding and actual Qwen tokenization. Record duplicates and quarantine malformed or truncated examples before fitting. Keep a single immutable source order for all arms. Share counts and digests only.
- Pin Qwen3-1.7B at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` and the LookWhere DINOv2 checkpoint at SHA-256 `14c6bc607aca099e54ae717c4707f76b89b5552259e2bb586c87c53f0442aea1`. Freeze the pretrained backbones. Use K72, 154 and 518 pixel views, four maps and distance 2. No official validation, COCO-Stuff or unreviewed region questions enter this run.
- Compare native and Ray preprocessing on the same first 256 shuffled examples of each seed, covering all four rank streams. Require identical order, transformed image tensors, token IDs, attention, answer labels and question masks before treating the actor path as equivalent on that sample. Train with the native loader. Report Ray startup separately.
- Choose one static sequence length for both seeds. Round the largest verified full sequence up to the next multiple of 128 at or above that length, capped at 2,048. Do not silently shorten answers. Audit the actual masks and lengths again before the first update.

## Matched training and recovery

Use one independent four-chip TPU v6e host. Assign one example to each rank, accumulate 64 times and use effective batch 256. Freeze this shape. Caption loss is averaged at the example level with one example per rank, avoiding a change in the relative weights of short and long answers when comparing connectors. Use AdamW, peak learning rate 0.0001, 3% warmup, cosine to 1% of peak, no weight decay, gradient clip 1, spatial KL weight 1 and diversity weight 0. Use the existing mixed-precision policy.

1. Train one shared spatial KL selector for 600 updates per seed (42, 43). Check recovery at optimizer boundaries, including verification of the next sample order, schedule and optimizer state. Keep private checkpoint hashes. Never substitute an incomplete selector.
2. Compare image-only and question-conditioned selection within each connector. Use A then C (MLP), B then D (gated) for seed 42. Reverse the four independent launches for seed 43. Start each arm with the same seed-specific distilled selector and a fresh optimizer. Follow the 2,000-update LR schedule and **stop at update 128** for this pilot. This observes 68 steps after the 60-step warmup. This study covers 32,768 example exposures per arm and seed. It makes no full-training or VQA accuracy claim.
3. Check answer-only gradients into the selector, question projection where applicable, gate opening and invariance under changed questions for image-only selection. Test the initial update and later boundaries. Measure actual parameter changes. If a diagnostic fails, preserve the failure and do not infer useful learned conditioning from a merely nonzero derivative.
4. Report the average over the last 32 successful updates of each complete arm, trajectories of caption cross-entropy and KL, matched within-seed differences, measured step and wall times, and failures. Training curves are descriptive. Shared captions and matched seeds do not provide an independent generalization test.

## Timing and evidence

Use isolated profiling after timing. Record rank-local XProf windows, peak HBM, duration, activity and gaps. Use 25 GiB per chip as a conservative planning threshold. Label incomplete traces. Extrapolate the full two-seed schedule from unprofiled update times with an explicit allowance for initialization, checkpointing, evaluation and recovery. Quantify any remaining gap against a 168-hour allocation. Do not infer serving latency from training.

Log aggregate metrics and sanitized figures to separate W&B identities. Check history and file hashes against fresh downloads. Publish the measured source, settings, trial and exclusion ledgers, figures, PDFs, reproduction commands and artifact links in the PR discussion. Keep credentials, checkpoints, prompts, images, masks and individual data paths private.

The next research decision needs fresh, independently reviewed question pairs and an isolated evaluation. Validate the custom visual path against native logits, masks and decoding before using vLLM-TorchTPU to compare answers.
