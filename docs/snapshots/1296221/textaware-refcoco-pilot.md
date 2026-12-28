# Does expression-conditioned K72 selection improve RefCOCO grounding?

## Outcome

**Hold at update 128 on the paired RefCOCO development panel (0 of 4 primary MLP contrasts positive).**

We executed the two-seed (`42`, `43`), five-arm (`A`, `B`, `C`, `D`, `X`) RefCOCO grounding pilot specified in [the RefCOCO migration plan](textaware-refcoco-plan.md) and [PR #66](https://github.com/engichang1467/softwhere/pull/66) on a two-GPU CUDA host (`2× NVIDIA RTX PRO 5000 72GB Blackwell`, `effective_batch=256`, K72, frozen DINOv2 + Qwen3-1.7B). All ten checkpoints completed update 128 and were scored across all **1,538 paired development images** (**5,068 pairs**, **10,136 recipient expressions**, five conditions per expression = **506,800 scored rows**).

- **Primary MLP family (`contrasts`, decision: `hold`)**: Question-aware `C` trailed image-only `A` in both seeds (`42/C-A = −3.64 pp`, Bonferroni 98.75% CI `[−4.97, −2.36]`; `43/C-A = −1.35 pp`, `[−2.33, −0.38]`). Swapping selected sites between the two expressions in the same image produced no positive effect (`42/C-swap = −0.61 pp`, `[−1.37, +0.20]`; `43/C-swap = +0.13 pp`, `[−0.46, +0.73]`).
- **Secondary gated family (`gated_contrasts`, confounded)**: Question-aware `D` outperformed image-only `B` (`42/D-B = +5.48 pp`, `[+4.41, +6.57]`; `43/D-B = +3.70 pp`, `[+2.86, +4.59]`), **but the matched-vs-swapped contrast was slightly negative in both seeds** (`42/D-swap = −0.18 pp`, `[−0.71, +0.34]`; `43/D-swap = −0.20 pp`, `[−0.78, +0.38]`), and **text-only accuracy exceeded visual accuracy on all four gated checkpoints** (`42-D`: `12.72%` text-only vs `9.53%` matched; `43-D`: `7.74%` vs `6.23%`; `42-B`: `5.11%` vs `4.06%`; `43-B`: `4.65%` vs `2.53%`). Because `GatedCrossAttentionBlock.forward` applies `self.ff(x) * self.ff_gate.tanh()` even when `media_valid=False` (`textaware/flamingo.py`), the gated blocks act as a ~266M-parameter text-only adapter exploiting RefCOCO positional priors (*left*, *right*, *top*, *bottom*). That `D − B` gap is not evidence of visual routing.
- **No coverage bottleneck on RefCOCO at K72**: All `10,136` paired development targets fall in the COCO `large` size bin (`≥ 96×96` px). Image-only `A` already hits the target with at least one of its 72 patches on `99.2%` of expressions (`30.2%` of selected patch centers inside the target box) without reading the expression. At update 128, `C` changes 28–40% of sites (`Jaccard 0.716 / 0.602`) while leaving target vs donor patch fraction essentially equal (`~0.301` vs `~0.300`), acting as unaligned perturbation.
- **Continuation to 2,000 updates (in progress)**: All ten arms are continuing from update 128 to the full 2,000-update schedule with [PR #67](https://github.com/engichang1467/softwhere/pull/67) (FP32 master weights in BF16 autocast). Seed 42 has completed all five arms at 2,000 updates with a reversed training-loss ordering (`C 1.1349 < A 1.1383 < X 1.1431`, `D 1.0672 < B 1.0716`) and gated `attn_gate` values opening past the pre-#67 `0.0625` BF16 stall ceiling (`42-B L24 = 0.0829`, `42-D L24 = 0.0781`). Training CE is descriptive only; full paired `development` evaluation at update 2,000 will be appended once the active run finishes. Official `val`, `testA`, and `testB` remain sealed.

## Protocol, inputs and digests

| Item | Value / SHA-256 |
| --- | --- |
| Hardware | `2× NVIDIA RTX PRO 5000 72GB Blackwell` (CUDA 13, `torch 2.14.1+cu130`, `transformers 5.27.1`) |
| Distributed batch shape | `world_size=2`, `batch_size=8` (4 per GPU), `grad_acc_steps=32`, `effective_batch=256`, `max_seq_len=128`, `fixed_padding=true` |
| Schedule & optimizer | `distill_steps=600`, `max_steps=2000`, `lr=1e-4`, `warmup_ratio=0.03`, cosine to 1%, `weight_decay=0.0`, `max_grad_norm=1.0`, spatial KL weight `1.0`, diversity weight `0.0` |
| Selector & connectors | `sites=72`, `maps=4`, `variant=v10`, `aggregation=max`, `distance=2`, `cross_attn_every_n_layers=4`, `xattn_heads=8`, `xattn_head_dim=64` |
| RefCOCO `audit.json` | `363db62b2077d500db8fd3f08950192fd0b721093b03ddeff7c42e40fdd5b08d` (`15,262` fit images / `46,717` pairs; `1,538` paired dev images / `5,068` pairs; duplicate fit copy quarantined) |
| LookWhere DINOv2 teacher | `14c6bc607aca099e54ae717c4707f76b89b5552259e2bb586c87c53f0442aea1` |
| `Qwen/Qwen3-1.7B` revision | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Seed 42 study / `selector.pt` | `b37bce59da734392995ea40e002b9ccc` / `412bbd0faf27674773126cf094141febe37dbc9c43cdc301c27e8b7d4adf0d97` (600 distill updates, KL `0.2404 → 0.1501`) |
| Seed 43 study / `selector.pt` | `42cd332e8786420592490b05f4da7454` / `945ac75a7d7c50742565d826738438c690b92426283a425ce60df8eef355ef58` (600 distill updates, KL `0.2437 → 0.1551`) |

Update-128 training used `main` at PR #66 (`8ea75f5`, BF16 weights with BF16 autocast); the continuation from update 128 to 2,000 cherry-picked [PR #67](https://github.com/engichang1467/softwhere/pull/67) (`0940e4a` / merged as `418a181`) so trainable parameters stay in FP32 while autocast runs in BF16. Because update 128 occurred early in training (max `|tanh(attn_gate)| ≤ 0.0098`, below the `0.0625` BF16 ULP freeze threshold observed around step 800+ in the earlier caption pilot), update-128 gates were not yet stalled.

### Update-128 checkpoint digests

| Arm | Seed 42 (`checkpoint_4096.pt`) | Seed 43 (`checkpoint_4096.pt`) |
| --- | --- | --- |
| `A` (Img MLP) | `fac7f51c0c0130fd038f487d14a1115063cf67f9c6cc4dbde5b83c660e96510f` | `18c96338b18f8267d9b198efe5d8e33ca873fd6fc50d0cb2d0bcbd7c0c0db7b7` |
| `B` (Img Gated) | `3b0f0d329a89c3199ccc738e8cbc1aeb680a72d20e87d5067b8fb23c512b8836` | `2e5c3a2986bc9c6b2463aff797e8720de54f5c7c8b4834e203af957759d46dbe` |
| `C` (Recip MLP) | `94ddaf5daa20fe45aa0b82f0144ddc89e33a023f9ede1e83c6a0d73d36858975` | `b8fec666dbdf6a4a3d84f289dbb48d65cb4766eb9ba17967411cacf8483c1a75` |
| `D` (Recip Gated) | `e865414843bb9fb11638a62c2ba3c0bf5ae9c056fa760871c061cd68ddd896f5` | `1196d67e7bf362f8f0006f18d32d09edfcf66500f1464757bb4161c8cc32e3b2` |
| `X` (Donor MLP) | `9ecfc0da5567f3b5abfac037b101dd06ea6422845e54dd6a2ffd0041dc47b3e5` | `1c639aea0a90995ac8ba12bca19776c017db90ec0e969fa5a3775e3bfa84904c` |

## Training summary at update 128

All ten arms passed answer-only selector gradient probes, question-projection gradient probes (`C`, `D`, `X`), attention-gate opening probes (`B`, `D`), and image-only prompt-invariance checks (`A`, `B`). Training metrics below average the last 32 optimizer updates (updates 97–128); step times are medians over updates 6–128 on `2× RTX PRO 5000`.

| Arm | Trainable params | Peak GPU (GiB) | Last-32 CE | Last-32 KL | Clip rate (u1–128) | Median step (s) | Throughput (img/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `42-A` | 5,804,144 | 7.02 | 1.2949 | 0.1350 | 57.0% | 3.11 | 82.4 |
| `42-C` | 7,377,008 | 7.05 | 1.2987 | 0.1365 | 54.7% | 3.23 | 79.2 |
| `42-X` | 7,377,008 | 7.04 | 1.3048 | 0.1377 | 64.1% | 3.22 | 79.5 |
| `42-B` | 265,937,022 | 11.70 | 1.3467 | 0.1380 | 99.2% | 4.07 | 62.9 |
| `42-D` | 267,509,886 | 11.73 | 1.3381 | 0.1493 | 99.2% | 3.92 | 65.3 |
| `43-A` | 5,804,144 | 7.02 | 1.4016 | 0.1495 | 96.1% | 3.13 | 81.7 |
| `43-C` | 7,377,008 | 7.05 | 1.3865 | 0.1562 | 93.8% | 3.27 | 78.3 |
| `43-X` | 7,377,008 | 7.04 | 1.3891 | 0.1549 | 88.3% | 3.23 | 79.3 |
| `43-B` | 265,937,022 | 11.70 | 1.3061 | 0.1453 | 99.2% | 3.90 | 65.6 |
| `43-D` | 267,509,886 | 11.73 | 1.3265 | 0.1922 | 99.2% | 3.92 | 65.3 |

## Development evaluation at update 128

Scoring ran on the full paired `development` split (`1,538` images, `5,068` pairs). Per-image averages are computed across both recipients of all eligible pairs in an image before averaging across images (`textaware.evaluate_refcoco`). Native vs replay parity checks (`patch_indices`, `image_hidden_states`, first-token logits) passed on every checkpoint. The constant center-box baseline (`[0.25w, 0.25h, 0.75w, 0.75h]`) scored **4.51%** (`0.0451`) at IoU ≥ 0.5.

### Per-arm paired development means (`1,538` images)

| Arm | Valid | Mean IoU | Matched Acc@0.5 | Swapped Acc@0.5 | Raster M / S | Text-only Acc@0.5 | Hit | Tgt / Don frac | Pad frac | Jaccard | Margin (nats) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: |
| `42-A` | 96.4% | 0.240 | **13.98%** | 13.98% | 13.88% / 13.88% | 0.00% | 99.2% | 0.302 / 0.302 | 0.014 | 1.000 | +1.195 |
| `42-C` | 93.8% | 0.195 | 10.34% | 10.95% | 9.62% / 9.57% | 0.00% | 99.1% | 0.302 / 0.300 | 0.015 | 0.716 | +1.051 |
| `42-X` | 92.1% | 0.190 | 10.26% | 10.19% | 10.25% / 10.61% | 0.00% | 99.2% | 0.303 / 0.302 | 0.015 | 0.761 | +0.919 |
| `42-B` | 95.2% | 0.122 | 4.06% | 4.06% | 4.01% / 4.01% | **5.11%** | 99.2% | 0.302 / 0.302 | 0.013 | 1.000 | +0.886 |
| `42-D` | 99.5% | 0.213 | 9.53% | 9.72% | 9.71% / 9.70% | **12.72%** | 99.2% | 0.304 / 0.305 | 0.011 | 0.736 | +1.411 |
| `43-A` | 85.7% | 0.162 | **6.48%** | 6.48% | 7.48% / 7.48% | 0.00% | 99.2% | 0.303 / 0.303 | 0.005 | 1.000 | +0.126 |
| `43-C` | 64.0% | 0.128 | 5.13% | 5.00% | 2.86% / 3.23% | 0.00% | 99.3% | 0.301 / 0.300 | 0.004 | 0.602 | +0.316 |
| `43-X` | 81.4% | 0.156 | 5.85% | 5.61% | 6.61% / 6.17% | 0.00% | 99.0% | 0.301 / 0.302 | 0.005 | 0.600 | +0.255 |
| `43-B` | 89.4% | 0.098 | 2.53% | 2.53% | 2.72% / 2.72% | **4.65%** | 99.1% | 0.299 / 0.299 | 0.005 | 1.000 | +1.271 |
| `43-D` | 98.3% | 0.194 | 6.23% | 6.43% | 6.09% / 6.45% | **7.74%** | 96.2% | 0.235 / 0.227 | 0.125 | 0.287 | +0.903 |

### Primary MLP contrasts and secondary gated contrasts

Intervals use 20,000 shared whole-image bootstrap draws (`seed=42`) with a per-connector family of four tests (two-sided nominal 95% and Bonferroni 98.75% CIs).

| Family | Contrast | Delta (pp) | Nominal 95% CI (pp) | Adjusted 98.75% CI (pp) | Planned images (5 pp) |
| --- | --- | ---: | --- | --- | ---: |
| Primary (`contrasts`) | `42/C-A` | **−3.64** | `[−4.67, −2.63]` | `[−4.97, −2.36]` | 613 |
| Primary (`contrasts`) | `42/C-swap` | **−0.61** | `[−1.22, +0.01]` | `[−1.37, +0.20]` | 327 |
| Primary (`contrasts`) | `43/C-A` | **−1.35** | `[−2.12, −0.59]` | `[−2.33, −0.38]` | 365 |
| Primary (`contrasts`) | `43/C-swap` | **+0.13** | `[−0.34, +0.60]` | `[−0.46, +0.73]` | 200 |
| Secondary (`gated_contrasts`) | `42/D-B` | +5.48 | `[+4.63, +6.35]` | `[+4.41, +6.57]` | 486 |
| Secondary (`gated_contrasts`) | `42/D-swap` | −0.18 | `[−0.59, +0.23]` | `[−0.71, +0.34]` | 182 |
| Secondary (`gated_contrasts`) | `43/D-B` | +3.70 | `[+3.04, +4.39]` | `[+2.86, +4.59]` | 367 |
| Secondary (`gated_contrasts`) | `43/D-swap` | −0.20 | `[−0.65, +0.26]` | `[−0.78, +0.38]` | 219 |

### Donor (`X`) and raster-order controls

| Seed | `X` swap (`donor_swap_pp`) | `C − X` swap (`C_minus_X_swap_pp`) | `C` raster swap (`C_raster_swap_pp`) |
| --- | ---: | ---: | ---: |
| `42` | `+0.06 pp` | `−0.67 pp` | `+0.04 pp` |
| `43` | `+0.24 pp` | `−0.12 pp` | `−0.37 pp` |

## Mechanism findings and limitations

1. **Flamingo `ff_gate` text-only shortcut explains the gated `D > B` gap.** In `textaware/flamingo.py` (`GatedCrossAttentionBlock.forward`, lines 273–276), `self.attn` zeroes its output when `media_valid=False`, but the subsequent feed-forward residual `x = x + self.ff(x) * self.ff_gate.tanh()` still executes on pure text hidden states. With ~266M trainable parameters across seven inserted blocks, `B` and `D` can optimize RefCOCO box priors from text alone (*left*, *right*, *front*, *woman in the middle*). At update 128, `text_only` accuracy beats visual `matched` accuracy on every gated checkpoint (`42-D`: `12.72%` vs `9.53%`; `43-D`: `7.74%` vs `6.23%`; `42-B`: `5.11%` vs `4.06%`; `43-B`: `4.65%` vs `2.53%`), while `D` matched minus swapped is `−0.18 pp` and `−0.20 pp`. By contrast, the MLP arms (`A`, `C`, `X`) leave all LLM layers frozen and score `0.00%` text-only valid boxes (100% hit the 24-token decode limit). Visual cross-attention in `B`/`D` at update 128 actually degrades localization relative to the blocks' own text-only predictions.
2. **No spatial coverage bottleneck on RefCOCO at K72.** All `10,136` recipient expressions in the paired development split have COCO `large` targets (`area ≥ 96²` px). Even without reading the expression, image-only `A` places at least one of its 72 selected patches inside the target box on `99.2%` of expressions, with `30.2%` of all selected patch centers landing inside the target box. Question-aware `C` shifts 28–40% of the patch set (`Jaccard 0.716 / 0.602`), yet `target_fraction` (`0.302 / 0.301`) and `donor_fraction` (`0.300 / 0.300`) remain virtually identical. At 128 updates, the randomly initialized `question_projection` adds selection noise without steering patches toward the referred object.
3. **Early output-format instability and seed variance.** On seed 43, `43-C` produced only `64.0%` valid boxes (`32.6%` `nonpositive_extent`, rising to `47.7%` under raster reordering), compared to `85.7%` valid for `43-A`. Meanwhile `43-D` drifted toward letterbox padding (`padding_fraction = 0.125`, `Jaccard = 0.287`, `hit = 96.2%`, `KL = 0.1922`). Update 128 covers only 68 steps after the 60-step warmup (`32,768` exposures) and cannot rule out routing emerging later in the 2,000-update schedule.

## Continuation to 2,000 updates with FP32 master weights (in progress)

To test whether expression-conditioned routing emerges over the full schedule—and to verify [PR #67](https://github.com/engichang1467/softwhere/pull/67) live on RefCOCO—all ten checkpoints were resumed from update 128 to update 2,000 (`max_steps=2000`, preserving `--check-answer-every 32` and the exact data order) with FP32 master weights enabled.

Snapshot as of `2026-12-24 09:08 EST` (`6/10` arms completed at `2,000`, `43-B` at `1,807/2,000`, `43-{X,C,A}` queued next, followed automatically by full paired `eval@2000`):

| Arm | Current step | Last-50 CE | Last-50 KL | Max `\|tanh(attn_gate)\|` (`u128 → current`) |
| --- | ---: | ---: | ---: | --- |
| `42-A` | 2,000 / 2,000 | 1.1383 | 0.0670 | — |
| `42-C` | 2,000 / 2,000 | **1.1349** | 0.0683 | — |
| `42-X` | 2,000 / 2,000 | 1.1431 | 0.0678 | — |
| `42-B` | 2,000 / 2,000 | 1.0716 | 0.0714 | `0.0063 → 0.0829` (L24) |
| `42-D` | 2,000 / 2,000 | **1.0672** | 0.0738 | `0.0098 → 0.0781` (L24) |
| `43-D` | 2,000 / 2,000 | 1.0838 | 0.0773 | `0.0061 → 0.0620` (L20) |
| `43-B` | 1,807 / 2,000 | 1.0891 | 0.0746 | `0.0060 → 0.0597` (L20) |
| `43-X` | 128 / 2,000 | — | — | queued |
| `43-C` | 128 / 2,000 | — | — | queued |
| `43-A` | 128 / 2,000 | — | — | queued |

Two descriptive observations from the completed seed-42 trajectories:

- **PR #67 unblocked gated training**: Both `42-B` (`L24 = 0.0829`) and `42-D` (`L24 = 0.0781`) moved cleanly past the `0.0625` BF16 ULP freeze barrier that stalled earlier caption runs.
- **Seed-42 training CE reversed in favor of `C` and `D`**: Across the last 50 updates of seed 42, `C` (`1.1349`) finished below both `A` (`1.1383`) and donor-expression `X` (`1.1431`), and `D` (`1.0672`) finished below `B` (`1.0716`). These training losses do not establish downstream localization gains; the held-out `eval@2000` paired `development` report (including swapped, raster, and text-only controls) will be added once the active run completes.

## Next steps

1. **Complete `eval@2000` on `development`** (already queued on the running host) and check whether the seed-42 CE reversal translates into positive `C − A` and `C − swap` accuracy and whether `target_fraction` rises above `donor_fraction`.
2. **Isolate the Flamingo `ff_gate` text-only confound** before drawing any conclusion from gated `D − B`: either gate `self.ff(x)` by `media_valid` (or `text_time > 0`) when evaluating/training visual-only blocks, or compare against a matched text-only adapter control.
3. **Test a coverage-limited regime** if `eval@2000` still shows `hit ≈ 99%` for image-only `A`: lower patch budget (`K=16` or `K=32`) or evaluate on smaller-target grounding/VQA tasks where image-only selection misses the referred object.
4. **Targeted selector stabilization** (per [the RefCOCO plan §4.5](textaware-refcoco-plan.md#4-decide-whether-the-selected-patches-help)): zero-initialize `question_projection` so `C` starts identically to `A` rather than injecting step-0 selection noise, and optionally ablate an auxiliary box–patch overlap loss on pre-NMS scores (`textaware/vision.py`, training only, never passed at inference).

## Reproduction

Keep private RefCOCO images, expressions, checkpoints, and per-row JSONL evaluation outputs out of Git.

```bash
# 1. Prepare UNC RefCOCO and verify token bounds
export REFCOCO_DIR="$HOME/data/refcoco"
export COCO_TRAIN2014_DIR="$REFCOCO_DIR/train2014"
make prepare-refcoco REFCOCO_FLAGS="--download --quarantine-cross-split"
uv run --no-sync python -m tools.verify_refcoco_tokens --data-dir "$REFCOCO_DIR"

# 2. Train both seeds (5 arms, effective batch 256 on 2 GPUs) to update 128, then continue to 2,000
common=(--data-dir "$REFCOCO_DIR" --lookwhere-checkpoint lookwhere/lookwhere_dinov2.pt
        --cache-dir personal/hf --output-dir personal/textaware/refcoco
        --batch-size 8 --grad-acc-steps 32 --max-seq-len 128 --fixed-padding
        --distill-steps 600 --max-steps 2000 --save-steps 32 --check-answer-every 32
        --num-workers 4 --wandb-mode offline)
for seed in 42 43; do
    arms=(A C X B D)
    if [ "$seed" = 43 ]; then arms=(D B X C A); fi
    uv run --no-sync torchrun --nproc_per_node=2 -m textaware.train \
        "${common[@]}" --seed "$seed" --arms "${arms[@]}" --stop-after-updates 128
done

# 3. Shard per-arm development evaluation across GPUs and merge into the official report.json
for seed in 42 43; do
    for arm in A B C D X; do
        uv run --no-sync python -m textaware.evaluate_refcoco \
            --data-dir "$REFCOCO_DIR" --lookwhere-checkpoint lookwhere/lookwhere_dinov2.pt \
            --cache-dir personal/hf --pilot personal/textaware/refcoco \
            --output "personal/textaware/dev-eval-u128/${seed}-${arm}" \
            --seeds "$seed" --arms "$arm" --update 128
    done
done
uv run --no-sync python -m tools.merge_refcoco_eval \
    --input-dir personal/textaware/dev-eval-u128 --update 128 \
    --output personal/textaware/dev-report-u128/report.json
```
