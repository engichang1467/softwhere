# Does expression-conditioned K72 selection improve RefCOCO grounding?

## Outcome

**Hold at update 2,000 on the paired RefCOCO development panel (0 of 4 primary MLP contrasts and 0 of 4 within-model matched-minus-swapped contrasts had positive adjusted lower bounds).**

We executed the two-seed (`42`, `43`), five-arm (`A`, `B`, `C`, `D`, `X`) RefCOCO grounding pilot specified in [the RefCOCO migration plan](textaware-refcoco-plan.md) and [PR #66](https://github.com/engichang1467/softwhere/pull/66) on a two-GPU CUDA host (`2× NVIDIA RTX PRO 5000 72GB Blackwell`, `effective_batch=256`, K72, frozen DINOv2 + Qwen3-1.7B). All ten checkpoints completed the 2,000-update schedule (`512,000` training exposures per arm) in two stages and were scored at update 2,000 across all **1,538 paired development images** (**5,068 pairs**, **10,136 recipient expressions**, five conditions per expression = **506,800 scored rows**) using greedy unpadded scalar decoding (`textaware.evaluate_refcoco`). Official `val`, `testA`, and `testB` remain sealed.

- **Update-2,000 readout (`hold`)**: Across the completed 2,000-update runs, MLP `A` reached `27.12% / 29.99%` (`99.5–99.7%` valid boxes, `0.00%` text-only) and gated `B`/`D` reached **`41.02–42.84%`** (`IoU 0.402–0.414`, `99.9–100.0%` valid boxes), outperforming the separate gated `text_only` control (`15.88–18.32%`) by **`+24 to +25 pp`**. **Yet expression-conditioned site selection still failed to improve grounding:**
  - Primary MLP (`contrasts`): `42/C-A = −0.14 pp` (`98.75% CI [−1.65, +1.33]`), `42/C-swap = −0.05 pp` (`[−1.04, +0.92]`), `43/C-A = −5.58 pp` (`[−7.08, −4.05]`), `43/C-swap = +0.15 pp` (`[−0.74, +1.06]`). Donor-trained `X` matched `A` (`27.14% / 29.66%`) and beat `C` on swap (`C − X swap = −0.35 / −0.34 pp`).
  - Secondary gated (`gated_contrasts`): `D − B` flipped sign across seeds (`42/D-B = +1.59 pp [+0.19, +2.98]`; `43/D-B = −1.08 pp [−2.42, +0.24]`, tracking the `text_only` seed ordering `18.32% vs 17.34%` and `15.88% vs 17.12%`), while `D − swap` was negative in both seeds (`−0.34 pp [−1.21, +0.50]` and `−0.31 pp [−1.17, +0.54]`).
- **No coverage bottleneck or learned target steering on RefCOCO at K72**: All `10,136` paired development targets meet the COCO `large` area threshold (`area ≥ 9,216 px²`; `9,196` also have both sides `≥ 96 px`, and `95` move into the medium bin after letterboxing). Image-only `A` already hits the target with at least one of its 72 patches on **`99.6–99.8%`** of expressions. Even after 2,000 updates (`512,000` training exposures), `C` and `D` still leave `target_fraction ≈ donor_fraction` to three decimal places (`42-C`: `0.257 / 0.257`; `43-C`: `0.270 / 0.270`; `42-D`: `0.263 / 0.262`; `43-D`: `0.258 / 0.258`) with site-set Jaccard similarity `0.760–0.797` (intersection divided by union).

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

The CUDA runs used BF16 trainable weights and BF16 autocast through update 128 at [PR #66](https://github.com/engichang1467/softwhere/commit/8ea75f51f09bde5e7fd56ab97376ab739bd46122). Each arm resumed at update 129 with [PR #67](https://github.com/engichang1467/softwhere/pull/67) FP32 trainable masters and BF16 autocast (`0940e4a`, merged as `418a181`), retaining the same data order and 2,000-update schedule. The [earlier CUDA snapshot](snapshots/1296221/textaware-refcoco-pilot.md) preserves the early results. The independently recovered B42/B43 TPU readers in [PR #88](https://github.com/engichang1467/softwhere/pull/88) are distinct update-128 fits. Keep their hashes and outcomes separate from these CUDA results.

### Update-2,000 checkpoint digests

| Arm | Seed 42 (`checkpoint_64000.pt`) | Seed 43 (`checkpoint_64000.pt`) |
| --- | --- | --- |
| `A` (Img MLP) | `6ffae2330d3766a805a0a7fa49ae4d220aa22d70e380da4f68d28f3d5f5226c7` | `d07e64f61d0ba1625d38ff31bf5227e70ddc3b0cd26c76cde4f1b709f0858c37` |
| `B` (Img Gated) | `ed8ee765967ea3ea2d96a4832f7536acd603110f945a44b151a788bc6c445476` | `4795b32832ffff01cec88de22ee275b5d60cb92df66b8de05b9642cff990e13d` |
| `C` (Recip MLP) | `9bbaa426a59a1cced6dd668cc8ced039edfa0448317019e037cd346cfa94f736` | `9fa87d0ff2e5609d4004e705209bd2ab57821d6a252074eee5ed1ce52a00ac26` |
| `D` (Recip Gated) | `2c9fb36dc1a95fd3346eba9e7a38c0baa3984097e5846fd28c00339a7e99305d` | `1888143899fa44c0b881418348fb63cd052d3ddd37dc9c7b2209d566e313fdf2` |
| `X` (Donor MLP) | `768f90e0c4829614b32645ca6a9376cba28800db7a2141c989994ee989696b9a` | `adee59aaaa4d1c992ac5a9239321bc4e0ed4ef74c62fbe564566965443e0c400` |

Merged update-2,000 report SHA-256 (`dev-report-u2000/report.json`): `103a84785e10beb84bdd008e8cf86bc3bbacc07da3e6dfec8f4b6819ff3d6687`.

## Training summary at update 2,000

All ten arms passed answer-only selector gradient probes, question-projection gradient probes (`C`, `D`, `X`), attention-gate opening probes (`B`, `D`), and image-only prompt-invariance checks (`A`, `B`). Step times and peak memory are measured over updates 129–2,000 of the FP32-master-weight continuation on `2× RTX PRO 5000` (`2026-12-23 15:19 EST` → `2026-12-24 14:33 EST` for training; `2026-12-24 14:33 EST` → `2026-12-25 02:35 EST` for sharded paired `eval@2000`). Last-50 CE/KL cover updates 1,951–2,000; clip rates show both the full schedule (u1–2,000) and the final 200 updates (u1,801–2,000).

| Arm | Trainable params | Peak GPU (GiB) | Last-50 CE | Last-50 KL | Clip rate (u1–2k / last 200) | Median step (s) | Throughput (img/s) | Max `\|tanh(attn_gate)\|` (`u2000`) | Max `\|tanh(ff_gate)\|` (`u2000`) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- | --- |
| `42-A` | 5,804,144 | 7.02 | 1.1383 | 0.0670 | 4.8% / 0.5% | 3.21 | 79.7 | — | — |
| `42-C` | 7,377,008 | 7.05 | **1.1349** | 0.0683 | 4.0% / 0.5% | 3.21 | 79.8 | — | — |
| `42-X` | 7,377,008 | 7.04 | 1.1431 | 0.0678 | 4.5% / 0.5% | 3.24 | 78.9 | — | — |
| `42-B` | 265,937,022 | 11.70 | 1.0716 | 0.0714 | 95.0% / 90.5% | 6.10 | 41.9 | `0.0829` (L24) | `0.0428` (L24) |
| `42-D` | 267,509,886 | 11.73 | **1.0672** | 0.0738 | 94.9% / 95.5% | 6.13 | 41.8 | `0.0781` (L24) | `0.0437` (L24) |
| `43-A` | 5,804,144 | 7.02 | **1.1445** | 0.0737 | 6.8% / 0.5% | 3.21 | 79.7 | — | — |
| `43-C` | 7,377,008 | 7.05 | 1.1752 | 0.0760 | 8.8% / 0.0% | 3.22 | 79.6 | — | — |
| `43-X` | 7,377,008 | 7.04 | 1.1476 | 0.0722 | 6.2% / 0.0% | 3.23 | 79.2 | — | — |
| `43-B` | 265,937,022 | 11.70 | **1.0816** | 0.0745 | 95.7% / 93.0% | 6.10 | 41.9 | `0.0598` (L20) | `0.0371` (L24) |
| `43-D` | 267,509,886 | 11.73 | 1.0838 | 0.0773 | 95.1% / 92.5% | 6.13 | 41.7 | `0.0620` (L20) | `0.0421` (L24) |

- **Gates continued moving under the PR #67 training recipe**: `42-B` (`L24 = 0.0829`) and `42-D` (`L24 = 0.0781`) moved cleanly past the `0.0625` BF16 ULP freeze barrier, while `43-B` (`0.0598`) and `43-D` (`0.0620`) continued opening smoothly through step 2,000. Keeping the ~266M gated parameters in FP32 gave `~6.1 s` median step time (`41.8 img/s`) with `11.7 GiB` peak memory.
- **Persistent gated gradient clipping through update 2,000**: While MLP gradient clipping vanished by the end of training (`0.0–0.5%` in updates 1,801–2,000; median norm `0.59–0.71`), all four gated arms remained clipped on **`90.5–95.5%`** of the final 200 updates (median pre-clip norm `3.57–4.15`), extending the clipping observation in [PR #72](https://github.com/engichang1467/softwhere/pull/72#issuecomment-8092913667) across the full schedule.
- **Seed-level CE divergence**: In seed 42, question-aware `C` (`1.1349`) and `D` (`1.0672`) finished slightly below `A` (`1.1383`) and `B` (`1.0716`). In seed 43, the ordering reversed on both connectors (`43-A 1.1445 < 43-X 1.1476 < 43-C 1.1752`; `43-B 1.0816 < 43-D 1.0838`).

## Development evaluation at update 2,000

All ten update-2,000 checkpoints (`checkpoint_64000.pt`) were scored on the full paired `development` split (`1,538` images, `5,068` pairs; `50,680` rows per checkpoint = `506,800` rows total) with greedy unpadded scalar decoding (`textaware.evaluate_refcoco`) and merged with `tools.merge_refcoco_eval` (`dev-report-u2000/report.json`, SHA-256 `103a84785e10beb84bdd008e8cf86bc3bbacc07da3e6dfec8f4b6819ff3d6687`). Per-image averages are computed across both recipients of all eligible pairs in an image before averaging across images. Native vs replay parity checks (`patch_indices`, `image_hidden_states`, first-token logits) passed on every checkpoint. The constant center-box baseline (`[0.25w, 0.25h, 0.75w, 0.75h]`) scored **4.51%** (`0.0451`) at IoU ≥ 0.5. Decision: **`hold`**.

### Per-arm paired development means at update 2,000 (`1,538` images)

| Arm | Valid | Mean IoU | Matched Acc@0.5 | Swapped Acc@0.5 | Raster M / S | Text-only Acc@0.5 | Hit | Tgt / Don frac | Pad frac | Jaccard | Margin (nats) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: |
| `42-A` | 99.5% | 0.326 | **27.12%** | 27.12% | 25.75% / 25.75% | 0.00% | 99.6% | 0.256 / 0.256 | 0.040 | 1.000 | +2.442 |
| `42-C` | 99.2% | 0.327 | 26.98% | 27.04% | 25.15% / 24.72% | 0.00% | 99.6% | 0.257 / 0.257 | 0.040 | 0.779 | +2.359 |
| `42-X` | 99.5% | 0.326 | **27.14%** | 26.84% | 25.71% / 25.57% | 0.00% | 99.7% | 0.257 / 0.257 | 0.042 | 0.787 | +2.450 |
| `42-B` | 100.0% | 0.405 | 41.24% | 41.24% | 40.91% / 40.91% | 17.34% | 99.6% | 0.260 / 0.260 | 0.033 | 1.000 | +3.678 |
| `42-D` | 99.9% | 0.414 | **42.84%** | 43.18% | 42.81% / 42.74% | 18.32% | 99.7% | 0.263 / 0.262 | 0.032 | 0.760 | +3.780 |
| `43-A` | 99.7% | 0.343 | **29.99%** | 29.99% | 24.98% / 24.98% | 0.00% | 99.8% | 0.268 / 0.268 | 0.018 | 1.000 | +2.520 |
| `43-C` | 99.3% | 0.311 | 24.41% | 24.26% | 21.23% / 21.68% | 0.00% | 99.8% | 0.270 / 0.270 | 0.013 | 0.797 | +2.072 |
| `43-X` | 99.4% | 0.346 | 29.66% | 29.17% | 29.05% / 29.23% | 0.00% | 99.8% | 0.261 / 0.261 | 0.025 | 0.794 | +2.490 |
| `43-B` | 100.0% | 0.408 | **42.10%** | 42.10% | 42.05% / 42.05% | 17.12% | 99.5% | 0.252 / 0.252 | 0.066 | 1.000 | +3.689 |
| `43-D` | 100.0% | 0.402 | 41.02% | 41.33% | 41.24% / 40.88% | 15.88% | 99.6% | 0.258 / 0.258 | 0.055 | 0.771 | +3.652 |

### Primary MLP contrasts and secondary gated contrasts at update 2,000

Intervals use 20,000 shared whole-image bootstrap draws (`seed=42`) with a per-connector family of four tests (two-sided nominal 95% and Bonferroni 98.75% CIs).

| Family | Contrast | Delta (pp) | Nominal 95% CI (pp) | Adjusted 98.75% CI (pp) | Planned images (5 pp) |
| --- | --- | ---: | --- | --- | ---: |
| Primary (`contrasts`) | `42/C-A` | **−0.14** | `[−1.30, +1.02]` | `[−1.65, +1.33]` | 762 |
| Primary (`contrasts`) | `42/C-swap` | **−0.05** | `[−0.81, +0.71]` | `[−1.04, +0.92]` | 461 |
| Primary (`contrasts`) | `43/C-A` | **−5.58** | `[−6.79, −4.37]` | `[−7.08, −4.05]` | 828 |
| Primary (`contrasts`) | `43/C-swap` | **+0.15** | `[−0.55, +0.86]` | `[−0.74, +1.06]` | 422 |
| Secondary (`gated_contrasts`) | `42/D-B` | +1.59 | `[+0.47, +2.71]` | `[+0.19, +2.98]` | 729 |
| Secondary (`gated_contrasts`) | `42/D-swap` | −0.34 | `[−1.01, +0.32]` | `[−1.21, +0.50]` | 383 |
| Secondary (`gated_contrasts`) | `43/D-B` | −1.08 | `[−2.12, −0.04]` | `[−2.42, +0.24]` | 681 |
| Secondary (`gated_contrasts`) | `43/D-swap` | −0.31 | `[−0.98, +0.36]` | `[−1.17, +0.54]` | 391 |

### Donor (`X`) and raster-order controls at update 2,000

| Seed | `X` swap (`donor_swap_pp`) | `C − X` swap (`C_minus_X_swap_pp`) | `C` raster swap (`C_raster_swap_pp`) |
| --- | ---: | ---: | ---: |
| `42` | `+0.30 pp` | `−0.35 pp` | `+0.43 pp` |
| `43` | `+0.50 pp` | `−0.34 pp` | `−0.45 pp` |

## Mechanism findings and limitations

1. **Gated accuracy reached 41–43%, yet matched-versus-swapped selection did not establish useful routing.** `GatedCrossAttentionBlock.forward` (`textaware/flamingo.py`, lines 273–276) still executes `x = x + self.ff(x) * self.ff_gate.tanh()` when `media_valid=False`, allowing the ~266M gated FFN parameters to fit RefCOCO text priors (*left*, *right*, *front*). Note that the `text_only` prompt removes the visual marker and shifts token positions (so it does not by itself isolate visual-attention reliance without a fixed-marker wrong-image intervention, as analyzed in [PR #70](https://github.com/engichang1467/softwhere/pull/70) and [PR #72](https://github.com/engichang1467/softwhere/pull/72)). At update 2,000, gated `matched` accuracy reached **`41.02–42.84%`** (mean IoU `0.402–0.414`, `99.9–100.0%` valid boxes) versus `15.88–18.32%` `text_only`. Even so, `D − B` flipped sign across seeds (`+1.59 pp` vs `−1.08 pp`, tracking the `text_only` ordering) and `D − swap` was negative in both seeds (`−0.34 / −0.31 pp`).
2. **No spatial coverage bottleneck or target steering on RefCOCO at K72, even after 2,000 updates.** All `10,136` recipient expressions in the paired development split meet the COCO `large` area threshold (`area ≥ 9,216 px²`; `9,196` also have both sides `≥ 96 px`, and `95` move into the medium bin after letterboxing). Without reading the expression, image-only `A` already hits the target box on **`99.6–99.8%`** of expressions. Across all 2,000 updates (`512,000` exposures), question-aware `C` and `D` have site-set Jaccard similarity `0.760–0.797` between paired requests, yet `target_fraction` and `donor_fraction` are nearly equal (`42-C`: `0.257 / 0.257`; `43-C`: `0.270 / 0.270`; `42-D`: `0.263 / 0.262`; `43-D`: `0.258 / 0.258`), and donor-trained `X` matches `A` (`27.14% / 29.66%`) while outperforming `C` on swap (`C − X swap = −0.35 / −0.34 pp`).
3. **Seed variance and output stability.** All ten arms reached `99.2–100.0%` valid boxes (`1.3–6.6%` padding) by update 2,000. However, `43-C` still trailed `43-A` by `−5.58 pp` (`24.41%` vs `29.99%`) with lower log-prob margin (`+2.072` vs `+2.520` nats) and higher training CE (`1.1752` vs `1.1445`), a seed-specific deficit that warrants checking optimization stability.
4. **Decoder note.** All CUDA evaluations here use `textaware.evaluate_refcoco`'s greedy unpadded scalar decoding (no batched KV cache), matching the scalar reference standardized in [PR #72](https://github.com/engichang1467/softwhere/pull/72).

## Next steps

1. **Keep defaults and pause further unconstrained K72 RefCOCO training.** Update 2,000 yields `hold` (zero positive adjusted lower bounds in the four primary MLP and four matched-versus-swapped comparisons), aligning with the gated study plan in [Issue #73](https://github.com/engichang1467/softwhere/issues/73).
2. **Test a genuinely coverage-limited / hidden-detail regime with a frozen reader** (as structured in [Issue #73](https://github.com/engichang1467/softwhere/issues/73)–[#80](https://github.com/engichang1467/softwhere/issues/80)): isolate whether request-specific patches improve actual box accuracy when image-only selection cannot already cover `>99%` of targets, before launching new selector training.
3. **Targeted selector stabilization if training resumes later** (per [the RefCOCO plan §4.5](textaware-refcoco-plan.md#4-decide-whether-the-selected-patches-help)): zero-initialize `question_projection` so `C`/`D` start identically to `A`/`B` without injecting step-0 selection noise, address persistent gated gradient clipping (`>90%` clip rate at `max_grad_norm=1.0`), and evaluate explicit selector supervision or smaller-target benchmarks. Official RefCOCO `val`, `testA`, and `testB` remain sealed.

## Reproduction

Keep private RefCOCO images, expressions, checkpoints, and per-row JSONL evaluation outputs out of Git. For historical reproduction use separate clean `PR66_TREE` (`8ea75f5`) and `PR67_TREE` (the `0940e4a` change on that baseline) directories with their locked environments. Set `CUDA_OUTPUT` to a new empty absolute path and `MODEL_CACHE` to a shared absolute path. Both stages must see the same prepared data, base model and output root.

```bash
# 1. Prepare UNC RefCOCO and verify token bounds
export REFCOCO_DIR="$HOME/data/refcoco"
export COCO_TRAIN2014_DIR="$REFCOCO_DIR/train2014"
make prepare-refcoco REFCOCO_FLAGS="--download --quarantine-cross-split"
uv run --no-sync python -m tools.verify_refcoco_tokens --data-dir "$REFCOCO_DIR"

# 2. Train both seeds (5 arms, effective batch 256 on 2 GPUs) to update 128, then continue to 2,000
# Use separate clean checkouts of the two historical revisions. Set CUDA_OUTPUT and
# MODEL_CACHE to absolute paths shared by both checkouts. Start with an empty output.
: "${CUDA_OUTPUT:?shared absolute checkpoint directory required}"
: "${MODEL_CACHE:?shared absolute model cache required}"
test "${CUDA_OUTPUT#/}" != "$CUDA_OUTPUT" && test "${MODEL_CACHE#/}" != "$MODEL_CACHE" || exit 1
teacher="$PWD/lookwhere/lookwhere_dinov2.pt"
# Phase 1 ran with the PR #66 code at 8ea75f5.
common=(--data-dir "$REFCOCO_DIR" --lookwhere-checkpoint "$teacher"
        --cache-dir "$MODEL_CACHE" --output-dir "$CUDA_OUTPUT"
        --batch-size 8 --grad-acc-steps 32 --max-seq-len 128 --fixed-padding
        --distill-steps 600 --max-steps 2000 --save-steps 32 --check-answer-every 32
        --num-workers 4 --wandb-mode offline)
(cd "${PR66_TREE:?set the PR 66 checkout path}" || exit 1
test "$(git rev-parse HEAD)" = "8ea75f51f09bde5e7fd56ab97376ab739bd46122" || exit 1
for seed in 42 43; do
    arms=(A C X B D)
    if [ "$seed" = 43 ]; then arms=(D B X C A); fi
    uv run --no-sync torchrun --nproc_per_node=2 -m textaware.train \
        "${common[@]}" --seed "$seed" --arms "${arms[@]}" --stop-after-updates 128 || exit 1
done
) || exit 1
# Phase 2 resumes the same ten checkpoints. Keep the order, seeds and data fixed.
# Use the PR #67 precision change on the PR #66 baseline.
(cd "${PR67_TREE:?set the checkout path with the precision fix}" || exit 1
for seed in 42 43; do
    arms=(A C X B D)
    if [ "$seed" = 43 ]; then arms=(D B X C A); fi
    uv run --no-sync torchrun --nproc_per_node=2 -m textaware.train \
        "${common[@]}" --seed "$seed" --arms "${arms[@]}" --save-steps 256 || exit 1
done
) || exit 1

# 3. Shard per-arm development evaluation across GPUs and merge into official report.json
for seed in 42 43; do
    for arm in A B C D X; do
        uv run --no-sync python -m textaware.evaluate_refcoco \
            --data-dir "$REFCOCO_DIR" --lookwhere-checkpoint lookwhere/lookwhere_dinov2.pt \
            --cache-dir "$MODEL_CACHE" --pilot "$CUDA_OUTPUT" \
            --output "personal/textaware/dev-eval-u2000/${seed}-${arm}" \
            --seeds "$seed" --arms "$arm" --update 2000
    done
done
uv run --no-sync python -m tools.merge_refcoco_eval \
    --input-dir "personal/textaware/dev-eval-u2000" --update 2000 \
    --output "personal/textaware/dev-report-u2000/report.json"
```
