# Does expression-conditioned K72 selection improve RefCOCO grounding?

## Outcome

**Hold at both update 128 and update 2,000 on the paired RefCOCO development panel (at each horizon, 0 of 4 primary MLP contrasts and 0 of 4 within-model matched-minus-swapped contrasts had positive adjusted lower bounds).**

We executed the two-seed (`42`, `43`), five-arm (`A`, `B`, `C`, `D`, `X`) RefCOCO grounding pilot specified in [the RefCOCO migration plan](textaware-refcoco-plan.md) and [PR #66](https://github.com/engichang1467/softwhere/pull/66) on a two-GPU CUDA host (`2× NVIDIA RTX PRO 5000 72GB Blackwell`, `effective_batch=256`, K72, frozen DINOv2 + Qwen3-1.7B). All ten checkpoints were trained to update 128, continued to the full 2,000-update schedule with [PR #67](https://github.com/engichang1467/softwhere/pull/67) FP32 master weights, and scored at **both** update 128 and update 2,000 across all **1,538 paired development images** (**5,068 pairs**, **10,136 recipient expressions**, five conditions per expression = **506,800 scored rows** per checkpoint horizon) using greedy unpadded scalar decoding (`textaware.evaluate_refcoco`). Official `val`, `testA`, and `testB` remain sealed.

- **Update-128 readout (`hold`)**: Question-aware MLP `C` trailed image-only `A` in both seeds (`42/C-A = −3.64 pp`, Bonferroni 98.75% CI `[−4.97, −2.36]`; `43/C-A = −1.35 pp`, `[−2.33, −0.38]`) with no swap gain (`42/C-swap = −0.61 pp`, `[−1.37, +0.20]`; `43/C-swap = +0.13 pp`, `[−0.46, +0.73]`). Gated `D` beat `B` (`+5.48 / +3.70 pp`), but `D − swap` was negative in both seeds (`−0.18 / −0.20 pp`) and the separate `text_only` control exceeded `matched` on all four gated checkpoints (`42-D`: `12.72%` vs `9.53%`; `43-D`: `7.74%` vs `6.23%`; `42-B`: `5.11%` vs `4.06%`; `43-B`: `4.65%` vs `2.53%`).
- **Update-2,000 readout (`hold`)**: After continuing to 2,000 updates with PR #67 FP32 master weights, matched accuracy increased across all arms—MLP `A` reached `27.12% / 29.99%` (`99.5–99.7%` valid, `0.00%` text-only) and gated `B`/`D` reached **`41.02–42.84%`** (`IoU 0.402–0.414`, `99.9–100.0%` valid), outperforming the separate gated `text_only` control (`15.88–18.32%`) by **`+24 to +25 pp`**. **Yet expression-conditioned site selection still failed to improve grounding:**
  - Primary MLP (`contrasts`): `42/C-A = −0.14 pp` (`98.75% CI [−1.65, +1.33]`), `42/C-swap = −0.05 pp` (`[−1.04, +0.92]`), `43/C-A = −5.58 pp` (`[−7.08, −4.05]`), `43/C-swap = +0.15 pp` (`[−0.74, +1.06]`). Donor-trained `X` matched `A` (`27.14% / 29.66%`) and beat `C` on swap (`C − X swap = −0.35 / −0.34 pp`).
  - Secondary gated (`gated_contrasts`): `D − B` flipped sign across seeds (`42/D-B = +1.59 pp [+0.19, +2.98]`; `43/D-B = −1.08 pp [−2.42, +0.24]`, tracking the `text_only` seed ordering `18.32% vs 17.34%` and `15.88% vs 17.12%`), while `D − swap` was negative in both seeds (`−0.34 pp [−1.21, +0.50]` and `−0.31 pp [−1.17, +0.54]`).
- **No coverage bottleneck or learned target steering on RefCOCO at K72**: All `10,136` paired development targets meet the COCO `large` area threshold (`area ≥ 9,216 px²`; `9,196` also have both sides `≥ 96 px`, and `95` move into the medium bin after letterboxing). Image-only `A` already hits the target with at least one of its 72 patches on `99.2%` of expressions at update 128 (`99.6–99.8%` at update 2,000). Even after 2,000 updates (`512,000` training exposures), `C` and `D` still leave `target_fraction ≈ donor_fraction` to three decimal places (`42-C`: `0.257 / 0.257`; `43-C`: `0.270 / 0.270`; `42-D`: `0.263 / 0.262`; `43-D`: `0.258 / 0.258`) while changing `20–24%` of sites (`Jaccard 0.760–0.797`).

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

### Update-2,000 checkpoint digests

| Arm | Seed 42 (`checkpoint_64000.pt`) | Seed 43 (`checkpoint_64000.pt`) |
| --- | --- | --- |
| `A` (Img MLP) | `6ffae2330d3766a805a0a7fa49ae4d220aa22d70e380da4f68d28f3d5f5226c7` | `d07e64f61d0ba1625d38ff31bf5227e70ddc3b0cd26c76cde4f1b709f0858c37` |
| `B` (Img Gated) | `ed8ee765967ea3ea2d96a4832f7536acd603110f945a44b151a788bc6c445476` | `4795b32832ffff01cec88de22ee275b5d60cb92df66b8de05b9642cff990e13d` |
| `C` (Recip MLP) | `9bbaa426a59a1cced6dd668cc8ced039edfa0448317019e037cd346cfa94f736` | `9fa87d0ff2e5609d4004e705209bd2ab57821d6a252074eee5ed1ce52a00ac26` |
| `D` (Recip Gated) | `2c9fb36dc1a95fd3346eba9e7a38c0baa3984097e5846fd28c00339a7e99305d` | `1888143899fa44c0b881418348fb63cd052d3ddd37dc9c7b2209d566e313fdf2` |
| `X` (Donor MLP) | `768f90e0c4829614b32645ca6a9376cba28800db7a2141c989994ee989696b9a` | `adee59aaaa4d1c992ac5a9239321bc4e0ed4ef74c62fbe564566965443e0c400` |

Merged update-2,000 report SHA-256 (`dev-report-u2000/report.json`): `103a84785e10beb84bdd008e8cf86bc3bbacc07da3e6dfec8f4b6819ff3d6687`.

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

## Continuation to 2,000 updates with FP32 master weights

All ten checkpoints were resumed from update 128 to update 2,000 (`max_steps=2000`, preserving `--check-answer-every 32` and the exact data order) on the same `2× RTX PRO 5000` host with [PR #67](https://github.com/engichang1467/softwhere/pull/67) FP32 master weights enabled (`2026-12-23 15:19 EST` → `2026-12-24 14:33 EST` for training; `2026-12-24 14:33 EST` → `2026-12-25 02:35 EST` for sharded paired `eval@2000`).

### Training summary at update 2,000

Step times and peak memory are measured across the FP32-master-weight continuation (updates 129–2,000). Last-50 CE/KL cover updates 1,951–2,000; clip rates show both the full schedule (u1–2,000) and the final 200 updates (u1,801–2,000).

| Arm | Peak GPU (GiB) | Last-50 CE | Last-50 KL | Clip rate (u1–2k / last 200) | Median step (s) | Throughput (img/s) | Max `\|tanh(attn_gate)\|` (`u128 → u2000`) | Max `\|tanh(ff_gate)\|` (`u2000`) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- | --- |
| `42-A` | 7.02 | 1.1383 | 0.0670 | 4.8% / 0.5% | 3.21 | 79.7 | — | — |
| `42-C` | 7.05 | **1.1349** | 0.0683 | 4.0% / 0.5% | 3.21 | 79.8 | — | — |
| `42-X` | 7.04 | 1.1431 | 0.0678 | 4.5% / 0.5% | 3.24 | 78.9 | — | — |
| `42-B` | 11.70 | 1.0716 | 0.0714 | 95.0% / 90.5% | 6.10 | 41.9 | `0.0063 → 0.0829` (L24) | `0.0428` (L24) |
| `42-D` | 11.73 | **1.0672** | 0.0738 | 94.9% / 95.5% | 6.13 | 41.8 | `0.0098 → 0.0781` (L24) | `0.0437` (L24) |
| `43-A` | 7.02 | **1.1445** | 0.0737 | 6.8% / 0.5% | 3.21 | 79.7 | — | — |
| `43-C` | 7.05 | 1.1752 | 0.0760 | 8.8% / 0.0% | 3.22 | 79.6 | — | — |
| `43-X` | 7.04 | 1.1476 | 0.0722 | 6.2% / 0.0% | 3.23 | 79.2 | — | — |
| `43-B` | 11.70 | **1.0816** | 0.0745 | 95.7% / 93.0% | 6.10 | 41.9 | `0.0060 → 0.0598` (L20) | `0.0371` (L24) |
| `43-D` | 11.73 | 1.0838 | 0.0773 | 95.1% / 92.5% | 6.13 | 41.7 | `0.0061 → 0.0620` (L20) | `0.0421` (L24) |

- **Gates continued moving under the PR #67 training recipe**: `42-B` (`L24 = 0.0829`) and `42-D` (`L24 = 0.0781`) moved cleanly past the `0.0625` BF16 ULP freeze barrier, while `43-B` (`0.0598`) and `43-D` (`0.0620`) continued opening smoothly through step 2,000. Keeping the ~266M gated parameters in FP32 slowed gated steps from `~3.9 s` to `~6.1 s` (`41.8 img/s`) with unchanged `11.7 GiB` peak memory.
- **Persistent gated gradient clipping through update 2,000**: While MLP gradient clipping vanished by the end of training (`0.0–0.5%` in updates 1,801–2,000; median norm `0.59–0.71`), all four gated arms remained clipped on **`90.5–95.5%`** of the final 200 updates (median pre-clip norm `3.57–4.15`), extending the update-128 clipping observation in [PR #72](https://github.com/engichang1467/softwhere/pull/72#issuecomment-8092913667) across the full schedule.
- **Seed-level CE divergence**: In seed 42, question-aware `C` (`1.1349`) and `D` (`1.0672`) finished slightly below `A` (`1.1383`) and `B` (`1.0716`). In seed 43, the ordering reversed on both connectors (`43-A 1.1445 < 43-X 1.1476 < 43-C 1.1752`; `43-B 1.0816 < 43-D 1.0838`).

## Development evaluation at update 2,000

All ten update-2,000 checkpoints (`checkpoint_64000.pt`) were scored on the identical `1,538`-image / `5,068`-pair development panel (`50,680` rows per checkpoint = `506,800` rows total) with greedy unpadded scalar decoding (`textaware.evaluate_refcoco`) and merged with `tools.merge_refcoco_eval` (`dev-report-u2000/report.json`, SHA-256 `103a84785e10beb84bdd008e8cf86bc3bbacc07da3e6dfec8f4b6819ff3d6687`). Decision: **`hold`**.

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

1. **Gated accuracy rose during the longer run. The matched-versus-swapped control did not establish useful routing.** At update 128, `GatedCrossAttentionBlock.forward` (`textaware/flamingo.py`, lines 273–276) still executes `x = x + self.ff(x) * self.ff_gate.tanh()` when `media_valid=False`, letting the ~266M gated FFN parameters fit RefCOCO text priors (*left*, *right*, *front*), and the separate `text_only` control scored above `matched` on all four checkpoints. Note that the `text_only` prompt removes the visual marker and shifts token positions (so it does not by itself isolate visual-attention reliance without a fixed-marker wrong-image intervention, as analyzed in [PR #70](https://github.com/engichang1467/softwhere/pull/70) and [PR #72](https://github.com/engichang1467/softwhere/pull/72)). By update 2,000, gated `matched` accuracy climbed to **`41.02–42.84%`** (mean IoU `0.402–0.414`, `99.9–100.0%` valid boxes) versus `15.88–18.32%` `text_only`. Training duration and parameter precision changed together. These comparisons cannot isolate a precision effect or attribute a gain to the selected pixels. Even so, `D − B` flipped sign across seeds (`+1.59 pp` vs `−1.08 pp`, tracking the `text_only` ordering) and `D − swap` was negative in both seeds (`−0.34 / −0.31 pp`).
2. **No spatial coverage bottleneck or target steering on RefCOCO at K72, even after 2,000 updates.** All `10,136` recipient expressions in the paired development split meet the COCO `large` area threshold (`area ≥ 9,216 px²`; `9,196` also have both sides `≥ 96 px`, and `95` move into the medium bin after letterboxing). Without reading the expression, image-only `A` already hits the target box on `99.2%` of expressions at update 128 and `99.6–99.8%` at update 2,000. Across all 2,000 updates (`512,000` exposures), question-aware `C` and `D` change `20–24%` of sites (`Jaccard 0.760–0.797`), yet `target_fraction` and `donor_fraction` are nearly equal (`42-C`: `0.257 / 0.257`; `43-C`: `0.270 / 0.270`; `42-D`: `0.263 / 0.262`; `43-D`: `0.258 / 0.258`), and donor-trained `X` matches `A` (`27.14% / 29.66%`) while outperforming `C` on swap (`C − X swap = −0.35 / −0.34 pp`).
3. **Seed variance and output stability.** Early output-format instability at update 128 (`43-C`: `64.0%` valid boxes; `43-D`: `12.5%` padding) fully resolved by update 2,000 (`99.2–100.0%` valid across all ten arms; padding `1.3–6.6%`). However, `43-C` still trailed `43-A` by `−5.58 pp` (`24.41%` vs `29.99%`) with lower log-prob margin (`+2.072` vs `+2.520` nats) and higher training CE (`1.1752` vs `1.1445`), a seed-specific deficit that warrants checking optimization stability.
4. **Decoder note.** All CUDA evaluations here use `textaware.evaluate_refcoco`'s greedy unpadded scalar decoding (no batched KV cache), matching the scalar reference standardized in [PR #72](https://github.com/engichang1467/softwhere/pull/72).

## Next steps

1. **Keep defaults and pause further unconstrained K72 RefCOCO training.** Both update 128 and update 2,000 yield `hold` (zero positive adjusted lower bounds in the four primary MLP and four matched-versus-swapped comparisons), aligning with the gated study plan in [Issue #73](https://github.com/engichang1467/softwhere/issues/73).
2. **Test a genuinely coverage-limited / hidden-detail regime with a frozen reader** (as structured in [Issue #73](https://github.com/engichang1467/softwhere/issues/73)–[#80](https://github.com/engichang1467/softwhere/issues/80)): isolate whether request-specific patches improve actual box accuracy when image-only selection cannot already cover `>99%` of targets, before launching new selector training.
3. **Targeted selector stabilization if training resumes later** (per [the RefCOCO plan §4.5](textaware-refcoco-plan.md#4-decide-whether-the-selected-patches-help)): zero-initialize `question_projection` so `C`/`D` start identically to `A`/`B` without injecting step-0 selection noise, address persistent gated gradient clipping (`>90%` clip rate at `max_grad_norm=1.0`), and evaluate explicit selector supervision or smaller-target benchmarks. Official RefCOCO `val`, `testA`, and `testB` remain sealed.

## Reproduction

Keep private RefCOCO images, expressions, checkpoints, and per-row JSONL evaluation outputs out of Git.

```bash
# 1. Prepare UNC RefCOCO and verify token bounds
export REFCOCO_DIR="$HOME/data/refcoco"
export COCO_TRAIN2014_DIR="$REFCOCO_DIR/train2014"
make prepare-refcoco REFCOCO_FLAGS="--download --quarantine-cross-split"
uv run --no-sync python -m tools.verify_refcoco_tokens --data-dir "$REFCOCO_DIR"

# 2. Train both seeds (5 arms, effective batch 256 on 2 GPUs) to update 128, then continue to 2,000
#    (Update 128 -> 2,000 continuation uses PR #67 FP32 master weights on main >= 418a181.)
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
for seed in 42 43; do
    arms=(A C X B D)
    if [ "$seed" = 43 ]; then arms=(D B X C A); fi
    uv run --no-sync torchrun --nproc_per_node=2 -m textaware.train \
        "${common[@]}" --seed "$seed" --arms "${arms[@]}" --save-steps 256
done

# 3. Shard per-arm development evaluation across GPUs and merge into official report.json (u128 or u2000)
for update in 128 2000; do
    for seed in 42 43; do
        for arm in A B C D X; do
            uv run --no-sync python -m textaware.evaluate_refcoco \
                --data-dir "$REFCOCO_DIR" --lookwhere-checkpoint lookwhere/lookwhere_dinov2.pt \
                --cache-dir personal/hf --pilot personal/textaware/refcoco \
                --output "personal/textaware/dev-eval-u${update}/${seed}-${arm}" \
                --seeds "$seed" --arms "$arm" --update "$update"
        done
    done
    uv run --no-sync python -m tools.merge_refcoco_eval \
        --input-dir "personal/textaware/dev-eval-u${update}" --update "$update" \
        --output "personal/textaware/dev-report-u${update}/report.json"
done
```
