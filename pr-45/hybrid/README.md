# SoftWhere PR 45 · Protected anchors and spatial gap filling

[PR #45](https://github.com/engichang1467/softwhere/pull/45) · [Protocol](https://github.com/engichang1467/softwhere/blob/4e4f9f404267f4e6434c0432fe1f331fe655814a/docs/dense-hybrid.md) · [Locked design](https://github.com/engichang1467/softwhere/pull/45#issuecomment-7868964749) · [Post hoc diagnosis](https://github.com/engichang1467/softwhere/pull/45#issuecomment-7869165205)

**Keep the defaults.** The main intervention protects 16 of 18 ordered sites on each of four SoftWhere maps and fills eight vacancies by farthest-first insertion. It improves pooled pixel mIoU over native SoftWhere, but fails the required margin over uniform grid. Timing does not establish faster equivalent inference. The official validation set and COCO-Stuff were held back.

| Metric | Seed 42 | Seed 43 |
|---|---:|---:|
| Balanced pixel mIoU at gap-8 | 31.367% | 31.514% |
| mIoU gain over native SoftWhere | +1.349 pp | +1.394 pp |
| mIoU relative to matched gap-8 | +0.262 pp | +0.256 pp |
| mIoU relative to grid | +0.006 pp | −0.219 pp |
| Crowded recall relative to native SoftWhere | −2.297 pp | −2.403 pp |
| Median request latency at gap-8 | 33.654 ms | 34.053 ms |
| Median request latency for grid | 30.446 ms | 30.675 ms |
| Paired block wins over grid | 0 / 32 | 0 / 32 |

Each seed passed four of eight required quality conditions. The matched-completion and grid comparisons failed the +0.50 point lower-bound requirement. Both small and crowded recall declined more than the allowed 0.50 points. Gap-8 also took 10.54% and 11.01% longer than grid. None of the 12 policies achieved exact mask agreement between batch sizes.

In the timed panel, 1,018 of 1,024 gap-8 masks changed in each seed even though all ordered sites agreed. A full follow-up reproduced both endpoints exactly. Over the 2,019-image cohort, 0.3584% and 0.3515% of valid pixels changed. The full cohort includes one seed-43 image with different ordered sites. These results use the same development scenes and cannot support a claim about independent data.

## Reading the release

- [Report](softwhere-pr45.pdf) and the 15 numbered PNGs cover the decision, coverage, controls, geometry, timing, order effects, numerical checks and device measurements. Additional dashboard and roofline pairs come from rank zero of every logged attempt.
- [Run ledger](runs.csv) lists every run, including functional checks and the excluded seed-42 attempt. [Measurements](measurements.json) includes profile artifact links, profile hashes, software pins, source receipts, timing scope and diagnostics. Each W&B rank-zero artifact was downloaded and compared with the source files. The combined XPlane archive is linked in the PR.
- [Quality](quality.json) is the authenticated analysis of the registered study. [Estimates](estimates.csv) has point estimates and nominal 95% intervals. [Policies](policies.csv) adds geometry and shape results. Missing focal values mean that the policy had no stage-by-stage follow-up. [Gates](gates.csv) records the individual conditions. All conditions are required in both seeds.
- [Latency](latency.csv), [ratios](ratios.csv) and [blocks](blocks.csv) separate the pooled median from paired block ratios. [Order checks](order.csv) report medians conditional on position or predecessor. Each normalized request time is divided by its own policy median within its 32-scene block.
- [Profile metrics](profiles.csv) describe three warmups followed by five active steps for each chip. Profiles run concurrently on four distinct paths after measurement. They cannot identify a policy effect independently of chip or host contention. [Sampled telemetry](telemetry.json) records tpu-top readings, clock alignment and measured windows. Each sample gives elapsed seconds, block (−1 outside timing), an active-rank bit mask, and four-element HBM, duty and TensorCore readings in percent. Bit r denotes rank r. Diagnostic jobs have no benchmark clock, so all four ranks are marked across the launcher window there. Samples are sorted by timestamp and may miss short-lived allocation peaks.
- [Independent results](independent.json) re-evaluates the 12 new policies, 20,000 paired draws, both probes, small components and gate logic. The four earlier within-image PR 44 replicates enter only the main analysis. Recompute their comparisons from the original archive. The additional single-image replay is exploratory. Its shape changes cannot override the original parity failure. The numerical intervals pair by training-calibration scene.

## Regenerate without private inputs

Verify all files before regenerating the figures in a separate copy. Use the project's CPU uv environment on a cloud host with matplotlib and NumPy. PDF metadata may differ on a new render.

```bash
sha256sum -c SHA256SUMS
uv run --no-sync python render.py
```

## Trace and inference boundaries

All models and readouts are frozen. Each seed evaluates 2,019 calibration images from 2,010 scenes on 12 policies with 72 sites on a 37 × 37 grid. Every layout satisfies the D2 minimum separation. Replacement policies exclude all 72 original sites from the vacancy pool. The fixed grid has 8 × 9 points. Ray supplies scoring batches of 32, eight per chip. The scoring rate is in complete recipients per second across both probes and all policies. Single-image timing starts from a host RGB image and ends with a host uint8 mask. Disk decode, logging, verification and profiling occur outside the clock.

Full scoring profiles use SoftWhere gap-4, matched gap-4, native matched and random D2 in rank order. Timing profiles use SoftWhere gap-8, matched gap-8, native SoftWhere and grid. Diagnostic profiles use grid at extraction/readout batch sizes 8/8, 8/1, 1/1 and SoftWhere gap-8 at 1/1. They replicate focal inputs and evaluate all score heads. They are distinct from the fast deployment path.

### Tested inputs and reproduction

Use a clean authorized four-chip v6e checkout with the original ADE20K training release, frozen weights, archived readout and displacement runs, separate CPU/Ray and TPU uv environments, private scratch space and the ignored `.env`. The input order, readout weights and checkpoints must match the hashes below. The raw examples and per-image predictions stay private.

Use [the measured commit](https://github.com/engichang1467/softwhere/tree/e4300714b20c410dcac0c39457024fefe69d9385) for scoring and timing. Use [the diagnostic commit](https://github.com/engichang1467/softwhere/tree/97b3a2222f177cf54156b5ecf86bc461df9b8ad1) for the shape test and statistics. Configure the host using [the replay guide](https://github.com/engichang1467/softwhere/blob/97b3a2222f177cf54156b5ecf86bc461df9b8ad1/docs/dense-replay.md). The scripts acquire the study lock. Run each command to completion and check the receipts before continuing. Use a fresh prefix to avoid overwriting evidence.

```bash
set -euo pipefail
export SOFTWHERE_BACKEND=tpu DENSE_LOADER=ray-cached DENSE_CHUNK=1 DENSE_WORKERS=2
export WANDB_MODE=online SOFTWHERE_SCRATCH="${SOFTWHERE_SCRATCH:?Set private scratch directory}"
unset DENSE_LATENCY_SOURCE DENSE_SHAPE_SOURCE DENSE_LIMIT_FIT DENSE_LIMIT_EVAL
trial=pr45-repeat
git switch --detach e4300714b20c410dcac0c39457024fefe69d9385
DENSE_SEED=42 WANDB_GROUP=$trial-pre ./tpu/run_dense_replay.sh hybrid --preflight
DENSE_SEED=42 WANDB_GROUP=$trial-pt DENSE_LATENCY_SOURCE=$trial-pre ./tpu/run_dense_replay.sh hybrid --preflight
for seed in 42 43; do
  DENSE_SEED=$seed WANDB_GROUP=$trial-s$seed ./tpu/run_dense_replay.sh hybrid
done
for seed in 42 43; do
  DENSE_SEED=$seed WANDB_GROUP=$trial-t$seed DENSE_LATENCY_SOURCE=$trial-s$seed ./tpu/run_dense_replay.sh hybrid
done
git switch --detach 97b3a2222f177cf54156b5ecf86bc461df9b8ad1
DENSE_SEED=42 WANDB_GROUP=$trial-dpre DENSE_LATENCY_SOURCE=$trial-pre DENSE_SHAPE_SOURCE=$trial-pt ./tpu/run_dense_replay.sh hybrid --preflight
for seed in 42 43; do
  DENSE_SEED=$seed WANDB_GROUP=$trial-d$seed DENSE_LATENCY_SOURCE=$trial-s$seed DENSE_SHAPE_SOURCE=$trial-t$seed ./tpu/run_dense_replay.sh hybrid
done
export UV_PROJECT_ENVIRONMENT="$PWD/personal/cpu" SOFTWHERE_BACKEND=cpu TORCH_DEVICE_BACKEND_AUTOLOAD=0
export TPU_VISIBLE_CHIPS="" WANDB_MODE=disabled OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --no-sync python -m lookwhere.dense_hybrid_stats --commit e4300714b20c410dcac0c39457024fefe69d9385 \
  --score42 personal/$trial-s42/hybrid-42 --time42 personal/$trial-t42/hybrid-42 \
  --score43 personal/$trial-s43/hybrid-43 --time43 personal/$trial-t43/hybrid-43 \
  --output personal/$trial-quality.json
```

Measured group suffixes under `pr45-k72-` are `pre`, `pt`, `s42b`, `s43`, `t42`, `t43`, `dpre`, `d42`, `d43`. The first seed-42 scoring attempt (`s42`) was excluded. Use the successful score group for every dependent run.

| Input | SHA-256 |
|---|---|
| `lookwhere_dinov2.pt` | `14c6bc607aca099e54ae717c4707f76b89b5552259e2bb586c87c53f0442aea1` |
| `t242.weights.pt` | `59c4ef1a837bec62160d51e59448a2c74e59ada262c785622caeeb3f08c8b75a` |
| `t243.weights.pt` | `1806aa950cb16f48814bbb57dda862a82935d9fec020daeb0f1798ca088e415b` |
| [Balanced probe 42](https://forge.coreweave.com/wandb/cataluna84/softwhere/runs/27iv27pm) | `da818b53f96f8ab65002416604349bb5dc6457fac9325271834b264f3806cbe3` |
| [Dense-trained probe 42](https://forge.coreweave.com/wandb/cataluna84/softwhere/runs/959ynr2k) | `bc4521cbdc9213b027a944c0c4dc14b9654498430fea99fde06a326c3ac1866a` |
| [Balanced probe 43](https://forge.coreweave.com/wandb/cataluna84/softwhere/runs/wl65c04u) | `f33af8606d5c37b89cad628789cdb16785e5684c8688c147692d8f4654d15815` |
| [Dense-trained probe 43](https://forge.coreweave.com/wandb/cataluna84/softwhere/runs/m6bdcyes) | `333ff6375e33829a34be258781d316af26638ad2f47c779a4bae58416756f54a` |
| PR 44 manifest | `d483ecb4587cb73755d6e8422acf77f8a1b5785210ad0929e5c47d99eea7ea42` |
| uv.lock | `a4057452922caddb91577bad248a0a334e6cbc6ed9942005c1001df35498b7af` |

Runtime pins include `libtpu==0.0.54`, `numpy==2.5.5`, `ray==2.61.0`, `scipy==1.18.1`, `timm==1.0.32`, `torch==2.15.0+cpu`, `torch-tpu==0.3.0`, `torchvision==0.29.2+cpu`, `wandb==0.31.3`, `xprof==2.24.3`. TorchTPU provides the accelerator backend for this PyTorch build. The host CPU environment handles ingestion, statistical analysis and verification. The original measurement uses Ray for scoring, then disables Ray during single-request timing.

To independently check the two panels, run the following from the repository root after saving the release directory in the environment variable RELEASE and completing the commands above.

```bash
PYTHONPATH="$PWD:$PWD/lookwhere" uv run --no-sync python "$RELEASE/independent.py" personal/$trial-quality.json personal/$trial-audit.json \
  personal/$trial-s42/hybrid-42 personal/$trial-t42/hybrid-42 personal/$trial-d42/hybrid-42 \
  personal/$trial-s43/hybrid-43 personal/$trial-t43/hybrid-43 personal/$trial-d43/hybrid-43
```

These files omit image identifiers, split assignments, private labels, masks, features, model weights and raw traces. Replaying from licensed originals requires the same authorized private inventory. The public bundle reproduces the charts and exposes aggregate outcomes, paired differences and limitations.
