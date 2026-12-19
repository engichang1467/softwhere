# How much does the spatial placement of 72 patches matter?

This is the [registered calibration follow-up](https://github.com/engichang1467/softwhere/pull/44#issuecomment-7867712181)
to the [donor-layout replay](https://github.com/engichang1467/softwhere/pull/44#issuecomment-7867361714).
Different native overlap made the donor contrast difficult to interpret. The two
tests here share the same images and frozen readouts. Neither fits a model.

## What changes

* Move **24 of 72** positions on the same image, six per cardinal direction,
  by four grid cells. Eight cells is secondary. Preserve slot order and D2
  spacing. Each landing site must be outside every original 3×3 neighborhood.
  Match both selectors and both repetitions within each image. After 12 failed
  seeded attempts, reduce the count by four for all four layouts together.
  Keep failures, including zero moves. Measure nearest-site distances both ways.
  The geometry-only precheck found 1,997 and 1,991 full-strength cases out of
  2,019. The registered 1,999 minimum fails. Treat the result as diagnostic.
  Eight moves at radius four, two per direction, are a separate sensitivity check.
* Estimate one marginal selection frequency per cell and method from 18,176
  fit images. No label enters the prior. Standardize each original FP32 map
  spatially (population variance, flat maps go to zero), subtract
  `0.5 log((count + 1) / mean(count + 1))`, and run unchanged host NMS.
  Test a fixed NumPy 42 permutation and a periodic (18,18) roll of that same
  penalty. Measure the effective number of selected sites, inverse squared
  probability mass. Equal concentrations tie exactly via integer second moments.
* Compare PR #32 SoftWhere (four quotas of 18) to matched LookWhere (one quota
  of 72). Preserve 154/518 views, the recipient prefix, ViT-B/14 BF16 extractor,
  FP32 768→150 probe and five-neighbor interpolation. Each of 20 layouts feeds
  both archived readouts. The balanced sparse readout is primary. The second
  readout was fitted on all 1,369 sites. Also report the original random D2
  reference. Overlap for random D2 is relative to native SoftWhere.

## Reproduce on the existing four-chip host

Use the original private PR #44 inputs. Require the authenticated ADE manifest,
overlap groups, four completed probe archives, weights and pinned
[readout audit](https://github.com/engichang1467/softwhere/blob/b5f448fb23d6c79b355f97e13e86db9a9d810ece/pr-44/readout/quality.json).
The script resolves these under `personal/`. Keep the locked uv TPU environment
and the separate CPU + Ray environment. Configure W&B through the private
`.env` and keep the existing scratch mount. Run each new group once.

```bash
export DENSE_LOADER=ray-cached DENSE_WORKERS=2 DENSE_CHUNK=1 WANDB_MODE=online
export SOFTWHERE_BACKEND=tpu
SHA=$(git rev-parse HEAD)
DENSE_SEED=42 WANDB_GROUP=pr44-shiftpre ./tpu/run_dense_replay.sh disruption --preflight
# Verify the receipt, tail, monitoring and four XPlane captures before continuing.
DENSE_SEED=42 WANDB_GROUP=pr44-shift42 ./tpu/run_dense_replay.sh disruption
DENSE_SEED=43 WANDB_GROUP=pr44-shift43 ./tpu/run_dense_replay.sh disruption
UV_PROJECT_ENVIRONMENT="$PWD/personal/cpu" SOFTWHERE_BACKEND=cpu \
  TPU_VISIBLE_CHIPS="" TORCH_DEVICE_BACKEND_AUTOLOAD=0 uv run --no-sync \
  python -m lookwhere.dense_shift_stats --commit "$SHA" \
  --seed42 personal/pr44-shift42/disruption-42 \
  --seed43 personal/pr44-shift43/disruption-43 --output personal/disruption44/quality.json
```

Use a fresh group name after failure and point analysis at its directories.
Do not pool partial shards. The 256-fit / 259-evaluation preflight checks
a three-image tail across four ranks. Its prior and scores are ineligible.
The final launcher receipt requires clean workers, Ray shutdown, and unchanged
code and dependency lock. Recheck native ordered IDs and per-image class counts
in both readouts. This check does not assert pixelwise identity. Measure scoring
before XProf (three warmups, five active steps of corrected SoftWhere with
the balanced probe). Replay timing includes both methods, every layout and
both readouts. Single-query speed requires its own test.

## Interpretation

Use only the 2,019 training-derived calibration images in 2,010 scenes.
Pool repetitions within image, then bootstrap whole scenes in the same order
for all comparisons (20,000 draws, NumPy seed 42). Recompute each class IoU
from pooled intersections and unions, omitting zero unions. Report nominal
95% percentile intervals. Small-region and crowded any-hit and two-hit recall
are secondary. Use 3–25-cell components and require at least three or six
per image respectively. Keep ineligible images in the resampling frame.

A needs the geometry threshold and positive lower bounds on native minus moved
SoftWhere mIoU and its differential loss against matched LookWhere at radius
four in both seeds and readouts. B requires lower native-to-corrected SoftWhere
concentration in each seed and positive lower bounds against native SoftWhere,
shuffled SoftWhere and native matched LookWhere in both seeds and readouts.
The sensitivity analyses cannot override these decisions. Intervals condition
on the fitted probes and estimated prior. Keep official ADE validation and
COCO-Stuff closed. No production setting changes.
