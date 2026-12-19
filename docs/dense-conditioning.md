# K=72 layout reassignment on the ADE20K calibration split

The [analysis plan](https://github.com/engichang1467/softwhere/pull/44#issuecomment-7867130992)
asks whether SoftWhere gains more from keeping its own spatial layout than
LookWhere with matched suppression does. The individual arm scores were already
available when this question was specified. Treat this as exploratory.

## What the swap changes

For every recipient, the archived scorer extracted the recipient's RGB patches
at sites chosen from a second image. The recipient kept its low-resolution
prefix, ground truth, extractor and fitted readout. Only the layout changed.
The assignment is a within-partition permutation across distinct scenes, so
the population of layouts is unchanged. Swapping complete patch embeddings
would test a different hypothesis.

Use seed 42 with `t242_d2` and 43 with `t243_d2`. The matched control is
`lookwhere_nms`. Both select 72 sites at minimum distance 2 on the 37×37 grid.
Native SoftWhere has four ordered quotas of 18. LookWhere ranks one map.
Two descriptive controls give each method one ranking, with a sitewise maximum
of spatially normalized softmax scores (`common`) or original scores (`raw`).
The two readouts were fitted separately on the same 18,176 images using
balanced sparse policies or the full grid. Both score sparse selections.

Let S and L be own minus borrowed pixel mIoU for SoftWhere and matched
LookWhere. S − L also equals the own-layout method gap minus the borrowed-layout
method gap. A positive contrast can arise when the borrowed layouts work worse.
It cannot by itself establish higher absolute accuracy or semantic localization.
Different amounts of shared sites can change the severity of the intervention.
The uniform grid check is a layout identity, with no second prediction run.

## Reproduce from existing private receipts

Run from the study host's repository root with the locked CPU environment.
The input [quality manifest](https://github.com/engichang1467/softwhere/blob/b5f448fb23d6c79b355f97e13e86db9a9d810ece/pr-44/readout/quality.json)
must match the exact bytes of the earlier report. Pass seed 42 first in both
pairs. The default group directory is `personal/ade-neighbors`. The original
launcher receipts and rank files are required alongside their run directories.

```bash
uv run --no-sync python -m lookwhere.dense_conditioning \
    --shared personal/pr44-rfast42/pilot-42 personal/pr44-rfast43/pilot-43 \
    --dense personal/pr44-rdense42/pilot-42 personal/pr44-rdense43/pilot-43 \
    --manifest personal/readout44/release/quality.json
```

The command emits aggregate JSON. It authenticates all four runs, hashes the
checkpoint bytes without loading weights, reconstructs the directed assignment
in the original record order, and checks exact ordered donor sites. It checks
all 37 policy scores in each run, all 16 reassigned policy columns, and the
archived common and raw D2 intervals. Missing or inconsistent inputs stop
analysis. No model is fitted or run and no image or label files are opened.

## Interpretation

Sort recipients by ID, join donor cycles transitively with repeated scene IDs,
then resample whole connected components 20,000 times with NumPy generator seed
42. Use the same draws for every policy and readout within a seed. Recompute
pooled intersection over union by class on every draw, omitting zero unions.
Use nominal two-sided 95% percentile intervals. Seeds share the recipient
population. Do not pool them as independent studies.

Require strictly positive lower bounds on both native S and native S − L under
both readouts and both seeds. This is a conjunction of eight bounds, with no
claim of simultaneous 95% coverage. Site overlap and cached small-component
coverage are descriptive. The intervals condition on one realized assignment
and fixed fits. The calibration data come from ADE20K training. Official
validation, independent data and inference timing are outside this comparison.
