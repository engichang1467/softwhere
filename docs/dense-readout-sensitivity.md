# Does training the readout on every patch change the K=72 result?

[Preregistration and results](https://github.com/engichang1467/softwhere/pull/44#issuecomment-7866515759) · [Ray calibration](dense-replay.md)

A single linear head serves every policy at inference. The original fit gives each
training image one balanced sparse assignment. The sensitivity arm uses the same
recipient prefix, all 37 × 37 frozen extractor tokens in raster order and a direct
FP32 grid projection before bilinear resizing. It never ranks patches during fitting.
The host still loads donors for the common batch checks. Full attention context,
token exposure and reconstruction all change. This comparison cannot attribute
a shift solely to assignment bias.

Both arms use the audited ADE20K **training** split. Each seed fits 18,176 images
once with a global batch of 32, a 768-to-150 affine probe, AdamW at 0.001 with
0.01 decay, and valid-pixel normalization across four ranks. The probe starts
from the same seeded initialization. BF16 extractor autocast and FP32 probe
matmuls are unchanged. Score all 37 sparse policies with the original five-neighbor
readout on 2,019 withheld training images from 2,010 scenes. No validation
pixels or COCO-Stuff images are used.

## Reproduce on the study host

Use the existing frozen assets, CPU Ray environment, TPU environment and ADE
audits from the calibration. Run one workload at a time under the study lock.
The first run checks a padded tail, retained CE memory and a separate 3+5 step
XProf capture. Check exits, committed receipts, finite gradients and at least
10% observed HBM headroom on **every** chip before each longer job.

```bash
export SOFTWHERE_BACKEND=tpu DENSE_LOADER=ray-cached DENSE_WORKERS=2 DENSE_CHUNK=1 WANDB_MODE=online
export SOFTWHERE_SCRATCH="$HOME/softwhere-stage44/scratch"
fit=(pilot --fit-policy dense --common --budgets 72 --retain-pixels --score-chunk 8
     --policy-batch 1 --metric-workers 4 --profile-fit)
DENSE_SEED=42 DENSE_LIMIT_FIT=256 DENSE_LIMIT_EVAL=259 WANDB_GROUP=pr44-rdpre \
  ./tpu/run_dense_replay.sh "${fit[@]}"
```

After checking the preflight, run the next block once per seed (42 then 43).
Each W&B group must be new. The two historical controls are fixed by run,
configuration, checkpoint and scoring digests. The verifier requires those
exact private artifacts and the full tested SHA of the new arm.

```bash
seed=42
group="pr44-rdense$seed"
DENSE_SEED="$seed" WANDB_GROUP="$group" ./tpu/run_dense_replay.sh "${fit[@]}" &&
SOFTWHERE_BACKEND=cpu TPU_VISIBLE_CHIPS="" TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  personal/cpu/bin/python -m lookwhere.dense_sensitivity \
  "personal/pr44-rfast$seed/pilot-$seed" "personal/$group/pilot-$seed" \
  --commit "$(git rev-parse HEAD)"
```

The verifier checks each profile flag, launch receipt, 568 AdamW updates,
four rank shards and stored comparisons. It requires identical image order,
sites, class counts in the vocabulary, valid-pixel totals per image, coverage,
donors, training order and frozen weights. Predictions and readout weights may
differ. To reproduce a fresh control, follow the earlier five-budget procedure.
It will have different run receipts and cannot substitute for the pinned control.

Pass the two returned dictionaries to `joint_decision` from the same module.
It rejects duplicate seeds, repeated run IDs and mismatched trial revisions.

## Interpret the estimate

Subtract the matched distance-two LookWhere score from the seed-matched
SoftWhere score for each readout. The interaction is the dense-trained
gap minus the balanced-trained gap. Recompute pooled pixel mIoU on each
of 20,000 paired resamples with RNG seed 42, sorted by image ID, then repeat
with scenes as units. Each draw uses the same multiplicities for all four
count arrays. Omit zero-union classes separately per model and draw.
Report nominal 95% intervals conditional on the fitted models.

Advance to independent confirmation only when both the dense-trained gap
and the interaction against matched NMS have positive lower bounds under
both sampling units for both seeds. Original LookWhere, fixed-count
LookThere and the exploratory grid are contextual controls. A failed gate
does not establish equivalence. Keep the sealed evaluation separate.
