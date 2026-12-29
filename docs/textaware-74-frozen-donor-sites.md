# Complete the frozen donor × site comparison at K72

[Issue #74](https://github.com/engichang1467/softwhere/issues/74) · [Study decisions](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8111330163) · [Decoder reference](https://github.com/engichang1467/softwhere/pull/72#issuecomment-8110354426)

Separate the effect of replacing the image and its visual prefix from the effect of exchanging the recipient's selected locations. This is a historical RefCOCO UNC diagnostic. Keep the 1,538 previously examined photos out of fresh feasibility and confirmation.

## Verification

1. Validate the update-128 B42, B43, D42 and D43 reruns against their recorded digests and confirm the original panel identity. Preserve the original D42/D43 joint replacement findings, including the failed two-reader criterion.
2. Hold the expression, marker and coordinates in the recipient frame. Cross the original and reciprocal donor photo with own and paired sites. Use the matching prefix for each source. Never select locations on the donor. Version the output separately from #72.
3. Test identity, blank-content, raster order and same-category foils. The image-only selector must keep exactly the same sites when the expression changes. Stop on a mismatch.
4. Check unpadded greedy scalar parity on a small shard before any full evaluation. Retain all invalid boxes as misses and publish validity, IoU ≥ 0.5 success, reference-minus-foil margins and interactions. Resample reciprocal donors as 769 blocks and recipient-only outcomes as whole photos.

## Handoff

Hand the checked donor fixtures to #80. Patch pixels and prefix will be varied independently there. A positive joint image effect alone cannot establish useful site selection.

This branch starts at `0f548072e393b5417979ef5f2ad3e2901ad4bf55`. Keep #68–72 inputs and registered results unchanged. Work from the locked uv environment with one hardware extra. Keep private manifests, samples and traces outside version control. Do not fit selectors or open official evaluation splits.

## Reproduce the enrollment check

Use the [pinned training Parquet](https://huggingface.co/datasets/jxu124/refcoco/blob/9fba8200c5326e996f789191f095bd464ef1d09e/data/train-00000-of-00001-94431d5f4bd5b93f.parquet) for the original RefCOCO UNC experiment. Do not substitute RefCOCO+. The helper verifies the source, the original training audit, the historical development manifest, all selected annotation IDs, category IDs, photo IDs and box coordinates. Keep the sidecar private.

```bash
umask 077
export PYTHONPATH="$PWD:$PWD/lookwhere"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
uv sync --frozen --extra cpu --extra textaware
uv run --no-sync python -m pytest -q tests/test_{,run_,report_}refcoco_donor_sites.py \
  tests/test_refcoco_reuse.py tests/test_refcoco_decoder_dependence.py \
  tests/test_prepare_donor_categories.py
uv run --no-sync python -m tools.prepare_donor_categories \
  --training "$TRAIN_PARQUET" --root "$DATA" --out "$CATEGORIES"
```

Set `CATEGORY_PIN` to the verified SHA-256 of the category file. Use a new private file in a directory with mode 0700. `DATA` points to the historical UNC data, `K72` to the #71 K72 archive, and `FULL72` and `DONOR72` to the sealed scalar and donor archives. Use the pinned teacher, Qwen3 cache and FP32 pilot checkpoint trees.

```bash
SOURCE=(--data-dir "$DATA" --scores "$K72" --replay "$FULL72"
        --donor-replay "$DONOR72" --categories "$CATEGORIES"
        --categories-sha256 "$CATEGORY_PIN")
BASE=("${SOURCE[@]}" --pilot "$PILOT" --lookwhere-checkpoint "$TEACHER" --cache-dir "$CACHE")
SOFTWHERE_BACKEND=cpu uv run --no-sync python -m tools.run_refcoco_donor_sites \
  "${BASE[@]}" --preflight
```

## Frozen evaluation protocol

Register before scoring. Use the two-sided 98.75% percentile intervals for the four primary comparisons. They are the B42 and B43 matched original minus donor accuracy contrasts and the D42 and D43 differences between site-swap effects on the original versus donor. Use 20,000 paired bootstrap draws with seed 42, whole photographs for recipient-only quantities and whole reciprocal groups for donor quantities. Report marginal 95% intervals and the other outcomes as secondary. Keep every direction and all invalid outputs. Compare the same-category foil margin descriptively.

The six native conditions cross own versus paired sites with original, donor and blank content. Donor pixels travel with the donor prefix. Blank pixels retain the original prefix. Include the six raster repeats and an independently prepared identity sham. Verify the output of every smoke cell on its counterpart in the full run. A changed seal, sham, reader, donor assignment, anchor or recovery input must stop execution.

Use a separate locked TPU environment for an authorized run. The CPU preflight alone has no model calls.

```bash
export SOFTWHERE_BACKEND=tpu
TPU=(uv run --offline --no-sync ./tpu/run_tpu_dist.sh -m)
"${TPU[@]}" tools.run_refcoco_donor_sites "${BASE[@]}" --smoke --output "$SMOKE74"
"${TPU[@]}" tools.run_refcoco_donor_sites "${BASE[@]}" --full --smoke-root "$SMOKE74" \
  --pairs-per-batch 4 --output "$FULL74"
```

For recovery, append `--resume` only to the otherwise identical interrupted invocation. Use the full registration hash for independent CPU analysis in the original CPU environment.

```bash
SOFTWHERE_BACKEND=cpu uv run --no-sync python -m tools.report_refcoco_donor_sites \
  "${SOURCE[@]}" --root "$FULL74" --registration-sha256 "$REG74" --output "$REPORT74"
```

Only reviewed aggregates can leave the private workspace. This historical replay cannot clear the fresh-panel checks in #80 or #76. See the [source audit](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8111695046) before designing those experiments.
