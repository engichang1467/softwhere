# Build deterministic K72 menus and four-patch preview replay

[Issue #75](https://github.com/engichang1467/softwhere/issues/75) · [Study decisions](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8111330163) · [Decoder reference](https://github.com/engichang1467/softwhere/pull/72#issuecomment-8110354426)

Determine what information reaches the reader for each candidate layout. Reuse a single preview, prefix and ordered locations while changing the source of the selected pixels. Preserve the historical D2 validator.

## Verification

1. Rank valid 14 × 14 sites in the unpadded part of the 37 × 37 grid. Fix 68 and supply four disjoint groups of four using the next two rank groups, best remaining contiguous 2 × 2 block and seeded uniform sites. Break ties in raster order. Reject insufficient support and record a missing-block fallback.
2. Use the original image for H. Enlarge the original normalized 154 × 154 FP32 preview for R. For R4 replace only the four additions using the enlarged preview while preserving the other 68. Repeat with bicubic for sensitivity. Never rerun selection on replay.
3. Hold positions, original visual prefix, marker and receiving expression fixed. Recompute contextual features jointly after the pixel intervention. Key resumable receipts by input, checkpoint, preprocessing, prefix, layout, split and decoder identity.
4. Test scalar decoding, summed reference and foil scores, exact input controls, cache invalidation and permutation invariants. One photo and one reader require 12 sparse encodes, 48 string scores and 24 generations for four options and three payloads before controls.

## Handoff

Provide deterministic fixtures to #78 and #80 and a private schema for #76. R4 controls attribution. It does not change training eligibility. The mandatory shared-layout comparison uses the original H outcomes.

This branch starts at `0f548072e393b5417979ef5f2ad3e2901ad4bf55`. Keep #68–72 inputs and registered results unchanged. Work from the locked uv environment with one hardware extra. Keep private manifests, samples and traces outside version control. Do not fit selectors or open official evaluation splits.

## Test the evaluator on CPU

Use this from the repository root in the frozen CPU environment. No model or dataset download is needed for these fixtures.

```bash
uv sync --frozen --extra cpu --extra textaware
umask 077
export PYTHONPATH="$PWD:$PWD/lookwhere"
export SOFTWHERE_BACKEND=cpu TORCH_DEVICE_BACKEND_AUTOLOAD=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --no-sync python -m pytest -q tests/test_refcoco_menu.py tests/test_run_refcoco_menu.py
uv run --no-sync python -m tools.run_refcoco_menu --help
```

## Conditions for a scientific run

The [inventory decision](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8111695046) disqualifies the existing RefCOCO+ pool. Do not score the RefCLEF candidates until their UNC identity, duplicate exclusions, photo reservations and blind review are verified. RefCOCOs is a separate stress test.

The training-only input is a private `k72-menu-v1` JSON manifest. The [runner](../tools/run_refcoco_menu.py) documents its exact fields and requires a separate `k72-eligibility-v1` receipt linking the ordered photo roster to an independently approved exposure audit. An external reviewer must provide the two byte-level SHA-256 pins separately. A hash establishes identity, not approval or independence by itself.

Once authorized, the following invocation illustrates one reader and one panel. Use a new private directory for each checkpoint and resize configuration. Each registered primary and fallback panel requires exactly 256 photos. Reuse the same immutable inputs with `--resume` after an interruption.

```bash
uv run --no-sync python -m tools.run_refcoco_menu \
  --manifest "$PANEL" --manifest-sha256 "$PIN" \
  --eligibility "$RELEASE" --eligibility-sha256 "$RELEASE_PIN" \
  --expected-count 256 --images "$IMAGES" --pilot "$PILOT" \
  --lookwhere-checkpoint "$TEACHER" --cache-dir "$CACHE" \
  --reader 42-B --menu-seed 42 --interpolation bilinear \
  --device "$DEVICE" --output "$NEW"
```

Use `43-B` for the independent reader and report it separately. Check that H and R4 use identical original positions and core inputs before transformer mixing. Replay all tied original winners on R4 at the same sites. Independently reoptimizing each degraded layout would answer a different question. Retain all options, invalid boxes and failures for the paired whole-photo analysis. The CLI cannot approve a #76 decision.

## Verify a paired comparison

Do this before combining the four independent run roots. Verify the manifest, eligibility, teacher, original input hashes, layout, menu seed, runtime, receipt bindings and complete result sets. Require identical H predictions across interpolation settings **within each reader**. B42 and B43 have different learned weights and can produce different answers. TPU receipts also bind the TorchTPU and libtpu versions.

```bash
uv run --offline --no-sync python -m tools.run_refcoco_menu \
  --manifest "$PANEL" --manifest-sha256 "$PIN" \
  --eligibility "$RELEASE" --eligibility-sha256 "$RELEASE_PIN" \
  --expected-count 256 --menu-seed 42 \
  --verify-paired "$B42_BILINEAR" "$B42_BICUBIC" "$B43_BILINEAR" "$B43_BICUBIC"
```

The four roots may appear in any order. Verification checks comparability. A valid receipt alone does not establish a positive result on #76 or #79.
