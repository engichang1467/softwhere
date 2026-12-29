# Test leakage through preview pixels and selected patch IDs

[Issue #78](https://github.com/engichang1467/softwhere/issues/78) · [Study decisions](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8111330163) · [Decoder reference](https://github.com/engichang1467/softwhere/pull/72#issuecomment-8110354426)

Check whether apparently hidden detail reaches the reader through preprocessing, selected positions or metadata. This synthetic study has no fitted model and makes no claim about natural-image accuracy.

## Verification

1. Build template-disjoint, balanced binary markers. Enumerate every marker pattern on two and four objects and every eligible request. Compare twins that differ only in the requested bit. Never select cases by model predictions.
2. Verify bitwise identity of the actual preview, fixed-request site IDs, outside pixels and sparse inputs on a miss. Include letterbox and boundary cases and verify oracle-site readability.
3. Use one free slot and a core excluding the four markers. For request-blind selection and uniform requests the maximum hit rate is 1/4. If misses reveal no information, accuracy is bounded by (1 + hit rate)/2, or 62.5%. Report exhaustive counts, hit/miss accuracy and the distinction from empirical estimates.
4. Include deliberate leakage and a request-aware oracle. If production preview equality fails, log the failure. Limit any cached-preview result to the isolated harness. No auxiliary learner is authorized.

## Handoff

Coordinate the preview and sparse-input contracts with #75. Report each broken invariant to #73. Resolve leakage before interpreting any real-image detail gains.

This branch starts at `0f548072e393b5417979ef5f2ad3e2901ad4bf55`. Keep #68–72 inputs and registered results unchanged. Work from the locked uv environment with one hardware extra. Keep private manifests, samples and traces outside version control. Do not fit selectors or open official evaluation splits.

## Run the exhaustive control

From the repository root on a CPU host, select a fresh output directory.

```bash
uv sync --frozen --extra cpu --extra textaware
umask 077
export PYTHONPATH="$PWD:$PWD/lookwhere"
export SOFTWHERE_BACKEND=cpu TORCH_DEVICE_BACKEND_AUTOLOAD=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --no-sync python -m pytest -q tests/test_refcoco_hidden_detail.py
uv run --no-sync python -m tools.refcoco_hidden_detail \
  --seed 42 --output personal/hidden/summary.json
```

The CLI rejects a reused output directory. It writes a private fixture manifest, a JSONL record for each twin comparison and a summary with hashes of those two files. A nonzero exit means at least one required check failed.

Three geometries for each object count exercise square and padded images. Each policy sees 24 two-object requests and 192 four-object requests. The six deliberate faults probe visibility in the preview, a patch boundary, padding, normalization, selection IDs and the prefix.

The input capture exercises the production selector resize and extractor gather. Its lossless patch projection, preview-derived prefix and red-channel decoder are synthetic. Identical twin observations on misses and readable bits on hits establish the finite information bound in this setup. They do not validate a learned reader, transfer to photographs or measure accelerator latency.

## Reading the result

The two-object and four-object ceilings are 75% and 62.5% respectively for the blind policy. Chance on a miss is exactly 50% because the fixture contains every assignment and its opposite. The synthetic request-aware oracle is a readability control. Its score cannot be interpreted as the accuracy of a trained TextAware reader.

See the [blinded inventory](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8111695046) for the independent real-image eligibility decision. No result of this fixture unlocks selector training.
