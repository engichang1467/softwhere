# Can the frozen reader batch different views of the same request?

**Engineering check only.** The [registered TPU runner](https://github.com/engichang1467/softwhere/blob/23ac2fe92668f21489fb3c3ca9dbc2d50d37d2fd/tools/run_refcoco_donor_sites.py#L44-L48) still decodes one row at a time. Its pairs-per-batch setting controls recovery groups. This isolated diagnostic never runs on the live TPU, opens any research photo or writes a scoring receipt.

![Analytical generation call count by maximum batch width](call-count.svg)

[W&B run](https://forge.coreweave.com/wandb/cataluna84/softwhere/runs/sw74batchcb60a3a3) · [Verified W&B artifact](https://forge.coreweave.com/wandb/cataluna84/softwhere/artifacts/reported-aggregates/textaware-74-synthetic-batch-logic/v0) · [Raw synthetic aggregate counts](toy-batch-results.json) · [Test manifest](test-summary.json) · [Summary CSV](batch-summary.csv) · [Paired reference](../synthetic-attention)

## Work preserved

Group only conditions for one recipient prompt at a time. Repeat the unpadded input IDs and masks exactly. Concatenate distinct, already prepared visual inputs in the original order. Each input retains its own ordered 72 sites and visual prefix. Keep language caching off, generation greedy and the 24-token cap unchanged. Allow post-stop padding only after the first configured stop and verify that every trailing token is the effective padding ID. Retain the first stop, including a stop at position 24. The identity sham runs independently as a singleton.

Every B request and independently regenerated D anchor uses twelve fresh conditions plus the sham. Every other D request reuses three sealed historical generations and runs nine fresh conditions plus the sham. The score forwards remain independent singletons. The [frozen workload](https://github.com/engichang1467/softwhere/blob/f0e246d03fde6cf5cbcf388e8e359fee3fa336b1/issue-73/timing/schedule.json) has 20,400 full requests and 20,144 requests with historical reuse. The following figures count calls to the generation API. They do not measure execution time.

| Maximum rows | Generation calls | Fewer calls | Singleton calls |
|---:|---:|---:|---:|
| 1 | 466,640 | 0.00% | 466,640 |
| 2 | 263,664 | 43.50% | 60,688 |
| 4 | 162,176 | 65.25% | 60,688 |
| 8 | 121,632 | 73.93% | 60,688 |

At width eight the full request groups are 8 + 4 + 1 and the historical reuse groups are 8 + 1 + 1. All widths retain 466,640 fresh generations, 60,432 sealed generations, and 1,070,004 independently computed likelihoods. Wider calls can take longer. Stopping lengths, shape changes and launch overhead may alter runtime.

## Checks and limitations

All 70 synthetic tests passed. The 54 scheduler tests cover placement, history, anchor regeneration, invalid settings and workload totals. Fourteen scripted tests exercise actual tiny reader likelihoods and controlled generated outputs. They cover correct and incorrect boxes, token-only changes, one-unit rounding changes, early and final stops, bad padding, corrupted history, independent shams and divergent outputs. Two tests cover stop parsing and a paired grid of random readers. The integrity checks assert that deliberately injected differences are reported without silently substituting the scalar result.

The differential grid crosses two selection modes, seeds 42 and 43, two recipient directions, FP32 and CPU BF16, widths 1/2/4/8, and thirteen conditions. All 832 comparisons matched the scalar records, including 208 width-one controls. **None of these randomly initialized reader outputs parsed into valid boxes.** Scripted tests cover valid boxes independently. No trained-model equivalence, peak HBM, grounding score, TPU latency or acceleration was measured. A no-cache decoder at a different batch width may still change its answer, as [PR #72](https://github.com/engichang1467/softwhere/pull/72#issuecomment-8105174896) demonstrated on prespecified divergent cases.

## Reproduce the controls

Use a working copy at the [pinned commit](https://github.com/engichang1467/softwhere/commit/23ac2fe92668f21489fb3c3ca9dbc2d50d37d2fd) with its locked CPU + TextAware uv environment. Store this folder beside the [synthetic attention controls](../synthetic-attention). Run from this directory, setting CHECKOUT and UV_PROJECT_ENVIRONMENT accordingly. Only use clean temporary output so previous evidence remains intact.

```bash
set -eu
umask 077
export PYTHONPATH="$PWD:$PWD/../synthetic-attention:$CHECKOUT:$CHECKOUT/lookwhere:$CHECKOUT/tests"
export SOFTWHERE_BACKEND=cpu TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 WANDB_MODE=disabled HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
mkdir repeated
cp unpadded_batch.py test_batch_schedule.py test_double_replay.py test_same_prompt.py repeated/
cp ../synthetic-attention/test_deferred.py repeated/
cd repeated
export PYTHONPATH="$PWD:$PYTHONPATH" TMPDIR="$PWD"
run_check() {
  nice -n 19 uv run --offline --no-sync python -m pytest --rootdir="$PWD" --confcutdir="$PWD" \
    -p no:cacheprovider -o pythonpath= -q "$1" --junitxml="$2"
}
run_check test_batch_schedule.py schedule-test.xml
run_check test_double_replay.py additional-cases.xml
run_check test_same_prompt.py toy-control-trial.xml
uv run --offline --no-sync python ../summarize_batches.py
uv run --offline --no-sync python ../curate_batch.py release
node ../draw-batch.mjs batch-summary.json > call-count.svg
```

## Before any TPU adoption

Keep the study sealed. Use a different, registered benchmark to compare widths 2, 4 and 8 with width one. Compare every through-stop token, box, validity, IoU, likelihood, historical anchor and identical-layout control. Vary row position and companions. Hold other optimizations fixed. Require no mismatches and no OOM, measure each chip’s peak HBM with reserve, count warm recompilations and synchronize per-rank timings. Time the full request including preparation, scoring and commit, alternating the two paths. Use a separate profiling pass. No new study or training is authorized by these tests.