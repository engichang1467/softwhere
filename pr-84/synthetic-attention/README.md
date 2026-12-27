# What might speed up the frozen reader?

**Keep the registered TPU evaluation unchanged.** This engineering control measures one attention layer using synthetic CPU tensors. It cannot estimate an end-to-end TPU gain or establish a grounding result. The [registered study](https://github.com/engichang1467/softwhere/pull/84#issuecomment-8116158879) and the [earlier decoder decision](https://github.com/engichang1467/softwhere/pull/72#issuecomment-8110354426) are unchanged.

![Synthetic CPU visual projection timing](visual-projection.svg)

[W&B aggregate metrics](https://forge.coreweave.com/wandb/cataluna84/softwhere/runs/sw74cpu630de6c1) · [Verified three-file download](https://forge.coreweave.com/wandb/cataluna84/softwhere/artifacts/reported-aggregates/textaware-74-synthetic-visual-projection/v0) · [Paired timings](projection-probe.json) · [Per-shape summary](summary.csv) · [Audit](summary.json) · [Reference implementation](https://github.com/engichang1467/softwhere/blob/23ac2fe92668f21489fb3c3ca9dbc2d50d37d2fd/textaware/flamingo.py#L205-L247)

## Why this work is separate

Each full B round generates 104 sequences per rank. Scalar generation processes the growing text prefix against the same ordered 72 visual tokens. The frozen reader performs the same visual normalization and key/value projection again at each step. Reusing that projection inside one call preserves the length and order of every text input. The language decoder remains uncached.

[The timing probe](https://github.com/engichang1467/softwhere/blob/f0e246d03fde6cf5cbcf388e8e359fee3fa336b1/issue-73/timing/measurement.json) spent 5,910.009 of 5,910.604 synchronized seconds inside the maximum scoring interval across ranks. That includes input preparation, generation and reference scoring. Differences of maxima cannot isolate individual I/O or rendezvous costs. They suggest little benefit from changing how receipts are written. We excluded no conditions and left every sham and identity check in place. The protocol requires their independent evaluation.

## What we compared

A is native cross-attention. B reuses the projected media and media indices for one synthetic sequence. C is the same refactoring with a fresh scope on every forward. All text queries, text masks, validity, optional bias, softmax, application of values and output projection are recomputed. A scope belongs to a single layer, recipient, order, source, condition, checkpoint and precision. It is invalidated even on exception. Treat inputs and weights as immutable. Inference tensors do not reliably expose mutation counters. Never reuse across conditions.

The component test used one low-priority CPU thread on the existing cloud host, PyTorch 2.15.0+cpu, one FP32 attention layer, width 2,048, eight 64-dimensional heads and 72 synthetic visual tokens. We used seeds 42 and 43, unpadded starting lengths 32, 64 and 128, and sequences of 1, 8, 16 or 24 growing forwards. Every shape used five warmup windows and 30 timed three-way windows, cycling over all six execution orders. Timings include creating and disposing of each scope. Inputs were prepared outside the timed region. Each timed output was checked for finiteness and bitwise agreement after timing.

For each of the six seed and prompt combinations we report the median paired native/reuse ratio over 30 trials. The chart shows the median and range of these six medians. A win is a window with less time for B than A. The trials share inputs and a physical host. The ranges describe these observations and have no confidence level.

| Forwards | Ratio range | Median ratio | Faster windows |
|---:|---:|---:|---:|
| 1 | 0.989–0.996× | 0.995× | 47/180 |
| 8 | 1.433–2.178× | 1.757× | 180/180 |
| 16 | 1.458–2.269× | 1.808× | 180/180 |
| 24 | 1.467–2.246× | 1.790× | 180/180 |

The longest prompt benefited least over repeated calls. That is consistent with text-dependent work taking a larger share. With one forward, setting up the scope added a small cost. Component speed cannot be applied directly to the total replay. The processor, device kernels, launch costs and full language model differ.

## Independent correctness checks

- 16 isolated attention tests cover masking, bias, FP32, CPU BF16 autocast, per-layer projection count, changing media and exceptions.
- Eight tests with a small randomly initialized gated reader compare all growing-prefix logits and serialized outputs across both selector types, two seeds and both precision settings. Generation is scalar. A test-only wrapper also verifies each media tensor against a clone on CPU and restores the original method on exit.
- 23 tests independently check the deferred scalar score transfer across all 13 conditions, including valid and invalid boxes, anchor mismatches, reused generations, separate sham generation, repeated answers and malformed encodings.
- Eight additional tests compose both changes using three distinct, ordinary answer encodings. The first attempts caught an issue in the pre-existing toy word tokenizer. Its box entries did not match current letterbox rounding, so several answers collapsed to one unknown token. We retained the strict rejection, provided the synthetic boxes with distinct IDs and checked multi-token answers separately. The cached production Qwen3-1.7B tokenizer round-tripped 64 distinct synthetic boxes as 64 sequences of 17 tokens. No production weights or example-level records were used.

The deferred variant leaves every teacher-forced singleton forward and FP32 reduction intact. It tokenizes distinct box strings once per request and transfers their likelihood scalars together after all cells. Applied to the [registered workload](https://github.com/engichang1467/softwhere/blob/f0e246d03fde6cf5cbcf388e8e359fee3fa336b1/issue-73/timing/schedule.json), this would change 1,070,004 explicit score readbacks into 40,544 grouped readbacks. That reduces that specific operation count by 96.21%. Other synchronizations remain. No throughput estimate follows from this calculation.

## Reproduce

Use the unchanged [tested checkout](https://github.com/engichang1467/softwhere/commit/23ac2fe92668f21489fb3c3ca9dbc2d50d37d2fd) and a separate directory with the files in this folder. Set `CHECKOUT` and `UV_PROJECT_ENVIRONMENT` to the root and its locked CPU + TextAware environment. Keep the TPU environment separate. The optional production tokenizer test expects one cached snapshot in `~/softwhere/personal/hf/models--Qwen--Qwen3-1.7B/snapshots`. It only reads tokenizer files. Use a fresh output directory.

```bash
set -eu
umask 077
export PYTHONPATH="$PWD:$CHECKOUT:$CHECKOUT/lookwhere:$CHECKOUT/tests"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export SOFTWHERE_BACKEND=cpu TORCH_DEVICE_BACKEND_AUTOLOAD=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
mkdir -p scratch
export TMPDIR="$PWD/scratch"
nice -n 19 uv run --offline --no-sync python -m pytest --rootdir="$PWD" \
  --confcutdir="$PWD" -o pythonpath= -p no:cacheprovider -q --junitxml=shadow.xml \
  test_visual_projection.py test_scope_replay.py test_both.py test_deferred.py
uv run --offline --no-sync python tokenizer_check.py > token-check.json
# Preserve the published raw file. Run the repeat in an empty sibling directory.
mkdir repeated
(
  cd repeated
  cp ../token-check.json ../shadow.xml .
  nice -n 19 uv run --offline --no-sync python ../measure_projection.py projection-probe.json
  uv run --offline --no-sync python ../audit_projection.py audited
  node ../plot_projection.mjs audited/summary.json > figure.svg
)
```

Rebuild the published chart directly with `node plot_projection.mjs summary.json > reproduced.svg`. Compare the bytes against `visual-projection.svg`.

## TPU decision

After the original launch seals, use a separately registered, unprofiled comparison on the same four chips. First confirm exact media, token through stop, EOS, parsed box, likelihood, identity and D-anchor equality for every condition. Reject any changed result or cross-cell state leak. Measure projection reuse and deferred score retrieval separately before combining them. Time generation, teacher forcing, preparation and synchronization independently. Recheck under uninstrumented, counterbalanced windows and profile the reference and accepted candidate separately. No experimental defaults changed.
