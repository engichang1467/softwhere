# Qwen3-4B reader-only preparation

[Issue #131](https://github.com/engichang1467/softwhere/issues/131) · [Reader-only registration](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8275132746) · [Historical selector provenance](https://github.com/engichang1467/softwhere/pull/88#issuecomment-8178321708)

Use this version only for the image-only B readers. The earlier [joint D3
proposal](textaware-d3-preparation.md) remains disabled. It would train the
selector during both distillation and alignment. No call to its optimizer,
distillation or pilot dispatcher belongs to this workflow. The shared model
factory, input checks, distributed context and optimizer validation are reused.

## Immutable inputs

The two historically distilled prealignment heads have nine FP32 tensors each.
Only their selector files and source protocol metadata are reused. Never load
1.7B reader checkpoints. Initialize a new 4B model and fresh projector, marker
and gated stack per seed. Require the pinned [Qwen3-4B-Instruct-2507
revision](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)
and its non-thinking template. The vision and language backbones stay frozen.

| Input | SHA-256 |
|---|---|
| LookWhere teacher | `14c6bc607aca099e54ae717c4707f76b89b5552259e2bb586c87c53f0442aea1` |
| Historical audit | `363db62b2077d500db8fd3f08950192fd0b721093b03ddeff7c42e40fdd5b08d` |
| Fit manifest | `718088973d7d4c05ea8032dc2a55c334d43d953c5388488c911546193d575cce` |
| Sorted fit filename allowlist | `a8d9aaeedd421b3334b50875e6fdb058b4f2192bbef4cfb2bacb4e3a2c9ef30b` |
| B42 head | `a6b66f12ca0851514d0fb603988337f113aa9a98b01a61022477796dff7e79b7` |
| B43 head | `6ec446f181567d27d2337a2e5f03cb3db1061e9cd2c63f0d5d84cb46fbb41071` |

The reconstruction helper reads the complete original mixed-split UNC
annotation archive to reproduce the partition and apply its original one-photo
quarantine. Only approved fit JPEG filenames can enter the retrieval queue.
The fit itself reads only the fit manifest and corresponding images. Verify
15,262 distinct photos, 108,472 expressions and 46,717 pairs, each used in
both directions by the tokenizer audit. Preserve the 1,209 unpaired photos
in the historical roster. They supply no directed training examples.

## Commands and control boundaries

```bash
uv run --no-sync python -m tools.reader_fit_only --archive "$ARCHIVE" --audit "$AUDIT" --output "$DATA"
uv run --no-sync python -m tools.frozen_b plan --seed 42
uv run --no-sync python -m tools.frozen_b plan --seed 43
uv run --no-sync pytest -q tests/test_frozen_b.py tests/test_d3_preparation.py
```

Reverification uses the staged photos. The separate explicit download flag
allows only the pinned fit allowlist. For a tokenizer audit use offline mode
and a fresh private output folder. Use each seed's own commitment.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
uv run --no-sync python -m tools.frozen_b tokens --seed "$SEED" --expected-recipe "$RECIPE" \
  --heads "$HEADS" --teacher "$TEACHER" --cache "$CACHE" --data "$DATA" --output "$OUT"
```

A recipe hash identifies a configuration. Actual hardware dispatch additionally
requires an externally pinned launch record in a separate controller directory.
Record the reviewed revision, source digest, exact mode, seed, permitted start
and stop, token and smoke receipts, and any independent recovery pins before
starting the job. Keep the controller's expected hashes outside the mutable run.
The schema is defined by `pin_reader`. Record keeping depends on a trusted
controller and does not establish a cryptographic identity for the operator.

```bash
./tpu/run_tpu_dist.sh -m tools.frozen_b "$MODE" --seed "$SEED" --expected-recipe "$RECIPE" \
  --heads "$HEADS" --teacher "$TEACHER" --cache "$CACHE" --data "$DATA" --output "$OUT" \
  --engineering "$ENGINEERING" --until "$UNTIL" --clearance "$RECORD" --clearance-sha256 "$PIN"
```

Use one workload on the existing four chips at a time. First require a
training-mode, two-microbatch smoke with deferred and synchronized backward,
finite gradients and a nonzero attention-gate gradient. It takes zero updates.
Check the exact supervised suffix and EOS on all 93,434 fit directions.
Before any reader update, the strengthened smoke must match native and replayed
greedy sequences and their raw logits on the six engineering expressions.
Require the same fresh master-weight and site commitments when entering a fit.
A fresh fit must stop after one update. Require cold readback of that exact
checkpoint before continuing. Reject stale pointers, later orphan files,
foreign schedules, corrupt journals, altered moments or a changed selector.

## Proposed training and diagnostics

- Two seeds, fixed 154/518 views, K72, four maps, v10/max and distance two.
- Four TPU workers, one example per rank per microstep. Accumulate 64 before
  the update, averaging over ranks for an effective batch of 256. Use 128
  updates or 8,192 microsteps per reader and 32,768 directed examples.
- FP32 alignment masters and BF16 compute. Allow exactly two projector leaves,
  117 tensors in nine cross-attention blocks and the input-only marker offset.
  Keep the teacher, extractor, embedding table and selector out of AdamW.
  Optimize answer cross-entropy only. No selector KL, answer supervision of
  selection, question projection or selector optimizer moments.
- AdamW at 0.0001 peak, 3% warmup, cosine to 1%, zero weight decay and clip
  norm 1. Keep the 128-update horizon when stopping early. Store intervals at
  updates 1, 2, 32, 64, 96 and 128. Align parameter names, moments, counters,
  LR schedule and the journal across restarts.
- For cold checks use the same six engineering expressions only. Compare
  image-only sites, native and replay media and raw logits, and unpadded scalar
  greedy outputs through EOS or 24 tokens without a KV cache. A malformed box
  remains invalid. These checks cannot establish a localization effect.
- A reader-only pass is a separate preparation result. It neither qualifies a
  dataset nor releases Issue #80, #76 or learned selection.
