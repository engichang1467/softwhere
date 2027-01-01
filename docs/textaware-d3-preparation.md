# D3 reader preparation and recovery contract

**Disabled.** [Issue #131](https://github.com/engichang1467/softwhere/issues/131)
follows the [preregistration](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8272195402)
and the [offline candidate audit](https://github.com/engichang1467/softwhere/pull/123).
No new reader exists. No real preparation, distillation, scoring or scientific
release is authorized. This change leaves the existing five-arm, two-step
smoke schedule and downstream 1.7B loader intact.

### Commands suitable for this checkout

```bash
uv run --no-sync python -m tools.d3_reader plan
uv run --no-sync pytest -q tests/test_d3_preparation.py
```

The default mode prints a canonical proposal and its SHA-256 fingerprint,
`857304a42d74a22b6b89154d59c51f0145679249eb033a0e4a5f217d7384c49a`.
The fingerprint identifies a proposed recipe. The in-code approval remains
unset. Both preparation and cold verification reject execution before data
access or worker initialization. No argument or environment variable can
provide that approval. Revisions to the recipe change its commitment.

### Proposed preparation

A separate decision and reviewed code change must first establish authorization,
permitted inputs, the reviewed commit, storage, recovery and resource limits.
The following values define the bounded proposal and have no benchmark results.

| Property | Proposed value |
|---|---|
| Decoder | Qwen3-4B-Instruct-2507 at `cdbee75f17c01a7cc42f958dc650907174af0554`, pinned non-thinking template |
| Reader | B, gated attention every four layers, 8 heads × 64, image-only selection |
| Seeds | 42 and 43 in separate seed directories |
| Input | Pinned RefCOCO fit only, 15,262 photos and 46,717 pairs |
| Sites | K72, four maps, v10 max, distance 2 |
| Hardware | Four local TPU ranks, BF16 compute, FP32 alignment masters |
| Schedule | 600 distillation updates followed by 128 alignment updates per reader |
| Batching | Global microbatch 4, 64 accumulation steps, 256 examples/update, fixed length 128 |
| Objective | Cross-entropy and spatial KL with unit weights, no diversity term |
| Optimizer | AdamW, peak 0.0001, warmup ratio 0.03, zero decay, clip 1 |
| Evidence | Offline tracking, checkpoint cadence 32, answer-gradient probes at 1 and multiples of 32 |

The approval covers both seed configurations and is distinct from the
per-seed recovery receipts. Require an offline snapshot, four local BF16
workers, source checksums and a complete fit manifest before reading images.
Check each directed answer without loading pixels, sharded by rank. Share
the verdict before distillation. The tokenizer must resolve the pinned image
marker. The underlying dataset verifies image bytes before decoding.

Keep the full optimizer horizon on recovery. Reuse the pilot's atomic files,
schedule and checkpoint checks. Bind both the protocol and alignment schedule
to the approved plan and fit digest. Reject missing protocols, unrelated
seed folders, schedule or source drift, nonfinite losses or gradients, and
changes to frozen parameters. The reported 128 counts **optimizer updates**.
The terminal checkpoint is at 8,192 microsteps under this recipe. Do not
use a historical constant for the filename.

### Required future verification

1. Obtain a separate immutable receipt manifest and expected digest through
   independent provenance. Never generate the expected digest from the same
   candidate files during validation. Use the paired schema from PR #123.
2. Check both file bundles, journal cadence, training configuration, selector,
   teacher, optimizer moments, terminal schedule, distinct checkpoints and
   common tensor signatures before initializing readers.
3. Build a fresh pretrained specification for each seed. Read the installed
   trainables back and require exact FP32 tensor equality and name order.
   Verify the file digest again after loading. Never route these readers
   through the historical 1.7B evaluator.
4. In a future independently approved run, verify actual four-rank restart,
   memory headroom, repeated scalar batch-one, greedy, unpadded 24-token
   decoding without KV cache, and image-only selection invariance. Preserve
   paired teacher, model and selector commitments for both scientific gates.

### Independent review checks

An internal function call cannot use a forged command namespace as approval.
The guarded dispatch must bind the exact active worker context, recipe, output
root, seed and mode. Before each stage all ranks compare fixed-size metadata
digests and reduce a second success vote. Cold verification also binds both
receipt hashes and the fit split. Require evaluation mode and the expected
device on installed trainables.

Require the public two-update smoke limits again on internal calls. Resolve
an unindexed TPU device using an allocation on the current rank. For
distillation, check ordered parameter names and shapes against the live head
before applying positional optimizer state. Require integer parameter IDs
and floating, scalar AdamW step tensors in both stages.

Check the actual stage horizon and update-dependent learning rate, internal
warmup and cosine clocks, AdamW parameters and finite, nonnegative second
moments before reading a restart into the optimizer. Refuse unversioned or
promoted alignment masters. Artificial controls exercise each horizon,
rejection before model construction, a shared digest mismatch and a mocked
two-seed tensor round trip. They do not enter a real model fit.

The present fixtures exercise safeguards and artificial tensors only. They
cannot establish hardware compatibility, actual restoration, output parity,
scientific eligibility, or permission to train a selector.
