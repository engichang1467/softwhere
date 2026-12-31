# Issue #80 · Reader recovery and visual-pathway checks

Can each image-only gated reader use the high-resolution patches when the global prefix remains fixed? The software has two independent checks. One checks the saved weights. The other exercises the comparisons with invented outputs. Neither reads a photograph, generates an answer or starts a fit.

## Issue #80 · Test the arithmetic without models

```bash
uv run --offline --no-sync --no-env-file python -m tools.synthetic_reader --synthetic --seed 42 --check
uv run --offline --no-sync --no-env-file python -m pytest -q tests/test_synthetic_reader.py tests/test_synthetic_stats.py tests/test_audit_b_readers.py
```

The small fixture has two requests per canvas and two canvases per reciprocal block. All outputs are scripted. With exactly the same 72 recipient sites, order, text and marker, the first letter identifies the patch source and the second identifies the prefix source. R means recipient and D means reciprocal donor in this table.

| Patches | Recipient prefix | Donor prefix |
|---|---|---|
| Recipient | RR | RD |
| Donor | DR | DD |

- The primary contrast is RR − DR. Compute each difference on the same request, then average the four requests per reciprocal block. Retain both directions. Report RD − DD and the interaction (RR − DR) − (RD − DD) separately.
- With the recipient prefix fixed, keep a common 68-site core. Compare four unused sites ranked by covered reference-box area with four seeded random unused sites. Break ties in raster order. Fill shortfalls and keep saturated requests. Average the two request differences per photo. Only the coverage oracle may see the reference geometry.
- Count invalid decoded boxes as misses. Count a valid box at IoU 0.5 as correct. Report validity, IoU, covered area and reference-minus-foil log probability in nats separately. R4 changes only the four extra patch sources to preview pixels. The symbolic fixture checks the proposed provenance and does not execute pixel replay.
- Resample complete units 20,000 times with seed 42. The one-sided 95% lower bound is the fifth percentile with linear interpolation. The two primary bounds must each be strictly positive for B42 and B43. A single failure stops the joint decision. A positive synthetic control exercises this branch of the code only.

## PR #69 · Audit the original update-128 TPU readers

The [checkpoint inventory](https://github.com/engichang1467/softwhere/pull/69#issuecomment-8038770925) and [PR #84 registration](https://github.com/engichang1467/softwhere/pull/84#issuecomment-8135595876) identify the two independent gated reruns. [PR #83](https://github.com/engichang1467/softwhere/pull/83) pins the same two SHA-256 digests in the menu evaluator. The filenames reflect **microsteps**. Four microbatches per AdamW update give microstep 512 at update 128. The distinct CUDA checkpoints at microsteps 4,096 and 64,000 are ineligible.

| Reader | Expected SHA-256 of checkpoint_512.pt |
|---|---|
| B42 | `8b24f0e5117fc93ff426f649f10ea8352312c699de26962da65b580fb3f90f09` |
| B43 | `cbfb0599002c71ab854eb08d503e29b5d50816ce8269d00413ac6b72871d9a23` |

Use a trusted, private working copy. For each seed S, the pilot root contains `seed-S/protocol.json`, `seed-S/selector.pt` and `seed-S/seed-S-B/{config.json,metrics.jsonl,checkpoint_512.pt}`. Provide the pinned LookWhere teacher and a populated, trusted Hugging Face cache for `Qwen/Qwen3-1.7B` at revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. The command runs offline. Keep original backups separate from the disposable VM.

Run in the frozen environment for the chosen device. Use the host-wide study lock on the TPU. Set the three input paths, the shared lock path and the active virtual environment in your private shell. Pick the appropriate command for that environment.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PY="$VIRTUAL_ENV/bin/python" TORCHRUN="$VIRTUAL_ENV/bin/torchrun"
SOFTWHERE_BACKEND=cpu "$PY" -m tools.audit_b_readers --device cpu \
  --pilot "$PILOT" --lookwhere-checkpoint "$TEACHER" --cache-dir "$CACHE"

SOFTWHERE_BACKEND=tpu flock -n "$STUDY_LOCK" ./tpu/run_tpu_dist.sh -m tools.audit_b_readers \
  --device tpu --pilot "$PILOT" --lookwhere-checkpoint "$TEACHER" --cache-dir "$CACHE"
```

The audit checks the two digests before deserialization, the frozen reader configuration, the optimizer and scheduler boundary, finite FP32 parameters and moments, and 128 ordered journal entries. Compare the CPU reader records with the four distinct rank records and require successful process exits. Each rank must load both readers in evaluation mode and match each installed trainable to its saved value. No optimization or generation occurs. The journal check establishes structure and a digest for comparison. A matching journal history requires an independently held receipt.

## Issue #73 · What remains blocked

Review the reader pair and scalar-decoder settings prospectively under D3. Resolve the historical replay under D4. One fabricated donation direction has 59 of 72 sites wholly inside donor content. Keep that pair in the primary analysis and report the equal-letterbox subset separately. Keep the independent human review and the [Issue #78](https://github.com/engichang1467/softwhere/issues/78) leakage requirements. A cold restore cannot certify generation parity, training continuation, localization, or a causal effect. [Issue #76](https://github.com/engichang1467/softwhere/issues/76) still needs the real four-bound result, a separate panel release and a complete handoff. [Issue #77](https://github.com/engichang1467/softwhere/issues/77) still needs both scientific gates and separate approval.
