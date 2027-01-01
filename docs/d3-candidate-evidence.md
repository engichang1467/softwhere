# D3 | Candidate evidence before reader recovery

[Tracker](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8260232779) · [Issue #94](https://github.com/engichang1467/softwhere/issues/94) · [Issue #80](https://github.com/engichang1467/softwhere/issues/80)

The owner has paused all training, including preparation of the 4B readers. This command checks the files of a proposed bounded two-seed study. It does not train a model, authorize inference, load a visual panel, relax the existing engineering guard or certify a reader. No new fit exists at the time of this check.

## Scope

The candidate design uses the registered text-only Qwen3-4B-Instruct-2507, four TPU workers, the gated image-only B arm, seeds 42 and 43, K72, four maps and distance 2. For the bounded preparation design the optimizer horizon is 128 updates. A planned stop in a longer cosine schedule is a different experiment. The microstep is 128 times the actual gradient accumulation. Effective batch is the global microbatch times accumulation. The tests exercise accumulation 1, 4 and 8 solely as examples.

Require independently trusted evidence. Prepare an external manifest with exactly the two keys `42` and `43`. Each maps the fields `teacher`, `manifest`, `selector`, `protocol`, `config`, `history` and `checkpoint` to their approved lowercase SHA-256 digests. Teacher and data audit are shared. The remaining artifacts are seed-specific. The caller provides an independently verified manifest digest. Creating a digest from unchecked evidence cannot authenticate it.

```bash
export PYTHONPATH="$PWD:$PWD/lookwhere" HF_HUB_OFFLINE=1 WANDB_MODE=disabled
python -m pytest -q tests/test_audit_d3_candidates.py
python -m tools.audit_d3_candidates --pilot "$PAIR" --teacher "$TEACHER" \
    --audit "$DATA_AUDIT" --pins "$PINS" --pins-sha256 "$TRUSTED_DIGEST"
```

A positive artifact check verifies the pinned files, the 128-entry training journal and metadata, finite FP32 serialized trainables and AdamW moments, optimizer order, seed and schedule. It does not establish that all expected model leaves exist or byte-match an installed model. Before any real score, require cold load and tensor-by-tensor verification against the installed architecture, repeatability after restore, image-only swap invariance, generation parity, data approval and a separate recorded decision. The 1.7B evidence in PR #88 and the two-update A100 smoke in PR #104 are ineligible.
