# Issue #94 follow-up | Diagnose the 4B output format

[Preregistered scope](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8260232779) · [Original engineering run](https://github.com/engichang1467/softwhere/pull/104#issuecomment-8231231823)

The original gated B run produced 30 invalid outputs at the 24-token limit on one engineering photograph. All five arms restored successfully, which establishes state recovery only. The public report contains aggregate counts and no raw trajectories or adapted B checkpoint. A lookup in the available private archive found a different 1.7B smoke fit. A genuine connector diagnosis needs the original 4B engineering checkpoint, its protocol, selector, teacher, configuration, preprocessing and code identity.

## Frozen control

Run only with the matching engineering manifest, a local Hugging Face snapshot of the pinned public text model, Python 3.12 and the locked CPU plus TextAware dependencies. Do not supply a fitting, development or confirmation manifest.

```bash
export SOFTWHERE_BACKEND=cpu PYTHONPATH="$PWD:$PWD/lookwhere"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export MKL_NUM_THREADS=16 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
python -m tools.verify_refcoco_tokens --engineering --llm qwen3-4b-instruct-2507 \
    --cache-dir "$TOKENIZER_CACHE" --data-dir "$ENGINEERING"
python -m tools.diagnose_qwen4b --cache "$TOKENIZER_CACHE" --engineering "$ENGINEERING" \
    --output "$NEW_PRIVATE_REPORT"
python -m pytest -q tests/test_diagnose_qwen4b.py
```

Use the original three pairs in both directions, the text-only 2507 model in BF16, one request at a time, no sampling and no text KV cache. Cross the image marker and the more explicit output grammar. The marker is a token with no accompanying visual features in this control. No JPEG, reference coordinates, other question, review decision or trained adapter enters generation.

For every emitted token, run an independent forward on the identical prefix including prior generated tokens. Compare the raw score vector and the winner after suppressing the reserved marker. Keep the original two EOS IDs. Count early stops separately from cutoffs. Report syntax, extent and letterbox errors, and whether a previously valid prefix was lost to trailing output. Never truncate at a plausible prefix to increase validity. Released counts measure format behavior only.

## Controlled connector tests

A tiny frozen 36-layer Qwen3 test with nine gated blocks checks score and sequence identity through 24 positions on artificial K72 inputs. The stress test forces the full length. The real base uses ordinary EOS handling. Check attention and feed-forward independently and restore switches after an exception. The marker offset can change outputs even when both inserted residuals are bypassed. Text-only mode can still retain the gated feed-forward path.

An exact match here cannot establish parity of the missing A100 run. If its authentic checkpoint becomes available, repeat the original engineering-only comparison before any new fit. Check the first token of disagreement, raw next-token scores, both stop IDs, media and ordered site identity. Compare both paths with attention only, feed-forward only, both, neither and an isolated marker offset. Keep scalar generation and every failed example. The future scientific readers require separate qualification.
