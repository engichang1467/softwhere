# TextAware D3 and D4 | Offline qualification and handoff

[Reader decision](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8258777776) · [D4 stopping record](https://github.com/engichang1467/softwhere/issues/74#issuecomment-8258755853)

## Reader identity

For the two prospective scientific gates choose [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554). The general software default stays unchanged. D3 must use the explicit pinned text-only 4B revision and non-thinking template. Use the gated image-only B arm and two separately verified fits, seeds 42 and 43. Hold the same reader and selector identities across both gates. Keep the 154 and 518 pixel views, 37 × 37 grid, 72 sites, four maps, distance 2, FP32 trainable masters, BF16 compute and the prospective update-128 operating point.

Keep unpadded scalar greedy decoding, the recipient question, no text KV cache and a 24-token limit. Count invalid boxes as misses. Compare the current reference mask, site order and prefix contracts before real use. The Qwen3-1.7B update-128 checkpoints and the independent 2,000-update CUDA runs stay historical. Neither supplies a 4B checkpoint. The two-update engineering fit is ineligible. The real 4B pair still needs a separately scoped preparation and recovery decision. There is no new optimizer or live reader entry point here.

The structural preflight in `textaware/d3.py` checks the supplied commitments, never files. It cannot authenticate a declared identity by itself. Before any real use, independently check the weights, trainable tensors, teacher, selector, complete protocol, data and decoding fingerprints. Preserve the old reader and replay records. Keep the same two readers throughout and test image-only invariance and scalar repeatability before measuring effects.

## Offline token checks

Use the locked Python 3.12 CPU and TextAware environment. Provide an already populated Hugging Face cache containing only the matching tokenizer and config files for the selected models. The CLI makes six invented pairs of expressions with boxes spanning square, portrait and landscape frames. It never creates or reads a source photo. A separate check reads the pinned generation configuration and compares the entire ordered stop list and padding ID. The existing token verifier checks the exact marker, fixed padding, donor mask, rendered non-thinking prefix, supervised suffix, special tokens and generation budget. The reported IoU compares a coordinate with its own codec round trip. It is not localization accuracy.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export SOFTWHERE_BACKEND=cpu TORCH_DEVICE_BACKEND_AUTOLOAD=0
python -m tools.check_d3_tokens --synthetic --tokenizer-cache "$TOKENIZER_CACHE" --also-nemotron
python -m tools.synthetic_d3_gates --synthetic
python -m pytest -q tests/test_d3.py tests/test_textaware_refcoco.py::test_fixture_boxes_have_distinct_non_unknown_tokens \
  tests/test_verify_batched_refcoco.py tests/test_engineering_decoder_scope.py \
  tests/test_synthetic_reader.py tests/test_synthetic_menu.py
```

The general repository CI also runs legacy training and recovery unit tests on toy inputs. These stay separate from this fixture-only preflight. Omit `--also-nemotron` to check only D3. The optional [Nemotron BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/tree/bf77c3174f68ad409e1c2aa60daeb46e32d1c606) tokenizer is a separate engineering comparison. Neither path loads an LM. Passing text checks does not explain the earlier A100 decoding failures.

## Cross-gate checks

- Issue #80 requires two strictly positive one-sided lower bounds per reader. Compare recipient and donor patches at the same recipient prefix, then targeted and random additions. Resample reciprocal blocks for the donor effect and whole photos for the addition effect.
- Issue #76 requires ten passing bounds, five per reader. The two separate-layout gains versus default and random must each exceed 0.01 in accuracy units. The best-shared gain, image margin and targeted-addition effect must be positive. The synthetic mismatched-image margin uses 128 intact reciprocal donor blocks. The other four use 256 photos. Keep 20,000 draws and seed 42.
- The synthetic harness runs deliberately passing and failing conditions even when an upstream control fails. It tests a decision table and cannot authorize access. No teacher, human, machine-vote or scientific response enters the fixture. A fictitious positive control is never an efficacy estimate.
- The original design still calls for 1,600 plus 128 disjoint, eligible reciprocal blocks. The published machine screen yielded only 1,793 qualifying photos including reserves. The 15,115-photo proposal is a separate, parked verifier study.

## Historical replay

Issue #74 ended incomplete at 396 of 5,072 receipts. Keep its historical registration, prior valid records, code and recovery commitments untouched. The faster mixed-length decoder did not pass strict vector parity. No result, score estimate or resumption of that study follows from the 4B selection.
