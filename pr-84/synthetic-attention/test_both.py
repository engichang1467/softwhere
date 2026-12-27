"""Exercise both opt-ins together in the CPU-only toy reader. No task data."""

import copy
import json
from contextlib import ExitStack

import pytest
import torch
from test_ablation_features import weights  # noqa: F401
from test_refcoco_reuse import _setup
from textaware import refcoco_donor_sites as ds

from deferred import deferred_measure
from test_scope_replay import _install, _record


@pytest.mark.parametrize("mode", ["image_only", "question_aware"])
@pytest.mark.parametrize("seed", [42, 43])
@pytest.mark.parametrize("bf16", [False, True])
def test_paired_cell_composition(weights, mode, seed, bf16):  # noqa: F811
    torch.manual_seed(seed)
    model, processor, case = _setup(weights, True, 72, mode)
    model.eval().requires_grad_(False)
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16),
    ):
        entry = ds.prepare_donor_batch(model, processor, [case])[1 - seed % 2]
        a, b = [], []
        # Exercise a same-class foil distinct from the paired object.
        extra = [32, 0, 48, 40]
        assert entry["frame"].encode(extra) not in (entry["target"], entry["foil"])
        # Fixture coordinates use the current Frame.encode rounding convention.
        # Ensure every alternative gets an ordinary distinct in-vocabulary ID.
        strings = [entry["target"], entry["foil"], entry["frame"].encode(extra)]
        assert len(set(strings)) == 3
        processor.tokenizer.add_tokens(strings)
        codes = [
            processor.tokenizer(s, add_special_tokens=False)["input_ids"]
            for s in strings
        ]
        assert all(len(v) == 1 for v in codes) and len({v[0] for v in codes}) == 3
        assert all(
            0 <= v[0] < model.get_input_embeddings().weight.size(0)
            and v[0] not in processor.tokenizer.all_special_ids
            for v in codes
        )
        with model.language_model.register_forward_hook(_record(a)):
            baseline = ds.measure(model, processor, entry, category_box=extra)
        head = {
            k: copy.deepcopy(baseline[k]["prediction"])
            for k in ("matched", "swapped", "wrong_image")
        }
        count = dict(layer_cells=0, attention_steps=0, cells=0)
        with ExitStack() as stack:
            _install(model, stack, count)
            with model.language_model.register_forward_hook(_record(b)):
                actual = deferred_measure(
                    model,
                    processor,
                    entry,
                    category_box=extra,
                    previous=head if mode == "question_aware" else None,
                    anchor=(mode == "question_aware"),
                )
            assert len(a) == len(b) > 0
            for x, y in zip(a, b, strict=True):
                assert torch.equal(x, y)
            assert json.dumps(actual, allow_nan=False) == json.dumps(
                baseline, allow_nan=False
            )
            assert count["cells"] == 13 and count["layer_cells"] == 13 * len(
                model.xattn_blocks
            )
            replay = deferred_measure(
                model, processor, entry, category_box=extra, previous=head
            )
            assert count["cells"] == 23
            assert replay == actual
        assert model._media_state is None
        assert all("forward" not in layer.attn.__dict__ for layer in model.xattn_blocks)
