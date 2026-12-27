"""Integration restricted to tiny, synthetic, untrained local CPU objects."""

import json
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch
from test_refcoco_reuse import _setup
from textaware import refcoco_donor_sites as ds

from projections import projected_media

pytest_plugins = ["test_ablation_features"]


def _record(objects):
    def capture(module, args, output):
        logits = output.logits
        assert logits.device.type == "cpu" and torch.isfinite(logits).all()
        objects.append(logits.detach().contiguous().view(torch.uint8).clone())

    return capture


def _install(model, open_cell, count):
    """For synthetic verification only. Compare exact media on every call."""
    original = model.generate

    def checking(generate_media, layer, stack):
        key_value = None
        snapshot = None

        def handle(x, media, t, v, bias):
            nonlocal key_value, snapshot
            assert x.device.type == media.device.type == "cpu" and not model.training
            if key_value is None:
                snapshot = generate_media[:, None].to(media.dtype).clone()
                key_value = stack.enter_context(projected_media(layer, media))
                count["layer_cells"] += 1
            if (
                snapshot.shape != media.shape
                or snapshot.dtype != media.dtype
                or not torch.equal(snapshot, media)
            ):
                raise ValueError("Media changed inside a generation")
            count["attention_steps"] += 1
            return key_value(x, t, v, bias)

        return handle

    def one(**kwargs):
        assert not kwargs["use_cache"] and not kwargs["do_sample"]
        assert kwargs["visual_tokens"].device.type == "cpu"
        with ExitStack() as scope:
            for block in model.xattn_blocks:
                layer = block.attn
                scope.enter_context(
                    patch.object(
                        layer,
                        "forward",
                        checking(kwargs["visual_tokens"], layer, scope),
                    )
                )
            count["cells"] += 1
            return original(**kwargs)

    open_cell.enter_context(patch.object(model, "generate", one))


@pytest.mark.parametrize("mode", ["image_only", "question_aware"])
@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("seed", [42, 43])
def test_each_growing_prefix(weights, mode, bf16, seed):
    torch.manual_seed(seed)
    model, processor, case = _setup(weights, True, 72, mode)
    model.eval().requires_grad_(False)
    native = [layer.attn.forward for layer in model.xattn_blocks]
    assert len(native) > 0 and any(
        block.attn_gate.item() != 0 for block in model.xattn_blocks
    )
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16),
    ):
        entry = ds.prepare_donor_batch(model, processor, [case])[seed % 2]
        a, b = [], []
        with model.language_model.register_forward_hook(_record(a)):
            baseline = ds.measure(model, processor, entry)
        count = dict(layer_cells=0, attention_steps=0, cells=0)
        with ExitStack() as stack:
            _install(model, stack, count)
            stack.enter_context(model.language_model.register_forward_hook(_record(b)))
            got = ds.measure(model, processor, entry)
        assert model._media_state is None
        assert [layer.attn.forward for layer in model.xattn_blocks] == native
        assert count["cells"] == len(ds.CELLS) == 13
        assert count["layer_cells"] == 13 * len(native)
        assert count["attention_steps"] >= count["layer_cells"]
        assert len(a) == len(b) > 0
        for first, second in zip(a, b, strict=True):
            assert torch.equal(first, second)
        assert tuple(baseline) == tuple(got) == ds.CELLS
        assert json.dumps(baseline, allow_nan=False) == json.dumps(got, allow_nan=False)
        assert got["sham"] == got["matched"]
        if mode == "image_only":
            assert got["matched"] == got["swapped"]
        assert (
            ds.measure(
                model,
                processor,
                entry,
                previous={
                    key: baseline[key]["prediction"]
                    for key in ("matched", "swapped", "wrong_image")
                },
            )
            == baseline
        )
