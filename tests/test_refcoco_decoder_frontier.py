"""Synthetic CPU Qwen3 forwards. No checkpoints, external tokenizer or image inputs."""
from contextlib import contextmanager
import json
import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

pytest.importorskip("transformers")

from test_textaware_model import build_model
from test_textaware_qwen3 import tiny_qwen
from textaware.config import LLM_NAMES
from textaware.flamingo import FlamingoLayer
from tools import refcoco_decoder_frontier as diag


def _toy(connector="mlp", eager=False):
    # Only projected media are supplied. Keep the real decoder and bypass vision construction.
    with patch("textaware.vision.FrozenLookWhere", return_value=torch.nn.Identity()), \
         patch("textaware.vision.SparseResampler", return_value=torch.nn.Identity()):
        model = build_model(open_gates=True, llm_model_name=LLM_NAMES["qwen3"],
                            text_config=tiny_qwen().to_dict(), connector_type=connector,
                            lookwhere_checkpoint="lookwhere_dinov2.pt", softwhere_topk_patches=72,
                            selection_mode="question_aware", train_media_token_embedding=connector == "gated")
    model.pilot = {"arm": "C" if connector == "mlp" else "D", "seed": 42}
    if eager:
        model.language_model.set_attn_implementation("eager")
    model.generation_config.eos_token_id = [2, 3]
    model.generation_config.pad_token_id = 0
    model.generation_config.suppress_tokens = [7]
    processor = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0))
    media = torch.randn(2, 72, 48, generator=torch.Generator().manual_seed(727))
    prompts = [[6, model.image_token_id, 19, 28, 33], [14, 18, model.image_token_id, 24]]
    entries = []
    for i, tokens in enumerate(prompts):
        ids = torch.tensor(tokens)
        p = dict(input_ids=ids, attention_mask=torch.ones_like(ids), question_mask=ids.eq(tokens[-1]))
        entries.append(dict(cpu=p, media={"own": media[i:i+1], "other": media[1-i:2-i]}))
    return model, processor, entries


@contextmanager
def _scripted(model, when, observe=None, *, by_batch=False):
    """Keep real embeddings, attention, cache mutation and generation. Control only the winners."""
    extra = 71 if model.config.connector_type == "mlp" else 0
    marker = model.image_token_id

    def change(_module, _args, kw, out):
        x = out.logits[:, -1]
        cached = kw.get("use_cache") is True
        if cached:
            n = kw["cache"].layers[0].cumulative_length.item()
            step = n - (8 + extra) + 1
        else:
            step = kw["inputs_embeds"].size(1) - (4 + extra) + 1
            if kw["inputs_embeds"].size(1) >= 8 + extra and isinstance(kw["attention_mask"], dict):
                step -= 4
        if observe:
            observe(kw)
        # Suppressed winners should never affect the reported top-two margin.
        x.fill_(-3)
        x[:, marker] = 20
        x[:, 7] = 19
        x[:, 15] = 2
        switch = len(x) > 1 if by_batch else cached
        if step < when:
            x[:, 16] = 5
        elif step == when and switch:
            x[:, 17] = 6
        else:
            x[:, 2] = 7
        if len(x) > 1:
            x[0].fill_(-3)
            x[0, 2] = 9
            # Companion zero has already stopped, but the static loop keeps going.
            if step > 1:
                x[0, 18] = 10

    with model.language_model.register_forward_hook(change, with_kwargs=True):
        yield


def _run(args, when=3, **options):
    left = [16] * (when-1) + [2]
    right = ([16] * (when-1) + [17, 2])[:24]
    return diag.trace(*args, options.pop("condition", "matched"), left, right,
                      index=1, batch_size=2, prompt_width=8, **options)


@pytest.mark.parametrize("connector,amp,eager", [
    ("mlp", False, False), ("gated", False, True), ("mlp", True, True), ("gated", True, False)])
def test_first_difference_endpoints_and_controls(connector, amp, eager):
    args = _toy(connector, eager)
    model, _, entries = args
    before = {k: v.clone() for k, v in model.state_dict().items()}
    layers = [m for m in model.language_model.modules() if isinstance(m, FlamingoLayer)]
    sentinel = object()
    model._media_state = sentinel
    for layer in layers:
        layer.condition(sentinel, sentinel, sentinel)
    observed = []
    width = 79 if connector == "mlp" else 8

    def verify(kw):
        if len(kw["inputs_embeds"]) != 4:
            return
        h = kw["inputs_embeds"]
        mask = kw["attention_mask"]["full_attention"]
        if mask.dtype != torch.bool:
            mask = mask == 0
        observed.append((h.size(1), mask.size(-1)))
        assert torch.equal(h[1], h[2]) and torch.equal(h[2], h[3])
        assert kw["position_ids"][1, -1].item() >= width - 5
        assert not mask[1, 0, -1, :4].any()
        if h.size(1) > 1:
            assert mask[1, 0, :4].sum() == 4
            if connector == "mlp":
                assert torch.equal(h[1, 6:78], entries[1]["media"]["other"][0].to(h.dtype))
            else:
                assert torch.equal(layers[0].media[1, 0], entries[1]["media"]["other"][0].to(h.dtype))
        if h.size(1) == width + 2:
            # Recompute all rows using the actual companion sequence after its EOS.
            assert torch.equal(h[0, -2:], model.get_input_embeddings().weight[[2, 18]].to(h.dtype))

    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp), _scripted(model, 3, verify):
        result = _run(args, condition="swapped")
    assert result["diverged"] == 1 and result["step"] == result["first_logit_step"] == 3
    assert (result["scalar_eos"], result["fixed_eos"]) == (1, 0)
    assert (result["scalar_margin"], result["fixed_margin"]) == (5., 4.)
    assert result["scalar_advantage"] > 0 > result["fixed_advantage"]
    assert result["static_flip"] == result["endpoint_flip"] == result["singleton_cache_flip"] == 1
    assert result["incremental_flip"] == result["batching_flip"] == result["mask_flip"] == 0
    assert result["wrapper_flip"] == result["padding_flip"] == 0
    assert (width+2, width+2) in observed and (width+2, width+23) in observed
    assert result["key_changed"] >= 0 and result["value_changed"] >= 0
    assert all(type(x) in (float, int) and math.isfinite(x) for x in result.values())
    assert all("token" not in k and "_id" not in k for k in result)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert model._media_state is sentinel
    assert all(layer.media is sentinel and layer.text_time is sentinel for layer in layers)
    assert not model.training and not model.language_model._forward_hooks
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


@pytest.mark.parametrize("when", [1, 24])
def test_batch_effect_with_eos_at_either_boundary(when):
    args = _toy("gated")
    with _scripted(args[0], when, by_batch=True):
        r = _run(args, when)
    assert r["step"] == when and r["batching_flip"] == r["cached_batching_flip"] == 1
    assert r["batch_cache_flip"] == r["singleton_cache_flip"] == 0
    if when == 1:
        assert r["key_changed"] == r["value_changed"] == 0


@pytest.mark.parametrize("connector", ["mlp", "gated"])
def test_companion_check_stops_at_first_eos_but_rejects_real_drift(connector):
    args = _toy(connector)
    args = (*args[:2], args[2] * 2)
    batch = [[2]] + [[16, 16, 17, 2] for _ in range(3)]
    with _scripted(args[0], 3):
        result = _run(args, fixed_batch=batch)
    assert result["fixed_rows_verified"] == 4 and result["has_padding"]
    for key in ("repeat", "pad_content", "companions", "row_rotation"):
        assert result[key+"_max_abs"] == result[key+"_flip"] == 0
    with _scripted(args[0], 3, by_batch=True):
        result = _run(args, fixed_batch=batch)
    assert result["padded_width_flip"] == result["unpadded_width_flip"] == 1
    assert result["row_rotation_flip"] == result["companions_flip"] == 0
    with pytest.raises(ValueError, match="Wrong companion batch"):
        _run(args, fixed_batch=batch[:-1])
    batch[0] = [18, 2]
    with _scripted(args[0], 3), pytest.raises(ValueError, match="Companion replay drift"):
        _run(args, fixed_batch=batch)


def test_no_forward_when_tokens_agree():
    args = _toy()
    def reject(*_):
        pytest.fail("No divergence to trace")
    with args[0].language_model.register_forward_hook(reject):
        for tok in ([16, 3], [18]*24):
            assert diag.trace(*args, "matched", tok, tok, batch_size=1) == dict(diverged=0, step=0)


@pytest.mark.parametrize("invalid", [[], [True, 2], [-1, 2], [208, 2], [7, 2], [199, 2],
                                     [3, 2], [2]*25, [16]*23, [16]*24+[2], (16, 2)])
def test_invalid_generated_suffix(invalid):
    with pytest.raises(ValueError, match="EOS"):
        diag._first(invalid, [2], 208, {2, 3}, [7, 199])


def test_bad_requests_fail_before_replay():
    model, proc, entries = _toy()
    def run(rows=entries, **kw):
        return diag.trace(model, proc, rows, kw.pop("condition", "matched"), [2], [2], **kw)

    for bad in (dict(condition="text_only"), dict(index=-1), dict(index=2), dict(index=True),
                dict(prompt_width=4), dict(batch_size=0), dict(batch_size=True)):
        with pytest.raises(ValueError):
            run(**bad)
    with pytest.raises(ValueError):
        run(entries[:1])
    p = entries[0]["cpu"]
    for k, value in (("labels", p["input_ids"]), ("input_ids", torch.zeros_like(p["input_ids"])),
                     ("attention_mask", torch.zeros_like(p["attention_mask"])),
                     ("question_mask", torch.zeros_like(p["question_mask"]))):
        with pytest.raises(ValueError):
            run([dict(entries[0], cpu={**p, k: value}), entries[1]])
    for visual in (torch.zeros(1, 16, 48), torch.full((1, 72, 48), torch.nan)):
        with pytest.raises(ValueError):
            run([dict(entries[0], media=dict(own=visual)), entries[1]])
    model.pilot["arm"] = "D"
    with pytest.raises(ValueError):
        run()
    model.pilot["arm"] = "C"
    model.train()
    with pytest.raises(ValueError):
        run()


@pytest.mark.parametrize("which", ["scalar", "fixed"])
def test_endpoint_must_reproduce_complete_supplied_suffix(which):
    args = _toy("gated")
    left, right = [16, 16, 2], [16, 16, 17, 2]
    (left if which == "scalar" else right)[-1] = 3
    with _scripted(args[0], 3), pytest.raises(ValueError, match="replay drift"):
        diag.trace(*args, "matched", left, right, index=1, batch_size=2, prompt_width=8)
    assert not args[0].language_model._forward_hooks and args[0]._media_state is None
    assert all(m.media is None for m in args[0].language_model.modules() if isinstance(m, FlamingoLayer))


def test_real_logits_and_different_first_numeric_step():
    # Preserve all native intermediate hidden values. A bounded offset before
    # the first choice change distinguishes numeric drift from argmax drift.
    args = _toy()
    lm = args[0].language_model

    def shift(_lm, _args, kw, out):
        if kw.get("use_cache") and len(out.logits) == 4:
            out.logits[1, -1, 14] += .125
    with _scripted(args[0], 3), lm.register_forward_hook(shift, with_kwargs=True):
        r = _run(args)
    assert r["first_logit_step"] == 1 < r["step"] == 3
    assert r["fixed_advantage"] == -9 and r["scalar_advantage"] == 10


def test_failure_after_conditioning_clears_hook_and_restores_state():
    args = _toy("gated")
    model = args[0]
    sentinel = object()
    model._media_state = sentinel
    layers = [m for m in model.language_model.modules() if isinstance(m, FlamingoLayer)]
    for m in layers:
        m.condition(sentinel, sentinel, sentinel, sentinel)

    def fail(kw):
        if kw.get("use_cache") and len(kw["inputs_embeds"]) == 4:
            raise RuntimeError("test abort")
    with _scripted(model, 3, fail), pytest.raises(RuntimeError, match="test abort"):
        _run(args)
    assert all(m.media is m.text_time is m.media_valid is m.media_bias is sentinel for m in layers)
    assert model._media_state is sentinel and not model.language_model._forward_hooks


@pytest.mark.parametrize("damage", ["position", "logit", "cache"])
def test_inconsistent_frontier_rejected(damage):
    args = _toy()
    def corrupt(_lm, _args, kw, out):
        if kw.get("use_cache") and len(out.logits) == 4 and int(kw["cache"].layers[0].cumulative_length) == 81:
            if damage == "position":
                kw["position_ids"][1, -1] += 1
            elif damage == "logit":
                out.logits[1, -1, 14] = torch.nan
            else:
                kw["cache"].layers[1].cumulative_length += 1

    with _scripted(args[0], 3), args[0].language_model.register_forward_hook(corrupt, with_kwargs=True):
        with pytest.raises(ValueError):
            _run(args)


def test_live_kv_excludes_padding_future_and_companions():
    keys = torch.arange(2*2*6*3, dtype=torch.float32).reshape(2, 2, 6, 3)
    layers = [SimpleNamespace(keys=keys.clone(), values=keys.clone(), cumulative_length=torch.tensor(5))
              for _ in range(2)]
    cache = SimpleNamespace(layers=layers)
    a = diag._snapshot(cache, 1, 2, 5, 6)
    layers[0].keys[0].fill_(torch.nan)
    layers[0].values[1, :, :2].fill_(torch.nan)
    layers[0].keys[1, :, 5:].fill_(torch.nan)
    layers[1].keys[1, 0, 4, 0] += 2
    b = diag._snapshot(cache, 1, 2, 5, 6)
    assert diag._cache_deltas(a, b) == dict(key_changed=1, key_max_abs=2., key_first_layer=2,
                                            value_changed=0, value_max_abs=0., value_first_layer=0)
    b[0, 0, 0, 0] = torch.inf
    with pytest.raises(ValueError):
        diag._cache_deltas(a, b)


@pytest.mark.parametrize("connector", ("mlp", "gated"))
def test_real_scalar_logits_with_only_fixed_winner_forced(connector):
    # Use the native unmodified Qwen3 scalar trajectory. Alter only one
    # cached recipient's prefill winner to exercise the divergence branch.
    model, processor, entries = _toy(connector)
    item = {k: v[None] for k, v in entries[0]["cpu"].items()}
    with torch.inference_mode():
        tokens = model.generate(**item, visual_tokens=entries[0]["media"]["own"],
                                do_sample=False, max_new_tokens=24, use_cache=False)
        scalar = tokens[0, item["input_ids"].size(1):].tolist()
    stop = 2 if scalar[0] != 2 else 3

    def force(_lm, _args, kw, out):
        if kw.get("use_cache") and len(out.logits) == 2 and kw["inputs_embeds"].size(1) > 1:
            out.logits[0, -1, stop] = 100

    with model.language_model.register_forward_hook(force, with_kwargs=True):
        r = diag.trace(model, processor, entries, "matched", scalar, [stop], index=0,
                       batch_size=1, prompt_width=128)
    assert r["step"] == 1 and r["fixed_eos"] == r["endpoint_flip"] == 1
    assert r["static_flip"] == 1 and r["incremental_max_abs"] == 0
    assert r["scalar_margin"] >= 0 and r["fixed_margin"] > 0


def test_equal_margin_third_winner_and_suppression():
    x = torch.tensor([0., 5., 5., 1., 19.])
    y = torch.tensor([0., 4., 5., 1., -1.])
    z = torch.tensor([0., 4., 5., 8., 19.])
    logits = {k: z for pair in diag._EDGES.values() for k in pair}
    logits.update(scalar=x, fixed=y)
    out = diag._summarize(logits, torch.tensor([False, False, False, False, True]), 1, 2)
    assert out["scalar_margin"] == 0 and out["fixed_margin"] == 1
    assert out["endpoint_max_abs"] == 1 and out["endpoint_flip"] == 1
    assert out["fresh_fixed_win"] == out["fresh_scalar_win"] == 0


@pytest.mark.parametrize("query", [4, 1])
@pytest.mark.parametrize("kind", ["sdpa", "eager"])
def test_visible_key_invariant(query, kind):
    mask = torch.tensor([[1,0,0,0,0], [0,1,0,0,0], [0,1,1,0,0], [0,1,1,1,0]], dtype=torch.bool)
    if kind == "eager":
        mask = torch.zeros(mask.shape).masked_fill(~mask, torch.finfo(torch.float32).min)
    data = dict(position_ids=torch.tensor([[0, 0, 1, 2]])[:, -query:],
                inputs_embeds=torch.zeros(1, query, 8),
                attention_mask={"full_attention": mask[-query:][None,None]})
    diag._causal_row(data, 0, 1, 4, 5, kind)
    for key in (0, 2, 4):
        value = mask[-1, key].clone()
        mask[-1, key] = (not value) if kind == "sdpa" else -100.
        with pytest.raises(ValueError):
            diag._causal_row(data, 0, 1, 4, 5, kind)
        mask[-1, key] = value
    data["position_ids"][0, -1] = 1
    with pytest.raises(ValueError):
        diag._causal_row(data, 0, 1, 4, 5, kind)


@pytest.mark.parametrize("same", [False, True])
def test_condition_order_preflight(same):
    model, processor, entries = _toy("gated")
    for i, e in enumerate(entries):
        e["sites"] = list(range(i, i+72))
        if same:
            e["media"]["other"] = e["media"]["own"].clone()
    result = diag.repeat_prefill(model, processor, entries, batch_size=1, prompt_width=8)
    if same:
        assert result == {"distinct_media": False}
    else:
        assert result["distinct_media"] and result["same_sites"]
        assert result["repeated_keys"] and result["repeated_values"] and result["repeated_logits"]
