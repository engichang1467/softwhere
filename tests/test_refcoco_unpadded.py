"""Natural-width diagnostics with synthetic media and randomly initialized Qwen3."""

import json
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")
from transformers import Qwen3Config, Qwen3ForCausalLM

from test_ablation_features import weights  # noqa: F401
from test_batched_refcoco import _example, _scalar
from test_verify_batched_refcoco import _args, _row
from textaware import refcoco_unpadded as natural
from textaware.flamingo import FlamingoLayer
from tools import verify_batched_refcoco as smoke


@pytest.mark.parametrize("connector,k,marker", [
    ("mlp", 72, False), ("gated", 32, False), ("gated", 16, True), ("mlp", None, False),
])
@pytest.mark.parametrize("cached", [True, False])
def test_length_groups_preserve_order_and_native_scores(weights, connector, k, marker, cached):
    model, tok, prompts, visual, targets, foils = _example(weights, connector, k)
    if marker:
        visual = None
    elif visual is not None:
        visual = torch.cat((visual, visual[1:2]))
    args = model, tok, [*prompts, prompts[0]], visual, [*targets, targets[1]], [*foils, foils[1]]
    assert natural.groups(args[2]) == [[0, 2], [1]]
    expected = _scalar(*args)
    shapes = []

    def observe(m, a, kw):
        shapes.append((kw["inputs_embeds"].shape[:2], kw.get("use_cache")))

    with model.language_model.register_forward_pre_hook(observe, with_kwargs=True):
        actual = natural.decode_and_margin(*args, cached=cached, marker_only=marker)
    assert actual == expected
    extra = k-1 if k and connector == "mlp" else 0
    assert shapes[0] == ((2, len(prompts[0]["input_ids"]) + extra), cached)
    assert ((1, len(prompts[1]["input_ids"]) + extra), cached) in shapes
    assert all(shape[0] == 1 and use_cache is False for shape, use_cache in shapes[-6:])
    assert model._media_state is None
    assert all(m.media is None for m in model.modules() if isinstance(m, FlamingoLayer))


@pytest.mark.parametrize("cached", [True, False])
def test_each_row_stops_at_first_eos(weights, cached):
    model, tok, prompts, visual, targets, foils = _example(weights, "mlp")
    model.generation_config.eos_token_id = [2, 8]
    steps = []

    def scripted(m, args, output):
        if len(output.logits) == 2:
            step = len(steps)
            steps.append(step)
            output.logits.zero_()
            output.logits[0, -1, 2] = 3
            output.logits[1, -1, 8 if step == 2 else 6] = 3

    with model.language_model.register_forward_hook(scripted):
        results = natural.decode_and_margin(model, tok, [prompts[0]]*2, visual, targets, foils, cached=cached)
    assert [r["tokens"] for r in results] == [[2], [6, 6, 8]]
    assert not any(r["at_limit"] for r in results)


@pytest.mark.parametrize("amp", [False, True])
@torch.inference_mode()
def test_longer_qwen_live_positions_and_native_margins(weights, amp):
    model, tok, items, vis, targets, foils = _example(weights, "mlp", 72)
    torch.manual_seed(71)
    model.language_model = Qwen3ForCausalLM(Qwen3Config(
        hidden_size=48, intermediate_size=128, num_hidden_layers=12,
        num_attention_heads=4, num_key_value_heads=2, head_dim=12, vocab_size=208,
        tie_word_embeddings=False, eos_token_id=2, pad_token_id=0, attn_implementation="sdpa")).eval()
    if amp:
        model.language_model.bfloat16()
        vis = vis.bfloat16()
    for item in items:
        item["input_ids"] = torch.cat([item["input_ids"], torch.randint(4, 202, (34,))])
        item["attention_mask"] = torch.ones_like(item["input_ids"])
        item["question_mask"] = torch.zeros_like(item["input_ids"], dtype=torch.bool)
    batch = model, tok, items, vis, targets, foils
    traces = []

    def observe(m, a, kw):
        traces.append((kw["inputs_embeds"], kw["position_ids"]))

    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        with model.language_model.register_forward_pre_hook(observe, with_kwargs=True):
            expected = _scalar(*batch)
        scalar = traces[:]
        traces.clear()
        with model.language_model.register_forward_pre_hook(observe, with_kwargs=True):
            natural.fixed.decode_and_margin(*batch, prompt_width=128)
        start = 0
        for i, ref in enumerate(expected):
            x, pos = scalar[start]
            n = x.shape[1]
            assert torch.equal(pos[0], torch.arange(n))
            assert torch.equal(pos[0], traces[0][1][i, -n:])
            assert torch.equal(x[0], traces[0][0][i, -n:])
            for step in range(1, len(ref["tokens"])):
                assert scalar[start+step][1][0, -1] == traces[step][1][i, -1]
            start += len(ref["tokens"]) + 2
        assert natural.decode_and_margin(*batch) == expected
        fast = natural.decode_and_margin(*batch, cached=True)
        # Cache parity is a measured property of a backend and shape. It must
        # never be inferred from teacher-forced scores or tiny FP32 fixtures.
        for a, b in zip(fast, expected, strict=True):
            for key in ("true_logp", "foil_logp", "margin_nats"):
                assert a[key] == b[key]


@pytest.mark.parametrize("candidate", ["unpadded-native", "unpadded-cache"])
def test_cli_binds_candidate_and_scores(weights, monkeypatch, tmp_path, candidate):
    model, tok, *_ = _example(weights, "mlp")
    processor = SimpleNamespace(tokenizer=tok, chat_options={})
    root = tmp_path/"data"
    root.mkdir()
    (root/"audit.json").write_text("{}")
    monkeypatch.setattr(smoke, "load_manifest", lambda *_: [_row()])
    monkeypatch.setattr(smoke, "pixels", lambda *_: torch.zeros(3, 518, 518))
    monkeypatch.setattr(smoke, "_load", lambda *_: (model, processor, dict(checkpoint_sha256="1"*64)))
    args = [*_args(tmp_path), "--candidate", candidate]
    with pytest.raises(SystemExit):
        smoke.parse([*args, "--margin-atol", "0.5"])
    smoke.main(args)
    report = json.loads((tmp_path/"out"/"report.json").read_text())
    cell = report["results"]["C/72"]
    assert cell["generation_calls"] == cell["singleton_calls"] == 2
    assert cell["exact_scores"] and report["passed"] and report["candidate"] == candidate
    assert report["prompt_width_is_limit"] and report["margin_atol"] == 0


def test_bad_width_mixed_marker_and_media_cleanup(weights, monkeypatch):
    args = _example(weights, "gated")
    model = args[0]
    with pytest.raises(ValueError, match="width"):
        natural.decode_and_margin(*args, prompt_width=1)
    with pytest.raises(ValueError, match="aligned"):
        natural.decode_and_margin(*args[:-1], args[-1][:1])
    with pytest.raises(ValueError, match="marker_only"):
        natural.decode_and_margin(*args, marker_only=True)

    def fail(*a, **kw):
        raise RuntimeError("injected")

    monkeypatch.setattr(natural, "score", fail)
    with pytest.raises(RuntimeError, match="injected"):
        natural.decode_and_margin(*args, cached=True)
    assert model._media_state is None
    assert all(m.media is None for m in model.modules() if isinstance(m, FlamingoLayer))
