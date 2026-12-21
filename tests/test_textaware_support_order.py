"""Synthetic K72 interventions with a tiny Qwen decoder and offline vision weights."""

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")
from test_ablation_features import weights  # noqa: F401
from test_textaware_model import build_config
from test_textaware_offline import QUESTIONS, Tokenizer, prompt
from test_textaware_qwen3 import tiny_qwen
from textaware import offline, support_order
from textaware.model import TextAwareForConditionalGeneration


@pytest.fixture
def pilot(weights, monkeypatch, request):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        cfg = build_config(text_config=tiny_qwen().to_dict(), lookwhere_checkpoint=weights[0],
                           selection_mode=getattr(request, "param", "question_aware"),
                           connector_type="mlp", softwhere_topk_patches=72, softwhere_nms_min_dist=2)
        model = TextAwareForConditionalGeneration(cfg).eval()
        pixels = torch.randn(1, 3, 518, 518)
    monkeypatch.setattr(offline, "prompt_inputs", prompt)
    monkeypatch.setattr(model, "generate", lambda *a, **kw: pytest.fail("Unexpected generation"))
    return model, SimpleNamespace(tokenizer=Tokenizer(), chat_options={}), pixels, deepcopy(QUESTIONS)


def _single_ll(model, processor, question, answer, media):
    # Independent unpadded causal alignment, including the last reference token
    # in the input. Position -1 predicts beyond the reference and must be ignored.
    ids = prompt(None, None, question, "cpu", media is not None)["input_ids"]
    tokens = processor.tokenizer(answer)["input_ids"]
    full = torch.cat([ids, torch.tensor([tokens])], 1)
    logits = model(input_ids=full, attention_mask=torch.ones_like(full), visual_tokens=media,
                   use_cache=False).logits[0, -len(tokens)-1:-1].float().log_softmax(-1)
    return logits[torch.arange(len(tokens)), tokens].sum().item()


@pytest.mark.parametrize("pilot", ["question_aware", "image_only"], indirect=True)
def test_five_conditions_against_unpadded_recipient_scores(pilot, monkeypatch):
    model, proc, pixels, questions = pilot
    projected = []
    original = model.resampler.extract_sites

    def extract(pair, encoder, prefix, ids):
        assert torch.is_inference_mode_enabled()
        assert torch.equal(pair[0], pair[1]) and torch.equal(pair[0], pixels[0])
        media = original(pair, encoder, prefix, ids)
        projected.append((ids.clone(), media.clone()))
        return media

    monkeypatch.setattr(model.resampler, "extract_sites", extract)
    rows = support_order.evaluate_pair(*pilot)
    assert len(rows) == len(projected) == 2
    assert json.loads(json.dumps(rows, allow_nan=False)) == rows
    (own_ids, own), (other_ids, other) = projected
    assert torch.equal(other_ids, own_ids.flip(0)) and torch.equal(other, own.flip(0))
    assert (rows[0]["sites"] == rows[1]["sites"]) == (model.config.selection_mode == "image_only")
    assert any(row["sites"] != sorted(row["sites"]) for row in rows)
    assert questions == QUESTIONS and model._media_state is None

    with torch.inference_mode():
        prompts = offline.prepare(proc, questions, "cpu")
        _, maps = offline.selection(model, prompts, pixels.repeat(2, 1, 1, 1))
        assert torch.equal(model.resampler.select(maps, 72), own_ids)
        for key, media in (("MN", own), ("SN", other), ("T", None)):
            inputs = prompts if media is not None else offline.prepare(proc, questions, "cpu", visual=False)
            native = offline.score_answers(model, proc.tokenizer, inputs, questions, media)
            assert [r["scores"][key][0] for r in rows] == [x[0] for x in native]
        for i, row in enumerate(rows):
            assert set(row) == {"sites", "tokens", "scores"}
            assert row["sites"] == own_ids[i].tolist() and row["tokens"] == [1+i, 2-i]
            offline.check_sites(row["sites"], 72)
            scores = row["scores"]
            assert set(scores) == {"MN", "SN", "MR", "SR", "T"}
            if model.config.selection_mode == "image_only":
                assert scores["MN"] == scores["SN"] and scores["MR"] == scores["SR"]
            for key, pair in scores.items():
                media = None
                if key != "T":
                    donor = i if key.startswith("M") else 1-i
                    ids = rows[donor]["sites"]
                    order = sorted(range(72), key=ids.__getitem__) if key.endswith("R") else list(range(72))
                    media = own[donor, order].unsqueeze(0)
                expected = [_single_ll(model, proc, questions[i]["question"], questions[j]["answer"], media)
                            for j in (i, 1-i)]
                assert pair == pytest.approx(expected, abs=1e-5)
                assert all(type(x) is float and x <= 0 for x in pair)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_raster_preserves_projected_slot_values_and_signed_zero(dtype):
    ids = [37 * (i // 12) * 2 + (i % 12) * 2 for i in range(72)]
    sites = [ids[::-1], ids[9:] + ids[:9]]
    media = torch.arange(2*4*72).to(dtype).view(2, 4, 72).transpose(1, 2)
    media[0, 0, 0] = -0.
    out = support_order._raster(media, sites)
    for i, row in enumerate(sites):
        expected = torch.stack([media[i, row.index(site)] for site in ids])
        assert torch.equal(out[i].contiguous().view(torch.uint8), expected.view(torch.uint8))
    assert not support_order._same_bits(media, media.abs())


def test_changed_swap_even_signed_zero_fails_before_scoring(pilot, monkeypatch):
    model = pilot[0]
    original = model.resampler.extract_sites
    calls = []

    def inconsistent(*args):
        result = original(*args)
        result[:, 0, 0] = -0. if calls else 0.
        calls.append(True)
        return result

    monkeypatch.setattr(model.resampler, "extract_sites", inconsistent)
    monkeypatch.setattr(offline, "score_answers", lambda *a: pytest.fail("Swap must be checked first"))
    with pytest.raises(ValueError, match="swapped media"):
        support_order.evaluate_pair(*pilot)


@pytest.mark.parametrize("fault", ["duplicate", "d2", "outside", "size", "image_only"])
def test_invalid_sites_fail_before_extraction(pilot, monkeypatch, fault):
    model = pilot[0]
    ids = torch.arange(72).mul(2).remainder(36) + torch.arange(72).div(18, rounding_mode="floor") * 74
    picks = ids.repeat(2, 1)
    if fault == "size":
        picks = picks[:, :-1]
    elif fault == "image_only":
        model.config.selection_mode = "image_only"
        model.resampler.question_projection = None
        picks[1] = picks[1].flip(0)
    else:
        picks[0, 1] = {"duplicate": 0, "d2": 38, "outside": 1369}[fault]
    monkeypatch.setattr(model.resampler, "select", lambda *a: picks)
    monkeypatch.setattr(model.resampler, "extract_sites", lambda *a: pytest.fail("Invalid selection"))
    with pytest.raises(ValueError, match="sites|D2"):
        support_order.evaluate_pair(*pilot)


@pytest.mark.parametrize("fault", ["shape", "nan", "duplicate", "alias", "overlap", "training", "budget"])
def test_invalid_pair_or_model(pilot, fault):
    model, proc, pixels, questions = pilot
    if fault == "shape":
        pixels = pixels[:, :, :-1]
    elif fault == "nan":
        pixels[0, 0, 0, 0] = torch.nan
    elif fault == "duplicate":
        questions[1]["answer"] = "RED!"
    elif fault == "alias":
        questions[0]["answer"] = "green"  # Tiny tokenizer maps both references to the same tokens.
    elif fault == "overlap":
        questions[1]["target"] = questions[0]["target"]
    elif fault == "training":
        model.train()
    else:
        model.config.softwhere_topk_patches = 64
    with pytest.raises(ValueError):
        support_order.evaluate_pair(model, proc, pixels, questions)


@pytest.mark.parametrize("fault", ["special", "marker", "text_marker"])
def test_prompt_guards(pilot, monkeypatch, fault):
    def invalid(tokenizer, options, question, device, visual=True):
        p = prompt(tokenizer, options, question, device, visual)
        if fault == "special":
            p["input_ids"][p["question_mask"]] = 2
        elif fault == "marker":
            p["input_ids"][0, 0] = 8
        elif not visual:
            p["input_ids"][0, -1] = pilot[0].image_token_id
        return p

    monkeypatch.setattr(offline, "prompt_inputs", invalid)
    with pytest.raises(ValueError, match="special|marker"):
        support_order.evaluate_pair(*pilot)


def test_equal_support_different_native_order_keeps_extractor_context(pilot, monkeypatch):
    model = pilot[0]
    native = torch.tensor([37 * (i // 12) * 2 + (i % 12) * 2 for i in range(72)])
    layouts = torch.stack([native.roll(5), native.flip(0)])
    monkeypatch.setattr(model.resampler, "select", lambda *args: layouts)
    captured = []

    def contextual(pair, encoder, prefix, ids):
        # Encode the original native slot into a projected coordinate. Sorting
        # before this operation would destroy the evidence of native order.
        media = torch.zeros(2, 72, model.config.llm_hidden_size, dtype=torch.bfloat16)
        media[..., 0] = torch.arange(72)
        media[..., 1] = ids
        return media

    def observe(module, args, kwargs):
        captured.append(kwargs.get("visual_tokens"))

    monkeypatch.setattr(model.resampler, "extract_sites", contextual)
    model.register_forward_pre_hook(observe, with_kwargs=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        rows = support_order.evaluate_pair(*pilot)
    assert [r["sites"] for r in rows] == layouts.tolist()
    assert len(captured) == 10 and captured[-2:] == [None, None]
    for i, ids in enumerate((layouts, layouts.flip(0))):
        for media in captured[2*i:2*i+2]:
            assert torch.equal(media[..., 1], ids.bfloat16())
        for media in captured[4+2*i:6+2*i]:
            assert torch.equal(media[..., 0], ids.argsort(1).bfloat16())
            assert torch.equal(media[..., 1], native.expand(2, -1).bfloat16())


@pytest.mark.parametrize("pilot", ["image_only"], indirect=True)
@pytest.mark.parametrize("fault", ["positive", "nonfinite", "length", "native", "raster"])
def test_reject_invalid_foil_or_changed_image_only_scores(pilot, monkeypatch, fault):
    original = offline.score_answers
    calls = []

    def faulty(*args):
        results = original(*args)
        calls.append(True)
        if len(calls) == {"native": 4, "raster": 8}.get(fault, 2):
            x, length = results[0]
            results[0] = {"positive": (0.1, length), "nonfinite": (-torch.inf, length),
                          "length": (x, length+1)}.get(fault, (x-1., length))
        return results

    monkeypatch.setattr(offline, "score_answers", faulty)
    with pytest.raises(ValueError, match="Invalid reference|different scores"):
        support_order.evaluate_pair(*pilot)


@torch.inference_mode()
def test_native_bf16_scores_reproduce_offline_replay(pilot):
    model, proc, pixels, questions = pilot
    pair = pixels.repeat(2, 1, 1, 1)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        rows = support_order.evaluate_pair(*pilot)
        prompts = offline.prepare(proc, questions, "cpu")
        prefix, maps = offline.selection(model, prompts, pair)
        for key, swapped in (("MN", False), ("SN", True)):
            _, sites, media = offline.extract(model, pair, prefix, maps, 72, swapped=swapped)
            assert media.dtype == torch.bfloat16
            assert sites == [r["sites"] for r in (rows[::-1] if swapped else rows)]
            refs = offline.score_answers(model, proc.tokenizer, prompts, questions, media)
            assert [r["scores"][key][0] for r in rows] == [x for x, _ in refs]
