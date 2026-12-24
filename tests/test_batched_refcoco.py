"""Synthetic scalar-vs-batch checks. No model downloads, datasets or training."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from test_ablation_features import weights  # noqa: F401
from test_textaware_model import build_model
from test_textaware_qwen3 import tiny_qwen
from textaware import batched_refcoco as batch
from textaware.config import LLM_NAMES
from textaware.evaluate_refcoco import score
from textaware.flamingo import FlamingoLayer
from textaware.refcoco import Frame, prompt


def _example(weights, connector="mlp", k=16):
    vocab = ["[PAD]", "[UNK]", "[EOS]", "<image>", "user", "assistant", "red", "bus",
             "blue", "car", "on", "the", "left", "[", "]", ",", *"0123456789"]
    vocab += [f"token{i}" for i in range(len(vocab), 208)]
    backend = Tokenizer(models.WordLevel(dict(zip(vocab, range(len(vocab)))), unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Whitespace(), pre_tokenizers.Digits(individual_digits=True)])
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]", eos_token="[EOS]")
    tok.chat_template = "user {{ messages[0]['content'] }} assistant"
    model = build_model(open_gates=True, llm_model_name=LLM_NAMES["qwen3"],
                        text_config=tiny_qwen().to_dict(), lookwhere_checkpoint=weights[0],
                        softwhere_topk_patches=72, connector_type=connector)
    model.setup_tokenizer(tok)
    processor = SimpleNamespace(tokenizer=tok, chat_options={})
    prompts = [prompt(processor, text, visual=k is not None) for text in ("red bus", "blue car on the left")]
    assert len(prompts[0]["input_ids"]) != len(prompts[1]["input_ids"])
    frame = Frame(80, 40)
    answers = [frame.encode(box) for box in ((0, 0, 30, 40), (50, 0, 80, 40))]
    assert len(tok(answers[0], add_special_tokens=False)["input_ids"]) > 1
    visual = None if k is None else torch.randn(2, k, 48, generator=torch.Generator().manual_seed(71))
    if connector == "gated":
        model.media_marker_delta = torch.nn.Parameter(torch.linspace(-.1, .1, 48))
    return model, tok, prompts, visual, answers, answers[::-1]


@torch.inference_mode()
def _scalar(model, tok, prompts, visual, targets, foils):
    rows = []
    for i, item in enumerate(prompts):
        inputs = {k: v.unsqueeze(0) for k, v in item.items()}
        media = visual[i:i+1] if visual is not None else None
        ids = model.generate(**inputs, visual_tokens=media, max_new_tokens=24, do_sample=False, use_cache=False)
        tokens = ids[0, len(item["input_ids"]):]
        true = score(model, tok, inputs, media, targets[i])
        foil = score(model, tok, inputs, media, foils[i])
        rows.append(dict(tokens=tokens.tolist(), text=tok.decode(tokens, skip_special_tokens=True),
                         true_logp=true, foil_logp=foil, margin_nats=true-foil, at_limit=len(tokens) == 24))
    return rows


@pytest.mark.parametrize("width", [48, 128])
@pytest.mark.parametrize("connector,k,amp", [
    (connector, k, amp) for connector in ("mlp", "gated") for k in (16, 32, 72, None)
    for amp in (False, True)])
def test_scalar_tokens_render_and_log_probabilities(weights, connector, k, amp, width):
    args = _example(weights, connector, k)
    model = args[0]
    if amp:
        model.language_model.bfloat16()
        if k:
            args = (*args[:3], args[3].bfloat16(), *args[4:])
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        expected = _scalar(*args)
        actual = batch.decode_and_margin(*args, prompt_width=width)
    for got, want in zip(actual, expected, strict=True):
        assert got.keys() == want.keys()
        for field in ("tokens", "text", "at_limit"):
            assert got[field] == want[field]
        errors = [abs(got[field] - want[field]) for field in ("true_logp", "foil_logp", "margin_nats")]
        # Padding and batched reductions can alter scores. Only these numeric
        # checks use a tolerance. Decoded IDs and rendered text must be exact.
        assert max(errors) <= (1e-3 if amp else 2e-5)
    assert model._media_state is None
    assert all(m.media is None for m in model.modules() if isinstance(m, FlamingoLayer))


@pytest.mark.parametrize("connector", ["mlp", "gated"])
def test_fixed_shapes_and_no_visual_recomputation(weights, connector):
    args = _example(weights, connector, 32)
    model = args[0]
    calls = []

    def observe(_module, _args, kw):
        calls.append((kw["inputs_embeds"].shape[:2], kw["attention_mask"]["full_attention"].shape,
                      kw["position_ids"].shape, kw["logits_to_keep"]))

    def reject_vision(*args):
        pytest.fail("Projected media must be reused")

    with (model.language_model.register_forward_pre_hook(observe, with_kwargs=True),
          model.vision_encoder.register_forward_pre_hook(reject_vision),
          model.resampler.register_forward_pre_hook(reject_vision)):
        batch.decode_and_margin(*args, prompt_width=48)
    width = 48 + (31 if connector == "mlp" else 0)
    assert calls[0] == ((2, width), (2, 1, width, width+23), (2, width), 1)
    assert calls[1:24] == [((2, 1), (2, 1, 1, width+23), (2, 1), 1)]*23
    assert calls[24:] == [((2, width+23), (2, 1, width+23, width+23), (2, width+23), 24)]*2


def test_eos_per_row_and_suppression_without_masking_teacher_scores(weights):
    args = _example(weights)
    model, tok = args[:2]
    model.generation_config.eos_token_id = [2, 8]
    model.generation_config.suppress_tokens = [17]
    steps = []

    def scripted(_module, _args, output):
        if output.logits.shape[1] == 1:
            step = len(steps)
            steps.append(step)
            output.logits.zero_()
            output.logits[:, :, model.image_token_id] = 9
            output.logits[:, :, 17] = 8
            output.logits[0, :, 2] = 1
            output.logits[1, :, 8 if step == 2 else 6] = 1

    with model.language_model.register_forward_hook(scripted):
        got = batch.decode_and_margin(*args)
    assert len(steps) == 24
    assert got[0]["tokens"] == [2] and got[1]["tokens"] == [6, 6, 8]
    assert all(r["text"] == tok.decode(r["tokens"], skip_special_tokens=True) and not r["at_limit"] for r in got)
    expected = _scalar(*args)
    assert [r["true_logp"] for r in got] == pytest.approx([r["true_logp"] for r in expected], abs=2e-5)


def test_fail_closed_and_clear_gates(weights, monkeypatch):
    args = _example(weights, "gated")
    model, tok, prompts, media, boxes, foils = args
    with pytest.raises(ValueError, match="width"):
        batch.decode_and_margin(*args, prompt_width=1)
    with pytest.raises(ValueError, match="marker"):
        batch.decode_and_margin(model, tok, prompts, None, boxes, foils)
    with pytest.raises(ValueError, match="aligned"):
        batch.decode_and_margin(model, tok, prompts, media, boxes[:1], foils)
    with pytest.raises(ValueError, match="reference"):
        batch.decode_and_margin(model, tok, prompts, media, boxes, [boxes[0], "1"*25])
    with pytest.raises(ValueError, match="budget"):
        batch.decode_and_margin(model, tok, prompts, media[:, :15], boxes, foils)
    with monkeypatch.context() as patch:
        patch.setattr(model.generation_config, "forced_eos_token_id", 0)
        with pytest.raises(ValueError, match="forced_eos"):
            batch.decode_and_margin(*args)
    with monkeypatch.context() as patch:
        patch.setattr(model.generation_config, "repetition_penalty", 1.1)
        with pytest.raises(ValueError, match="repetition"):
            batch.decode_and_margin(*args)

    def fail(*args, **kwargs):
        raise RuntimeError("injected")

    with monkeypatch.context() as patch:
        patch.setattr(model.language_model, "forward", fail)
        with pytest.raises(RuntimeError, match="injected"):
            batch.decode_and_margin(*args)
    assert all(m.media is None for m in model.modules() if isinstance(m, FlamingoLayer))
    model.train()
    with pytest.raises(ValueError, match="eval mode"):
        batch.decode_and_margin(*args)


def test_device_loop_has_no_tensor_scalar_reads(weights, monkeypatch):
    args = _example(weights, "gated")
    greedy = batch._greedy

    def reject(*_args, **_kwargs):
        pytest.fail("Read a device scalar during generation")

    def guarded(*values):
        with monkeypatch.context() as patch:
            for name in ("item", "cpu", "tolist", "__bool__", "__int__", "__float__"):
                patch.setattr(torch.Tensor, name, reject)
            return greedy(*values)

    monkeypatch.setattr(batch, "_greedy", guarded)
    batch.decode_and_margin(*args)


def test_text_and_token_invariance_when_answers_are_swapped(weights):
    args = _example(weights, "gated", 16)
    model, tok, prompts, media, targets, foils = args
    normal = batch.decode_and_margin(*args)
    swapped = batch.decode_and_margin(model, tok, prompts, media, foils, targets)
    for a, b in zip(normal, swapped, strict=True):
        assert a["tokens"] == b["tokens"] and a["text"] == b["text"]
        assert a["margin_nats"] == -b["margin_nats"]
        assert a["true_logp"] == b["foil_logp"] and a["foil_logp"] == b["true_logp"]


def test_eager_attention_and_short_foil(weights):
    model, tok, prompts, media, targets, _ = _example(weights, "gated")
    model.language_model.set_attn_implementation("eager")
    args = model, tok, prompts, media, targets, ["red", "blue bus"]
    got = batch.decode_and_margin(*args)
    expected = _scalar(*args)
    for row, ref in zip(got, expected, strict=True):
        assert row["tokens"] == ref["tokens"]
        assert row["margin_nats"] == pytest.approx(ref["margin_nats"], abs=2e-5)


def test_nonfinite_logits_abort(weights):
    args = _example(weights)
    model = args[0]

    def corrupt(_module, _args, output):
        output.logits[0, 0, 1] = torch.nan

    with model.language_model.register_forward_hook(corrupt), pytest.raises(FloatingPointError):
        batch.decode_and_margin(*args)


@pytest.mark.parametrize("connector", ["mlp", "gated"])
def test_cache_is_per_call_and_batch_order_is_preserved(weights, connector):
    args = _example(weights, connector, 32)
    model, tok, prompts, visual, targets, foils = args
    both = batch.decode_and_margin(*args)
    reverse = batch.decode_and_margin(model, tok, prompts[::-1], visual.flip(0), targets[::-1], foils[::-1])
    one = batch.decode_and_margin(model, tok, prompts[1:], visual[1:], targets[1:], foils[1:])
    for a, b in [(both[0], reverse[1]), (both[1], reverse[0]), (both[1], one[0])]:
        assert a["tokens"] == b["tokens"] and a["text"] == b["text"]
        assert a["margin_nats"] == pytest.approx(b["margin_nats"], abs=2e-5)


@pytest.mark.parametrize("amp", [False, True])
def test_marker_only_matches_scalar_and_never_enables_media(weights, monkeypatch, amp):
    model, tok, prompts, visual, targets, foils = _example(weights, "gated", 72)
    if amp:
        model.language_model.bfloat16()
        visual = visual.bfloat16()
    args = model, tok, prompts, None, targets, foils
    states = []
    condition = batch.condition_layers

    def observe(lm, media, time, valid):
        states.append(time.shape[1])
        assert time[:, -1].eq(1).all()
        assert valid.shape == (2, 1) and not valid.any()
        assert not media.count_nonzero()
        condition(lm, media, time, valid)

    def reject_vision(*_):
        pytest.fail("No-media replay cannot run a visual forward")

    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        expected = _scalar(*args)
        # An earlier visual call must not leak its valid slots into this control.
        batch.decode_and_margin(model, tok, prompts, visual, targets, foils, prompt_width=48)
        monkeypatch.setattr(batch, "condition_layers", observe)
        with (model.vision_encoder.register_forward_pre_hook(reject_vision),
              model.resampler.register_forward_pre_hook(reject_vision)):
            actual = batch.decode_and_margin(*args, prompt_width=48, marker_only=True)
    assert states == [48, 1, 48 + 23]
    for got, want in zip(actual, expected, strict=True):
        for field in ("tokens", "text", "at_limit"):
            assert got[field] == want[field]
        for field in ("true_logp", "foil_logp", "margin_nats"):
            assert got[field] == pytest.approx(want[field], abs=1e-3 if amp else 2e-5)
    assert model._media_state is None
    assert all(m.media_valid is None for m in model.modules() if isinstance(m, FlamingoLayer))


def test_marker_only_rejects_ambiguous_controls(weights):
    model, tok, prompts, visual, targets, foils = _example(weights, "gated")
    args = model, tok, prompts, None, targets, foils
    with pytest.raises(ValueError, match="marker count"):
        batch.decode_and_margin(*args)
    with pytest.raises(ValueError, match="marker_only"):
        batch.decode_and_margin(*args, marker_only=1)
    with pytest.raises(ValueError, match="no visual tokens"):
        batch.decode_and_margin(model, tok, prompts, visual, targets, foils, marker_only=True)
    for token in (tok.pad_token_id, model.image_token_id):
        bad = [dict(p, input_ids=p["input_ids"].clone()) for p in prompts]
        ids = bad[1]["input_ids"]
        if token == model.image_token_id:
            ids[ids != model.image_token_id] = token
        else:
            ids[ids == model.image_token_id] = token
        with pytest.raises(ValueError, match="marker count"):
            batch.decode_and_margin(model, tok, bad, None, targets, foils, marker_only=True)
    mlp = _example(weights, "mlp")[0]
    with pytest.raises(ValueError, match="gated"):
        batch.decode_and_margin(mlp, tok, prompts, None, targets, foils, marker_only=True)
