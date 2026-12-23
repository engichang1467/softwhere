"""Offline fixed-caption parity against the unchanged dynamic media path."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")
from test_textaware_efficient_loss import model  # noqa: F401  (synthetic tiny Qwen + DINO)
from test_textaware_model import IMAGE_TOKEN_ID
from textaware.efficient_loss import _row_ce
from textaware.fixed_media import validate_single_image


def _batch(n):
    ids = torch.zeros(n, 128, dtype=torch.long)
    question = torch.zeros_like(ids, dtype=torch.bool)
    labels = torch.full_like(ids, -100)
    for i in range(n):
        # Unequal prompt lengths, marker offsets and supervised token counts.
        prompt = [3, 7+i, 19] + [14] * (i % 3)
        prompt.insert(i % 3, IMAGE_TOKEN_ID)
        answer = [32+i] * (i+1) + [2]
        ids[i, :len(prompt)+len(answer)] = torch.tensor(prompt+answer)
        question[i, :len(prompt)] = ids[i, :len(prompt)].ne(IMAGE_TOKEN_ID)
        labels[i, len(prompt):len(prompt)+len(answer)] = torch.tensor(answer)
    return dict(input_ids=ids, attention_mask=ids.ne(0).long(), question_mask=question,
                labels=labels, pixel_values=torch.randn(n, 3, 518, 518, generator=torch.Generator().manual_seed(31)))


def _validate(batch):
    return validate_single_image(batch, pad_token_id=0, image_token_id=IMAGE_TOKEN_ID)


@pytest.mark.parametrize("n", [1, 2, 4, 8])
@pytest.mark.parametrize("bf16", [False, True])
def test_native_logits_sites_and_backward(model, n, bf16):
    batch = _batch(n)
    _validate(batch)
    params = tuple(p for p in model.parameters() if p.requires_grad)
    if bf16:
        model.language_model.to(torch.bfloat16)

    def run(**switch):
        inputs = dict(batch)
        if n > 1:  # Mirror the per-caption CE contract, not a pooled token mean.
            inputs["labels"] = None
            inputs["question_mask"] = batch["question_mask"] & batch["labels"].eq(-100)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
            out = model(**inputs, use_cache=False, **switch)
            ce = (out.loss if n == 1 else
                  _row_ce(out.logits, batch["labels"], batch["input_ids"].eq(IMAGE_TOKEN_ID), 72))
            loss = ce + out.spatial_kl + 0. * out.diversity_loss
        grads = torch.autograd.grad(loss, params)
        assert out.logits.shape[:2] == (n, 199)
        return (out.patch_indices, out.image_hidden_states, out.foveal_maps, out.logits,
                ce, out.spatial_kl, out.diversity_loss, *grads)

    baseline = run()
    assert model._media_state is not None
    actual = run(verified_single_image=True)
    assert model._media_state is None
    for x, y in zip(baseline, actual, strict=True):
        assert torch.isfinite(y).all() and torch.equal(x, y)
    assert all(p.grad is None for p in model.language_model.parameters())


def test_one_embedding_lookup_without_media_scalar_reads(model, monkeypatch):
    batch = _batch(2)
    _validate(batch)
    calls = []
    handle = model.get_input_embeddings().register_forward_hook(lambda *_: calls.append(1))

    def fail(*args, **kwargs):
        raise AssertionError("Scalar read or dynamic image grouping")

    # Limit the assertion to the wrapper, independently of Transformers internals.
    def decoder(inputs_embeds, **kwargs):
        return SimpleNamespace(logits=inputs_embeds, loss=None)

    with monkeypatch.context() as patch:
        patch.setattr(model.language_model, "forward", decoder)
        patch.setattr(torch.Tensor, "item", fail)
        patch.setattr(torch.Tensor, "__bool__", fail)
        patch.setattr(torch, "repeat_interleave", fail)
        out = model(**batch, verified_single_image=True, use_cache=False)
    handle.remove()
    assert calls == [1] and out.logits.shape[:2] == (2, 199)


@pytest.mark.parametrize("n", [1, 2, 4, 8])
def test_cpu_contract(n):
    batch = _batch(n)
    assert _validate(batch) is None


@pytest.mark.parametrize("case", [
    "missing", "extra", "dtype", "size", "count", "meta", "width", "negative", "two_markers",
    "no_marker", "question_marker", "answer_marker", "question_padding", "question_answer",
    "no_question", "bad_bool", "no_answer", "gap", "label", "padding", "attention", "left_pad",
])
def test_invalid_host_batch(case):
    b = _batch(2)
    ids, labels, q = b["input_ids"], b["labels"], b["question_mask"]
    if case == "missing":
        del b["labels"]
    elif case == "extra":
        b["selector_input_ids"] = ids
    elif case == "dtype":
        b["attention_mask"] = b["attention_mask"].bool()
    elif case == "size":
        b["pixel_values"] = b["pixel_values"][:, :, :-1]
    elif case == "count":
        b = _batch(3)
    elif case == "meta":
        b["pixel_values"] = torch.empty_like(b["pixel_values"], device="meta")
    elif case == "width":
        b["input_ids"] = ids[:, :-1]
    elif case == "negative":
        ids[1, 0] = -1
    elif case == "two_markers":
        ids[1, 0] = IMAGE_TOKEN_ID
    elif case == "no_marker":
        ids[1, 1] = 8
    elif case == "question_marker":
        q[1, 1] = True
    elif case == "answer_marker":
        ids[1, 6] = labels[1, 6] = IMAGE_TOKEN_ID
    elif case == "question_padding":
        q[1, -1] = True
    elif case == "question_answer":
        q[1, 5] = True
    elif case == "no_question":
        q[1].zero_()
    elif case == "bad_bool":
        q.view(torch.uint8)[1, 0] = 2
    elif case == "no_answer":
        labels[1].fill_(-100)
    elif case == "gap":
        labels[1, 6] = -100
    elif case == "label":
        labels[1, 5] = 11
    elif case == "padding":
        ids[1, -1] = 3
    elif case == "attention":
        b["attention_mask"][1, 5] = 2
    else:
        b["attention_mask"][1, 0] = 0
    with pytest.raises(ValueError):
        _validate(b)


@pytest.mark.parametrize("pad,marker", [(None, 199), (False, 199), (0, 0), (0, -1), (0, None), (0, 2**63)])
def test_bad_ids(pad, marker):
    with pytest.raises(ValueError):
        validate_single_image(_batch(1), pad_token_id=pad, image_token_id=marker)


@pytest.mark.parametrize("training", [True, False])
def test_opt_in_is_narrow(model, monkeypatch, training):
    model.train(training)
    args = dict(_batch(1), use_cache=False, verified_single_image=True)
    for overrides in (
        dict(cache=object()), dict(use_cache=True), dict(use_cache=None), dict(past_key_values=object()),
        dict(logits_to_keep=1),
        dict(visual_tokens=torch.zeros(1)), dict(position_ids=args["input_ids"]),
        dict(inputs_embeds=torch.zeros(1)), dict(verified_single_image=1),
        dict(question_mask=None), dict(labels=args["labels"].float()),
        dict(input_ids=args["input_ids"][:, :-1]), dict(pixel_values=torch.empty(2, 3, 518, 518)),
        dict(attention_mask=torch.ones(1, 128, device="meta", dtype=torch.long)), _batch(3),
    ):
        with pytest.raises(ValueError):
            model(**dict(args, **overrides))
    for owner, field, value in (
        (model.config, "selection_mode", "image_only"), (model.config, "connector_type", "gated"),
        (model.resampler, "num_media_tokens", 64), (model.resampler, "distance", 1),
        (model.config, "llm_revision", "other"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(owner, field, value)
            with pytest.raises(ValueError, match="K72"):
                model(**args)


@pytest.mark.parametrize("n", [1, 2, 4, 8])
@torch.no_grad()
def test_full_sequence_eval(model, n):
    from textaware.step_predictions import prediction_summary

    model.eval()
    batch = _batch(n)
    _validate(batch)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        native = model(**batch, use_cache=False)
        fixed = model(**batch, use_cache=False, verified_single_image=True)
    assert fixed.logits.shape[:2] == (n, 199)
    assert fixed.cache is None and model._media_state is None
    for name in ("logits", "loss", "patch_indices", "image_hidden_states", "spatial_kl"):
        assert torch.equal(getattr(native, name), getattr(fixed, name))

    # The post-update diagnostic holds labels outside the forward call.
    native_summary = prediction_summary(model, batch, image_token_id=IMAGE_TOKEN_ID)
    fixed_summary = prediction_summary(model, batch, image_token_id=IMAGE_TOKEN_ID, fixed_media=True)
    assert fixed_summary.keys() == native_summary.keys() == {"sites", "mask", "targets", "greedy", "logp"}
    assert all(torch.equal(value, fixed_summary[k]) for k, value in native_summary.items())
    assert not model.training and model._media_state is None


def test_no_generation_with_fixed_media(model):
    model.eval()
    batch = _batch(1)
    _validate(batch)
    del batch["labels"]
    with pytest.raises(ValueError, match="generation"):
        model.generate(**batch, verified_single_image=True, use_cache=False, max_new_tokens=1)
    with pytest.raises(ValueError, match="generation"):
        model.prepare_inputs_for_generation(**batch, verified_single_image=True, use_cache=False)


def test_default_still_checks_image_counts(model):
    inputs = _batch(1)
    inputs["input_ids"][0, 1] = IMAGE_TOKEN_ID
    with pytest.raises(ValueError, match="image.*marker"):
        model(**inputs, use_cache=False)
    with pytest.raises(ValueError, match="image.*marker"):
        model(**inputs, use_cache=False, verified_single_image=False)
