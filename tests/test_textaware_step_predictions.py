"""Offline synthetic caption checks. No saved samples, downloads or real weights."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from test_textaware_efficient_loss import model  # noqa: F401
from textaware.step_predictions import compare_predictions, prediction_summary


def _batch(n=2, marker=31):
    ids = torch.zeros(n, 128, dtype=torch.long)
    q = torch.zeros_like(ids, dtype=torch.bool)
    labels = torch.full_like(ids, -100)
    for i, (start, length) in enumerate(zip((2, 6, 10, 25, 26, 57, 58, 126), (1, 3, 2, 7, 1, 3, 9, 2))):
        if i >= n:
            break
        ids[i, :start] = 4
        ids[i, (start - 1 if i % 2 else 0)] = marker
        q[i, (0 if i % 2 else 1)] = True
        ids[i, start:start + length] = torch.arange(length) + 8
        labels[i, start:start + length] = ids[i, start:start + length]
    return dict(input_ids=ids, attention_mask=ids.ne(0).long(), question_mask=q, labels=labels,
                pixel_values=torch.zeros(1, 3, 1, 1).expand(n, 3, 518, 518))


class _Toy(nn.Module):
    image_token_id = 31
    num_media_tokens = 72
    config = SimpleNamespace(connector_type="mlp", selection_mode="question_aware")

    def __init__(self):
        super().__init__()
        self.calls = []
        pos, vocab = torch.arange(199)[:, None], torch.arange(32)
        self.scores = -(pos % 27 - vocab).abs().bfloat16()
        self.scores[72] = 0  # Tie at first answer. Greedy must take index zero.
        self.scores[0] = torch.nan  # No supervised prediction can use this position.
        pick = torch.arange(72)
        self.sites = 74 * (pick // 19) + 2 * (pick % 19)

    def get_input_embeddings(self):
        return SimpleNamespace(num_embeddings=32)

    def forward(self, input_ids, attention_mask, question_mask, pixel_values, use_cache,
                *, verified_single_image=None):
        assert not use_cache and not torch.is_grad_enabled()
        self.calls.append(verified_single_image)
        return SimpleNamespace(logits=self.scores.expand(len(input_ids), -1, -1),
                               patch_indices=self.sites.expand(len(input_ids), -1))


def _run(net, batch, fixed=False):
    with torch.inference_mode():
        return prediction_summary(net, batch, image_token_id=net.image_token_id, fixed_media=fixed)


@pytest.mark.parametrize("n", [1, 2, 4, 8])
def test_single_forward_teacher_forcing_and_fixed_flag(n):
    model, batch = _Toy().eval(), _batch(n)
    ref = _run(model, batch)
    alt = _run(model, batch, True)
    assert model.calls == [None, True]
    assert set(ref) == {"sites", "mask", "targets", "greedy", "logp"}
    assert ref["sites"].shape == (n, 72)
    assert ref["logp"].dtype == torch.float32 and ref["mask"].dtype == torch.bool
    assert ref["greedy"][0, 72] == 0
    torch.testing.assert_close(ref, alt, atol=0, rtol=0)
    for i in range(n):
        # Independent scalar insertion followed by a one-position left shift.
        marker = batch["input_ids"][i].tolist().index(model.image_token_id)
        labels = batch["labels"][i].tolist()
        labels[marker:marker + 1] = [-100] * 72
        expected = torch.tensor(labels[1:] + [-100])
        mask = expected != -100
        assert torch.equal(ref["targets"][i], expected)
        assert torch.equal(ref["mask"][i], mask)
        logits = model.scores[mask].float()
        assert torch.equal(ref["greedy"][i, mask], logits.argmax(-1))
        logp = logits.log_softmax(-1).gather(1, expected[mask, None]).flatten()
        torch.testing.assert_close(ref["logp"][i, mask], logp, atol=0, rtol=0)
        assert ref["logp"][i, ~mask].eq(0).all() and ref["greedy"][i, ~mask].eq(-100).all()


def test_counts_after_concatenating_different_windows():
    model, batch = _Toy().eval(), _batch(8)
    ref = _run(model, batch)
    windows = [_run(model, {k: v[i:i + 2] for k, v in batch.items()}, True) for i in range(0, 8, 2)]
    cand = {k: torch.cat([w[k] for w in windows]) for k in ref}
    same = compare_predictions(ref, cand)
    assert same["tokens"] == 28 and same["first_changes"] == same["logp_changes"] == 0
    cand["sites"][2, :2] = cand["sites"][2, :2].flip(0)
    cand["greedy"][1, 76:78] += 1  # first and second predictions in the same row
    cand["greedy"][7, 197] += 1  # final supervised token, never the last output
    cand["logp"][3, 95] -= 0.25
    got = compare_predictions(ref, cand)
    assert json.loads(json.dumps(got, allow_nan=False)) == dict(
        rows=8, site_slots=576, site_changes=2, site_rows_changed=1, tokens=28,
        greedy_changes=3, greedy_rows_changed=2, first_changes=1, logp_changes=1, max_abs_logp=0.25)


@pytest.mark.parametrize("issue", ["empty", "question", "overlap", "marker", "target", "suffix",
                                   "negative", "vocab", "padding", "inconsistent_pad", "pixels", "width"])
def test_bad_inputs_never_forward(issue):
    model, batch = _Toy().eval(), _batch()
    if issue == "empty":
        batch["labels"][0] = -100
    elif issue == "question":
        batch["question_mask"][0] = False
    elif issue == "overlap":
        batch["question_mask"][0, 2] = True
    elif issue == "marker":
        batch["input_ids"][1, 1] = 31
    elif issue == "target":
        batch["labels"][0, 2] = 12
    elif issue == "suffix":
        batch["labels"][1, 7] = -100
    elif issue in ("negative", "vocab"):
        batch["input_ids"][0, 2] = batch["labels"][0, 2] = -2 if issue == "negative" else 32
    elif issue == "padding":
        batch["attention_mask"][0, 2] = 0
    elif issue == "inconsistent_pad":
        batch["input_ids"][0, -1] = 4
    elif issue == "pixels":
        batch["pixel_values"] = torch.full_like(batch["pixel_values"], float("nan"))
    elif issue == "width":
        batch["input_ids"] = batch["input_ids"][:, :127]
    with pytest.raises(ValueError):
        _run(model, batch, True)
    assert not model.calls


def test_reject_bad_model_and_nonfinite_output():
    net, batch = _Toy(), _batch()
    with pytest.raises(ValueError, match="eval"):
        _run(net, batch)
    net.eval()
    with pytest.raises(ValueError, match="marker"):
        prediction_summary(net, batch, image_token_id=15)
    with pytest.raises(ValueError, match="boolean"):
        _run(net, batch, 1)
    net.scores[72, 7] = torch.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        _run(net, batch)
    net.scores[72, 7] = 1
    net.sites[2] = 1
    with pytest.raises(ValueError, match="D2"):
        _run(net, batch)


def test_misaligned_or_corrupt_summary():
    ref = _run(_Toy().eval(), _batch())
    with pytest.raises(ValueError, match="Empty"):
        compare_predictions(ref, {k: v[:0] for k, v in ref.items()})
    shifted = {k: v if k == "sites" else v.roll(1, 1) for k, v in ref.items()}
    with pytest.raises(ValueError, match="masks differ"):
        compare_predictions(ref, shifted)
    for field, pos, value in (("targets", 72, 9), ("mask", 72, False), ("logp", 72, float("inf")),
                              ("greedy", 72, -1), ("greedy", 0, 3), ("logp", 0, -1.0), ("sites", 1, 0)):
        cand = {k: v.clone() for k, v in ref.items()}
        cand[field][0, pos] = value
        with pytest.raises(ValueError):
            compare_predictions(ref, cand)


@torch.inference_mode()
def test_tiny_qwen_native_labels_logp_and_causal_prefix(model):
    model.eval()
    batch = _batch(4, model.image_token_id)
    batch["pixel_values"] = torch.randn(4, 3, 518, 518, generator=torch.Generator().manual_seed(18))
    labels = []
    handle = model.language_model.register_forward_pre_hook(
        lambda module, args, kwargs: labels.append(kwargs["labels"]), with_kwargs=True
    )
    try:
        native = model(**batch, use_cache=False)
        summary = _run(model, batch)
    finally:
        handle.remove()
    assert len(labels) == 2 and labels[1] is None
    shifted = torch.nn.functional.pad(labels[0], (0, 1), value=-100)[:, 1:]
    mask = shifted != -100
    assert torch.equal(mask, summary["mask"])
    assert torch.equal(shifted, summary["targets"])
    assert torch.equal(native.patch_indices, summary["sites"])
    expected_logits = native.logits[mask].float()
    assert torch.equal(summary["greedy"][mask], expected_logits.argmax(-1))
    expected_logp = expected_logits.log_softmax(-1).gather(1, shifted[mask, None]).flatten()
    torch.testing.assert_close(summary["logp"][mask], expected_logp)
    torch.testing.assert_close(-summary["logp"][mask].mean(), native.loss)

    from textaware.fixed_media import validate_single_image
    validate_single_image(batch, pad_token_id=0, image_token_id=model.image_token_id)
    fixed = _run(model, batch, True)
    torch.testing.assert_close(fixed, summary, atol=0, rtol=0)

    # Replacing all teacher-forced answers cannot change the visual choices
    # or the greedy prediction made before seeing the first answer token.
    answer = batch["labels"] != -100
    batch["input_ids"][answer] += 2
    batch["labels"][answer] += 2
    other = _run(model, batch)
    first = mask.long().argmax(1, keepdim=True)
    assert torch.equal(summary["sites"], other["sites"])
    assert torch.equal(summary["greedy"].gather(1, first), other["greedy"].gather(1, first))
