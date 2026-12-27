"""Synthetic CPU checks for the #74 deferred likelihood readback.

The unchanged scalar measure is the oracle. Only the scripted cases replace
generation. They still run the actual singleton teacher-forced model forwards.
"""

from collections import Counter
from copy import deepcopy
import json
import math
from types import SimpleNamespace

import pytest
import torch
from tokenizers.decoders import Fuse

from test_ablation_features import weights  # noqa: F401
from test_refcoco_reuse import _setup
from textaware import refcoco_donor_sites as ds
from textaware.flamingo import FlamingoLayer
from deferred import deferred_measure


# Declare the contract independently of the candidate's condition loop.
PAIRS = (
    ("matched", "own"), ("swapped", "other"),
    ("wrong_image", "wrong"), ("wrong_swapped", "wrong_other"),
    ("blank", "blank"), ("blank_swapped", "blank_other"),
)
CELLS = PAIRS + tuple((k + "_raster", v + "_raster") for k, v in PAIRS) + (("sham", "sham"),)
REUSED = ("matched", "swapped", "wrong_image")
EXTRA = [32, 4, 46, 31]


def _ids(tok, answer):
    return tok(answer, add_special_tokens=False)["input_ids"]


def _make(weights, mode):
    with torch.autocast("cpu", enabled=False):
        model, proc, case = _setup(weights, True, 72, mode)
    tok = proc.tokenizer
    # The tiny word tokenizer otherwise maps some letterboxed coordinates
    # to the same UNK. Exercise a real multi-token sum and exact box parsing.
    tok.add_tokens(list("[],0123456789"))
    tok.add_special_tokens({"eos_token": "<stop>"})
    tok.backend_tokenizer.decoder = Fuse()
    model.generation_config.eos_token_id = tok.eos_token_id
    assert len(tok) <= model.get_input_embeddings().weight.shape[0]
    entries = ds.prepare_donor_batch(model, proc, [case])
    e = entries[0]
    answers = [e["target"], e["foil"], e["frame"].encode(EXTRA)]
    assert len(set(answers)) == 3
    for answer in answers:
        ids = _ids(tok, answer)
        assert len(ids) == 17 and not set(ids).intersection(tok.all_special_ids)
        assert tok.decode(ids, skip_special_tokens=True) == answer
    return model, proc, entries


def _wire(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _identical(got, expected):
    assert tuple(got) == tuple(k for k, _ in CELLS)
    assert _wire(got) == _wire(expected)
    for key, row in got.items():
        pred = row["prediction"]
        assert pred == expected[key]["prediction"]
        assert type(pred["tokens"]) is list and all(type(t) is int for t in pred["tokens"])
        assert pred["eos"] is None or type(pred["eos"]) is list
        for field in ("true", "foil", "same_foil"):
            value = row[field]
            if value is None:
                assert field == "same_foil" and expected[key][field] is None
            else:
                assert type(value) is float and math.isfinite(value) and value <= 0
                assert value.hex() == expected[key][field].hex()


def _clean(model):
    assert model._media_state is None
    layers = [m for m in model.language_model.modules() if isinstance(m, FlamingoLayer)]
    assert layers
    for layer in layers:
        assert layer.media is layer.media_valid is layer.text_time is layer.media_bias is None


@pytest.mark.parametrize("mode,side,amp", [
    ("image_only", 0, False), ("question_aware", 1, True),
])
@torch.inference_mode()
def test_real_tiny_scalar_json_parity(weights, mode, side, amp):
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        model, proc, entries = _make(weights, mode)
        entry = entries[side]
        kwargs = {"category_box": EXTRA if side else None}
        expected = ds.measure(model, proc, entry, **kwargs)
        got = deferred_measure(model, proc, entry, **kwargs)
        _identical(got, expected)
        _clean(model)


class _CountTokens:
    def __init__(self, tok):
        self.tok = tok
        self.calls = []

    def __getattr__(self, key):
        return getattr(self.tok, key)

    def __call__(self, answer, **kwargs):
        self.calls.append(answer)
        return self.tok(answer, **kwargs)


def _script(monkeypatch, model, proc, entry):
    """Force valid, missed, invalid, EOS-at-cap and no-EOS generations."""
    tok, media = proc.tokenizer, entry["media"]
    eos = tok.eos_token_id
    target, foil = _ids(tok, entry["target"]), _ids(tok, entry["foil"])
    other = tok.convert_tokens_to_ids("red")
    assert media["sham"] is not media["own"] and torch.equal(media["sham"], media["own"])
    suffix = {}
    for _, src in CELLS:
        if src in ("own", "other", "sham"):
            ids = target + [eos]
        elif src in ("wrong", "wrong_other"):
            ids = foil + [eos]
        elif src in ("blank", "blank_other"):
            ids = [eos]
        elif src in ("own_raster", "other_raster"):
            ids = [other] * 23 + [eos]
        elif src.startswith("wrong"):
            ids = [other] * 24
        else:
            ids = [other, eos]
        suffix[id(media[src])] = ids
    generated = []

    def generate(**kw):
        assert kw["use_cache"] is False and kw["do_sample"] is False
        assert kw["max_new_tokens"] == 24
        assert all(torch.equal(kw[k], v) for k, v in entry["item"].items())
        src = id(kw["visual_tokens"])
        generated.append(src)
        prompt = kw["input_ids"]
        return torch.cat((prompt, prompt.new_tensor([suffix[src]])), dim=1)

    monkeypatch.setattr(model, "generate", generate)
    return generated


def _run_traced(model, proc, entry, generated, *, category_box=None, previous=None, anchor=False):
    """Account for every generation and likelihood, including the independent sham."""
    answers = [entry["target"], entry["foil"]]
    if category_box is not None:
        answers.append(entry["frame"].encode(category_box))
    distinct = tuple(dict.fromkeys(answers))
    tok = _CountTokens(proc.tokenizer)
    prompt = entry["item"]["input_ids"]
    calls = []
    generated.clear()

    def observe(_module, _args, kw):
        ids = kw["input_ids"]
        assert kw["use_cache"] is False and torch.equal(kw["attention_mask"], torch.ones_like(ids))
        assert torch.equal(ids[:, :prompt.size(1)], prompt)
        calls.append((id(kw["visual_tokens"]), tuple(ids[0, prompt.size(1):].tolist())))

    with model.register_forward_pre_hook(observe, with_kwargs=True):
        got = deferred_measure(model, SimpleNamespace(tokenizer=tok), entry,
                               category_box=category_box, previous=previous, anchor=anchor)
    assert Counter(tok.calls) == Counter(distinct)
    assert generated == [id(entry["media"][src]) for key, src in CELLS
                         if anchor or not previous or key not in previous]
    assert calls == [(id(entry["media"][src]), tuple(_ids(proc.tokenizer, a)))
                     for _, src in CELLS for a in distinct]
    _clean(model)
    return got


@pytest.mark.parametrize("category", ["absent", "paired", "distinct"])
@torch.inference_mode()
def test_stops_boxes_and_category_dedup(weights, monkeypatch, category):
    model, proc, entries = _make(weights, "image_only")
    entry = entries[0]
    assert entry["same"]
    generated = _script(monkeypatch, model, proc, entry)
    extra = {"absent": None, "paired": entries[1]["ref"]["box"], "distinct": EXTRA}[category]
    expected = ds.measure(model, proc, entry, category_box=extra)
    got = _run_traced(model, proc, entry, generated, category_box=extra)
    _identical(got, expected)
    own = got["matched"]["prediction"]
    assert own["correct"] and own["iou"] > .97 and own["box"] == entry["frame"].decode(entry["target"])
    assert own["tokens"] == _ids(proc.tokenizer, entry["target"]) + [proc.tokenizer.eos_token_id]
    assert own["eos"] == [18, proc.tokenizer.eos_token_id] and not own["at_limit"]
    wrong = got["wrong_image"]["prediction"]
    assert not wrong["invalid"] and not wrong["correct"] and wrong["iou"] == 0
    blank = got["blank"]["prediction"]
    assert blank["invalid"] and blank["box"] is None and not blank["correct"]
    stopped, capped = (got[k]["prediction"] for k in ("matched_raster", "wrong_image_raster"))
    assert stopped["at_limit"] and stopped["eos"] == [24, proc.tokenizer.eos_token_id]
    assert capped["at_limit"] and capped["eos"] is None
    assert got["matched"] == got["sham"] == got["swapped"]
    if category == "paired":
        assert all(row["same_foil"] == row["foil"] for row in got.values())


@pytest.mark.parametrize("anchor", [False, True])
@torch.inference_mode()
def test_previous_d_only_skips_generation(weights, monkeypatch, anchor):
    model, proc, entries = _make(weights, "question_aware")
    entry = entries[1]
    generated = _script(monkeypatch, model, proc, entry)
    baseline = ds.measure(model, proc, entry, category_box=EXTRA)
    previous = json.loads(_wire({key: baseline[key]["prediction"] for key in REUSED}))
    before = deepcopy(previous)
    got = _run_traced(model, proc, entry, generated, previous=previous, anchor=anchor, category_box=EXTRA)
    assert previous == before and len(generated) == (13 if anchor else 10)
    _identical(got, baseline)
    if anchor:
        # Same through-stop tokens, different recorded box overlap.
        previous["wrong_image"]["iou"] = .25
        with pytest.raises(ValueError):
            deferred_measure(model, proc, entry, previous=previous, anchor=True)
        _clean(model)
    else:
        del previous["wrong_image"]
        with pytest.raises(ValueError):
            deferred_measure(model, proc, entry, previous=previous)
        _clean(model)


@pytest.mark.parametrize("fault", ["sham", "same_raster", "prefix", "marker", "short"])
@torch.inference_mode()
def test_rejects_control_and_generation_drift(weights, monkeypatch, fault):
    model, proc, entries = _make(weights, "image_only")
    entry = entries[0]
    _script(monkeypatch, model, proc, entry)
    generate = model.generate
    eos = proc.tokenizer.eos_token_id
    red = proc.tokenizer.convert_tokens_to_ids("red")

    def corrupt(**kw):
        out = generate(**kw)
        width = kw["input_ids"].size(1)
        if fault == "prefix":
            out[0, 0] = (out[0, 0] + 1) % model.get_input_embeddings().weight.size(0)
        elif fault == "marker":
            out[0, width] = model.image_token_id
        elif fault == "short":
            return out[:, :width+1]
        elif (fault == "sham" and kw["visual_tokens"] is entry["media"]["sham"]) or (
                fault == "same_raster" and kw["visual_tokens"] is entry["media"]["blank_other_raster"]):
            return torch.cat((out[:, :width], out.new_tensor([[red, red, eos]])), dim=1)
        return out

    monkeypatch.setattr(model, "generate", corrupt)
    with pytest.raises(ValueError):
        deferred_measure(model, proc, entry)
    _clean(model)


@pytest.mark.parametrize("fault", ["nonfinite", "sham_score", "last_foil", "interrupted"])
@torch.inference_mode()
def test_likelihood_failures_and_conditioning_cleanup(weights, monkeypatch, fault):
    model, proc, entries = _make(weights, "image_only")
    entry = entries[0]
    _script(monkeypatch, model, proc, entry)
    calls = 0

    def corrupt(_module, _args, output):
        nonlocal calls
        calls += 1
        if (fault == "nonfinite" and calls == 1) or (fault == "last_foil" and calls == 39):
            output.logits.fill_(float("nan"))
        if fault == "sham_score" and calls == 37:
            output.logits.zero_()

    def interrupt(_module, _args):
        raise RuntimeError("synthetic interruption")

    if fault == "interrupted":
        hook = model.language_model.register_forward_pre_hook(interrupt)
        error = RuntimeError
    else:
        hook = model.register_forward_hook(corrupt)
        error = ValueError
    with hook, pytest.raises(error):
        deferred_measure(model, proc, entry, category_box=EXTRA)
    _clean(model)


@pytest.mark.parametrize("fault", ["empty", "padding", "bad_id", "special", "float", "batch"])
@torch.inference_mode()
def test_rejects_bad_host_reference_tokens(weights, monkeypatch, fault):
    model, proc, entries = _make(weights, "question_aware")
    entry = entries[0]
    _script(monkeypatch, model, proc, entry)

    class BadTokens(_CountTokens):
        def __call__(self, answer, **kwargs):
            batch = super().__call__(answer, **kwargs)
            ids = batch["input_ids"]
            if fault == "empty":
                ids = ids[:, :0]
            if fault == "padding":
                batch["attention_mask"][0, -1] = 0
            if fault == "bad_id":
                ids[0, 0] = model.get_input_embeddings().weight.size(0)
            if fault == "special":
                ids[0, 0] = model.image_token_id
            if fault == "float":
                ids = ids.float()
            if fault == "batch":
                ids = ids.repeat(2, 1)
            batch["input_ids"] = ids
            return batch

    with pytest.raises(ValueError):
        deferred_measure(model, SimpleNamespace(tokenizer=BadTokens(proc.tokenizer)), entry)
    _clean(model)


@torch.inference_mode()
def test_refuses_training_mode(weights):
    model, proc, entries = _make(weights, "image_only")
    model.language_model.train()
    with pytest.raises(ValueError):
        deferred_measure(model, proc, entries[0])
