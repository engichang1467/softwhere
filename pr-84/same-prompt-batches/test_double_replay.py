"""Offline CPU integration for the unpadded condition-batching shadow.

Use the frozen scalar evaluator as the oracle. Only generation is scripted.
All box parsing and teacher-forced likelihood calls use the tiny real model.
"""

from copy import deepcopy
import json
import math

import pytest
import torch

from test_ablation_features import weights  # noqa: F401
from test_deferred import _make
from textaware import refcoco_donor_sites as ds
from unpadded_batch import compare


# Independent ordered mapping from condition to the recipient's media.
_NATIVE = (
    ("matched", "own"), ("swapped", "other"),
    ("wrong_image", "wrong"), ("wrong_swapped", "wrong_other"),
    ("blank", "blank"), ("blank_swapped", "blank_other"),
)
_CELLS = _NATIVE + tuple((k + "_raster", v + "_raster") for k, v in _NATIVE) + (("sham", "sham"),)
_NAMES = tuple(k for k, _ in _CELLS)
_PRIOR = ("matched", "swapped", "wrong_image")
_EXTRA = [32, 4, 46, 31]


def _wire(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _check(result, scalar, candidate):
    for key, expected in (("scalar", scalar), ("candidate", candidate)):
        rows = result[key]
        assert tuple(rows) == _NAMES and len(rows) == 13
        assert _wire(rows) == _wire(expected)
        assert rows == expected  # includes the list representation of EOS
    changed = [k for k in _NAMES if _wire(scalar[k]) != _wire(candidate[k])]
    assert result["mismatches"] == changed
    assert result["exact"] is (not changed and not result["failed_controls"])


def _ids(tok, text):
    return tok(text, add_special_tokens=False)["input_ids"]


def _scripts(tok, entry):
    """Different lengths in one generation call, including both kinds of token 24."""
    eos = tok.eos_token_id
    red = tok.convert_tokens_to_ids("red")
    blue = tok.convert_tokens_to_ids("blue")
    target = _ids(tok, entry["target"]) + [eos]
    foil = _ids(tok, entry["foil"]) + [eos]
    assert target != foil and len(target) == len(foil) == 18
    return {
        "matched": target, "swapped": target,
        "wrong_image": foil, "wrong_swapped": foil,
        "blank": [eos], "blank_swapped": [eos],
        "matched_raster": [red] * 23 + [eos],
        "swapped_raster": [red] * 23 + [eos],
        "wrong_image_raster": [blue] * 24,
        "wrong_swapped_raster": [blue] * 24,
        "blank_raster": [red, eos], "blank_swapped_raster": [red, eos],
        "sham": target,
    }


def _pack(kw, entry, tok, suffixes):
    """Only generated suffixes can contain right fill after an early stop."""
    prompt = entry["item"]
    assert kw["use_cache"] is False and kw.get("cache") is None
    assert kw.get("past_key_values") is None and kw.get("pixel_values") is None
    assert kw["do_sample"] is False and kw["max_new_tokens"] == 24
    batch = len(suffixes)
    for name, single in prompt.items():
        assert torch.equal(kw[name], single.expand(batch, -1))
    assert kw["attention_mask"].eq(1).all()
    assert kw["input_ids"].shape == (batch, prompt["input_ids"].size(1))
    longest = max(map(len, suffixes))
    pad = kw.get("pad_token_id", tok.pad_token_id)
    tokens = [seq + [pad] * (longest - len(seq)) for seq in suffixes]
    ids = kw["input_ids"]
    return torch.cat((ids, ids.new_tensor(tokens)), dim=1)


def _oracle(monkeypatch, model, proc, entry, script, category=None):
    """Replay scripted suffixes separately through the unchanged scalar path."""
    todo = iter(_CELLS)

    def generate(**kw):
        name, src = next(todo)
        assert kw["visual_tokens"] is entry["media"][src]
        return _pack(kw, entry, proc.tokenizer, [script[name]])

    with monkeypatch.context() as patch:
        patch.setattr(model, "generate", generate)
        expected = ds.measure(model, proc, entry, category_box=category)
    assert next(todo, None) is None
    return expected


def _exercise(monkeypatch, model, proc, entry, sizes, original, variant, *,
              previous=None, anchor=False, category_box=None, corrupt=None):
    """Check actual generation call order and both passes' singleton scores."""
    media, tok = entry["media"], proc.tokenizer
    assert media["own"] is not media["sham"] and torch.equal(media["own"], media["sham"])
    fresh = [(k, src) for k, src in _CELLS if anchor or not previous or k not in _PRIOR]
    assert sum(sizes) == len(fresh) and sizes[-1] == 1 and fresh[-1] == ("sham", "sham")
    calls = [(False, [(k, src)]) for k, src in fresh]
    offset = 0
    for size in sizes:
        calls.append((True, fresh[offset:offset+size]))
        offset += size

    def generate(**kw):
        candidate, group = calls.pop(0)
        v = kw["visual_tokens"]
        if len(group) == 1:
            assert v is media[group[0][1]]
        else:
            pad = model.generation_config.pad_token_id
            assert candidate and kw["pad_token_id"] == (tok.pad_token_id if pad is None else pad)
            assert torch.equal(v, torch.cat([media[src] for _, src in group]))
        output = _pack(kw, entry, tok, [(variant if candidate else original)[k] for k, _ in group])
        if candidate and corrupt is not None and len(group) > 1:
            return corrupt(output, kw["input_ids"].shape[1])
        return output

    # The generation stub makes no forwards. Every forward observed here
    # must be a fresh unpadded scalar score, even on the three reused D cells.
    prompt = entry["item"]["input_ids"]
    answers = [entry["target"], entry["foil"]]
    if category_box is not None:
        answers.append(entry["frame"].encode(category_box))
    wanted = [(src, _ids(tok, a)) for _, src in _CELLS for a in dict.fromkeys(answers)] * 2

    def observe(_module, _args, kw):
        src, answer = wanted.pop(0)
        ids = kw["input_ids"]
        assert ids.ndim == 2 and ids.shape[0] == 1
        assert torch.equal(ids[:, :prompt.size(1)], prompt)
        assert ids[:, prompt.size(1):].tolist() == [answer]
        assert torch.equal(kw["attention_mask"], torch.ones_like(ids))
        assert kw["use_cache"] is False and kw.get("cache") is None
        assert kw.get("past_key_values") is None
        assert kw["visual_tokens"] is media[src]

    before = deepcopy(previous)
    with monkeypatch.context() as patch, model.register_forward_pre_hook(observe, with_kwargs=True):
        patch.setattr(model, "generate", generate)
        result = compare(model, proc, entry, sizes[0], previous=previous,
                         anchor=anchor, category_box=category_box)
    assert previous == before and not calls and not wanted
    assert result["group_sizes"] == sizes
    assert model._media_state is None
    return result


@pytest.mark.parametrize("sizes", [[1]*13, [2]*6+[1], [4, 4, 4, 1], [8, 4, 1]])
@torch.inference_mode()
def test_widths_tail_order_and_full_disagreements(weights, monkeypatch, sizes):
    model, proc, entries = _make(weights, "image_only")
    entry, tok = entries[0], proc.tokenizer
    assert entry["same"]
    # Force a second legal stop and nondefault output padding.
    model.generation_config.eos_token_id = [tok.eos_token_id, tok.pad_token_id]
    model.generation_config.pad_token_id = tok.convert_tokens_to_ids("car")
    script = _scripts(tok, entry)
    script["blank"] = script["blank_swapped"] = [tok.pad_token_id]
    changed = deepcopy(script)
    if sizes[0] > 1:
        # Box and correctness change on one pair, tokens alone on another.
        changed["wrong_image"] = changed["wrong_swapped"] = script["matched"]
        changed["blank_raster"] = changed["blank_swapped_raster"] = [
            tok.convert_tokens_to_ids("blue"), tok.eos_token_id]
    duplicate = entries[1]["ref"]["box"]
    scalar = _oracle(monkeypatch, model, proc, entry, script, duplicate)
    candidate = _oracle(monkeypatch, model, proc, entry, changed, duplicate)
    result = _exercise(monkeypatch, model, proc, entry, sizes, script, changed, category_box=duplicate)
    _check(result, scalar, candidate)
    assert result["failed_controls"] == []
    assert result["mismatches"] == ([] if sizes[0] == 1 else [
        "wrong_image", "wrong_swapped", "blank_raster", "blank_swapped_raster"])
    rows = result["candidate"]
    assert all(row["same_foil"] == row["foil"] for row in rows.values())
    assert rows["blank"]["prediction"]["eos"] == [1, tok.pad_token_id]
    assert rows["matched"]["prediction"]["tokens"] == script["matched"]
    assert rows["matched"]["prediction"]["correct"]
    assert rows["matched_raster"]["prediction"]["eos"] == [24, tok.eos_token_id]
    assert rows["matched_raster"]["prediction"]["at_limit"]
    assert rows["wrong_image_raster"]["prediction"]["at_limit"]
    assert rows["wrong_image_raster"]["prediction"]["eos"] is None


@pytest.mark.parametrize("anchor", [False, True])
@torch.inference_mode()
def test_d_history_and_independent_anchor(weights, monkeypatch, anchor):
    model, proc, entries = _make(weights, "question_aware")
    entry = entries[1]
    script = _scripts(proc.tokenizer, entry)
    scalar = _oracle(monkeypatch, model, proc, entry, script, _EXTRA)
    previous = json.loads(_wire({k: scalar[k]["prediction"] for k in _PRIOR}))
    variant, expected = deepcopy(script), deepcopy(scalar)
    if anchor:
        # Preserve this drift in the candidate. Reusing the saved value here
        # would make the anchor check tautological.
        variant["wrong_image"] = script["matched"]
        expected["wrong_image"]["prediction"] = deepcopy(scalar["matched"]["prediction"])
    sizes = [8, 4, 1] if anchor else [8, 1, 1]
    result = _exercise(monkeypatch, model, proc, entry, sizes, script, variant,
                       previous=previous, anchor=anchor, category_box=_EXTRA)
    _check(result, scalar, expected)
    flags = ["same_wrong_image"] if anchor and entry["same"] else []
    assert result["failed_controls"] == flags + (["anchor_wrong_image"] if anchor else [])
    assert all(r["same_foil"] is not None for r in result["candidate"].values())
    if anchor:
        previous["wrong_image"]["iou"] = .25
        with pytest.raises(ValueError):
            _exercise(monkeypatch, model, proc, entry, sizes, script, script,
                      previous=previous, anchor=True, category_box=_EXTRA)


@torch.inference_mode()
def test_independent_sham_and_image_only_flags(weights, monkeypatch):
    model, proc, entries = _make(weights, "image_only")
    entry = entries[0]
    script = _scripts(proc.tokenizer, entry)
    scalar = _oracle(monkeypatch, model, proc, entry, script)
    variant, expected = deepcopy(script), deepcopy(scalar)
    variant["matched"] = script["wrong_image"]
    expected["matched"]["prediction"] = deepcopy(scalar["wrong_image"]["prediction"])
    result = _exercise(monkeypatch, model, proc, entry, [4, 4, 4, 1], script, variant)
    _check(result, scalar, expected)
    assert result["failed_controls"] == ["sham", "same_matched"]
    assert result["mismatches"] == ["matched"]
    assert all(v["same_foil"] is None for v in result["candidate"].values())


@torch.inference_mode()
def test_one_ulp_score_only_drift_is_reported(weights, monkeypatch):
    model, proc, entries = _make(weights, "image_only")
    entry = entries[0]
    script = _scripts(proc.tokenizer, entry)
    scalar = _oracle(monkeypatch, model, proc, entry, script, _EXTRA)
    expected = deepcopy(scalar)
    expected["sham"]["same_foil"] = math.nextafter(scalar["sham"]["same_foil"], -math.inf)
    score = ds.score
    calls = 0

    def changed(*args, **kwargs):
        nonlocal calls
        calls += 1
        value = score(*args, **kwargs)
        # Two passes, thirteen conditions, three distinct answers.
        return math.nextafter(value, -math.inf) if calls == 78 else value

    monkeypatch.setattr(ds, "score", changed)
    result = _exercise(monkeypatch, model, proc, entry, [8, 4, 1], script, script,
                       category_box=_EXTRA)
    assert calls == 78
    _check(result, scalar, expected)
    assert result["mismatches"] == result["failed_controls"] == ["sham"]


@pytest.mark.parametrize("fault", ["prefix", "post_stop", "no_stop", "missing_row", "marker"])
@torch.inference_mode()
def test_bad_batched_output_fails_closed(weights, monkeypatch, fault):
    model, proc, entries = _make(weights, "image_only")
    entry = entries[0]
    script = _scripts(proc.tokenizer, entry)

    def corrupt(out, start):
        if fault == "prefix":
            out[0, 0] += 1
        elif fault == "post_stop":
            assert out[4, start] == proc.tokenizer.eos_token_id
            out[4, start+1] = proc.tokenizer.convert_tokens_to_ids("red")
        elif fault == "no_stop":
            return out[:, :start+1]
        elif fault == "missing_row":
            return out[:-1]
        else:
            out[0, start] = model.image_token_id
        return out

    with pytest.raises(ValueError):
        _exercise(monkeypatch, model, proc, entry, [8, 4, 1], script, script, corrupt=corrupt)
    assert model._media_state is None


@torch.inference_mode()
def test_rejects_unregistered_width_and_incomplete_history(weights, monkeypatch):
    model, proc, entries = _make(weights, "question_aware")
    entry = entries[0]

    def unexpected(**kw):
        pytest.fail("Malformed configuration reached generation")

    monkeypatch.setattr(model, "generate", unexpected)
    for width in (True, 0, 3, 16):
        with pytest.raises(ValueError):
            compare(model, proc, entry, width)
    with pytest.raises(ValueError):
        compare(model, proc, entry, 4, anchor=True)
    with pytest.raises(ValueError):
        compare(model, proc, entry, 4, previous={"matched": {}})
