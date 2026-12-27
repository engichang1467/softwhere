"""Synthetic K72 donor and raster intervention tests. No downloads or real inputs."""
from copy import deepcopy

import pytest
import torch

pytest.importorskip("transformers")
from test_ablation_features import weights  # noqa: F401
from test_refcoco_reuse import _setup
from textaware import refcoco_donor_sites as ds
from textaware import evaluate_pathways as paths
from textaware.refcoco import Frame


@pytest.mark.parametrize("mode", ["image_only", "question_aware"])
@torch.inference_mode()
def test_crossed_geometry_and_exact_sources(weights, mode):
    model, processor, case = _setup(weights, True, 72, mode)
    case["parity"] = True
    encoder = model.vision_encoder
    direct = paths.prepare_pair(model, processor, **case, conditions=paths.CONDITIONS, audit=True)
    seen = []
    with model.resampler.head.register_forward_hook(lambda *args: seen.append(True)):
        base = ds.prepare_donor_batch(model, processor, [dict(case, parity=False)])
    assert len(seen) == 2  # No student-site selection on the donor.
    got = ds.prepare_donor_batch(model, processor, [case])
    a, b = case["image"], case["wrong_image"]
    p, q = (ds.source_prefix(model, x) for x in (a, b))
    assert not torch.equal(p, q)
    blank = ds.blank_canvas(a)
    assert torch.equal(blank, blank[:, :, :1, :1].expand_as(a))
    for side, e in enumerate(got):
        assert e["ref"] == case["refs"][side] and e["frame"] == Frame(*case["row"]["size"])
        assert e["paired_sites"] == got[1-side]["sites"] == direct[1-side]["sites"]
        for k in ("own", "other", "wrong", "sham"):
            assert torch.equal(e["media"][k], direct[side]["media"][k])
        for key, src in ds.SOURCES.items():
            idx = e["paired_sites"] if key.endswith("swapped") else e["sites"]
            ids = torch.tensor([idx])
            image, prefix = (b, q) if key.startswith("wrong") else (blank if key.startswith("blank") else a, p)
            result = model.resampler.extract_sites(image, encoder, prefix, ids)
            assert torch.equal(result, e["media"][src])
            assert torch.equal(result, base[side]["media"][src])
            assert torch.equal(result[:, ids[0].argsort()], e["media"][src+"_raster"])
        assert e["media"]["own"] is not e["media"]["sham"]
        assert torch.equal(e["media"]["wrong_other"], got[1-side]["media"]["wrong"])
        assert e["media"]["wrong_other"] is got[1-side]["media"]["wrong"]
        assert torch.equal(e["item"]["input_ids"][0], e["cpu"]["input_ids"])
        assert not torch.equal(e["media"]["own"], e["media"]["blank"])
        if mode == "image_only":
            assert e["same"]


@torch.inference_mode()
def test_prefix_independent_projection_rejects_bad_shapes(weights):
    model, _, case = _setup(weights, True, 72)
    x = case["image"]
    p, q = [ds.source_prefix(model, z) for z in (x, -x)]
    ids = torch.arange(72)[None]  # #80 can admit adjacent menu sites.
    a = ds.project_at_sites(model, x, p, ids)
    assert not torch.equal(a, ds.project_at_sites(model, x, q, ids))
    assert torch.equal(a, ds.project_at_sites(model, x, p, ids))
    for bad in (ids[:, :-1], ids.int(), ids*0, ids+1369, ids-1):
        with pytest.raises(ValueError):
            ds.project_at_sites(model, x, p, bad)
    with pytest.raises(ValueError):
        ds.project_at_sites(model, x, p[:, :-1], ids)
    with pytest.raises(ValueError):
        ds.project_at_sites(model, x, p*torch.nan, ids)


@torch.inference_mode()
def test_independent_sham_wrong_source_and_identity_checks(weights, monkeypatch):
    model, processor, case = _setup(weights, True, 72, "image_only")
    original = ds.reuse.prepare_batch
    for fault in ("wrong", "sham", "sites", "same_object"):
        def broken(*args, **kwargs):
            entries = original(*args, **kwargs)
            entry = entries[1]
            if fault == "wrong":
                entry["media"]["wrong"] = entry["media"]["own"]
            elif fault == "sham":
                entry["media"]["sham"] = torch.zeros_like(entry["media"]["own"])
            elif fault == "same_object":
                entry["media"]["sham"] = entry["media"]["own"]
            else:
                entry["sites"] = [0] * 72
            return entries
        monkeypatch.setattr(ds.reuse, "prepare_batch", broken)
        with pytest.raises(ValueError):
            ds.prepare_donor_batch(model, processor, [dict(case, parity=True)])


@torch.inference_mode()
def test_scalar_roles_reuse_and_drift(weights, monkeypatch):
    model, processor, case = _setup(weights, True, 72, "image_only")
    entry = ds.prepare_donor_batch(model, processor, [case])[0]
    calls = []

    def generate(**kwargs):
        assert not kwargs["use_cache"] and not kwargs["do_sample"] and kwargs["max_new_tokens"] == 24
        assert kwargs["input_ids"] is entry["item"]["input_ids"]
        calls.append(kwargs["visual_tokens"])
        return torch.cat((kwargs["input_ids"], torch.tensor([[2]])), dim=1)

    def score(m, tok, item, visual, answer):
        assert item is entry["item"] and visual is calls[-1]
        return -1. if answer == entry["target"] else -3.

    model.generation_config.eos_token_id = 2
    monkeypatch.setattr(model, "generate", generate)
    monkeypatch.setattr(ds, "score", score)
    out = ds.measure(model, processor, entry, category_box=case["refs"][1]["box"])
    assert tuple(out) == ds.CELLS and len(calls) == len(ds.CELLS)
    assert all(v["same_foil"] == v["foil"] == -3 and v["true"] == -1 for v in out.values())
    assert calls[3] is entry["media"]["wrong_other"] and calls[-1] is entry["media"]["sham"]
    assert out["matched"] == out["swapped"] == out["sham"]
    previous = {k: deepcopy(out[k]["prediction"]) for k in ("matched", "swapped", "wrong_image")}
    monkeypatch.setattr(ds, "score", lambda *args: -1. if args[-1] == entry["target"] else -3.)
    calls.clear()
    assert ds.measure(model, processor, entry, category_box=case["refs"][1]["box"],
                      previous=previous) == out
    assert len(calls) == len(out)-3
    previous["matched"]["tokens"] = [3]
    with pytest.raises(ValueError, match="anchor"):
        ds.measure(model, processor, entry, previous=previous, anchor=True)
    assert model._media_state is None


@torch.inference_mode()
def test_real_scalar_toy_with_autocast(weights):
    model, processor, case = _setup(weights, True, 72, "image_only")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        entry = ds.prepare_donor_batch(model, processor, [case])[0]
        outputs = ds.measure(model, processor, entry)
        for key, src in ds.SOURCES.items():
            result = paths.decode(model, processor.tokenizer, entry["item"], entry["media"][src],
                                  entry["frame"], entry["ref"]["box"])
            assert result["correct"] == outputs[key]["prediction"]["correct"]
            assert result["iou"] == outputs[key]["prediction"]["iou"]
            assert outputs[key]["same_foil"] is None
