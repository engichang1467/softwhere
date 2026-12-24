"""Tiny synthetic models only. Compare with independent single-recipient extraction."""

import pytest
import torch

pytest.importorskip("transformers")

from test_ablation_features import weights  # noqa: F401
from test_textaware_refcoco_budget import example, tiny
from textaware import refcoco_reuse as reuse
from textaware.refcoco import Frame, prompt


def _setup(weights, gated, k=16, mode="image_only"):
    model, processor = tiny(weights, "gated" if gated else "mlp", mode)
    model.resampler.num_media_tokens = k
    image, row = example()
    case = dict(image=image, wrong_image=-image if gated else None, refs=row["expressions"],
                row={"size": row["size"]}, budget=k, parity=False)
    return model, processor, case


@pytest.mark.parametrize("k", [16, 32, 72])
@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("mode", ["image_only", "question_aware"])
def test_unique_projections_match_direct_extraction(weights, k, gated, mode):
    model, processor, case = _setup(weights, gated, k, mode)
    res, enc = model.resampler, model.vision_encoder
    seen = []
    image, wrong = case["image"], case["wrong_image"]
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=k == 32):
        def observe(_, args):
            seen.append((args[0] is image, args[2].shape))

        with enc.extractor.register_forward_pre_hook(observe):
            entries = reuse.prepare_batch(model, processor, [case], gated=gated, audit=not gated)
        unique = 1 if entries[0]["same"] else 2
        assert len(seen) == (2 * unique + 2 if gated else unique)
        assert all(shape == (1, k) for _, shape in seen)
        if mode == "image_only":
            assert unique == 1
        assert len(entries) == 2
        frame = Frame(*case["row"]["size"])
        for i, entry in enumerate(entries):
            ref, other = case["refs"][i], case["refs"][1-i]
            assert entry["ref"] is ref and entry["frame"] == frame
            assert entry["target"] == frame.encode(ref["box"])
            assert entry["foil"] == frame.encode(other["box"])
            text = prompt(processor, ref["text"], visual=False)
            assert all(torch.equal(entry["text"][name], value) for name, value in text.items())
            item = entry["item"]
            pooled = None
            if mode == "question_aware":
                pooled = model._pool_questions(item["input_ids"], item["question_mask"],
                                               item["attention_mask"], None, torch.ones(1))
            prefix, maps, _, _ = res.selection_maps(image, enc, pooled)
            ids = res.select(maps, k)
            direct = res.extract_sites(image, enc, prefix, ids)
            media = entry["media"]
            assert torch.equal(media["own"], direct)
            assert media["none"] is None
            assert media["other"] is entries[1-i]["media"]["own"]
            if gated:
                with torch.autocast("cpu", enabled=False):
                    donor_prefix = enc.selector(wrong, fp32_resize=True)["prefix_tokens"]
                assert torch.equal(media["wrong"], res.extract_sites(wrong, enc, donor_prefix, ids))
                assert media["sham"] is not media["own"] and torch.equal(media["sham"], direct)
            else:
                assert entry["sites"] == ids[0].tolist()
                assert torch.equal(media["own_raster"], reuse.raster(direct, ids))
                assert media["other_raster"] is entries[1-i]["media"]["own_raster"]


def test_order_identity_lru_and_call_scope(weights, monkeypatch):
    model, processor, case = _setup(weights, False, mode="question_aware")
    res = model.resampler
    ids = torch.arange(0, 32, 2).view(1, 16)
    calls = []
    choices = iter((ids, ids.flip(1)))
    monkeypatch.setattr(res, "select", lambda *_: next(choices))
    with torch.inference_mode(), model.vision_encoder.extractor.register_forward_pre_hook(
            lambda _module, args: calls.append(args[0])):
        first, second = reuse.prepare_batch(model, processor, [case], gated=False)
        assert not first["same"] and len(calls) == 2
        assert first["media"]["other"] is second["media"]["own"]
        monkeypatch.setattr(res, "select", lambda *_: ids)
        # Touch the first of eight entries before inserting the ninth.
        # Image 1, not 0, must then miss despite byte-identical inputs.
        cases = [dict(case, image=case["image"].clone()) for _ in range(9)]
        order = [*range(8), 0, 8, 0, 1]
        entries = reuse.prepare_batch(model, processor, [cases[j] for j in order], gated=False)
        assert [id(x) for x in calls[2:]] == [id(cases[i]["image"]) for i in [*range(9), 1]]
        assert entries[0]["media"]["own"] is entries[20]["media"]["own"]
        reuse.prepare_batch(model, processor, [cases[0]], gated=False)
        assert len(calls) == 13


def test_independent_sham_and_nonfinite_inputs_fail(weights, monkeypatch):
    model, processor, case = _setup(weights, True)
    extract = model.resampler.extract_sites
    calls = []

    def broken(*args):
        calls.append(None)
        result = extract(*args)
        return result + 1 if len(calls) == 3 else result

    with torch.inference_mode():
        with monkeypatch.context() as patch:
            patch.setattr(model.resampler, "extract_sites", broken)
            with pytest.raises(ValueError, match="sham"):
                reuse.prepare_batch(model, processor, [case], gated=True)
        with pytest.raises(ValueError, match="donor"):
            reuse.prepare_batch(model, processor, [dict(case, wrong_image=case["image"].clone())], gated=True)
        case["wrong_image"][0, 0, 0, 0] = torch.nan
        with pytest.raises(ValueError, match="Nonfinite"):
            reuse.prepare_batch(model, processor, [case], gated=True)


def test_required_parity_and_contract(weights):
    model, processor, case = _setup(weights, False)
    with pytest.raises(ValueError, match="inference"):
        reuse.prepare_batch(model, processor, [case], gated=False)
    with torch.inference_mode():
        with pytest.raises(ValueError, match="budget"):
            reuse.prepare_batch(model, processor, [case, dict(case, budget=32)], gated=False)
        expected = reuse.prepare_batch(model, processor, [case], gated=False)
        case["parity"] = True
        with pytest.raises(ValueError, match="independent"):
            reuse.prepare_batch(model, processor, [case], gated=False)
        checked = []
        def reference(c):
            checked.append(c is case)
            return expected
        reuse.prepare_batch(model, processor, [case], gated=False, reference=reference)
        assert checked == [True]
        expected[1]["media"]["other"] = expected[1]["media"]["other"] + 1
        with pytest.raises(ValueError, match="differs"):
            reuse.prepare_batch(model, processor, [case], gated=False, reference=reference)


def test_resident_input_cache_is_bounded_and_reader_local():
    seen = []
    def read(index):
        seen.append(index)
        return torch.full((3, 518, 518), float(index))

    load = reuse.resident_reader(read, torch.device("cpu"))
    for index in [*range(8), 0, 8, 0, 1]:
        assert load(index)[0, 0, 0] == index
    assert seen == [*range(9), 1]
    assert load.cache_info().currsize == 8
    assert reuse.resident_reader(read, "cpu")(0) is not load(0)
    assert seen[-1] == 0
    bad = reuse.resident_reader(lambda _: torch.full((3, 518, 518), torch.nan), "cpu")
    with pytest.raises(ValueError, match="host image"):
        bad(0)
    assert bad.cache_info().currsize == 0


@pytest.mark.parametrize("k", [16, 32, 72])
@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("mode", ["image_only", "question_aware"])
def test_integrated_uncached_parity(weights, gated, mode, k):
    # This companion is also tested on the earlier #68-only checkout.
    paths = pytest.importorskip("textaware.evaluate_pathways", exc_type=ModuleNotFoundError)
    model, processor, case = _setup(weights, gated, k, mode)
    case["parity"] = True
    conditions = paths.CONDITIONS if gated else paths.NATIVE

    def reference(c):
        return paths.prepare_pair(model, processor, conditions=conditions, audit=not gated, **c)

    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=k == 32):
        cases = [case, dict(case, refs=case["refs"][::-1])]
        out = reuse.prepare_batch(model, processor, cases, gated=gated, audit=not gated, reference=reference)
        assert len(out) == 4
        assert out[0]["media"]["own"] is out[3]["media"]["own"]
