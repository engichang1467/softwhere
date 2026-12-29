"""CPU-only #75 fixtures. Tiny random weights, fabricated prompts, no pretrained data."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch
from torch.nn import functional as F

from textaware import refcoco_menu as menu
from textaware.refcoco import Frame, prompt


@pytest.fixture
def tmp_path():
    with TemporaryDirectory(dir=".") as folder:
        yield Path(folder)


def test_menu_full_support_and_tie_order():
    frame = Frame(518, 518)
    scores = torch.zeros(1, 1369)
    state = torch.random.get_rng_state()
    first = menu.build_menu(scores, frame, image_key="photo", seed=42)
    assert first["core"] == list(range(68))
    assert first["options"][:3] == [[68, 69, 70, 71], [72, 73, 74, 75], [76, 77, 113, 114]]
    assert len(set(first["core"] + sum(first["options"], []))) == 84
    assert first["layouts"][0] == list(range(72))
    for _ in range(4):
        assert first == menu.build_menu(scores[0], frame, image_key="photo", seed=42)
    assert torch.equal(state, torch.random.get_rng_state())
    assert first["options"][3] != menu.build_menu(scores, frame, image_key="photo", seed=43)["options"][3]
    menu.validate_menu(first, frame, image_key="photo", seed=42)


def test_block_is_best_remaining_not_row_wrap():
    scores = torch.zeros(1369)
    scores[:76] = 100
    # 110 is at the right edge. Its horizontal neighbor cannot wrap to 111.
    scores[[110, 111, 147, 148]] = 10
    scores[[510, 511, 547, 548]] = 8
    result = menu.build_menu(scores, Frame(1, 1), image_key=20, seed=9)
    assert result["options"][2] == [510, 511, 547, 548]


@pytest.mark.parametrize("frame", [Frame(80, 40), Frame(40, 80), Frame(518, 42), Frame(517, 511)])
def test_whole_patch_eligibility_and_fallback(frame):
    scores = torch.zeros(1369)
    scores[18*37:19*37] = 1
    w, h, dx, dy = frame.layout
    valid = {i for i in range(1369) if all(dx <= (i % 37)*14+x < dx+w
              and dy <= (i//37)*14+y < dy+h for x in (0, 13) for y in (0, 13))}
    assert set(menu.valid_sites(frame)) == valid
    m = menu.build_menu(scores, frame, image_key="z", seed=1)
    menu.validate_menu(m, frame, image_key="z", seed=1)
    assert set(sum(m["layouts"], [])) <= valid
    if frame == Frame(518, 42):
        assert m["fallback"] and len(valid) == 111
        assert m == menu.build_menu(scores, frame, image_key="z", seed=1)


@pytest.mark.parametrize("bad", ["tiny", "map", "nan", "seed", "bool", "overlap", "order", "fallback", "random"])
def test_reject_invalid_menu(bad):
    frame = Frame(518, 28 if bad == "tiny" else 518)
    scores = torch.zeros((4, 1369) if bad == "map" else 1369)
    if bad == "nan":
        scores[1] = float("nan")
    with pytest.raises(ValueError):
        m = menu.build_menu(scores, frame, image_key=2, seed=True if bad == "seed" else 77)
        if bad == "bool":
            m["core"][0] = False
        if bad == "overlap":
            m["options"][0][0] = 2
        if bad == "order":
            m["layouts"][2].reverse()
        if bad == "fallback":
            m["fallback"] = True
        menu.validate_menu(m, frame, image_key=3 if bad == "random" else 2, seed=77)


@pytest.mark.parametrize("mode", menu.MODES)
def test_r4_pixel_coordinates(mode):
    x = torch.arange(3*518*518, dtype=torch.float32).reshape(1, 3, 518, 518).sin()
    low = F.interpolate(x, 154, mode="bilinear", align_corners=False)
    ids = [1368, 36, 0, 130]
    h, r, r4 = [menu.payload_image(x, low, ids, payload=p, interpolation=mode) for p in menu.PAYLOADS]
    assert torch.equal(r, F.interpolate(low, (518, 518), mode=mode, align_corners=False))
    assert torch.equal(h, x) and not torch.equal(r, x)
    expected = h.clone()
    for i in ids:
        y, z = 14*(i//37), 14*(i % 37)
        expected[..., y:y+14, z:z+14] = r[..., y:y+14, z:z+14]
    assert torch.equal(expected, r4) and not torch.equal(r, r4)
    with pytest.raises(ValueError):
        menu.payload_image(h, low, [0]*4, payload="R4")


def _winner_example(a, b):
    options = [dict(option=j, recipients=[dict(correct=bool(m & (1 << j)), valid=m != 0)
                                        for m in (a, b)]) for j in range(4)]
    return dict(menu=dict(fallback=False), payloads=dict.fromkeys(menu.PAYLOADS, options), private="SECRET")


def test_every_tie_and_failure_in_joint_histogram():
    rows = [_winner_example(a, b) for a in range(16) for b in range(16)]
    summary = menu.public_summary(iter(rows))
    assert "SECRET" not in json.dumps(summary)
    assert summary["photos"] == 256 and summary["recipients"] == 512
    for row in summary["payloads"].values():
        assert row["winning_sets"] == [[1]*16 for _ in range(16)]
        assert row["correct"] == [256]*4
        assert row["separate_hits"] == 480
        brute = sum(max(sum(int(r["correct"]) for r in opt["recipients"]) for opt in ex["payloads"]["H"])
                    for ex in rows)
        assert row["shared_hits"] == brute
        assert row["disjoint_photos"] == 480 - brute == 50
    rows[0]["payloads"]["R4"][0]["recipients"][0]["correct"] = True
    with pytest.raises(ValueError):
        menu.public_summary(rows)


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    from test_ablation_features import weights
    from test_textaware_refcoco_budget import example, tiny

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(75)
        state = weights.__wrapped__(tmp_path, monkeypatch)
        model, processor = tiny(state, connector="gated", mode="image_only")
        image, row = example()
        yield model.eval(), processor, image, row


@torch.inference_mode()
def test_scalar_parity_and_ordered_embeddings(synthetic):
    from textaware import evaluate_refcoco as original
    model, processor, image, row = synthetic
    x, refs = model.vision_encoder, row["expressions"]
    seen, calls = [], []
    with (x.selector.register_forward_hook(lambda *_: calls.append("teacher")),
          x.extractor.model.blocks.register_forward_pre_hook(lambda _, a: seen.append(a[0].clone()))):
        result = menu.evaluate_pair(model, processor, image, row, refs, image_key=5, seed=2)
    assert calls == ["teacher"] and len(seen) == 12
    assert all(t.shape[1] == 77 for t in seen)
    preview, prefix, scores = menu.preview_and_teacher(model, image)
    assert torch.equal(preview, F.interpolate(image, 154, mode="bilinear", align_corners=False))
    assert result["menu"] == menu.build_menu(scores, Frame(80, 40), image_key=5, seed=2)
    for j, layout in enumerate(result["menu"]["layouts"]):
        h, r, mix = seen[3*j:3*j+3]
        for t in (h, r, mix):
            assert torch.equal(t[:, :5], prefix)
        for pos, site in enumerate(layout, 5):
            source = h if site in result["menu"]["core"] else r
            assert torch.equal(mix[:, pos], source[:, pos])
    sites = torch.tensor([result["menu"]["layouts"][0]])
    media = model.resampler.extract_sites(image, x, prefix, sites)
    anchor = result["payloads"]["H"][0]
    assert menu.tensor_sha(media) == anchor["media_sha256"]
    frame, tok = Frame(*row["size"]), processor.tokenizer
    for side, ref in enumerate(refs):
        item = {k: v[None] for k, v in prompt(processor, ref["text"]).items()}
        pred = anchor["recipients"][side]
        native = original.decode(model, tok, item, media, frame, ref["box"], diagnostic=True)
        assert all(native[k] == pred[k] for k in ("valid", "correct", "at_limit", "iou"))
        tokens = model.generate(**item, visual_tokens=media, use_cache=False,
                                max_new_tokens=24, do_sample=False)[0, item["input_ids"].size(1):]
        assert tokens.tolist() == pred["tokens"]
        for name, index in (("true_logp", side), ("foil_logp", 1-side)):
            assert original.score(model, tok, item, media, frame.encode(refs[index]["box"])) == pred[name]
    menu.validate_result(json.loads(json.dumps(result)), model, processor, row,
                         image_key=5, seed=2, interpolation="bilinear")
    changed = copy.deepcopy(result)
    changed["fixed_h"][0]["h_winners"].append(4)
    with pytest.raises(ValueError, match="fixed H choices"):
        menu.validate_result(changed, model, processor, row, image_key=5, seed=2, interpolation="bilinear")
    bad = copy.deepcopy(result)
    bad["payloads"]["R4"][0]["core_sha256"] = "0"*64
    with pytest.raises(ValueError):
        menu.validate_result(bad, model, processor, row, image_key=5, seed=2, interpolation="bilinear")
    assert not x.selector.model.patch_embed._forward_pre_hooks and not x.extractor.model.blocks._forward_pre_hooks


def test_identical_replays_and_question_swap(synthetic):
    model, processor, image, row = synthetic
    refs = row["expressions"]
    results = [menu.evaluate_pair(model, processor, image.zero_(), row, order, image_key=5, seed=2)
               for order in (refs, refs[::-1])]
    a, b = results
    assert a["menu"] == b["menu"]
    assert a["payloads"]["H"] == a["payloads"]["R"] == a["payloads"]["R4"]
    for p in menu.PAYLOADS:
        for i, left in enumerate(a["payloads"][p]):
            assert left["recipients"] == b["payloads"][p][i]["recipients"][::-1]


def test_r4_at_all_original_winners_never_reselects():
    result = _winner_example(0b1011, 0)
    result["payloads"]["R4"] = _winner_example(0b0110, 0b1111)["payloads"]["R4"]
    for opt in result["payloads"]["R4"]:
        for r in opt["recipients"]:
            r.update(iou=float(r["correct"]), margin_nats=1.)
    a, b = menu.fixed_h_choices(result["payloads"])
    assert a["h_winners"] == [0, 1, 3]
    assert [r["option"] for r in a["r4_at_h"]] == [0, 1, 3]
    assert [r["correct"] for r in a["r4_at_h"]] == [False, True, False]
    assert b == dict(h_winners=[], r4_at_h=[])
    summary = menu.public_summary([result])
    assert summary["h_winners_by_r4_retained"][0b1011][0b0010] == 1
    assert summary["h_winners_by_r4_retained"][0][0] == 1
    assert summary["payloads"]["R4"]["reoptimized_descriptive_only"] is True
    assert summary["payloads"]["H"]["reoptimized_descriptive_only"] is False
