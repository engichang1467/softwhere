"""Small, randomly initialized vision and Qwen weights. No real images or training."""

import json
import math
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")

from test_ablation_features import weights  # noqa: F401
from test_textaware_model import build_model
from test_textaware_qwen3 import tiny_qwen
from test_textaware_refcoco import tokenizer
from textaware import evaluate_refcoco as replay
from textaware import refcoco_budget as budget
from textaware.config import LLM_NAMES
from textaware.refcoco import Frame, digest
from textaware.vision import SparseResampler


def selector():
    resampler = SimpleNamespace(grid=37, distance=2)
    resampler.select = lambda maps, k: SparseResampler.select(resampler, maps, k)
    return resampler


def test_fresh_quotas_ties_and_suppression():
    maps = torch.zeros(1, 4, 1369)
    for owner in range(4):
        maps[0, owner, 37*8*owner:37*(8*owner+1)] = 1
    ids = {k: budget.select(selector(), maps, k) for k in budget.BUDGETS}
    for k, take in ids.items():
        assert take.tolist() == [[37*8*j + 2*i for j in range(4) for i in range(k//4)]]
    for k in (16, 32):
        truncated = SimpleNamespace(select=lambda *_: ids[72][:, :k])
        with pytest.raises(ValueError, match="D2"):
            budget.select(truncated, maps, k)
    maps.fill_(1)
    assert budget.select(selector(), maps, 16).tolist() == [list(range(0, 32, 2))]
    with pytest.raises(ValueError, match="four FP32"):
        budget.select(selector(), maps[:, :3], 16)
    maps[0, 3, -1] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        budget.select(selector(), maps, 16)


def test_centers_area_and_membership_are_distinct():
    frame = Frame(518, 518)
    selected = list(range(0, 32, 2))
    target, donor = (7, 7, 35, 21), (35, 7, 77, 21)
    row = budget.geometry(frame, target, donor, selected, selected, selected[1:]+[32])
    assert row["target_count"] == 1 and row["target_grid_count"] == 2
    assert row["donor_count"] == 2 and row["target_minus_donor"] == -1/16
    assert row["target_fraction"] == row["target_valid_fraction"] == 1/16
    assert row["target_area_fraction"] == 28*14/518**2
    assert row["target_grid_excess"] == 1/16 - 2/1369
    assert row["turnover_fraction"] == 1/16 and row["jaccard"] == 15/17
    row = budget.geometry(frame, (0, 0, 7, 7), donor, selected, selected, selected[::-1])
    assert not row["target_reachable"] and not row["hit"]
    assert row["order_changed"] and not row["set_changed"]


@pytest.mark.parametrize("size", [(518, 15), (15, 518)])
def test_padding_is_not_replaced_and_empty_support_is_undefined(size):
    frame = Frame(*size)
    selected = list(range(0, 32, 2)) if size[0] == 518 else [37*i for i in range(0, 32, 2)]
    target, donor = (0, 0, *size), (0, 0, 2, 2)
    row = budget.geometry(frame, target, donor, selected, selected, selected)
    assert row["padding_count"] == 16 and row["padding_fraction"] == 1
    assert row["valid_count"] == 0 and row["no_valid_sites"]
    assert row["target_fraction"] == 0 and row["target_valid_fraction"] is None
    assert row["target_grid_excess"] is None and row["target_area_excess"] is None
    assert row["valid_grid_count"] == 37
    selected[-1] = 1369//2
    row = budget.geometry(frame, target, donor, selected, selected, selected)
    assert row["valid_count"] == 1 and row["target_fraction"] == 1/16
    assert row["target_valid_fraction"] == 1 and row["target_area_excess"] == 0
    assert budget.mean_defined([None, None]) is None
    assert budget.mean_defined([0, None, 1]) == .5


def tiny(weights, connector="mlp", mode="question_aware"):
    model = build_model(open_gates=True, llm_model_name=LLM_NAMES["qwen3"],
                        text_config=tiny_qwen().to_dict(), selection_mode=mode,
                        lookwhere_checkpoint=weights[0], selector_head=weights[1],
                        connector_type=connector, softwhere_topk_patches=72)
    processor = SimpleNamespace(tokenizer=tokenizer(), chat_options={})
    model.setup_tokenizer(processor.tokenizer)
    return model, processor


def example():
    row = dict(size=[80, 40], image_id=123456789, pairs=[[0, 1]], expressions=[
        dict(ann_id=1, sent_id=41, text="red bus", box=[0, 0, 30, 40]),
        dict(ann_id=2, sent_id=42, text="blue car", box=[50, 0, 80, 40])])
    image = torch.randn(1, 3, 518, 518, generator=torch.Generator().manual_seed(29))
    return image, row


@pytest.mark.parametrize("connector,mode", [("mlp", "question_aware"), ("gated", "image_only")])
def test_recompute_with_unchanged_native_anchor(weights, connector, mode):
    model, processor = tiny(weights, connector, mode)
    image, row = example()
    captures = []
    vision = model.vision_encoder

    def run(k):
        captures.clear()
        with vision.extractor.register_forward_pre_hook(lambda _, x: captures.append(x[2].tolist()[0])):
            out = list(replay.evaluate(model, processor, image, row, row["expressions"],
                                       parity=True, inference_k=k))
        assert len(out) == 10
        assert model.num_media_tokens == model.config.softwhere_topk_patches == 72
        assert not vision.extractor.model.blocks._forward_pre_hooks
        return out

    original = run(None)
    anchor = run(72)
    for (ref, name, legacy), (new_ref, new_name, record) in zip(original, anchor, strict=True):
        assert ref == new_ref and name == new_name
        assert {key: record[key] for key in legacy} == legacy
    for k in (16, 32):
        records = run(k)
        assert list(map(len, captures)) == [k, 72, 72, k]*2
        assert captures[0] == captures[-1] and captures[3] == captures[4]
        assert captures[1] == captures[2] and captures[5] == captures[6]
        if mode == "image_only":
            assert captures[0] == captures[3]
        for i, (ref, name, result) in enumerate(records):
            assert ref == row["expressions"][i//5]
            assert math.isfinite(result["margin_nats"])
            assert 0 < result["generated_tokens"] <= 24
            assert sum(result[x] for x in ("valid", "bad_syntax", "bad_extent", "outside_image")) == 1
            if not result["valid"]:
                assert not result["correct"] and result["iou"] == 0
            if name == "text_only":
                assert "hit" not in result and result["visual_tokens"] == 0
                assert result == anchor[i][2]
                continue
            assert result["padding_count"] + result["valid_count"] == result["visual_tokens"] == k
            assert result["target_fraction"] == result["target_count"]/k
            assert result["prefill_tokens"] == result["prompt_tokens"] + (k-1 if connector == "mlp" else 0)
            if name.endswith("_raster"):
                assert result["target_count"] == records[i-2][2]["target_count"]
        assert records[1][2]["target_count"] == records[5][2]["donor_count"]


@pytest.mark.parametrize("flags", [["--inference-k", "8"], ["--inference-k", "32", "--full"],
                                   ["--inference-k", "72", "--split", "val"],
                                   ["--inference-k", "16", "--split", "testA"]])
def test_bad_cli_fails_before_restore(flags, tmp_path):
    with pytest.raises(SystemExit):
        replay.main(["--data-dir", "unused", "--pilot", "unused", "--lookwhere-checkpoint", "unused",
                     "--update", "128", "--output", str(tmp_path/"bad"), *flags])
    assert not (tmp_path/"bad").exists()


def test_budget_report_is_diagnostic_and_bound_to_each_seed(weights, monkeypatch, tmp_path):
    model, processor = tiny(weights)
    image, row = example()
    audit = tmp_path/"audit.json"
    audit.write_text("{}")
    # One image with one pair and one image with two pairs have equal weight.
    tiny_targets = [dict(ref, sent_id=43+i, box=[0, 0, 1, 1] if i%2 == 0 else [79, 39, 80, 40])
                    for i, ref in enumerate(row["expressions"]*2)]
    second = dict(row, image_id=123456790, expressions=tiny_targets, pairs=[[0, 1], [2, 3]])
    monkeypatch.setattr(replay, "load_manifest", lambda *_: [row, second])
    monkeypatch.setattr(replay, "pixels", lambda *_: image[0])
    checkpoints = {42: weights[0], 43: weights[1]}

    def spec(args, seed, arm, teacher, update):
        assert arm == "C" and update == 128 and teacher == digest(weights[0])
        return (model.config, checkpoints[seed], {}, 128,
                dict(dataset="refcoco", manifest=digest(audit), engineering=False, seed=seed))

    monkeypatch.setattr(replay, "checkpoint_spec", spec)
    monkeypatch.setattr(replay, "restore", lambda *_: (model, processor))
    output = tmp_path/"out"
    replay.main(["--data-dir", str(tmp_path), "--pilot", "unused", "--lookwhere-checkpoint", str(weights[0]),
                 "--device", "cpu", "--update", "128", "--arms", "C", "--inference-k", "16",
                 "--output", str(output)])
    assert not (output/"report.json").exists()
    public = (output/"budget_report.json").read_text()
    assert str(tmp_path) not in public and "red bus" not in public and "image_id" not in public
    report = json.loads(public)
    assert report["training_k"] == 72 and report["inference_k"] == 16 and report["quota_per_map"] == 4
    assert report["pairs"] == 3 and report["recipients"] == 6 and report["status"] == "diagnostic"
    assert "contrasts" not in report
    for key in ("42-C", "43-C"):
        assert report["checkpoints"][key] == digest(checkpoints[int(key[:2])])
        assert report["checks"][key]["vit_tokens"] == 21
        assert report["checks"][key]["native_parity_recipients"] == 2
        assert "text_only/hit" not in report["means"][key]
        private = [json.loads(line) for line in (output/f"{key}.jsonl").read_text().splitlines()]
        assert len(private) == 30 and {x["sent_id"] for x in private} == set(range(41, 47))
        assert report["checks"][key]["rows_sha256"] == digest(output/f"{key}.jsonl")
        assert report["means"][key]["matched/target_area_fraction"] == (30/80 + 1/3200)/2
        assert all(x["training_k"] == 72 and x["inference_k"] == 16 and x["seed"] == int(key[:2])
                   and x["arm"] == "C" and x["update"] == 128 for x in private)
        assert report["matched_minus_swapped"][key]["hit"] == (
            report["means"][key]["matched/hit"] - report["means"][key]["swapped/hit"])


def test_reject_wrong_checkpoint_or_native_anchor(weights):
    model, processor = tiny(weights)
    image, row = example()

    def first():
        return next(replay.evaluate(model, processor, image, row, row["expressions"],
                                    inference_k=16, parity=True))

    model.config.softwhere_topk_patches = 16
    with pytest.raises(ValueError, match="K72"):
        first()
    model.config.softwhere_topk_patches = 72

    def corrupt(_model, _args, outputs):
        if outputs.patch_indices is not None:
            outputs.patch_indices = outputs.patch_indices.flip(1)

    with model.register_forward_hook(corrupt), pytest.raises(AssertionError):
        first()
    assert model.num_media_tokens == 72


def test_padded_vit_and_truncated_generation_fail_closed(weights, monkeypatch):
    model, processor = tiny(weights)
    image, row = example()

    def first():
        return next(replay.evaluate(model, processor, image, row, row["expressions"], inference_k=16))

    original = model.resampler.extract_sites

    def pad_then_crop(image, encoder, prefix, ids):
        padded = torch.nn.functional.pad(ids, (0, 72-ids.size(1)))
        return original(image, encoder, prefix, padded)[:, :ids.size(1)]

    with monkeypatch.context() as patch:
        patch.setattr(model.resampler, "extract_sites", pad_then_crop)
        with pytest.raises(ValueError, match="DINOv2"):
            first()
    assert not model.vision_encoder.extractor.model.blocks._forward_pre_hooks

    generate = model.generate
    monkeypatch.setattr(model, "generate", lambda **kw: generate(**kw)[:, :-1])
    with pytest.raises(ValueError, match="uncached"):
        first()
    assert not model.language_model._forward_pre_hooks


def test_panel_rejects_repeat_recipients_and_images():
    _, row = example()
    with pytest.raises(ValueError, match="Repeated"):
        budget.panel_size([row, row])
    for pair in ([0, 0], [-1, 0], [0, 2], [0, True]):
        with pytest.raises(ValueError, match="pair"):
            budget.panel_size([dict(row, pairs=[pair])])
    with pytest.raises(ValueError, match="pair"):
        budget.panel_size([dict(row, pairs=[[0, 1], [1, 0]])])
