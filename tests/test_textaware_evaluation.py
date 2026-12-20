"""Offline evidence and acceptance tests for paired TextAware evaluation."""

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")

from textaware.localized import draft_pair, normalize, validate_pair
from textaware.paired_stats import analyze, paired_intervals
from textaware.evaluate import evaluate_pair
from textaware.model import TextAwareForConditionalGeneration
from test_ablation_features import weights  # noqa: F401
from test_textaware_model import build_config
from test_textaware_qwen3 import tiny_qwen


def test_question_drafts_and_rejections():
    grid = np.zeros((37, 37), dtype=int)
    grid[1:4, 1:4] = 1
    grid[30:33, 30:33] = 2
    names = {1: "bus", 2: "tree"}
    pair = draft_pair(grid, names)
    validate_pair(pair)
    assert [q["answer"] for q in pair] == ["bus", "tree"]
    for bad in ([], pair[0]["target"], [1369], [1, 1]):
        with pytest.raises(ValueError, match="Targets"):
            validate_pair([pair[0], dict(pair[1], target=bad)])
    with pytest.raises(ValueError, match="answer-revealing"):
        validate_pair([pair[0], dict(pair[1], question="Is it a TREE?")])
    assert normalize(" RED, bus! ") == "red bus"
    assert normalize("...") == ""
    grid[18, 18] = 1
    assert draft_pair(grid, names) is None


def test_bootstrap_preserves_image_correlations():
    effects = np.array([[-1, 1, 0], [1, -1, 0], [0.5, -0.5, 0]])
    bounds = paired_intervals(effects)
    np.testing.assert_array_equal(bounds[0], -bounds[1, [1, 0, 3, 2]])
    np.testing.assert_array_equal(bounds[2], np.zeros(4))
    np.testing.assert_array_equal(bounds, paired_intervals(effects))


def study(n, prefix, weak=False, **kwargs):
    scores = {}
    for seed in (42, 43):
        matched = np.ones((n, 2, 2))
        if weak and seed == 43:
            matched[:, :, 1] = 0
        scores[seed, "C", 72, "matched"] = matched
        scores[seed, "C", 72, "swapped"] = np.zeros_like(matched)
        scores[seed, "A", 72, "image_only"] = np.zeros_like(matched)
    return analyze(scores, primary="mlp", connectors=["mlp"], seeds=[42, 43], budgets=[72],
                   images=[f"{prefix}-{i}" for i in range(n)], **kwargs)


def test_acceptance_needs_power_review_two_seeds_and_fresh_pairs():
    dev = study(12, "dev", minimum_gain=0.5)
    assert dev["status"] == "exploratory" and dev["required_images"] == 200
    assert study(199, "test", development=dev)["status"] == "exploratory"
    assert study(200, "test", development=dev, eligible=False)["status"] == "exploratory"
    assert study(200, "test", development=dev, weak=True)["status"] == "fail"
    assert study(200, "test", development=dev)["status"] == "pass"
    with pytest.raises(ValueError, match="separate"):
        study(200, "dev", development=dev)
    small = study(12, "dev", minimum_gain=0.01)
    assert study(200, "test", development=small)["status"] == "exploratory"


@pytest.mark.parametrize("connector", ["mlp", "gated"])
def test_swap_reextracts_with_original_positions_and_fixed_prompt(weights, monkeypatch, connector):
    from types import SimpleNamespace

    torch.manual_seed(42)
    cfg = build_config(text_config=tiny_qwen().to_dict(), lookwhere_checkpoint=weights[0],
                       selection_mode="question_aware", connector_type=connector)
    model = TextAwareForConditionalGeneration(cfg).eval()
    pixels = torch.randn(1, 3, 518, 518)
    prompts, extractions = [], []

    def prompt(tokenizer, options, question, device, visual=True):
        return dict(input_ids=torch.tensor([[cfg.image_token_id, int(question)]]),
                    question_mask=torch.tensor([[0, 1]]), attention_mask=torch.ones(1, 2))

    def predict(model, tokenizer, prompt, answer, visual):
        prompts.append((prompt["input_ids"].tolist(), answer))
        return {"correct": False}

    monkeypatch.setattr("textaware.evaluate.prompt_inputs", prompt)
    monkeypatch.setattr("textaware.evaluate.predict", predict)
    # Deterministic disjoint interventions, independent of random head rankings.
    offsets = iter([0, 0, 740, 740])
    monkeypatch.setattr(model.resampler, "select",
                        lambda maps, k: (torch.arange(k) * 2 + next(offsets))[None])
    model.vision_encoder.extractor.register_forward_pre_hook(
        lambda _, args: extractions.append((args[0], args[1], args[2].tolist()[0])))
    pair = [dict(question="7", answer="red", target=[3]), dict(question="8", answer="blue", target=[5])]
    results = evaluate_pair(model, SimpleNamespace(tokenizer=None, chat_options={}), pixels, pair, [16, 72])
    assert len(extractions) == 8
    assert prompts[0] == prompts[1] and prompts[5] == prompts[6] and prompts[0] != prompts[5]
    assert extractions[0][2] == extractions[5][2] and extractions[1][2] == extractions[4][2]
    assert extractions[0][2] != extractions[1][2]
    assert torch.equal(extractions[0][0], extractions[1][0])
    assert torch.equal(extractions[0][1], extractions[1][1])
    assert results[0]["hit"] == (3 in extractions[0][2])


def test_ade_drafts_use_crop_and_detect_changed_images(tmp_path, monkeypatch):
    from PIL import Image
    from textaware import localized

    images = tmp_path / "images" / "validation"
    masks = tmp_path / "annotations" / "validation"
    images.mkdir(parents=True)
    masks.mkdir(parents=True)
    (tmp_path / "objectInfo150.txt").write_text("1\tbus\n2\ttree, plant\n3\thouse\n")
    image = images / "scene.jpg"
    Image.new("RGB", (798, 518), color="green").save(image)
    labels = np.zeros((518, 798), dtype=np.uint8)
    labels[14:56, 154:196] = 1
    labels[420:462, 560:602] = 2
    labels[:42, :42] = 3  # outside the 518-pixel crop
    Image.fromarray(labels).save(masks / "scene.png")
    output = tmp_path / "drafts.jsonl"
    monkeypatch.setattr("sys.argv", ["localized", "--root", str(tmp_path), "--output", str(output)])
    localized.main()
    row, = localized.read_pairs(output, tmp_path)
    assert not row["reviewed"] and not row["fresh"]
    assert [q["answer"] for q in row["questions"]] == ["bus", "tree"]
    assert row["questions"][0]["target"][0] == 38
    Image.new("RGB", (798, 518), color="blue").save(image)
    with pytest.raises(ValueError, match="Changed"):
        localized.read_pairs(output, tmp_path)
