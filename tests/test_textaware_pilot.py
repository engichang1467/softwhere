"""Small CPU pilot with real teacher, projector, decoder and optimizer code."""

import json

import pytest
import torch
from PIL import Image

pytest.importorskip("transformers")
from test_ablation_features import weights  # noqa: F401
from test_textaware_qwen3 import tiny_qwen
from textaware import data, train
from textaware.model import insert_visual_tokens


def test_visual_insertion_masks_labels_and_expands_positions():
    ids = torch.tensor([[9, 1, 2, 0], [0, 1, 9, 2]])
    visual = torch.tensor([[[4], [5], [6]], [[7], [8], [9]]])
    values, mask, positions, labels = insert_visual_tokens(ids == 9, ids[..., None], visual, ids.ne(0), None, ids)
    assert values.squeeze(-1).tolist() == [[4, 5, 6, 1, 2, 0], [0, 1, 7, 8, 9, 2]]
    assert labels.tolist() == [[-100, -100, -100, 1, 2, 0], [0, 1, -100, -100, -100, 2]]
    assert mask.int().tolist() == [[1, 1, 1, 1, 1, 0], [0, 1, 1, 1, 1, 1]]
    assert positions[1].tolist() == [0, 0, 1, 2, 3, 4]


def test_shared_pilot(weights, tmp_path, monkeypatch):
    import textaware.model as modeling
    monkeypatch.setattr("datasets.config.HF_DATASETS_CACHE", tmp_path / "cache")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, AutoModelForCausalLM

    def tokenizer(*args, **kwargs):
        vocab = ["[UNK]", "[PAD]", "bus", "blue", "red", "which", "assistant", "user"]
        backend = Tokenizer(models.WordLevel(dict(zip(vocab, range(len(vocab)))), unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]")
        tok.chat_template = ("user {{ messages[0]['content'] }} assistant "
                             "{% if messages|length > 1 %}{{ messages[1]['content'] }}{% endif %}")
        return tok

    monkeypatch.setattr(data.AutoTokenizer, "from_pretrained", tokenizer)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained",
                        lambda *a, **kw: AutoModelForCausalLM.from_config(tiny_qwen()))
    initial = {}
    original = modeling.TextAwareForConditionalGeneration.configure_trainable_parameters

    def capture(model):
        initial[model.pilot["arm"]] = {name: p.detach().clone() for name, p in model.named_parameters()}
        return original(model)

    monkeypatch.setattr(modeling.TextAwareForConditionalGeneration, "configure_trainable_parameters", capture)
    Image.new("RGB", (128, 128), color="red").save(tmp_path / "image.png")
    rows = [{"image": "image.png", "conversations": [{"value": "<image> which bus"}, {"value": color}]}
            for color in ("red", "blue", "red")]
    manifest = tmp_path / "blip_laion_cc_sbu_558k.json"
    manifest.write_text(json.dumps(rows))
    args = ["--dataset", "llava-pretrain", "--data-dir", str(tmp_path), "--output-dir", str(tmp_path), "--device", "cpu",
            "--lookwhere-checkpoint", str(weights[0]), "--max-steps", "2", "--distill-steps", "2", "--save-steps", "1",
            "--batch-size", "2", "--grad-acc-steps", "2", "--num-workers", "0", "--wandb-mode", "disabled",
            "--cross-attn-every-n-layers", "2", "--xattn-head-dim", "8", "--xattn-heads", "2"]
    train.main([*args, "--distill-only"])
    assert not initial
    root = tmp_path / "seed-42"
    shared = root / "selector.pt"
    stamp = shared.stat().st_mtime_ns
    train.main([*args, "--arms", "A", "C"])
    train.main([*args, "--arms", "B", "D"])
    assert shared.stat().st_mtime_ns == stamp
    assert list(initial) == list("ACBD")
    head = torch.load(shared, weights_only=True)
    for arm in initial:
        for name, tensor in head.items():
            assert torch.equal(tensor, initial[arm]["resampler.head." + name])
        state = torch.load(root / f"seed-42-{arm}" / "checkpoint_4.pt", weights_only=True)
        assert state["pilot"]["arm"] == arm and bool(state["xattn_blocks"]) == (arm in "BD")
        assert any(not torch.equal(t, state["resampler"]["head." + k]) for k, t in head.items())
    for a, b in ("AC", "BD"):
        for name, value in initial[a].items():
            assert torch.equal(value, initial[b][name]), name
    name = "resampler.question_projection.weight"
    assert torch.equal(initial["C"][name], initial["D"][name])
    # Recreate a stop after one optimizer update and check exact recovery.
    final = root / "seed-42-C" / "checkpoint_4.pt"
    expected = torch.load(final, weights_only=True)
    final.rename(tmp_path / "uninterrupted.pt")
    train.main([*args, "--arms", "C"])
    actual = torch.load(final, weights_only=True)
    for key, tensor in expected["resampler"].items():
        assert torch.equal(actual["resampler"][key], tensor)
    lines = (final.parent / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(row)["train/step"] for row in lines] == [1, 2]
    assert shared.stat().st_mtime_ns == stamp
    from textaware.evaluate import main as evaluate
    from textaware.localized import fingerprint

    questions = [dict(question="which bus", answer="red", target=[0, 1]),
                 dict(question="which blue", answer="bus", target=[2, 3])]
    with Image.open(tmp_path / "image.png") as image:
        pair = dict(id="synthetic", image="image.png", sha256=fingerprint(image), questions=questions)
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text(json.dumps(pair))
    output = tmp_path / "report"
    evaluate(["--pilot", str(tmp_path), "--manifest", str(pairs), "--root", str(tmp_path),
              "--lookwhere-checkpoint", str(weights[0]), "--output", str(output), "--device", "cpu",
              "--primary", "mlp", "--both", "--seeds", "42", "--budgets", "72"])
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "exploratory"
    assert "42/72/interaction/answer_accuracy" in report["contrasts"]
    for arm in "CD":
        results = json.loads((output / f"42-{arm}.jsonl").read_text())["results"]
        assert results[0]["sites"] == results[4]["sites"]
        assert results[1]["sites"] == results[3]["sites"]
        assert len(results[0]["sites"]) == 72
    manifest.write_text(json.dumps(rows[::-1]) + "\n")
    with pytest.raises(ValueError, match="protocol changed"):
        train.main([*args, "--arms", "A"])
