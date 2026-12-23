"""Check native prompt / replay behavior and reject invalid private shards."""
from argparse import Namespace
from types import SimpleNamespace
import json

import pytest
import torch

pytest.importorskip("transformers")
from test_textaware_model import IMAGE_TOKEN_ID, build_config
from test_textaware_qwen3 import tiny_qwen
from test_ablation_features import weights  # noqa: F401
from textaware.model import TextAwareForConditionalGeneration
from textaware import offline
from textaware.pilot import digest
from tools.replay_textaware import _panel, parse, verify


class Tokenizer:
    pad_token_id = 0
    all_special_ids = [0, 1, 2, IMAGE_TOKEN_ID]

    def __call__(self, s, **kwargs):
        return {"input_ids": [10] if s == "red" else [11, 12]}

    def batch_decode(self, ids, **kwargs):
        return [""] * len(ids)


def prompt(tokenizer, options, question, device, visual=True):
    q = [5] if question == "one" else [6, 7]
    ids = ([IMAGE_TOKEN_ID] if visual else []) + q + [8]
    mask = ([False] if visual else []) + [True] * len(q) + [False]
    return dict(input_ids=torch.tensor([ids]), question_mask=torch.tensor([mask]),
                attention_mask=torch.ones(1, len(ids), dtype=torch.long))


QUESTIONS = [dict(question="one", answer="red", target=[1]),
             dict(question="two", answer="blue", target=[2])]


@pytest.mark.parametrize("connector", ["mlp", "gated"])
@pytest.mark.parametrize("mode", ["question_aware", "image_only"])
@torch.no_grad()
def test_replay_on_tiny_qwen(weights, monkeypatch, connector, mode):
    torch.manual_seed(42)
    cfg = build_config(text_config=tiny_qwen().to_dict(), lookwhere_checkpoint=weights[0],
                       selection_mode=mode, connector_type=connector, softwhere_topk_patches=72,
                       softwhere_nms_min_dist=2)
    model = TextAwareForConditionalGeneration(cfg).eval()
    processor = SimpleNamespace(tokenizer=Tokenizer(), chat_options={})
    monkeypatch.setattr(offline, "prompt_inputs", prompt)
    x = torch.randn(1, 3, 518, 518)
    records, parity = offline.evaluate_image(model, processor, x, QUESTIONS, smoke=True)
    assert all(parity.values())
    assert not any(r["correct"] for r in records)
    assert all(r["reference_tokens"] == 1 + r["question"] for r in records)
    if mode == "question_aware":
        assert [r["condition"] for r in records] == ["matched"]*2 + ["swapped"]*2 + ["question_only"]*2
        assert records[0]["sites"] == records[3]["sites"]
        assert records[1]["sites"] == records[2]["sites"]
    else:
        assert [r["condition"] for r in records] == ["image_only"]*2 + ["question_only"]*2
        assert records[0]["sites"] == records[1]["sites"]
    # Compare padded teacher-forced score against an independent unpadded, single-item call.
    for i, q in enumerate(QUESTIONS):
        ids = prompt(None, None, q["question"], "cpu")["input_ids"]
        ref = processor.tokenizer(q["answer"])["input_ids"]
        pixels = x.repeat(2, 1, 1, 1)
        prompts = offline.prepare(processor, QUESTIONS, "cpu")
        prefix, maps = offline.selection(model, prompts, pixels)
        _, _, visual = offline.extract(model, pixels, prefix, maps, 72)
        full = torch.cat((ids, torch.tensor([ref])), 1)
        logits = model(input_ids=full, attention_mask=torch.ones_like(full), visual_tokens=visual[i:i+1],
                       use_cache=False).logits[0, -len(ref)-1:-1].log_softmax(-1)
        expected = logits[torch.arange(len(ref)), ref].sum().item()
        assert records[i]["reference_logp"] == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize("bad", [[1, 1], [0, 38], [-1, 4], [1369, 4], [1], [True, 80]])
def test_invalid_sites(bad):
    with pytest.raises(ValueError):
        offline.check_sites(bad, 2)


def test_near_border():
    offline.check_sites([36, 37], 2)
    with pytest.raises(ValueError):
        offline.check_sites(list(reversed(range(1369))), 1369)


def test_guard_official_data_before_open(tmp_path):
    manifest = tmp_path / "panel.jsonl"
    manifest.write_text(json.dumps(dict(id="ADE_val_00000001", fresh=False, image="absent")))
    with pytest.raises(ValueError, match="Training-side"):
        _panel(Namespace(manifest=manifest, manifest_sha256=digest(manifest), root=tmp_path))


def test_shards_bound_to_manifest_and_rank(tmp_path):
    rows = [dict(sha256=str(i), questions=QUESTIONS) for i in range(4)]
    reg = dict(mode="score", arm="C", seed=42, dense=False, budgets=[72])
    for i in range(4):
        path = tmp_path / f"rank-{i}.jsonl"
        path.write_text(json.dumps(dict(**rows[i], arm="C", seed=42, index=i, results=[{}]*6)))
        path.with_suffix(".json").write_text(json.dumps(dict(images=1, decodes=6, sha256=digest(path))))
    assert len(verify(tmp_path, reg, rows)[1]) == 4
    with pytest.raises(ValueError, match="Unpaired"):
        verify(tmp_path, reg, rows[::-1])
    (tmp_path / "rank-1.jsonl").write_text("")
    with pytest.raises(ValueError, match="corrupt"):
        verify(tmp_path, reg, rows)


def test_caption_replay_keeps_the_four_original_arms(tmp_path):
    argv = ["--manifest", "pairs", "--root", "images", "--output", str(tmp_path / "out"),
            "--pilot", str(tmp_path / "pilot"), "--lookwhere-checkpoint", "teacher",
            "--cache-dir", "cache", "--manifest-sha256", "a" * 64, "--mode", "score"]
    assert parse(argv).arms == ["A", "C", "B", "D"]
    with pytest.raises(SystemExit):
        parse([*argv, "--arms", "X"])
