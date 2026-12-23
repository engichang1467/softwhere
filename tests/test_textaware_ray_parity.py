"""Only synthetic images, conversations, tokenizers and checkpoints."""

from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from tools import textaware_ray_parity as parity


def test_epoch_plan_and_tail():
    pytest.importorskip("transformers")
    from textaware.train import epoch_indices

    plan = parity._plan(19, 16, 42)
    assert len(set(plan)) == len(plan) == 16
    assert len(parity._plan(19, 4, 42)) == 4
    for rank in range(4):
        expected = epoch_indices(19, 0, rank, 4, 42)[:4]
        assert plan[rank::4] == [(i,) for i in expected]
    assert plan == parity._plan(19, 16, 42) != parity._plan(19, 16, 43)
    for n in (-4, 0, 1, 10, 20, 24):
        with pytest.raises(ValueError):
            parity._plan(19, n, 42)


@pytest.mark.parametrize("key", [*parity._FIELDS, "selector_view", "order", "shape", "dtype", "missing"])
def test_every_byte_and_assignment_checked(key):
    fields = {k: np.zeros((1, 4), dtype=np.float32) for k in (*parity._FIELDS, "selector_view")}
    copy = {k: v.copy() for k, v in fields.items()}
    indices = (2,)
    other = indices
    parity._compare(indices, (indices, fields), (other, copy))
    if key == "order":
        other = (0,)
    elif key == "shape":
        copy["labels"] = copy["labels"].reshape(2, 2)
    elif key == "dtype":
        copy["input_ids"] = copy["input_ids"].view(np.int32)
    elif key == "missing":
        del copy["question_mask"]
    else:
        copy[key][-1, -1] = -0.0  # Equal as floats but different as bytes.
    with pytest.raises(ValueError):
        parity._compare(indices, (indices, fields), (other, copy))


@pytest.mark.parametrize("path", ["../image.png", "abs", "link", "missing.png"])
def test_closed_images(path):
    with TemporaryDirectory(dir=Path.cwd()) as tmp:
        root = Path(tmp)
        data = root / "inputs"
        data.mkdir()
        outside = root / "image.png"
        outside.write_bytes(b"synthetic")
        (data / "link").symlink_to(outside)
        row = {"image": str(outside) if path == "abs" else path,
               "conversations": [{"value": "<image> bus"}, {"value": "red"}]}
        dataset = SimpleNamespace(data_dir=data, dataset=[row])
        with pytest.raises((ValueError, FileNotFoundError)):
            parity._check_rows(dataset, [(0,)])


def test_fixed_singleton_padding_and_length_boundary():
    pytest.importorskip("transformers")
    import torch

    item = dict(input_ids=torch.tensor([9, 4, 5]), labels=torch.tensor([-100, -100, 5]),
                attention_mask=torch.ones(3, dtype=torch.long),
                question_mask=torch.tensor([False, True, False]),
                pixel_values=torch.zeros(3, 518, 518))
    rows = [(12, item)]
    keys, batch = parity._collator(pad=8, marker=9, length=5)(rows)
    assert keys == (12,)
    assert batch["input_ids"].tolist() == [[9, 4, 5, 8, 8]]
    assert batch["labels"].tolist() == [[-100, -100, 5, -100, -100]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 0, 0]]
    assert batch["question_mask"].tolist() == [[False, True, False, False, False]]
    assert batch["pixel_values"].shape == (1, 3, 518, 518)
    assert batch["selector_view"].shape == (1, 3, 154, 154)
    exact = parity._collator(pad=8, marker=9, length=3)
    assert exact(rows)[1]["input_ids"].tolist() == [[9, 4, 5]]
    with pytest.raises(ValueError):
        parity._collator(pad=8, marker=9, length=2)(rows)
    with pytest.raises(ValueError):
        exact(rows * 2)


def test_dataset_requests_overflow_token(monkeypatch):
    pytest.importorskip("transformers")
    from textaware import data

    tok = SimpleNamespace(is_fast=True, pad_token_id=0, unk_token_id=1,
                          add_special_tokens=lambda _: 1, convert_tokens_to_ids=lambda _: 9)
    monkeypatch.setattr(data, "FlamingoProcessor", lambda _: SimpleNamespace(tokenizer=tok))
    monkeypatch.setattr(data, "AlignmentDataset", lambda proc, root, length: length)
    assert parity._dataset(Path("data"), Path("cache"), Path("lookwhere_dinov2.pt"), 32) == (33, 0, 9)


def test_isolated_environment(monkeypatch):
    monkeypatch.setenv("SYNTHETIC_SECRET", "do-not-propagate")
    env = parity._environment(Path("scratch"))
    assert "SYNTHETIC_SECRET" not in env
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TORCH_DEVICE_BACKEND_AUTOLOAD"] == env["RAY_USAGE_STATS_ENABLED"] == "0"
    assert env["RAY_ENABLE_WINDOWS_OR_OSX_CLUSTER"] == "0"
    assert env["CUDA_VISIBLE_DEVICES"] == env["TPU_VISIBLE_CHIPS"] == ""


def _fixture(root):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from textaware.config import QWEN3_REVISION

    words = ["[UNK]", "[PAD]", "car", "red", "big", "what", "assistant", "user"]
    backend = Tokenizer(models.WordLevel(dict(zip(words, range(len(words)))), unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]")
    tokenizer.chat_template = ("user {{ messages[0]['content'] }} assistant "
                               "{% if messages|length > 1 %}{{ messages[1]['content'] }}{% endif %}")
    snapshot = root / "cache" / "models--Qwen--Qwen3-1.7B" / "snapshots" / QWEN3_REVISION
    tokenizer.save_pretrained(snapshot)
    (snapshot / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (root / "lookwhere_dinov2.pt").write_bytes(b"never-load")
    rows = []
    for i in range(256):
        filename = f"{i // 64:05d}/{i:09d}.jpg"
        if i % 2:
            filename = "images/" + filename
        (root / filename).parent.mkdir(exist_ok=True, parents=True)
        im = Image.new("RGB", (12 + i % 5, 14), (i, 100, 40))
        im.putpixel((6, 6), (255, 0, 128))
        im.save(root / filename)
        rows.append(dict(image=filename, conversations=[
            {"from": "human", "value": "<image> what " + "big " * (i % 3) + "car"},
            {"from": "gpt", "value": "red"}]))
    manifest = root / parity._MANIFEST
    manifest.write_text(json.dumps(rows))
    return sha256(manifest.read_bytes()).hexdigest()


@pytest.mark.skipif(find_spec("ray") is None or find_spec("torch_tpu") is not None,
                    reason="Requires the CPU-only Ray environment")
def test_offline_cpu_actors_and_exclusive_summary():
    pytest.importorskip("transformers")
    with TemporaryDirectory(dir=Path.cwd()) as tmp:
        root = Path(tmp)
        digest = _fixture(root)
        output = root / "receipt.json"
        command = [sys.executable, "-m", "tools.textaware_ray_parity", "--data-dir", str(root),
                   "--cache-dir", str(root / "cache"), "--lookwhere-checkpoint", str(root / "lookwhere_dinov2.pt"),
                   "--output", str(output), "--length", "2048", "--examples", "256", "--seed", "42", "--actors", "4"]
        env = parity._environment(root)
        result = subprocess.run(command, env=env, timeout=210, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr[-1500:]
        raw = output.read_text()
        summary = json.loads(raw)
        assert summary["parity"] is True and summary["manifest_sha256"] == digest
        assert summary["batches"] == summary["examples"] == 256
        assert summary["ranks"] == summary["actors"] == 4
        assert summary["per_rank_batch"] == 1 and summary["global_microsteps"] == 64
        assert summary["fixed_padding"] is True and summary["max_length"] == 2048
        # Independently invert the distributed sampler strides.
        import torch

        order = torch.randperm(256, generator=torch.Generator().manual_seed(42)).tolist()
        batches = [[i] for i in order]
        assert summary["order_sha256"] == sha256(json.dumps(batches, separators=(",", ":")).encode()).hexdigest()
        assert all(summary[k] > 0 for k in ("native_s", "ray_s", "setup_s", "ray_startup_s", "ray_shutdown_s"))
        assert set(summary["fields"]) == {*parity._FIELDS, "selector_view"}
        assert not any(s in raw for s in (str(root), ".jpg", "big car", "never-load"))
        assert output.stat().st_mode & 0o077 == 0
        assert subprocess.run(command, env=env, timeout=15, capture_output=True).returncode != 0
        assert output.read_text() == raw
