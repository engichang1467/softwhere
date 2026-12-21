"""Offline synthetic checks of PR61 preflight. No training data or model."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("datasets")
pytest.importorskip("transformers")
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from textaware import region_protocol as rp
from tools import check_textaware_region_input as check


@pytest.fixture
def tokenizer():
    words = "[UNK] [PAD] <image> user assistant thought stop What color bed chair red blue tall".split()
    tok = Tokenizer(models.WordLevel(dict(zip(words, range(len(words)))), unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]")
    tokenizer.add_special_tokens({"additional_special_tokens": ["<image>"]})
    tokenizer.chat_template = (
        "user {{ messages[0]['content'] }} assistant "
        "{% if enable_thinking is false %}thought {% endif %}"
        "{% if messages|length > 1 %}{{ messages[1]['content'] }} stop{% endif %}"
    )
    return tokenizer


def test_text_and_counts(tokenizer):
    base, own, values = check._reference(tokenizer, "<image>\nWhat color bed", "red")
    assert values == (9, 2, 1)
    assert tokenizer.decode(base["labels"][base["labels"].ne(-100)]) == "red stop"
    assert tokenizer.decode(own["selector_input_ids"][own["selector_question_mask"]]) == "What color bed"
    assert own["selector_attention_mask"].sum() == 7
    assert base["attention_mask"].sum() == 9
    assert own["selector_input_ids"][0, 7:].eq(tokenizer.pad_token_id).all()
    with pytest.raises(ValueError):
        check._reference(tokenizer, "<image> <image>\nWhat color bed", "red")
    with pytest.raises(ValueError):
        check._reference(tokenizer, "<image>\nWhat color bed", "red " * 130)


def _inputs(tok):
    own = check._reference(tok, "<image>\nWhat color bed", "red")
    donor = check._reference(tok, "<image>\nWhat color tall chair", "blue")[1]
    batches = {t: dict(own[0], **(donor if t == "LX" else own[1]),
                       pixel_values=torch.zeros(1, 3, 518, 518)) for t in check.TRIALS}
    plans = {t: rp.RegionPlan(t, 42, Path(__file__).parent, Path(__file__).parent) for t in check.TRIALS}
    return plans, (0, 0), batches, own, donor, {t: sha256() for t in check.TRIALS}


def test_mixed_counterfactual(tokenizer):
    plans, key, batches, ref, donor, hashes = _inputs(tokenizer)
    check._verify_batch(plans, key, batches, ref, donor, hashes)
    assert len({v.hexdigest() for v in hashes.values()}) == 3
    hashes = {t: sha256() for t in check.TRIALS}
    check._verify_batch(plans, 3, {t: batches["LC"] for t in plans}, ref, None, hashes)
    assert hashes["LC"].digest() == hashes["LX"].digest() != hashes["LA"].digest()
    with pytest.raises(ValueError):
        check._verify_batch(plans, key, batches, ref, ref[1], hashes)


@pytest.mark.parametrize("trial,name", [
    ("LA", "labels"), ("LC", "input_ids"), ("LX", "pixel_values"), ("LC", "question_mask"),
    ("LX", "selector_input_ids"), ("LA", "selector_attention_mask"), ("LX", "selector_question_mask"),
])
def test_tampering(tokenizer, trial, name):
    args = _inputs(tokenizer)
    batch = args[2][trial]
    changed = batch[name].clone()
    changed.flatten()[-1] = not bool(changed.flatten()[-1])
    batch[name] = changed
    with pytest.raises(ValueError):
        check._verify_batch(*args)


def _shards(monkeypatch):
    monkeypatch.setattr(check, "STEPS", 64)
    return [[(2 * ((i // 4) % 2) + r // 2, r % 2) if i % 4 == 3 else 4*i + r
             for i in range(64)] for r in range(4)]


def test_actual_bind_orders_cpu_equivalence(monkeypatch):
    shards = _shards(monkeypatch)
    monkeypatch.setattr(rp, "MICROSTEPS", check.STEPS)
    for rank, keys in enumerate(shards):
        check._validate_order(keys, [i * 4 + rank for i in range(check.STEPS)])
    hashes, combined, exposure = check._order(shards, 4)
    assert hashes == [rp.fingerprint(keys) for keys in shards]
    assert exposure == dict(min=8, max=8)
    # Sum the four single-rank contributions without a real process group.
    parts = []
    def gather(x):
        parts.append(x)
        return sum(parts) if len(parts) == 4 else torch.arange(128).reshape(4, 32)
    monkeypatch.setattr(rp, "all_reduce_sum", gather)
    for rank, keys in enumerate(shards):
        actual = rp.bind_orders(keys, SimpleNamespace(rank=rank, device="cpu"))
    assert actual == combined
    shards[1][3] = shards[0][3]
    with pytest.raises(ValueError):
        check._order(shards, 4)


def test_wrong_caption_or_cadence(monkeypatch):
    keys = _shards(monkeypatch)[0]
    history = [i*4 for i in range(check.STEPS)]
    for i, k in ((0, 4), (3, 12), (5, (0, 0))):
        bad = keys.copy()
        bad[i] = k
        with pytest.raises(ValueError):
            check._validate_order(bad, history)


def test_aggregate(monkeypatch):
    results = []
    for keys in _shards(monkeypatch):
        counts = {k: Counter() for k in check.KINDS}
        for key in keys:
            kind = ("fit_color" if key[0] < 2 else "fit_relation") if isinstance(key, tuple) else "caption"
            check._add(counts, kind, (20, 6, 4))
        results.append((keys, counts, [dict(caption=288, region=96)],
                        {t: rp.fingerprint([t, keys]) for t in check.TRIALS}))
    out = check._aggregate(results, 4)
    assert out["counts"]["all"] == dict(examples=256, content_tokens=1024,
                                        answer_tokens=1536, max_length=20)
    assert out["counts"]["fit_color"]["examples"] == 32
    assert out["supervised_by_update"] == dict(caption=[1152], region=[384])
    results[0][2][0]["caption"] += 1
    with pytest.raises(ValueError):
        check._aggregate(results, 4)


def test_private_receipt(monkeypatch):
    with TemporaryDirectory(dir=Path(__file__).parent) as folder:
        out = Path(folder) / "preflight"
        record = dict(trials=check.TRIALS, end_utc="test", elapsed_s=3, inputs_sha256="0"*64)
        monkeypatch.setattr(check, "_run", lambda args: record)
        for var, val in dict(SOFTWHERE_BACKEND="cpu", TORCH_DEVICE_BACKEND_AUTOLOAD="0",
                             HF_HUB_OFFLINE="1", WANDB_MODE="disabled").items():
            monkeypatch.setenv(var, val)
        for k in ("HF_HOME", "HF_DATASETS_CACHE", "TMPDIR", "HF_DATASETS_OFFLINE",
                  "HF_HUB_DISABLE_IMPLICIT_TOKEN", "HF_HUB_DISABLE_TELEMETRY", "TOKENIZERS_PARALLELISM"):
            monkeypatch.setenv(k, "test")
        check.main(["--preflight", str(out)])
        receipt = out / "inputs.json"
        assert json.loads(receipt.read_bytes()) == dict(record, trials=list(check.TRIALS))
        assert receipt.stat().st_mode & 0o777 == 0o600
        with pytest.raises(ValueError):
            check.main(["--preflight", str(out)])
