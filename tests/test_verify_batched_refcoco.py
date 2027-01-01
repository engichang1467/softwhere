"""CPU synthetic tests for the fixed-width RefCOCO decoder smoke."""

import json
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")

from test_ablation_features import weights  # noqa: F401
from test_batched_refcoco import _example
from tools import verify_batched_refcoco as smoke


def _row(i=0):
    return dict(image_id=i, size=[80, 40], split="engineering", pairs=[[0, 1]], expressions=[
        dict(ann_id=1, text="red bus", box=[0, 0, 30, 40]),
        dict(ann_id=2, text="blue car on the left", box=[50, 0, 80, 40])])


def _args(root):
    return ["--device", "cpu", "--seed", "42", "--arms", "C", "--update", "128",
            "--pilot", str(root/"pilot"), "--data-dir", str(root/"data"),
            "--output", str(root/"out"), "--lookwhere-checkpoint", str(root/"lookwhere_dinov2.pt")]


@pytest.mark.parametrize("options", [["--split", "val"], ["--split", "testA"], ["--split", "testB"],
                                     ["--budgets", "32"], ["--budgets", "72", "72"],
                                     ["--pairs", "0"], ["--margin-atol", "nan"]])
def test_invalid_requests_do_not_touch_hardware(options, tmp_path):
    with pytest.raises(SystemExit):
        smoke.parse([*_args(tmp_path), *options])


def test_only_one_replicated_pair():
    rows = [_row(i) for i in range(9)]
    shards = [smoke._panel(rows, "engineering", 3, rank, 4) for rank in range(4)]
    assert [[r["image_id"] for r, _ in s] for s in shards] == [[0, i+1, i+5] for i in range(4)]
    assert all(pair == [0, 1] for s in shards for r, pair in s)
    with pytest.raises(ValueError, match="Insufficient"):
        smoke._panel(rows[:-1], "engineering", 3, 3, 4)
    with pytest.raises(ValueError, match="split"):
        smoke._panel(rows, "development", 1, 0, 4)


def _record(tokens=(3, 2), text="[000,000,999,999]", true=-1., foil=-2.):
    return dict(tokens=list(tokens), text=text, true_logp=true, foil_logp=foil,
                margin_nats=true-foil, at_limit=len(tokens) == 24)


def _compare(other):
    return smoke._compare([_record()]*2, [_record(), other],
                          [(smoke.Frame(999, 999), (0, 0, 999, 999))]*2, [2, 4])


def test_distinguish_eos_render_box_and_likelihood():
    eos = _compare(_record((3, 4)))
    assert eos["token_mismatches"] == eos["eos_mismatches"] == 1
    assert eos["text_mismatches"] == eos["iou_mismatches"] == 0
    miss = _compare(_record((3,)*24, "invalid", -2.125))
    assert miss["box_mismatches"] == miss["text_mismatches"] == miss["limit_mismatches"] == 1
    assert miss["iou_mismatches"] == miss["correct_mismatches"] == 1
    assert miss["max_abs_iou"] == 1 and miss["max_abs_margin_nats"] == 1.125
    assert miss["preference_mismatches"] == 1
    assert _compare(_record((3,)*23 + (2,)))["limit_mismatches"] == 1
    for bad in (_record((2, 3)), _record((3,)), _record(true=float("nan"))):
        with pytest.raises(ValueError):
            _compare(bad)


def test_maximum_rank_time_per_repeat_and_margin_gate():
    checks = _compare(_record(true=-1.125))
    shards = [dict(rank=i, parity=checks, seconds=[dict(scalar=1+i, batched=1), dict(scalar=6-i, batched=2)])
              for i in range(4)]
    report = smoke._summary(shards, 1, .125)
    assert report["parity"]["recipients"] == 8
    assert report["throughput"]["scalar"] == dict(slowest_rank_s=[4, 6], recipients_per_s=8/5)
    assert report["throughput"]["batched"]["recipients_per_s"] == 8/1.5
    assert report["exact_generation"] and report["passed"]
    assert not smoke._summary(shards, 1, .124)["passed"]
    shards[0]["parity"] = _compare(_record((3, 4)))
    assert not smoke._summary(shards, 1, None)["passed"]
    with pytest.raises(ValueError):
        smoke._summary(shards, 2, None)
    with pytest.raises(ValueError, match="rank"):
        smoke._summary([shards[0], shards[0]], 1, None)
    shards[0]["seconds"][0]["scalar"] = -1
    with pytest.raises(ValueError, match="times"):
        smoke._summary(shards, 1, None)


def test_peer_failure_and_original_exception(monkeypatch):
    ctx = SimpleNamespace(enabled=True, device=torch.device("cpu"))
    monkeypatch.setattr(smoke, "all_reduce_sum", lambda x: x+1)
    with pytest.raises(RuntimeError, match="Another smoke rank"):
        with smoke._phase(ctx):
            pass
    with pytest.raises(ValueError, match="original"):
        with smoke._phase(ctx):
            raise ValueError("original")


def test_no_engineering_overfit_checkpoint_on_development(tmp_path, monkeypatch):
    args = smoke.parse([*_args(tmp_path), "--split", "development"])
    protocol = dict(dataset="refcoco", manifest="audit", engineering=True)
    monkeypatch.setattr(smoke, "checkpoint_spec", lambda *_a, **_kw: (protocol,))
    with pytest.raises(ValueError, match="checkpoint"):
        smoke._load(args, None, "C", "teacher", "audit")


@pytest.mark.parametrize("arm,connector,precision", [("C", "mlp", "auto"), ("D", "gated", "legacy")])
def test_offline_smoke_cli(weights, tmp_path, monkeypatch, arm, connector, precision):
    model, tok, *_ = _example(weights, connector)
    processor = SimpleNamespace(tokenizer=tok, chat_options={})
    root = tmp_path/"data"
    root.mkdir()
    (root/"audit.json").write_text("{}")
    audit = smoke.digest(root/"audit.json")
    monkeypatch.setattr(smoke, "load_manifest", lambda *_: [_row()])
    image = torch.randn(3, 518, 518, generator=torch.Generator().manual_seed(71))
    monkeypatch.setattr(smoke, "pixels", lambda *_: image)
    modes = []

    def spec(args, seed, name, teacher, *, update):
        assert name == arm and seed == 42 and update == 128 and teacher == smoke.digest(weights[0])
        return model.config, weights[1], {}, 128, dict(dataset="refcoco", manifest=audit, engineering=False)

    def restore(spec, device, *, precision):
        assert device.type == "cpu"
        modes.append(precision)
        return model, processor

    monkeypatch.setattr(smoke, "checkpoint_spec", spec)
    monkeypatch.setattr(smoke, "restore", restore)
    smoke.main([*_args(tmp_path), "--arms", arm, "--trainable-precision", precision, "--budgets", "72", "16",
                "--prompt-width", "48"])
    assert modes == [precision]
    folder = tmp_path/"out"
    report = json.loads((folder/"report.json").read_text())
    assert report["passed"] and report["ranks"] == 1 and report["unique_pairs"] == 1
    assert report["precision"] == precision and report["status"] == "diagnostic"
    for k in (72, 16):
        cell = report["results"][f"{arm}/{k}"]
        assert cell["parity"]["recipients"] == 2 and cell["exact_generation"]
        assert cell["checkpoint_sha256"] == smoke.digest(weights[1])
        assert cell["margin_within_atol"] is None
        assert all(row["recipients_per_s"] > 0 for row in cell["throughput"].values())
    for path in folder.iterdir():
        public = path.read_text()
        for forbidden in (str(tmp_path), "red bus", "blue car", '"text"', '"tokens"', '"image_id"', '"box"'):
            assert forbidden not in public


def test_emits_aggregate_before_rejecting_text_drift(weights, tmp_path, monkeypatch):
    model, tok, *_ = _example(weights, "mlp")
    processor = SimpleNamespace(tokenizer=tok, chat_options={})
    root = tmp_path/"data"
    root.mkdir()
    (root/"audit.json").write_text("{}")
    monkeypatch.setattr(smoke, "load_manifest", lambda *_: [_row()])
    monkeypatch.setattr(smoke, "pixels", lambda *_: torch.zeros(3, 518, 518))
    monkeypatch.setattr(smoke, "_load", lambda *_: (model, processor, dict(checkpoint_sha256="1"*64)))
    original = smoke.decode_and_margin

    def change_text(*args, **kwargs):
        result = original(*args, **kwargs)
        result[0]["text"] += " "
        return result

    monkeypatch.setattr(smoke, "decode_and_margin", change_text)
    with pytest.raises(ValueError, match="parity check failed"):
        smoke.main(_args(tmp_path))
    report = json.loads((tmp_path/"out"/"report.json").read_text())
    assert not report["passed"]
    cell = report["results"]["C/72"]
    assert not cell["exact_generation"]
    assert cell["parity"]["text_mismatches"] == 1
    assert cell["parity"]["token_mismatches"] == cell["parity"]["iou_mismatches"] == 0


@pytest.mark.parametrize("alias", ["qwen3-4b-instruct-2507", "nemotron3-nano-30b-a3b-bf16"])
def test_reject_bounded_decoder_before_batched_restore(alias, tmp_path, monkeypatch):
    from textaware.config import LLM_NAMES
    args = smoke.parse([*_args(tmp_path), "--split", "engineering"])
    protocol = dict(dataset="refcoco", manifest="audit", engineering=True, llm_model_name=LLM_NAMES[alias])
    monkeypatch.setattr(smoke, "checkpoint_spec", lambda *_a, **_kw: (protocol,))
    monkeypatch.setattr(smoke, "restore", lambda *_a, **_kw: pytest.fail("unexpected restore"))
    with pytest.raises(ValueError, match="one-image"):
        smoke._load(args, None, "C", "teacher", "audit")
