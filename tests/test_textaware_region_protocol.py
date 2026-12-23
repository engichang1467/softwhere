"""Guards for the isolated localized development pilot. No model downloads."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import pytest
import torch

from textaware import region_protocol as rp
from tools.train_textaware_regions import parser


def args(tmp_path, trial="LC"):
    for p in ("panels", "pilot/seed-42", "root", "captions", "cache"):
        (tmp_path / p).mkdir(parents=True, exist_ok=True)
    (tmp_path / "teacher").write_bytes(b"teacher")
    (tmp_path / "pilot/seed-42/selector.pt").write_bytes(b"selector")
    return parser().parse_args([
        "--pilot", str(tmp_path / "pilot"), "--panels", str(tmp_path / "panels"),
        "--captions", str(tmp_path / "captions"), "--root", str(tmp_path / "root"),
        "--cache-dir", str(tmp_path / "cache"), "--output", str(tmp_path / "training"),
        "--lookwhere-checkpoint", str(tmp_path / "teacher"), "--trial", trial, "--seed", "42",
        "--stop", "128"])


@pytest.mark.parametrize("trial", ["LA", "LC", "LX"])
def test_only_intervention_varies(monkeypatch, tmp_path, trial):
    opt = args(tmp_path, trial)
    signature = hashlib.sha256(b"selector").hexdigest()
    monkeypatch.setattr(rp, "pilot_spec", lambda *_: (None, None, dict(selector_sha256=signature), 8192, {}))
    first = rp.configuration(opt)
    assert first.dataset == "llava-pretrain" and not first.engineering
    assert first.arm == ("A" if trial == "LA" else "C")
    assert first.selection_mode == ("image_only" if trial == "LA" else "question_aware")
    assert first.connector_type == "mlp" and first.fixed_padding
    assert first.max_steps == 2000 and first.stop_after_updates == 128
    assert first.batch_size * first.grad_acc_steps == 256
    assert (first.lr, first.warmup_ratio, first.max_grad_norm) == (.0001, .03, 1.)
    assert first.resume == trial + "42"
    assert Path(first.selector_head) == opt.pilot / "seed-42/selector.pt"
    assert first.head_digest == signature
    plan = rp.RegionPlan(trial, opt.seed, opt.panels, opt.root)
    plan.validate_training(first)
    for change in (dict(dataset="refcoco"), dict(engineering=True), dict(seed=43),
                   dict(trial="LX" if trial != "LX" else "LC"), dict(arm="X"),
                   dict(batch_size=8), dict(grad_acc_steps=32), dict(fixed_padding=False)):
        with pytest.raises(ValueError, match="Mismatched localized"):
            plan.validate_training(argparse.Namespace(**{**vars(first), **change}))
    for wrong in [opt.pilot, opt.pilot / "seed-42", opt.root, opt.panels, tmp_path]:
        with pytest.raises(ValueError, match="disjoint"):
            rp.configuration(argparse.Namespace(**dict(vars(opt), output=wrong)))
    opt.stop = 2000
    with pytest.raises(ValueError):
        rp.configuration(opt)
    opt.stop = 1
    Path(first.selector_head).write_bytes(b"not the original head")
    with pytest.raises(ValueError, match="selector"):
        rp.configuration(opt)


def test_panel_integrity(monkeypatch, tmp_path):
    pins = []
    for name in rp.FIT:
        f = tmp_path / (name + ".jsonl")
        f.write_text(json.dumps({"name": name}) + "\n")
        pins.append((1, rp.digest(f)))
    monkeypatch.setattr(rp, "_FIT", pins)
    assert [q["name"] for q in rp.fit_rows(tmp_path)] == list(rp.FIT)
    f.write_text(f.read_text() * 2)
    with pytest.raises(ValueError):
        rp.fit_rows(tmp_path)


def test_rank_order(monkeypatch):
    ctx = argparse.Namespace(world_size=4, rank=0, device="cpu")
    keys = [(ix, 1) if ix % 4 == 3 else ix for ix in range(8192)]
    monkeypatch.setattr(rp, "all_reduce_sum", lambda x: x)
    with pytest.raises(ValueError, match="Repeated rank"):
        rp.bind_orders(keys, ctx)
    monkeypatch.setattr(rp, "all_reduce_sum", lambda x: x + torch.arange(4)[:, None])
    h = rp.bind_orders(keys, ctx)
    assert h == rp.bind_orders(keys + [123], ctx)
    keys[0] += 1
    assert h != rp.bind_orders(keys, ctx)
    with pytest.raises(ValueError):
        rp.bind_orders(keys[:-1], ctx)
    keys[3] = 3
    with pytest.raises(ValueError):
        rp.bind_orders(keys, ctx)


def test_trainable_only_state():
    layer = torch.nn.Linear(3, 4)
    layer.bias.requires_grad_(False)
    h = rp.initial_state(layer)
    layer.bias.data.zero_()
    assert h == rp.initial_state(layer)
    layer.weight.data.zero_()
    assert rp.initial_state(layer) != h
    layer.weight.data[1, 1] = float("nan")
    with pytest.raises(ValueError):
        rp.initial_state(layer)


def test_per_source_counters():
    acc = rp.RegionPlan.counters("cpu")
    for i in range(64):
        local = i % 4 == 3
        rp.RegionPlan.count(acc, {"labels": torch.tensor([[-100, 5, 6 if local else -100]])},
                            (i, 1) if local else i, torch.tensor((6 if local else 3) / 64),
                            torch.tensor((2 if local else 1) / 64))
    assert acc["region_answer_tokens"] == 128
    assert acc["caption_answer_tokens"] == 192
    for k, v in zip(("caption_ce", "region_ce", "caption_kl", "region_kl"), (3., 6., 1., 2.)):
        assert float(acc[k]) == pytest.approx(v)


def test_selector_is_the_only_changed_channel(tmp_path):
    b = {k: torch.tensor([[1, 2, 3]]) for k in ("input_ids", "selector_input_ids", "selector_attention_mask")}
    q = torch.tensor([[False, True, False]])
    b.update(question_mask=q, selector_question_mask=q)
    original = copy.deepcopy(b)
    plan = rp.RegionPlan("LC", 43, tmp_path, tmp_path)
    plan.prepare(b, (1, 1))
    b["selector_input_ids"][0, 1] += 1
    with pytest.raises(ValueError, match="Recipient"):
        plan.prepare(b, (1, 1))
    swap = rp.RegionPlan("LX", 43, tmp_path, tmp_path)
    swap.prepare(b, (1, 1))
    with pytest.raises(ValueError, match="Recipient"):
        swap.prepare(b, 2)
    rp.RegionPlan("LA", 43, tmp_path, tmp_path).prepare(b, (1, 1))
    assert set(b) == {"input_ids", "question_mask"}
    assert all(torch.equal(b[k], original[k]) for k in b)


@pytest.mark.parametrize("primary", (True, False))
def test_coordinate_save(monkeypatch, primary):
    called = []
    status = []
    ctx = argparse.Namespace(is_main=primary, device="cpu")
    monkeypatch.setattr(rp, "all_reduce_sum", lambda x: status.append(x.item()) or x)
    rp.coordinate_save(lambda: called.append(True), ctx)
    assert called == ([True] if primary else []) and status == [0]
    if primary:
        with pytest.raises(OSError):
            rp.coordinate_save(lambda: (_ for _ in ()).throw(OSError()), ctx)
        assert status == [0, 1]
    else:
        monkeypatch.setattr(rp, "all_reduce_sum", lambda x: x + 1)
        with pytest.raises(RuntimeError):
            rp.coordinate_save(lambda: called.append(True), ctx)
        assert called == []


def test_fit_exposure_verification(tmp_path):
    from tools.verify_textaware_region_fit import verify
    f = tmp_path / "fits" / "LC42"
    f.mkdir(parents=True)
    (f / "checkpoint_64.pt").write_bytes(b"demo")
    r = tmp_path / "receipts"
    r.mkdir()
    panel = tmp_path / "preflight"
    panel.mkdir()
    expected = dict(caption=[888], region=[122])
    (panel / "inputs.json").write_text(json.dumps(dict(
        seeds={"42": dict(supervised_by_update=expected, order_sha256="order")},
        inputs_sha256="afed0c9de2f5d24429a8396624c7363ed3c15a2dedafd3787eabab3cd04fd6f5")))
    data = b'{"train/caption_answer_tokens":888,"train/region_answer_tokens":122}\n'
    (f / "metrics.jsonl").write_bytes(data)
    row = dict(checkpoint_sha256=hashlib.sha256(b"demo").hexdigest(), tokens_sha256="tokens",
               metrics_sha256=hashlib.sha256(data).hexdigest(), updates=1, microbatches=64,
               pilot=dict(trial="LC", seed=42, order_sha256="order", init_sha256="init"),
               caption_answer_tokens=888, region_answer_tokens=122)
    (r / "LC42-1.json").write_text(json.dumps(row))
    verify(tmp_path, "LC42", 1)
    (r / "LX42-1.json").write_text(json.dumps(dict(row, tokens_sha256="oops")))
    with pytest.raises(ValueError, match="drift"):
        verify(tmp_path, "LC42", 1)
    (r / "LX42-1.json").write_text(json.dumps(dict(row, pilot=dict(row["pilot"], init_sha256="bad"))))
    with pytest.raises(ValueError, match="initializations"):
        verify(tmp_path, "LC42", 1)
    (f / "metrics.jsonl").write_bytes(data.replace(b"122", b"121"))
    with pytest.raises(ValueError, match="history"):
        verify(tmp_path, "LC42", 1)
    (f / "checkpoint_64.pt").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checkpoint"):
        verify(tmp_path, "LC42", 1)
