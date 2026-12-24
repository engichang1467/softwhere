"""Synthetic CPU-only log fixtures. No training, checkpoints or network calls."""

import hashlib
import json
import math
import re
from pathlib import Path

import pytest

from tools import report_refcoco_tpu as m


def _config(scope, seed, arm):
    gated = arm in "BD"
    shared = dict(connector_type="gated" if gated else "mlp",
                  selection_mode="question_aware" if arm in "CXD" else "image_only",
                  cross_attn_every_n_layers=4, trainable_precision="fp32",
                  softwhere_variant="v10", softwhere_agg="max")
    args = dict(**shared, arm=arm, seed=seed, llm="qwen3", dataset="refcoco", device="tpu",
                fixed_padding=True, engineering=scope != "pilot", resampler="softwhere", nms_min_dist=2,
                head_digest=hashlib.sha256(f"{scope}/{seed}".encode()).hexdigest(),
                batch_size=4 if scope == "small" else 8, grad_acc_steps=32 if scope == "pilot" else 1,
                max_steps=2000 if scope == "pilot" else 128, distill_steps=600 if scope == "pilot" else 2,
                warmup_ratio=.03, weight_decay=0., max_grad_norm=1., lr=.0001,
                check_answer_every=32, stop_after_updates=128, max_seq_len=128, diversity_loss_weight=0.,
                data_dir="PRIVATE_DIRECTORY", wandb_id="PRIVATE_RUN")
    model = dict(**shared, softwhere_topk_patches=72, softwhere_nms_min_dist=2, num_foveal_tokens=4,
                 image_size=518, vision_grid_size=37, llm_model_name="Qwen/Qwen3-1.7B",
                 llm_revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
                 vision_model_name="vit_base_patch14_reg4_dinov2.lvd142m")
    return dict(args=args, model_config=model)


def _history(scope, seed, arm, count):
    cfg = _config(scope, seed, arm)["args"]
    rows = []
    for i in range(1, count+1):
        ms = 10000 if i <= 5 else 1000 + 1000*(i % 2)
        batch = cfg["batch_size"] * cfg["grad_acc_steps"]
        r = {"train/step": i, "train/spatial_kl": .1 + .1/i, "perf/step_ms": ms,
             "perf/imgs_per_sec": 1000*batch/ms}
        if arm != "S":
            ce = 3 - i/100
            r.update({"train/ce_loss": ce, "train/loss": ce+r["train/spatial_kl"],
                      "train/diversity_loss": 1, "train/text_length": 65,
                      "train/decoder_length": 128 if arm in "BD" else 199,
                      "train/visual_length": 72, "train/grad_norm": 1.2 if i % 2 else 1,
                      "train/trainable_parameters": 265937022 if arm in "BD" else 7377008,
                      "train/lr": m._lr(i, cfg["max_steps"])})
            if i in (1, 128):
                r[m.DELTA] = .01
            if arm in "BD":
                for j in range(0, 28, 4):
                    r[f"train/gates/attn_layer_{j}"] = math.tanh((j+1)*i*1e-5)
                    r[f"train/gates/ff_layer_{j}"] = math.tanh((25-j)*i*2e-5)
            if i == 1 or i % 32 == 0:
                r["probe/answer_head_grad"] = .3
                if arm in "CXD":
                    r["probe/answer_question_grad"] = .02
                if arm in "BD":
                    r["probe/attention_gate"] = 25*i*1e-5
        rows.append(r)
    return rows


def _write(root, scope, seed, arm, count):
    folder = root / scope / f"seed-{seed}"
    path = folder / "distill.jsonl"
    if arm != "S":
        folder /= f"seed-{seed}-{arm}"
        path = folder / "metrics.jsonl"
    folder.mkdir(exist_ok=True, parents=True)
    if arm != "S":
        (folder / "config.json").write_text(json.dumps(_config(scope, seed, arm)))
    path.write_text("".join(json.dumps(r) + "\n" for r in _history(scope, seed, arm, count)))
    return path


def _all(root):
    for seed in (42, 43):
        _write(root, "pilot", seed, "S", 600)
        for arm in ("A", "C", "X", "B", "D"):
            _write(root, "pilot", seed, arm, 128)
    for scope in ("eng", "small"):
        _write(root, scope, 42, "S", 2)
        _write(root, scope, 42, "C", 128)


def test_complete_and_separate_timelines(tmp_path):
    _all(tmp_path)
    d = m.collect(tmp_path, require_complete=True)
    assert len(d["summary"]) == 16 and d["complete"]
    arm = d["summary"]["pilot/43/D"]
    assert arm["updates"] == 128 and arm["horizon"] == 2000
    assert arm["exposures"] == 128*256 and arm["tail_n"] == 32
    assert arm["mean_ce"] == pytest.approx(3 - 112.5/100)
    assert arm["clipped_pct"] == 50 and arm["probe_count"] == 5
    assert arm["step_p50_ms"] == 1000 and arm["timed_updates"] == 123
    assert arm["tracker_examples_s"] == pytest.approx(256*123 / (62 + 61*2))
    assert arm["attn_end_layer"] == 24 and arm["ff_end_layer"] == 0
    assert arm["attn_end_tanh"] == pytest.approx(math.tanh(.032))
    assert arm["attention_gate_min"] == pytest.approx(.00025)
    assert "answer_question_grad_min" in d["summary"]["pilot/43/X"]
    assert "answer_question_grad_min" not in d["summary"]["pilot/42/B"]
    assert d["summary"]["eng/42/C"]["horizon"] == 128
    assert d["summary"]["small/42/C"]["batch"] == 4
    assert "mean_ce" not in d["summary"]["eng/42/S"]
    assert m._lr(1, 128) == pytest.approx(.00003334)
    assert m._lr(60, 2000) == pytest.approx(.0001)
    assert m._lr(128, 128) == pytest.approx(1e-6)
    assert all(type(v) in (float, int) for v in m.wandb_summary(d).values())


def test_partial_distillation_then_alignment(tmp_path):
    _write(tmp_path, "pilot", 42, "S", 10)
    d = m.collect(tmp_path)
    assert not d["complete"] and d["summary"]["pilot/42/S"]["state"] == "partial"
    assert d["summary"]["small/42/C"]["state"] == "missing"
    assert "mean_ce" not in d["summary"]["pilot/42/A"]
    with pytest.raises(ValueError, match="Incomplete"):
        m.collect(tmp_path, require_complete=True)
    _write(tmp_path, "pilot", 42, "A", 4)
    with pytest.raises(ValueError, match="distillation"):
        m.collect(tmp_path)
    _write(tmp_path, "pilot", 42, "S", 600)
    a = m.collect(tmp_path)["summary"]["pilot/42/A"]
    assert a["tail_n"] == 4 and "step_p50_ms" not in a
    assert a["state"] == "partial" and "endpoint_delta_l2" not in a


@pytest.mark.parametrize("key,value", [
    ("device", "cuda"), ("engineering", False), ("trainable_precision", "bf16"),
    ("arm", "A"), ("selection_mode", "image_only"), ("seed", 43), ("grad_acc_steps", 2),
    ("max_steps", 2000), ("head_digest", "bad"), ("nms_min_dist", 1)])
def test_wrong_config(tmp_path, key, value):
    _write(tmp_path, "eng", 42, "S", 2)
    path = _write(tmp_path, "eng", 42, "C", 8).with_name("config.json")
    d = json.loads(path.read_bytes())
    d["args"][key] = value
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        m.collect(tmp_path)


@pytest.mark.parametrize("step,key,value", [
    (1, "train/step", True), (2, "train/step", 1), (2, "train/grad_norm", math.nan),
    (1, "train/parameter_delta_l2", 0), (32, "probe/attention_gate", .6),
    (32, "probe/answer_head_grad", 0.), (32, "probe/answer_question_grad", None),
    (1, "train/gates/attn_layer_4", None), (4, "train/gates/ff_layer_24", 2),
    (2, "probe/answer_question_grad", 1.), (6, "train/loss", .1), (1, "train/lr", .0001),
    (3, "perf/imgs_per_sec", 123.), (5, "train/decoder_length", 199), (6, "private_id", 101)])
def test_tampered_update(step, key, value):
    rows = _history("pilot", 42, "D", 32)
    if value is None:
        rows[step-1].pop(key)
    else:
        rows[step-1][key] = value
    cfg = m._config(json.dumps(_config("pilot", 42, "D")), "pilot", 42, "D")
    with pytest.raises(ValueError):
        m._validate(rows, "D", 256, cfg)


def test_selector_and_torn_records(tmp_path):
    _write(tmp_path, "pilot", 42, "S", 600)
    _write(tmp_path, "pilot", 42, "A", 3)
    path = _write(tmp_path, "pilot", 42, "C", 8).with_name("config.json")
    cfg = json.loads(path.read_bytes())
    cfg["args"]["head_digest"] = "b"*64
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="selector"):
        m.collect(tmp_path)
    with pytest.raises(ValueError, match="Torn"):
        m._lines(b'{"train/step":1}')
    with pytest.raises(ValueError, match="duplicate"):
        m._lines(b'{"train/step":1,"train/step":1}\n')


def test_optional_receipts(tmp_path):
    root = tmp_path / "runs"
    _write(root, "eng", 42, "S", 2)
    _write(root, "eng", 42, "C", 128)
    a, b = tmp_path/"observed.json", tmp_path/"expected.json"
    receipts = {"eng/42/C/128": "a"*64, "eng/42/S/2": "b"*64}
    for file in a, b:
        file.write_text(json.dumps(receipts))
    def collect():
        return m.collect(root, scopes=["eng"], checkpoint_digests=a, expected_digests=b, require_complete=True)
    assert collect()["summary"]["eng/42/C"]["endpoint_digest_matched"]
    with pytest.raises(ValueError, match="together"):
        m.collect(root, checkpoint_digests=a)
    with pytest.raises(ValueError, match="distinct"):
        m.collect(root, checkpoint_digests=a, expected_digests=a)
    b.write_text(json.dumps({"eng/42/C/128": "f"*64}))
    with pytest.raises(ValueError, match="mismatch"):
        collect()
    for invalid in [{"eng/42/C/129": "a"*64}, {"eng/42/C/128":"bad"}, {"foreign/key": "a"*64}]:
        for file in a, b:
            file.write_text(json.dumps(invalid))
        with pytest.raises(ValueError):
            collect()
    with pytest.raises(ValueError, match="gate report"):
        m.collect(root, gate_audit=a)


def test_exclusive_cli_and_privacy(tmp_path, capsys):
    root, folder = tmp_path/"runs", tmp_path/"report"
    _write(root, "eng", 42, "S", 2)
    _write(root, "eng", 42, "C", 128)
    opts = ["--root", str(root), "--scopes", "eng", "--require-complete"]
    m.main([*opts, "--output", str(folder)])
    created = json.loads(capsys.readouterr().out)
    m.main([*opts, "--verify", str(folder)])
    checked = json.loads(capsys.readouterr().out)
    assert created["sha256sums_sha256"] == checked["sha256sums_sha256"]
    assert checked["histories_at_target"] == checked["pages"] == 2
    for p in folder.iterdir():
        assert b"PRIVATE_" not in p.read_bytes() and str(tmp_path).encode() not in p.read_bytes()
    with pytest.raises(FileExistsError):
        m.report(root, folder)
    with pytest.raises(ValueError, match="Unsafe"):
        m.report(root, root/"inside")
    (folder/"summary.csv").write_text("changed")
    with pytest.raises(ValueError, match="Changed"):
        m.report(root, folder, scopes=["eng"], verify=True)


def test_full_synthetic_render(tmp_path):
    _all(tmp_path)
    files = m._bundle(tmp_path, require_complete=True)
    assert len(re.findall(rb"/Type /Page\b", files["refcoco-tpu.pdf"])) == 8
    assert len([k for k in files if k.endswith(".png")]) == 8
    assert len(files["gates.csv"].splitlines()) == 1 + 128*4
    assert len(files["probes.csv"].splitlines()) == 1 + 5*12
    assert len(files["updates.csv"].splitlines()) == 1 + 2*600 + 2*2 + 12*128
