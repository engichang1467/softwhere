"""Synthetic writer-contract and publication checks. No text, images or model imports."""
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from tools import textaware_pilot_report as report


@pytest.fixture
def root(monkeypatch):
    with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as folder:
        monkeypatch.setenv("MPLCONFIGDIR", str(Path(folder) / "mpl"))
        yield Path(folder)


def protocol(seed):
    return dict(report.FIXED, manifest="a"*64, study_id=str(seed)*16, seed=seed, examples=558000,
                max_seq_len=512, variant="v10", aggregation="max", cross_attn_every_n_layers=4,
                xattn_heads=8, xattn_head_dim=64)


def record(arm, step, seed=42):
    # The large pre-window difference makes a 96:127 or all-steps average visibly wrong.
    late = step >= 97
    offset = (step-96)/100 if late else 5
    shift = offset if arm == "C" else (-.05 if arm == "D" else 0.)
    ce = 3. + shift + (seed-42)*.1
    kl = (1. - step/1000) if arm == "S" else .4 + (shift/2 if late else 0)
    ms = 500. if arm == "S" else 20_000.
    row = {"train/step": step, "perf/step_ms": ms, "perf/imgs_per_sec": 256000/ms, "train/spatial_kl": kl}
    if arm == "S":
        return row
    rate = ((1-step/60)*1e-8+step/60*1e-4 if step <= 60 else
            1e-6+99e-6*math.cos(math.pi*(step-60)/3880)**2)
    gated = arm in ("B", "D")
    row.update({"train/ce_loss": ce, "train/loss": ce+kl, "train/diversity_loss": .75,
                "train/grad_norm": 2. if step == 1 else .5, "train/text_length": 75.+step/256,
                "train/decoder_length": 512. if gated else 583., "train/visual_length": 72,
                "train/lr": rate, "train/trainable_parameters": 101 if arm in ("C", "D") else 100})
    if gated:
        for i in range(0, 28, 4):
            row[f"train/gates/attn_layer_{i}"] = math.tanh(step*1e-5/(i+1))
            row[f"train/gates/ff_layer_{i}"] = 0.001
    if step == 1 or step % 32 == 0:
        row["probe/answer_head_grad"] = 1e-10 if gated else .02
        if arm in ("C", "D"):
            row["probe/answer_question_grad"] = .004
        if gated:
            row["probe/attention_gate"] = step*1e-5
    return row


def populate(root):
    for seed in (42, 43):
        folder = root / f"seed-{seed}"
        folder.mkdir()
        (folder / "protocol.json").write_text(json.dumps(protocol(seed)))
        for arm in "SACBD":
            name = folder / ("distill.jsonl" if arm == "S" else f"seed-{seed}-{arm}/metrics.jsonl")
            name.parent.mkdir(exist_ok=True)
            length = 600 if arm == "S" else 128
            name.write_text("".join(json.dumps(record(arm, i, seed))+"\n" for i in range(1, length+1)))


def test_pooled_window_and_diagnostics(root):
    populate(root)
    d = report.analyze(root, check_answer_every=32)
    assert {k: len(d[k]) for k in report.TABLES} == dict(training=10, updates=2224, contrasts=4,
                                                         gates=4*128*7, probes=40)
    assert [r["arm"] for r in d["training"]] == list("SACBDSDBCA")
    for row in d["contrasts"]:
        assert (row["first"], row["last"], row["updates"]) == (97, 128, 32)
        expected = .165 if row["contrast"] == "C-A" else -.05
        assert row["contrast"] in ("C-A", "D-B")
        assert row["ce_nats"] == pytest.approx(expected)
        assert row["kl_nats"] == pytest.approx(expected/2)
        assert row["objective"] == pytest.approx(expected*1.5)
    for row in d["training"]:
        if row["arm"] == "S":
            assert row["exposures"] == 153600 and row["first_in_window"] == 569
            assert row["final32_kl_nats"] == pytest.approx(.4155)
            assert "final32_ce_nats" not in row
        else:
            assert row["exposures"] == 32768 and row["above_clip_updates"] == 1
            assert row["probes"] == 5 and row["mean_step_s"] == 20
            assert ("min_question_grad" in row) == (row["arm"] in "CD")
            assert ("min_probe_gate" in row) == (row["arm"] in "BD")
    assert all(x["head_grad"] == 1e-10 for x in d["probes"] if x["arm"] in "BD")
    assert "a"*64 not in json.dumps(d, allow_nan=False)


@pytest.mark.parametrize("arm,step,key,value", [
    ("S", 1, "perf/step_ms", float("nan")),
    ("A", 1, "train/step", True),
    ("A", 3, "train/loss", 0.1),
    ("S", 7, "perf/imgs_per_sec", 1.),
    ("B", 2, "train/gates/ff_layer_0", 2.0),
    ("B", 2, "train/gates/ff_layer_24", None),
    ("D", 32, "probe/answer_question_grad", 0.),
    ("D", 32, "probe/attention_gate", .1),
    ("A", 1, "probe/answer_head_grad", None),
    ("A", 32, "probe/answer_question_grad", .002),
    ("C", 31, "probe/answer_head_grad", 1.),
    ("C", 60, "train/lr", 1e-8),
    ("A", 1, "train/decoder_length", 512),
    ("B", 2, "train/visual_length", 71),
    ("C", 32, "train/grad_norm", float("inf")),
    ("S", 1, "unapproved", "sensitive_sentinel"),
])
def test_reject_invalid_rows(arm, step, key, value):
    row = record(arm, step)
    if value is None:
        del row[key]
    else:
        row[key] = value
    with pytest.raises(ValueError) as error:
        report._row(row, 42, arm, step, protocol(42), 32)
    assert "sensitive_sentinel" not in str(error.value)


@pytest.mark.parametrize("mutation", ("short", "duplicate", "torn", "reordered", "extra", "repeated_key"))
def test_no_repair_of_bad_history(root, mutation):
    rows = [json.dumps(record("S", i))+"\n" for i in range(1, 601)]
    if mutation == "short":
        rows.pop()
    elif mutation == "duplicate":
        rows[344] = rows[343]
    elif mutation == "torn":
        rows[-1] = rows[-1].rstrip()
    elif mutation == "reordered":
        rows[0], rows[1] = rows[1], rows[0]
    elif mutation == "extra":
        rows.append(rows[-1])
    else:
        rows[0] = '{"train/step": 1,' + rows[0][1:]
    (root / "distill.jsonl").write_text("".join(rows))
    with pytest.raises(ValueError):
        report._read(root, 42, "S", protocol(42), 32)


def test_protocol_matching_and_cadence(root):
    populate(root)
    f = root / "seed-43" / "protocol.json"
    for change in (dict(effective_batch=128), dict(seed=42), dict(manifest="b"*64), dict(study_id="42"*16),
                   dict(max_seq_len=256), dict(max_steps=128), dict(extra_field=2)):
        f.write_text(json.dumps(dict(protocol(43), **change)))
        with pytest.raises(ValueError):
            report.analyze(root, check_answer_every=32)
    f.write_text(json.dumps(protocol(43)))
    for cadence in (0, True, 16, 129):
        with pytest.raises(ValueError):
            report.analyze(root, check_answer_every=cadence)
    f = root / "seed-43" / "seed-43-D" / "metrics.jsonl"
    lines = f.read_text().splitlines()
    lines[97] = json.dumps({**json.loads(lines[97]), "train/text_length": 80.})
    f.write_text("\n".join(lines)+"\n")
    with pytest.raises(ValueError, match="caption lengths"):
        report.render(root, root/"reports", check_answer_every=32)
    assert not (root/"reports").exists()


def test_end_to_end_public_files(root, capsys):
    populate(root)
    dest = root / "report"
    report.main([str(root), str(dest), "--check-answer-every", "32", "--allowance-pct", "20"])
    summary = json.loads((dest / "summary.json").read_text())
    assert json.loads(capsys.readouterr().out) == summary["contrasts"]
    assert len(summary["training"]) == 10
    assert summary["projection"]["planned_hours"] == pytest.approx((2*600*.5+8*2000*20)*1.2/3600)
    for key, expected in {"updates": 2224, "contrasts": 4, "training": 10, "gates": 3584, "probes": 40}.items():
        with (dest / f"{key}.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == expected
    assert {f.stem for f in dest.glob("*.png")} == {
        "distillation", "alignment", "optimization", "gates", "probes", "paired"}
    for f in dest.iterdir():
        raw = f.read_bytes()
        assert str(root).encode() not in raw and b"a"*64 not in raw and b"42"*16 not in raw
        if f.suffix == ".png":
            assert raw.startswith(b"\x89PNG") and len(raw) > 10_000
    assert (dest/"pilot.pdf").read_bytes().startswith(b"%PDF-")
    with pytest.raises(FileExistsError):
        report.render(root, dest, check_answer_every=32)


def test_bfloat_gate_precision_and_tiny_probes():
    row = record("B", 128)
    # Representable BF16 input whose rounded BF16 tanh equals the input itself.
    row["probe/attention_gate"] = row["train/gates/attn_layer_0"] = 2**-7
    row["probe/answer_head_grad"] = 1e-15
    _, answer, _ = report._row(row, 42, "B", 128, protocol(42), 32)
    assert answer["head_grad"] == 1e-15
    row["train/gates/attn_layer_0"] *= .99
    with pytest.raises(ValueError, match="Probe disagrees"):
        report._row(row, 42, "B", 128, protocol(42), 32)


def test_reject_gate_omission_and_nonfinite_projection(root):
    populate(root)
    for pct in (-1, True, math.inf, math.nan):
        with pytest.raises(ValueError, match="allowance"):
            report.render(root, root/"out", check_answer_every=32, allowance_pct=pct)
    path = root/"seed-43"/"seed-43-B"/"metrics.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    for row in rows:
        del row["train/gates/attn_layer_24"]
        del row["train/gates/ff_layer_24"]
    path.write_text("".join(json.dumps(row)+"\n" for row in rows))
    with pytest.raises(ValueError, match="Wrong keys"):
        report.analyze(root, check_answer_every=32)
