"""Offline reporting tests using invented aggregate values and published #68 tables."""
import copy
import csv
import json
import math

import pytest
from matplotlib.figure import Figure
from PIL import Image

from tools import report_refcoco_replication as report


@pytest.fixture
def audit():
    # Percentage-point values differ by seed, control and connector.
    data = copy.deepcopy(report.SCOPE)
    data.update(means={}, controls={}, contrasts={}, gated_contrasts={}, scalar_shadow={}, protocols={},
                primary_positive=False, independent_row_pins=False, private="PRIVATE_SENTINEL")
    for j, k in enumerate(("checkpoints", "row_sha256")):
        data[k] = {tag: f"{100*j+i:064x}" for i, tag in enumerate(report.TAGS)}
    for fam in ("mlp", "gated"):
        data["protocols"][fam] = dict(parallel_score=True, scalar_shadow=fam == "mlp",
                                     reuse_vision=fam == "mlp", batch_size=3, prompt_width=128, private="SECRET")
    for seed, diff in (("42", 1), ("43", -2)):
        for arm, value in zip("ACXBD", (12, 12+diff, 10, 4, 6), strict=True):
            tag = seed+"-"+arm
            swap = dict(A=0, C=diff, X=-.5, B=0, D=1)[arm]
            scores = (value, value-swap, 9, 9-int(arm=="C")*2, 8 if arm in "BD" else 0)
            data["means"][tag] = {name: {"correct": v/100, "private": "SECRET"}
                                  for name, v in zip(report.CONDITIONS, scores, strict=True)}
            if arm in "ACX":
                data["scalar_shadow"][tag] = {
                    k: dict(recipients=8, tokens=2, box=1, correct=1, abs_iou=.75)
                    for k in ("matched", "swapped")}
        data["controls"][seed] = dict(donor_swap_pp=-.5, C_minus_X_swap_pp=diff+.5, C_raster_swap_pp=2.)
        for name, delta in (("C-A", diff), ("C-swap", diff), ("D-B", 2.), ("D-swap", 1.)):
            family = "contrasts" if name.startswith("C") else "gated_contrasts"
            data[family][seed+"/"+name] = dict(delta_pp=delta, ci95_pp=[delta-.3, delta+.4],
                                                adjusted_pp=[delta-.6, delta+.7], planned_images_5pp=200)
    return data


def _save(path, obj):
    path.write_text(json.dumps(obj))
    return path


def _csv(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def test_published_reference_preserves_independent_rounding():
    cuda = report._cuda(report.REFERENCE)
    report._check_table(cuda, .0250001)
    assert cuda["effects"]["42/C-A"] == [-3.64, -4.67, -2.63, -4.97, -2.36]
    assert cuda["effects"]["42/D-B"][0] == 5.48
    assert cuda["accuracy"]["42-D"]["matched"]-cuda["accuracy"]["42-B"]["matched"] == pytest.approx(5.47)
    assert cuda["accuracy"]["43-X"]["swapped_raster"] == 6.17
    assert cuda["accuracy"]["42-B"]["text_only"] == 5.11
    assert cuda["controls"]["43"]["C_minus_X_swap_pp"] == -.12


def test_cli_and_public_replot(audit, tmp_path, monkeypatch):
    src = _save(tmp_path/"verified.json", audit)
    out, copy_dir = tmp_path/"out", tmp_path/"replot"
    save = Figure.savefig

    def checked_save(fig, dest, **kwargs):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        FigureCanvasAgg(fig).draw()
        renderer = fig.canvas.get_renderer()
        boxes = []
        for label in [*fig.texts, *(t for ax in fig.axes for t in [*ax.texts, *ax.get_xticklabels()]
                                  if t.get_text() and ax.get_xlim()[0] <= t.get_position()[0] <= ax.get_xlim()[1])]:
            box = label.get_window_extent(renderer)
            assert not any(box.overlaps(prev) for prev in boxes), label.get_text()
            boxes.append(box)
            x0, y0, x1, y1 = box.extents
            assert 0 <= x0 < x1 <= fig.bbox.width and 0 <= y0 < y1 <= fig.bbox.height
        text = " ".join(t.get_text() for t in fig.texts)
        assert "CUDA" in text and "TPU" in text and "96 comparisons" in text and "12 correctness" in text
        return save(fig, dest, **kwargs)

    monkeypatch.setattr(Figure, "savefig", checked_save)
    assert report.main(["--audit", str(src), "--output", str(out)]) == 0
    names = {"summary.json", "aggregate.json", "accuracy.csv", "effects.csv", "controls.csv", "shadow.csv",
             "comparison.png", "comparison.pdf"}
    assert {p.name for p in out.iterdir()} == names
    assert (out/"comparison.pdf").read_bytes().startswith(b"%PDF-")
    with Image.open(out/"comparison.png") as pic:
        assert pic.size == (2560, 1600)
        assert pic.getextrema()[0][0] < 50
    rows = _csv(out/"effects.csv")
    assert len(rows) == 16 and {r["source"] for r in rows} == {"cuda_reported", "tpu_measured"}
    assert rows[0]["lo9875_pp"] == "-4.97"
    assert rows[8]["contrast"] == "C-A" and rows[8]["seed"] == "42"
    assert rows[8]["delta_pp"] == "1" and rows[8]["lo95_pp"] == "0.7" and rows[8]["hi9875_pp"] == "1.7"
    assert len(_csv(out/"accuracy.csv")) == 20 and len(_csv(out/"shadow.csv")) == 12
    assert len(_csv(out/"controls.csv")) == 4
    scalars = json.loads((out/"summary.json").read_text())
    assert all(type(v) in (int, float) and math.isfinite(v) for v in scalars.values())
    assert scalars["cuda_reported/effects/43/D-swap/delta_pp"] == -.20
    assert scalars["tpu_measured/accuracy/43-C/matched_pct"] == 10
    assert scalars["tpu_measured/controls/43/C_minus_X_swap_pp"] == -1.5
    assert scalars["tpu_measured/shadow/all/recipients"] == 96
    assert scalars["tpu_measured/shadow/all/sequence_disagreements"] == 24
    assert scalars["tpu_measured/primary_positive"] == 0
    assert report.main(["--replot", str(out/"aggregate.json"), "--output", str(copy_dir)]) == 0
    for name in names:
        blob = (out/name).read_bytes()
        assert b"PRIVATE_SENTINEL" not in blob and b"SECRET" not in blob
        assert blob == (copy_dir/name).read_bytes()
    assert "row_sha256" not in (out/"aggregate.json").read_text()
    with pytest.raises(FileExistsError):
        report.report(src, out)
    with pytest.raises(KeyError):
        report.report(out/"aggregate.json", tmp_path/"bad")


def test_missing_shadow_is_not_zero_disagreement(audit, tmp_path):
    audit["protocols"]["mlp"]["scalar_shadow"] = False
    audit["scalar_shadow"] = {}
    core = report._aggregate(audit)
    values = report._tables(tmp_path, dict(zip(report.PLATFORMS, [report._cuda(report.REFERENCE),
                                                                  report._tpu(core)])), core)
    assert values["tpu_measured/shadow/fits"] == 0
    assert "tpu_measured/shadow/all/correctness_disagreements" not in values and _csv(tmp_path/"shadow.csv") == []


@pytest.mark.parametrize("keys,value", [
    (("status",), "restricted_diagnostic"), (("split",), "val"), (("limit",), 1538), (("images",), 1537),
    (("pairs",), 1), (("rows",), 506799), (("budget",), 16), (("update",), 2000), (("official_cuda_rows",), True),
    (("primary_positive",), True), (("paired_only",), 1), (("checkpoint_bytes_verified",), False),
    (("bootstrap", "draws"), 9999), (("bootstrap", "family"), 8), (("bootstrap", "unit"), "pair"),
    (("protocols", "gated", "prompt_width"), 64), (("protocols", "mlp", "scalar_shadow"), False),
    (("protocols", "mlp", "parallel_score"), 0), (("protocols", "mlp", "reuse_vision"), "PRIVATE"),
    (("contrasts", "43/C-A", "delta_pp"), 2), (("contrasts", "42/C-swap", "adjusted_pp"), [1., 1.5]),
    (("gated_contrasts", "43/D-B", "ci95_pp"), [1., float("nan")]),
    (("gated_contrasts", "43/D-swap", "ci95_pp"), [.1]), (("controls", "43", "C_minus_X_swap_pp"), 99.),
    (("means", "42-A", "swapped", "correct"), .5), (("means", "43-D", "text_only", "correct"), 1.01),
    (("means", "42-X", "matched", "correct"), False), (("scalar_shadow", "42-X", "swapped", "tokens"), 0),
    (("scalar_shadow", "43-C", "matched", "recipients"), 9), (("row_sha256", "42-X"), "invalid"),
    (("checkpoints", "42-B"), "0"*64),
])
def test_invalid_audit_never_publishes(audit, tmp_path, keys, value):
    target = audit
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = value
    with pytest.raises(ValueError):
        report.report(_save(tmp_path/"audit", audit), tmp_path/"out")
    assert not (tmp_path/"out").exists()


def test_error_preserves_privacy_and_no_partial_output(audit, tmp_path, monkeypatch, capsys):
    src = _save(tmp_path/"private", audit)
    out = tmp_path/"out"
    ref = tmp_path/"changed.md"
    ref.write_text(report.REFERENCE.read_text().replace("13.98%", "12.99%"))
    with pytest.raises(SystemExit, match="2"):
        report.main(["--audit", str(src), "--output", str(out), "--reference", str(ref)])
    assert str(tmp_path) not in capsys.readouterr().err and not out.exists()

    def fail(*args):
        raise RuntimeError("interrupted render")
    monkeypatch.setattr(report, "_figure", fail)
    with pytest.raises(RuntimeError):
        report.report(src, out)
    assert not out.exists()
    src.write_text('{"private": 1, "private": 2}')
    with pytest.raises(ValueError):
        report.report(src, out)


def test_positive_primary_uses_unrounded_bounds(audit):
    audit["primary_positive"] = True
    audit["means"]["43-C"]["matched"]["correct"] = .13
    audit["controls"]["43"]["C_minus_X_swap_pp"] = 1.5
    for name in ("C-A", "C-swap"):
        audit["contrasts"]["43/"+name] = dict(delta_pp=1., ci95_pp=[.2, 1.1], adjusted_pp=[.0001, 1.4])
    agg = report._aggregate(audit)
    report._check_table(report._tpu(agg), 1e-9)
    assert agg["primary_positive"] is True
    audit["contrasts"]["43/C-A"]["adjusted_pp"][0] = 0.
    with pytest.raises(ValueError):
        report._aggregate(audit)


def test_reference_uses_same_frozen_cuda_source_as_pilot():
    from tools import report_refcoco_pilot
    assert report.REFERENCE == report_refcoco_pilot.SOURCE
    assert report.REFERENCE.parent.name == report_refcoco_pilot.REPORT_COMMIT[:7]
