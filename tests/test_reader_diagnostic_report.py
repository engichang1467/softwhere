"""All inputs are invented. No reader, image files or historical receipts."""
from hashlib import sha256
import json

import numpy as np
from PIL import Image
import pytest

from textaware.refcoco import FORMAT
from tools import reader_diagnostic_report as report


def photo(number, size, *, shape=(100, 100), pair_count=1, disjoint=1):
    refs = [dict(box=[0, 0, 10, 10], text="private-canary") for _ in range(size)]
    pairs = [[2*i, 2*i+1] for i in range(min(size//2, pair_count))]
    for _, second in pairs[:disjoint]:
        refs[second]["box"] = [10, 0, 20, 10]  # touching means zero overlap
    return dict(image_id=1000-number, split="engineering", size=list(shape),
                expressions=refs, pairs=pairs)


def fake_panel():
    return report.panel_from_rows([photo(i, n) for i, n in enumerate((2, 4, 2, 1, 1))])


def generate(panel):
    for seed in (42, 43):
        for p, size in enumerate(panel.sizes):
            for e in range(size):
                for arm in "ABCDEFGH" if p in panel.donors else "AEFGH":
                    valid = arm != "H"
                    hit = (arm in "AC" and p % 2 == 0) or (arm == "D" and p == 1) or arm == "E"
                    token = f"synthetic-{seed}-{p}-{'A' if arm == 'C' else arm}"
                    yield dict(seed=seed, photo=p, expr=e, arm=arm,
                               donor=panel.donors[p] if arm in "BCD" else None,
                               valid=valid, correct=hit, iou=0.5 if hit else 0.25 if valid else 0.,
                               prediction=sha256(token.encode()).hexdigest(),
                               margin=float(p + (5 if arm == "A" else 0))
                               if (p, e) in panel.foils else None, latency_ms=float(10*p+e+1))


def test_exact_layout_position_and_foil_choice():
    rows = [photo(i, 3, shape=s) for i, s in enumerate(
        [(80, 40), (50, 50), (160, 80), (518, 518), (120, 60)])]
    rows[0]["pairs"] = [[1, 2], [0, 1], [0, 2]]
    panel = report.panel_from_rows(rows)
    assert panel.blocks == ((0, 2), (1, 3))
    assert panel.donors == {0: 2, 2: 0, 1: 3, 3: 1}
    assert panel.recorded == 7 and panel.disjoint == 6
    assert panel.multiple and panel.foils[0, 1] == 2 and panel.foils[0, 0] == 1
    rows[0]["pairs"].append([2, 1])
    with pytest.raises(ValueError, match="repeated"):
        report.panel_from_rows(rows)


def test_means_repetition_and_paired_resampling(tmp_path):
    panel = fake_panel()
    batch = list(generate(panel))
    parts = [tmp_path / f"rank{i}.jsonl" for i in range(4)]
    for i, path in enumerate(parts):
        report.write_receipt(path, reversed(batch[i::4]))
        assert path.stat().st_mode & 0o777 == 0o600
    r = report.summarize(panel, report.read_receipts(parts, panel))
    assert r == report.summarize(panel, report.read_receipts(parts[::-1], panel))
    assert r["readers"]["42"] == r["readers"]["43"]
    arms = r["readers"]["42"]["arms"]
    a = arms["A"]
    assert (a["photos"], a["expressions"], a["margin_expressions"]) == (5, 10, 6)
    assert a["expression_mean"]["accuracy_pct"] == 50
    assert a["photo_mean"]["accuracy_pct"] == 60
    assert a["expression_mean"]["iou_pct"] == 37.5
    assert a["latency_ms"] == pytest.approx(dict(p50=13.5, p95=36.5))
    assert a["repetition"] == dict(distinct_suffixes=5, duplicate_excess_pct=50,
                                    within_photo_pairs=8, identical_within_photo_pct=100,
                                    same_as_A_pct=100, same_as_foil_pct=100)
    assert arms["C"]["repetition"]["same_as_A_pct"] == 100
    assert arms["H"]["invalid"] == 10 and arms["H"]["margin_expressions"] == 6
    assert arms["H"]["expression_mean"]["iou_pct"] == 0
    effects = r["readers"]["42"]["effects"]
    assert effects["A-H"]["photo_mean"]["valid_pp"]["estimate"] == 100
    assert effects["F-E"]["photo_mean"]["accuracy_pp"]["estimate"] == -100
    assert effects["A-C"]["photo_mean"]["accuracy_pp"]["ci95"] == [0, 0]
    ab = effects["A-B"]
    assert (ab["unit"], ab["units"], ab["photos"], ab["expressions"]) == ("reciprocal_block", 2, 4, 9)
    # Exactly one winning photo per block. A broken pairing gives a nonconstant interval.
    assert ab["photo_mean"]["accuracy_pp"]["ci95"] == [50, 50]
    assert ab["expression_mean"]["accuracy_pp"]["estimate"] == pytest.approx(400/9)
    assert ab["expression_mean"]["accuracy_pp"]["ci95"] == pytest.approx([100/3, 200/3])
    assert ab["photo_mean"]["margin_nats"]["estimate"] == 5
    assert effects["A-B-C+D"]["photo_mean"]["accuracy_pp"]["estimate"] == 25
    assert effects["A-B-C+D"]["photo_mean"]["accuracy_pp"]["ci95"] == [0, 50]
    ids = np.random.Generator(np.random.PCG64(42)).integers(5, size=(10_000, 5))
    oracle = np.array([100, 0, 100, 0, 100])[ids].mean(1)
    assert effects["A-G"]["photo_mean"]["accuracy_pp"]["ci95"] == pytest.approx(
        np.quantile(oracle, [.025, .975]))
    assert 0 < effects["A-G"]["photo_mean"]["margin_nats"]["defined_draws"] < 10_000


def test_no_compatible_layouts_or_margins(tmp_path):
    panel = report.panel_from_rows([photo(i, 2, shape=(518, 200+i), disjoint=0) for i in range(4)])
    path = tmp_path / "empty-donors.jsonl"
    report.write_receipt(path, generate(panel))
    r = report.summarize(panel, report.read_receipts([path], panel))
    assert r["panel"]["donor_blocks"] == 0
    for seed in r["readers"].values():
        assert all(seed["arms"][a] is None for a in "BCD")
        assert seed["effects"]["A-B"]["photo_mean"]["accuracy_pp"] is None
        assert seed["effects"]["A-G"]["expression_mean"]["margin_nats"] is None
        assert seed["arms"]["A"]["photo_mean"]["margin_nats"] is None
        assert seed["arms"]["A"]["repetition"]["same_as_foil_pct"] is None
    json.dumps(r, allow_nan=False)
    report.export(r, tmp_path / "public")


@pytest.mark.parametrize("field,value", [
    ("seed", 42.0), ("seed", 44), ("photo", True), ("photo", -1), ("expr", 99),
    ("arm", "AB"), ("arm", "Z"), ("donor", 0), ("donor", None), ("donor", 2),
    ("donor", True), ("valid", 1), ("valid", False), ("correct", True), ("iou", -0.01),
    ("iou", 1.1), ("iou", float("nan")), ("margin", float("inf")), ("margin", None),
    ("latency_ms", 0.), ("latency_ms", True), ("prediction", "[000,000,999,999]"),
    ("prompt", "forbidden"),
])
def test_bad_row_is_rejected_before_counting(tmp_path, field, value):
    panel = fake_panel()
    rows = list(generate(panel))
    assert rows[1]["arm"] == "B" and rows[1]["donor"] == 1
    rows[1][field] = value
    path = tmp_path / "rank.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError) as error:
        report.read_receipts([path], panel)
    assert "forbidden" not in str(error.value)


def test_missing_duplicate_and_unexpected_rows(tmp_path):
    panel = fake_panel()
    rows = list(generate(panel))
    path = tmp_path / "rank.jsonl"
    bad_suffix = dict(rows[1], prediction=rows[0]["prediction"])
    unpaired = next(r for r in rows if r["photo"] == 4)
    wrong_margin = dict(unpaired, margin=1.)
    for broken in (rows[1:], rows[:-1], rows[:len(rows)//2], rows + rows[:1],
                   [rows[0], bad_suffix] + rows[2:], rows + [dict(unpaired, arm="B", donor=0)],
                   [wrong_margin if r is unpaired else r for r in rows]):
        path.write_text("".join(json.dumps(r) + "\n" for r in broken))
        with pytest.raises(ValueError):
            report.read_receipts([path], panel)
    for bad in ("", "\n", json.dumps(rows[0]), '{"seed": 42, "seed": 43}\n'):
        path.write_text(bad)
        with pytest.raises(ValueError):
            report.read_receipts([path], panel)


def test_atomic_private_receipt(tmp_path):
    path = tmp_path / "rank.jsonl"
    row = next(generate(fake_panel()))
    with pytest.raises(ValueError):
        report.write_receipt(path, [row, dict(row, activation=3)])
    assert not list(tmp_path.iterdir())
    report.write_receipt(path, [row])
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        report.write_receipt(path, [dict(row, seed=43)])
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]


def test_end_to_end_only_synthetic_inputs(tmp_path, monkeypatch):
    rows = [photo(i, 6 + (i < 13), shape=(518, 518 if i < 27 else 350),
                  pair_count=3 if i < 21 else 2, disjoint=2 if i < 2 else 1)
            for i in range(32)]
    data = tmp_path / "engineering.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in rows))
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps(dict(format=FORMAT, splits={"engineering": {"sha256": report.digest(data)}})))
    with pytest.raises(ValueError, match="digest"):
        report.authenticated_panel(tmp_path)
    monkeypatch.setattr(report, "AUDIT", report.digest(audit))
    monkeypatch.setattr(report, "MANIFEST", report.digest(data))
    panel = report.authenticated_panel(tmp_path)
    assert panel.disjoint == 34 and len(panel.foils) == 68 and len(panel.blocks) == 15
    rows = list(generate(panel))
    paths = [tmp_path / f"private-rank-{i}.jsonl" for i in range(4)]
    for i, path in enumerate(paths):
        report.write_receipt(path, rows[i::4])
    out = tmp_path / "public"
    args = ["--engineering", str(tmp_path), "--inputs", *map(str, paths), "--output", str(out)]
    with pytest.raises(ValueError):
        report.main(args[:-3] + args[-2:])
    assert not out.exists()
    report.main(args)
    assert {p.name for p in out.iterdir()} == {
        "summary.json", "validity_accuracy.png", "margin.png", "latency.png", "effects.png"}
    summary = json.loads((out / "summary.json").read_text())
    assert summary["panel"]["expressions"] == 205
    assert summary["panel"]["expected_rows_per_seed"] == 1604
    assert summary["readers"]["42"]["arms"]["B"]["expressions"] == 193
    assert summary["bootstrap"]["draws"] == 10_000 and summary["scientific_release"] is False
    for path in out.iterdir():
        content = path.read_bytes()
        for canary in ("private-canary", "private-rank-", rows[0]["prediction"], str(tmp_path)):
            assert canary.encode() not in content
        if path.suffix == ".png":
            with Image.open(path) as image:
                assert image.size == (2430, 1332)
                image.verify()
    with pytest.raises(ValueError, match="fresh"):
        report.main(args)


def test_per_rank_completion_and_integrity(tmp_path):
    panel = fake_panel()
    data = list(generate(panel))
    inputs, sidecars = [], []
    for seed in report.SEEDS:
        for rank in range(4):
            path = tmp_path / f"seed-{seed}-rank-{rank}.jsonl"
            batch = [r for r in data if r["seed"] == seed and r["photo"] % 4 == rank]
            report.write_receipt(path, batch)
            identity = dict(schema="engineering-reader-diagnostic-v1", seed=seed, rank=rank, world=4,
                            mode="measure", selector_updates=0, reader_updates=0, scientific_release=False,
                            engineering=report.MANIFEST, terminal={"start": 128, "seed": seed},
                            donor_photos=4, directed_margins=6, source="common", diagnostic="v1",
                            geometry="g1", selector=f"head-{seed}", recipe="cpu", gates={"test": 0.})
            photos = []
            for photo_id in range(rank, 5, 4):
                rows = [r for r in batch if r["photo"] == photo_id]
                encoded = json.dumps(rows, separators=(",", ":"), sort_keys=True).encode()
                photos.append(dict(photo=photo_id, n=len(rows), seconds=1.,
                                   digest=sha256(encoded).hexdigest()))
            sidecar = path.with_suffix(".json")
            sidecar.write_text(json.dumps(dict(complete=True, identity=identity, photos=photos)))
            inputs.append(path)
            sidecars.append(sidecar)
    records = report.read_receipts(inputs, panel, sidecars)
    assert len(records) == len(data)
    result = report.summarize(panel, records)["readers"]["42"]
    reference = result["matched_A"]
    assert reference["expressions"] == 9 and reference["photos"] == 4
    assert reference["photo_mean"]["accuracy_pct"] == 50
    assert reference["photo_mean"]["accuracy_pct"] != result["arms"]["A"]["photo_mean"]["accuracy_pct"]
    with pytest.raises(ValueError):
        report.read_receipts(inputs, panel, sidecars[::-1])
    with pytest.raises(ValueError):
        report.read_receipts(inputs, panel, sidecars[:-1])
    last = json.loads(sidecars[-1].read_text())
    sidecars[-1].write_text(json.dumps(dict(last, complete=False)))
    with pytest.raises(ValueError, match="sidecar"):
        report.read_receipts(inputs, panel, sidecars)
    last["identity"]["recipe"] = "other"
    sidecars[-1].write_text(json.dumps(last))
    with pytest.raises(ValueError, match="reader drift"):
        report.read_receipts(inputs, panel, sidecars)
    last["identity"]["recipe"] = "cpu"
    sidecars[-1].write_text(json.dumps(last))
    inputs[0].write_text(inputs[0].read_text().replace('"latency_ms": 1.0,', '"latency_ms": 9.0,'))
    with pytest.raises(ValueError, match="sidecar"):
        report.read_receipts(inputs, panel, sidecars)
