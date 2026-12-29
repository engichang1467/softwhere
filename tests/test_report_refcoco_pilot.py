"""Offline tests for the fixed public CUDA snapshot, including negative receipts."""

import csv
import hashlib
import json
import re

from PIL import Image
import pytest

from tools import report_refcoco_pilot as report


def test_pinned_source_and_identities():
    data = report.read_report()
    p = data["panel"]
    assert (p["images"], p["pairs"], p["recipients"], p["rows"]) == (1538, 5068, 10136, 506800)
    assert (p["update"], p["draws"], p["bootstrap_seed"], p["family_size"]) == (128, 20000, 42, 4)
    meta = data["provenance"]
    assert meta["report_commit"] == "129622197be88a2508ed7be2cde5906f4a9ce914"
    assert not any(meta[key] for key in ("raw_data_verified", "wandb_readback_verified", "xprof_available_in_report"))
    assert meta["reported_checkpoint_sha256"]["43-C"].startswith("b8fec666dbdf")
    assert meta["reported_selector_sha256"]["42"].startswith("412bbd0f")
    assert meta["reported_checkpoint_sha256"].keys() == set(report.TAGS)
    assert len(set(meta["reported_checkpoint_sha256"].values())) == 10
    assert data["development"]["43-C"]["valid_pct"] == 64
    assert data["development"]["43-D"]["padding_fraction"] == .125
    assert data["training"]["42-D"]["ce_nats"] < data["training"]["42-B"]["ce_nats"]


@pytest.mark.parametrize("key,expected", [
    ("42/C-A", (-3.64, -4.67, -2.63, -4.97, -2.36, 613)),
    ("42/C-swap", (-.61, -1.22, .01, -1.37, .20, 327)),
    ("43/C-A", (-1.35, -2.12, -.59, -2.33, -.38, 365)),
    ("43/C-swap", (.13, -.34, .60, -.46, .73, 200)),
    ("42/D-B", (5.48, 4.63, 6.35, 4.41, 6.57, 486)),
    ("42/D-swap", (-.18, -.59, .23, -.71, .34, 182)),
    ("43/D-B", (3.70, 3.04, 4.39, 2.86, 4.59, 367)),
    ("43/D-swap", (-.20, -.65, .26, -.78, .38, 219)),
])
def test_reported_intervals_and_planning_counts(key, expected):
    r = report.read_report()["effects"][key]
    assert r["family"] == ("primary" if "/C-" in key else "secondary")
    assert tuple(r[x] for x in ("delta_pp", "lo95_pp", "hi95_pp", "lo9875_pp", "hi9875_pp",
                                "planned_images_5pp")) == expected


def test_reported_vs_rounded_and_direction():
    data = report.read_report()
    audit = data["checks"]
    assert audit["primary_positive_estimates"] == 1
    assert audit["primary_positive_lower_bounds"] == 0
    assert audit["secondary_positive_lower_bounds"] == 2
    assert audit["printed_minus_rounded_input_differences_pp"] == {
        "42/D-B": .01, "42/D-swap": .01, "42/X-swap": -.01, "42/C-raster": -.01, "43/C-X": -.01,
    }
    within, across = report._differences(data["development"])
    assert within["42-D"]["matched_minus_swapped_pp"] == -.19
    assert within["42-D"]["text_minus_matched_pp"] == 3.19
    assert across["C"]["matched_pp"] == -5.21
    assert data["controls"]["43"]["c_minus_x_swap_pp"] == -.12
    assert data["controls"]["42"]["c_raster_swap_pp"] == .04


def test_partial_continuation_has_no_invented_data():
    d = report.read_report()
    snapshot = d["snapshot"]
    assert d["checks"]["completed_fits"] == 6
    assert snapshot["43-B"]["step"] == 1807
    assert snapshot["43-D"]["layer"] == 20
    assert snapshot["42-B"]["gate_snapshot"] == .0829
    assert snapshot["42-D"]["gate_128"] == .0098
    scalars = report.wandb_summary(d)
    assert all(type(x) in (int, float) for x in scalars.values())
    assert scalars["reported/effects/43/C-swap/lo9875_pp"] == -.46
    for a in "ACX":
        row = snapshot["43-"+a]
        assert row["step"] == 128 and row["status"] == "queued"
        assert row["ce_nats"] is None and row["kl_nats"] is None
        assert f"reported/snapshot/43-{a}/ce_nats" not in scalars
    assert all("matched_pct" not in r for r in snapshot.values())


@pytest.mark.parametrize("key,field,value", [
    ("development", "43-A", {"jaccard": .99}),
    ("effects", "42/C-A", {"delta_pp": -3.62}),
    ("effects", "43/D-B", {"hi9875_pp": 4.0}),
    ("controls", "43", {"c_minus_x_swap_pp": .12}),
    ("training", "42-X", {"images_per_s": 99.0}),
    ("snapshot", "43-B", {"gate_128": None}),
])
def test_bad_cross_checks(key, field, value):
    data = report.read_report()
    data[key][field].update(value)
    with pytest.raises(ValueError):
        report._checks(*(data[k] for k in ("development", "training", "effects", "controls", "snapshot")))


def test_source_and_destination_fail_closed(tmp_path):
    source = tmp_path / "source.md"
    output = tmp_path / "new"
    source.write_bytes(report.SOURCE.read_bytes().replace(b"0.716", b"0.717"))
    with pytest.raises(ValueError, match="SHA-256"):
        report.render(output, source=source)
    assert not output.exists()
    with pytest.raises(FileExistsError):
        report.render(tmp_path)
    with pytest.raises(ValueError):
        report.render("")
    output.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        report.render(output / "unsafe")
    for cells in (["128 / 2,000", "0.0", "—", "queued"], ["2,001 / 2,000", "—", "—", "queued"]):
        with pytest.raises(ValueError):
            report._snapshot(cells)


def test_reproducible_bundle_cli_and_tamper_detection(tmp_path, capsys, monkeypatch):
    output = tmp_path / "report"
    report.main(["--output", str(output)])
    created = json.loads(capsys.readouterr().out)
    report.main(["--verify", str(output)])
    assert json.loads(capsys.readouterr().out) == {**created, "status": "verified"}
    assert created["sha256sums_sha256"] == hashlib.sha256((output/"SHA256SUMS").read_bytes()).hexdigest()
    files = {p.name: p.read_bytes() for p in output.iterdir()}
    manifest = json.loads(files["manifest.json"])
    assert [p["file"] for p in manifest["pages"]] == sorted(k for k in files if k.endswith(".png"))
    assert len(manifest["pages"]) == len(re.findall(rb"/Type /Page\b", files[manifest["pdf"]])) == 6
    for page in manifest["pages"]:
        assert page["alt"]
        with Image.open(output / page["file"]) as pic:
            assert pic.size == (2160, 1350)
            pic.verify()
    hashes = {name: sha for sha, name in
              (line.split("  ") for line in files["SHA256SUMS"].decode().splitlines())}
    assert hashes == {k: hashlib.sha256(v).hexdigest() for k, v in files.items() if k != "SHA256SUMS"}
    assert all(str(tmp_path).encode() not in value for value in files.values())
    rows = list(csv.DictReader(files["snapshot.csv"].decode().splitlines()))
    assert len(rows) == 10 and sum(r["ce_nats"] == "" for r in rows) == 3
    assert json.loads(files["wandb_summary.json"]) == report.wandb_summary(json.loads(files["reported.json"]))
    # Avoid further rendering while probing the same reviewed byte inventory.
    monkeypatch.setattr(report, "_bundle", lambda _: files)
    (output / "effects.csv").write_text("altered")
    with pytest.raises(ValueError, match="Changed output"):
        report.verify(output)
    (output / "effects.csv").unlink()
    with pytest.raises(ValueError, match="inventory"):
        report.verify(output)
    (output / "effects.csv").symlink_to(output / "development.csv")
    with pytest.raises(ValueError, match="Changed output"):
        report.verify(output)


def test_rendered_values_match_headers_and_reported_deltas():
    d = report.read_report()

    def labels(draw):
        ax = draw(d)
        values = {t.get_position(): t.get_text() for t in ax.texts}
        ax.figure.clear()
        return values

    training = labels(report._training)
    for tag, row in d["training"].items():
        y, = [pos[1] for pos, value in training.items() if value == tag]
        assert [training[x, y] for x in (359, 515, 646, 936, 1043, 1180, 1325)] == [
            f'{row["parameters"]:,}', f'{row["ce_nats"]:.4f}', f'{row["kl_nats"]:.4f}',
            f'{row["clip_pct"]:.1f}', f'{row["peak_gib"]:.2f}', f'{row["step_s"]:.2f}',
            f'{row["images_per_s"]:.1f}']
    assert [training[x, 183] for x in (515, 646, 841, 1043)] == [
        "CE (nats)", "KL (nats)", "Clipped (%)", "Peak GiB"]
    accuracy = labels(report._accuracy)
    for tag, delta in (("42-D", "−0.18"), ("42-X", "+0.06"), ("43-C", "+0.13")):
        y, = [pos[1] for pos, value in accuracy.items() if value == tag]
        assert accuracy[1002, y] == delta


def test_pilot_uses_frozen_reference_after_continuation():
    assert report.SOURCE.parent.name == report.REPORT_COMMIT[:7]
    assert hashlib.sha256(report.SOURCE.read_bytes()).hexdigest() == report.REPORT_SHA256
    current = report.SOURCE.parents[2] / report.SOURCE.name
    with pytest.raises(ValueError, match="Wrong PR 68 source SHA-256"):
        report.read_report(current)
