"""Manifest-only synthetic checks with unequal pair counts and repeated references."""

import hashlib
import json
import stat

import numpy as np
import pytest

from tools import refcoco_panel_geometry as geom


def _photo(i, size, boxes, ids, pairs):
    expressions = [dict(box=box, text=f"sample{n}", ref_id=i*10+rid,
                        ann_id=i*10+rid, sent_id=i*10+n)
                   for n, (box, rid) in enumerate(zip(boxes, ids, strict=True))]
    return dict(split="development", image_id=i, size=size, expressions=expressions, pairs=pairs)


@pytest.fixture
def panel():
    center, tiny = [50, 50, 150, 150], [0, 0, 25, 25]
    return [
        _photo(1, [200, 200], [center, tiny, center, tiny, [0, 0, 32, 32]],
               [0, 1, 0, 1, 2], [[0, 1], [2, 3]]),
        _photo(2, [200, 100], [[0, 0, 100, 40], [104, 0, 200, 96]], [0, 1], [[0, 1]]),
        _photo(3, [200, 100], [[0, 0, 28, 28]], [0], []),
    ]


def test_exclusion_counts_area_and_estimands(panel):
    result = geom.summarize(panel, draws=200)
    assert result["counts"] == dict(
        images=3, references=6, expressions=8, paired_images=2, pairs=3, recipients=6,
        paired_references=4, excluded_references=2, excluded_images=1, excluded_expressions=2,
        excluded_on_paired_images=1, excluded_on_unpaired_images=1, center_correct=2, both_sides_ge_96=3)
    bins = result["area_bins"]
    assert bins["paired_recipients"] == dict(small=2, medium=1, large=3)
    assert bins["paired_rescaled_recipients"] == dict(small=0, medium=2, large=4)
    assert bins["paired_unique_references"] == dict(small=1, medium=1, large=2)
    assert bins["excluded_expressions"] == dict(small=1, medium=1, large=0)
    assert not result["all_large_supported"] and result["nonlarge_recipients"] == 3
    m = result["metrics"]
    assert m["center_accuracy"]["image_mean"] == .25
    assert m["center_accuracy"]["recipient_mean"] == pytest.approx(1/3)
    assert m["padding_grid_fraction"]["image_mean"] == pytest.approx(9/37)
    assert m["padding_canvas_area"]["image_mean"] == pytest.approx(.25)
    for suffix in ("native_area", "canvas_area", "grid_fraction", "valid_grid_fraction"):
        assert m["target_" + suffix] == m["donor_" + suffix]
    assert m["target_canvas_area"]["image_mean"] < m["target_native_area"]["image_mean"]
    assert m["target_grid_fraction"]["image_mean"] < m["target_valid_grid_fraction"]["image_mean"]
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_bounding_box_area_not_sides_or_segmentation():
    row = _photo(1, [512, 512], [[0, 0, 48, 192], [80, 0, 200, 100]], [0, 1], [[0, 1]])
    result = geom.summarize([row], draws=10)
    assert result["all_large_supported"] and result["counts"]["both_sides_ge_96"] == 1
    assert result["metrics"]["center_accuracy"]["ci95"] == [0., 0.]
    assert [geom._bin(x) for x in (1023.99, 1024, 9215.99, 9216)] == [
        "small", "medium", "medium", "large"]


def test_half_open_grid_and_odd_padding():
    assert geom._sites([7, 7, 21, 21]) == 1
    assert geom._sites([7.01, 7, 21, 21]) == 0
    assert geom._sites([0, 0, 518, 518]) == 1369
    assert geom._project([0, 0, 100, 200], 100, 200) == (129., 0., 388., 518.)
    assert geom._project([0, 0, 200, 100], 200, 100) == (0., 129., 518., 388.)
    for width, height in [(640, 491), (401, 613), (518, 518), (56, 91)]:
        projected = geom._project((8, 14, width-9, height-12), width, height)
        x, y, r, b = projected
        direct = sum(x <= i % 37 * 14 + 7 < r and y <= i // 37 * 14 + 7 < b for i in range(1369))
        assert geom._sites(projected) == direct


def test_cluster_bootstrap_is_paired_and_deterministic(panel):
    result = geom.summarize(panel, draws=157, seed=42)
    assert result == geom.summarize(panel, draws=157, seed=42)
    resampled = np.random.default_rng(42).integers(2, size=(157, 2))
    means = np.asarray([.5, 0])[resampled].mean(axis=1)
    np.testing.assert_array_equal(result["metrics"]["center_accuracy"]["ci95"],
                                  np.quantile(means, [.025, .975]))


@pytest.mark.parametrize("case", ["overlap", "text", "ann", "reused", "order", "missing", "wrong_split",
                                  "duplicate_image", "duplicate_sentence", "changed_ref", "nan", "extent",
                                  "outside", "bad_size", "no_pairs", "id_type"])
def test_reject_bad_manifest(panel, case):
    row = panel[1]
    first, second = row["expressions"]
    if case == "overlap":
        second["box"] = first["box"]
    elif case == "text":
        second["text"] = first["text"].upper()
    elif case == "ann":
        second["ann_id"] = first["ann_id"]
    elif case == "reused":
        row["pairs"].append([0, 1])
    elif case == "order":
        row["pairs"] = [[1, 0]]
    elif case == "missing":
        row["pairs"] = []
    elif case == "wrong_split":
        row["split"] = "fit"
    elif case == "duplicate_image":
        row["image_id"] = 1
    elif case == "duplicate_sentence":
        second["sent_id"] = first["sent_id"]
    elif case == "changed_ref":
        second["ref_id"] = first["ref_id"]
    elif case == "nan":
        second["box"][0] = float("nan")
    elif case == "extent":
        second["box"][0] = second["box"][2]
    elif case == "outside":
        second["box"][2] = 250
    elif case == "bad_size":
        row["size"][1] = 0
    elif case == "no_pairs":
        panel = panel[-1:]
    elif case == "id_type":
        row["pairs"] = [[False, True]]
    with pytest.raises(ValueError):
        geom.summarize(panel, draws=1)


def _staged(root, panel, monkeypatch):
    raw = root / "development.jsonl"
    raw.write_text("".join(json.dumps(row) + "\n" for row in panel))
    meta = dict(sha256=hashlib.sha256(raw.read_bytes()).hexdigest(), images=3, references=6,
                expressions=8, pairs=3, unpaired_images=1)
    anchor = root / "audit.json"
    anchor.write_text(json.dumps(dict(splits={"development": meta})))
    monkeypatch.setattr(geom, "AUDIT", hashlib.sha256(anchor.read_bytes()).hexdigest())
    monkeypatch.setattr(geom, "EXPECTED", (3, 6, 8, 2, 3, 6))


def test_only_manifest_no_photo_or_private_record_output(tmp_path, panel, monkeypatch, capsys):
    out = tmp_path / "out"
    args = ["--data-dir", str(tmp_path), "--output", str(out)]
    assert geom.main(args) == 2 and not out.exists()
    _staged(tmp_path, panel, monkeypatch)
    assert geom.main(args) == 0
    assert stat.S_IMODE(out.stat().st_mode) == 0o700
    summary = (out / "summary.json").read_text()
    assert json.loads(summary)["bootstrap"]["draws"] == 20000
    printed = capsys.readouterr().out
    for private in ("sample0", "sent_id", "ref_id", "image_id", str(tmp_path)):
        assert private not in summary + printed
    with pytest.raises(FileExistsError):
        geom.main(args)


@pytest.mark.parametrize("filename", ["audit.json", "development.jsonl"])
def test_authenticated_manifest(tmp_path, panel, monkeypatch, filename):
    _staged(tmp_path, panel, monkeypatch)
    with (tmp_path / filename).open("a") as f:
        f.write(" ")
    with pytest.raises(ValueError):
        geom.audit(tmp_path)


def test_figure_is_optional_and_aggregate_only(tmp_path, panel, monkeypatch):
    import importlib.util
    if importlib.util.find_spec("matplotlib") is None:
        pytest.skip("Plotting requires matplotlib")
    _staged(tmp_path, panel, monkeypatch)
    out = tmp_path / "plot"
    assert geom.main(["--data-dir", str(tmp_path), "--output", str(out), "--plot"]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["panel.png", "summary.json"]
    assert (out / "panel.png").read_bytes().startswith(b"\x89PNG")
