"""Unit tests for sharded RefCOCO evaluation merging."""

import json
from pathlib import Path

import pytest

from tools.merge_refcoco_eval import main, merge_reports


def _write_shard(
    root: Path,
    seed: int,
    arm: str,
    image_scores: dict[int, dict[str, list[bool]]],
    *,
    split: str = "development",
    audit: str = "a" * 64,
    update: int = 128,
    full: bool = False,
) -> None:
    key = f"{seed}-{arm}"
    shard = root / key
    shard.mkdir(parents=True, exist_ok=True)
    rows = []
    for image_id, cond_map in image_scores.items():
        for condition, corrects in cond_map.items():
            for idx, correct in enumerate(corrects):
                rows.append(
                    json.dumps(
                        dict(
                            image_id=image_id,
                            sent_id=image_id * 10 + idx,
                            indices=[0, 1],
                            condition=condition,
                            valid=True,
                            iou=0.8 if correct else 0.1,
                            correct=bool(correct),
                        )
                    )
                )
    (shard / f"{key}.jsonl").write_text("\n".join(rows) + "\n")
    matched_means = [
        sum(cond_map["matched"]) / len(cond_map["matched"])
        for cond_map in image_scores.values()
    ]
    report = dict(
        split=split,
        images=len(image_scores),
        audit=audit,
        update=update,
        full=full,
        checkpoints={key: f"digest-{key}"},
        means={key: {"matched/correct": sum(matched_means) / len(matched_means)}},
        matched_by_size={key: {"large": {"expressions": len(image_scores) * 2, "accuracy": sum(matched_means) / len(matched_means)}}},
        status="diagnostic",
    )
    (shard / "report.json").write_text(json.dumps(report, indent=2) + "\n")


def _build_fixture(root: Path, arms: tuple[str, ...]) -> None:
    for seed in (42, 43):
        for arm in arms:
            image_scores = {}
            for image_id in (10, 20, 30, 40, 50):
                matched = [arm in ("C", "D"), arm in ("C", "D")]
                swapped = [arm == "D", arm == "D"]
                matched_raster = [arm == "C", False]
                swapped_raster = [False, False]
                text_only = [arm in ("B", "D"), arm == "D"]
                image_scores[image_id] = dict(
                    matched=matched,
                    swapped=swapped,
                    matched_raster=matched_raster,
                    swapped_raster=swapped_raster,
                    text_only=text_only,
                )
            _write_shard(root, seed, arm, image_scores)


def test_merge_five_arms_contrasts_and_controls(tmp_path):
    shards = tmp_path / "shards"
    _build_fixture(shards, ("A", "B", "C", "D", "X"))

    out = tmp_path / "merged" / "report.json"
    main(["--input-dir", str(shards), "--update", "128", "--output", str(out)])
    report = json.loads(out.read_text())

    assert report["split"] == "development"
    assert report["images"] == 5
    assert report["update"] == 128
    assert len(report["checkpoints"]) == 10
    assert report["status"] == "review controls before validation"
    assert report["bootstrap"] == dict(
        draws=20000, seed=42, family=4, unit="image", adjustment="per connector"
    )

    for seed in (42, 43):
        assert report["contrasts"][f"{seed}/C-A"]["delta_pp"] == pytest.approx(100.0)
        assert report["contrasts"][f"{seed}/C-swap"]["delta_pp"] == pytest.approx(100.0)
        assert report["gated_contrasts"][f"{seed}/D-B"]["delta_pp"] == pytest.approx(100.0)
        assert report["gated_contrasts"][f"{seed}/D-swap"]["delta_pp"] == pytest.approx(0.0)
        assert report["controls"][str(seed)]["donor_swap_pp"] == pytest.approx(0.0)
        assert report["controls"][str(seed)]["C_minus_X_swap_pp"] == pytest.approx(100.0)
        assert report["controls"][str(seed)]["C_raster_swap_pp"] == pytest.approx(50.0)


def test_merge_subset_arms_hold_and_gated_only(tmp_path):
    shards = tmp_path / "gated"
    _build_fixture(shards, ("B", "D"))
    report = merge_reports(shards, update=128)
    assert "contrasts" not in report
    assert "controls" not in report
    assert set(report["gated_contrasts"]) == {"42/D-B", "42/D-swap", "43/D-B", "43/D-swap"}
    assert report["status"] == "diagnostic"


def test_merge_rejects_mismatched_metadata_or_image_order(tmp_path):
    shards = tmp_path / "bad_audit"
    _build_fixture(shards, ("A", "C", "X"))
    rep_path = shards / "43-C" / "report.json"
    rep = json.loads(rep_path.read_text())
    rep["audit"] = "b" * 64
    rep_path.write_text(json.dumps(rep))
    with pytest.raises(ValueError, match="mismatch on audit"):
        merge_reports(shards, update=128)

    shards2 = tmp_path / "bad_order"
    _build_fixture(shards2, ("A", "C"))
    rows_path = shards2 / "43-C" / "43-C.jsonl"
    lines = rows_path.read_text().splitlines()
    rows_path.write_text("\n".join(reversed(lines)) + "\n")
    with pytest.raises(ValueError, match="image order differs"):
        merge_reports(shards2, update=128)


def test_contrasts_parity_with_evaluate_refcoco():
    pytest.importorskip("transformers")
    import numpy as np
    from textaware.evaluate_refcoco import contrasts as ref_contrasts
    from tools.merge_refcoco_eval import compute_contrasts

    rng = np.random.default_rng(7)
    scores = {}
    for seed in (42, 43):
        for arm in ("A", "B", "C", "D"):
            for cond in ("matched", "swapped"):
                scores[seed, arm, cond] = rng.choice([0.0, 0.5, 1.0], size=20)
    for connector in ("mlp", "gated"):
        assert compute_contrasts(scores, connector) == ref_contrasts(scores, connector)


@pytest.mark.parametrize("change", ["missing", "duplicate", "substitute", "wrong_pair",
                                    "all_conditions_missing", "changed_label", "bad_mean"])
def test_merge_rejects_corrupt_recipient_inventory(tmp_path, change):
    _build_fixture(tmp_path, ("A", "C"))
    shard = tmp_path / "43-C"
    path = shard / "43-C.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    if change == "missing":
        rows.pop(1)
    elif change == "duplicate":
        rows.insert(1, rows[0])
    elif change == "substitute":
        for row in rows:
            if row["sent_id"] == 100:
                row["sent_id"] = 999
    elif change == "wrong_pair":
        for row in rows:
            if row["image_id"] == 10:
                row["indices"] = [1, 0]
    elif change == "all_conditions_missing":
        rows = [row for row in rows if row["sent_id"] != 100]
    elif change == "changed_label":
        rows[0]["correct"] = False
    else:
        rep = json.loads((shard / "report.json").read_text())
        rep["means"]["43-C"]["matched/correct"] = 0.75
        (shard / "report.json").write_text(json.dumps(rep))
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="Shard 43-C"):
        merge_reports(tmp_path, update=128)


def test_full_eval_weights_by_expression_and_checks_all_rows(tmp_path):
    scores = {10: {"matched": [True, True]}, 20: {"matched": [False]}}
    for seed in (42, 43):
        _write_shard(tmp_path, seed, "A", scores, full=True)
        folder = tmp_path / f"{seed}-A"
        path = folder / f"{seed}-A.jsonl"
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        for row in rows:
            row["indices"] = [row["sent_id"] % 10]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        rep = json.loads((folder / "report.json").read_text())
        rep["means"][f"{seed}-A"]["matched/correct"] = 2/3
        rep["matched_by_size"][f"{seed}-A"]["large"] = dict(expressions=3, accuracy=2/3)
        (folder / "report.json").write_text(json.dumps(rep))
    assert merge_reports(tmp_path, 128)["status"] == "diagnostic"
    path.write_text(path.read_text() + json.dumps(rows[0]) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        merge_reports(tmp_path, 128)


@pytest.mark.parametrize("count,accuracy", [(9, 1.0), (10, 0.9), (10, 0.99), (10, -1)])
def test_stale_matched_size_summary_fails(tmp_path, count, accuracy):
    _build_fixture(tmp_path, ("C",))
    path = tmp_path / "43-C" / "report.json"
    rep = json.loads(path.read_text())
    rep["matched_by_size"]["43-C"]["large"] = dict(expressions=count, accuracy=accuracy)
    path.write_text(json.dumps(rep))
    with pytest.raises(ValueError, match="size summary"):
        merge_reports(tmp_path, 128)
