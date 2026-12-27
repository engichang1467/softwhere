"""Synthetic training metadata only. A count can block but never approve scoring."""
import hashlib
import json

import pytest

from tools import audit_textaware_sources as audit


def test_contact_is_zero_intersection_and_positive_overlap_is_not():
    box = (0, 0, 10, 10)
    assert audit.disjoint(box, (10, 1, 20, 9))
    assert audit.disjoint(box, (3, 10, 15, 11))
    assert not audit.disjoint(box, (9, 1, 11, 3))
    assert not audit.disjoint(box, (2, 1, 5, 6))


@pytest.mark.parametrize("bad", [
    (0, 1, 0, 2), (1, 0, 3, -5), (-2, 1, 2, 2),
    (True, 1, 2, 2), (0, 1, float("nan"), 2), (1, 2, float("inf"), 1), (0, 1, 2)
])
def test_bad_coordinates(bad):
    with pytest.raises(ValueError):
        audit.corners(bad)


def test_whole_photos_ties_sizes_and_exclusions():
    a = audit.corners((0, 0, 10, 10))
    b = audit.corners((10, 0, 96, 96))
    c = audit.corners((0, 10, 1, 1))
    rows = [
        (1, a, ["repeat"]), (1, a, ["  REPEAT "]), (1, b, ["repeat"]),
        (2, a, ["a"]), (2, b, ["b"]), (2, c, ["c"]),
        (3, a, ["one"]), (3, b, ["two"]),
        (4, a, ["one"]), (4, c, ["two"]),
        (5, a, ["a"]), (5, c, ["<image>"]), (6, a, [""]),
    ]
    report, ids = audit.summarize(rows, {2: "fit", 4: "quarantine"})
    assert report["all"]["photos"] == 6
    assert report["all"]["nonoverlap_pair_photos"] == 3
    assert report["all"]["two_smaller_box_pair_photos"] == 2
    assert report["expressions"] == len(rows)
    assert report["invalid_expressions"] == 2
    assert report["after_unc_exclusions"]["nonoverlap_pair_photos"] == 1
    assert report["after_unc_exclusions"]["two_smaller_box_pair_photos"] == 0
    assert report["prior"] == dict(fit=1, quarantine=1, development=0, engineering=0)
    assert ids == {1, 3, 5, 6}


def test_train_only_unexpected_digest_or_filename(tmp_path, monkeypatch):
    path = tmp_path / "training.json"
    path.write_text(json.dumps([dict(original_file_name="wrong-name.jpg")]))
    with pytest.raises(ValueError, match="digest"):
        list(audit.small_rows(path))
    monkeypatch.setattr(audit, "SMALL", hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="train2014"):
        list(audit.small_rows(path))


@pytest.mark.parametrize("n,short", [(0, True), (255, True), (256, False)])
def test_stress_population_cannot_release_primary_or_authorize_training(monkeypatch, n, short):
    def records(count):
        for i in range(count):
            yield i, (0, 0, 1, 1), ["left"]
            yield i, (2, 0, 3, 1), ["right"]

    monkeypatch.setattr(audit, "previous", lambda path: {})
    monkeypatch.setattr(audit, "plus_rows", lambda path: records(n))
    monkeypatch.setattr(audit, "small_rows", lambda path: records(512))
    result = audit.inventory(None, None, None)
    assert result["primary_inventory_shortfall"] is short
    assert result["shared_candidate_photo_ids_count"] == n
    assert not result["scoring_cleared"]
    assert not result["training_cleared"]
    assert not any(word in json.dumps(result) for word in ("left", "right", "captions"))


def test_exclude_quarantine_without_reading_other_partitions(tmp_path, monkeypatch):
    audit_record = {"splits": {}, "quarantine": [{"split": "fit", "excluded": 7}]}
    for i, name in enumerate(audit.SPLITS):
        path = tmp_path / f"{name}.jsonl"
        path.write_text(json.dumps({"split": name, "image_id": i}))
        audit_record["splits"][name] = dict(
            images=1, sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        )
    p = tmp_path / "audit.json"
    p.write_text(json.dumps(audit_record))
    monkeypatch.setattr(audit, "PREVIOUS", hashlib.sha256(p.read_bytes()).hexdigest())
    assert audit.previous(tmp_path) == {0: "fit", 1: "engineering", 2: "development", 7: "quarantine"}
    (tmp_path / "fit.jsonl").write_text("tampered")
    with pytest.raises(ValueError, match="digest"):
        audit.previous(tmp_path)

def test_decimal_boundary_and_true_subpixel_overlap():
    left = audit.corners([0.1, 0, 0.2, 1])
    touches = audit.corners([0.3, 0, 0.2, 1])
    intrudes = audit.corners([0.29999999999999, 0, 0.2, 1])
    assert audit.disjoint(left, touches)
    assert not audit.disjoint(left, intrudes)
    stats, _ = audit.summarize([(1, left, ["a"]), (1, touches, ["b"])], {})
    assert stats["all"]["nonoverlap_pair_photos"] == 1
