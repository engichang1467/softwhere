import copy
import pytest

pytest.importorskip("torch")
from lookwhere.dense_audit import digest
from textaware.refcoco import Frame
from textaware import distributed_refcoco as driver
from textaware.refcoco_details import detail, validate


def case():
    frame = Frame(518, 518)
    one = dict(frame=frame, sites=list(range(16)), ref={"box": [0, 0, 112, 112]})
    two = dict(frame=frame, sites=list(range(16, 32)), ref={"box": [200, 0, 312, 112]})
    sides = [detail(one, two, {"matched": {"correct": True}}, 16),
             detail(two, one, {"matched": {"correct": False}}, 16)]
    return dict(binding="abc", payload=[sides], sha256=digest(["abc", [sides]]))


def check(rec):
    return validate(rec, "abc", [[[0.5]]], ["matched"], ["correct"], 16)


def test_bound_reciprocal_geometry():
    rec = case()
    assert check(rec)[0][0]["geometry"]["matched"]["target_count"] == 8
    assert check(rec)[0][0]["geometry"]["swapped"]["target_count"] == 0
    assert check(rec)[0][1]["geometry"]["matched"]["jaccard"] == 0
    assert all(r["area_px"] == 12544 for r in check(rec)[0])
    rec["binding"] = "another"
    with pytest.raises(ValueError):
        check(rec)


@pytest.mark.parametrize("field", ["duplicate", "wrong_width", "outside", "negative", "changed_target", "mismatch"])
def test_reject_bad_receipts_even_with_updated_checksum(field):
    rec = copy.deepcopy(case())
    x = rec["payload"][0][0]
    if field == "duplicate":
        x["sites"][-1] = 0
    if field == "wrong_width":
        x["sites"].pop()
    if field == "outside":
        x["sites"][-1] = 1369
    if field == "negative":
        x["area_px"] = -3
    if field == "changed_target":
        x["geometry"]["matched"]["target_count"] = 17
    if field == "mismatch":
        x["metrics"]["matched"]["correct"] = False
    rec["sha256"] = digest(["abc", rec["payload"]])
    with pytest.raises(ValueError):
        check(rec)


def test_no_geometry_writes_without_opt_in(tmp_path):
    driver._details(tmp_path / "batch.json", "abc", [], {}, [])
    assert list(tmp_path.iterdir()) == []


def test_geometry_is_native_batched_score_only(tmp_path):
    opts = ["--data-dir", "data", "--pilot", "pilot", "--lookwhere-checkpoint", "teacher",
            "--output", str(tmp_path / "out"), "--update", "128", "--record-geometry"]
    for extra in ([], ["--study", "refcoco"], ["--decoder", "batched"]):
        with pytest.raises(SystemExit):
            driver.parse(opts + extra)
    a = driver.parse(opts + ["--decoder", "batched", "--study", "refcoco"])
    assert a.record_geometry and a.budget == 72
