"""Synthetic training-only pilot tests. No validation archive is needed."""

import hashlib
from pathlib import Path

import pytest

from lookwhere.dense_audit import digest
from lookwhere.dense_batches import pair_donors, train_order
from lookwhere.dense_data import DensePair
from lookwhere.dense_pilot import pilot_splits


def _groups():
    def entry(key, part, scene, *, flags=()):
        return dict(id=key, partition=part, group_id=scene, flags=list(flags),
                    image_sha256=hashlib.sha256(key.encode()).hexdigest())

    # Two members of one fit scene, plus both kinds of held-out overlap.
    rows = [entry(f"f{i}", "fit", f"fit_{i}") for i in range(8)]
    rows[1]["group_id"] = rows[0]["group_id"]
    rows += [entry(f"c{i}", "calibration", f"cal_{i}") for i in range(5)]
    val = []
    for i, reason in enumerate(("train_val_sha256", "train_val_near_group")):
        rows.append(entry(f"x{i}", "excluded", f"blocked_{i}", flags=[reason]))
        val.append(entry(f"v{i}", "val", f"blocked_{i}", flags=[reason]))
    val[0]["image_sha256"] = rows[-2]["image_sha256"]
    return dict(dataset="ade", seed=42, train=rows, val=val)


def _records(groups):
    return [DensePair(r["id"], Path("unused.jpg"), Path("unused.png")) for r in groups["train"]]


def _check_donors(fit, calibration, keys, seed):
    assert keys.keys() == {r.id for r in fit + calibration}
    for records in (fit, calibration, fit + calibration):
        partners = pair_donors(records, keys, seed)
        assert sorted(partners) == list(range(len(records)))
        for row, j in zip(records, partners, strict=True):
            part, scene = keys[row.id]
            other_part, other_scene = keys[records[j].id]
            assert part == other_part and scene != other_scene


def test_complete_partitions_and_scene_safe_donors_are_seed_independent():
    groups = _groups()
    train = _records(groups)
    original = digest(groups)
    for seed in (42, 43):
        fit, calibration, keys = pilot_splits(reversed(train), groups, seed)
        assert fit == train_order(train[:8], seed)
        assert calibration == train_order(train[8:13], seed)
        assert keys == {r["id"]: (r["partition"], r["group_id"]) for r in groups["train"][:13]}
        _check_donors(fit, calibration, keys, seed)
        shuffled = dict(groups, train=groups["train"][::-1])
        assert pilot_splits(train, shuffled, seed) == (fit, calibration, keys)
    assert digest(groups) == original


def test_limited_prefix_skips_aliases_and_never_moves_rows_between_partitions():
    groups = _groups()
    train = _records(groups)
    order = train_order(train[:8], 42)
    by_id = {r["id"]: r for r in groups["train"]}
    for i, row in enumerate(order):
        by_id[row.id]["group_id"] = f"g{max(1, i)}"
    fit, cal, keys = pilot_splits(train, groups, 42, limit_fit=2, limit_eval=3)
    assert fit == [order[0], order[2]]
    assert cal == train_order(train[8:13], 42)[:3]
    _check_donors(fit, cal, keys, 42)
    assert pilot_splits(train[::-1], groups, 42, limit_fit=2, limit_eval=3) == (fit, cal, keys)


@pytest.mark.parametrize("limit", [True, 0, -1, 1, 3.5, 99])
@pytest.mark.parametrize("name", ["limit_fit", "limit_eval"])
def test_reject_bad_limits(name, limit):
    groups = _groups()
    with pytest.raises(ValueError, match="limit"):
        pilot_splits(_records(groups), groups, 42, **{name: limit})


def test_odd_limit_with_too_few_distinct_scenes_fails():
    groups = _groups()
    for i, row in enumerate(groups["train"][:8]):
        row["group_id"] = f"scene{i % 2}"
    with pytest.raises(ValueError, match="distinct scenes"):
        pilot_splits(_records(groups), groups, 42, limit_fit=3)


@pytest.mark.parametrize("defect", [
    "missing", "extra", "duplicate_input", "duplicate_group_id_entry", "val_id", "other_dataset",
    "unknown_partition", "val_partition", "flag", "excluded", "calibration", "validation",
    "repeated_content", "excluded_alias", "missing_scene",
])
def test_full_inventory_checked_before_caps(defect):
    groups = _groups()
    train = _records(groups)
    rows = groups["train"]
    if defect == "missing":
        train.pop()  # even excluded IDs must be accounted for
    elif defect == "extra":
        train.append(DensePair("extra", Path("x"), Path("y")))
    elif defect == "duplicate_input":
        train.append(train[0])
    elif defect == "duplicate_group_id_entry":
        rows.append(rows[-1])
    elif defect == "val_id":
        groups["val"][0]["id"] = rows[0]["id"]
    elif defect == "other_dataset":
        groups["dataset"] = "wrong"
    elif defect == "unknown_partition":
        rows[0]["partition"] = "dev"
    elif defect == "val_partition":
        groups["val"][0]["partition"] = "fit"
    elif defect == "flag":
        rows[7]["flags"] = ["reference_group"]
    elif defect == "excluded":
        rows[7]["audit_exclusion"] = "explicit"
    elif defect == "calibration":
        rows[7]["group_id"] = rows[8]["group_id"]
    elif defect == "validation":
        rows[7]["group_id"] = groups["val"][1]["group_id"]
    elif defect == "repeated_content":
        rows[7]["image_sha256"] = groups["val"][0]["image_sha256"]
    elif defect == "excluded_alias":
        rows[-1]["group_id"] = rows[7]["group_id"]
    elif defect == "missing_scene":
        del rows[7]["group_id"]
    with pytest.raises(ValueError):
        pilot_splits(train, groups, 42, limit_fit=2, limit_eval=2)
