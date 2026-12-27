"""Fabricated label-only tests. No project inputs, human ratings or network."""
from hashlib import sha256
from io import BytesIO
import json
import os
import stat
from types import SimpleNamespace

import pytest

import compare as cmp


def _pair(left, right):
    assert len(left) == len(right) and len(left) % 2 == 0
    a, b = [], []
    for j in range(0, len(left), 2):
        t = sha256(f"synthetic-{j}".encode()).hexdigest()
        items = []
        for side in (0, 1):
            v, w = left[j+side], right[j+side]
            items.append(dict(ordinal=side, fine_attribute=bool(v & 1), coarse_location=bool(v & 2),
                              cue_class=cmp.CLASSES[v], flags=["DO_NOT_EXPORT"]))
            b.append(dict(ticket=t, ordinal=side, fine_attribute=bool(w & 1), coarse_location=bool(w & 2),
                          ambiguity_reasons=["DO_NOT_EXPORT"]))
        a.append(dict(ticket=t, targets=items, human_reviewed=False, flags=["DO_NOT_EXPORT"]))
    return a, b


def _lines(items):
    return b"".join(cmp.encode(item) for item in items)


def test_manual_counts_kappa_and_privacy():
    a, b = _pair([0, 1, 2, 3, 0, 1, 2, 3], [0, 1, 2, 3, 1, 1, 3, 0])
    summary = cmp.compare(_lines(a), _lines(b), n=4)
    assert summary["targets"] == 8 and summary["pairs"] == 4
    all_classes = summary["metrics"]["four_classes"]
    assert all_classes["table"] == [[1, 1, 0, 0], [0, 2, 0, 0], [0, 0, 1, 1], [1, 0, 0, 1]]
    assert all_classes["agree"] == 5
    assert all_classes["chance_agreement"] == .25
    assert all_classes["cohen_kappa"] == .5
    assert all_classes["pairs_by_disagreeing_targets"] == dict(zero=2, one=1, two=1)
    assert summary["metrics"]["fine_attribute"]["cohen_kappa"] == .25
    assert summary["metrics"]["coarse_location"]["cohen_kappa"] == .75
    assert all(r["ticket"] not in json.dumps(summary) for r in a)
    assert "DO_NOT_EXPORT" not in json.dumps(summary)
    assert json.loads(cmp.encode(summary)) == summary


def test_join_is_order_invariant_and_symmetric():
    x, y = [1, 0, 0, 2], [2, 3, 0, 1]
    a, b = _pair(x, y)
    summary = cmp.compare(_lines(a), _lines(b), 2)
    for row in a:
        row["targets"].reverse()
    assert summary == cmp.compare(_lines(a[::-1]), _lines(b[2:]+b[:2]), 2)
    opposite = cmp.compare(*map(_lines, _pair(y, x)), n=2)
    for k, m in summary["metrics"].items():
        v = opposite["metrics"][k]
        assert m["cohen_kappa"] == v["cohen_kappa"]
        assert m["table"] == list(map(list, zip(*v["table"], strict=True)))


def test_exact_agreement_and_undefined_chance():
    for x in ([3, 3, 3, 3], [0, 1, 2, 3]):
        result = cmp.compare(*map(_lines, _pair(x, x)), n=2)
        for metrics in result["metrics"].values():
            assert metrics["agree"] == 4
            assert metrics["cohen_kappa"] == (None if x[0] == 3 else 1.)
        json.dumps(result, allow_nan=False)


def test_negative_and_zero_kappa():
    result = cmp.compare(*map(_lines, _pair([0, 3], [3, 0])), n=1)
    assert all(x["cohen_kappa"] == -1. for x in result["metrics"].values())
    assert cmp.agreement([[1, 1], [1, 1]], ("off", "on"))["cohen_kappa"] == 0.


@pytest.mark.parametrize("fault", [
    "nested_missing", "flat_missing", "extra", "nested_duplicate", "flat_duplicate", "ordinal_bool",
    "ordinal_range", "name", "mismatched", "incomplete_ticket", "bad_flag", "class", "review", "no_cue",
])
def test_reject_bad_label_or_inconsistent_coverage(fault):
    a, b = _pair([0, 1, 2, 3], [0, 1, 2, 3])
    if fault == "nested_missing":
        a[0]["targets"].pop()
    elif fault == "flat_missing":
        b.pop()
    elif fault == "extra":
        a.append(a[0])
    elif fault == "nested_duplicate":
        a[1]["targets"][0]["ordinal"] = 1
    elif fault == "flat_duplicate":
        b[2] = b[0]
    elif fault == "ordinal_bool":
        b[1]["ordinal"] = True
    elif fault == "ordinal_range":
        a[1]["targets"][0]["ordinal"] = 2
    elif fault == "name":
        a[0]["ticket"] = "invalid"
    elif fault == "mismatched":
        b[0]["ticket"] = b[1]["ticket"] = "0"*64
    elif fault == "incomplete_ticket":
        b[0]["ticket"] = "0"*64
    elif fault == "bad_flag":
        b[0]["fine_attribute"] = 0
    elif fault == "class":
        a[0]["targets"][1]["cue_class"] = "neither"
    elif fault == "review":
        a[1]["human_reviewed"] = True
    elif fault == "no_cue":
        del b[0]["coarse_location"]
    with pytest.raises(ValueError):
        cmp.compare(_lines(a), _lines(b), n=2)


def test_default_coverage_is_mandatory():
    with pytest.raises(ValueError, match="count"):
        cmp.compare(*map(_lines, _pair([0, 1], [0, 1])))
    with pytest.raises(ValueError, match="Duplicate JSON"):
        cmp.compare(b'{"x":1,"x":2}', b'', n=1)


def test_pin_and_permissions():
    data = b"synthetic"
    path = SimpleNamespace(is_symlink=lambda: False, parent=SimpleNamespace(is_symlink=lambda: False),
                           open=lambda mode: BytesIO(data))
    info = SimpleNamespace(st_mode=stat.S_IFREG | 0o600, st_size=len(data), st_uid=os.geteuid())
    path.stat = lambda: info
    pin = sha256(data).hexdigest()
    assert cmp.pinned(path, pin) == data
    with pytest.raises(ValueError, match="digest"):
        cmp.pinned(path, "b"*64)
    info.st_mode |= 0o044
    with pytest.raises(ValueError, match="private"):
        cmp.pinned(path, pin)
