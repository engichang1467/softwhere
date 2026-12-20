"""Independent synthetic checks on pooled class counts. No panel or file I/O."""

import json
from math import fsum

import numpy as np
import pytest

from density_check import check


N, C = 2019, 150
SITES = np.array([37*y + x for y in range(0, 37, 4) for x in range(0, 37, 4)][:72])


def _empty(dtype=np.int64):
    out = {k: np.zeros(N, dtype) for k in ("correct", "pixels", "targets", "hits")}
    out.update(intersection=np.zeros((N, C), dtype), union=np.zeros((N, C), dtype),
               sites=np.broadcast_to(SITES, (N, 72)))
    return out


def _arm(rows, dtype=np.int64):
    # Pad unused rows with genuine zero-support examples.
    d = _empty(dtype)
    for i, (targets, truth, pred) in enumerate(rows):
        d["targets"][i] = targets
        d["pixels"][i] = len(truth)
        for x, y in zip(truth, pred, strict=True):
            d["union"][i, x] += 1
            if x == y:
                d["correct"][i] += 1
                d["intersection"][i, x] += 1
            else:
                d["union"][i, y] += 1
    return d


def _pair():
    # Class 0 is the only true label. Errors create classes 1 and/or 2.
    a = _arm([(0, [0], [0]), (3, [0], [2]), (6, [0, 0], [0, 0])])
    b = _arm([(0, [0], [1]), (3, [0], [0]), (6, [0, 0], [1, 1])])
    return a, b


def test_hand_calculation_including_changing_class_support():
    a, b = _pair()
    out = check(a, b)
    assert json.loads(json.dumps(out, allow_nan=False)) == out
    assert set(out) == {"values", "gap", "effects", "groups"}
    # At mask 5 the last error disappears. The denominator drops to 1.
    assert out["values"] == [12.5, 25, 0, 25/3, 37.5, 100, 50/3, 37.5]
    assert out["effects"] == [275/12, -31.25, 100/3]
    assert out["gap"] == 25
    assert fsum(out["effects"]) == pytest.approx(25)
    assert out["groups"][2] == dict(
        images=1, pixels=2, targets=6,
        a=dict(miou_pct=100, pixel_accuracy_pct=100, classes=1),
        b=dict(miou_pct=0, pixel_accuracy_pct=0, classes=2))
    # A positive full gap can coexist with a negative subgroup contribution.
    assert out["effects"][1] < 0


def test_complement_symmetry_and_segment_boundaries():
    a = _arm([(0, [0], [0]), (2, [0]*3, [1]*3), (3, [0, 1], [0, 1]),
              (5, [1, 1], [1, 1]), (6, [2], [2]), (7, [], [])])
    b = _arm([(0, [0], [1]), (2, [0]*3, [0]*3), (3, [0, 1], [0, 1]),
              (5, [1, 1], [1, 1]), (6, [2], [1]), (7, [], [])])
    out, reverse = check(a, b), check(b, a)
    assert out["values"] == reverse["values"][::-1]
    assert out["effects"] == [-v for v in reverse["effects"]]
    assert out["gap"] == -reverse["gap"]
    assert out["effects"][1] == 0
    g = out["groups"]
    assert [(r["images"], r["pixels"], r["targets"]) for r in g] == [
        (N-4, 4, 2), (2, 4, 8), (2, 1, 13)]
    # The first two images have individual mIoUs of 100 and 0.
    assert g[0]["a"] == dict(miou_pct=12.5, pixel_accuracy_pct=25, classes=2)
    assert g[0]["b"] == dict(miou_pct=37.5, pixel_accuracy_pct=75, classes=2)
    for fwd, rev in zip(g, reverse["groups"], strict=True):
        assert fwd["a"] == rev["b"] and fwd["b"] == rev["a"]


def test_empty_groups_void_group_and_zero_global_support():
    a = _arm([(1, [149], [149]), (4, [], [])])
    b = _arm([(1, [149], [0]), (4, [], [])])
    out = check(a, b)
    assert out["effects"] == [100, 0, 0]
    assert [r["images"] for r in out["groups"]] == [N-1, 1, 0]
    for group in out["groups"][1:]:
        assert group["a"] == group["b"] == dict(classes=0, miou_pct=None, pixel_accuracy_pct=None)
    json.dumps(out, allow_nan=False)
    with pytest.raises(ValueError, match="No valid pixels"):
        check(_empty(), _empty())


def test_identical_unsigned_narrow_controls_and_noncontiguous_inputs():
    a = _empty(np.uint8)
    a["pixels"][:] = a["correct"][:] = 255
    a["intersection"][:, 149] = a["union"][:, 149] = 255
    b = {k: v[::-1] for k, v in a.items()}
    for arr in (*a.values(), *b.values()):
        arr.flags.writeable = False
    out = check(a, b)
    assert out["values"] == [100]*8 and out["effects"] == [0]*3 and out["gap"] == 0
    assert out["groups"][0]["pixels"] == 255*N


def test_all_masks_against_independent_pixel_pooling():
    rng = np.random.default_rng(55)
    targets = rng.integers(0, 12, N)
    lengths = rng.integers(0, 11, N)
    truth = rng.integers(0, 120, (N, 10))
    preds = [np.where(rng.random(truth.shape) < prob, truth, rng.integers(0, C, truth.shape))
             for prob in (.53, .48)]
    a, b = [_arm([(t, x[:m], y[:m]) for t, x, y, m in zip(targets, truth, pred, lengths, strict=True)])
            for pred in preds]
    # Exposure and coverage change, group membership stays fixed.
    a["hits"][:] = targets
    a["sites"] = a["sites"][:, ::-1]
    result = check(a, b)
    valid = np.arange(10) < lengths[:, None]
    y = truth[valid]
    cohort = np.digitize(targets, [3, 6])
    for mask in range(8):
        selected = np.array([bool(mask & (1 << int(g))) for g in cohort])
        pred = np.where(selected[:, None], preds[0], preds[1])[valid]
        inter = np.bincount(y[y == pred], minlength=C)
        union = np.bincount(y, minlength=C) + np.bincount(pred, minlength=C) - inter
        ratios = [int(i)/int(u) for i, u in zip(inter, union, strict=True) if u]
        expected = 100 * fsum(ratios) / len(ratios)
        assert result["values"][mask] == pytest.approx(expected, abs=1e-12)
    assert fsum(result["effects"]) == pytest.approx(result["gap"], abs=1e-12)
    assert sum(g["pixels"] for g in result["groups"]) == int(valid.sum())


@pytest.mark.parametrize("key", ["intersection", "union", "correct", "pixels", "targets", "hits", "sites"])
def test_reject_wrong_shape_and_noninteger_columns(key):
    a, b = _pair()
    x = a[key]
    for bad in (x[:-1], x[..., None], x.astype(np.float64), x.astype(bool), np.ma.array(x)):
        with pytest.raises(ValueError):
            check({**a, key: bad}, b)
    if x.ndim == 2:
        with pytest.raises(ValueError):
            check({**a, key: x[:, :-1]}, {**b, key: b[key][:, :-1]})
    del a[key]
    with pytest.raises(ValueError):
        check(a, b)


@pytest.mark.parametrize("key,index,value", [
    ("intersection", (0, 0), -1), ("intersection", (0, 0), 2),
    ("union", (0, 0), 0), ("union", (2, 1), 1),
    ("correct", 0, 0), ("pixels", 2, 1), ("pixels", 0, 518**2+1),
    ("hits", 0, 1), ("hits", 1, 73), ("targets", 1, 457), ("sites", (1, 0), 1369),
])
def test_incompatible_counts(key, index, value):
    a, b = _pair()
    a[key] = a[key].copy()
    a[key][index] = value
    with pytest.raises(ValueError):
        check(a, b)


def test_unpaired_support_and_bin_membership_even_with_equal_totals():
    a, b = _pair()
    a["targets"][[0, 1]] = a["targets"][[1, 0]]
    with pytest.raises(ValueError, match="Unpaired"):
        check(a, b)
    a, b = _pair()
    for field in ("intersection", "union", "correct", "pixels"):
        b[field][[0, 2]] = b[field][[2, 0]]
    with pytest.raises(ValueError, match="Unpaired"):
        check(a, b)


@pytest.mark.parametrize("left,right", [
    (([0], [0]), ([1], [1])),                         # Disjoint class intervals.
    (([0, 1, 2], [0, 1, 3]), ([2, 3, 0], [2, 3, 1])),  # Lower counts exceed n.
    (([0], [1]), ([2], [3])),                         # Upper counts below n.
])
def test_equal_pixels_but_incompatible_truth(left, right):
    a, b = _arm([(6, *left)]), _arm([(6, *right)])
    with pytest.raises(ValueError, match="shared truth"):
        check(a, b)


def test_invalid_per_class_errors_despite_pixel_conservation():
    a = _arm([(2, [0, 1], [0, 0])])
    # Correct=1 and sum(U)=3 still hold, but one error cannot touch class 1 twice.
    a["union"][0, :2] = (1, 2)
    with pytest.raises(ValueError, match="per-class error"):
        check(a, a)


def test_uint64_wraparound_is_rejected_before_casting():
    a, b = _pair()
    a["correct"] = a["correct"].astype(np.uint64)
    a["correct"][0] = np.iinfo(np.uint64).max
    with pytest.raises(ValueError):
        check(a, b)
