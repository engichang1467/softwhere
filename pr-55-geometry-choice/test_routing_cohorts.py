"""Synthetic checks only. Compare every route against pooled pixel sets."""

from fractions import Fraction
from itertools import product
import json

import numpy as np
import pytest

from routing_cohorts import cohort, measure


_TRUTH = [[0, 0, 1, 2, 1], [1, 0, 0], [2, 1, 1, 2, 1, 0, 2], []]
_SCENES = [(3, 4), 0, (3, 4), "last"]
_TARGETS = [5, 4, 7, 0]


def _fixture(a=3):
    arms, predictions = {}, {}
    for j in range(a):
        name = f"arm{j}"
        predictions[name] = pred = [
            [(v + (k+j+2*r) % (j+2)) % 3 for k, v in enumerate(row)]
            for r, row in enumerate(_TRUTH)]
        i, u, correct = [], [], []
        for truth, guess in zip(_TRUTH, pred, strict=True):
            t, g = np.array(truth), np.array(guess)
            i.append([np.sum((t == c) & (g == c)) for c in range(3)])
            u.append([np.sum((t == c) | (g == c)) for c in range(3)])
            correct.append(np.sum(t == g))
        arms[name] = dict(intersection=np.array(i, np.uint16), union=np.array(u, np.uint64),
                          pixels=np.array(list(map(len, _TRUTH)), np.int32),
                          correct=np.array(correct), targets=np.array(_TARGETS, np.uint8),
                          hits=np.array([5-j, j, [2, 0, 5, 7, 3][j], 0], np.int8))
    return arms, tuple(reversed(arms)), predictions


def _reference(arms, names, predictions, unit, route):
    # Rebuild each pixel pair independently from the selected synthetic rows.
    chosen = [names[route[j]] for j in unit]
    pixels, covered, components = [], 0, 0
    for r, key in enumerate(chosen):
        pixels.extend(zip(_TRUTH[r], predictions[key][r], strict=True))
        if _TARGETS[r] >= 6:
            covered += int(arms[key]["hits"][r])
            components += _TARGETS[r]
    total = Fraction()
    for c in range(3):
        truth = {r for r, (x, _) in enumerate(pixels) if x == c}
        guess = {r for r, (_, x) in enumerate(pixels) if x == c}
        total += Fraction(len(truth & guess), len(truth | guess))
    return dict(miou=float(total*100/3), pixel=float(Fraction(100*sum(x == y for x, y in pixels), len(pixels))),
                crowded=float(Fraction(100*covered, components)), covered=covered, components=components,
                counts=[route.count(j) for j in range(len(names))], images=[chosen.count(k) for k in names])


@pytest.mark.parametrize("a", [2, 3, 5])
@pytest.mark.parametrize("grouped", [True, False])
def test_exhaustive_routes_against_pooled_raw_pixel_oracle(a, grouped):
    arms, names, predictions = _fixture(a)
    for arm in arms.values():
        for x in arm.values():
            x.flags.writeable = False
    b = cohort(arms, names, _SCENES, grouped)
    unit = [0, 1, 0, 2] if grouped else [0, 1, 2, 3]
    n = len(set(unit))
    assert set(b) == {"I", "U", "hits", "pixels", "correct", "targets", "unit"}
    assert b["unit"].tolist() == unit
    assert all(x.dtype == np.int64 for x in b.values())
    assert b["I"].shape == b["U"].shape == (n, a, 3)
    assert b["hits"].shape == b["correct"].shape == b["pixels"].shape == (n, a)
    assert b["targets"].tolist() == ([7, 0, 0] if grouped else [0, 0, 7, 0])
    assert b["hits"][unit[2]].tolist() == [int(arms[k]["hits"][2]) for k in names]
    for x in b.values():
        x.flags.writeable = False
    for route in product(range(a), repeat=n):
        actual = measure(b, route)
        assert actual == _reference(arms, names, predictions, unit, route)
        assert json.loads(json.dumps(actual, allow_nan=False)) == actual
    assert measure(b, np.zeros(n, np.uint64)) == measure(b, [0]*n)


def test_filter_before_pooling_even_when_sparse_images_sum_to_six():
    arms, names, _ = _fixture()
    for row in arms.values():
        row["targets"][:] = [3, 3, 6, 0]
        row["hits"][:] = [3, 3, 6, 0]
    b = cohort(arms, names, [7, 7, 2, 2])
    assert b["targets"].tolist() == [0, 6]
    assert b["hits"].tolist() == [[0]*3, [6]*3]
    assert measure(b, [1, 1])["crowded"] == 100
    assert all(arm["hits"][0] == 3 for arm in arms.values())


def test_void_image_and_single_class_identical_arms_without_crowded_images():
    p = np.array([0, 1, 5], np.uint8)
    arm = dict(intersection=p[:, None], union=p[:, None], pixels=p, correct=p,
               hits=p, targets=p)
    b = cohort({"a": arm, "b": arm}, ("a", "b"), [8, 5, 5])
    assert b["pixels"].tolist() == [[0, 0], [6, 6]]
    for route in product(range(2), repeat=2):
        stats = measure(b, route)
        assert stats["miou"] == stats["pixel"] == 100.
        assert stats["crowded"] is None and stats["covered"] == stats["components"] == 0
        assert sum(stats["images"]) == 3 and sum(stats["counts"]) == 2
        json.dumps(stats, allow_nan=False)


def test_exact_union_ceiling_unsigned_widening_and_single_scene():
    whole, tail = divmod(600_000_000, 518**2)
    p = np.array([518**2]*whole + [tail], np.uint32)
    zero, one = np.zeros_like(p), np.ones_like(p)
    arms = {}
    for j, correct in enumerate((zero, one)):
        arms[j] = dict(intersection=np.column_stack((correct, zero)), union=np.column_stack((p, p-correct)),
                       pixels=p, correct=correct, hits=np.full(len(p), 7, np.uint8),
                       targets=np.full(len(p), 8, np.uint8))
    b = cohort(arms, (0, 1), [0]*len(p))
    assert b["I"].shape == (1, 2, 2)
    assert b["U"].max(1).sum() == 1_200_000_000
    assert measure(b, [0])["miou"] == 0.
    r = measure(b, [1])
    assert r["miou"] == float(Fraction(50*len(p), 600_000_000))
    assert r["images"] == [0, len(p)] and r["covered"] == 7*len(p) and r["crowded"] == 87.5
    p[-1] += 1
    for row in arms.values():
        row["union"][-1] += 1
    with pytest.raises(ValueError, match="union mass"):
        cohort(arms, (0, 1), [0]*len(p))



def test_label_or_pixel_mismatch_cannot_cancel_within_a_scene():
    p = np.array([4, 4])
    zero = np.zeros(2, np.int64)
    counts = np.diag(p)
    arms = {k: dict(intersection=x, union=x, correct=p, pixels=p, hits=zero, targets=zero)
            for k, x in enumerate([counts, counts[::-1]])}
    with pytest.raises(ValueError, match="truth histogram"):
        cohort(arms, (0, 1), [1, 1])
    q = np.array([3, 5])
    arms[1].update(pixels=q, correct=q, intersection=np.diag(q), union=np.diag(q))
    with pytest.raises(ValueError, match="dense counts"):
        cohort(arms, (0, 1), [1, 1])


def test_reject_missing_support_including_a_prediction_only_class():
    # Class 1 can disappear on an allowed route even though its maximum union is positive.
    p, z = np.array([3]), np.array([0])
    arms = {0: dict(intersection=np.array([[3, 0]]), union=np.array([[3, 0]]), correct=p,
                    pixels=p, hits=z, targets=z),
            1: dict(intersection=np.array([[0, 0]]), union=np.array([[3, 3]]), correct=z,
                    pixels=p, hits=z, targets=z)}
    with pytest.raises(ValueError, match="support"):
        cohort(arms, (0, 1), [0])


@pytest.mark.parametrize("bad", ["targets", "hits", "too_many", "negative", "uint", "type", "masked",
                                 "bool", "missing", "shape", "classes", "pixels", "union", "correct"])
def test_reject_bad_image_counts_even_on_sparse_rows(bad):
    arms, names, _ = _fixture()
    x = arms[names[0]]
    if bad == "targets":
        x["targets"][0] = 4
    elif bad == "hits":
        x["hits"][0] = 6
    elif bad == "too_many":
        for row in arms.values():
            row["targets"][2] = 75
        x["hits"][2] = 73
    elif bad == "negative":
        x["hits"][1] = -1
    elif bad == "uint":
        x["union"][0, 0] = np.iinfo(np.uint64).max
    elif bad == "type":
        x["pixels"] = x["pixels"].astype(float)
    elif bad == "masked":
        x["correct"] = np.ma.array(x["correct"])
    elif bad == "bool":
        x["hits"] = x["hits"].astype(bool)
    elif bad == "missing":
        del x["union"]
    elif bad == "shape":
        x["intersection"] = x["intersection"].T
    elif bad == "classes":
        x["intersection"] = np.zeros((4, 151), int)
    elif bad == "pixels":
        x["pixels"][2] += 1
    elif bad == "union":
        x["union"][2] = 0
    elif bad == "correct":
        x["correct"][3] = 1
    with pytest.raises(ValueError):
        cohort(arms, names, _SCENES)


@pytest.mark.parametrize("names, scenes, grouped", [
    (("arm0",), _SCENES, True), (("arm1", "arm1"), _SCENES, True),
    (("arm0", "unknown"), _SCENES, True), (tuple(range(6)), _SCENES, True),
    (("arm0", "arm1"), [1, 2], True), (("arm0", "arm1"), [0, 1, [], 2], False),
    (("arm0", "arm1"), [], True), (("arm0", "arm1"), [1]*2501, True),
    (("arm0", "arm1"), "abcd", True), (("arm0", "arm1"), _SCENES, 1),
])
def test_bad_domains(names, scenes, grouped):
    arms, _, _ = _fixture()
    with pytest.raises(ValueError):
        cohort(arms, names, scenes, grouped)


@pytest.mark.parametrize("route", [
    [], [0, 1], [0, 1, 0, 0], [-1, 0, 0], [0, 3, 0], [1, True, 0], [0, 1., 1],
    [0, 2**64, 1], np.ones(3, bool), np.ones((3, 1), int), np.ma.array([0, 0, 0]),
    np.array([0, 1, np.iinfo(np.uint64).max], np.uint64), np.array([0., 1., np.nan]),
])
def test_reject_malformed_or_partial_route(route):
    arms, names, _ = _fixture()
    with pytest.raises(ValueError):
        measure(cohort(arms, names, _SCENES), route)


@pytest.mark.parametrize("bad", ["unit_order", "unit_missing", "unit_range", "unit_type", "overflow",
                                 "targets", "crowded", "pixels", "correct", "shape", "missing", "extra"])
def test_recheck_batch_before_indexing_even_unused_arms(bad):
    arms, names, _ = _fixture()
    b = cohort(arms, names, _SCENES)
    if bad == "unit_order":
        b["unit"][:] = [2, 1, 2, 0]
    elif bad == "unit_missing":
        b["unit"][:] = [0, 1, 0, 1]
    elif bad == "unit_range":
        b["unit"][-1] = 3
    elif bad == "unit_type":
        b["unit"] = b["unit"].astype(float)
    elif bad == "overflow":
        b["U"] = b["U"].astype(np.uint64)
        b["U"][0, 2, 0] = np.iinfo(np.uint64).max
    elif bad == "targets":
        b["targets"][0] = 4
    elif bad == "crowded":
        b["hits"][1, 2] = 1
    elif bad == "pixels":
        b["pixels"][0, 2] += 1
    elif bad == "correct":
        b["correct"][-1, 2] = -1
    elif bad == "shape":
        b["I"] = b["I"][:, :, :1]
    elif bad == "missing":
        del b["unit"]
    elif bad == "extra":
        b["unexpected"] = 0
    with pytest.raises(ValueError):
        measure(b, [0, 0, 0])
