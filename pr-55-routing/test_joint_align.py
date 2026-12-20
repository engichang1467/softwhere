"""Synthetic PR55 cross-seed alignment and exhaustive shared-route checks."""

from fractions import Fraction
from itertools import permutations, product
from types import SimpleNamespace

import numpy as np
import pytest

import joint_align
from joint_align import aligned
from routing_cohorts import measure


_NAMES = ("replay", "live_exchange", "control", "exchange", "live_replay")
_PAIR = ("live_replay", "live_exchange")
_SCENES = ("z", "a", "z", "a")
_TARGETS = (6, 5, 8, 7)
_SHUFFLE = (3, 2, 1, 0)


def _grids(targets):
    grids = np.full((len(targets), 1369), -1, np.int16)
    for i, count in enumerate(targets):
        grids[i, :3*count] = np.repeat(np.arange(count), 3)
    return grids


def _panel(seed, order=(0, 1, 2, 3)):
    idx = np.array(order, np.int64)
    keys = [f"k{i}" for i in order]
    scenes = [_SCENES[i] for i in order]
    a = {}
    for j, name in enumerate(_NAMES):
        row = np.arange(4)
        x, y = 12+row, 13+row
        errors = (row+2*j+seed) % 5
        hits = (2*row+3*j+seed) % (np.array(_TARGETS)+1)
        a[name] = dict(intersection=np.column_stack((x-errors, y))[idx].astype(np.uint16),
                       union=np.column_stack((x, y+errors))[idx].astype(np.uint64),
                       correct=(x+y-errors)[idx].astype(np.int16),
                       pixels=(x+y)[idx].astype(np.uint32),
                       targets=np.asarray(_TARGETS, np.uint8)[idx], hits=hits[idx].astype(np.uint8),
                       sites=object(), scores=object())
    a["unused"] = object()
    return SimpleNamespace(seed=seed, keys=keys, scenes=scenes, labels=_grids(_TARGETS)[idx], arms=a)


def _expected(seed, names, units, z):
    # Construct totals from the original image formulas, independent of
    # cohort, key matching and the incoming array order.
    errors, hits = 0, 0
    for r, u in enumerate(units):
        j = _NAMES.index(names[z[u]])
        errors += (r+2*j+seed) % 5
        if _TARGETS[r] >= 6:
            hits += (2*r+3*j+seed) % (_TARGETS[r]+1)
    value = 50 * (Fraction(54-errors, 54) + Fraction(58, 58+errors))
    return dict(miou=float(value), pixel=float(Fraction(100*(112-errors), 112)),
                covered=hits, components=21, crowded=float(Fraction(100*hits, 21)),
                counts=[z.count(j) for j in range(len(names))],
                images=[sum(z[u] == j for u in units) for j in range(len(names))])


@pytest.mark.parametrize("names", [_PAIR, tuple(reversed(_NAMES))])
@pytest.mark.parametrize("grouped", [True, False])
def test_all_joint_routes_on_shuffled_panels(names, grouped):
    a, b = _panel(42), _panel(43, _SHUFFLE)
    for panel in (a, b):
        panel.labels.flags.writeable = False
        for name in names:
            for v in panel.arms[name].values():
                if isinstance(v, np.ndarray):
                    v.flags.writeable = False
    batches = aligned(a, b, names, grouped)
    units = [0, 1, 0, 1] if grouped else [0, 1, 2, 3]
    n = max(units)+1
    for batch in batches:
        assert set(batch) == {"I", "U", "correct", "pixels", "hits", "targets", "unit"}
        assert all(v.dtype == np.int64 for v in batch.values())
        assert batch["unit"].tolist() == units
        assert batch["targets"].tolist() == ([14, 7] if grouped else [6, 0, 8, 7])
        assert batch["hits"].shape == (n, len(names))
    for z in product(range(len(names)), repeat=n):
        for seed, batch in zip((42, 43), batches, strict=True):
            assert measure(batch, z) == _expected(seed, names, units, z)


@pytest.mark.parametrize("grouped", [True, False])
def test_all_second_permutations_and_noncanonical_first_order(grouped):
    order = (1, 3, 2, 0)
    a = _panel(42, order)
    reference = aligned(a, _panel(43, order), _PAIR, grouped)
    assert reference[0]["unit"].tolist() == ([0, 0, 1, 1] if grouped else list(range(4)))
    for perm in permutations(range(4)):
        for b, ref in zip(aligned(a, _panel(43, perm), _PAIR, grouped), reference, strict=True):
            for k in ref:
                np.testing.assert_array_equal(b[k], ref[k])


def test_shared_route_may_miss_a_target_that_separate_optima_reach():
    a, b = _panel(42), _panel(43, _SHUFFLE)
    for panel, favorite in ((a, 0), (b, 1)):
        for j, k in enumerate(_PAIR):
            row = panel.arms[k]
            row["hits"][:] = row["targets"] if j == favorite else 0
    left, right = aligned(a, b, _PAIR)
    scores = [(measure(left, z)["covered"], measure(right, z)["covered"])
              for z in product(range(2), repeat=2)]
    assert set(scores) == {(21, 0), (14, 7), (7, 14), (0, 21)}
    assert max(map(min, scores)) == 7


def _repeat(targets, hits, together):
    n = len(targets)
    pair = []
    for seed in (42, 43):
        p = np.ones(n, dtype=np.uint8)
        row = dict(intersection=p[:, None], union=p[:, None], pixels=p, correct=p,
                   hits=np.array(hits, np.uint8), targets=np.array(targets, np.uint16))
        keys = [str(i) for i in range(n)]
        pair.append(SimpleNamespace(seed=seed, keys=keys, scenes=["same"]*n if together else keys,
                                    labels=_grids(targets), arms=dict.fromkeys(_PAIR, row)))
    return pair


def test_zero_targets_and_joint_problem_boundaries():
    b, _ = aligned(*_repeat([0], [0], True), _PAIR)
    assert measure(b, [0])["crowded"] is None
    b, _ = aligned(*_repeat([72, 72], [72, 72], True), _PAIR)
    assert b["hits"].tolist() == [[144, 144]]
    panels = _repeat([72, 72, 6], [72, 72, 1], True)
    with pytest.raises(ValueError, match="hit-count"):
        aligned(*panels, _PAIR)
    assert aligned(*panels, _PAIR, grouped=False)[0]["hits"].max() == 72
    # 138*72 + 63 = 9999. An additional hit must fail even on one seed.
    a, b = _repeat([72]*139, [72]*138+[63], False)
    assert aligned(a, b, _PAIR)[1]["hits"].max(1).sum() == 9999
    b.arms[_PAIR[1]]["hits"][-1] = 64
    with pytest.raises(ValueError, match="hit-count"):
        aligned(a, b, _PAIR)


def test_cross_seed_pixel_swaps_and_incompatible_truth_fail_before_grouping():
    a, b = _panel(42), _panel(43)
    for k in _PAIR:
        row = b.arms[k]
        for field in ("intersection", "union", "correct", "pixels"):
            row[field][[0, 2]] = row[field][[2, 0]]
    with pytest.raises(ValueError, match="valid pixels"):
        aligned(a, b, _PAIR)
    # Perfect but incompatible ground-truth histograms with equal valid counts.
    a, b = _panel(42), _panel(43)
    for panel, col in ((a, 0), (b, 1)):
        for k in _PAIR:
            row = panel.arms[k]
            row["intersection"][0] = row["union"][0] = [25*col, 25*(1-col)]
            row["correct"][0] = 25
    with pytest.raises(ValueError, match="class counts"):
        aligned(a, b, _PAIR)



@pytest.mark.parametrize("bad", ["order", "seed", "duplicate", "first_duplicate", "different", "blank",
                                 "scene", "empty_scene", "scene_len", "component", "uint_labels",
                                 "masked", "missing_row", "too_many_columns", "unknown_fit"])
def test_reject_bad_panel_or_component_identity_even_in_image_mode(bad):
    a, b = _panel(42), _panel(43, _SHUFFLE)
    if bad == "order":
        a, b = b, a
    elif bad == "seed":
        b.seed = 43.
    elif bad == "duplicate":
        b.keys[-1] = b.keys[0]
    elif bad == "first_duplicate":
        a.keys[0] = a.keys[1]
    elif bad == "different":
        b.keys[0] = "other"
    elif bad == "blank":
        a.keys[0] = b.keys[-1] = " "
    elif bad == "scene":
        b.scenes[:] = ["renamed"+s for s in b.scenes]
    elif bad == "empty_scene":
        a.scenes[0] = b.scenes[-1] = ""
    elif bad == "scene_len":
        b.scenes.pop()
    elif bad == "component":
        b.labels[0, :6] = b.labels[0, :6][::-1]
    elif bad == "uint_labels":
        b.labels = b.labels.astype(np.uint16)
    elif bad == "masked":
        a.labels = np.ma.array(a.labels)
    elif bad == "missing_row":
        b.labels = b.labels[:-1]
    elif bad == "too_many_columns":
        b.labels = np.pad(b.labels, ((0, 0), (0, 1)))
    elif bad == "unknown_fit":
        del b.arms[_PAIR[-1]]
    with pytest.raises(ValueError):
        aligned(a, b, _PAIR, grouped=False)


@pytest.mark.parametrize("bad", ["missing", "short", "long", "negative", "index", "sparse_target"])
def test_identical_corruption_of_both_seeds_is_not_a_valid_component_grid(bad):
    a, b = _panel(42), _panel(43)
    for p in (a, b):
        if bad == "missing":
            p.labels[1, :3] = -1
        elif bad == "short":
            p.labels[1, 0] = -1
        elif bad == "long":
            p.labels[1, 20:46] = 0
        elif bad == "negative":
            p.labels[1, 0] = -2
        elif bad == "index":
            p.labels[1, 0] = np.iinfo(np.int16).max
        elif bad == "sparse_target":
            for k in _PAIR:
                p.arms[k]["targets"][1] = 4
                p.arms[k]["hits"][1] = 0
    with pytest.raises(ValueError):
        aligned(a, b, _PAIR)


@pytest.mark.parametrize("bad", ["uint_overflow", "masked", "bool", "float", "missing", "negative",
                                 "extra", "short", "rank", "bad_classes", "void_inconsistency",
                                 "sparse_overhit"])
def test_reject_count_tampering_before_reindex_or_filter(bad):
    a, b = _panel(42), _panel(43, _SHUFFLE)
    row = b.arms[_PAIR[1]]
    if bad == "uint_overflow":
        row["union"][0, 0] = np.iinfo(np.uint64).max
    elif bad == "masked":
        row["hits"] = np.ma.array(row["hits"])
    elif bad == "bool":
        row["correct"] = row["correct"].astype(bool)
    elif bad == "float":
        row["pixels"] = row["pixels"].astype(float)
    elif bad == "missing":
        del row["targets"]
    elif bad == "negative":
        row["correct"][0] = -1
    elif bad == "extra":
        row["pixels"] = np.append(row["pixels"], 0)
    elif bad == "short":
        row["hits"] = row["hits"][:-1]
    elif bad == "rank":
        row["intersection"] = row["intersection"][:, 0]
    elif bad == "bad_classes":
        row["union"] = np.pad(row["union"], ((0, 0), (0, 1)))
    elif bad == "void_inconsistency":
        row["correct"][2] = 0
    elif bad == "sparse_overhit":
        row["hits"][2] = 6
    with pytest.raises(ValueError):
        aligned(a, b, _PAIR)


@pytest.mark.parametrize("names", [(), (_PAIR[0],), _PAIR*2, _NAMES[:3], ("", "replay"),
                                  ("replay", "replay"), ("replay", []), list(_PAIR)])
def test_reject_bad_fit_domains(names):
    with pytest.raises(ValueError):
        aligned(_panel(42), _panel(43), names)


def test_partition_and_inputs_are_checked_independently(monkeypatch):
    original = joint_align.cohort
    calls = []

    def bad_partition(rows, names, scenes, grouped):
        assert tuple(rows) == _PAIR
        assert all(set(row) == {"intersection", "union", "pixels", "correct", "hits", "targets"}
                   for row in rows.values())
        b = original(rows, names, scenes, grouped)
        calls.append(b)
        if len(calls) == 2:
            b["unit"] = b["unit"][::-1]
        return b

    monkeypatch.setattr(joint_align, "cohort", bad_partition)
    with pytest.raises(ValueError, match="partition"):
        aligned(_panel(42), _panel(43, _SHUFFLE), _PAIR)
    assert len(calls) == 2
