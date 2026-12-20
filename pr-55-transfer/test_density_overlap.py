"""Small synthetic PR55-like panels only. No I/O or stored observations."""

import copy
import json
from math import fsum

import numpy as np
import pytest

from density_overlap import compare


# Three contiguous cells per target. The two endpoints can both be visited
# without violating D2. All filler sites are outside the component row.
FILL = [37 * y + x for y in range(4, 37, 2) for x in range(0, 37, 2)]
ROWS = dict(g0=[0, 1], g1=[2, 3], more=[4, 5], fewer=[6],
            same_count_changed=[7], identical=[8])


def panel():
    targets = np.array([0, 2, 3, 5, 6, 7, 6, 8, 6], np.int16)
    labels = np.full((len(targets), 1369), -1, np.int16)
    for i, n in enumerate(targets):
        for j in range(n):
            labels[i, 4*j:4*j+3] = j
    gt0 = np.array([2, 5, 7, 8, 4, 6, 6, 4, 8])
    gt1 = np.array([3, 4, 4, 3, 5, 5, 6, 4, 7])

    def arm(misses0, misses1, covered, repeat=False):
        # Realizable two-class confusion counts and one globally absent class.
        z = np.zeros_like(gt0)
        inter = np.column_stack((gt0 - misses0, gt1 - misses1, z))
        union = np.column_stack((gt0 + misses1, gt1 + misses0, z))
        sites = []
        for i, ids in enumerate(covered):
            selected = [4*j for j in ids]
            if repeat and i == 8:
                selected.append(4*ids[0] + 2)
            sites.append((selected + FILL)[:72])
        return dict(intersection=inter, union=union, pixels=gt0 + gt1,
                    correct=inter.sum(1), hits=np.array(list(map(len, covered))),
                    targets=targets.copy(), sites=np.array(sites, np.int32))

    a = arm([0, 1, 2, 1, 0, 2, 0, 1, 2], [1, 2, 0, 0, 0, 1, 2, 1, 0],
            [[], [0], [0, 1], [1], [0, 1, 2], [1, 2], [0], [1, 2], [2, 3]], True)
    b = arm([0, 1, 2, 2, 2, 0, 1, 0, 1], [0, 2, 0, 0, 1, 1, 1, 2, 2],
            [[], [1], [1], [3, 4], [2, 3], [1], [0, 1, 2], [0, 2], [2, 3]])
    return a, b, labels


def subset(data, keep):
    return {k: v[keep].copy() for k, v in data.items()}


def test_six_groups_and_distinct_hits_with_repeated_visits():
    a, b, labels = panel()
    out = compare(a, b, labels)
    assert out["n"] == 9 and out["active_classes"] == 2
    g = out["groups"]
    assert {k: v["n"] for k, v in g.items()} == {k: len(rows) for k, rows in ROWS.items()}
    assert g["more"] == dict(n=2, improved=1, flat=0, worse=1, net_correct=1,
                             valid_pixels=20, components=13, hits_a=5, hits_b=3,
                             gained=3, lost=1, contribution_pp=g["more"]["contribution_pp"])
    assert g["fewer"]["flat"] == 1 and g["fewer"]["lost"] == 2
    changed = g["same_count_changed"]
    assert changed["gained"] == changed["lost"] == 1
    assert changed["hits_a"] == changed["hits_b"] == 2
    # Same number correct but a different class mix changes the full ratio.
    assert changed["net_correct"] == 0 and changed["contribution_pp"] != 0
    assert g["identical"]["hits_a"] == g["identical"]["hits_b"] == 2
    assert g["identical"]["gained"] == g["identical"]["lost"] == 0
    assert g["identical"]["improved"] == 1
    assert out["crowded"] == dict(
        n=5, improved=2, flat=2, worse=1, net_correct=2, valid_pixels=55,
        components=33, hits_a=10, hits_b=10, gained=4, lost=4,
        contribution_pp=out["crowded"]["contribution_pp"])
    assert g["g0"]["gained"] == g["g0"]["lost"] == 1
    assert g["g1"]["components"] == 8
    for row in [*g.values(), out["crowded"]]:
        assert row["n"] == row["improved"] + row["flat"] + row["worse"]
        assert row["hits_a"] - row["hits_b"] == row["gained"] - row["lost"]


def test_independent_per_image_ratio_and_conservation_with_absent_class():
    a, b, labels = panel()
    r = compare(a, b, labels)
    ia, ua, ib, ub = [d[k][:, :2].sum(0).astype(float) for d in (a, b)
                      for k in ("intersection", "union")]
    direct = 100 * np.mean(ia / ua - ib / ub)
    assert r["miou_a_pct"] == pytest.approx(100 * np.mean(ia / ua))
    assert r["miou_b_pct"] == pytest.approx(100 * np.mean(ib / ub))
    delta_i = a["intersection"][:, :2] - b["intersection"][:, :2]
    delta_u = a["union"][:, :2] - b["union"][:, :2]
    per_image = 100 * np.mean(delta_i * (1/ua + 1/ub)/2
                              - delta_u * (ia + ib)/(2*ua*ub), axis=1)
    for k, indexes in ROWS.items():
        assert r["groups"][k]["contribution_pp"] == pytest.approx(per_image[indexes].sum(), abs=1e-13)
    assert r["crowded"]["contribution_pp"] == pytest.approx(per_image[4:].sum(), abs=1e-13)
    assert r["gap_pp"] == pytest.approx(direct, abs=1e-13)
    assert r["sum_pp"] == fsum(row["contribution_pp"] for row in r["groups"].values())
    assert abs(r["residual_pp"]) < 1e-13
    assert r["gap_pp"] != pytest.approx(100 * np.mean(
        a["intersection"][:, :2] / a["union"][:, :2] - b["intersection"][:, :2] / b["union"][:, :2]))
    for arm in (a, b):
        for k in ("intersection", "union"):
            arm[k] = arm[k][:, :2]
    assert compare(a, b, labels) == r


def test_exact_swap_symmetry_and_order_invariance():
    a, b, labels = panel()
    r, s = compare(a, b, labels), compare(b, a, labels)
    assert r["gap_pp"] == -s["gap_pp"]
    assert r["miou_a_pct"] == s["miou_b_pct"]
    for name in (*ROWS, "crowded"):
        other = {"more": "fewer", "fewer": "more"}.get(name, name)
        x = r[name] if name == "crowded" else r["groups"][name]
        y = s[other] if name == "crowded" else s["groups"][other]
        assert x["improved"] == y["worse"] and x["flat"] == y["flat"]
        assert x["gained"] == y["lost"] and x["lost"] == y["gained"]
        assert x["net_correct"] == -y["net_correct"]
        assert x["contribution_pp"] == -y["contribution_pp"]
    idx = np.array([8, 1, 4, 7, 2, 3, 5, 0, 6])
    a["sites"] = a["sites"][:, ::-1]
    assert compare(subset(a, idx), subset(b, idx), labels[idx]) == r


def test_equal_arms_zero_targets_single_class_and_empty_groups():
    a, _, labels = panel()
    same = compare(a, a, labels)
    assert same["gap_pp"] == same["sum_pp"] == 0
    assert same["groups"]["identical"]["n"] == 5
    assert all(row["contribution_pp"] == 0 for row in same["groups"].values())
    a = subset(a, [0])
    a.update(correct=np.array([5]), intersection=np.array([[5]]), union=np.array([[5]]))
    r = compare(a, a, labels[:1])
    assert r["active_classes"] == 1 and r["miou_a_pct"] == 100
    assert r["groups"]["g0"]["n"] == 1
    for name in ("g1", "more", "fewer", "same_count_changed", "identical"):
        assert not any(r["groups"][name].values())
    assert not any(r["crowded"].values())


def test_zero_valid_row_prediction_only_class_and_all_void_rejection():
    a, b, labels = panel()
    a, b = subset(a, [0, 1]), subset(b, [0, 1])
    for arm in (a, b):
        for k in ("intersection", "union", "correct", "pixels"):
            arm[k][0] = 0
        arm["intersection"][1] = [7, 0, 0]
        arm["union"][1] = [9, 2, 0]
        arm["correct"][1] = 7
    r = compare(a, b, labels[:2])
    assert r["active_classes"] == 2
    assert r["miou_a_pct"] == pytest.approx(100 * 7/18)
    with pytest.raises(ValueError, match="no active"):
        compare(subset(a, [0]), subset(b, [0]), labels[:1])
    b["union"][1] = [9, 0, 2]
    with pytest.raises(ValueError, match="active class sets"):
        compare(a, b, labels[:2])


def test_unsigned_counts_nonmutating_and_public_scalars_only():
    a, b, labels = panel()
    expected = compare(a, b, labels)
    for arm in (a, b):
        for k in arm:
            arm[k] = np.asfortranarray(arm[k], dtype=np.uint32)
            arm[k].flags.writeable = False
        arm["private"] = "SYNTHETIC PRIVATE"
    before = copy.deepcopy((a, b, labels))
    labels.flags.writeable = False
    got = compare(a, b, labels)
    assert json.loads(json.dumps(got, allow_nan=False)) == expected
    for arm, untouched in zip((a, b), before[:2], strict=True):
        for k in arm:
            np.testing.assert_array_equal(arm[k], untouched[k])
    np.testing.assert_array_equal(labels, before[2])

    def check(value):
        if isinstance(value, dict):
            for child in value.values():
                check(child)
        else:
            assert type(value) in (int, float)
    check(got)


def test_large_integer_counts_and_nonstandard_class_width():
    a, b, labels = panel()
    expected = compare(a, b, labels)
    for arm in (a, b):
        for key in ("intersection", "union", "pixels", "correct"):
            arm[key] *= 16_000
        for key in ("intersection", "union"):
            arm[key] = np.pad(arm[key], ((0, 0), (0, 147)))
    r = compare(a, b, labels)
    assert r["gap_pp"] == expected["gap_pp"] and r["active_classes"] == 2
    for name in ROWS:
        assert r["groups"][name]["contribution_pp"] == expected["groups"][name]["contribution_pp"]


@pytest.mark.parametrize("bad", [
    "background", "id_too_large", "missing_id", "small", "large", "label_float",
    "unsigned_labels", "masked", "bad_label_shape", "missing_column", "wrong_hits",
    "repeat_counted_twice", "targets", "pixels", "union", "intersection", "correct",
    "no_rows", "no_classes", "one_dimension", "class_mismatch", "sites_shape", "site_type",
    "site_range", "d2", "duplicate", "oversized", "negative", "count_bool", "matrix_hits",
])
def test_invalid_inputs(bad):
    a, b, labels = panel()
    if bad == "background":
        labels[0, 0] = -2
    elif bad == "id_too_large":
        labels[1, 33] = 2
    elif bad == "missing_id":
        labels[5, 16:19] = -1
    elif bad == "small":
        labels[1, 1] = -1
    elif bad == "large":
        labels[1, 37:60] = 0
    elif bad == "label_float":
        labels = labels.astype(float)
    elif bad == "unsigned_labels":
        labels = labels.astype(np.uint16)
    elif bad == "masked":
        labels = np.ma.array(labels)
    elif bad == "bad_label_shape":
        labels = labels[:, :-1]
    elif bad == "missing_column":
        del a["union"]
    elif bad == "wrong_hits":
        b["hits"][1] = 0
    elif bad == "repeat_counted_twice":
        a["hits"][8] = 3
    elif bad == "targets":
        b["targets"][8] -= 1
    elif bad == "pixels":
        b["pixels"][0] += 1
        b["correct"][0] += 1
        b["intersection"][0, 0] += 1
        b["union"][0, 0] += 1
    elif bad == "union":
        b["union"][4, 1] -= 1
    elif bad == "intersection":
        a["intersection"][1, 1] += 1
    elif bad == "correct":
        a["correct"][3] -= 1
    elif bad == "no_rows":
        a, b, labels = subset(a, []), subset(b, []), labels[:0]
    elif bad == "no_classes":
        a["intersection"] = a["intersection"][:, :0]
    elif bad == "one_dimension":
        b["union"] = b["union"].ravel()
    elif bad == "class_mismatch":
        a["union"] = a["union"][:, :-1]
    elif bad == "sites_shape":
        a["sites"] = a["sites"][:, :71]
    elif bad == "site_type":
        b["sites"] = b["sites"].astype(float)
    elif bad == "site_range":
        b["sites"][0, 1] = 1369
    elif bad == "d2":
        b["sites"][0, 1] = FILL[0] + 1
    elif bad == "duplicate":
        a["sites"][0, 1] = FILL[0]
    elif bad == "oversized":
        a["union"] = a["union"].astype(np.uint64)
        a["union"][0, 0] = np.iinfo(np.uint64).max
    elif bad == "negative":
        a["sites"][0, 0] = -1
    elif bad == "count_bool":
        a["hits"] = a["hits"].astype(bool)
    elif bad == "matrix_hits":
        a["hits"] = a["hits"][:, None]
    with pytest.raises(ValueError):
        compare(a, b, labels)


def test_all_150_classes_active_globally_with_sparse_group_support():
    a, b, labels = panel()
    rng = np.random.default_rng(555)
    # Row 0 activates every class. Other rows have disjoint partial support.
    truth = [np.repeat(np.arange(150), 2)]
    truth.extend(rng.integers(i * 10, i * 10 + 10, size=60 + i) for i in range(1, 9))
    for arm in (a, b):
        intersection, union = [], []
        for target in truth:
            pred = np.where(rng.random(len(target)) < .6, target, rng.permutation(target))
            hits = np.bincount(target[pred == target], minlength=150)
            intersection.append(hits)
            union.append(np.bincount(target, minlength=150)
                         + np.bincount(pred, minlength=150) - hits)
        arm["intersection"], arm["union"] = np.array(intersection), np.array(union)
        arm["correct"] = arm["intersection"].sum(1)
        arm["pixels"] = np.array(list(map(len, truth)))
    r = compare(a, b, labels)
    assert r["active_classes"] == 150
    direct = [100 * np.mean(d["intersection"].sum(0) / d["union"].sum(0)) for d in (a, b)]
    assert r["gap_pp"] == pytest.approx(direct[0] - direct[1], abs=1e-12)
    assert abs(r["residual_pp"]) < 1e-12
    permutation = rng.permutation(150)
    for d in (a, b):
        for key in ("intersection", "union"):
            d[key] = d[key][:, permutation]
    assert compare(a, b, labels) == r
