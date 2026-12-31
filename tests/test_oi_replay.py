"""Offline edge cases. No model checkpoints, network calls or natural records."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tools import oi_failure as f
from tools import oi_replay as audit


@pytest.mark.parametrize(
    ("left", "right", "values"),
    [
        ((1, 0), (2, 0), (1, 1, 1, 1)),
        ((2, -1), (1, 0), (0, 0, 1, 1)),
        ((0, 1), (2, 0), (0, 1, 1, 1)),
        ((0, 2), (0, 1), (0, 0, 1, 1)),
        ((1, 2), (0, -1), (0, 0, 0, 1)),
        ((0, 0), (-1, -1), (0, 0, 0, 0)),
    ],
)
def test_ladder(left, right, values):
    r = f.opportunities([left, right])
    assert tuple(r[k] for k in ("top", "assigned", "matching", "union")) == values
    assert r["order_mean"] == (r["top"] + r["reversed"]) / 2


def test_all_256_assignments_and_reversals():
    for a, b, c, d in product((-1, 0, 1, 2), repeat=4):
        arms = [[a, b], [c, d]]
        x = f.opportunities(arms)
        rev = f.opportunities(arms[::-1])
        assert x["top"] == rev["reversed"]
        assert x["assigned"] == int(1 in arms[0] and 2 in arms[1])
        assert x["matching"] == max(x["assigned"], rev["assigned"])
        assert x["union"] == rev["union"] == int(1 in a_list(arms) and 2 in a_list(arms))
        assert x["order_mean"] == rev["order_mean"]
        assert x["wrong_only"] == rev["right_only"]


def a_list(arms):
    return [v for row in arms for v in row]


@pytest.mark.parametrize(
    ("a", "b", "category"),
    [(2, 2, "both_alt"), (2, 0, "right_only"), (-1, 2, "wrong_only"), (1, -1, "neither")],
)
def test_collapse_categories(a, b, category):
    z = f.opportunities([[1, a], [1, b]])
    assert z[category] == 1 and z["collapsed"]
    assert z["matching"] == z["union"] == int(category != "neither")
    assert z["collapsed_saved"] == int(b == 2)


def box(x, width=6):
    return {"box": [x, 0, x + width, 6]}


def test_strict_trigger_and_inclusive_alternative():
    assert not f.collision([box(0), box(2)])
    assert not f.collision([box(0), None])
    assert f.collision([box(0), box(1)])
    tops = [box(0), box(1)]
    assert f.choose(tops, box(2), 0) == ([box(0), box(2)], True)
    assert f.choose(tops, box(2), 1) == (tops, False)
    assert f.choose(tops, None, 1) == (tops, False)


def test_fractional_repair_rescue_without_labels():
    m = np.zeros((f.SIZE, f.SIZE), np.uint8)
    m[:7, :7] = 1
    m[:7, 40:48] = 2
    v = f.photo(
        [[box(0), box(40)], [box(1), box(40)]],
        [None, None],
        [None, None],
        [[2, 3], [42, 3]],
        m,
        [0, 1],
    )
    p = v["repairs"]["displaced"]
    assert p["success"] == p["rescues"] == p["rescued_collapse"] == 0.5
    assert p["harms"] == 0 and p["changed"] == 1
    assert v["repairs"]["generic"]["success"] == 0
    assert v["reach"]["assigned"] == 1 and v["trigger"]["collapsed"] == 1
    m[3, 43] = 0
    assert f.where([43.99, 3.2], m, [0, 1]) == 0
    assert f.where(None, m, [1, 0]) == -1
    assert f.where([42, 3], m, [1, 0]) == 1
    with pytest.raises(ValueError):
        f.where([518, 5], m, [0, 1])


def test_nonoracle_harm_and_control_opportunity():
    m = np.zeros((f.SIZE, f.SIZE), np.uint8)
    m[3, 3] = 1
    m[3, 4] = 2
    p = [[box(0), box(40)], [box(1), box(40)]]
    v = f.photo(p, [None, None], [None, None], [[3, 3], [4, 3]], m, [0, 1])
    assert v["repairs"]["displaced"]["harms"] == 1
    assert v["repairs"]["displaced"]["success"] == 0
    assert v["repairs"]["generic"]["success"] == 1
    assert v["contrasts"][1:3] == [-1, -1]


@pytest.mark.parametrize(
    ("xy", "uv", "expected"),
    [
        ((0, 300), (120, 300), "distance"),
        ((0, 300), (150, 160), "joint"),
        ((0, 30), (0, 80), "separation"),
        ((0, 80), (0, 30), "separation"),
        ((0, 30), (0, 30), "separation"),
        ((0, 300), (0, None), "missing"),
        ((0, 300), (0, 300), "tp"),
    ],
)
def test_disjoint_flags(xy, uv, expected):
    def coords(arg):
        return [(x, 0) if x is not None else None for x in arg]

    v = f.verification(coords(xy), coords(uv), True, False)
    assert v[expected] == 1
    assert v["fn"] == int(expected != "tp")
    z = f.verification(coords(xy), coords(uv), False, False)
    assert z["extra_fp_without_distance"] == int(expected == "distance")
    assert z["extra_fp_without_separation"] == int(expected == "separation")


def test_threshold_equality():
    cut = f.THRESHOLD * np.hypot(f.SIZE, f.SIZE)
    assert f.verification([(0, 0), (cut, 0)], [(0, cut), (cut, cut)], True, True)["tp"] == 1


def test_asymmetric_paired_resampling():
    x = np.random.default_rng(2).integers(-2, 3, (450, 2, 6)) / 2
    result = f.intervals(x, 601)
    rng = np.random.Generator(np.random.PCG64(112))
    draws = []
    for _ in range(601):
        w = np.bincount(rng.integers(450, size=450), minlength=450)
        draws.append((x * w[:, None, None]).sum(axis=0) * 100 / 450)
    ends = np.quantile(draws, [0.025, 0.975, 0.05 / 12, 1 - 0.05 / 12], axis=0)
    for j, k in enumerate(f.CONTRASTS):
        for i in (0, 1):
            np.testing.assert_allclose(result[i][k][1:], ends[: 4 if j < 3 else 2, i, j], atol=1e-11)
    with pytest.raises(ValueError):
        f.intervals(x[:-1], 1)


def test_strict_priority_and_gate():
    effects = [{k: [1, 1, 1, 1, 1] for k in f.PRIMARY} for _ in (0, 1)]
    assert f.decide(effects) == ("proposals", True)
    effects[0]["repair_generic"][3] = 0
    effects[1]["priority"][3] = 0
    assert f.decide(effects) == ("unresolved", False)
    for item in effects:
        item["priority"] = [-5, -6, -4, -7, -3]
    assert f.decide(effects) == ("verifier", False)


def test_mask_and_snapshot_integrity(tmp_path: Path):
    m = np.zeros((518, 518), np.uint8)
    m[0, 0] = 1
    m[1, 1] = 2
    r = {"rgb": "f" * 64, "mask": audit.sha256(m.tobytes()).hexdigest(), "areas": [1, 1]}
    path = tmp_path / (r["rgb"] + ".png")
    Image.fromarray(m).save(path)
    assert np.array_equal(audit.mask_for(tmp_path, r), m)
    m[0, 0] = 2
    Image.fromarray(m).save(path)
    with pytest.raises(ValueError, match="mask integrity"):
        audit.mask_for(tmp_path, r)
    for k in audit.BINDINGS:
        p = tmp_path / k
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(b"fixture")
    pins = {k: audit.digest(tmp_path / k) for k in audit.BINDINGS}
    audit.check_bindings(tmp_path, pins)
    (tmp_path / "lock.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed commitment"):
        audit.check_bindings(tmp_path, pins)


def test_group_protection():
    assert audit.bounded_rate(100, 9) is None and audit.bounded_rate(100, 91) is None
    assert audit.bounded_rate(29, 12) is None
    assert audit.bounded_rate(30, 10) == 35
    with pytest.raises(ValueError):
        audit.validate({"secret": "private"})


def test_complementary_count_protection():
    cells = [(35, [(35, 50)]), (45, [(45, 50)])]
    assert not audit.ambiguous(cells, 39)
    assert audit.ambiguous([(100, [(100, 50)])] * 2, 100)
    assert not audit.ambiguous([(100, [(100, 50)])] * 2, 96)
