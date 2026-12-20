"""Synthetic PR #58 checks, including explicit expansion of linked scene draws."""

import json
from math import inf, nextafter

import numpy as np
import pytest

from lookwhere import dense_tile_stats as stats


N = 2019
# One pair straddles the crowded threshold, another links two crowded images.
SCENES = [f"scene-{i % 2010}" for i in range(N)]
SCENES[810], SCENES[2010] = SCENES[2010], SCENES[810]
SCENES[430], SCENES[2011] = SCENES[2011], SCENES[430]
TARGETS = np.repeat([11, 10, 4, 3, 2, 1, 0], [389, 421, 488, 58, 1, 1, 661])
CENTERS = np.array([r * 37 + c for r in (2, 6, 11, 16, 20, 25, 30, 34)
                    for c in (2, 6, 10, 14, 18, 22, 26, 30, 34)])
METHODS = ("grid", "native", "matched", "soft", "soft_shift", "teacher", "teacher_shift")
METRICS = ("miou", "pixel_accuracy", "small_recall", "crowded_recall")


def _hits(crowded, small):
    values = TARGETS.copy()
    for lo, hi, n in ((0, 810, crowded), (810, 1356, small - crowded)):
        q, r = divmod(n, hi - lo)
        values[lo:hi] = q + (np.arange(hi - lo) < r)
    return values


def _capacity(difference=43):
    matched = _hits(5559, 7171)
    center = _hits(3304, 4122)
    maximum = matched.copy()
    if np.isscalar(difference):
        maximum[:abs(difference)] += np.sign(difference)
    else:
        maximum[:810] += difference
    sites = CENTERS + (np.arange(72) < (maximum - center)[:, None])
    return dict(targets=TARGETS.copy(), center_hits=center, maximum=maximum,
                reachable=np.minimum(maximum + 1, TARGETS), sites=sites), matched


def _expand(draws):
    groups = {}
    for i, key in enumerate(SCENES):
        groups.setdefault(key, []).append(i)
    members = [groups[k] for k in sorted(groups)]
    rng = np.random.Generator(np.random.PCG64(42))
    for sample in rng.integers(2010, size=(draws, 2010)):
        yield np.array([i for j in sample for i in members[j]])


def test_ceiling_pools_counts_and_resamples_whole_scenes():
    cap, matched = _capacity()
    result = stats.geometry(cap, matched, SCENES, draws=137)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    samples = []
    for ix in _expand(137):
        rows = ix[TARGETS[ix] >= 6]
        samples.append(100 * (cap["maximum"][rows] - matched[rows]).sum() / TARGETS[rows].sum())
    low, high = np.quantile(samples, [.025, .975])
    assert result["pass"] is True
    assert result == pytest.approx(dict(
        images=2019, scenes=2010, crowded_images=810, targets=8489, reachable=6412,
        maximum=5602, center_hits=3304, matched_hits=5559, inaccessible=2077, competition=810,
        ceiling_pct=100 * 5602 / 8489, center_pct=100 * 3304 / 8489, matched_pct=100 * 5559 / 8489,
        delta=100 * 43 / 8489, low=low, high=high, **{"pass": True}), abs=1e-12)
    ix = np.random.default_rng(3).permutation(N)
    reordered = {k: v[ix] for k, v in cap.items()}
    assert stats.geometry(reordered, matched[ix], np.asarray(SCENES)[ix], draws=137) == result


def test_ceiling_requires_43_net_hits_and_positive_lower_bound():
    below = stats.geometry(*_capacity(42), SCENES, draws=137)
    assert below["low"] > 0 and below["delta"] < .5 and not below["pass"]
    zero = stats.geometry(*_capacity(0), SCENES, draws=137)
    assert zero["low"] == zero["delta"] == zero["high"] == 0 and not zero["pass"]
    short = stats.geometry(*_capacity(-810), SCENES, draws=137)
    assert short["high"] < 0 and not short["pass"]
    hetero = np.repeat([3, 2, -2], [43, 362, 405])
    uncertain = stats.geometry(*_capacity(hetero), SCENES, draws=137)
    assert uncertain["delta"] > .5 and uncertain["low"] < 0 < uncertain["high"] and not uncertain["pass"]


def test_geometry_rejects_invalid_rows_even_outside_crowded_images():
    for k, i, value in (("targets", 0, 12), ("targets", -1, 457),
                        ("center_hits", 0, 4), ("center_hits", -1, -1),
                        ("maximum", 0, 10), ("maximum", -1, 1), ("reachable", -1, 1),
                        ("reachable", 0, 1), ("sites", (0, 0), CENTERS[1]),
                        ("sites", (-1, 0), CENTERS[0] + 1)):
        cap, matched = _capacity()
        cap[k][i] = value
        with pytest.raises(ValueError):
            stats.geometry(cap, matched, SCENES, draws=3)
    cap, matched = _capacity()
    for k, v in cap.items():
        for bad in (v[:-1], v.astype(np.float32), None):
            with pytest.raises(ValueError):
                stats.geometry(dict(cap, **{k: bad}), matched, SCENES, draws=3)
    for bad in (matched[:-1], matched.astype(float), matched - 1, matched + 1, np.zeros(N, dtype=int)):
        with pytest.raises(ValueError):
            stats.geometry(cap, bad, SCENES, draws=3)
    cap["sites"][0] = CENTERS
    with pytest.raises(ValueError, match="Witness"):
        stats.geometry(cap, matched, SCENES, draws=3)


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(58)
    pixels = 488_668_796 // N + (np.arange(N) < 488_668_796 % N)
    controls = dict(grid=_hits(3304, 4122), matched=_hits(5559, 7171), native=_hits(5136, 6555))
    offsets = {}
    for name in ("soft", "teacher"):
        dy, dx = rng.integers(-1, 2, size=(2, N, 72))
        offsets[name] = 37 * dy + dx
        offsets[name + "_shift"] = np.concatenate((offsets[name][:, 36:], offsets[name][:, :36]), axis=1)
    result = {}
    for j, name in enumerate(METHODS):
        errors = rng.integers(1, 100_000, size=N)
        correct = pixels - errors
        intersection = np.zeros((N, 150), dtype=np.int32)
        union = np.zeros_like(intersection)
        intersection[:, 0], union[:, 0], union[:, 1] = correct, pixels, errors
        # Class 1 is prediction-only and class 2 is absent from some resamples.
        for x in (intersection, union):
            x[0, 0] -= 9
            x[0, 2] = 9
        sites = np.tile(CENTERS + j, (N, 1)) if name in controls else CENTERS + offsets[name]
        result[name] = dict(intersection=intersection, union=union, pixels=pixels, correct=correct,
                            targets=TARGETS, sites=sites, hits=controls.get(name, rng.integers(0, TARGETS + 1)))
    return result


def _direct(arm, rows):
    inter, union = (arm[k][:, :3][rows].sum(0) for k in ("intersection", "union"))
    keep = union > 0
    miou = (inter[keep] / union[keep]).mean()
    accuracy = arm["correct"][rows].sum() / arm["pixels"][rows].sum()
    hits, targets = arm["hits"][rows], arm["targets"][rows]
    recall = [hits[targets >= k].sum() / targets[targets >= k].sum() for k in (3, 6)]
    return 100 * np.array([miou, accuracy, *recall])


def test_all_21_contrasts_and_intervals_match_expanded_draws(panel):
    draws = 137  # Cross a BLAS chunk boundary.
    out = stats.compare(panel, SCENES, draws=draws)
    order = ("grid", "native", "matched", "soft_shift", "soft", "teacher_shift", "teacher")
    assert len(out) == 21 and set(out) == {f"{a}-{b}" for i, a in enumerate(order) for b in order[:i]}
    assert json.loads(json.dumps(out, allow_nan=False)) == out
    rows = [np.arange(N), *_expand(draws)]
    scores = {k: np.stack([_direct(arm, ix) for ix in rows]) for k, arm in panel.items()}
    for name, table in out.items():
        a, b = (scores[k] for k in name.split("-"))
        delta = a - b
        limits = np.quantile(delta[1:], [.025, .975, .00625, .99375], axis=0)
        assert set(table) == set(METRICS)
        for i, metric in enumerate(METRICS):
            low, high, adj_low, adj_high = limits[:, i]
            expected = dict(a=a[0, i], b=b[0, i], delta=delta[0, i], low=low, high=high,
                            adj_low=adj_low, adj_high=adj_high)
            assert table[metric] == pytest.approx(expected, rel=0, abs=1e-12)


def test_stationary_offsets_cancel_and_arm_and_image_order_cannot_change_results(panel):
    exact = dict(panel, native=dict(panel["native"], hits=_hits(5123, 6542)))
    exact["teacher"] = exact["teacher_shift"] = exact["grid"]
    out = stats.compare(exact, SCENES, draws=7)
    for row in out["teacher-teacher_shift"].values():
        assert row["a"] == row["b"]
        assert all(row[k] == 0 for k in ("delta", "low", "high", "adj_low", "adj_high"))
    ix = np.random.default_rng(22).permutation(N)
    reordered = {k: {f: v[ix] for f, v in arm.items()} for k, arm in reversed(exact.items())}
    assert stats.compare(reordered, np.array(SCENES)[ix], draws=7) == out


def test_invalid_populations_layout_or_shift_is_rejected(panel):
    with pytest.raises(ValueError, match="seven"):
        stats.compare(dict(panel, extra=panel["native"]), SCENES, draws=3)
    for name in ("grid", "matched", "native"):
        hits = panel[name]["hits"].copy()
        hits[0] -= 1
        with pytest.raises(ValueError, match="hit count"):
            stats.compare({**panel, name: dict(panel[name], hits=hits)}, SCENES, draws=3)
    for field in ("targets", "pixels"):
        bad = dict(panel["teacher"])
        bad[field] = bad[field][::-1]
        with pytest.raises(ValueError):
            stats.compare(dict(panel, teacher=bad), SCENES, draws=3)
    for name in METHODS:
        sites = panel[name]["sites"].copy()
        sites[0, 0] = sites[0, 1]
        with pytest.raises(ValueError):
            stats.compare({**panel, name: dict(panel[name], sites=sites)}, SCENES, draws=3)
    for name in ("soft_shift", "teacher_shift"):
        bad = dict(panel[name], sites=panel[name]["sites"][::-1])
        with pytest.raises(ValueError, match="shift"):
            stats.compare({**panel, name: bad}, SCENES, draws=3)


def test_invalid_scene_orders_and_draw_counts(panel):
    cap, matched = _capacity()
    for call, args in ((stats.geometry, (cap, matched)), (stats.compare, (panel,))):
        for scenes in (SCENES[:-1], SCENES[:-1] + ["other"], SCENES[:-1] + [None], ["x"] * N):
            with pytest.raises(ValueError, match="scene"):
                call(*args, scenes, draws=3)
        for draws in (0, -1, 1.5, True):
            with pytest.raises(ValueError, match="draws"):
                call(*args, SCENES, draws=draws)


def _boundary():
    tiny = nextafter(0., 1.)
    out = {}
    for p in ("soft", "teacher"):
        out[f"{p}-{p}_shift"] = dict(crowded_recall=dict(adj_low=tiny, low=.1))
        out[f"{p}-grid"] = dict(miou=dict(delta=.50, low=tiny, adj_low=-.2))
        out[f"{p}-matched"] = dict(miou=dict(delta=.50, low=tiny, adj_low=-.2),
                                   crowded_recall=dict(low=-.50, adj_low=-.7))
    return out


@pytest.mark.parametrize("seed", (42, 43))
@pytest.mark.parametrize("policy", ("soft", "teacher"))
@pytest.mark.parametrize("reference,metric,field,value,flag", [
    ("shift", "crowded_recall", "adj_low", 0., "primary"),
    ("grid", "miou", "delta", nextafter(.50, 0.), "miou_grid_gain"),
    ("grid", "miou", "low", 0., "miou_grid_low"),
    ("matched", "miou", "delta", nextafter(.50, 0.), "miou_matched_gain"),
    ("matched", "miou", "low", 0., "miou_matched_low"),
    ("matched", "crowded_recall", "low", nextafter(-.50, -inf), "crowded_matched"),
])
def test_primary_and_timing_criteria_are_separate(seed, policy, reference, metric, field, value, flag):
    panels = {42: _boundary(), 43: _boundary()}
    assert all(p["pass"] for p in stats.decision(panels)["by_policy"].values())
    ref = policy + "_shift" if reference == "shift" else reference
    panels[seed][policy + "-" + ref][metric][field] = value
    result = stats.decision(panels)
    assert result["pass"] is True  # The other policy still qualifies across both seeds.
    failure = result["by_seed"][seed][policy]
    assert {k for k, v in failure.items() if not v} == ({flag, "pass"} if flag == "primary"
                                                       else {flag, "secondary", "pass"})
    assert result["by_policy"][policy] == {"primary": flag != "primary", "secondary": flag == "primary",
                                           "pass": False}
    json.dumps(result, allow_nan=False)


def test_no_cross_seed_or_cross_policy_rescue():
    panels = {42: _boundary(), 43: _boundary()}
    panels[42]["teacher-grid"]["miou"]["delta"] = .49
    panels[43]["soft-soft_shift"]["crowded_recall"]["adj_low"] = 0.
    result = stats.decision(panels)
    assert result["by_seed"][42]["soft"]["pass"] and result["by_seed"][43]["teacher"]["pass"]
    assert not result["pass"] and not any(p["pass"] for p in result["by_policy"].values())


def test_missing_seed_or_invalid_endpoint():
    for keys in ((43,), (42, 43, 44), ("42", "43"), (42., 43)):
        with pytest.raises(ValueError, match="seeds"):
            stats.decision({seed: _boundary() for seed in keys})
    panel = _boundary()
    for value in (True, inf, float("nan"), "1", 101):
        panel["soft-grid"]["miou"]["delta"] = value
        with pytest.raises(ValueError, match="Invalid"):
            stats.decision({42: _boundary(), 43: panel})
    del panel["soft-grid"]
    with pytest.raises(ValueError, match="Missing"):
        stats.decision({42: _boundary(), 43: panel})


def test_default_geometry_draws_reject_zero_lower_bound_despite_43_hits():
    # Concentrate the entire gain in one scene. Many resamples omit it.
    cap, matched = _capacity(0)
    cap["targets"][0] += 43
    cap["targets"][1:44] -= 1
    cap["maximum"][0] += 43
    cap["reachable"][0] += 43
    moves = cap["maximum"][0] - cap["center_hits"][0]
    cap["sites"][0] = CENTERS + (np.arange(72) < moves)
    result = stats.geometry(cap, matched, SCENES)
    assert result["delta"] == 100 * 43 / 8489 and result["low"] == 0.
    assert result["pass"] is False


def test_reachable_component_requires_a_nonempty_matching():
    cap, matched = _capacity()
    cap["maximum"][810] = cap["center_hits"][810] = 0
    cap["sites"][810] = CENTERS
    cap["reachable"][810] = 1
    with pytest.raises(ValueError, match="reachability"):
        stats.geometry(cap, matched, SCENES, draws=3)
