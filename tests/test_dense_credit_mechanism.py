"""Synthetic complete panels only. No training or archived predictions."""

import json

import numpy as np
import pytest

from lookwhere.dense_credit_mechanism import mechanism


N = 2019
ARMS = ("control", "exchange", "replay", "exchange1", "replay1")
PAIRS = (("replay", "exchange"), ("replay1", "exchange1"))


def panel(seed):
    rng = np.random.default_rng(seed)
    ids = [f"scene-{i}" for i in range(2010)]
    ids += ids[:4] + ids[700:705]
    n, positives = {42: (147, 64), 43: (157, 77)}[seed]
    # Four linked scenes contribute two confirmed images each. Two other
    # scenes have one confirmed and one off-panel image.
    signs = np.zeros(N, np.int8)
    signs[np.r_[:n-6, 2010:2016]] = rng.permutation([1]*positives + [-1]*(n-positives))
    even = np.arange(0, 37, 2)
    grid = (37 * even[:, None] + even).ravel()
    sites = np.tile(np.r_[grid[:71], 1368], (N, 1))
    arms = {}
    for name in ARMS:
        margins = rng.integers(-4, 5, size=N) / 8
        margins[signs == 0] = 0
        arms[name] = dict(signs=signs.copy(), margins=margins, sites=sites.copy())
    arms["control"]["margins"][:] = 0
    live = arms["replay"]["sites"]
    live[0, :2] = grid[[1, 0]]                  # Same set, two slots.
    live[800, 0] = grid[75]                     # One replacement outside panel.
    live[1900, :3] = grid[[1, 76, 77]]          # Two replacements, three slots.
    return arms, ids


def direct(arm, indices):
    signs = arm["signs"][indices]
    margins = arm["margins"][indices]
    selected = signs != 0
    agrees = np.sign(margins[selected]) == signs[selected]
    return np.array([100 * agrees.mean(), (signs[selected] * margins[selected]).mean()])


@pytest.mark.parametrize("seed,n", [(42, 147), (43, 157)])
def test_explicit_scene_draws_including_zero_target_scenes(seed, n):
    arms, ids = panel(seed)
    result = mechanism(arms, ids, seed, draws=137)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["seed"] == seed and result["bootstrap_seed"] == 42 and result["draws"] == 137
    assert (result["images"], result["scenes"]) == (2019, 2010)
    assert (result["confirmed"], result["confirmed_scenes"]) == (n, n-4)
    assert set(result["arms"]) == set(ARMS)
    assert set(result["contrasts"]) == {f"{a}_vs_{b}" for a, b in PAIRS}
    ref = {key: direct(arm, np.arange(N)) for key, arm in arms.items()}
    for key, row in result["arms"].items():
        assert [row["agreement_pct"], row["signed_margin"]] == pytest.approx(ref[key])
        assert row["agreed"] == round(n * ref[key][0] / 100)
        assert row["margin_ties"] == n - np.count_nonzero(arms[key]["margins"])
    assert result["arms"]["control"]["margin_ties"] == n
    assert result["arms"]["control"]["agreement_pct"] == 0

    # Expand each selected scene, retaining multiplicity and every linked image.
    groups = {}
    for i, scene in enumerate(ids):
        groups.setdefault(scene, []).append(i)
    members = [groups[s] for s in sorted(groups)]
    rng = np.random.Generator(np.random.PCG64(42))
    diffs = []
    for draw in rng.integers(2010, size=(137, 2010)):
        rows = np.array([i for j in draw for i in members[j]])
        diffs.append([direct(arms[a], rows) - direct(arms[b], rows) for a, b in PAIRS])
    lo, hi = np.quantile(diffs, [.025, .975], axis=0)
    for j, (a, b) in enumerate(PAIRS):
        pair = result["contrasts"][f"{a}_vs_{b}"]
        for k, field in enumerate(("agreement_pp", "signed_margin")):
            expected = [(ref[a] - ref[b])[k], lo[j, k], hi[j, k]]
            assert [pair[field][f] for f in ("delta", "low", "high")] == pytest.approx(expected, abs=1e-12)


def test_displacement_versus_order_over_all_images_and_canonical_order():
    arms, ids = panel(42)
    result = mechanism(arms, ids, 42, draws=13)
    hard = result["contrasts"]["replay_vs_exchange"]["sites"]
    for key, n in (("equal_sets", N-2), ("changed_sets", 2), ("changed_orders", 3), ("order_only", 1)):
        assert hard[key] == n and hard[key + "_pct"] == pytest.approx(100*n/N)
    assert hard["mean_changed_sites"] == 3/N and hard["mean_changed_slots"] == 6/N
    same = result["contrasts"]["replay1_vs_exchange1"]["sites"]
    assert same["equal_sets_pct"] == 100 and same["changed_orders"] == same["order_only"] == 0
    order = np.random.default_rng(18).permutation(N)
    shuffled = {a: {k: v[order] for k, v in row.items()} for a, row in reversed(arms.items())}
    assert mechanism(shuffled, np.array(ids)[order], 42, draws=13) == result


@pytest.mark.parametrize("seed,n", [(42, 147), (43, 157)])
def test_confirmed_site_changes_use_fixed_images_for_both_cadences(seed, n):
    arms, ids = panel(seed)
    live = arms["replay1"]["sites"]
    # 0 and 2010 share a scene and both qualify. Only 2014 qualifies in
    # the scene it shares with 700. A live score tie still counts.
    live[[0, 2010, 2014, 700]] = arms["replay"]["sites"][[0, 800, 1900, 800]]
    arms["replay1"]["margins"][2014] = 0
    result = mechanism(arms, ids, seed, draws=5)
    primary = result["contrasts"]["replay_vs_exchange"]
    sensitivity = result["contrasts"]["replay1_vs_exchange1"]
    assert primary["sites"]["changed_sets"] == 2
    assert sensitivity["sites"]["changed_sets"] == 3
    for pair, changed, additions, slots in ((primary, 0, 0, 2), (sensitivity, 2, 3, 6)):
        restricted = pair["sites_confirmed"]
        assert restricted["denominator"] == result["confirmed"] == n
        for key, count in (("equal_sets", n - changed), ("changed_sets", changed),
                           ("changed_orders", changed + 1), ("order_only", 1)):
            assert restricted[key] == count
            assert restricted[key + "_pct"] == pytest.approx(100 * count / n)
        assert restricted["mean_changed_sites"] == pytest.approx(additions / n)
        assert restricted["mean_changed_slots"] == pytest.approx(slots / n)


def test_reject_mixed_panels_and_invalid_settings():
    arms, ids = panel(42)
    for bad in (ids[:-1], ids[:-1] + ["new"], ids[:-1] + [" "], ids[:-1] + [1]):
        with pytest.raises(ValueError, match="scene"):
            mechanism(arms, bad, 42, draws=2)
    for draws in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            mechanism(arms, ids, 42, draws=draws)
    for seed in (43, 41, False, 42.0):
        with pytest.raises(ValueError):
            mechanism(arms, ids, seed, draws=2)
    with pytest.raises(ValueError):
        mechanism(dict(arms, other=arms["control"]), ids, 42, draws=2)
    for name in ARMS:
        with pytest.raises(ValueError):
            mechanism({k: v for k, v in arms.items() if k != name}, ids, 42, draws=2)


@pytest.mark.parametrize("field,ix,value", [
    ("signs", 0, 0), ("signs", 0, 2), ("margins", 0, np.inf), ("margins", 900, np.nan),
    ("margins", 900, 0.25), ("sites", (0, 0), -1), ("sites", (0, 0), 1369),
    ("sites", (0, 0), 2), ("sites", (0, 0), 1),
])
def test_bad_panel_values(field, ix, value):
    arms, ids = panel(43)
    arms["control"][field][ix] = value
    with pytest.raises(ValueError):
        mechanism(arms, ids, 43, draws=2)


def test_same_totals_cannot_hide_swapped_signs_or_malformed_columns():
    arms, ids = panel(42)
    row = arms["exchange1"]
    for field, dtype in (("margins", np.int64), ("sites", float), ("signs", float)):
        for bad in (None, row[field][:-1], row[field][:, None], row[field].astype(dtype)):
            with pytest.raises(ValueError):
                mechanism(dict(arms, exchange1={**row, field: bad}), ids, 42, draws=2)
    s = row["signs"]
    i, j = np.argmax(s), np.argmin(s)
    s[i], s[j] = s[j], s[i]
    with pytest.raises(ValueError, match="Unpaired"):
        mechanism(arms, ids, 42, draws=2)


def test_default_draws_and_known_effect_direction():
    arms, ids = panel(43)
    for name, scale in (("replay", .25), ("exchange", -.125), ("replay1", .5), ("exchange1", .5)):
        arms[name]["margins"] = arms[name]["signs"].astype(np.float32) * scale
    result = mechanism(arms, ids, 43)
    assert result["draws"] == 20_000
    main = result["contrasts"]["replay_vs_exchange"]
    assert main["agreement_pp"] == dict(delta=100., low=100., high=100.)
    assert main["signed_margin"] == dict(delta=.375, low=.375, high=.375)
    other = result["contrasts"]["replay1_vs_exchange1"]
    assert other["agreement_pp"] == other["signed_margin"] == dict(delta=0., low=0., high=0.)
