"""Synthetic checks for PR55 site and component turnover."""

import json

import numpy as np
import pytest

from turnover import PAIRS, analyze


ARMS = ("frozen", "grid", "lookwhere", "control", "exchange", "replay", "live_exchange", "live_replay")
FREE = np.array([37 * r + c for r in range(14, 37, 2) for c in range(0, 37, 2)])
PAIR = "live_replay-live_exchange"


def _labels(n=1):
    x = np.full((n, 1369), -1, dtype=np.int16)
    for j, size in enumerate([3, 5, 6, 12, 13, 25]):
        x[:, 74*j:74*j+size] = j
    return x


def _arm(labels, sites):
    if sites.ndim == 1:
        sites = np.tile(sites, (len(labels), 1))
    def count(values):
        return len(set(values.tolist()) - {-1})
    return dict(sites=sites.copy(), targets=np.array([count(row) for row in labels]),
                hits=np.array([count(row[ids]) for row, ids in zip(labels, sites, strict=True)]))


def _panel(labels, a, b):
    return {name: _arm(labels, a if name == "live_replay" else b) for name in ARMS}


def _mixed():
    # B hits 0 twice, 1 twice, 2 and 3. A recovers 0 later at a shared
    # site, recovers 2 elsewhere, advances 3, gains 4 twice and loses 1.
    a, b = FREE[:72].copy(), FREE[:72].copy()
    b[[0, 1, 2, 3, 6, 18]] = [0, 2, 74, 78, 148, 222]
    a[[18, 23, 4, 36, 37]] = [2, 150, 226, 298, 300]
    return a, b


def test_balanced_churn_is_not_equal_support():
    labels = _labels()
    arms = _panel(labels, *_mixed())
    result = analyze(arms, labels, ["private-scene"])
    assert "private-scene" not in json.dumps(result, allow_nan=False)
    assert result["population"]["crowded"] == dict(images=1, scenes=1, visits=72, targets=6)
    p = result["contrasts"][PAIR]["crowded"]
    assert p["components"] == dict(targets=6, a_hits=4, b_hits=4, both=3, neither=1,
                                    gained=1, lost=1, net=0, delta_pp=0.,
                                    shared_site=1, different_sites_only=2)
    assert p["images"]["equal_count_changed_support"] == 1
    assert p["sites"]["changed_slots"] == 10 and p["sites"]["changed_sites"] == 9
    assert p["sites"]["retained_other_slot"] == 1
    assert p["removed"] == dict(sites=9, off_eligible=4, jointly_covered_visits=3,
                                 exclusive_unique=1, exclusive_duplicates=1)
    assert p["added"] == dict(sites=9, off_eligible=5, jointly_covered_visits=2,
                               exclusive_unique=1, exclusive_duplicates=1)
    assert p["visit_delta"] == dict(unique=0, off_eligible=1, duplicates=-1)
    assert [x["targets"] for x in p["by_size"].values()] == [2, 2, 2]
    assert [x["net"] for x in p["by_size"].values()] == [-1, 0, 1]
    assert p["timing"] == dict(earlier=1, same_slot=0, missing_at_b_first=3,
                               recovered_later=2, recovered_later_owner=2, permanently_lost=1)
    assert p["first_hit_flow"] == [[0, 2, 0, 0], [1, 0, 0, 0], [0]*4, [0]*4]
    assert [o["lost"] for o in p["owners"]] == [1, 0, 0, 0]
    assert [o["gained"] for o in p["owners"]] == [0, 0, 1, 0]
    assert p["owners"][0]["retained_other_owner"] == 1
    first = p["first_divergence"][0]
    assert first["images"] == first["first_recovered_later"] == first["lost"] == 1
    assert first["first_permanently_lost"] == 0
    assert sum(x["images"] for x in p["first_divergence"][1:]) == 0
    a = result["arms"]["live_replay"]["crowded"]
    assert (a["unique"], a["duplicates"], a["off_eligible"]) == (4, 1, 67)
    assert a["owners"][2]["first_in_same_owner"] == 1
    assert set(result["contrasts"]) == {f"{a}-{b}" for a, b in PAIRS}
    assert tuple(result["contrasts"]) == (
        "live_replay-live_exchange", "replay-exchange", "live_replay-replay", "live_exchange-exchange",
        "live_replay-frozen", "live_exchange-frozen", "control-frozen", "live_replay-control",
        "live_replay-lookwhere", "live_replay-grid",
    )
    for baseline in ("grid", "lookwhere"):
        assert "owners" not in result["arms"][baseline]["full"]
        fields = result["contrasts"]["live_replay-" + baseline]["crowded"]
        assert not {"owners", "timing", "first_hit_flow", "first_divergence"}.intersection(fields)
        assert fields["components"] == p["components"]


def test_permutation_delays_without_losing_and_prior_owner_duplicate():
    labels = _labels()
    b = FREE[:72].copy()
    b[6], b[54] = 0, 2
    a = b.copy()
    a[[6, 20]] = b[[20, 6]]
    result = analyze(_panel(labels, a, b), labels, [11])
    p = result["contrasts"][PAIR]["full"]
    assert p["sites"]["changed_sites"] == 0
    assert p["sites"]["order_only_images"] == 1 and p["sites"]["changed_slots"] == 2
    assert p["first_divergence"][1]["first_recovered_later"] == 1
    assert p["owners"][0]["retained_other_owner"] == 1
    assert p["timing"]["permanently_lost"] == 0
    assert result["arms"]["live_replay"]["full"]["owners"][3]["first_in_prior_owner"] == 1


def test_disjoint_sites_still_cover_same_component():
    labels = _labels()
    a, b = FREE[:72].copy(), FREE[72:144].copy()
    a[0], b[0] = 0, 2
    p = analyze(_panel(labels, a, b), labels, ["s"])["contrasts"][PAIR]["crowded"]
    assert p["sites"]["disjoint_images"] == 1 and p["sites"]["changed_sites"] == 72
    assert p["components"]["different_sites_only"] == p["components"]["both"] == 1
    assert p["components"]["lost"] == p["components"]["gained"] == 0
    assert p["timing"]["same_slot"] == p["first_divergence"][0]["first_kept"] == 1


def test_last_slot_loss_and_repeated_scene_do_not_pool_local_ids():
    labels = _labels(3)
    labels[2, 74:] = -1
    a = np.tile(FREE[:72], (3, 1))
    b = a.copy()
    b[0, 71] = 0
    a[1:, 71] = 0
    result = analyze(_panel(labels, a, b), labels, ["r", "r", "q"])
    assert result["population"]["crowded"] == dict(images=2, scenes=1, visits=144, targets=12)
    comp = result["contrasts"][PAIR]
    assert comp["full"]["components"]["delta_pp"] == pytest.approx(100/13)
    assert comp["crowded"]["components"]["both"] == comp["crowded"]["components"]["net"] == 0
    assert comp["crowded"]["components"]["gained"] == comp["crowded"]["components"]["lost"] == 1
    assert comp["crowded"]["first_divergence"][-1] == dict(
        owner=4, band=3, images=2, site_recovered_later=0, site_permanently_lost=2,
        gained=1, lost=1, first_b_new=1,
        first_kept=0, first_recovered_later=0, first_permanently_lost=1)
    assert comp["full"]["sites"]["changed_sites"] == 3
    assert comp["crowded"]["sites"]["changed_sites"] == 2


def test_empty_denominators_and_equal_layout():
    labels = np.full((1, 1369), -1, dtype=np.int16)
    result = analyze(_panel(labels, FREE[:72], FREE[:72]), labels, ["s"])
    json.dumps(result, allow_nan=False)
    full = result["arms"]["frozen"]["full"]
    assert full["recall_pct"] is None and full["off_eligible"] == 72
    p = result["contrasts"][PAIR]
    assert p["full"]["sites"]["identical_images"] == 1
    assert p["crowded"]["sites"]["mean_changed_slots"] is None
    assert p["crowded"]["components"]["delta_pp"] is None
    assert sum(b["images"] for b in p["full"]["first_divergence"]) == 0


@pytest.mark.parametrize("fault", ["D2", "duplicate", "range", "shape", "type", "hit", "target",
                                   "gap", "small", "large", "negative", "dtype", "scene", "arm"])
def test_fail_closed(fault):
    labels = _labels()
    arms = _panel(labels, *_mixed())
    row = arms["replay"]
    scenes = ["a"]
    if fault == "D2":
        row["sites"][0, 1] = 38  # diagonal neighbor of zero
    elif fault == "duplicate":
        row["sites"][0, 1] = 0
    elif fault == "range":
        row["sites"][0, 1] = 1369
    elif fault == "shape":
        row["sites"] = row["sites"][:, :-1]
    elif fault == "type":
        row["sites"] = row["sites"].astype(float)
    elif fault == "hit":
        row["hits"][0] += 1
    elif fault == "target":
        row["targets"][0] += 1
    elif fault == "gap":
        labels[labels == 4] = -1
    elif fault == "small":
        labels[0, 1] = -1
    elif fault == "large":
        labels[0, 74*5+25] = 5
    elif fault == "negative":
        labels[0, -1] = -2
    elif fault == "dtype":
        labels = labels.astype(np.int32)
    elif fault == "scene":
        scenes = []
    elif fault == "arm":
        del arms["grid"]
    with pytest.raises(ValueError):
        analyze(arms, labels, scenes)


def test_all_contrasts_against_independent_set_oracle():
    rng = np.random.default_rng(82)
    labels = _labels(17)
    labels[::3, 74*5:] = -1
    labels[1::3, 74*2:] = -1
    pool = np.array([r*37+c for r in range(0, 37, 2) for c in range(0, 37, 2)])
    arms = {arm: _arm(labels, np.stack([rng.choice(pool, 72, replace=False) for _ in labels]))
            for arm in ARMS}
    for arm in arms.values():
        for x in arm.values():
            x.flags.writeable = False
    report = analyze(arms, labels, [f"s{i//2}" for i in range(len(labels))])
    for a, b in PAIRS:
        for scope, threshold in (("full", 0), ("small", 3), ("crowded", 6)):
            got = report["contrasts"][a+"-"+b][scope]
            both = lost = gained = shared = later = sites = slots = 0
            for x, y, field in zip(arms[a]["sites"], arms[b]["sites"], labels, strict=True):
                if len(set(field.tolist()) - {-1}) < threshold:
                    continue
                left, right = field[x].tolist(), field[y].tolist()
                u, v = set(left)-{-1}, set(right)-{-1}
                both += len(u & v)
                lost += len(v - u)
                gained += len(u - v)
                shared += len({field[p] for p in set(x) & set(y)} - {-1})
                later += sum(left.index(j) > right.index(j) for j in u & v)
                sites += len(set(x) - set(y))
                slots += sum(j != k for j, k in zip(x, y, strict=True))
            c = got["components"]
            assert (c["both"], c["lost"], c["gained"], c["shared_site"]) == (both, lost, gained, shared)
            assert (got["sites"]["changed_sites"], got["sites"]["changed_slots"]) == (sites, slots)
            if "timing" in got:
                assert got["timing"]["recovered_later"] == later


def test_first_divergence_bands_recovery_vs_component_identity():
    # All first losses occur on B's first hit to component zero. A can
    # either move the exact site, recover at another site or miss altogether.
    labels = _labels(36)
    b = np.tile(FREE[:72], (36, 1))
    a = b.copy()
    for j in range(12):
        i, slot = 3*j, 6*j
        b[i:i+3, slot] = 0
        a[i, 71], a[i+1, 71] = 0, 2
    p = analyze(_panel(labels, a, b), labels, list(range(36)))["contrasts"][PAIR]["crowded"]
    for j, row in enumerate(p["first_divergence"]):
        assert (row["owner"], row["band"]) == (j//3+1, j%3+1)
        assert (row["images"], row["site_recovered_later"], row["site_permanently_lost"]) == (3, 1, 2)
        assert (row["first_b_new"], row["first_recovered_later"], row["first_permanently_lost"]) == (3, 2, 1)
    assert p["timing"]["recovered_later"] == 24
    assert p["timing"]["recovered_later_owner"] == 18
    assert [o["prefix_missing"] for o in p["owners"]] == [9, 18, 27, 12]
    assert [o["prefix_recovered_after"] for o in p["owners"]] == [6, 12, 18, 0]
    assert [o["prefix_permanently_lost"] for o in p["owners"]] == [3, 6, 9, 12]


def test_many_component_offsets_and_noncontiguous_inputs():
    # More than 32767 total component indices prevents accidental int16 wraparound.
    base = np.full((96, 1369), -1, dtype=np.int16)
    base.reshape(96, 37, 37)[:, :, :36] = np.repeat(np.arange(444, dtype=np.int16), 3).reshape(37, 36)
    labels = base[::-1]
    b = np.tile(FREE[:72], (96, 1))
    a = b.copy()
    a[-1, 0] = 0
    # Direct set oracle on the only changed row. Both picks cover the same
    # horizontal triple, so changing the first one still leaves a second hit.
    before = set(labels[-1, b[-1]].tolist()) - {-1}
    after = set(labels[-1, a[-1]].tolist()) - {-1}
    assert labels[-1, b[-1, :2]].tolist() == [168, 168]
    assert before - after == set() and after - before == {0}
    result = analyze(_panel(labels, a, b), labels, np.arange(96))
    p = result["contrasts"][PAIR]["crowded"]
    assert p["components"]["targets"] == 96*444
    assert p["components"]["gained"] == 1
    assert p["components"]["lost"] == 0  # The second pick still covers the displaced component.
    assert p["timing"]["recovered_later"] == 1
    assert p["visit_delta"] == dict(unique=1, duplicates=-1, off_eligible=0)
    assert p["by_size"]["13-25"]["delta_pp"] is None


def test_flat_triples_really_lose_the_first_component():
    # Regression for the original flat fixture. A 37-wide row changes the
    # alignment of triples. The displaced component has no second visit.
    labels = np.full((1, 1369), -1, dtype=np.int16)
    labels[0, :1368] = np.arange(1368) // 3
    b = FREE[:72].copy()
    a = b.copy()
    a[0] = 0
    before = set(labels[0, b].tolist()) - {-1}
    after = set(labels[0, a].tolist()) - {-1}
    assert labels[0, b[:2]].tolist() == [172, 173]
    assert before - after == {172} and after - before == {0}
    p = analyze(_panel(labels, a, b), labels, ["s"])["contrasts"][PAIR]["crowded"]
    assert p["components"]["lost"] == p["components"]["gained"] == 1
    assert p["timing"]["recovered_later"] == 0
    assert p["visit_delta"] == dict(unique=0, duplicates=0, off_eligible=0)


def test_small_uses_preselection_component_count_including_exactly_three():
    labels = _labels(5)
    for row, n in zip(labels, (0, 2, 3, 5, 6), strict=True):
        row[row >= n] = -1
    a, b = FREE[:72].copy(), FREE[:72].copy()
    a[0] = 0
    arms = _panel(labels, a, b)
    arms["replay"] = _arm(labels, a)
    result = analyze(arms, labels, ["u", "v", "x", "x", "y"])
    assert result["population"]["small"] == dict(images=3, scenes=2, visits=216, targets=14)
    assert result["population"]["crowded"]["targets"] == 6
    assert result["population"]["full"]["targets"] == 16
    for arm in result["arms"].values():
        assert arm["small"]["visits"] == 216
    for contrast in result["contrasts"].values():
        assert contrast["small"]["components"]["targets"] == 14
        assert contrast["small"]["sites"]["images"] == 3
    small = result["contrasts"]["replay-exchange"]["small"]
    assert small["components"]["gained"] == 3 and small["components"]["lost"] == 0
    assert small["components"]["delta_pp"] == pytest.approx(300 / 14)
    assert [g["targets"] for g in small["by_size"].values()] == [6, 5, 3]
    assert small["owners"][0]["gained"] == 3


def test_synthetic_published_population_totals():
    # Construct a synthetic distribution with the two published totals.
    targets = np.zeros(2019, dtype=np.int64)
    targets[:810] = 10
    targets[:389] += 1
    targets[810:1356] = 3
    targets[810:1298] += 1
    labels = np.full((len(targets), 1369), -1, dtype=np.int16)
    for j in range(11):
        labels[targets > j, 37*j:37*j+3] = j
    a, b = FREE[:72].copy(), FREE[:72].copy()
    a[0] = 0
    result = analyze(_panel(labels, a, b), labels, np.arange(2019) % 2010)
    assert result["population"]["full"]["scenes"] == 2010
    for scope, images, total in (("small", 1356, 10615), ("crowded", 810, 8489)):
        pop = result["population"][scope]
        assert (pop["images"], pop["targets"]) == (images, total)
        assert result["arms"]["live_replay"][scope]["unique"] == images
        for contrast in result["contrasts"].values():
            assert contrast[scope]["components"]["targets"] == total
            assert contrast[scope]["sites"]["slots"] == 72 * images
