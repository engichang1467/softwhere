"""Public synthetic checks. No private observations or evaluation data."""
from copy import deepcopy
from itertools import product
import math

import numpy as np
import pytest

from tools.donor_feasibility import Photo, one_role, pair_count, support
from tools.donor_supply import add_singletons, estimate, exact_supply, expected, supply
from tools.donor_variance import calibrate, pilot_units, precision, sd_limit
from tools.refclef_power import gate80, marginal


def sample(dimensions):
    return [Photo(str(i), *dim) for i, dim in enumerate(dimensions)]


A, B, C = (518, 252), (518, 253), (252, 518)


def test_class_counts_and_order_independence():
    photos = sample([A]*3+[B]*3+[C]*2)
    assert pair_count(photos, "layout") == 3
    assert pair_count(list(reversed(photos)), "layout") == 3
    assert pair_count(photos, "support") == 4
    assert pair_count([], "layout") == 0
    assert sum(pair_count([p], "layout") for p in photos[:4]) == 0


def test_equal_pixel_support_is_strictly_weaker():
    assert Photo("first", *A).geometry("layout") != Photo("second", *B).geometry("layout")
    assert support(*A) == support(*B)
    assert len(support(*A)) == len(support(*C))
    assert support(*A) != support(*C)
    assert len(support(518, 518)) == 1369
    assert len(support(518, 56)) >= 84 and len(support(56, 518)) >= 84
    assert len(set(support(518, 56)) & set(support(56, 518))) == 9


def test_keep_intact_even_when_rebuild_would_break_it():
    a, histogram = one_role(sample([A, B]), [1, 0], [2, 2])
    assert a["exact"] == a["site_support"] == a["original"] == 1
    assert a["rebuild"] == 0 and not histogram


def test_rebuild_sensitivity_can_also_add_a_block():
    photos = sample([A, B, A, A, B, C])
    b = [1, 0, 3, 2, 5, 4]
    passes = [2, 2, 2, 0, 2, 1]
    original = deepcopy((photos, b, passes))
    a, histogram = one_role(photos, b, passes)
    assert a["original"] == a["exact"] == 1
    assert a["arithmetic"] == a["rebuild"] == a["site_support"] == 2
    assert sum(histogram.values()) == a["unmatched_exact"] == 2
    assert (photos, b, passes) == original


def test_one_pass_or_none_does_not_qualify():
    photos = sample([A]*4)
    a, _ = one_role(photos, [1, 0, 3, 2], [2, 0, 1, 2])
    assert a["original"] == 0 and a["exact"] == 1
    assert a["qualified"] == 2 and a["unmatched_exact"] == 0


@pytest.mark.parametrize("bad", [[0, 1], [1, 1], [1, -1], [1, True], [1, 3], [1]])
def test_bad_donors(bad):
    with pytest.raises(ValueError):
        one_role(sample([A, A]), bad, [2, 1])


def test_duplicates_and_unregistered_modes():
    p = Photo("abc", *A)
    with pytest.raises(ValueError):
        pair_count([p, p], "layout")
    with pytest.raises(ValueError):
        pair_count([p], "text")
    with pytest.raises(ValueError):
        support(518, 1)


def test_historical_width_and_threshold():
    vals, scenarios = calibrate()
    assert len(vals) == 8
    assert vals[0]["equivalent_sd"] == pytest.approx((3.15-.56)*math.sqrt(769)/7.434)
    assert scenarios["proxy"] == pytest.approx((10.1090397446, 13.1203268429))
    assert scenarios["proxy_2"] == pytest.approx(tuple(2*x for x in scenarios["proxy"]))
    for n, p in product([59, 329, 735, 826], [.8, .9]):
        assert marginal(n, 1., sd_limit(n, p)) == pytest.approx(p)
    assert gate80(826, 1654, scenarios["reference"], 1.)["ceiling"] < .8


@pytest.mark.parametrize("fraction,units", [(1.1, 303), (1.15, 147), (1.2, 90), (1.25, 63)])
def test_precision_boundary(fraction, units):
    assert pilot_units(fraction) == units
    assert precision(units) <= fraction < precision(units-1)


def test_negative_binomial_reference():
    assert exact_supply(1229, 371/1800, .90) == 12316
    assert exact_supply(95, 33/144, .90) == 926
    assert exact_supply(4, 1., .95) == 8
    assert exact_supply(0, .5, .9) == 0
    for bad in (0., -.01, 1.01, float("nan")):
        with pytest.raises(ValueError):
            exact_supply(1, bad, .90)


@pytest.mark.parametrize("blocks", range(1, 7))
def test_parity_correction_by_enumeration(blocks):
    values = []
    for draw in product(range(4), repeat=blocks):
        # Equal probability of an intact pair, two singleton classes, or empty.
        values.append(draw.count(0)+draw.count(1)//2+draw.count(2)//2)
    assert expected(blocks, .25, [.25, .25], 1.) == pytest.approx(np.mean(values))
    assert expected(blocks, .25, [.25, .25], 0.) == .25*blocks


def test_carry_only_within_class_and_cohort():
    remaining = np.zeros((2, 2), dtype=np.int8)
    first = np.array([[1, 1], [0, 1]])
    second = np.array([[1, 0], [1, 0]])
    assert add_singletons(remaining, first).tolist() == [0, 0]
    assert add_singletons(remaining, second).tolist() == [1, 0]
    assert remaining.tolist() == [[0, 1], [1, 1]]


def test_nested_supply_and_boundary():
    rows = dict(primary=dict(original=68, exact=78),
                ceiling=dict(original=70, exact=81, qualified=170))
    first = supply("76", rows, [9, 10, 11], draws=800, max_photos=700)
    second = supply("76", rows, [10, 11, 9], draws=800, max_photos=700)
    assert first == second
    for group in first.values():
        for i in range(len(group["frozen"]["points"])):
            powers = [group[x]["points"][i]["prob"]
                      for x in ("frozen", "existing_only", "attrition25", "fresh_exact")]
            assert powers == sorted(powers)
        for row in group.values():
            for tag, v in row["crossings"].items():
                target = int(tag[1:])/100
                assert v["previous"]["prob"] < target <= v["current"]["prob"]
                assert v["current"]["photos"]-v["previous"]["photos"] == 100
    with pytest.raises(ValueError):
        supply("76", rows, [4], draws=100)
    with pytest.raises(ArithmeticError):
        supply("76", rows, [30], draws=100, max_photos=100)


def test_uncertainty_and_invalid_scales():
    report = estimate(np.array([False]*10 + [True]*90))
    assert report["mc_low"] < report["prob"] < report["mc_high"]
    with pytest.raises(ValueError):
        sd_limit(0, .8)
    with pytest.raises(ValueError):
        pilot_units(1.)
    with pytest.raises(ValueError):
        precision(1)


def test_hash_ties_and_class_order_are_repeatable():
    from tools.donor_feasibility import _adjacent
    photos = sample([A, C, C, A, A, A, C])
    def edges(items):
        return {frozenset(x) for x in _adjacent(items, "layout")}
    assert edges(photos) == edges(photos[3:]+photos[:3]) == edges(list(reversed(photos)))
    assert len(edges(photos)) == 3


def test_reserves_never_join_primary_even_with_same_geometry():
    roles = [sample([A, A]) for _ in range(4)]
    assert sum(one_role(group, [1, 0], [2, 1])[0]["exact"] for group in roles) == 0
    assert pair_count(sample([A]*4), "layout") == 2


def test_pinned_variance_readback(tmp_path):
    from hashlib import sha256
    import json
    from tools.donor_variance import read_counts
    f = tmp_path / "counts.json"
    counts = {}
    for issue, sample_sizes in (("80", (1471, 1654)), ("76", (119, 139))):
        counts[issue] = {}
        for key, n in zip(("primary", "ceiling"), sample_sizes, strict=True):
            counts[issue][key] = dict(original=1, exact=2, site_support=2, rebuild=2,
                                      arithmetic=n//2, qualified=n, unmatched_exact=n-4)
    f.write_text(json.dumps(counts))
    pin = sha256(f.read_bytes()).hexdigest()
    assert read_counts(f, pin) == counts
    counts["76"]["ceiling"]["exact"] = 9
    f.write_text(json.dumps(counts))
    with pytest.raises(ValueError, match="digest"):
        read_counts(f, pin)
    with pytest.raises(ValueError, match="invalid cohort"):
        read_counts(f, sha256(f.read_bytes()).hexdigest())


def test_integration_from_screened_to_power():
    photos = sample([A]*8)
    results, _ = one_role(photos, [1,0,3,2,5,4,7,6], [2,2,2,1,2,0,1,0])
    assert results["qualified"] == 4 and results["exact"] == 2
    assert gate80(results["exact"], results["qualified"], (12,16), 1.)["donor"] > (
        gate80(results["original"], results["qualified"], (12,16), 1.)["donor"])
