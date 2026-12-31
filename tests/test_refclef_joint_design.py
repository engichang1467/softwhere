"""Synthetic and published aggregate unit tests for Issue #73. No image data."""

import copy
import hashlib
import json
from math import sqrt
from statistics import NormalDist

import numpy as np
import pytest
from scipy.stats import binom

from tools import refclef_joint_design as d


@pytest.fixture
def public():
    panels = {}
    counts = {}
    for k, bins, photos in (
        ("80", [458, 813, 329], [357, 1372, 1471]),
        ("80-alternates", [59, 99, 42], [38, 179, 183]),
        ("76", [35, 67, 26], [28, 109, 119]),
        ("76-alternates", [3, 6, 7], [2, 10, 20]),
    ):
        panels[k] = {
            "block_bins": bins,
            "photo_bins": photos,
            "blocks": sum(bins),
            "photos": sum(photos),
            "expressions_pass": photos[1] + 2 * photos[2],
        }
    for k, ns in [
        ("80", ((329, 1471, 734, 735), (371, 1654, 824, 826))),
        ("76", ((26, 119, 58, 59), (33, 139, 67, 69))),
    ]:
        counts[k] = {
            key: {
                "original": o,
                "qualified": q,
                "exact": x,
                "arithmetic": a,
                "unmatched_exact": q - 2 * x,
            }
            for key, (o, q, x, a) in zip(("primary", "ceiling"), ns, strict=True)
        }
    no = {"training_cleared": False, "scoring_cleared": False}
    return {
        "capacity": dict(panels=panels, **no),
        "counts": counts,
        "refclef-identity": {"images": {"count": 17978}},
        "sources-v2": dict(
            refcoco_plus={
                "all": {"photos": 16992, "nonoverlap_pair_photos": 9262},
                "prior": {"fit": 15260, "development": 1699, "engineering": 32, "quarantine": 1},
                "after_unc_exclusions": {"photos": 0},
                "source_rows": 42278,
                "expressions": 120191,
            },
            **no,
        ),
        "screen": {
            "assignment_sha256": "same",
            "training_photos": 17978,
            "prior_linked_groups": 0,
            "assigned": 16783,
            "additional_aliases": 357,
            "candidate_groups": 16426,
        },
        "aggregate": dict(
            allocation=panels,
            assignment="same",
            eligible_technical=12668,
            reserved_remainder=8780,
            filter_counts={
                "representative": 16426,
                "conflicting_groups": 55,
                "no_screened_pair": 3703,
            },
            **no,
        ),
        "cohort": {
            "selected_blocks": 200,
            "selected_photos": 400,
            "unique_groups": 400,
            "eligible_singletons": 813,
            "intact_blocks_untouched": 329,
            "protected_representatives_unused": 8780,
            "training": False,
            "scientific_release": False,
            "exact_candidate_blocks": 405,
        },
        "dispersion": {"training": False, "scientific_release": False},
    }


def test_isolation_and_reconciliation(public):
    inv = d.inventory(public)
    x = inv["roles"]
    assert inv["plus"]["fresh"] == 0
    assert (x["80"]["primary"]["intact"], x["80"]["primary"]["exact"]) == (329, 534)
    assert (x["80"]["ceiling"]["exact"], x["80"]["ceiling"]["arithmetic"]) == (624, 626)
    assert (x["76"]["primary"]["exact"], x["76"]["ceiling"]["exact"]) == (58, 67)
    assert inv["clef"]["retired"] == 400 and inv["clef"]["protected"] == 8780


@pytest.mark.parametrize(
    "keys",
    [
        ("cohort", "selected_blocks"),
        ("cohort", "training"),
        ("dispersion", "scientific_release"),
        ("aggregate", "reserved_remainder"),
        ("counts", "80", "ceiling", "arithmetic"),
        ("sources-v2", "refcoco_plus", "prior", "fit"),
        ("capacity", "panels", "80", "blocks"),
    ],
)
def test_changed_inputs_rejected(public, keys):
    row = public
    for key in keys[:-1]:
        row = row[key]
    row[keys[-1]] += 1
    with pytest.raises(ValueError):
        d.inventory(public)


def test_tamper_or_symlink(tmp_path, monkeypatch):
    pin = tmp_path / "file.json"
    pin.write_bytes(b"{}")
    meta = tmp_path / "sources.json"
    meta.write_text(json.dumps({pin.name: {"sha256": hashlib.sha256(b"{}").hexdigest()}}))
    monkeypatch.setattr(d, "MANIFEST", meta)
    monkeypatch.setattr(d, "MANIFEST_SHA", hashlib.sha256(meta.read_bytes()).hexdigest())
    assert d.inputs(tmp_path) == {"file": {}}
    pin.write_bytes(b"{} ")
    with pytest.raises(ValueError, match="changed file"):
        d.inputs(tmp_path)
    pin.unlink()
    pin.symlink_to(meta)
    with pytest.raises(ValueError, match="missing aggregate"):
        d.inputs(tmp_path)
    meta.write_text("{}")
    with pytest.raises(ValueError, match="changed registration"):
        d.inputs(tmp_path)


@pytest.mark.parametrize("rho", d.RHOS)
@pytest.mark.parametrize("target", [0.8, 0.9])
def test_independent_integer_oracle(rho, target):
    z = NormalDist()

    def oracle(n):
        terms = [
            z.cdf(sqrt(m) / s - z.inv_cdf(0.95)) for m, s in [(n, 20), (2 * n / (1 + rho), 24)]
        ]
        return max(0, 2 * sum(terms) - 3), min(terms)

    b = d.boundary(rho, target=target)
    for i, key in enumerate(("sufficient", "necessary")):
        n = b[key]
        assert oracle(n - 1)[i] < target <= oracle(n)[i]
    assert b["necessary"] <= b["sufficient"] <= b["equal_allocation"]


def test_old_anchor_and_dependence():
    assert d.power(1600, 0.0)["floor"] == 0
    assert d.power(4000, 0.0)["floor"] == pytest.approx(0.8334911412578725)
    assert d.power(4000, 1.0)["floor"] < 0.8
    assert d.power(1600, 0.0)["content"] == d.power(1600, 1.0)["content"]
    assert d.power(1600, 0.0)["additions"] > d.power(1600, 1.0)["additions"]


@pytest.mark.parametrize("n,r", [(0, 0), (True, 1), (1, -0.01), (12, 1.01)])
def test_bad_design(n, r):
    with pytest.raises(ValueError):
        d.power(n, r)


@pytest.mark.parametrize("k,rate", [(0, 0.3), (1, 0.2), (128, 0.45), (4700, 0.2), (127, 1.0)])
def test_supply_quantiles(k, rate):
    n = d.demand(k, rate)
    if k:
        assert binom.sf(k - 1, n - 1, rate) < 0.95 <= binom.sf(k - 1, n, rate)
    else:
        assert n == 0


def test_fresh_supply_cannot_reuse_pilot(public):
    inventory = d.inventory(public)
    original = copy.deepcopy(inventory)
    needs = d.supply(inventory)
    assert inventory == original
    assert needs["capacities"] == [0, 6585, 8780]
    assert not any(any(r["fits"]) for r in needs["scenarios"] if r["policy"] == "rho=1")
    for row in needs["scenarios"]:
        assert row["total"] >= 2 * sum(row["deficits"].values())


@pytest.mark.parametrize(
    "x,y,s,e", [(25, 100, 20, 0), (100, 25, 20, 0), (50, 50, 24, 1), (100, 100, 24, 1)]
)
def test_moments_and_correlation(x, y, s, e):
    probs, values = d.ternary(x, y, s, e)
    assert probs @ values == pytest.approx(e)
    assert probs @ (values - e) ** 2 == pytest.approx(s * s)
    for rho in d.RHOS:
        joint = rho * np.diag(probs) + (1 - rho) * np.outer(probs, probs)
        averages = np.add.outer(values, values) / 2
        assert np.sum(joint * (averages - e) ** 2) == pytest.approx((1 + rho) * s * s / 2)


def test_ties_and_one_sided_bounds():
    obs = d.test_rate(np.array([0.0] * d.DRAWS), np.array([0.0] * d.DRAWS), 100)
    assert obs["probability"] == 0
    mass = d.bootstrap_rate(np.tile([0, 0, 16], (d.DRAWS, 1)))
    assert mass["finite_lower"] == mass["finite_upper"] == 0
    with pytest.raises(ValueError):
        d.ternary(25, 25, 40, 0)


def test_shared_separate_and_strict_thresholds():
    result = d.menu()
    assert result["gate_pass"] is False and result["all_ten_power"] is None
    shared, half, whole = result["oracle"]
    assert [r["above_zero_or_one"] for r in (shared, half, whole)] == [3, 11, 7]
    assert 0 < shared["checks"][1]["finite_pass"] < 1
    assert all(r["rate_for_two"] < r["rate_for_ten"] for r in result["oracle"])
    assert half["prob_at_1pp"] < 0.05 and whole["prob_at_1pp"] < 0.05
