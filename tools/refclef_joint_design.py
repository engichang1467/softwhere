"""Issue #73. Power and supply from public, immutable planning summaries only."""

from __future__ import annotations

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri
from scipy.stats import beta, binom, nbinom

from tools.refclef_power import (
    CRITICAL,
    DRAWS,
    SEED,
    bounds,
    designs,
    empirical76,
    linear_q05,
)

MANIFEST = Path(__file__).resolve().parents[1] / "docs/refclef-design-sources.json"
MANIFEST_SHA = "fa5c4ba600f7c497f3dcd3a4724a580f190362487accee76c8e9e4e8b9ff4657"
RHOS = (0.0, 0.25, 0.5, 0.75, 1.0)
GATES = ("80", "76")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def inputs(directory):
    raw = MANIFEST.read_bytes()
    require(sha256(raw).hexdigest() == MANIFEST_SHA, "changed registration")
    sources = json.loads(raw)
    result = {}
    for name, pin in sources.items():
        path = directory / name
        require(path.is_file() and not path.is_symlink(), "missing aggregate")
        blob = path.read_bytes()
        require(sha256(blob).hexdigest() == pin["sha256"], f"changed {name}")
        result[path.stem] = json.loads(blob)
    return result


def inventory(data):
    plus = data["sources-v2"]["refcoco_plus"]
    fresh = plus["all"]["photos"] - sum(plus["prior"].values())
    require(fresh == plus["after_unc_exclusions"]["photos"] == 0, "exposure changed")
    screen, allocation = data["screen"], data["aggregate"]
    filt = allocation["filter_counts"]
    n = data["refclef-identity"]["images"]["count"]
    require(
        n == screen["training_photos"]
        and allocation["assignment"] == screen["assignment_sha256"]
        and screen["prior_linked_groups"] == 0,
        "RefCLEF source drift",
    )
    groups = screen["assigned"] - screen["additional_aliases"]
    eligible = groups - filt["conflicting_groups"] - filt["no_screened_pair"]
    panels = data["capacity"]["panels"]
    require(
        set(panels)
        == set(allocation["allocation"])
        == {"80", "80-alternates", "76", "76-alternates"},
        "role mismatch",
    )
    for k, tab in panels.items():
        require(tab["photos"] == allocation["allocation"][k]["photos"], "panel size")
    reserved = sum(tab["photos"] for tab in panels.values())
    require(
        groups == screen["candidate_groups"] == filt["representative"]
        and eligible == allocation["eligible_technical"]
        and eligible - reserved == allocation["reserved_remainder"],
        "count drift",
    )
    pilot = data["cohort"]
    retired = pilot["selected_blocks"]
    require(
        2 * retired == pilot["selected_photos"] == pilot["unique_groups"] == 400
        and pilot["eligible_singletons"] == panels["80"]["block_bins"][1]
        and pilot["intact_blocks_untouched"] == panels["80"]["block_bins"][2]
        and pilot["protected_representatives_unused"] == eligible - reserved,
        "pilot mismatch",
    )
    for source in (allocation, data["capacity"], data["sources-v2"]):
        require(
            source["scoring_cleared"] is False and source["training_cleared"] is False,
            "unexpected release",
        )
    for source in (pilot, data["dispersion"]):
        require(
            source["training"] is False and source["scientific_release"] is False,
            "check authorization",
        )

    roles = {}
    for gate in GATES:
        before = designs(panels, gate)
        cut = retired if gate == "80" else 0
        scopes = {}
        for key in ("primary", "ceiling"):
            orig, photos = before[key]
            paired = data["counts"][gate][key]
            require(
                (orig, photos) == (paired["original"], paired["qualified"])
                and photos == 2 * paired["exact"] + paired["unmatched_exact"]
                and paired["exact"] - orig >= cut,
                "matching drift",
            )
            # Pilot uses only reconstructed singleton pairs, never intact links.
            if gate == "80" and key == "primary":
                require(
                    paired["exact"] - orig == pilot["exact_candidate_blocks"], "candidate mismatch"
                )
            scopes[key] = {
                "intact": orig,
                "exact": paired["exact"] - cut,
                "arithmetic": paired["arithmetic"] - cut,
                "photos": photos - 2 * cut,
                "unmatched": paired["unmatched_exact"],
            }
        # Arithmetic ceilings pair within each distinct role, even for reserves.
        main, reserve = panels[gate], panels[gate + "-alternates"]
        for key, extra in (("primary", 0), ("ceiling", reserve["photo_bins"][2] // 2)):
            require(
                scopes[key]["arithmetic"] == main["photo_bins"][2] // 2 - cut + extra,
                "cross-role pooling",
            )
        roles[gate] = dict(
            **scopes,
            pre_screen_blocks=main["blocks"] + reserve["blocks"],
            pre_pilot_qualified=before["ceiling"][1],
            target_blocks=main["blocks"],
        )
    return {
        "plus": {
            "photos": plus["all"]["photos"],
            "prior": plus["prior"],
            "fresh": fresh,
            "nonoverlap": plus["all"]["nonoverlap_pair_photos"],
            "targets": plus["source_rows"],
            "expressions": plus["expressions"],
        },
        "clef": {
            "training": n,
            "exclusive": screen["assigned"],
            "groups": groups,
            "conflicts": filt["conflicting_groups"],
            "no_pair": filt["no_screened_pair"],
            "technical": eligible,
            "reserved": reserved,
            "retired": 2 * retired,
            "protected": eligible - reserved,
        },
        "roles": roles,
    }


def power(blocks, rho, scales=(20.0, 24.0), delta=1.0):
    """Marginal one-sided planning probabilities in percentage points."""
    require(
        type(blocks) is int
        and blocks > 0
        and 0 <= rho <= 1
        and len(scales) == 2
        and all(math.isfinite(s) and s > 0 for s in scales)
        and math.isfinite(delta),
        "invalid design",
    )
    n = 2 * blocks / (1 + rho)
    p, a = (
        float(ndtr(delta * math.sqrt(k) / s - CRITICAL))
        for k, s in zip((blocks, n), scales, strict=True)
    )
    floor, ceiling = bounds([p, a] * 2)
    return {"content": p, "additions": a, "floor": floor, "ceiling": ceiling}


def boundary(rho, scales=(20.0, 24.0), delta=1.0, target=0.8):
    """Invert a nondecreasing bound. Check both sides of the integer decision."""
    require(0.5 < target < 1 and 0.01 <= delta <= 100, "unsupported threshold")

    def p(n):
        return power(n, rho, scales, delta)

    var = max(scales[0] ** 2, scales[1] ** 2 * (1 + rho) / 2)

    def size(rate):
        return math.ceil(var * ((CRITICAL + ndtri(rate)) / delta) ** 2)

    necessary, equal = size(target), size(1 - (1 - target) / 4)
    lo, hi = 0, equal
    while hi > lo + 1:
        mid = (lo + hi) // 2
        if p(mid)["floor"] >= target:
            hi = mid
        else:
            lo = mid
    require(
        p(necessary)["ceiling"] >= target
        and (necessary == 1 or p(necessary - 1)["ceiling"] < target)
        and necessary <= hi <= equal
        and p(hi)["floor"] >= target
        and (lo == 0 or p(lo)["floor"] < target),
        "threshold check failed",
    )
    return {
        "rho": rho,
        "scales_pp": list(scales),
        "delta_pp": delta,
        "target": target,
        "necessary": necessary,
        "sufficient": hi,
        "equal_allocation": equal,
        "predecessor": p(lo)["floor"] if lo else 0.0,
        "attained": p(hi)["floor"],
    }


def planning(data, inv):
    estimates = data["dispersion"]["scales"]
    require(
        set(estimates) == {"42-B", "43-B"}
        and all(
            [reader[k]["upper_pp"] for k in ("content", "additions")] == [20, 24]
            for reader in estimates.values()
        ),
        "unexpected limits",
    )
    scope = inv["roles"]["80"]
    sizes = {1600, 3200, 4000}
    for k in ("primary", "ceiling"):
        sizes.update(scope[k][t] for t in ("intact", "exact", "arithmetic"))
    points = []
    for n in sorted(sizes):
        for rho in RHOS:
            effect = brentq(lambda x, n=n, rho=rho: power(n, rho, delta=x)["floor"] - 0.8, 0, 100)
            points.append(dict(blocks=n, rho=rho, detectable_pp=effect, **power(n, rho)))
    scenarios = [
        boundary(rho, scales, effect, target)
        for rho in RHOS
        for scales in ((20, 24), (12, 16), (25, 30))
        for effect in (0.5, 1, 1.5, 2)
        for target in (0.8, 0.9)
    ]
    return {
        "points": points,
        "scenarios": scenarios,
        "conservative": boundary(1.0),
        "independent": boundary(0.0),
    }


def demand(required, rate):
    """Minimum independent trials for 95% supply. Exact binomial inversion."""
    require(type(required) is int and required >= 0 and 0 < rate <= 1, "bad demand")
    if not required:
        return 0
    if rate == 1.0:
        return required
    k = required + int(nbinom.ppf(0.95, required, rate))
    require(
        binom.sf(required - 1, k - 1, rate) < 0.95 <= binom.sf(required - 1, k, rate),
        "unstable binomial boundary",
    )
    return k


def supply(inv):
    """Yield is conditional on historic machine screening, not human clearance."""
    pool = inv["clef"]["protected"]
    rates = {}
    for gate in GATES:
        tab = inv["roles"][gate]
        n = tab["pre_screen_blocks"]
        rates[gate] = {}
        for unit, wins, total in (
            ("block", tab["ceiling"]["intact"], n),
            ("photo", tab["pre_pilot_qualified"], 2 * n),
        ):
            rate = wins / total
            rates[gate][unit] = {
                "historical": rate,
                "loss25": 0.75 * rate,
                "lower": float(beta.ppf(0.05, wins, total - wins + 1)),
            }
    rows = []
    targets = [("original", 1600)] + [(f"rho={rho:g}", boundary(rho)["sufficient"]) for rho in RHOS]
    for policy, n in targets:
        for key in ("primary", "ceiling"):
            for pairing in ("intact", "exact", "arithmetic"):
                deficits = {
                    g: max(0, goal - inv["roles"][g][key][pairing])
                    for g, goal in (("80", n), ("76", 128))
                }
                methods = [("perfect", "perfect")] + [
                    (unit, scenario)
                    for unit in ("block", "photo")
                    for scenario in ("historical", "lower", "loss25")
                ]
                for unit, scenario in methods:
                    need = {}
                    for g, d in deficits.items():
                        if unit == "perfect":
                            need[g] = 2 * d
                        elif unit == "block":
                            need[g] = 2 * demand(d, rates[g][unit][scenario])
                        else:
                            need[g] = demand(2 * d, rates[g][unit][scenario])
                    total = sum(need.values())
                    rows.append(
                        {
                            "policy": policy,
                            "reader_blocks": n,
                            "scope": key,
                            "pairing": pairing,
                            "deficits": deficits,
                            "unit": unit,
                            "scenario": scenario,
                            "fresh_photos": need,
                            "total": total,
                            "fits": [total <= cap for cap in (0, 3 * pool // 4, pool)],
                        }
                    )
    return {"capacities": [0, 3 * pool // 4, pool], "rates": rates, "scenarios": rows}


def menu():
    """Strict oracle lower bounds. Examples, never a complete gate power model."""
    rows = []
    n = 256
    for step, cutoff in ((50, 0), (50, 1), (100, 1)):
        q, finite = empirical76(n, step, cutoff)
        k = int(np.flatnonzero(q < 0.05)[0])

        def probability(rate, finite=finite):
            return float(binom.pmf(np.arange(n + 1), n, rate) @ finite)

        def needed(p):
            return brentq(lambda x: probability(x) - p, 0.0, 1.0)

        boundary_checks = []
        for count in (k - 1, k, k + 1):
            draws = np.random.default_rng(SEED).binomial(n, count / n, DRAWS)
            lower, passed = linear_q05(draws, n, step, cutoff)
            boundary_checks.append(
                {
                    "events": count,
                    "finite_pass": float(finite[count]),
                    "seed42_lower_pp": lower,
                    "seed42_pass": bool(passed),
                }
            )
        rows.append(
            {
                "step_pp": step,
                "cutoff_pp": cutoff,
                "above_zero_or_one": k,
                "checks": boundary_checks,
                "prob_at_1pp": probability(1 / step),
                "prob_at_2pp": probability(2 / step),
                "rate_for_two": needed(0.90),
                "rate_for_ten": needed(0.98),
            }
        )
    z = float(CRITICAL + ndtri(0.98))
    return {
        "oracle": rows,
        "marginal_target": 0.98,
        "required_standardized_margin": z / math.sqrt(128),
        "required_standardized_targeted_photo": z / math.sqrt(256),
        "required_standardized_targeted_block": z / math.sqrt(128),
        "gate_pass": False,
        "status": "blocked_unevaluated",
        "all_ten_power": None,
    }


def ternary(pos, neg, sd, delta):
    """Moment matching on +pos, -neg and zero, including skewed nulls."""
    e2 = sd**2 + delta**2
    a = (e2 + neg * delta) / (pos * (pos + neg))
    b = (e2 - pos * delta) / (neg * (pos + neg))
    require(0 <= a <= 1 and 0 <= b <= 1 - a, "unattainable moments")
    return np.asarray([a, b, 1 - a - b]), np.asarray([pos, -neg, 0.0], dtype=float)


def observed_rate(count):
    # Wilson interval for simulation uncertainty, conditional on this grid cell.
    z = float(ndtri(0.975))
    p = int(count) / DRAWS
    den = 1 + z * z / DRAWS
    center = (p + z * z / (2 * DRAWS)) / den
    half = z * math.sqrt(p * (1 - p) / DRAWS + z * z / (4 * DRAWS**2)) / den
    return {"probability": p, "low": max(0.0, center - half), "high": min(1.0, center + half)}


def test_rate(total, squares, n):
    # Each row is a trial. The lower bound is zero under an all-zero tie.
    var = np.maximum(0.0, (squares - total**2 / n) / (n - 1))
    return observed_rate(np.count_nonzero(total > CRITICAL * np.sqrt(n * var)))


def bootstrap_rate(counts):
    from tools.refclef_power import signed_mass

    n = int(counts[0].sum())
    obs, weights = np.unique(counts[:, :2], axis=0, return_counts=True)
    q = signed_mass(n, *obs.T)
    # 999 or fewer nonpositive draws guarantee success. 1,001 guarantee failure.
    hi = float(weights @ binom.cdf(1000, DRAWS, q) / DRAWS)
    lo = float(weights @ binom.cdf(999, DRAWS, q) / DRAWS)
    limit = observed_rate(weights @ (q < 0.05))
    return {"infinite": limit, "finite_lower": lo, "finite_upper": hi}


def simulate():
    """Multinomial compression preserves whole-block covariance without case data."""
    rows = []
    rng = np.random.default_rng(SEED)
    for n in (1600, boundary(1.0)["sufficient"]):
        for name, step, sd in (("content", 25, 20), ("additions", 50, 24)):
            for pos, neg, delta in [(x, x, d) for x in (step, 100) for d in (0, 1)] + [
                (step, 100, 0),
                (100, step, 0),
            ]:
                probs, values = ternary(pos, neg, sd, delta)
                for rho in [None] if name == "content" else [0.0, 0.5, 1.0]:
                    row = {
                        "blocks": n,
                        "comparison": name,
                        "rho": rho,
                        "positive_pp": pos,
                        "negative_pp": neg,
                        "delta_pp": delta,
                    }
                    if rho is None or rho == 1.0:
                        counts = rng.multinomial(n, probs, size=DRAWS)
                        total = counts @ values
                        sq = counts @ (values**2)
                        if rho == 1.0:
                            row["naive"] = test_rate(2 * total, 2 * sq, 2 * n)
                        if n == 1600 and pos == neg == 100:
                            row["bootstrap"] = bootstrap_rate(counts)
                    else:
                        dist = rho * np.diag(probs) + (1 - rho) * np.outer(probs, probs)
                        counts = rng.multinomial(n, dist.ravel(), size=DRAWS)
                        mean = np.add.outer(values, values).ravel() / 2
                        total = counts @ mean
                        sq = counts @ (mean**2)
                        raw = counts @ np.add.outer(values**2, values**2).ravel()
                        row["naive"] = test_rate(2 * total, raw, 2 * n)
                    row["cluster"] = test_rate(total, sq, n)
                    if not delta:
                        row["error_warnings"] = [
                            key
                            for key in ("cluster", "naive")
                            if key in row and row[key]["low"] > 0.05
                        ]
                        if "bootstrap" in row and row["bootstrap"]["infinite"]["low"] > 0.05:
                            row["error_warnings"].append("bootstrap")
                    rows.append(row)
    return {"seed": SEED, "studies": DRAWS, "cells": rows}


def audit(data):
    inv = inventory(data)
    power_grid = planning(data, inv)
    needs = supply(inv)
    # Check even the most generous arithmetic ceiling. This never releases data.
    target = power_grid["conservative"]["sufficient"]
    optimistic = min(
        row["total"]
        for row in needs["scenarios"]
        if row["policy"] == "rho=1" and row["unit"] == "perfect"
    )
    floor = power(1600, 1.0)["floor"]
    pool = inv["clef"]["protected"]
    decision = {
        "scoring_cleared": False,
        "training_cleared": False,
        "registered_floor": power(1600, 0.0)["floor"],
        "stressed_floor": floor,
        "requested_floor": 0.8,
        "original_design_pass": floor >= 0.8,
        "required_blocks": target,
        "perfect_minimum_new_photos": optimistic,
        "optimistic_shortfall": max(0, optimistic - pool),
        "even_perfect_supply_fails": optimistic > pool,
        "independent_eligibility": False,
        "protected_allocated": 0,
        "release": "hold",
    }
    return {
        "inventory": inv,
        "planning": power_grid,
        "supply": needs,
        "menu": menu(),
        "calibration": simulate(),
        "decision": decision,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(inputs(args.inputs))
    args.output.mkdir(parents=True, exist_ok=False)
    for key, data in result.items():
        (args.output / (key + ".json")).write_text(
            json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
