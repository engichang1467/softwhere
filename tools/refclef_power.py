"""Prospective power only. Reads aggregate counts, never model or photo data."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri
from scipy.stats import binom, nbinom

DRAWS = 20_000
SEED = 42
CRITICAL = float(ndtri(.95))
SCALES = ((12, 16), (16, 20))  # SD in pp at the actual cluster unit


def bounds(marginal):
    """Frechet intersection bounds for a conjunction, without independence."""
    p = tuple(map(float, marginal))
    if not p or not all(0 <= v <= 1 for v in p):
        raise ValueError("expected probabilities")
    return max(0., 1. - math.fsum(1. - v for v in p)), min(p)


def marginal(n, effect, sd):
    if type(n) is not int or n <= 0 or not math.isfinite(sd) or sd <= 0 or not math.isfinite(effect):
        raise ValueError("invalid design")
    return float(ndtr(effect * math.sqrt(n) / sd - CRITICAL))


def gate80(blocks, photos, scales, effect):
    donor = marginal(blocks, effect, scales[0])
    additions = marginal(photos, effect, scales[1])
    floor, ceiling = bounds([donor, additions] * 2)
    return dict(donor=donor, additions=additions, floor=floor, ceiling=ceiling)


def minimum_effect(blocks, photos, scales, target):
    """Common true accuracy difference needed to reach the joint floor."""
    return brentq(lambda v: gate80(blocks, photos, scales, v)["floor"] - target, 0., 100.)


def minimum_blocks(scales, target, bound):
    """At +1 pp and two photos per block. Solve on integers."""
    if bound not in ("floor", "ceiling") or not 0 < target < 1:
        raise ValueError("invalid target")
    lo, hi = 0, 1
    while gate80(hi, hi*2, scales, 1.)[bound] < target:
        hi *= 2
    while hi > lo + 1:
        mid = (hi+lo)//2
        if gate80(mid, 2*mid, scales, 1.)[bound] >= target:
            hi = mid
        else:
            lo = mid
    return hi


def signed_mass(n, wins, losses):
    """Exact empirical-bootstrap P(mean <= 0) for {-g,0,+g} whole clusters.

    Conditional on m nonzero clusters in a resample, wins are binomial.
    Sum over m for each distinct observed histogram, never over expressions.
    """
    wins, losses = np.asarray(wins), np.asarray(losses)
    nonzero = wins + losses
    if (type(n) is not int or n < 1 or wins.ndim != 1 or wins.shape != losses.shape
            or wins.dtype.kind not in "iu" or losses.dtype.kind not in "iu"
            or np.any(wins > n) or np.any(losses > n) or np.any(nonzero > n)
            or np.any(wins < 0) or np.any(losses < 0)):
        raise ValueError("impossible histogram")
    out = np.ones(len(wins))
    out[losses == 0] = (1 - wins[losses == 0] / n)**n
    active = np.flatnonzero((wins > 0) & (losses > 0))
    for batch in range(0, len(active), 64):
        idx = active[batch:batch+64]
        m = np.arange(n+1)
        prob = binom.pmf(m, n, nonzero[idx, None]/n)
        win_prob = (wins[idx]/nonzero[idx])[:, None]
        out[idx] = (prob * binom.cdf(m//2, m, win_prob)).sum(axis=1)
    return np.clip(out, 0., 1.)


def discrete80(n, sd, step, effect, rng):
    """20k prospective studies. Match mean/variance with one signed jump size."""
    mass = (sd**2 + effect**2) / step**2
    win = (mass + effect/step)/2
    loss = mass - win
    if min(win, loss, 1-mass) < 0:
        raise ValueError("infeasible moments")
    counts = rng.multinomial(n, [win, loss, 1-mass], size=DRAWS)
    observed, weights = np.unique(counts[:, :2], axis=0, return_counts=True)
    q = signed_mass(n, *observed.T)
    power = float(weights @ (q < .05) / DRAWS)
    # NumPy's linear quantile lies between order stats 1000 and 1001.
    # At exactly 1,000 nonpositive values the signs alone need not suffice.
    lower, upper = [float(weights @ binom.cdf(k, DRAWS, q) / DRAWS)
                    for k in (999, 1000)]
    return dict(unit_count=n, sd_pp=sd, jump_pp=step, effect_pp=effect,
                limiting=power, mcse=math.sqrt(power*(1-power)/DRAWS),
                finite_lower=lower, finite_upper=upper)


def oracle_gain(success_a, success_b):
    """Both 4-bit sets must be nonempty and disjoint. Preserve all ties."""
    if any(type(s) is not int or not 0 <= s < 16 for s in (success_a, success_b)):
        raise ValueError("invalid success mask")
    return .5 if success_a and success_b and not success_a & success_b else 0.


def empirical76(n, step, threshold):
    """Conditional pass probability given k event photos for all k=0,...,n.

    Both step and threshold are in pp. Every improving photo contributes the
    same gain in a scenario. This is not a model of arbitrary mixed gains.
    """
    if n < 1 or (step, threshold) not in ((50, 0), (50, 1), (100, 1)):
        raise ValueError("unsupported contrast")
    rates = np.arange(n+1) / n
    c = (threshold*n) // step
    q = binom.cdf(c, n, rates)
    # At the one ambiguous count, condition on the largest low observation j
    # and ask whether .05*j + .95*minimum_high exceeds the strict threshold.
    finite = binom.cdf(999, DRAWS, q)
    if 19*(c+1)*step > 20*n*threshold:
        return q, binom.cdf(1000, DRAWS, q)
    # Difference of bounded CDFs avoids direct PMF overflow at q near 0 or 1.
    boundary = binom.cdf(1000, DRAWS, q) - finite
    idx = (q > 0) & (q < 1) & (boundary > 0)
    x, qi = rates[idx], q[idx]
    conditional = np.zeros_like(x)
    for j in range(c+1):
        max_prob = ((binom.cdf(j, n, x) / qi)**1000
                    - (binom.cdf(j-1, n, x) / qi)**1000)
        cutoff = max(c, (20*n*threshold - j*step) // (19*step))
        min_prob = np.minimum(1., binom.sf(cutoff, n, x) / binom.sf(c, n, x))**19000
        conditional += max_prob * min_prob
    finite[idx] += boundary[idx] * conditional
    return q, np.clip(finite, 0., 1.)


def linear_q05(draws, n, step, threshold):
    """Compare the 20,000-draw linear 5th percentile exactly at equality."""
    if len(draws) != DRAWS or n <= 0:
        raise ValueError("expected 20,000 draws and a nonempty panel")
    ordered = np.partition(draws, [999, 1000])
    numerator = step * (int(ordered[999]) + 19 * int(ordered[1000]))
    return numerator / (20*n), numerator > 20*n*threshold


def gate76(n, step=50, threshold=0):
    q, finite = empirical76(n, step, threshold)
    kmin = int(np.flatnonzero(q < .05)[0])
    ks = np.arange(n + 1)

    def power(rate):
        return float(binom.pmf(ks, n, rate) @ finite)

    sensitivity = []
    for k in range(max(kmin-1, 0), min(kmin+2, n+1)):
        # Equivalent to sampling n whole photographs with replacement.
        resamples = np.random.default_rng(SEED).binomial(n, k/n, DRAWS)
        lower, passed = linear_q05(resamples, n, step, threshold)
        sensitivity.append(dict(events=k, zero_or_below=float(q[k]), lower_pp=lower,
                                seed42_pass=passed, pass_over_seeds=float(finite[k])))
    curve = []
    for percent in range(101):
        rate = percent / 1000
        p = power(rate)
        lo, hi = bounds([p]*2)
        curve.append(dict(rate=rate, effect_pp=step*rate, one=p, both_floor=lo, both_upper=hi,
                          limit=float(binom.sf(kmin-1, n, rate))))
    return dict(n=n, gain_pp=step, threshold_pp=threshold, limiting_min_events=kmin,
                sensitivity=sensitivity, curve=curve,
                rate80_one=brentq(lambda t: power(t)-.8, 0, 1),
                rate80_both_floor=brentq(lambda t: power(t)-.9, 0, 1))


def designs(panels, name):
    main, reserve = panels[name], panels[name + "-alternates"]
    for tab in (main, reserve):
        f, g = tab["photo_bins"], tab["block_bins"]
        if (any(type(v) is not int or v < 0 for v in [*f, *g]) or len(f) != 3 or len(g) != 3
                or sum(f) != 2*sum(g) or f[2] != g[1]+2*g[2]
                or tab["photos"] != sum(f) or tab["blocks"] != sum(g)
                or tab["expressions_pass"] != 2*f[2]+f[1]):
            raise ValueError("invalid aggregate cells")
    b, p = main["block_bins"][2], main["photo_bins"][2]
    return {"primary": (b, p),
            "ceiling": (b + reserve["block_bins"][2], p + reserve["photo_bins"][2]),
            "planned": (main["blocks"], main["photos"])}


def expansion(main, reserves):
    """Scenario only. No lookups of reserve identities or unused photos."""
    need = main["blocks"] - main["block_bins"][2] - reserves["block_bins"][2]
    current = ((main["block_bins"][2] + reserves["block_bins"][2])
               / (main["blocks"] + reserves["blocks"]))
    if need <= 0:
        return []
    rates = [.15, .20, current, .25, .30, .40, .50]
    return [dict(yield_assumption=y, missing_blocks=need,
                 photos_for_expected_yield=2*math.ceil(need/y),
                 photos_for_90pct_chance=2*int(need + nbinom.ppf(.9, need, y)))
            for y in sorted(set(rates)) if y > 0]


def compute(data):
    panels = data["panels"]
    if data["scoring_cleared"] is not False or data["training_cleared"] is not False:
        raise ValueError("unexpected release state")
    expected = {"80": 3200, "76": 256, "80-alternates": 400, "76-alternates": 32}
    if (set(panels) != set(expected) or
            any(panels[k]["photos"] != n for k, n in expected.items()) or
            [sum(z["photo_bins"][j] for z in panels.values()) for j in range(3)]
            != [425, 1670, 1793]):
        raise ValueError("aggregate totals disagree with the frozen cohort")
    rng = np.random.default_rng(SEED)
    out = dict(seed=SEED, draws=DRAWS, gate80={}, gate76={}, proportional_n=[],
               expansion={}, scoring_cleared=False, training_cleared=False)
    for name in ("80", "76"):
        out["expansion"][name] = expansion(panels[name], panels[name+"-alternates"])
    for sd in SCALES:
        for p in (.8, .9):
            out["proportional_n"].append(dict(
                sd=sd, joint_target=p, necessary_blocks=minimum_blocks(sd, p, "ceiling"),
                sufficient_blocks=minimum_blocks(sd, p, "floor")))
    for label, (b, n) in designs(panels, "80").items():
        scenarios = []
        for sd in SCALES:
            curve = [{"pp": k/20, **gate80(b, n, sd, k/20)} for k in range(101)]
            scenarios.append(dict(
                sd=sd, at_one=curve[20], curve=curve,
                effect80_pp=minimum_effect(b, n, sd, .8),
                effect90_pp=minimum_effect(b, n, sd, .9),
                halfwidth_donor=CRITICAL*sd[0]/math.sqrt(b),
                halfwidth_photo=CRITICAL*sd[1]/math.sqrt(n),
                discrete_donor=discrete80(b, sd[0], 25, 1., rng),
                discrete_additions=discrete80(n, sd[1], 50, 1., rng)))
        out["gate80"][label] = dict(blocks=b, photos=n, scenarios=scenarios)
    for label, (b, n) in designs(panels, "76").items():
        # Margin SD in nats is unknown. Report standardized effects, not a raw margin.
        out["gate76"][label] = dict(
            blocks=b, photos=n, shared=gate76(n), half_gain=gate76(n, 50, 1),
            full_gain=gate76(n, 100, 1),
            margin_mde80_in_sd=(CRITICAL+ndtri(.8))/math.sqrt(b),
            margin_photo_naive_in_sd=(CRITICAL+ndtri(.8))/math.sqrt(n),
            targeted_additions_mde80_pp=[(CRITICAL+ndtri(.8))*s/math.sqrt(n) for s in (16, 20)])
    return out


CAPACITY_SHA = "6e32a02d919c2d7f883bf92911770023398a7279c3dbd1738172872431a7d32f"


def read_capacity(path, expected=CAPACITY_SHA):
    """Only allow the reviewed aggregate file in the public reproduction command."""
    buf = path.read_bytes()
    if sha256(buf).hexdigest() != expected:
        raise ValueError("capacity file differs from the reviewed release")
    return json.loads(buf)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("capacity", type=Path)
    args = ap.parse_args()
    print(json.dumps(compute(read_capacity(args.capacity)),
                     sort_keys=True, allow_nan=False, indent=2))
