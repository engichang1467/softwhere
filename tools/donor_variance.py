"""Reproducible planning calculations from published intervals and aggregate counts."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
import math
import numpy as np
from scipy.special import ndtri
from scipy.stats import chi2

from tools.refclef_power import (
    CRITICAL, SCALES, SEED, discrete80, gate76, gate80, minimum_blocks, minimum_effect,
)

# Public endpoints in percentage points. Provenance and interpretation are in the protocol.
INTERVALS = (
    ("70-B42", 769, 3.717, 0.56, 3.15),
    ("70-B43", 769, 3.717, 0.66, 3.37),
    ("72-D42", 769, 1.96, 1.1405359852003225, 2.4341604316612444),
    ("72-D43", 769, 1.96, -0.08964333645331689, 0.9496763215472577),
    ("72-C42", 1538, 1.96, -0.06157502012508525, 1.2498774433917472),
    ("72-C43", 1538, 1.96, -0.8945226226598137, 0.16823797139141736),
    ("72-D42", 1538, 1.96, -0.38070141280479375, 0.5410590935217069),
    ("72-D43", 1538, 1.96, -0.46773918088124855, 0.4520700952349184),
)


def calibrate():
    intervals = []
    for fit, n, critical, lo, hi in INTERVALS:
        sd = (hi-lo)*math.sqrt(n)/(2*critical)
        intervals.append(dict(source=fit, unit="block" if n == 769 else "photo",
                              units=n, critical=critical, low=lo, high=hi,
                              equivalent_sd=sd, equivalent_variance=sd**2))
    envelope = tuple(max(x["equivalent_sd"] for x in intervals if x["unit"] == u)
                     for u in ("block", "photo"))
    return intervals, {
        "reference": SCALES[0], "stress": SCALES[1], "proxy": envelope,
        "proxy_1.5": tuple(1.5*s for s in envelope),
        "proxy_2": tuple(2*s for s in envelope),
    }


def precision(n, alpha=.05/4):
    """Upper SD multiplier for four endpoints, under independent Gaussian clusters per test."""
    if type(n) is not int or n < 2 or not 0 < alpha < 1:
        raise ValueError("invalid precision design")
    return math.sqrt((n-1)/chi2.ppf(alpha, n-1))


def pilot_units(limit):
    if not 1.01 <= limit <= 2.:
        raise ValueError("unsupported precision target")
    n = 2
    while precision(n) > limit:
        n += 1
    return n


def sd_limit(n, target, effect=1.):
    """Necessary (not sufficient) for this marginal to permit the joint target."""
    if n <= 0 or not .5 < target < 1 or not 0 < effect <= 100:
        raise ValueError("invalid break-even parameters")
    return effect*math.sqrt(n)/(CRITICAL+ndtri(target))


def variance_analysis(counts):
    intervals, scales = calibrate()
    sufficient = {}
    for name, sd in scales.items():
        sufficient[name] = {str(int(100*t)): dict(
            necessary=minimum_blocks(sd, t, "ceiling"),
            sufficient=minimum_blocks(sd, t, "floor")) for t in (.8, .9)}
    out = dict(intervals=intervals, scales=scales, proportional=sufficient,
               pilot=[dict(relative_limit=x, units=pilot_units(x)) for x in (1.1, 1.15, 1.2, 1.25)],
               precision=[dict(n=n, upper_sd_factor=precision(n)) for n in (50, 100, 200, 400)],
               gate80={}, gate76={}, released=False)
    rng = np.random.default_rng(SEED)
    for scope in ("primary", "ceiling"):
        cells = counts["80"][scope]
        n = cells["qualified"]
        out["gate80"][scope] = {}
        for name in ("original", "exact", "site_support", "rebuild", "arithmetic"):
            b = cells[name]
            result = dict(blocks=b, photos=n, max_sd80=sd_limit(b, .8),
                          max_sd90=sd_limit(b, .9), scenarios={})
            for s, sd in scales.items():
                result["scenarios"][s] = dict(
                    one=gate80(b, n, sd, 1.),
                    mde80=minimum_effect(b, n, sd, .8),
                    mde90=minimum_effect(b, n, sd, .9))
                if name == "exact":
                    result["scenarios"][s]["curve"] = [
                        dict(pp=k/20, **gate80(b, n, sd, k/20)) for k in range(101)]
                    if s in ("reference", "stress"):
                        result["scenarios"][s]["synthetic"] = dict(
                            donor=discrete80(b, sd[0], 25, 1., rng),
                            additions=discrete80(n, sd[1], 50, 1., rng))
            out["gate80"][scope][name] = result
        menu = counts["76"][scope]
        shared = gate76(menu["qualified"])
        out["gate76"][scope] = dict(
            photos=menu["qualified"], conflict02_power=shared["curve"][20]["one"],
            min_conflict_rate80=shared["rate80_one"],
            margin_mde_sd={name: {str(int(100*t)): 1/sd_limit(menu[name],t) for t in (.8,.9)}
                           for name in ("original","exact","site_support","rebuild","arithmetic")})
    return out


PUBLIC_COUNTS_SHA = "73998c49bba7ef463e76c4b1077171afba877ebe009a9cb400d6d6a6f6977cde"


def read_counts(path, expected=PUBLIC_COUNTS_SHA):
    """Public runs consume only the independently reproduced, pinned cohort."""
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("unrecognized capacity digest")
    result = json.loads(data)
    if set(result) != {"80", "76"}:
        raise ValueError("unknown cohorts")
    for study, expected_n in (("80", (1471, 1654)), ("76", (119, 139))):
        for cohort, n in zip(("primary", "ceiling"), expected_n, strict=True):
            row = result[study][cohort]
            if (any(type(t) is not int or t < 0 for t in row.values())
                    or row["qualified"] != n
                    or not row["original"] <= row["exact"] <= row["site_support"]
                    <= row["arithmetic"] <= n//2 or row["rebuild"] > row["arithmetic"]
                    or row["unmatched_exact"] + 2*row["exact"] != n):
                raise ValueError("invalid cohort counts")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", type=Path)
    print(json.dumps(variance_analysis(read_counts(parser.parse_args().counts)),
                     allow_nan=False, sort_keys=True, indent=2))
