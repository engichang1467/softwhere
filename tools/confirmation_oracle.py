"""Exhaustive four-photo oracle. No real panel, power estimate or authorization."""
from collections import Counter
from fractions import Fraction
from itertools import product
from math import factorial
import argparse
import json

import numpy as np

from textaware import synthetic_confirmation as c


def fixture():
    """Unequal pair counts. Correlated endpoints, different data for each reader."""
    for r, reader in enumerate(c.READERS):
        for p, count in enumerate((1, 3, 2, 4)):
            for i in range(count):
                for seed in c.SEEDS:
                    for side in (0, 1):
                        rng = np.random.default_rng([r, p, i, seed, side])
                        valid = rng.integers(0, 5, size=(len(c.ARMS), 6)) > 0
                        overlap = rng.integers(0, 5, size=valid.shape)/4
                        for a in ("fixed_image", "learned_image"):
                            ix = c.ARMS.index(a)
                            for x in (valid, overlap):
                                x[ix, 1::2] = x[ix, ::2]
                        yield c.Observation(reader, p, i, seed, side, valid, overlap)


def rational_vectors(rows, reader):
    vectors = []
    for p, count in enumerate((1, 3, 2, 4)):
        subset = [x for x in rows if x.photo == p and x.reader == reader]
        if len(subset) != 6*count:
            raise ValueError("incomplete enumeration")

        def mean(arm, cell):
            i, j = c.ARMS.index(arm), c.CELLS.index(cell)
            hits = sum(int(x.valid[i, j] and x.iou[i, j] >= .5) for x in subset)
            return Fraction(hits, 6*count)

        h, hs, r, rs, q, qs = [mean("paired", k) for k in c.CELLS]
        o, os, v, vs = [mean("ordinary", k) for k in c.CELLS[:4]]
        d = h-hs
        t = d-(r-rs)
        row = [h-o, h-mean("half", "H_own"), d, h-r, t, t-(o-os-v+vs), h-q, d-(q-qs)]
        vectors.append(row+[h-mean(arm, "H_own") for arm in c.CONTROLS])
    return vectors


def enumerate_draws(vectors):
    draws = []
    histogram = Counter()
    for selected in product(range(4), repeat=4):
        draws.append([sum(column)/4 for column in zip(*(vectors[i] for i in selected))])
        histogram[tuple(selected.count(i) for i in range(4))] += 1
    for multiplicities, observed in histogram.items():
        count = factorial(4)
        for k in multiplicities:
            count //= factorial(k)
        if observed != count:
            raise ValueError("multiplicity mismatch")
    return draws, len(histogram)


def exact(vectors):
    draws, buckets = enumerate_draws(vectors)
    estimates = [sum(column)/4 for column in zip(*vectors)]
    low, pvalues = [], []
    for j, samples in enumerate(zip(*draws)):
        if j < 8:
            # Linear fifth percentile at index 12.75 in a 256-value sorted table.
            ordered = sorted(samples)
            low.append((ordered[12]+3*ordered[13])/4)
        else:
            extreme = sum(x >= 2*estimates[j] for x in samples)
            pvalues.append(Fraction(1+extreme,257) if len(set(samples)) > 1 else Fraction(1))
    adjusted = [max(min(1, (8-k)*p) for k,p in enumerate(sorted(pvalues)) if p <= target)
                for target in pvalues]
    return estimates, low, pvalues, adjusted, draws, buckets


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--synthetic", action="store_true", required=True)
    parser.parse_args()
    rows = list(fixture())
    reports = {}
    for reader in c.READERS:
        estimates, lower, raw, adjusted, draws, buckets = exact(rational_vectors(rows, reader))
        reports[reader] = dict(ordered_draws=len(draws), unique_multiplicities=buckets,
                               estimates=list(map(float, estimates)), lower=list(map(float,lower)),
                               raw=list(map(float,raw)), holm=list(map(float,adjusted)))
    print(json.dumps(dict(readers=reports, synthetic=True, decisions_released=0,
                          scientific_power=None, training_updates=0), sort_keys=True))


if __name__ == "__main__":
    main()
