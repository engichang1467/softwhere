"""Paired score-placement contrasts and exact component turnover, conditioned on PR 47."""

import numpy as np

from . import dense_border_stats as border
from .dense_hybrid import vacancies
from .dense_ranked import METHODS, PAIRS
from .dense_stats import _group_totals


EXTERNAL = (*border.EXTERNAL, "matched_rank8")
CANDIDATES = ("soft_rank8", "matched_rank8")
PRIMARY = ("soft_rank8-soft_cap8", "soft_rank8-soft_sham8")


def contrasts(values):
    diff = {f"{m}-{ref}": values[m] - values[ref]
            for m in CANDIDATES for ref in METHODS if ref != m}
    for control in ("cap8", "sham8"):
        diff[f"interaction_{control}"] = (diff[f"soft_rank8-soft_{control}"]
                                         - diff[f"matched_rank8-matched_{control}"])
    return diff


def geometry(sites):
    out = border.geometry(sites, methods=METHODS)
    for start, channels, first in PAIRS:
        slots = vacancies(channels.stop - channels.start, 8)
        for j in (first, first+1):
            new = sites[:, j, slots]
            overlap = {}
            for k in (start+2, first+1 if j == first else first):
                old = sites[:, k, slots]
                shared = (new[:, :, None] == old[:, None, :]).any(2).sum(1)
                overlap[METHODS[k]] = np.bincount(shared, minlength=9).tolist()
            out["replacements"][METHODS[j]] = dict(**border.occupancy(new), overlap=overlap)
    return out


class Recovery:
    """Paired component-level transitions within each image, pooled over scene draws."""

    def __init__(self, images):
        self.items = [(a, c, j) for a, _, first in PAIRS for c in (a+1, a+2)
                      for j in (first, first+1)]
        self.rows = np.zeros((images, len(self.items), 6), dtype=np.int64)

    def record(self, i, coverage):
        if coverage.ndim != 2 or len(coverage) != len(METHODS):
            raise ValueError("Expected all twelve methods for recovery")
        hits = coverage > 0
        for col, (base, comparator, candidate) in enumerate(self.items):
            native, before, after = hits[[base, comparator, candidate]]
            lost = native & ~before
            self.rows[i, col] = ((lost & after).sum(), lost.sum(), (~native & ~before & after).sum(),
                                 (before & ~after).sum(), before.sum(), after.sum())

    def summarize(self, keep, groups, *, draws=20_000):
        values = self.rows.copy()
        values[~keep] = 0
        names = tuple(f"{METHODS[j]}-{METHODS[c]}" for _, c, j in self.items)
        # The set of recoverable misses differs by comparator. Keep the same
        # scene draws even if one comparator has no opportunities in one draw.
        order = np.argsort(groups, kind="stable")
        table = _group_totals(values[order, :, :2], np.asarray(groups)[order])
        n = len(table)
        rng = np.random.default_rng(42)
        samples = np.full((draws, len(names)), np.nan)
        for i in range(0, draws, 64):
            size = min(draws-i, 64)
            ids = rng.integers(n, size=(size, n)) + n * np.arange(size)[:, None]
            weights = np.bincount(ids.ravel(), minlength=size*n).reshape(size, n)
            top, bottom = (weights @ table.reshape(n, -1)).reshape(size, -1, 2).transpose(2, 0, 1)
            np.divide(100 * top, bottom, where=bottom > 0, out=samples[i:i+size])
        result = {}
        for j, (name, sums) in enumerate(zip(names, values.sum(0), strict=True)):
            restored, missed, new, sacrificed, before, after = map(int, sums)
            if restored + new - sacrificed != after - before:
                raise ValueError("Component turnover disagrees with total hits")
            sample = samples[:, j]
            valid = sample[np.isfinite(sample)]
            interval = ([100 * restored / missed, *np.quantile(valid, [.025, .975]).tolist()]
                        if missed and len(valid) else None)
            result[name] = dict(restored=restored, missed_native=missed, other_gains=new,
                                sacrificed=sacrificed, hits_before=before, hits_after=after,
                                recovered_pct=interval, defined_draws=len(valid))
        return result


def decide(study):
    q = study["score"]

    def lower(metric, ref):
        return round(metric["delta_pp"][f"soft_rank8-{ref}"][1], 12)

    quality = q["shared"]
    tests = dict(improves_native=lower(quality, "soft_native") > 0,
                 improves_random=lower(quality, "random_d2") > 0,
                 retains_gap=lower(quality, "soft_gap8") >= -.5,
                 retains_cap=lower(quality, "soft_cap8") >= -.5)
    for ref in EXTERNAL:
        tests[f"quality_{ref}"] = lower(quality, ref) > .5
        for role in ("same", "rotate"):
            tests[f"{role}_{ref}"] = bool(study[role]["latency"][f"soft_rank8-{ref}"]["screen"])
    for group in ("eligible", "crowded"):
        metric = q["components"][group]["any_hit"]
        tests[f"{group}_native"] = lower(metric, "soft_native") >= -.5
        tests[f"{group}_cap"] = lower(metric, "soft_cap8") > 0
        tests[f"{group}_sham"] = lower(metric, "soft_sham8") > 0
    tests["b1_exact"] = (set(study["repeat"]) == set(METHODS)
                         and all(study[r]["exact"] for r in ("same", "rotate"))
                         and all(v["sites"] == v["stamps"] == v["counts"] == 0
                                 for v in study["repeat"].values()))
    tests["all_pass"] = all(tests.values())
    # Report these separately from the nominal, conjunctive development screen.
    recall = q["components"]["crowded"]["any_hit"]
    tests["mechanism"] = tests["crowded_cap"] and tests["crowded_sham"]
    tests["adjusted_mechanism"] = all(round(recall["adjusted_pp"][m][1], 12) > 0 for m in PRIMARY)
    tests["specific"] = round(recall["delta_pp"]["interaction_sham8"][1], 12) > 0
    return tests


if __name__ == "__main__":
    from .dense_ownership_stats import main

    main(study_name="ranked")
