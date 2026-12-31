"""Build a disclosure-limited release of PR 112 aggregates. No row-level inputs."""

import json
from copy import deepcopy
from itertools import product
from pathlib import Path

PARTS = [("small", "medium", "large"), ("other_labels", "pair_label_only")]


def intervals(n, pct):
    candidates = [k for k in range(n + 1) if 5 * round(20 * k / n) == pct]
    return min(candidates), max(candidates)


def possible(old, new, part):
    """Enumerate the possible rare false-approval allocations after both publications.

    Each entry stores valid, false-approval and accepted totals, and whether
    the prior sorted rates can fit given the overall number of reversed pairs.
    Only marginal partitions are published, with no area x clutter intersections.
    """
    tp = old["proxy"]["tp"]
    fp = old["proxy"]["fp"]
    total = old["counts"]["color"]["both"]
    sorted_total = old["counts"]["sorted"]["both"]
    reversed_total = old["counts"]["color"]["reversed"]
    if not any(new[g]["fn"] is not None or new[g]["fn_given_valid"] is not None for g in part):
        return True
    # Enumerate the new FN disclosures against all previously possible splits
    # of the false approvals. Do not narrow the possible split in either partition.
    options = []
    for g in part:
        rates = old["strata"][g]["rates"]
        n = new[g]["n"]
        assert n == old["strata"][g]["n"]
        alo, ahi = intervals(n, rates[0])
        slo, shi = intervals(n, rates[1])
        lo, hi = intervals(n, rates[3])
        hidden = new[g]["fn_given_valid"]
        raw = new[g]["fn"]
        c_min = intervals(n, new[g]["collapse"])[0] if new[g]["collapse"] is not None else 0
        cells = []
        for a in range(alo, ahi + 1):
            for accept in range(lo, hi + 1):
                for mis in range(fp + 1):
                    fn = a - accept + mis
                    if not 0 <= fn <= a or mis > accept or mis > n - a:
                        continue
                    if raw is not None and (min(fn, n - fn) < 10 or 5 * round(20 * fn / n) != raw):
                        continue
                    if hidden is not None and (
                        a < 30 or min(fn, a - fn) < 10 or 5 * round(20 * fn / a) != hidden
                    ):
                        continue
                    if a + c_min > n or slo > n - c_min:
                        continue
                    cells.append((a, accept, mis, slo, min(shi, n - c_min), fn))
        if not cells:
            return False
        options.append(cells)
    # Last group follows by subtraction. Enumerate no memberships.
    last = {c[:3]: c for c in options[-1]}
    allocations = set()
    numerators = [set() for _ in part]
    for prefix in product(*options[:-1]):
        tail = last.get(
            tuple(x - sum(c[j] for c in prefix) for j, x in enumerate([total, tp + fp, fp]))
        )
        if tail is None:
            continue
        candidate = (*prefix, tail)
        if not sum(t[3] for t in candidate) <= sorted_total <= sum(t[4] for t in candidate):
            continue
        need = sum(max(0, t[3] - t[0]) for t in candidate)
        upper = sum(min(t[4], max(t[3], t[0])) for t in candidate)
        if need + max(0, sorted_total - upper) > reversed_total:
            continue
        allocations.add(tuple(t[2] for t in candidate))
        for num, t in zip(numerators, candidate, strict=True):
            num.add(t[5])
    return all(len(a) >= 2 for a in numerators) and all(
        x in allocations for x in product(range(fp + 1), repeat=len(part)) if sum(x) == fp
    )


def release(source, prior):
    out = deepcopy(source)
    for k, m in out["models"].items():
        for p in PARTS:
            for field in ("fn_given_valid", "fn"):
                if possible(prior["models"][k], m["groups"], p):
                    break
                for g in p:
                    m["groups"][g][field] = None
            assert possible(prior["models"][k], m["groups"], p)
        # Retain the global D-only, S-only, joint and missing partition.
        # Bin the two overlapping instrument counts to avoid a redundant fine split.
        v = m["verification"]
        for field in ("detector_close", "pointer_close"):
            val = v.pop(field)
            v[field + "_range"] = [10 * (val // 10), min(v["fn"], 10 * (val // 10) + 9)]
    return out


if __name__ == "__main__":
    import sys

    if not __debug__:
        raise RuntimeError("Assertions needed")
    old = Path(sys.argv[1]).read_bytes()
    from hashlib import sha256

    assert (
        sha256(old).hexdigest() == "a98c5ca987c0f1e899ebeddf9e4fc960367e7f39a8468dee1c8b942df26e9b7e"
    )
    data = json.loads(Path(sys.argv[2]).read_bytes())
    from tools.oi_replay import validate

    validate(data)
    final = release(data, json.loads(old))
    Path(sys.argv[3]).write_text(
        json.dumps(final, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    )
    print("Privacy checks passed. Protected partitions and grouped instrument counts only.")
