"""Independent small-set checks for the PR55 fixed-panel credit diagnostic.

The second implementation uses explicit Python sets. It never persists
individual component identities, decision locations or private arrays.
"""

import numpy as np


def _check(p, cause):
    if not p:
        raise ValueError(cause)


def spatial(P, labels, changes, targets, frozen):
    """Reconstruct the effect grid independently from the stored site sets."""
    n = len(P["ok"])
    _check(labels.shape == (n, 1369) and changes.shape == (n, 2), "Unaligned inputs")
    _check(targets.shape == frozen.shape == (n,), "Wrong component support")
    _check((P["robust"] <= P["ok"]).all(), "Non-nested cohorts")
    result = {}
    for cohort in ("ok", "robust"):
        valid = (targets >= 6) & P[cohort]
        count = int(valid.sum())
        geometry = {k: dict(n=count, added=0, lost=0, different=0, positive=0,
                            negative=0, newsites=0) for k in ("E", "R", "cascade")}
        agreement = {k: dict(aligned=0, opposed=0, flat=0, ties=0)
                     for k in ("EE", "ER", "RE", "RR")}
        totals = {a+b: 0 for a in "ERAB" for b in "ER"}
        final = same = 0
        for j in np.flatnonzero(valid):
            locs = [set(map(int, ids)) for ids in P["sites"][j]]
            _check(all(len(s) == 72 for s in locs) and len(locs[0]-locs[1]) == 1,
                   "Wrong site count")
            hits = [{int(labels[j, k]) for k in sites} - {-1} for sites in locs]
            _check(len(hits[0]) == frozen[j], "Reference hits differ")
            _check(all(len(h) <= targets[j] for h in hits), "Component overflow")
            if P["step"][j] == 71:
                final += 1
                _check(np.array_equal(*P["sites"][j, 1:]), "Final-slot suffix changed")
            if locs[1] == locs[2]:
                same += 1
                _check(hits[1] == hits[2], "Identical layouts changed hit set")
            for k, a, b in (("E", 1, 0), ("R", 2, 0), ("cascade", 2, 1)):
                rec = geometry[k]
                rec["added"] += len(hits[a] - hits[b])
                rec["lost"] += len(hits[b] - hits[a])
                rec["different"] += int(hits[a] != hits[b])
                rec["positive"] += int(len(hits[a]) > len(hits[b]))
                rec["negative"] += int(len(hits[a]) < len(hits[b]))
                rec["newsites"] += int(locs[a] != locs[b])
            for idx, actual in enumerate("ER"):
                change = len(hits[idx+1]) - len(hits[0])
                _check(change == changes[j, idx], "Closed form and explicit hits differ")
                totals["A"+actual] += change
                totals["B"+actual] += max(change, 0)
                for a, rule in enumerate("ER"):
                    d = float(P["gain"][j, a])
                    key = rule + actual
                    _check(np.isfinite(d), "Nonfinite calibration loss")
                    outcome = ("flat" if not change else "ties" if abs(d) <= 1e-6 else
                               "aligned" if d * change > 0 else "opposed")
                    agreement[key][outcome] += 1
                    if d > 1e-6:
                        totals[key] += change
        totals.update(switchE=totals["RE"] - totals["EE"],
                      switchR=totals["RR"] - totals["ER"],
                      joint=totals["RR"] - totals["EE"], room=totals["BR"] - totals["RR"])
        result[cohort] = dict(geometry=geometry, agreement=agreement, net=totals,
                              last_slot=final, unchanged_exchange_replay_set=same)
    return result


def action(P, rows, subset):
    """Explicit square suppression, independent of the score-selection kernel."""
    match = tied = both = chosen = good = pref = other = 0
    count = 0
    for i in np.flatnonzero(P["robust"] & subset):
        count += 1
        t = int(P["step"][i])
        orig, alt = map(int, P["sites"][i, :2, t])
        _check(P["gain"][i, 1] != 0 and orig != alt, "Bad robust pair")
        a, b = (alt, orig) if P["gain"][i, 1] > 0 else (orig, alt)
        s = rows["scores"][i, t // 18]
        path = list(map(int, rows["sites"][i]))
        _check(len(set(path)) == 72, "Invalid trained layout")
        _check(not (a in path and b in path), "Adjacent sites cannot both be selected")
        match += int(s[a] > s[b])
        tied += int(s[a] == s[b])
        pref += int(a in path)
        other += int(b in path)
        forbidden = set()
        for k in path[:t]:
            x, y = divmod(k, 37)
            forbidden.update(x1*37+y1 for x1 in range(max(x-1,0), min(37,x+2))
                             for y1 in range(max(y-1,0), min(37,y+2)))
        if not forbidden.intersection({a, b}):
            both += 1
            chosen += int(path[t] in (a, b))
            good += int(path[t] == a)
            best = min(set(range(1369)) - forbidden, key=lambda k: (-float(s[k]), k))
            _check(best == path[t], "Actual prefix and score ranking disagree")
    return dict(n=count, preferred=match, ties=tied, available=both, chosen=chosen,
                match=good, any_preferred=pref, any_other=other)
