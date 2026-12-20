"""Post hoc PR55 K72 ranks for one fitted arm and one seed at a time.

The caller authenticates and slices the FP64-confirmed PR53 reversals.
X is the old original and Y the old direct-exchange neighbor. prefer=True
means the old replay CE preferred Y. The crowded subset is defined by at
least six eligible components before selection. Both prefix calculations
use the same final FP32 scores. These are spatial and ranking diagnostics.
They cannot identify live supervision, causal effects or current quality.
"""

from collections.abc import Mapping

import numpy as np


_K, _N, _Q = 72, 37**2, 18
_IDS = np.arange(_N)
_SLOTS = np.arange(_K)
_PADDED = np.pad(_IDS.reshape(37, 37), 1, constant_values=_N)
_NEAR = np.lib.stride_tricks.sliding_window_view(_PADDED, (3, 3)).reshape(_N, 9)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _array(a, shape, dtype):
    _require(isinstance(a, np.ndarray) and not np.ma.isMaskedArray(a) and a.shape == shape
             and a.dtype == dtype, "Wrong array shape or dtype")
    return np.asarray(a)


def _ints(a, shape, low, high):
    _require(isinstance(a, np.ndarray) and not np.ma.isMaskedArray(a) and a.shape == shape
             and a.dtype.kind in "iu" and (not a.size or low <= int(a.min()) <= int(a.max()) <= high),
             "Invalid integer column")
    return np.asarray(a, dtype=np.int64)


def _d2(layouts):
    cells = np.zeros((len(layouts), _N), dtype=np.uint8)
    np.put_along_axis(cells, layouts, 1, axis=1)
    grid = cells.reshape(len(layouts), 37, 37)
    vertical = grid[:, 1:] + grid[:, :-1]
    _require((cells.sum(1) == _K).all() and (vertical[:, :, 1:] + vertical[:, :, :-1] <= 1).all(),
             "Duplicate site or D2 conflict")


def _inputs(D, A):
    _require(isinstance(D, Mapping) and isinstance(D.get("step"), np.ndarray)
             and D["step"].ndim == 1 and len(D["step"]) > 0, "Expected one nonempty robust cohort")
    n = len(D["step"])
    step = _ints(D["step"], (n,), 0, 71)
    orig = _ints(D.get("orig"), (n, _K), 0, _N-1)
    alt = _ints(D.get("alt"), (n,), 0, _N-1)
    prefer = _array(D.get("prefer"), (n,), np.bool_)
    crowd = _array(D.get("crowd"), (n,), np.bool_)
    actual = _ints(A, (n, _K), 0, _N-1)
    row = np.arange(n)
    x = orig[row, step]
    distance = np.maximum(abs(x//37 - alt//37), abs(x%37 - alt%37))
    _require((distance == 1).all(), "Expected an adjacent, different alternative")
    direct = orig.copy()
    direct[row, step] = alt
    for picks in (orig, direct, actual):
        _d2(picks)
    return step, orig, np.column_stack((x, alt)), prefer, crowd, actual


def _available(layout, step):
    row, slot = np.nonzero(_SLOTS < step[:, None])
    blocked = np.zeros((len(step), _N+1), dtype=bool)
    blocked[row[:, None], _NEAR[layout[row, slot]]] = True
    return ~blocked[:, :_N]


def _first(layout, step, pair):
    # Compare both candidates with the prefix itself, including distance zero.
    past = layout[:, None, :]
    sites = pair[:, :, None]
    close = (abs(past//37 - sites//37) < 2) & (abs(past%37 - sites%37) < 2)
    block = close & (_SLOTS < step[:, None, None])
    return np.where(block.any(2), block.argmax(2), -1).astype(np.int64)


def _complete(order, prefix):
    """Keep the prefix and scan every affected quota from the top of its map."""
    taken = len(prefix)
    result = np.empty(_K, dtype=np.int64)
    result[:taken] = prefix
    blocked = np.zeros(_N+1, dtype=bool)
    blocked[_NEAR[prefix]] = True
    for owner in range(taken//_Q, 4):
        end = (owner+1)*_Q
        for site in order[owner]:
            if not blocked[site]:
                result[taken] = site
                blocked[_NEAR[site]] = True
                taken += 1
                if taken == end:
                    break
        _require(taken == end, "Infeasible D2 quota")
    return result


def compute(D: Mapping, S: np.ndarray, A: np.ndarray) -> dict[str, np.ndarray]:
    """Return private integer arrays for an authenticated robust slice of n rows.

    D contains step[n], orig[n,72], alt[n], prefer[n] and crowd[n]. S is the
    final float32[n,4,1369] field and A its ordered integer[n,72] layout.
    rank and oldrank [n,2] are one-based positions among ALL eligible sites
    on the old slot's owner map after the trained or original prefix, in
    X,Y order. Zero means blocked. first [n,2] holds the earliest zero-based
    trained blocker or -1. pref [n] is +1 for Y>X, -1 for Y<X, 0 for a raw
    tie, even when blocked. Lower flat ID resolves ties in layouts and ranks.
    forced [n,2,72] keeps the trained prefix, inserts X or Y, and regenerates
    the suffix. Both layouts are all -1 unless both candidates are available.
    """
    step, orig, pair, _, _, actual = _inputs(D, A)
    n = len(step)
    scores = _array(S, (n, 4, _N), np.float32)
    _require(np.isfinite(scores).all(), "Nonfinite fitted scores")
    owner = scores[np.arange(n), step//_Q]
    raw = np.take_along_axis(owner, pair, axis=1)
    pref = np.where(raw[:, 1] > raw[:, 0], 1, np.where(raw[:, 1] < raw[:, 0], -1, 0))
    ahead = ((owner[:, None, :] > raw[:, :, None]) |
             ((owner[:, None, :] == raw[:, :, None]) & (_IDS < pair[:, :, None])))

    def ranks(picks):
        eligible = _available(picks, step)
        counts = (eligible[:, None, :] & ahead).sum(2, dtype=np.int64)
        return np.where(np.take_along_axis(eligible, pair, axis=1), counts+1, 0)

    rank, oldrank = ranks(actual), ranks(orig)
    first = _first(actual, step, pair)
    _require((oldrank > 0).all() and np.array_equal(first >= 0, rank == 0), "Inconsistent eligibility")
    forced = np.full((n, 2, _K), -1, dtype=np.int64)
    for i, t in enumerate(step):
        # Independent stable ranking reconstructs all 72 picks before forcing.
        order = np.argsort(-scores[i], axis=1, kind="stable")
        _require(np.array_equal(_complete(order, actual[i, :0]), actual[i]),
                 "Fitted layout disagrees with score order")
        if rank[i].all():
            prefix = actual[i, :t+1].copy()
            for j, site in enumerate(pair[i]):
                prefix[t] = site
                forced[i, j] = _complete(order, prefix)
    return dict(rank=rank, oldrank=oldrank, first=first, pref=pref, forced=forced)


def _validate_table(T, step, orig, pair, actual):
    n = len(step)
    _require(isinstance(T, Mapping) and set(T) == {"rank", "oldrank", "first", "pref", "forced"},
             "Unexpected ranking table")
    rank = _ints(T["rank"], (n, 2), 0, _N)
    old = _ints(T["oldrank"], (n, 2), 1, _N)
    first = _ints(T["first"], (n, 2), -1, 70)
    pref = _ints(T["pref"], (n,), -1, 1)
    forced = _ints(T["forced"], (n, 2, 72), -1, _N-1)
    row = np.arange(n)
    _require(np.array_equal(first, _first(actual, step, pair))
             and np.array_equal(first != -1, rank == 0)
             and np.array_equal(rank == 1, actual[row, step, None] == pair),
             "Inconsistent blocker or trained choice")
    y_ahead = (pref > 0) | ((pref == 0) & (pair[:, 1] < pair[:, 0]))
    before, now = _available(orig, step), _available(actual, step)
    same = (before == now).all(1)
    _require(np.array_equal(old[same], rank[same]),
             "Ranks changed under identical eligibility")
    for r, available in ((old, before), (rank, now)):
        x, y = r.T
        both = (x > 0) & (y > 0)
        _require((r <= available.sum(1)[:, None]).all() and (x[both] != y[both]).all()
                 and np.array_equal(y[both] < x[both], y_ahead[both]),
                 "Ranks disagree with pair priority")
    both = (rank > 0).all(1)
    f = forced[both]
    _require((forced[~both] == -1).all() and (f >= 0).all(), "Wrong forced support")
    _d2(f.reshape(-1, _K))
    _require(not ((f != actual[both, None, :]) & (_SLOTS < step[both, None, None])).any()
             and np.array_equal(f[np.arange(len(f)), :, step[both]], pair[both]),
             "Wrong forced site or prefix")
    i, j = np.nonzero((rank == 1) & both[:, None])
    _require(np.array_equal(forced[i, j], actual[i]), "Forcing actual pick changed its suffix")
    return rank, old, first, pref


def _count(mask):
    return int(np.count_nonzero(mask))


def _pct(x, n):
    return 100*x/n if n else None


def _score(want, pref):
    correct = pref == np.where(want, 1, -1)

    def rates(mask):
        n, c, tie = _count(mask), _count(mask & correct), _count(mask & (pref == 0))
        base = _count(mask & ~want)
        return dict(n=n, strict_correct=c, wrong=n-c-tie, tie=tie, always_x_correct=base,
                    strict_pct=_pct(c, n), half_tie_pct=_pct(c+tie/2, n), always_x_pct=_pct(base, n))

    result = rates(np.ones_like(want))
    x, y = rates(~want), rates(want)
    macro = (x["half_tie_pct"] + y["half_tie_pct"])/2 if x["n"] and y["n"] else None
    result.update(prefer_x=x, prefer_y=y, macro_half_tie_pct=macro,
                  macro_always_x_pct=50. if macro is not None else None,
                  macro_minus_always_x_pp=macro-50 if macro is not None else None,
                  strict_minus_always_x_pp=_pct(_count(correct)-_count(~want), len(want)),
                  half_minus_always_x_pp=_pct(_count(correct)+result["tie"]/2-_count(~want), len(want)),
                  paired=dict(both_correct=_count(correct & ~want), score_only=_count(correct & want),
                              always_x_only=_count(~correct & ~want), neither_correct=_count(~correct & want)))
    return result


def _bands(r):
    return dict(blocked=_count(r == 0), rank_1=_count(r == 1), rank_2=_count(r == 2),
                rank_3_5=_count((r >= 3) & (r <= 5)), rank_6_18=_count((r >= 6) & (r <= 18)),
                rank_gt_18=_count(r > 18))


def _spread(a):
    q1, med, q3 = np.quantile(a, [.25, .5, .75], method="linear").tolist() if len(a) else (None,)*3
    return dict(n=len(a), q1=q1, median=med, q3=q3, iqr=q3-q1 if len(a) else None)


def _ordered(r, want):
    x, y = r.T
    return np.where(want, y, x), np.where(want, x, y)


def _prefix(r, want, pref):
    p, q = _ordered(r, want)
    both = (p > 0) & (q > 0)
    eligible = dict(both=_count(both), preferred_only=_count((p > 0) & (q == 0)),
                    rival_only=_count((p == 0) & (q > 0)), neither=_count((p == 0) & (q == 0)))
    result = dict(x=_bands(r[:, 0]), y=_bands(r[:, 1]), preferred=_bands(p), rival=_bands(q),
                  y_when_higher=_bands(r[pref > 0, 1]),
                  preferred_when_correct=_bands(p[pref == np.where(want, 1, -1)]),
                  eligible=eligible, third_first=_count((p != 1) & (q != 1)))
    p, q = p[both], q[both]
    strict = pref[both] == np.where(want[both], 1, -1)
    tie = pref[both] == 0
    # The rival contributes exactly one to the number ahead if ranked earlier.
    result["both"] = dict(
        n=len(p), strict_correct=_count(strict), tie=_count(tie), pair_first=_count((p == 1) | (q == 1)),
        preferred_first=_count(p == 1), strict_first=_count((p == 1) & strict),
        tie_first=_count((p == 1) & tie), lost_to_rival=_count(q == 1),
        ahead_lost_to_third=_count((p < q) & (p > 1)), behind_lost_to_third=_count((q < p) & (q > 1)),
        strict_ahead_lost_to_third=_count(strict & (p > 1)),
        preferred_ahead=_spread(p-1), preferred_third_ahead=_spread(p-1-(q < p)),
        rival_ahead=_spread(q-1), rival_third_ahead=_spread(q-1-(p < q)),
        ahead_of_both=_spread(np.minimum(p, q)-1))
    return result


def _transitions(old, trained, want):
    def state(r):
        return np.where(r == 1, 0, np.where(r > 1, 1, 2))

    def matrix(a, b):
        return np.bincount(3*a+b, minlength=9).reshape(3, 3).tolist()

    def winner(p, q):
        return np.where(p == 1, 0, np.where(q == 1, 1, 2))

    a, b = _ordered(old, want)
    c, d = _ordered(trained, want)
    return dict(n=len(a), preferred=matrix(state(a), state(c)), rival=matrix(state(b), state(d)),
                x=matrix(state(old[:, 0]), state(trained[:, 0])),
                y=matrix(state(old[:, 1]), state(trained[:, 1])),
                winner=matrix(winner(a, b), winner(c, d)),
                kept=_count((a == 1) & (c == 1)), lost=_count((a == 1) & (c != 1)),
                gained=_count((a != 1) & (c == 1)), neither=_count((a != 1) & (c != 1)))


def _cohort(step, pair, want, actual, rank, old, first, pref):
    n = len(step)
    row = np.arange(n)
    y = np.ones(n, np.int64)
    preferred = want.astype(np.int64)
    membership, blockers = {}, {}

    def blocked(col, keep):
        first_at = first[row, col]
        which = keep & (first_at >= 0)
        i = row[which]
        cause = actual[i, first_at[i]]
        itself = _count(cause == pair[i, col[i]])
        rival = _count(cause == pair[i, 1-col[i]])
        earlier = _count(first_at[i]//_Q < step[i]//_Q)
        return dict(n=_count(keep), blocked=len(i), prior_self=itself, prior_other=len(i)-itself,
                    prior_rival=rival, prior_third=len(i)-itself-rival,
                    earlier_owner=earlier, same_owner=len(i)-earlier)

    for name, col in (("x", 1-y), ("y", y), ("preferred", preferred), ("rival", 1-preferred)):
        present = actual == pair[row, col, None]
        early = _count(present & (_SLOTS < step[:, None]))
        here = _count(present[row, step])
        late = _count(present & (_SLOTS > step[:, None]))
        membership[name] = dict(earlier=early, at_step=here, later=late, anywhere=early+here+late,
                                nowhere=n-early-here-late)
        blockers[name] = blocked(col, np.ones(n, bool))
        _require(early == blockers[name]["prior_self"], "Earlier pick and self-block disagree")
    for k in ("at_step", "anywhere"):
        count = membership["x"][k] + membership["y"][k]
        membership["pair_"+k] = count
        membership["neither_"+k] = n-count
    blockers["y_when_higher"] = blocked(y, pref > 0)
    blockers["preferred_when_correct"] = blocked(preferred, pref == np.where(want, 1, -1))
    both = (rank > 0).all(1)
    transitions = _transitions(old, rank, want)
    transitions["both"] = _transitions(old[both], rank[both], want[both])
    return dict(n=n, score=_score(want, pref), membership=membership, blockers=blockers,
                old=_prefix(old, want, pref), trained=_prefix(rank, want, pref), transitions=transitions)


def summarize(D: Mapping, A: np.ndarray, T: Mapping) -> dict:
    """JSON-safe all and crowd panels. Keep seeds and fits separate.

    score compares the raw owner score direction to the old replay preference,
    including blocked pairs. prefer_x and prefer_y each have their own n.
    paired compares strict correctness with the unconditional always-X rule.
    A tie fails strict correctness but earns half in half_tie_pct. The macro
    mean weights both preference strata equally and is null if either is empty.
    Positive differences in pp favor the fitted scores over always-X.

    membership splits actual occurrences around the old slot. blockers splits
    the earliest trained prefix blocker into self, rival and third (other =
    rival + third), and separately into earlier or same owner. y_when_higher
    and preferred_when_correct condition on strict raw score comparisons.

    old and trained use the original and trained prefixes with final scores.
    x, y, preferred and rival rank bands count every row. y_when_higher and
    preferred_when_correct use the corresponding blockers denominators.
    Among these strict score wins, rank 1 wins the slot and every eligible
    rank above 1 loses to a third site. both requires both sites eligible.
    preferred_first, lost_to_rival, ahead_lost_to_third and behind_lost_to_third
    partition both using stable tie order. Ahead counts are eligible sites
    ranked earlier. Third counts exclude the rival. ahead_of_both counts third
    sites beating both candidates. Spreads use linear quartiles and IQR.

    transitions uses old rows and trained columns. preferred, rival, x and y
    matrices index first, eligible below first, blocked. winner indexes
    preferred, rival, third. kept/lost/gained/neither pair preferred rank-one
    status. transitions.both repeats on rows with both sites still eligible.
    An old-prefix first rank is hypothetical at this slot. No suffix from
    that prefix is assumed. All rates and spreads on empty supports are null.
    """
    step, orig, pair, want, crowd, actual = _inputs(D, A)
    rank, old, first, pref = _validate_table(T, step, orig, pair, actual)
    arrays = (step, pair, want, actual, rank, old, first, pref)
    return dict(all=_cohort(*arrays), crowd=_cohort(*(v[crowd] for v in arrays)))
