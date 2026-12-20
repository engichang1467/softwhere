"""Descriptive expression of frozen PR53 decisions in one fitted PR55 arm and seed.

Only the supplied FP64-confirmed reversals enter the counts. The usual CE tie
band (absolute gain <= 1e-6) is inside the robust exclusion (<= 1e-4). Replay
gain is original CE minus replay CE, so positive favors the forced neighbor.
We check the stored sign and margin conditions. The caller authenticates FP64
confirmation, row alignment and the >=6-component crowded flag.

Compare raw FP32 scores on the *original* owner map, even if either site is
blocked. Exact score equality is a tie, including signed zeros. Ties never
count as strict agreement. Actual greedy picks break ties by lower flat ID.
Eligibility is evaluated immediately before the old step on the *fitted*
ordered layout. An earlier selection of either site blocks both.

Counts describe a frozen calibration panel. They do not identify live training
examples, mediation, or downstream quality effects. Keep arms and seeds separate.
"""

from collections.abc import Mapping

import numpy as np


_SIDE, _K, _QUOTA = 37, 72, 18
_N = _SIDE ** 2
_SLOT = np.arange(_K)
_BOARD = np.pad(np.arange(_N).reshape(_SIDE, _SIDE), 1, constant_values=_N)
_NEAR = np.lib.stride_tricks.sliding_window_view(_BOARD, (3, 3)).reshape(_N, 9)


def _array(a, shape, dtype):
    if (not isinstance(a, np.ndarray) or np.ma.isMaskedArray(a) or a.shape != shape
            or a.dtype != dtype):
        raise ValueError("Unexpected array shape or dtype")
    return np.asarray(a)


def _indices(a, shape, upper):
    if (not isinstance(a, np.ndarray) or np.ma.isMaskedArray(a) or a.shape != shape
            or a.dtype.kind not in "iu" or (a < 0).any() or (a >= upper).any()):
        raise ValueError("Invalid site or step indices")
    return np.asarray(a, dtype=np.intp)


def _check_d2(layouts):
    flat = layouts.reshape(-1, _K)
    rows = np.arange(len(flat))
    blocked = np.zeros((len(flat), _N + 1), dtype=bool)
    for pick in flat.T:
        if blocked[rows, pick].any():
            raise ValueError("Layout violates shared D2 exclusion")
        blocked[rows[:, None], _NEAR[pick]] = True


def _panel(P, n):
    if not isinstance(P, Mapping):
        raise ValueError("Expected a fixed probe panel")
    ok = _array(P.get("ok"), (n,), np.bool_)
    robust = _array(P.get("robust"), (n,), np.bool_)
    gain = _array(P.get("gain"), (n, 2), np.float64)
    step = _indices(P.get("step"), (n,), _K)
    layouts = _indices(P.get("sites"), (n, 3, _K), _N)
    if (not np.isfinite(gain).all() or (robust & ~ok).any() or (gain[~ok] != 0).any()
            or (layouts[~ok] != layouts[~ok, :1]).any()):
        raise ValueError("Invalid skipped probe or nonfinite gain")
    original, exchange, replay = layouts.transpose(1, 0, 2)
    if (not np.array_equal(original != exchange, ok[:, None] & (_SLOT == step[:, None]))
            or ((exchange != replay) & (_SLOT <= step[:, None])).any()):
        raise ValueError("Exchange or replay differs outside the permitted slots")
    row = np.arange(n)
    x, y = original[row, step], exchange[row, step]
    distance = np.maximum(abs(x // _SIDE - y // _SIDE), abs(x % _SIDE - y % _SIDE))
    if (distance[ok] != 1).any():
        raise ValueError("Forced site is not an adjacent alternative")
    _check_d2(layouts)
    a, b = gain[robust].T
    if ((np.abs(gain[robust]) <= 1e-4).any() or ((a > 0) == (b > 0)).any()
            or (np.sort(exchange[robust]) == np.sort(replay[robust])).all(axis=1).any()):
        raise ValueError("Invalid confirmed reversal margins, directions or site sets")
    return original[robust], step[robust], x[robust], y[robust], b > 0, robust


def _eligibility(scores, actual, step, x, y):
    """Check every fitted pick on counted rows and snapshot the pre-pick D2 state."""
    rows = np.arange(len(step))
    blocked = np.zeros((len(step), _N + 1), dtype=bool)
    can_x, can_y = np.zeros((2, len(step)), dtype=bool)
    for j, pick in enumerate(actual.T):
        here = step == j
        can_x[here] = ~blocked[rows[here], x[here]]
        can_y[here] = ~blocked[rows[here], y[here]]
        available = np.where(blocked[:, :_N], -np.inf, scores[:, j // _QUOTA])
        if not np.array_equal(available.argmax(axis=1), pick):
            raise ValueError("Fitted picks disagree with owner ranking or tie order")
        blocked[rows[:, None], _NEAR[pick]] = True
    return can_x, can_y


def evaluate(P, scores, sites, crowded) -> dict:
    """Return integer counts for robust and its nested robust_crowded subset.

    Supply full aligned arrays for one seed and one arm. No input is modified.
    preference, score, anywhere, same_map, at_step, prefix and reachable use
    the whole named cohort. Each membership table's match/mismatch counts
    require one of the sites to be picked. both must be zero by D2. Same map
    includes all 18 slots of the original owner. prefix.set includes ordered
    matches and the empty prefix. set_only counts changed order alone.

    All decision fields condition on reachable.both. score_* counts include
    third-site winners. pair = original + alternative = match + mismatch.
    match includes lower-ID tie wins, partitioned into strict_match and
    tie_match. Thus score.match -> decision.score_match -> decision.strict_match
    traces strict agreement through accessibility and actual choice.
    """
    if not isinstance(crowded, np.ndarray) or crowded.ndim != 1:
        raise ValueError("Expected a crowded indicator vector")
    n = len(crowded)
    crowded = _array(crowded, (n,), np.bool_)
    scores = _array(scores, (n, 4, _N), np.float32)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite selector scores")
    sites = _indices(sites, (n, _K), _N)
    _check_d2(sites)
    original, step, x, y, prefer_y, robust = _panel(P, n)
    actual, maps = sites[robust], scores[robust]
    can_x, can_y = _eligibility(maps, actual, step, x, y)
    both = can_x & can_y
    rows, owner = np.arange(len(step)), step // _QUOTA
    sx, sy = maps[rows, owner, x], maps[rows, owner, y]
    tie = sx == sy
    agree = np.where(prefer_y, sy > sx, sx > sy)
    disagree = ~tie & ~agree
    before = _SLOT < step[:, None]
    ordered = ((actual == original) | ~before).all(axis=1)
    same_set = (np.sort(np.where(before, actual, -1))
                == np.sort(np.where(before, original, -1))).all(axis=1)
    in_map = _SLOT // _QUOTA == owner[:, None]
    has_x, has_y = actual == x[:, None], actual == y[:, None]
    pick = actual[rows, step]
    pick_x, pick_y = pick == x, pick == y
    pair = pick_x | pick_y
    hit = np.where(prefer_y, pick_y, pick_x)
    miss = pair & ~hit

    def cohort(mask):
        def count(flag):
            return int(np.count_nonzero(mask & flag))

        def membership(a, b):
            return dict(original=count(a), alternative=count(b), neither=count(~(a | b)),
                        both=count(a & b), match=count(np.where(prefer_y, b, a)),
                        mismatch=count(np.where(prefer_y, a, b)))

        def eligible(flag):
            return count(both & flag)

        return dict(
            n=int(mask.sum()),
            preference=dict(original=count(~prefer_y), alternative=count(prefer_y)),
            score=dict(original=count(sx > sy), alternative=count(sy > sx),
                       match=count(agree), mismatch=count(disagree), tie=count(tie)),
            anywhere=membership(has_x.any(axis=1), has_y.any(axis=1)),
            same_map=membership((has_x & in_map).any(axis=1), (has_y & in_map).any(axis=1)),
            at_step=membership(pick_x, pick_y),
            prefix=dict(ordered=count(ordered), set=count(same_set),
                        set_only=count(same_set & ~ordered), changed_set=count(~same_set)),
            reachable=dict(both=count(both), original_only=count(can_x & ~can_y),
                           alternative_only=count(can_y & ~can_x), neither=count(~(can_x | can_y))),
            decision=dict(score_match=eligible(agree), score_mismatch=eligible(disagree),
                          score_tie=eligible(tie), pair=eligible(pair), other=eligible(~pair),
                          original=eligible(pick_x), alternative=eligible(pick_y),
                          match=eligible(hit), mismatch=eligible(miss),
                          strict_match=eligible(hit & agree), strict_mismatch=eligible(miss & disagree),
                          tie_match=eligible(hit & tie), tie_mismatch=eligible(miss & tie)),
        )

    return dict(robust=cohort(np.ones(len(step), dtype=bool)),
                robust_crowded=cohort(crowded[robust]))
