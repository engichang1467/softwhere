"""Post hoc decision value on PR55's paired, frozen FIT labels, one seed at a time.

Input is the global update-major concatenation of dense_credit_labels.pack.
The caller authenticates the seed and row order before dropping IDs. Each
delta is original CE minus branch CE, in nats per valid pixel of that image.
Only differences survive the cache. Images receive equal weight here, unlike
the optimizer's pixel-mean task loss and per-update auxiliary normalization.

For outcome b, delta d and binary choice a (1 = alternative), gain = a*d
and regret = max(d,0) - a*d. The reference chooses the better observed CE on
that same pair, with hindsight. Thus following b's own label has zero regret
on accepted pairs by construction. This is neither a prediction test nor a
bound on learning, live decisions, mIoU or out-of-sample performance.
"""

from collections.abc import Mapping
from math import fsum

import numpy as np


_UPDATES, _BATCH = 568, 32
_FIT = _UPDATES * _BATCH
_ACCEPTED, _NO_NEIGHBOR, _CONFLICT, _VOID, _TIE, _FALLBACK = range(6)
_TYPES = dict(owner=np.int8, original=np.int16, alternative=np.int16,
              exchange=np.int8, replay=np.int8, step=np.int8, slots=np.int8,
              changed=np.int8, status=np.int8, robust=np.bool_,
              delta_ex=np.float32, delta_rp=np.float32)


def _validate(d):
    """Mirror the paired cache's FP32 decisions without importing the training stack."""
    if not isinstance(d, Mapping) or set(d) != set(_TYPES):
        raise ValueError("Expected exactly the twelve frozen label columns")
    for name, dtype in _TYPES.items():
        v = d[name]
        if type(v) is not np.ndarray or v.shape != (_FIT,) or v.dtype != dtype:
            raise ValueError(f"Invalid shape or dtype for {name}")
    status, step, owner = d["status"], d["step"], d["owner"]
    slots, changed = d["slots"], d["changed"]
    x, y = d["original"], d["alternative"]
    dx, dr = d["delta_ex"], d["delta_rp"]
    if (np.any((status < 0) | (status > _FALLBACK)) or np.any((step < 0) | (step >= 72))
            or np.any(owner != step // 18) or np.any((x < 0) | (x >= 1369) | (y < 0) | (y >= 1369))
            or not np.isfinite(dx).all() or not np.isfinite(dr).all()):
        raise ValueError("Invalid status, owner, decision or CE")
    accepted = status == _ACCEPTED
    scored = accepted | (status == _TIE)
    legal = scored | (status == _VOID)
    distance = np.maximum(abs(x // 37 - y // 37), abs(x % 37 - y % 37))
    if (np.any(distance != legal) or np.any((~legal) & (slots != 0))
            or np.any((~scored) & ((dx != 0) | (dr != 0)))
            or np.any((changed < 0) | (changed > slots) | (slots >= 72 - step))
            or np.any((slots == 1) & (changed == 0)) or np.any((slots == 0) & (dx != dr))):
        raise ValueError("Inconsistent frozen geometry or loss placeholders")
    margin = np.minimum(abs(dx), abs(dr))
    ex, rp = d["exchange"], d["replay"]
    if (np.any(accepted != (scored & (margin > np.float32(1e-6))))
            or np.any(ex != np.where(accepted, np.sign(dx), 0))
            or np.any(rp != np.where(accepted, np.sign(dr), 0))):
        raise ValueError("Inconsistent joint deadband or preference signs")
    robust = (ex * rp == -1) & (changed > 0) & (margin > np.float32(1e-4))
    if not np.array_equal(robust, d["robust"]):
        raise ValueError("Inconsistent robust reversal")


def _ratio(value, scale):
    return value / scale if scale else None


def _outcome(delta, take, attempts):
    """Accumulate paired differences directly, including very unbalanced margins."""
    d = delta.astype(np.float64)
    n = len(d)
    scale, best = fsum(np.abs(d)), fsum(d[d > 0])
    rules = {}
    for name, use in take.items():
        gain = fsum(d[use])
        # Direct summation avoids losing a small regret next to a large common gain.
        regret = fsum(np.abs(d[use != (d > 0)]))
        rules[name] = dict(gain=_ratio(gain, n), regret=_ratio(regret, n),
                           gain_per_attempt=gain / attempts, regret_per_attempt=regret / attempts,
                           regret_pct_abs=_ratio(100 * regret, scale),
                           regret_pct_best=_ratio(100 * regret, best))
    contrast = fsum(d * (take["replay"].astype(np.int8) - take["exchange"]))
    return dict(mean_abs_delta=_ratio(scale, n), best_gain=_ratio(best, n), rules=rules,
                replay_minus_exchange=_ratio(contrast, n),
                replay_minus_exchange_per_attempt=contrast / attempts,
                replay_minus_exchange_per_fit=contrast / _FIT)


def _cohort(d, mask, attempts):
    n = int(mask.sum())
    take = dict(never=np.zeros(n, bool), always=np.ones(n, bool),
                exchange=d["exchange"][mask] > 0, replay=d["replay"][mask] > 0)
    return dict(n=n, alternatives={k: int(v.sum()) for k, v in take.items()},
                exchange=_outcome(d["delta_ex"][mask], take, attempts),
                replay=_outcome(d["delta_rp"][mask], take, attempts))


def _breakdown(d, selected, attempts, *, owner=False):
    status = d["status"]
    accepted = selected & (status == _ACCEPTED)
    scored = accepted | (selected & (status == _TIE))
    ex, rp = d["exchange"], d["replay"]
    rev = selected & (ex * rp == -1)
    robust = selected & d["robust"]
    masks = dict(accepted=accepted, agreement=accepted & ~rev, reversed=rev, robust=robust)
    if not owner:
        masks.update(scored=scored, other_reversed=rev & ~robust,
                     exchange_only=rev & (ex > 0), replay_only=rev & (rp > 0))
    cohorts = {k: _cohort(d, mask, attempts) for k, mask in masks.items()}
    n, missing, conflict, void, ties, fallback = np.bincount(status[selected], minlength=6).tolist()
    total = int(selected.sum())
    counts = dict(attempts=total, accepted=n, excluded=total - n, legal=n + ties + void,
                  scored=n + ties, no_neighbor=missing, conflict=conflict, void=void, tie=ties,
                  fallback=fallback, changed=int((selected & (d["changed"] > 0)).sum()),
                  changed_order=int((selected & (d["slots"] > 0)).sum()),
                  agreement=cohorts["agreement"]["n"], reversed=int(rev.sum()), robust=int(robust.sum()),
                  exchange_only=int((rev & (ex > 0)).sum()), replay_only=int((rev & (rp > 0)).sum()))
    return dict(counts=counts, cohorts=cohorts)


def _scope(d, stride):
    selected = (np.arange(_FIT) // _BATCH) % stride == 0
    attempts = int(selected.sum())
    result = _breakdown(d, selected, attempts)
    result["updates"] = attempts // _BATCH
    result["by_owner"] = {str(i): _breakdown(d, selected & (d["owner"] == i), attempts, owner=True)
                          for i in range(4)}
    return result


def analyze(data: Mapping[str, np.ndarray]) -> dict:
    """Return JSON-safe full and primary (updates 0, 8, ..., 560) summaries.

    Supply only the twelve 1-D NumPy columns from pack, with original dtypes.
    Flatten in [568 updates, 4 ranks, 8 rows] order, never rank-major. The
    primary 2,272 attempts are a subset of the full 18,176, not a second fit.

    Each scope has counts, cohorts and by_owner ("0" to "3", frozen map).
    Accepted = agreement + reversed. Robust is the changed-set, both-margins
    >1e-4 FP32 subset of reversed. Other_reversed is its complement within
    reversals. Exchange_only and replay_only name the branch favoring the
    alternative. Scored adds valid ties as a sensitivity: both label rules
    abstain there, even if only one branch tied. Void and illegal attempts
    have no observed decision value and never enter conditional means.

    In each cohort the outcome keys exchange/replay specify which alternative
    CE is charged. Rules never/always keep/replace on that cohort; exchange
    and replay act iff the corresponding sign is positive. Gain and regret
    are cohort means. Replay_minus_exchange is the paired difference in gain
    between the two sign rules on ONE fixed outcome. Positive favors replay.
    The suffix _per_attempt divides a cohort sum by ALL attempts of the
    enclosing scope (also within by_owner, so contributions add). _per_fit
    uses all 18,176 rows. Off-cohort actions contribute zero to these sums.

    Regret_pct_abs uses total absolute margins. Regret_pct_best uses total
    positive margins (attainable improvement over never on these pairs)
    and can exceed 100 if a rule harms CE. Empty means and zero-denominator
    ratios are None. No precision beyond the recorded FP32 deltas is implied.
    """
    _validate(data)
    return {"full": _scope(data, 1), "primary": _scope(data, 8)}
