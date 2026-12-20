"""Exploratory order checks. No call is dropped from the registered decision."""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
from check import METHODS, ORDER, ordinary

D = Path(__file__).resolve().parent


def summary(ns, orders):
    block = np.median(ns, axis=1, keepdims=True)
    log_residual = np.log(ns / block)
    first = orders[:, 1:, 0]
    repeats = first == orders[:, :-1, -1]
    assert repeats[:, ::2].all() and not repeats[:, 1::2].any()
    x = np.take_along_axis(log_residual[:, 1:], first[:, :, None], axis=2)[:, :, 0]
    boundary = {}
    for m, method in enumerate([*METHODS, "all"]):
        group = first == m if m != 4 else np.ones_like(repeats, dtype=bool)
        pairs = []
        for i in range(32):
            left, right = x[i, group[i] & repeats[i]], x[i, group[i] & ~repeats[i]]
            if len(left) and len(right):
                pairs.append(np.median(left)-np.median(right))
        # Resample eligible blocks only. No pooled cross-session inference.
        a = np.array(pairs)
        draws = np.random.default_rng(42).integers(len(a), size=(20000, len(a)))
        lo, hi = np.quantile(np.median(a[draws], axis=1), [.025, .975])
        boundary[method] = dict(paired_blocks=len(a), repeated=int((group & repeats).sum()),
                                switched=int((group & ~repeats).sum()),
                                pct=(100*np.expm1([np.median(a), lo, hi])).tolist())
    drop = {}
    for i, name in enumerate(METHODS):
        a, b = ns[:, 1:, i], ns[:, 1:, 1]
        drop[name] = dict(pooled_ratio=float(np.median(a)/np.median(b)),
                          wins=int(np.sum(np.median(a, 1) < np.median(b, 1))))
    return dict(boundary=boundary, excluding_first=drop,
                offset_pct=(100*np.expm1(np.median(log_residual, axis=0))).tolist(),
                by_rank_pct=[(100*np.expm1(np.median(log_residual[j::4], axis=0))).tolist()
                             for j in range(4)])


if __name__ == "__main__":
    results = {name: summary(*ordinary(name)) for name in ORDER}
    dst = D / "order.json"
    text = json.dumps(results, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    if dst.exists():
        assert dst.read_text() == text
    else:
        dst.write_text(text)
    for label, row in results.items():
        print(label, row["boundary"]["all"], row["excluding_first"]["cached_plan"])
