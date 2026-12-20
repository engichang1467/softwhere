"""Independent PR55 trace-lane coverage certificate for one synchronized window.

The caller checks the five ordered annotations (#3..#7, input indices 4..8),
converts them and the trace lines to a common integer ns clock, and calls
verify once per annotation. The primer at input 0 is outside the capture.
Live profiles omit the survival audit (dense_credit_fit.profile).

We count covered wall-clock intervals, not operations, FLOPs or utilization.
Module spans can enclose the operation lane and each other. Even an interval
with no recorded lane coverage need not represent device idle time.
"""

import numpy as np


def _span(pair):
    if (not isinstance(pair, (list, tuple)) or len(pair) != 2
            or any(isinstance(t, (bool, np.bool_)) or not isinstance(t, (int, np.integer))
                   for t in pair)):
        raise ValueError("Expected two integer nanosecond endpoints")
    start, end = map(int, pair)
    if start >= end:
        raise ValueError("Expected positive span duration")
    return start, end


def _certificate(window, lanes):
    lo, hi = _span(window)
    duration = hi - lo
    points = [0, duration]
    offsets = [len(points)]
    raw = 0
    for lane, spans in enumerate(lanes):
        if not isinstance(spans, (list, tuple)):
            raise ValueError("Expected a list of spans per lane")
        for span in spans:
            a, b = _span(span)
            left, right = max(a, lo), min(b, hi)
            if left < right:
                points.extend((left - lo, right - lo))
                if lane == 0:
                    raw += right - left
        offsets.append(len(points))

    # Coordinate compression is independent of clock origin and resolution.
    # A single shared axis splits all lanes into disjoint elementary intervals.
    # Use Python integer arithmetic for unusually wide synthetic windows.
    dtype = np.int64 if duration <= np.iinfo(np.int64).max else object
    axis, index = np.unique(np.asarray(points, dtype=dtype), return_inverse=True)
    depth = np.zeros((3, len(axis)), dtype=np.int64)
    for lane, changes in enumerate(depth):
        start, stop = offsets[lane:lane + 2]
        np.add.at(changes, index[start:stop:2], 1)
        np.add.at(changes, index[start + 1:stop:2], -1)
    # Net all changes at the same endpoint before classifying [t_i, t_{i+1}).
    np.cumsum(depth, axis=1, out=depth)
    if depth[:, -1].any() or (depth < 0).any():
        raise ArithmeticError("Unbalanced endpoint accounting")
    op, module, sparse = depth[:, :-1] > 0
    enclosing = module | sparse
    widths = np.diff(axis)

    def length(mask):
        return int(widths[mask].sum())

    # Find runs of uncovered elementary intervals, not gaps between raw
    # events. Module-only boundaries inside a gap cannot split it.
    edges = np.flatnonzero(np.diff(np.pad(~op, 1, constant_values=False)))
    left, right = axis[edges[::2]], axis[edges[1::2]]
    gaps = right - left
    head = int(gaps[0]) if len(gaps) and left[0] == 0 else 0
    tail = int(gaps[-1]) if len(gaps) and left[-1] > 0 and right[-1] == duration else 0
    inner = int(gaps[(left > 0) & (right < duration)].sum())
    return dict(
        duration=duration, ops=length(op), modules=length(module), sparse=length(sparse),
        modules_union=length(enclosing), ops_in_modules=length(op & enclosing),
        modules_no_ops=length(enclosing & ~op), ops_only=length(op & ~enclosing),
        neither=length(~(op | enclosing)), op_gaps=len(gaps),
        longest_gap=int(gaps.max(initial=0)), head=head, tail=tail, inner=inner,
        op_spans=(offsets[1] - offsets[0]) // 2, sum_ops=raw,
    )


def verify(window, ops, modules, sparse, result) -> None:
    """Verify all 16 aggregate integers. Return None or raise ValueError.

    Spans are half-open pairs of integer ns, possibly unsorted, overlapping,
    duplicated or outside the window. Only positive clipped spans count.
    op_spans and sum_ops retain raw multiplicity. All coverage fields use
    unions. inner sums every interior operation gap. A completely uncovered
    operation lane has one gap, all head, with zero tail and inner.

    Inputs are read only. Errors identify fixed fields without echoing
    supplied values, event metadata or clock origins.
    """
    expected = _certificate(window, (ops, modules, sparse))
    if type(result) is not dict or result.keys() != expected.keys():
        raise ValueError("Unexpected trace coverage schema")
    for key, value in expected.items():
        if type(result[key]) is not int or result[key] != value:
            raise ValueError("Trace coverage mismatch in " + key)
