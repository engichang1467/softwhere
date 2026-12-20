"""Post hoc trace-line coverage within one synchronized PR55 annotation.

The caller supplies host-aligned integer nanoseconds. The five annotations
#3..#7 cover updates 4..8 after the primer. Call measure separately on each.
An uncovered interval denotes absence of the specified trace lines. It
cannot establish device idleness, utilization, work, or the cause of a gap.
"""

from heapq import merge
from numbers import Integral


def _span(pair):
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        raise ValueError("Expected a pair of integer nanoseconds")
    start, end = pair
    # Fast path for already converted timestamps. Promote NumPy integers
    # before calculating differences to avoid fixed-width overflow.
    if type(start) is not int or type(end) is not int:
        if any(isinstance(t, bool) or not isinstance(t, Integral) for t in pair):
            raise ValueError("Expected integer nanoseconds")
        start, end = int(start), int(end)
    if start >= end:
        raise ValueError("Expected a positive half-open span")
    return start, end


def _merged(ordered):
    result = []
    for start, end in ordered:
        if not result or start > result[-1][1]:
            result.append((start, end))
        elif end > result[-1][1]:
            result[-1] = (result[-1][0], end)
    return result


def _lane(spans, start, end):
    if not isinstance(spans, (list, tuple)):
        raise ValueError("Expected a sequence of spans")
    clipped = []
    total = 0
    for pair in spans:
        x, y = _span(pair)
        if x < end and y > start:
            lo, hi = max(start, x), min(end, y)
            clipped.append((lo, hi))
            total += hi - lo
    clipped.sort()
    return _merged(clipped), len(clipped), total


def _length(spans):
    return sum(y - x for x, y in spans)


def _intersection(a, b):
    i = j = total = 0
    while i < len(a) and j < len(b):
        x, y = a[i]
        u, v = b[j]
        total += max(0, min(y, v) - max(x, u))
        if y <= v:
            i += 1
        if v <= y:
            j += 1
    return total


def measure(window, ops, modules, sparse) -> dict[str, int]:
    """Measure clipped, half-open intervals for the three device lanes.

    ops is XLA Ops, modules is XLA Modules and sparse is Sparse Core Modules.
    Each duration is a union in ns except sum_ops, which preserves duplicate
    and overlapping clipped spans. op_spans counts raw positive overlaps.
    ops_in_modules uses the union of both module lanes. Gaps are maximal
    positive runs outside ops, including edges. inner sums interior gaps.
    Empty ops count as a single leading gap. No event times are returned.
    """
    start, end = _span(window)
    duration = end - start
    o, op_spans, sum_ops = _lane(ops, start, end)
    m, _, _ = _lane(modules, start, end)
    s, _, _ = _lane(sparse, start, end)
    union = _merged(merge(m, s))
    op_ns, main_ns, sparse_ns, module_ns = map(_length, (o, m, s, union))
    shared = _intersection(o, union)
    ops_only, modules_no_ops = op_ns - shared, module_ns - shared
    neither = duration - op_ns - modules_no_ops

    head = o[0][0] - start if o else duration
    tail = end - o[-1][1] if o else 0
    inner = 0
    longest = max(head, tail)
    gaps = int(head > 0) + int(tail > 0)
    for i in range(1, len(o)):
        gap = o[i][0] - o[i-1][1]
        inner += gap
        longest = max(longest, gap)
        gaps += 1

    if not (0 <= shared <= min(op_ns, module_ns) and 0 <= neither <= duration
            and max(main_ns, sparse_ns) <= module_ns <= min(main_ns + sparse_ns, duration)
            and shared + ops_only + modules_no_ops + neither == duration
            and head + inner + tail == modules_no_ops + neither
            and op_ns <= sum_ops <= op_spans * duration
            and gaps <= op_spans + 1 and (gaps == 0) == (op_ns == duration)
            and longest <= duration - op_ns <= gaps * longest):
        raise ArithmeticError("Inconsistent trace coverage partition")
    return dict(duration=duration, ops=op_ns, modules=main_ns, sparse=sparse_ns,
                modules_union=module_ns, ops_in_modules=shared, modules_no_ops=modules_no_ops,
                ops_only=ops_only, neither=neither, op_gaps=gaps, longest_gap=longest,
                head=head, tail=tail, inner=inner, op_spans=op_spans, sum_ops=sum_ops)
