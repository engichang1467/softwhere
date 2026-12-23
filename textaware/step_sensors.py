"""Summarize synchronized four-slot tpu-top snapshots for a single training stage.

observe41 logs a single host wall time after capturing the pane. Each array is
in display slot order 0..3. There are no individual device timestamps or
guarantees that successive panes reflect distinct hardware refreshes.
"""

import json
from decimal import Decimal
from pathlib import Path
from statistics import median


_FIELDS = ("hbm_pct", "tensorcore_pct", "duty_pct")
_POLL = Decimal("0.51")  # sleep in tpu/observe41.py, excluding capture overhead
_MIN_FRACTION = Decimal("0.8")


def _number(value, upper, what):
    if type(value) not in (int, float, Decimal):
        raise ValueError(f"Expected numeric {what}")
    number = Decimal(str(value))
    if not number.is_finite() or not 0 <= number <= upper:
        raise ValueError(f"Invalid {what}")
    return number


def _epoch(value):
    # Bound Unix seconds to calendar years 1970..9999, catching current ms/ns.
    number = _number(value, 253402300800, "epoch seconds")
    if number == 253402300800:
        raise ValueError("Invalid epoch seconds")
    return number


def _unique(items):
    row = dict(items)
    if len(row) != len(items):
        raise ValueError("Duplicate sensor field")
    return row


def _nonfinite(_):
    raise ValueError("Nonfinite sensor number")


def _snapshot(row):
    """Keep the position of missing slots distinct from a measured zero."""
    if row.keys() - {"unix", *_FIELDS}:
        raise ValueError("Unexpected sensor field")
    values = {}
    for key in _FIELDS:
        vector = row.get(key)
        if vector is None:
            vector = [None]*4
        if not isinstance(vector, list) or len(vector) != 4:
            raise ValueError("Expected four ordered chip slots per metric")
        values[key] = [None if v is None else _number(v, 100, "sensor percentage") for v in vector]
    return values


def _stats(values):
    if not values:
        return None
    return dict(min=float(min(values)), median=float(median(values)), max=float(max(values)))


def _metric(rows):
    # Compute max minus min inside each snapshot before summarizing over time.
    return dict(chips=[_stats([r[i] for r in rows]) for i in range(4)],
                pooled=_stats([v for r in rows for v in r]),
                imbalance_pp=_stats([max(r) - min(r) for r in rows]))


def summarize_sensors(path, start_epoch_s, end_epoch_s):
    """Summarize the half-open [start, end) stage, without disclosing epochs.

    raw_count counts in-window records. Only complete snapshots of all three
    metrics on all four slots enter the paired metrics and coverage summaries.
    Missing/null readings exclude the pane from these comparisons. Invalid
    formats, percentages or duplicate in-window timestamps raise ValueError.
    Empty statistics are None.

    Diagnostics only: flag <5 snapshots or <80% of nominal polls, and flag
    <80% first-to-last span or any uncovered gap >3 poll periods, including
    both window edges. Span fraction does not measure continuous coverage.
    Medians weight samples equally. HBM headroom is 100 minus the largest
    displayed occupancy across all hbm_reading_count valid slot readings,
    including on incomplete panes. Polling can miss excursions.
    """
    start, end = map(_epoch, (start_epoch_s, end_epoch_s))
    if end <= start:
        raise ValueError("Expected a positive sensor window")
    duration = end - start
    observations = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            # Keep fractional epoch digits when ordering and comparing edges.
            row = json.loads(line, parse_float=Decimal, parse_constant=_nonfinite,
                             object_pairs_hook=_unique)
            if not isinstance(row, dict) or "unix" not in row:
                raise ValueError("Missing sensor epoch")
            stamp = _epoch(row["unix"])
            if start <= stamp < end:
                if stamp in observations:
                    raise ValueError("Duplicate sensor timestamp")
                observations[stamp] = _snapshot(row)

    times = sorted(t for t, sample in observations.items()
                   if all(None not in vector for vector in sample.values()))
    count = len(times)
    gaps = [b - a for a, b in zip(times, times[1:])]
    span = times[-1] - times[0] if times else None
    largest = max([times[0] - start, end - times[-1], *gaps]) if times else None
    metrics = {key: _metric([observations[t][key] for t in times]) for key in _FIELDS}
    # An unavailable duty or TensorCore reading must not hide a high HBM observation.
    hbm = [v for sample in observations.values() for v in sample["hbm_pct"] if v is not None]
    return dict(
        raw_count=len(observations), sample_count=count, incomplete_count=len(observations) - count,
        window_s=float(duration), span_s=float(span) if times else None,
        span_fraction=float(span / duration) if times else None,
        interval_s=_stats(gaps), max_gap_s=float(largest) if times else None,
        flags=dict(insufficient_sampling=count < 5 or count * _POLL < _MIN_FRACTION * duration,
                   insufficient_coverage=not times or span < _MIN_FRACTION * duration or largest > 3 * _POLL,
                   incomplete_samples=count < len(observations)),
        metrics=metrics, hbm_reading_count=len(hbm),
        worst_observed_hbm_headroom_pct=float(100 - max(hbm)) if hbm else None,
    )
