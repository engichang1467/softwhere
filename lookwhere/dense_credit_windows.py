"""Align PR54 tpu-top snapshots to unprofiled rank-zero step clocks.

The monitor polls display slots on the host. Values can lag a step boundary,
so these summaries are descriptive and cannot identify rank-specific work.
No data from XProf, evaluation, or gaps between measured steps are pooled.
"""

from bisect import bisect_right
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median


COUNTERS = ("duty_pct", "tensorcore_pct", "hbm_pct")
SKIP = 8
GAP_SECONDS = 5


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _unix(value):
    # Positive Unix seconds in the datetime range. Reject ms/ns clocks.
    _require(_number(value) and 0 < value < 253402300800, "Invalid Unix seconds")
    return value


def _history(root):
    path = root / "history.json"
    _require(path.is_file() and not path.is_symlink(), "Missing history")
    raw = path.read_bytes()
    data = json.loads(raw)
    _require(isinstance(data, dict) and data and set(data) <= {"targets", "train"}, "Invalid stages")
    _require(all(isinstance(rows, list) and SKIP < len(rows) <= 568 for rows in data.values())
             and len({len(rows) for rows in data.values()}) == 1, "Incomplete step series")
    # Allow a standalone pair of logs. Bind the history when a completion
    # receipt is present. The monitor is a separate, unauthenticated stream.
    done = root / "complete.json"
    _require(not done.is_symlink(), "Invalid completion")
    metrics = None
    if done.is_file():
        receipt = json.loads(done.read_bytes())
        _require(receipt.get("history_sha256") == sha256(raw).hexdigest(), "Changed history")
        cfg = receipt["config"]
        metrics = receipt.get("metrics")
        role = cfg.get("role")
        stages = {"targets", "train"} if role == "smoke" else {role}
        n = 10 if role == "smoke" else 568
        _require(set(data) == stages and type(cfg.get("steps")) is int and cfg["steps"] == n
                 and all(len(rows) == n for rows in data.values()), "Unexpected completed stages or steps")

    spans = {}
    last = 0
    # History JSON uses sorted keys. Smoke always generated targets first.
    for stage in ("targets", "train"):
        if stage not in data:
            continue
        spans[stage] = []
        for i, row in enumerate(data[stage]):
            _require(isinstance(row, dict) and type(row.get("index")) is int and row["index"] == i,
                     "Missing or reordered step")
            end = _unix(row.get("unix"))
            duration = row.get("seconds")
            _require(_number(duration) and 0 < duration < end, "Invalid step duration")
            start = end - duration
            _require(last <= start < end, "Overlapping or nonmonotonic step clocks")
            spans[stage].append((start, end, duration))
            last = end
        if metrics is not None:
            # perf_counter covers the whole stage including barriers. Its
            # span bounds the Unix reconstruction up to timestamp rounding.
            key = "prep/wall_s" if stage == "targets" else "train/wall_s"
            wall = metrics.get(key)
            elapsed = last - spans[stage][0][0]
            _require(_number(wall) and 0 < wall and elapsed <= wall + 1e-6,
                     "Step interval exceeds recorded stage wall time")
    return spans


def _monitor(path):
    _require(path.is_file() and not path.is_symlink(), "Missing monitor")
    times, samples = [], []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            _require(isinstance(row, dict), "Invalid monitor row")
            t = _unix(row.get("unix"))
            _require(not times or t > times[-1], "Nonmonotonic monitor clock")
            for key in COUNTERS:
                values = row.get(key)
                _require(isinstance(values, list) and len(values) == 4
                         and all(_number(v) and 0 <= v <= 100 for v in values),
                         "Expected four bounded monitor values")
            times.append(t)
            samples.append({key: row[key] for key in COUNTERS})
    return times, samples


def _counter(samples, key):
    """Per-slot time medians and their range. Pooling all readings weights polls equally."""
    if not samples:
        return dict(slots=[None]*4, median=None, spread_pp=None, pooled_median=None)
    slots = [median(row[key][i] for row in samples) for i in range(4)]
    return dict(slots=slots, median=median(slots), spread_pp=max(slots) - min(slots),
                pooled_median=median(v for row in samples for v in row[key]))


def _phase(spans, times, samples):
    # (start, end] puts a shared boundary in the just-completed step.
    start, end = spans[0][0], spans[-1][1]
    lo, hi = bisect_right(times, start), bisect_right(times, end)
    selected, observed = [], 0
    for a, b, _ in spans:
        left, right = bisect_right(times, a), bisect_right(times, b)
        selected.extend(samples[left:right])
        observed += int(right > left)
    # Count monitor outages on the entire elapsed window, including either
    # unsampled edge. A poll between steps proves liveness only.
    between = [b[0] - a[1] for a, b in zip(spans, spans[1:])]
    edges = [start, *times[lo:hi], end]
    gaps = [b - a for a, b in zip(edges, edges[1:])]
    return dict(steps=len(spans), elapsed_s=end - start,
                step_s=math.fsum(duration for _, _, duration in spans),
                between_step_s=math.fsum(between), max_between_step_s=max(between, default=0.),
                samples=len(selected), steps_with_samples=observed,
                between_step_samples=hi - lo - len(selected),
                max_gap_s=max(gaps), gaps_over_5s=sum(g > GAP_SECONDS for g in gaps),
                **{key: _counter(selected, key) for key in COUNTERS})


def windows(root: Path):
    """Return public full and warm summaries for each completed measured stage.

    Elapsed seconds run from the reconstructed first start to the last synchronized
    end, including intervening logging and checkpoint time. step_s sums measured
    durations only. between_step_s sums intervening pauses. Monitor gap counts
    include unsampled edges. Warm removes steps 0..7 even for ten-step smoke runs.
    Only complete four-slot samples in step intervals contribute to statistics.
    Missing coverage is explicit. No imputation or time weighting is performed.
    """
    root = Path(root)
    stages = _history(root)
    times, samples = _monitor(root / "monitor.jsonl")
    return {stage: {"full": _phase(spans, times, samples),
                    "warm": _phase(spans[SKIP:], times, samples)}
            for stage, spans in stages.items()}
