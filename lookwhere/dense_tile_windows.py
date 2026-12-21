"""Verify completion of the four-slot monitor during scoring, excluding the profile."""
import json
from hashlib import sha256
from math import ceil, isfinite

from .dense_credit_windows import _monitor, _phase
from .dense_tile_contract import verify_scope


def windows(root):
    def read(name, seal):
        p = root / name
        if p.is_symlink() or not p.is_file():
            raise ValueError("Invalid tile input")
        raw = p.read_bytes()
        if sha256(raw).hexdigest() != seal:
            raise ValueError("Tile record changed")
        return json.loads(raw)

    done = json.loads((root / "complete.json").read_bytes())
    history = read("history.json", done["history_sha256"])
    verify_scope(done["config"], done["metrics"], history)
    clock = read("score-windows.json", done["windows_sha256"])
    times, samples = _monitor(root / "monitor.jsonl")
    spans = []
    for (a, b), row in zip(clock, history["score"], strict=True):
        elapsed = row["seconds"]
        if (any(type(v) is not float or not isfinite(v) for v in (a, b))
                or a <= 0 or a >= b or (spans and a < spans[-1][1]) or abs(b - a - elapsed) > .1):
            raise ValueError("Invalid score window")
        spans.append((a, b, elapsed))
    # A smoke arm may be shorter than one poll. Account for gaps separately.
    summary = _phase(spans, times, samples)
    if (summary["samples"] < max(2, ceil(summary["step_s"]))
            or (len(spans) == 1 and summary["gaps_over_5s"])):
        raise ValueError("Incomplete four-chip score telemetry")
    return (spans[0][0], spans[-1][1]), summary
