"""Keep four numeric tpu-top rows and the most recent alignment update.

Only a journal modified in the last six seconds may tag a sample. The tag
denotes proximity to a write. Use XProf markers for attribution to operations.
"""
from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import time

_ROW = re.compile(r"^.\s*TPU\s+(\d+)\s+" + r"[^%]*?(\d+(?:\.\d+)?)%"*3)


def counters(pane):
    result = {}
    for line in pane.splitlines():
        if match := _ROW.match(line):
            slot = int(match[1])
            values = [float(v) for v in match.groups()[1:]]
            if slot in result or not all(0 <= v <= 100 for v in values):
                raise ValueError("Invalid or duplicate chip counters")
            result[slot] = values
    if set(result) != set(range(4)):
        raise ValueError("Expected four visible HBM, TensorCore and duty rows")
    return result


def nearest(root, now):
    latest = max(root.glob("*/seed-*/seed-*-?/metrics.jsonl"),
                 key=lambda p: p.stat().st_mtime, default=None)
    if latest is None or not 0 <= now - latest.stat().st_mtime < 6:
        return None
    scope, seed, lane, _ = latest.relative_to(root).parts
    if (scope not in {"pilot", "eng", "small"} or seed not in {"seed-42", "seed-43"}
            or not re.fullmatch(seed + "-[ACXBD]", lane)):
        return None
    try:
        step = json.loads(latest.read_text().splitlines()[-1])["train/step"]
    except (ValueError, KeyError, IndexError):
        return None
    if type(step) is int and 1 <= step <= 128:
        return [scope, lane, step]
    return None


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--root", type=Path, default=Path("personal/runs"))
    p.add_argument("--pane", default="tpu-top")
    p.add_argument("--seconds", required=True, type=int)
    args = p.parse_args()
    if args.seconds < 1 or not args.root.is_dir():
        p.error("Supply a training directory and a positive duration")
    deadline = time.monotonic() + args.seconds
    with args.output.open("x", buffering=1) as f:
        while time.monotonic() < deadline:
            pane = subprocess.run(["tmux", "capture-pane", "-pt", args.pane],
                                  capture_output=True, text=True, check=True).stdout
            item = dict(time_utc=datetime.now(timezone.utc).isoformat(),
                        tag=nearest(args.root, time.time()), hbm_mxu_duty_pct=counters(pane))
            print(json.dumps(item, allow_nan=False), file=f)
            time.sleep(1.5)


if __name__ == "__main__":
    main()
