"""PR56 telemetry gates. The launcher's existing observer is the sole pane reader."""

import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import time

from lookwhere.dense_credit_windows import _monitor, windows


def ready(path: Path, pane: str, *, timeout: float = 12.0) -> None:
    """Wait for a fresh, flushed observation in this launch's exclusive file."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_symlink():
            raise ValueError("Invalid monitor path")
        if path.is_file():
            try:
                times, _ = _monitor(path)
            except json.JSONDecodeError:
                # The observer may still be flushing a line. The final gate
                # parses the complete file strictly after the observer stops.
                times = []
            if times and 0 <= time.time() - times[-1] <= 2:
                # Query metadata only. An exited monitor can leave its last
                # four display rows visible above an interactive shell.
                state = subprocess.check_output(
                    ["tmux", "display-message", "-p", "-t", pane,
                     "#{pane_dead}:#{pane_in_mode}:#{pane_current_command}"],
                    text=True, timeout=2, stderr=subprocess.DEVNULL,
                ).strip()
                if not re.fullmatch(r"0:0:(tpu-top|tpu-info|python[0-9.]*)", state):
                    raise ValueError("Monitor pane is inactive or in copy mode")
                return
        time.sleep(.1)
    raise ValueError("No fresh four-slot observation from the monitor pane")


def coverage(root: Path, arm: str) -> None:
    """Require polls inside measured steps, excluding evaluation and XProf."""
    receipt = root / "complete.json"
    if receipt.is_symlink() or not receipt.is_file():
        raise ValueError("Missing completion receipt")
    cfg = json.loads(receipt.read_bytes())["config"]
    role = arm if arm in ("smoke", "targets") else "train"
    if (cfg.get("study") not in ("pr56", "pr57") or cfg.get("arm") != arm or cfg.get("role") != role
            or cfg.get("world_size") != 4):
        raise ValueError("Unexpected study receipt")

    # windows authenticates history, checks stage lengths and rejects partial,
    # out-of-range or nonmonotonic samples. One poll per measured second is
    # about half the nominal rate. Outages include unsampled window edges.
    for stage, phases in windows(root).items():
        # The two post-warmup smoke steps can be shorter than one monitor poll.
        for name in (("full",) if role == "smoke" else ("full", "warm")):
            phase = phases[name]
            if (phase["steps_with_samples"] < 2 or phase["samples"] < math.ceil(phase["step_s"])
                    or phase["gaps_over_5s"]):
                raise ValueError(f"Insufficient four-slot telemetry during {stage}/{name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    wait = commands.add_parser("ready")
    wait.add_argument("path", type=Path)
    wait.add_argument("pane")
    check = commands.add_parser("coverage")
    check.add_argument("root", type=Path)
    check.add_argument("arm")
    args = parser.parse_args()
    try:
        if args.command == "ready":
            ready(args.path, args.pane)
        else:
            coverage(args.root, args.arm)
    except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError) as exc:
        reason = str(exc) if type(exc) is ValueError else "Missing or invalid telemetry evidence"
        parser.exit(1, f"Training monitor gate failed. {reason}\n")


if __name__ == "__main__":
    main()
