"""Aggregate-only readback. Requires both postflight pins and every rank's progress."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

from scipy.special import ndtr, ndtri

from tools.refclef_variance_cohort import BLOCKS, canonical, commit
from tools.refclef_variance_stats import READERS, TARGETS, check, combine, checked_scales


def verified_summaries(directory, pins):
    """No reader weights, examples, credentials or generation path in this module."""
    check(set(pins) == set(READERS), "reader pin shortfall")
    records = {}
    layout = None
    for tag in READERS:
        source = directory / (tag + "-validated.json")
        check(source.is_file() and not source.is_symlink(), "missing postflight checkpoint")
        raw = source.read_bytes()
        entry = json.loads(raw)
        check(raw == canonical(entry) and set(entry) == {
            "registration", "scales", "layouts", "integrity"}, "unexpected record")
        check(all(re.fullmatch("[0-9a-f]{64}", entry[k]) for k in
                  ("registration", "integrity", "layouts")), "bad binding")
        check(pins[tag] == entry["registration"] and entry["integrity"] == commit(
            [pins[tag], entry["scales"], entry["layouts"]]), "broken receipt")
        check(layout is None or layout == entry["layouts"], "different layouts")
        layout = entry["layouts"]
        records[tag] = checked_scales(entry["scales"])
    report = combine(records)
    powers = []
    for reader in READERS:
        for name, n in zip(TARGETS, (1600, 3200), strict=True):
            cell = report["scales"][reader][name]
            value = float(ndtr(math.sqrt(n) / cell["upper_pp"] - ndtri(.95)))
            check(abs(value-cell["planning_power"]) < 1e-12, "power discrepancy")
            powers.append(value)
    check(abs(max(0., 1-sum(1-x for x in powers))-report["floor"]) < 1e-12,
          "joint bound discrepancy")
    return report


def technical_check(log):
    tasks = Counter()
    for match in re.finditer(r'\{"rank": [0-3], "reader": "(?:42|43)-B", "blocks": [0-9]+, '
                             r'"elapsed": [0-9.]+\}', log):
        row = json.loads(match.group())
        check(math.isfinite(row["elapsed"]) and row["elapsed"] > 0, "clock")
        tasks[row["reader"], row["rank"], row["blocks"]] += 1
    expected = Counter((t,r,i) for t in READERS for r in range(4) for i in range(1, BLOCKS//4+1))
    check(tasks == expected, "incomplete or duplicate reader work")
    return len(tasks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summaries", type=Path, required=True)
    parser.add_argument("--pins", type=Path, required=True)
    parser.add_argument("--technical", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    technical_check(args.technical.read_text())
    data = verified_summaries(args.summaries, json.loads(args.pins.read_bytes()))
    with args.output.open("xb") as stream:
        stream.write(canonical(data))


if __name__ == "__main__":
    main()
