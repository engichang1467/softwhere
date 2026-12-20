"""Render PR55's fixed-pair audit from only public aggregate counts."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

from signal_plates import render


DIGEST = "15c41516c205e1df366e5b5fba16af3f9cd0742037ce1b2f4b73a9e50cea3b85"
TABLES = ("geometry", "agreement", "effects")


def export(rows, folder):
    def table(name, entries):
        with (folder/(name+".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, list(entries[0]))
            writer.writeheader()
            writer.writerows(entries)

    for group in TABLES:
        cells = []
        for seed, record in sorted(rows.items()):
            for scope in ("ok", "robust"):
                for code, data in sorted(record["view"][scope][group].items()):
                    if group == "effects":
                        # Positive net means more components covered.
                        data = {("net_hits" if k == "net" else k+"_pp"): v for k, v in data.items()}
                    cells.append(dict(seed=seed, cohort=scope, comparison=code, **data))
        table(group, cells)
    actions = []
    for seed, record in sorted(rows.items()):
        for sample, totals in sorted(record["view"]["actions"].items()):
            for arm in ("control", "exchange", "replay", "live_exchange", "live_replay"):
                actions.append(dict(seed=seed, robust_subset=sample, arm=arm, **totals[arm]))
    table("realization", actions)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    content = args.input.read_bytes()
    if sha256(content).hexdigest() != DIGEST or args.destination.exists():
        raise ValueError("Need the verified original aggregate and a fresh directory")
    rows = json.loads(content)["seeds"]
    render({seed: v["view"] for seed, v in rows.items()}, args.destination)
    export(rows, args.destination)


if __name__ == "__main__":
    main()
