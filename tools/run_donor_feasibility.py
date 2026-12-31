"""Offline analysis with no scoring or release step."""
from __future__ import annotations

import argparse
from pathlib import Path
import json

from tools.donor_feasibility import checked_inputs
from tools.donor_supply import project
from tools.donor_variance import variance_analysis


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for field in ("reservations", "review", "receipt", "summary", "capacity", "output"):
        ap.add_argument("--"+field, required=True, type=Path)
    args = vars(ap.parse_args())
    out = args.pop("output")
    if out.exists():
        raise FileExistsError("use a new output directory")
    counts, frequencies = checked_inputs(**args)
    out.mkdir(mode=0o700)
    for key, value in (("counts", counts), ("variance", variance_analysis(counts)),
                       ("supply", project(counts, frequencies))):
        with (out/(key+".json")).open("x") as stream:
            json.dump(value, stream, allow_nan=False, sort_keys=True, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    main()
