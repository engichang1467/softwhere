"""Run with python -m tools.synthetic_reader --synthetic --seed 42 --check."""

import argparse
import json

from textaware.synthetic_reader import READERS, exercise


def _check(report: dict) -> None:
    geometry = report["geometry"]
    eligible = geometry["donor_eligible_sites_by_direction"]
    if (len(eligible) != geometry["synthetic_photos"] or min(eligible) <= 0
            or max(eligible) > geometry["fixed_sites"] or geometry["exclusions"]):
        raise RuntimeError("Incomplete synthetic donor support")
    expected = {"positive": (True, True, True, True),
                "prefix_only": (False, False, False, False),
                "one_failure": (True, True, True, False)}
    for name, wanted in expected.items():
        control = report["controls"][name]
        for reader in control["readers"].values():
            tests = reader["primary"]
            if (tests["patch_recipient_prefix"]["n"] != geometry["donor_blocks"]
                    or tests["targeted_minus_random"]["n"] != geometry["synthetic_photos"]
                    or reader["donor_diagnostics"]["equal_letterbox"]["n"]
                    != geometry["equal_letterbox_blocks"]):
                raise RuntimeError("Incomplete synthetic bootstrap units")
        observed = tuple(control["readers"][reader]["primary"][test]["positive"]
                         for reader in READERS
                         for test in ("patch_recipient_prefix", "targeted_minus_random"))
        if observed != wanted or control["all_four_positive"] != all(wanted):
            raise RuntimeError(f"Unexpected synthetic bounds for {name}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--synthetic", action="store_true", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check", action="store_true", help="Verify controls and repeatability.")
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**63:
        parser.error("seed must be a nonnegative 63-bit integer")
    report = exercise(args.seed)
    if args.check:
        _check(report)
        if report != exercise(args.seed):
            raise RuntimeError("Synthetic reports differ")
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
