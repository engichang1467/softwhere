"""Run with python -m tools.synthetic_menu --synthetic --seed 42 --check."""

import argparse
import json
from collections.abc import Sequence

from textaware.synthetic_menu import FIXTURES, evaluate_synthetic


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--synthetic", action="store_true", required=True)
    parser.add_argument("--seed", type=int, choices=(42,), default=42)
    parser.add_argument("--fixture", choices=FIXTURES, default="positive")
    parser.add_argument("--check", action="store_true", help="Verify repeatability and expected synthetic outcomes.")
    args = parser.parse_args(argv)
    report = evaluate_synthetic(fixture=args.fixture, seed=args.seed)
    if args.check:
        if (report["scientific_gate_decision"] is not None or report["released"]
                or any(report[k] for k in ("reader_calls", "provider_calls", "training_updates", "real_photos"))):
            raise RuntimeError("Synthetic-only boundary violated")
        for reader in report["readers"].values():
            counts = reader["diagnostics"]
            if not counts["saturated"] or counts["saturated_matches_default"] != counts["saturated"]:
                raise RuntimeError("Saturated controls did not reuse default H")
        expected = {"positive": (True, True), "no_headroom": (False, False),
                    "one_reader_failure": (True, False)}[args.fixture]
        observed = tuple(report["readers"][reader]["synthetic_pass"] for reader in ("B42", "B43"))
        if observed != expected or report["synthetic_pass"] != all(expected):
            raise RuntimeError("Unexpected synthetic menu decision")
        if report != evaluate_synthetic(fixture=args.fixture, seed=args.seed):
            raise RuntimeError("Synthetic results differ on repeat")
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
