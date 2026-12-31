"""Recheck D3 reader and menu gates with fabricated outcomes only."""

import argparse
import json

from textaware.d3 import PRIMARY, QWEN4B_REVISION, synthetic_decisions
from textaware.synthetic_menu import FIXTURES, evaluate_synthetic
from textaware.synthetic_reader import exercise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--synthetic", required=True, action="store_true")
    parser.parse_args(argv)
    reader = exercise()
    out = {}
    for name in FIXTURES:
        menu = evaluate_synthetic(fixture=name)
        bounds = synthetic_decisions(reader, menu)
        if bounds["reader_checks"] != {"positive": 4, "prefix_only": 0, "one_failure": 3} or bounds[
            "joint_fixture"
        ] != {"positive": name == "positive", "prefix_only": False, "one_failure": False}:
            raise ValueError("unexpected cross-gate outcome")
        expected = {"positive": 10, "no_headroom": 4, "one_reader_failure": 9}
        if bounds["menu_checks"] != expected[name]:
            raise ValueError("unexpected menu check count")
        if name == "one_reader_failure" and menu["readers"]["B43"]["bounds"]["separate_minus_shared"]["lower95"] > 0:
            raise ValueError("missing shared-layout failure")
        out[name] = dict(
            **bounds,
            lower95={
                r: {k: t["lower95"] for k, t in result["bounds"].items()}
                for r, result in menu["readers"].items()
            },
        )
    print(
        json.dumps(
            dict(
                future_model=PRIMARY,
                revision=QWEN4B_REVISION,
                synthetic=True,
                fixtures=out,
                source="synthetic",
                real_photos=0,
                reader_calls=0,
                training_updates=0,
                released=False,
                draws=20000,
                seed=42,
            ),
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
