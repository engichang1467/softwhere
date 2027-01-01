"""Synthetic Issue #79 regression. No input path and no power or release decision."""
import argparse
import json

import numpy as np

from textaware.synthetic_confirmation import DRAWS, READERS, SEEDS, Observation, assess

CASES = ("positive", "zero_interaction", "no_four_detail", "swap_damage", "primary_failure",
         "r4_matched_null", "r4_interaction_null")


def examples(case):
    """Scripted population of 100 photos with exact marginal percentages."""
    if case not in CASES:
        raise ValueError("unknown fixture")
    for reader in READERS:
        paired = [85, 45, 55, 50, 58, 49]
        ordinary = [52, 45, 50, 46, 50, 46]
        if case == "zero_interaction" or (case == "primary_failure" and reader == "B42"):
            paired = [60, 55, 58, 53, 60, 55]
        elif case == "no_four_detail":
            paired[4:] = paired[:2]
        elif case == "r4_matched_null":
            paired[4:] = [85, 65]
        elif case == "r4_interaction_null":
            paired[4:] = [65, 25]
        elif case == "swap_damage":
            paired[0], paired[1] = ordinary[0], 10
        thresholds = np.array([paired, ordinary, [54, 45, 51, 46, 51, 46],
                               *[[46+i, 44, 45, 43, 43, 40] for i in range(8)]])
        # Both image-only baselines use the same sites for both expressions.
        thresholds[3:5, 1::2] = thresholds[3:5, ::2]
        for photo in range(100):
            for seed in SEEDS:
                for side in (0, 1):
                    # Reuse the same ordering in every cell to create paired outcomes.
                    rank = (photo + 7 * (seed-42) + 12 * side) % 100
                    yield Observation(reader, photo, 0, seed, side, np.ones_like(thresholds, dtype=bool),
                                      np.where(rank < thresholds, .5, .25))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--synthetic", required=True, action="store_true")
    parser.parse_args()
    print(json.dumps(dict(source="synthetic", real_photos=0, training_updates=0, released=False,
                          primary="B42", robustness="B43", draws=DRAWS, bootstrap_seed=42,
                          scorer_seeds=SEEDS, artificial_photos_per_case=100, power=None,
                          cases={name: assess(examples(name)) for name in CASES}),
                     sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
