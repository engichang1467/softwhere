"""Lock a single operating point per arm from training-only development pilots.

Pass --input a JSON array of 32 rows with exactly these fields:
{"split":"train_development","arm":"lookwhere","seed":42,"k":16,
 "miou_pct":41.2,"median_ms":8.3}

lookwhere_d2 is a D2-trained reference. For lookthere_native, 219 denotes
the calibration anchor only. Never force the native policy to that count.
"""

import argparse
import hashlib
import json
from decimal import Decimal
from pathlib import Path
from typing import NamedTuple


SEEDS = (42, 43)
BUDGETS = (16, 72, 128, 136, 219)
ANCHOR = 219
LOOKWHERE = ("lookwhere", "lookwhere_d2")
EXTERNAL = (*LOOKWHERE, "lookthere_native")
FIELDS = {"split", "arm", "seed", "k", "miou_pct", "median_ms"}
EXPECTED = {(arm, seed, k) for arm in (*LOOKWHERE, "softwhere") for seed in SEEDS for k in BUDGETS}
EXPECTED.update(("lookthere_native", seed, ANCHOR) for seed in SEEDS)


class _Cell(NamedTuple):
    miou_pct: Decimal
    median_ms: Decimal


def _cells(rows):
    if not isinstance(rows, list):
        raise ValueError("Expected a JSON array of development rows")
    cells = {}
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or row.keys() != FIELDS:
            raise ValueError(f"Row {i} requires exactly {sorted(FIELDS)}")
        if row["split"] != "train_development":
            raise ValueError(f"Row {i} must be from train_development")
        arm, seed, k = row["arm"], row["seed"], row["k"]
        key = (arm, seed, k)
        if type(arm) is not str or type(seed) is not int or type(k) is not int or key not in EXPECTED:
            raise ValueError(f"Unexpected pilot cell {key}")
        if key in cells:
            raise ValueError(f"Duplicate pilot cell {key}")
        # Use decimal arithmetic for strict half-point comparisons and tied means.
        values = (row["miou_pct"], row["median_ms"])
        if any(type(v) not in (int, float, Decimal) for v in values):
            raise ValueError(f"Expected numeric miou_pct and median_ms for {key}")
        cell = _Cell(*(Decimal(str(v)) for v in values))
        if not cell.miou_pct.is_finite() or not 0 <= cell.miou_pct <= 100:
            raise ValueError(f"Expected finite miou_pct in [0, 100] for {key}")
        if not cell.median_ms.is_finite() or not 0 < float(cell.median_ms) < float("inf"):
            raise ValueError(f"Expected finite positive median_ms for {key}")
        cells[key] = cell
    if missing := EXPECTED - cells.keys():
        raise ValueError(f"Missing pilot cells {sorted(missing)}")
    return cells


def select_operating_point(rows):
    """Choose one K across both seeds. Any fallback records a pilot shortfall."""
    cells = _cells(rows)
    ceiling = max(cells[arm, seed, ANCHOR].median_ms for arm in EXTERNAL for seed in SEEDS)

    def worst_ms(arm, k):
        return max(cells[arm, seed, k].median_ms for seed in SEEDS)

    def mean_pct(arm, k):
        return sum(cells[arm, seed, k].miou_pct for seed in SEEDS) / len(SEEDS)

    def best(arm, choices):
        return min(choices, key=lambda k: (-mean_pct(arm, k), worst_ms(arm, k), k))

    locked = {"lookthere_native": ANCHOR}
    for arm in LOOKWHERE:
        locked[arm] = best(arm, [k for k in BUDGETS if worst_ms(arm, k) <= ceiling])

    # The fastest and most accurate competitors can differ on each seed.
    refs = [(s, cells[arm, s, locked[arm]]) for s in SEEDS for arm in EXTERNAL]
    faster = [
        k for k in BUDGETS
        if all(cells["softwhere", s, k].median_ms < ref.median_ms for s, ref in refs)
    ]
    qualified = [
        k for k in faster
        if all(cells["softwhere", s, k].miou_pct > ref.miou_pct + Decimal("0.50") for s, ref in refs)
    ]
    if qualified or faster:
        chosen = best("softwhere", qualified or faster)
        selection = "qualified" if qualified else "faster_only"
    else:
        # Equal worst latencies favor higher mean mIoU, then lower K.
        chosen = min(BUDGETS, key=lambda k: (worst_ms("softwhere", k), -mean_pct("softwhere", k), k))
        selection = "fastest"
    locked.update(softwhere=chosen, softwhere_d2=chosen, single_exchange=chosen)
    return dict(locked_k=locked, ceiling_ms=float(ceiling), selection=selection,
                pilot_shortfall=not qualified)


def _unique_fields(pairs):
    row = {}
    for name, value in pairs:
        if name in row:
            raise ValueError(f"Duplicate JSON field {name!r}")
        row[name] = value
    return row


def lock_operating_point(path):
    """Return the decision and SHA-256 of the exact bytes used to make it."""
    data = Path(path).read_bytes()
    rows = json.loads(data, object_pairs_hook=_unique_fields, parse_float=Decimal)
    return dict(select_operating_point(rows), input_sha256=hashlib.sha256(data).hexdigest())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Training-only pilot JSON")
    args = parser.parse_args(argv)
    try:
        result = lock_operating_point(args.input)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
