"""Rebuild the two numeric tables. Blank floor_all = incompatible assumptions."""

import csv, json
from pathlib import Path

base = Path(__file__).resolve().parent
data = json.loads((base / "power.json").read_text())
for tag, keys in (
    ("joint", ["n", "useful", "shared", "gate", "floor"]),
    (
        "sensitivity",
        ["family", "n", "rate", "parameter", "power", "floor_four", "compatible", "floor_all"],
    ),
):
    with (base / (tag + ".csv")).open("w", encoding="utf8", newline="") as file:
        w = csv.DictWriter(file, fieldnames=keys)
        w.writeheader()
        w.writerows(data[tag])
