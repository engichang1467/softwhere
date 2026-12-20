"""Rebuild the two analytical reports and all seven plates in one public directory."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joint_plates
import routing_plates
import routing_render


DIGEST = "2538952f3389f63b3ee3356926c4c2b34a66079023c9158c1447c0cf664dd7c9"


def encode(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def export(rows, out):
    results, evaluations = [], []
    for unit, groups in sorted(rows.items()):
        for group, detail in sorted(groups.items()):
            ident = dict(unit=unit, group=group)
            results.append(dict(**ident, **{k:v for k,v in detail.items() if k != "evaluations"}))
            for name, c in sorted(detail["evaluations"].items()):
                evaluations.append(dict(**ident, method=name, **c))
    for name, items in (("shared_hits", results), ("shared_quality", evaluations)):
        with (out/(name+".csv")).open("x", newline="") as f:
            w = csv.DictWriter(f, list(items[0]))
            w.writeheader()
            w.writerows(items)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    raw = a.input.read_bytes()
    if sha256(raw).hexdigest() != DIGEST or a.output.exists() or a.output.is_symlink():
        raise ValueError("Use original aggregate and fresh output directory")
    data = json.loads(raw)
    individual = data["individual"]
    if sha256(encode(individual)).hexdigest() != routing_render.DIGEST:
        raise ValueError("Inconsistent per-seed totals")
    with TemporaryDirectory(dir=a.output.parent) as temp:
        joint, reports = Path(temp)/"common", Path(temp)/"individual"
        routing_plates.render({k:v["view"] for k,v in individual["seeds"].items()}, reports)
        routing_render.export(individual, reports)
        joint_plates.render(data["joint"], joint)
        export(data["joint"], joint)
        for item in joint.iterdir():
            if not item.is_file() or (reports/item.name).exists():
                raise ValueError("Unexpected output")
            item.rename(reports/item.name)
        reports.rename(a.output)


if __name__ == "__main__":
    main()
