"""Reproduce eight public figures, three reports and seven data tables."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cap_plates
import joint_plates
import joint_render
import routing_plates
import routing_render


DIGEST = "6e6fc92d4444afee945e3e39fe6b055b73e1ab37a473e9bb3539bc0b409f8935"


def export(data, out):
    items = []
    for unit, result in sorted(data["cap"].items()):
        info = {k:v for k,v in result.items() if k != "rows"}
        for row,t in zip(result["rows"], data["trace"][unit], strict=True):
            if row["w"] != t["w"] or len(t["uses"]) != 5:
                raise ValueError("Inconsistent weighted solutions")
            usage = {"arm"+str(a):n for a,n in enumerate(t["uses"])}
            items.append(dict(unit=unit, **info, **row, objective=t["objective"], **usage))
    with (out/"simultaneous.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, list(items[0]))
        writer.writeheader()
        writer.writerows(items)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    raw = a.input.read_bytes()
    if sha256(raw).hexdigest() != DIGEST or a.output.exists() or a.output.is_symlink():
        raise ValueError("Use original aggregate and fresh output directory")
    data = json.loads(raw)
    prior = data["previous"]
    individual = prior["individual"]
    if sha256(joint_render.encode(prior)).hexdigest() != joint_render.DIGEST:
        raise ValueError("Inconsistent common-choice totals")
    if sha256(joint_render.encode(individual)).hexdigest() != routing_render.DIGEST:
        raise ValueError("Inconsistent per-seed totals")
    with TemporaryDirectory(dir=a.output.parent) as temp:
        joint, cap, reports = Path(temp)/"common", Path(temp)/"cap", Path(temp)/"individual"
        routing_plates.render({k:v["view"] for k,v in individual["seeds"].items()}, reports)
        routing_render.export(individual, reports)
        joint_plates.render(prior["joint"], joint)
        joint_render.export(prior["joint"], joint)
        cap_plates.render(data["cap"], cap)
        export(data, cap)
        for folder in (joint, cap):
            for item in folder.iterdir():
                if not item.is_file() or (reports/item.name).exists():
                    raise ValueError("Unexpected output")
                item.rename(reports/item.name)
        reports.rename(a.output)


if __name__ == "__main__":
    main()
