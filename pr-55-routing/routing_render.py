"""Regenerate aggregate bounds, evidence tables and figures with no private inputs."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

from routing_plates import render


DIGEST = "50f1346e35ddf2ba27e33fe9924003d869daa8bd5e9387c548d9ca915cd7228c"


def export(record, out):
    tables = dict(bounds=[], constraints=[], reference=[], assignments=[])
    for seed, item in sorted(record["seeds"].items()):
        view = item["view"]
        for name, values in sorted(view["refs"].items()):
            tables["reference"].append(dict(seed=seed, arm=name, **values))
        for scale in ("scene", "image"):
            for group, names in sorted(record["pools"].items()):
                row, proof = view[scale][group], item["evidence"][scale][group]
                key = dict(seed=seed, units=scale, group=group)
                tables["bounds"].append(dict(**key, count=row["units"],
                    components=row["components"], best_miou=row["best"],
                    constant_hits=row["constant_hits"], witness_miou=row["witness"],
                    upper_miou=row["upper"], independent_miou=row["independent"],
                    max_hits=row["max_hits"], supported_points=proof["supported"]))
                for kind, x in sorted(row["constraints"].items()):
                    v = proof["constrained"][kind]
                    prices = {k:v[k] if v else None for k in ("dual_num","dual_den","price_num","price_den")}
                    tables["constraints"].append(dict(**key, hit_floor=kind, **x, **prices))
                for label, opt in dict(unconstrained=proof["unconstrained"], **proof["constrained"]).items():
                    if not opt:
                        continue
                    if sum(opt["images"]) != 2019 or sum(opt["counts"]) != row["units"]:
                        raise ValueError("Unreconciled witness")
                    for arm, count, images in zip(names, opt["counts"], opt["images"], strict=True):
                        tables["assignments"].append(dict(**key, hit_floor=label, arm=arm,
                            units_selected=count, images_selected=images,
                            choice=opt["method"], pooled_miou=opt["miou"],
                            pooled_pixel_accuracy=opt["pixel"], pooled_hits=opt["covered"],
                            pooled_crowded=opt["crowded"]))
    for name, rows in tables.items():
        with (out / (name+".csv")).open("x", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    raw = a.input.read_bytes()
    if sha256(raw).hexdigest() != DIGEST or a.output.exists():
        raise ValueError("Original aggregate and fresh destination required")
    record = json.loads(raw)
    render({k:v["view"] for k,v in record["seeds"].items()}, a.output)
    export(record, a.output)


if __name__ == "__main__":
    main()
