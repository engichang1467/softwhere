"""Export PR55's verified density decomposition and plots from public totals."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

from density_plates import render


DIGEST = "f85645a3c60c26eb542843486a53a37c41c70ec2f2a6f8df50da5563e9f4c363"


def rows(data, out):
    outputs = dict(mixtures=[], contributions=[], same_images=[], standalone=[])
    for seed, record in sorted(data["seeds"].items()):
        for pair in ("live", "frozen", "interaction", "initial", "task", "grid", "d2"):
            head = dict(seed=seed, contrast=pair)
            s = record["summaries"][pair]
            for i, level in enumerate(s["values"]):
                outputs["mixtures"].append(dict(**head, mask=i, g0=i&1, g1=(i>>1)&1, g2=(i>>2)&1,
                                                unit="pp" if pair=="interaction" else "pct", value=level))
            for name, ci in zip(("total","g0","g1","g2"), (s["gap"], *s["effects"]), strict=True):
                outputs["contributions"].append(dict(**head, group=name, estimate_pp=ci["estimate"],
                    low95_pp=ci["low"], high95_pp=ci["high"], low9875_pp=ci["adj_low"],
                    high9875_pp=ci["adj_high"]))
            if pair == "interaction":
                continue
            for kind, line in record["overlap"][pair]["groups"].items():
                outputs["same_images"].append(dict(**head, group=kind, **line))
            for i, line in enumerate(record["exact"][pair]["groups"]):
                t = dict(**head, group="g"+str(i), n=line["images"], pixels=line["pixels"],
                         targets=line["targets"])
                t.update({"candidate_"+k: v for k, v in line["a"].items()})
                t.update({"base_"+k: v for k, v in line["b"].items()})
                t["ratio_allocation_pp"] = record["view"][pair]["bins"][i]["ratio"]
                outputs["standalone"].append(t)
    for name, table in outputs.items():
        with (out/(name+".csv")).open("x", newline="") as f:
            w = csv.DictWriter(f, list(table[0]))
            w.writeheader()
            w.writerows(table)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    raw = args.input.read_bytes()
    if sha256(raw).hexdigest() != DIGEST or args.destination.exists():
        raise ValueError("Require original aggregate and a new destination")
    data = json.loads(raw)
    render({seed: v["view"] for seed, v in data["seeds"].items()}, args.destination)
    rows(data, args.destination)


if __name__ == "__main__":
    main()
