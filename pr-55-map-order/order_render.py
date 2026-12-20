"""Public rendering entry point for the fixed PR55 replacement game."""

import argparse
import csv
from itertools import permutations
import json
from pathlib import Path

import order_figures


def view(data):
    """Map signed marginal contributions to a one-based display index."""
    orders = list(map("".join, permutations("1234")))
    if (data["draws"] != 20000 or data["bootstrap_seed"] != 42
            or data["orders"] != orders or set(data["seeds"]) != {"42", "43"}
            or data["protocol_sha256"] != "c222e68d62b8b76479a9209461cf0cd3fd5ff8fd5b0a4523746b520fe91d362d"
            or data["study_sha256"] != "2199d6319bef178ceddaa42077f5df7fea8788d11fc337bde295b27c2461337a"):
        raise ValueError("Incompatible protocol or inputs")
    both = {"draws": 20000, "seeds": {}}

    def cell(item):
        return dict(gain=item["gain_pp"], loss=item["loss_pp"], net=item["net_pp"])

    for seed in ("42", "43"):
        x = data["seeds"][seed]
        a = x["attr"]
        if (x["seed"] != int(seed) or a["n_scenes"] != 2010 or a["targets"] != 8489
                or x["observed"] != {"images": 810,"layouts":311040,"components":8489}
                or a["draws"] != 20000 or a["bootstrap_seed"] != 42):
            raise ValueError("Incomplete calibration")
        totals = x["totals"]
        gaps = a["gap"]
        rows = []
        for i, order in enumerate(orders):
            rows.append(dict(order=order, e=totals["hits"][i][0], r=totals["hits"][i][15],
                             gained=totals["gained"][i][15], lost=totals["lost"][i][15]))
            for s in range(16):
                get = {k: values[i][s] for k, values in totals.items()}
                if (get["hits"]+get["duplicates"]+get["off"] != 72*810
                        or get["hits"]-totals["hits"][i][0] != get["gained"]-get["lost"]):
                    raise ValueError("Invalid pooled outcomes")
        maps = []
        for m in range(4):
            v=a["maps"][str(m)]
            maps.append(dict(native=cell(v["native"]), average=cell(v["average"]),
                             positions=[cell(v["by_position"][str(j)]) for j in range(1,5)]))
        both["seeds"][seed] = dict(
            components=a["targets"], images=a["images"], orders=rows, maps=maps,
            gap=dict(native=gaps["native"]["net_pp"], average=gaps["average"]["net_pp"],
                     difference=gaps["native_minus_average"]["net_pp"]))
    return both


def save_csv(data, dest):
    with (dest/"factorial.csv").open("x", newline="") as f:
        out = csv.writer(f)
        keys=("hits","gained","lost","duplicates","off")
        out.writerow(["seed","execution_order","subset_mask","maps_1_to_4",*keys])
        for seed in ("42","43"):
            t = data["seeds"][seed]["totals"]
            for i, o in enumerate(data["orders"]):
                for s in range(16):
                    source="".join("R" if s & (1<<m) else "E" for m in range(4))
                    out.writerow([seed,o,s,source,*(t[k][i][s] for k in keys)])
    with (dest/"contributions.csv").open("x", newline="") as f:
        out = csv.writer(f)
        out.writerow(["seed","map","execution","gain_pp","loss_pp","net_pp","low95_pp","high95_pp"])
        for seed in ("42","43"):
            a=data["seeds"][seed]["attr"]
            for m in range(5):
                item=a["gap"] if m==0 else a["maps"][str(m-1)]
                cells={k:item[k] for k in ("native","average","native_minus_average")}
                if m:
                    cells.update({"position_"+j:v for j,v in item["by_position"].items()})
                for label,r in cells.items():
                    ci=r["net_pp"]
                    out.writerow([seed, m or "total",label,r["gain_pp"],r["loss_pp"],ci["estimate"],ci["low"],ci["high"]])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audit",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    data = json.loads(args.audit.read_bytes())
    order_figures.render(view(data),args.out)
    save_csv(data,args.out)


if __name__ == "__main__":
    main()
