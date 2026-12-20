"""Regenerate the PR55 profile pages from duration summaries only."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from profile_plates import render


DIGEST = "c42a8270842f41ba0f8c9d5f24e5f96a829aba424a9430fdec1efa67f94bc53d"
JOBS = ("smoke", "targets", "control", "exchange", "replay", "live_exchange", "live_replay")


def windows(data, output):
    tables = dict(annotations=[], captures=[], rank_deltas=[], train_windows=[])
    for seed, record in sorted(data["seeds"].items()):
        for arm in JOBS:
            job = record["view"][arm]
            for r, rank in enumerate(job["ranks"]):
                capture = record["captures"][arm][r]
                ident = dict(seed=seed, arm=arm, rank=r)
                row = dict(**ident, **capture["meta"])
                row.update({k:v for k,v in rank.items() if k != "steps"})
                row.update(review_million=int(capture["million_flag"]),
                           trace_sha256=capture["trace_sha256"], xplane_sha256=capture["xplane_sha256"])
                tables["captures"].append(row)
                steps = capture["steps_ns"]
                for j, cell in enumerate(steps):
                    line = dict(**ident, marker=j+3, input_index=j+4)
                    for k,v in sorted(cell.items()):
                        line[k if k in ("op_spans","op_gaps") else k+"_ns"] = v
                    tables["annotations"].append(line)
                for k in ("duration","ops","modules_union","modules_no_ops","ops_only","neither","longest_gap"):
                    prior = median(o[k] for o in steps[:-1])/1e6
                    scheduled = steps[-1][k]/1e6
                    tables["rank_deltas"].append(dict(**ident, field=k, previous_four_median_ms=prior,
                        index_8_ms=scheduled, delta_ms=scheduled-prior))
        context = record["history"]
        for key in ("arms","pairs"):
            for n, row in sorted(context[key].items()):
                for category, metrics in sorted(row["warm"].items()):
                    for name, stats in sorted(({"duration":metrics} if "median" in metrics else metrics).items()):
                        first = row["first"][category]
                        if name != "duration":
                            first = first[name]
                        item = dict(seed=seed, comparison=n, clock=category.removesuffix("_ns"),
                                    field=name, first_ms=first/1e6, warm_count=context["windows"]["warm"])
                        item.update({k+"_ms":v/1e6 for k,v in stats.items()})
                        tables["train_windows"].append(item)
    for name, table in tables.items():
        with (output/(name+".csv")).open("x", newline="") as f:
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
        raise ValueError("Use verified original aggregate and a new destination")
    data = json.loads(raw)
    render({s:v["view"] for s,v in data["seeds"].items()}, args.destination)
    windows(data, args.destination)


if __name__ == "__main__":
    main()
