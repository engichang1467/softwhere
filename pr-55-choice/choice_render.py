"""Render public aggregate evidence of the final fitted choices offline."""
import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

from choice_plates import render


DIGEST = "84d7ee0aed33d2cb66fc024fd15333aa342affda81729ecf58a73b68674da957"
ARMS = ("control", "exchange", "replay", "live_exchange", "live_replay")
BANDS = ("rank1", "rank2", "rank3_5", "rank6_18", "rank19_plus", "blocked")


def flat(cell):
    result = {k:v for k,v in cell.items() if k not in ("rank","old_rank")}
    for key in ("old_rank", "rank"):
        for band, count in zip(BANDS, cell[key], strict=True):
            result[key+"_"+band] = count
    return result


def tables(data, out):
    choices, shared, rank_table, spatial = [], [], [], []
    for seed, row in sorted(data.items()):
        for scope in ("all", "crowd"):
            for arm in ARMS:
                meta = dict(seed=seed, cohort=scope, arm=arm)
                cell = row["view"][arm][scope]
                choices.append(dict(**meta, **flat(cell)))
                if arm.startswith("live_"):
                    shared.append(dict(**meta, **row["support"][scope], **flat(row["matched"][scope][arm])))
                rank = row["ranks"][arm][scope]
                both = rank["trained"]["both"]
                base = rank["score"]
                details = dict(both=both["n"], beats_rival_loses_to_third=both["ahead_lost_to_third"],
                               behind_rival_loses_to_third=both["behind_lost_to_third"],
                               macro_agreement_pct=base["macro_half_tie_pct"],
                               always_X_pct=base["always_x_pct"])
                for k in ("preferred_ahead", "preferred_third_ahead", "ahead_of_both"):
                    details.update({k+"_"+stat:num for stat, num in both[k].items()})
                details.update({"preferred_"+k:v for k,v in rank["blockers"]["preferred"].items()})
                rank_table.append(dict(**meta, **details))
                for direction, group in sorted(row["changes"][arm][scope].items()):
                    for name, pair in sorted(group["comparisons"].items()):
                        spatial.append(dict(**meta, direction=direction, comparison=name,
                                            **{k:group[k] for k in ("n", "both", "targets", "suffix_slots")},
                                            **pair))

    for name, table in (("decisions", choices), ("shared", shared),
                        ("competitors", rank_table), ("forced", spatial)):
        with (out / (name+".csv")).open("x", newline="") as fh:
            writer = csv.DictWriter(fh, list(table[0]))
            writer.writeheader()
            writer.writerows(table)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    raw = args.input.read_bytes()
    if sha256(raw).hexdigest() != DIGEST or args.destination.exists():
        raise ValueError("Use pinned aggregate and an empty destination")
    data = json.loads(raw)["seeds"]
    render({s:v["view"] for s,v in data.items()}, args.destination)
    tables(data, args.destination)


if __name__ == "__main__":
    main()
