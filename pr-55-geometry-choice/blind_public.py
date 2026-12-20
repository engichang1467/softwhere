"""Publish only bounded aggregates for the PR55 position-only plots.

The private source never leaves the analysis host. Information in the public
projection consists of counts for whole arms, whole seeds and whole rules
and rounded chart statistics. No decision hashes, route vectors, arrays of
predictions, private run metadata, documents or row identifiers are copied.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path


PRIVATE_SHA256 = "774c22d34dd80081d4c697c48519922d19026c0104c71ddfd822649817832378"
ARMS = ("control", "exchange", "replay", "live_exchange", "live_replay")
REFS = ARMS + ("frozen", "grid", "lookwhere")
RULES = ("retain", "medoid", "spread")
SEEDS = ("42", "43")


def _bounded(x, a, b):
    if type(x) not in (int, float) or not a <= x <= b:
        raise ValueError("Expected a bounded number")
    return x


def _count(x, limit):
    if type(x) is not int:
        raise ValueError("Count must be integral")
    return _bounded(x, 0, limit)


def _display(x):
    return round(_bounded(x, -100, 100), 6)


def _pair(x):
    a, b = x
    if _display(a) > _display(b):
        raise ValueError("Wrong order")
    return [_display(a), _display(b)]


def _row(x):
    return dict(miou=_display(x["miou"]), covered=_count(x["covered"], 8489))


def _selected(x):
    out = _row(x)
    counts = [_count(n, 2019) for n in x["counts"]]
    if len(counts) != 5 or sum(counts) != 2019:
        raise ValueError("Invalid choice frequency table")
    out.update(counts=counts, ties=_count(x["ties"],2019),
               delta_miou=_display(x["delta_miou"]),
               incomplete_support_draws=_count(x["incomplete_support_draws"], 20000))
    for metric in ("miou","crowded"):
        for label in ("ci_","adj_","range_"):
            out[label+metric] = _pair(x[label+metric])
    return out


def reduce_for_publication(d):
    table = {}
    for s in SEEDS:
        cell = d["study"][s]
        table[s] = dict(refs={key:_row(cell["refs"][key]) for key in REFS},
                        rules={name:_selected(cell["rules"][name]) for name in RULES})
    return dict(study=table, agreement={name:_count(d["agreement"][name], 2019)
                                        for name in RULES})


def restore_display(view):
    """Derive chart ratios from the published table. Differences are in pp."""
    view = reduce_for_publication(view)
    view.update(arms=ARMS, images=2019, draws=20000)
    for cell in view["study"].values():
        refs = cell["refs"]
        for item in refs.values():
            item["crowded"] = 100*item["covered"]/8489
        for item in cell["rules"].values():
            item["neutral_miou"] = item["miou"] - item["delta_miou"]
            item["crowded"] = 100*item["covered"]/8489
            hits = sum(refs[k]["covered"]*n for k,n in zip(ARMS, item["counts"], strict=True))
            item["neutral_crowded"] = 100*hits/(2019*8489)
            effect = item["delta_crowded"] = item["crowded"] - item["neutral_crowded"]
            lo, hi = item["range_crowded"]
            if not lo-0.00000051 <= effect <= hi+0.00000051:
                raise ValueError("Inconsistent rounded crowded effect")
            item["range_crowded"] = [min(lo, effect), max(hi, effect)] if item["ties"] else [effect, effect]
            item["vs_initial_hits"] = item["covered"]-refs["frozen"]["covered"]
            item["floor_pass"] = item["vs_initial_hits"] >= -42
            item["grid_pass"] = item["miou"] > refs["grid"]["miou"]
    return view


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("original", type=Path)
    ap.add_argument("summary", type=Path)
    a = ap.parse_args()
    raw = a.original.read_bytes()
    if sha256(raw).hexdigest() != PRIVATE_SHA256:
        raise ValueError("Use the verified private analysis")
    src = json.loads(raw)
    view = reduce_for_publication(src)
    check = restore_display(view)
    for seed in SEEDS:
        for name in RULES:
            before = src["study"][seed]["rules"][name]
            after = check["study"][seed]["rules"][name]
            for key in ("delta_miou","delta_crowded","neutral_miou","neutral_crowded",
                        "miou","crowded","covered","vs_initial_hits","grid_pass","floor_pass"):
                if abs(before[key]-after[key]) > 1.01e-6:
                    raise ValueError("Display changes an outcome")
    content = (json.dumps(view, allow_nan=False, sort_keys=True, separators=(",",":"))+"\n").encode()
    with a.summary.open("xb") as f:
        f.write(content)
    print("Public chart table", sha256(content).hexdigest())


if __name__ == "__main__":
    main()
