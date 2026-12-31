"""Derive both public CSV tables from the audited panel summaries."""

import csv, json
from pathlib import Path

base = Path(__file__).resolve().parent
data = json.loads((base / "audit.json").read_text())
n = data["n"]
models = ("dino", "owl")
choices = ("original", "first", "second")
policies = ("fixed", "distance", "spacing", "complete", "omit_detector", "omit_pointer", "exchange")


def fmt(v):
    return f"{v:.8f}" if isinstance(v, float) else v


def ratio(a, b):
    return 100 * a / b if b else None


def export(name, rows):
    with (base / name).open("w", newline="", encoding="utf8") as stream:
        out = csv.writer(stream)
        for row in rows:
            out.writerow([fmt(t) for t in row])


def matrix():
    yield (
        "detector",
        "retained",
        "rule",
        "n",
        "tp",
        "fp",
        "fn",
        "tn",
        "new_correct_vs_fixed",
        "new_errors_vs_fixed",
        "precision_pct",
        "wrong_among_accepts_pct",
        "coverage_pct",
        "recall_pct",
        "yield_pct",
        "wrong_over_panel_pct",
        "reject_given_correct_pct",
        "factor_precision_lower_pct",
        "factor_coverage_lower_pct",
        "original_precision_lower_pct",
        "original_coverage_lower_pct",
        "tp_gained_vs_top",
        "tp_lost_vs_top",
        "fp_gained_vs_top",
        "fp_lost_vs_top",
    )
    for model in models:
        for order in choices:
            d = data["cells"][model][order]
            orig = d["tables"]["fixed"]
            pos = orig["tp"] + orig["fn"]
            for k in policies:
                t = d["tables"][k]
                tp, fp = t["tp"], t["fp"]
                a = tp + fp
                moving = d.get("movement", {}).get(k)
                gross = (
                    [moving[tag][j] for j in (0, 1) for tag in ("gain", "lost")]
                    if moving
                    else [None] * 4
                )
                yield (
                    model,
                    order,
                    k,
                    n,
                    tp,
                    fp,
                    pos - tp,
                    n - pos - fp,
                    tp - orig["tp"],
                    fp - orig["fp"],
                    ratio(tp, a),
                    ratio(fp, a),
                    ratio(a, n),
                    ratio(tp, pos),
                    ratio(tp, n),
                    ratio(fp, n),
                    ratio(pos - tp, pos),
                    *[100 * t[j] if j in t else None for j in ("precision_lb", "coverage_lb")],
                    *([100 * v for v in d["original_bounds"]] if k == "fixed" else [None] * 2),
                    *gross,
                )


def contrasts():
    yield (
        "detector",
        "outcome",
        "contrast",
        "estimate_pp",
        "nominal_low_pp",
        "nominal_high_pp",
        "adjusted_low_pp",
        "adjusted_high_pp",
        "fewer_than_10_nonzero_photos",
        "constant",
    )
    for m in models:
        for g in ("useful", "false"):
            for key in (*policies[:4], "D", "S", "interaction"):
                t = data["effects"][m][g][key]
                yield [m, g, key, t["pp"], *t["nominal"], *t["adjusted"], t["sparse"], t["constant"]]


if __name__ == "__main__":
    export("screens.csv", matrix())
    export("contrasts.csv", contrasts())
