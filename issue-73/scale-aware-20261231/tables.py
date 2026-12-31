"""Derive both public CSV tables from the audited panel summaries."""

import csv, json
from pathlib import Path

base = Path(__file__).resolve().parent
data = json.loads((base / "audit.json").read_text())
n = data["n"]
models = ("dino", "owl")
choices = ("original", "first", "second")


def export(name, rows):
    with (base / name).open("w", newline="", encoding="utf8") as stream:
        out = csv.writer(stream)
        for row in rows:
            out.writerow([f"{x:.10g}" if isinstance(x, float) else x for x in row])


def screens():
    yield [
        "detector",
        "retained",
        "rule",
        "photos",
        "correct",
        "tp",
        "fp",
        "fn",
        "tn",
        "accepted",
        "precision",
        "precision_lb",
        "coverage",
        "coverage_lb",
        "recall",
        "useful_yield",
        "false_yield",
        "both_right_missed",
        "precision_coverage_criteria",
    ]
    for model in models:
        for o in choices:
            cell = data["cells"][model][o]
            for k in ("fixed", "scale"):
                t = cell[k]
                yield [
                    model,
                    o,
                    k,
                    n,
                    cell["valid"],
                    *[
                        t[key]
                        for key in (
                            "tp",
                            "fp",
                            "fn",
                            "tn",
                            "accept",
                            "precision",
                            "precision_lb",
                            "coverage",
                            "coverage_lb",
                            "recall",
                            "useful",
                        )
                    ],
                    t["fp"] / n,
                    t["both_right_missed"],
                    t["passes"],
                ]


def changes():
    yield [
        "detector",
        "retained",
        "primary_setting",
        "metric",
        "delta_pp",
        "nominal_lower_pp",
        "nominal_upper_pp",
        "bonferroni_lower_pp",
        "bonferroni_upper_pp",
        "sparse",
        "constant",
        "gained",
        "lost",
        "mcnemar_useful_p",
        "unchanged",
        "tighter",
        "looser",
        "mixed",
        "missing",
    ]
    for model in models:
        for o in choices:
            c = data["cells"][model][o]
            t = c["change"]
            for k, g, l in [
                ("useful", t["correct_added"], t["correct_lost"]),
                ("error", t["errors_added"], t["errors_removed"]),
                (
                    "coverage",
                    t["correct_added"] + t["errors_added"],
                    t["correct_lost"] + t["errors_removed"],
                ),
            ]:
                e = c["effects"][k]
                yield [
                    model,
                    o,
                    o != "original",
                    k,
                    e["pp"],
                    *e["nominal"],
                    *e.get("adjusted", [None, None]),
                    e["sparse"],
                    e["constant"],
                    g,
                    l,
                    t["p"] if k == "useful" else None,
                    *c["radii"],
                ]


if __name__ == "__main__":
    export("screens.csv", screens())
    export("transitions.csv", changes())
