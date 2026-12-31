"""Build public tables using only audit.json. Protected ranges use separate endpoints."""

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


def coverage():
    yield [
        "model",
        "retained",
        "n",
        "valid",
        "eligible",
        "eligible_correct",
        "matched_count",
        "fixed_tp",
        "fixed_fp",
        "scale_tp",
        "scale_fp",
        "global_tp",
        "global_fp",
        "ceiling_tp",
        "fixed_precision",
        "scale_precision",
        "global_precision",
        "coverage",
        "scale_yield",
        "global_yield",
        "precision_change_pp",
        "yield_change_pp",
        "nominal_lower_pp",
        "nominal_upper_pp",
        "adjusted_lower_pp",
        "adjusted_upper_pp",
        "common",
        "scale_only_correct",
        "scale_only_error",
        "global_only_correct",
        "global_only_error",
        "retained_errors",
        "revoked_errors",
        "added_errors",
        "correct_gained",
        "correct_lost",
        "fractional_boundary",
        "sparse",
        "constant",
    ]
    for m in models:
        for o in choices:
            d = data["cells"][m][o]
            f, s, g, h = (d[v] for v in ("fixed", "scale", "equal", "movement"))
            k = s["tp"] + s["fp"]
            yield [
                m,
                o,
                n,
                d["valid"],
                d["eligible"],
                d["eligible_correct"],
                k,
                f["tp"],
                f["fp"],
                s["tp"],
                s["fp"],
                g["tp"],
                g["fp"],
                g["tp_ceiling"],
                f["tp"] / (f["tp"] + f["fp"]),
                s["tp"] / k,
                g["tp"] / k,
                k / n,
                s["tp"] / n,
                g["tp"] / n,
                g["precision_pp"],
                g["yield_pp"],
                *g["nominal"],
                *g.get("adjusted", [None, None]),
                g["common"],
                g["scale_only_correct"],
                g["scale_only_error"],
                g["global_only_correct"],
                g["global_only_error"],
                h["errors_retained"],
                h["errors_removed"],
                h["errors_added"],
                h["correct_added"],
                h["correct_lost"],
                g["fractional"],
                g["sparse"],
                g["constant"],
            ]


def ranges(row, tag):
    s = row["scale"]
    p = row["probes"][tag]

    def removed(k):
        if k in p:
            return (s[k] - p[k],) * 2
        return p[k + "_removed"]

    lt, ut = removed("tp")
    lf, uf = removed("fp")
    a, b = s["tp"] - ut, s["tp"] - lt
    x, y = s["fp"] - uf, s["fp"] - lf
    return [
        lt,
        ut,
        lf,
        uf,
        a,
        b,
        x,
        y,
        lt / s["tp"],
        ut / s["tp"],
        lf / s["fp"],
        uf / s["fp"],
        a / (a + y),
        b / (b + x),
        a / n,
        b / n,
        (a + x) / n,
        (b + y) / n,
    ]


def vetoes():
    labels = [
        "correct_lost",
        "errors_removed",
        "tp",
        "fp",
        "tp_removed_fraction",
        "fp_removed_fraction",
        "precision",
        "useful_yield",
        "coverage",
    ]
    yield [
        "model",
        "retained",
        "probe",
        "protected",
        *[name + "_" + side for name in labels for side in ("min", "max")],
        "cap_precision_lb",
        "cap_coverage_lb",
    ]
    for m in models:
        for o in choices:
            d = data["cells"][m][o]
            for tag in ("cap", "inside", "long_box"):
                p = d["probes"][tag]
                yield [
                    m,
                    o,
                    tag,
                    "tp_removed" in p,
                    *ranges(d, tag),
                    p.get("precision_lb"),
                    p.get("coverage_lb"),
                ]


if __name__ == "__main__":
    export("coverage.csv", coverage())
    export("vetoes.csv", vetoes())
