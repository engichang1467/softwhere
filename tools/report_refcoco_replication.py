"""Publish aggregate tables and a figure locally, without model or dataset access.

python -m tools.report_refcoco_replication --audit verified.json --output report
python -m tools.report_refcoco_replication --replot report/aggregate.json --output copy

The input is the full audit_refcoco_replication result at update 128. Replot
only reproduces the arithmetic and figure from its public scalar subset.
Neither mode authenticates private observations. CUDA tables are from
https://github.com/engichang1467/softwhere/blob/129622197be88a2508ed7be2cde5906f4a9ce914/docs/textaware-refcoco-pilot.md
Accuracy is percent, differences are percentage points. Each expression pair
has two recipients. Average within photo before averaging over photographs.
Paired intervals apply within a platform and seed. No hardware contrast.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

REFERENCE = Path(__file__).resolve().parents[1] / "docs/snapshots/1296221/textaware-refcoco-pilot.md"
TABLE_SHA = "b90de9b7f76a267d357c68307d0e38a766f3844f08f2a2fbe32e45a46d7273ec"
AUDIT = "363db62b2077d500db8fd3f08950192fd0b721093b03ddeff7c42e40fdd5b08d"
SCOPE = dict(study="independent_tpu_replication", status="verified_full", split="development",
             limit=None, update=128, budget=72, audit=AUDIT, official_cuda_rows=False,
             checkpoint_bytes_verified=True, paired_only=True, images=1538, pairs=5068,
             recipients=10136, rows=506800, tags=10, conditions=5,
             bootstrap=dict(draws=20000, seed=42, family=4, unit="image", adjustment="per connector"))
SEEDS = ("42", "43")
TAGS = tuple(f"{seed}-{arm}" for seed in SEEDS for arm in "ACXBD")
CONDITIONS = ("matched", "swapped", "matched_raster", "swapped_raster", "text_only")
EFFECTS = tuple(f"{s}/{test}" for pair in (("C-A", "C-swap"), ("D-B", "D-swap"))
                for s in SEEDS for test in pair)
LIMITS = ("delta_pp", "lo95_pp", "hi95_pp", "lo9875_pp", "hi9875_pp")
CONTROLS = ("donor_swap_pp", "C_minus_X_swap_pp", "C_raster_swap_pp")
FLAGS = ("reuse_vision", "scalar_shadow", "parallel_score")
PLATFORMS = ("cuda_reported", "tpu_measured")


def _require(ok):
    if not ok:
        raise ValueError("Incomplete or inconsistent development aggregates")


def _object(items):
    row = dict(items)
    _require(len(row) == len(items))
    return row


def _number(value, low=-100, high=100):
    _require(type(value) in (int, float) and math.isfinite(value) and low <= value <= high)
    return value


def _cuda(path):
    """Pin the three tables only. Contrasts were rounded independently of means."""
    section = path.read_text(encoding="utf-8").split("## Development evaluation at update 128\n", 1)[1]
    lines = [s for s in section.split("\n## Mechanism", 1)[0].splitlines() if s.startswith("| ")]
    _require(hashlib.sha256("\n".join(lines).encode()).hexdigest() == TABLE_SHA)
    accuracy, effects, controls = {}, {}, {}
    for line in lines:
        cells = [v.strip() for v in line.strip("|").replace("−", "-").replace("*", "").replace(chr(96), "").split("|")]
        if cells[0] in TAGS:
            accuracy[cells[0]] = dict(zip(CONDITIONS, (float(v.strip("%")) for v in
                [cells[3], cells[4], *cells[5].split(" / "), cells[6]]), strict=True))
        elif cells[1] in EFFECTS:
            effects[cells[1]] = [float(cells[2]), *json.loads(cells[3].replace("+", "")),
                                 *json.loads(cells[4].replace("+", ""))]
        elif cells[0] in SEEDS:
            controls[cells[0]] = dict(zip(CONTROLS, (float(v.removesuffix(" pp")) for v in cells[1:]), strict=True))
    return dict(accuracy=accuracy, effects=effects, controls=controls)


def _check_table(table, tolerance):
    means, effects, controls = (table[k] for k in ("accuracy", "effects", "controls"))
    _require(set(means) == set(TAGS) and set(effects) == set(EFFECTS) and set(controls) == set(SEEDS))
    for tag, row in means.items():
        _require(set(row) == set(CONDITIONS))
        for v in row.values():
            _number(v, 0)
        if tag[-1] in "AB":
            _require(row["matched"] == row["swapped"] and row["matched_raster"] == row["swapped_raster"])
    for key, values in effects.items():
        seed, contrast = key.split("/")
        arm, other = contrast.split("-")
        own = means[f"{seed}-{arm}"]
        base = own["swapped"] if other == "swap" else means[f"{seed}-{other}"]["matched"]
        delta, lo, hi, low, high = map(_number, values)
        _require(low <= lo <= hi <= high and abs(delta - (own["matched"]-base)) <= tolerance)
    for seed, row in controls.items():
        x, c = means[seed+"-X"], means[seed+"-C"]
        diff = x["matched"] - x["swapped"]
        expected = (diff, c["matched"]-c["swapped"]-diff, c["matched_raster"]-c["swapped_raster"])
        _require(set(row) == set(CONTROLS))
        for key, v in zip(CONTROLS, expected, strict=True):
            _require(abs(_number(row[key], -200, 200)-v) <= tolerance)


def _aggregate(data, replot=False):
    """Copy only fixed keys and validated numbers into the public replay input."""
    _require(json.dumps({k: data[k] for k in SCOPE}, sort_keys=True) == json.dumps(SCOPE, sort_keys=True))
    if not replot:
        for name in ("checkpoints", "row_sha256"):
            pins = data[name]
            _require(set(pins) == set(TAGS) and len(set(pins.values())) == 10 and
                     all(re.fullmatch("[0-9a-f]{64}", h) for h in pins.values()))
    else:
        _require(data["cuda_table_sha256"] == TABLE_SHA)
    _require(set(data["means"]) == set(TAGS) and set(data["protocols"]) == {"mlp", "gated"})
    result = dict(SCOPE, cuda_table_sha256=TABLE_SHA, means={}, protocols={}, scalar_shadow={},
                  controls=data["controls"], independent_row_pins=data["independent_row_pins"])
    _require(type(result["independent_row_pins"]) is bool)
    for name, keys in (("contrasts", EFFECTS[:4]), ("gated_contrasts", EFFECTS[4:])):
        _require(set(data[name]) == set(keys))
        result[name] = {}
        for key in keys:
            row = data[name][key]
            _require(len(row["ci95_pp"]) == len(row["adjusted_pp"]) == 2)
            result[name][key] = {k: row[k] for k in ("delta_pp", "ci95_pp", "adjusted_pp")}
    _require(data["primary_positive"] is all(row["adjusted_pp"][0] > 0 for row in result["contrasts"].values()))
    result["primary_positive"] = data["primary_positive"]
    for family, p in data["protocols"].items():
        _require(all(type(p[k]) is bool for k in FLAGS) and type(p["batch_size"]) is int and p["batch_size"] > 0
                 and type(p["prompt_width"]) is int and p["prompt_width"] == 128)
        result["protocols"][family] = {k: p[k] for k in (*FLAGS, "batch_size", "prompt_width")}
    for tag in TAGS:
        row = data["means"][tag]
        _require(set(row) == set(CONDITIONS))
        result["means"][tag] = {k: {"correct": _number(row[k]["correct"], 0, 1)} for k in CONDITIONS}
        if result["protocols"]["gated" if tag[-1] in "BD" else "mlp"]["scalar_shadow"]:
            shadows = data["scalar_shadow"][tag]
            _require(set(shadows) == {"matched", "swapped"})
            for entry in shadows.values():
                names = ("recipients", "tokens", "box", "correct")
                _require(set(entry) == {*names, "abs_iou"} and all(type(entry[k]) is int for k in names)
                         and 0 <= entry["correct"] <= entry["box"] <= entry["tokens"] <= entry["recipients"] == 8)
                _number(entry["abs_iou"], 0, entry["box"])
            result["scalar_shadow"][tag] = shadows
    _require(set(result["scalar_shadow"]) == set(data["scalar_shadow"]))
    return result


def _tpu(data):
    accuracy = {tag: {k: 100*row[k]["correct"] for k in CONDITIONS} for tag, row in data["means"].items()}
    effects = {k: [row["delta_pp"], *row["ci95_pp"], *row["adjusted_pp"]]
               for k, row in (data["contrasts"] | data["gated_contrasts"]).items()}
    return dict(accuracy=accuracy, effects=effects, controls=data["controls"])


def _tables(out, tables, data):
    flat = {"panel/"+k: SCOPE[k] for k in ("images", "pairs", "recipients", "rows", "update", "budget")}
    flat.update({"panel/draws": 20000, "panel/bootstrap_seed": 42, "panel/tests_per_connector": 4})
    flat["tpu_measured/primary_positive"] = int(data["primary_positive"])
    flat["tpu_measured/independent_row_pins"] = int(data["independent_row_pins"])
    for name, p in data["protocols"].items():
        flat.update({f"tpu_measured/{name}/{k}": int(v) for k, v in p.items()})
    for section, ids, cols in (("effects", EFFECTS, LIMITS), ("accuracy", TAGS, CONDITIONS),
                               ("controls", SEEDS, CONTROLS)):
        with (out/(section+".csv")).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            group = {"effects": "contrast", "accuracy": "arm", "controls": "control_group"}[section]
            labels = [k+"_pct" if section == "accuracy" else k for k in cols]
            writer.writerow(["source", "seed", group, *labels])
            for source, table in tables.items():
                for key in ids:
                    row = table[section][key]
                    values = row if section == "effects" else [row[k] for k in cols]
                    writer.writerow([source, key[:2], key[3:] or "donor_raster", *values])
                    flat.update({f"{source}/{section}/{key}/{k}": v for k, v in zip(labels, values, strict=True)})
    with (out/"shadow.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        fields = ("recipients", "tokens", "box", "correct", "abs_iou")
        labels = ("recipients", "sequence_disagreements", "box_disagreements", "correctness_disagreements",
                  "sum_abs_iou")
        writer.writerow(["seed", "arm", "condition", *labels])
        for tag in TAGS:
            if tag in data["scalar_shadow"]:
                for k in ("matched", "swapped"):
                    row = data["scalar_shadow"][tag][k]
                    writer.writerow([tag[:2], tag[-1], k, *(row[f] for f in fields)])
                    for name, f in zip(labels, fields, strict=True):
                        flat[f"tpu_measured/shadow/{tag}/{k}/{name}"] = row[f]
    entries = [r for t in data["scalar_shadow"].values() for r in t.values()]
    flat["tpu_measured/shadow/fits"] = len(entries)//2
    if entries:
        for name, k in zip(labels, fields, strict=True):
            total = math.fsum if k == "abs_iou" else sum
            flat["tpu_measured/shadow/all/"+name] = total(r[k] for r in entries)
    return flat


def _figure(out, tables, data):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    ink, muted = "#142e42", "#40596d"
    fig = Figure(figsize=(16, 10), facecolor="white")

    def label(x, y, text, size=11, color=ink, bold=False, **kw):
        fig.text(x, y, text, color=color, fontsize=size, weight="bold" if bold else "normal", **kw)

    label(.035, .95, "RefCOCO grounding after 128 updates", 23, bold=True)
    label(.965, .952, "Independent method replication", 14, muted, ha="right")
    label(.035, .913, "Paired development only    /    K72    /    1,538 photos    /    5,068 pairs    /    "
                       "10,136 recipient expressions    /    Accuracy at IoU ≥ 0.5", 13, muted)
    label(.035, .869, "Matched accuracy differences (pp)", 13, bold=True)
    label(.325, .869, "Thick   95% CI     •     Thin and brackets   Bonferroni 98.75% CI     •     "
                      "20,000 paired photo draws, four tests per connector", 11, muted)
    label(.035, .818, "Seed and contrast", 12, muted, bold=True)
    label(.035, .713, "MLP", 10, muted, bold=True)
    label(.035, .501, "Gated", 10, muted, bold=True)
    extent = 1.09 * max(abs(x) for table in tables.values() for v in table["effects"].values() for x in v)
    names = ("CUDA   /   #68 reported", "TPU   /   independent measurement")
    for col, (table, name, color) in enumerate(zip(tables.values(), names, ("#3458a4", "#007565"), strict=True)):
        x = .177 + col*.409
        label(x, .818, name, 13, color, bold=True)
        ax = fig.add_axes((x, .383, .222, .42))
        ax.set(xlim=(-extent, extent), ylim=(7.97, -.65), yticks=[])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
        ax.tick_params(axis="x", colors=muted, length=0, labelsize=10)
        ax.grid(axis="x", color="#e2e9ee", lw=.8)
        ax.axvline(0, color=muted, lw=1)
        ax.spines[:].set_visible(False)
        for i, key in enumerate(EFFECTS):
            pos = i + .34*(i >= 4)
            if not i % 2:
                ax.axhspan(pos-.44, pos+.44, color="#f1f6f9", zorder=-1)
            delta, lo, hi, left, right = table["effects"][key]
            ax.plot([left, right], [pos]*2, lw=1.4, color=color, marker="|", markersize=9)
            ax.plot([lo, hi], [pos]*2, lw=5, color=color, solid_capstyle="round")
            ax.plot(delta, pos, "o", markersize=7, color=color, markeredgecolor="white", markeredgewidth=1.3)
            ax.text(1.04, pos, f"{delta:+.2f}  [{left:+.2f}, {right:+.2f}]", color=ink, va="center",
                    transform=ax.get_yaxis_transform(), fontsize=10, family="DejaVu Sans Mono")
            if col == 0:
                arm = key[3:].replace("-", " − ")
                ax.text(-.04, pos, key[:2]+"     "+arm, color=ink, fontsize=11, ha="right",
                        va="center", transform=ax.get_yaxis_transform())
    label(.035, .322, "Donor and raster controls (pp)    /    Gated accuracy with and without the image (%)",
          13, bold=True)
    xs = (.265, .414, .555, .712, .882)
    for x, title in zip(xs, ("X swap", "C swap − X swap", "C raster swap", "B matched / text", "D matched / text")):
        label(x, .289, title, color=muted, bold=True, ha="center")
    for j, table in enumerate(tables.values()):
        for i, seed in enumerate(SEEDS):
            y = .259 - (2*j+i)*.031
            label(.035, y, ("CUDA reported" if j == 0 else "TPU measured")+"    "+seed, bold=True)
            vals = [f"{table['controls'][seed][k]:+.2f}" for k in CONTROLS]
            for arm in "BD":
                row = table["accuracy"][seed+"-"+arm]
                vals.append(f"{row['matched']:.2f} / {row['text_only']:.2f}")
            for x, val in zip(xs, vals, strict=True):
                label(x, y, val, ha="center")
    rows = [row for tag in data["scalar_shadow"].values() for row in tag.values()]
    check = "No scalar comparison recorded." if not rows else (
        f"{len(rows)//2} of 10 fits, first pair per rank, matched and swapped. "
        f"{sum(v['recipients'] for v in rows)} comparisons, {sum(v['tokens'] for v in rows)} sequence and "
        f"{sum(v['correct'] for v in rows)} correctness disagreements.")
    label(.035, .116, "TPU fixed-width vs scalar decoding   /   "+check, 10.5, bold=True)
    label(.035, .083, "Swap means matched minus swapped on the same recipient. A and B use image-only selection. "
                       "C and D use the recipient expression. X trained with donor expressions.", 10.5, muted)
    label(.035, .051, "Seeds stay separate. CUDA estimates use the published rounding. Training precision and "
                       "decoding differ across studies, so the intervals cannot identify a hardware effect.",
          10.5, muted)
    label(.035, .020, "The gated text-only control retains a learned feed-forward path. A D − B gain alone "
                       "cannot establish a visual routing benefit. This comparison excludes official splits.",
          10.5, muted)
    fig.savefig(out/"comparison.png", dpi=160, metadata={"Software": "SoftWhere"})
    fig.savefig(out/"comparison.pdf", metadata={"CreationDate": None, "Creator": "SoftWhere"})


def report(source, output, *, replot=False, reference=REFERENCE):
    """Validate the aggregate before writing. Require a new destination."""
    source, output = Path(source), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError("Output directory already exists")
    data = _aggregate(json.loads(source.read_bytes(), object_pairs_hook=_object), replot)
    tables = dict(zip(PLATFORMS, (_cuda(Path(reference)), _tpu(data)), strict=True))
    _check_table(tables["cuda_reported"], .0250001)  # up to four rounded means and one rounded contrast
    _check_table(tables["tpu_measured"], 1e-9)
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent, prefix=".comparison-") as work:
        out = Path(work)/"report"
        out.mkdir()
        scalars = _tables(out, tables, data)
        for name, obj in (("summary", scalars), ("aggregate", data)):
            (out/(name+".json")).write_text(json.dumps(obj, sort_keys=True, allow_nan=False, indent=2)+"\n")
        _figure(out, tables, data)
        if output.exists() or output.is_symlink():
            raise FileExistsError("Output directory already exists")
        out.rename(output)
    return scalars


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--audit", type=Path, help="Full audit_refcoco_replication JSON")
    src.add_argument("--replot", type=Path, help="Published aggregate.json for rendering only")
    parser.add_argument("--output", required=True, type=Path, help="Fresh report directory")
    parser.add_argument("--reference", type=Path, default=REFERENCE, help="Pinned #68 Markdown tables")
    args = parser.parse_args(argv)
    try:
        report(args.audit or args.replot, args.output, replot=args.replot is not None, reference=args.reference)
    except (KeyError, IndexError, ValueError, TypeError, ArithmeticError, OSError):
        parser.error("Invalid full-development aggregate, reference tables or output destination")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
