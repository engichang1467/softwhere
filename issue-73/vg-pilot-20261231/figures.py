"""Draw only public aggregate results. Never reads the private pilot."""

import json
from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter, FuncFormatter
from matplotlib.patches import Rectangle

root = Path(__file__).resolve().parent


def data(name):
    return json.loads((root / (name + ".json")).read_bytes())


h = data("power")
ink, sea, leaf, gray, line, sky, green, blush, orange = (
    "#122F48",
    "#007869",
    "#195AA2",
    "#4A6073",
    "#DFE9EF",
    "#EBF3FA",
    "#E6F4EF",
    "#FFF1E7",
    "#B6441C",
)
mpl.rcParams.update(
    {
        "text.parse_math": False,
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": line,
        "axes.labelcolor": ink,
        "xtick.color": gray,
        "ytick.color": gray,
        "text.color": ink,
    }
)


def label(f, x, y, s, size=11.6, c=ink, bold=False, align="left"):
    f.text(x, y, s, fontsize=size, color=c, ha=align, weight="bold" if bold else "normal", va="center")


def bar(f, x, y, w, t, c):
    f.patches.append(Rectangle((x, y), w, t, color=c, transform=f.transFigure, lw=0))


def start(i, section, title, sub):
    f = plt.figure(figsize=(13, 7.5), facecolor="white")
    bar(f, 0.047, 0.92, 0.023, 0.014, sea)
    label(f, 0.081, 0.927, "SOFTWHERE     /     PR 108     /     " + section, 11.2, sea, True)
    label(f, 0.95, 0.927, f"{i:02d}   /   06", 11, gray, True, "right")
    label(f, 0.047, 0.857, title, 22.4, ink, True)
    label(f, 0.047, 0.789, sub, 12.15, gray)
    return f


def finish(f, name, conclusion, source):
    label(f, 0.047, 0.114, conclusion, 11.8, ink, True)
    label(f, 0.047, 0.046, source, 10.5, gray)
    f.savefig(root / (name + ".png"), dpi=134)
    plt.close(f)


def style(ax, dim):
    ax.set_axisbelow(True)
    ax.grid(axis=dim, color=line, lw=0.85)
    ax.tick_params(length=0, pad=7)
    ax.spines["left"].set_visible(False)


def blocks(x, _):
    return f"{x:,.0f}"


f = start(
    1,
    "READER POWER",
    "Only 12,000 blocks clear the adjusted 80% floor",
    "Each grid point uses the weakest of 12 synthetic settings for a +1 percentage point gain on all four comparisons.",
)
rows = h["grid"]
x = [i["blocks"] for i in rows]
ax = f.add_axes([0.098, 0.245, 0.54, 0.454])
style(ax, "y")
ax.set_ylim(0.24, 0.90)
ax.set_xlim(7720, 12260)
ax.set_xticks(x[::2])
ax.xaxis.set_major_formatter(FuncFormatter(blocks))
ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
ax.set_xlabel("Independent donor blocks", labelpad=11)
ax.axhline(0.8, color=orange, ls="--", lw=1.2)
ax.text(7800, 0.808, "80% target", color=orange, fontsize=10)
ax.scatter(
    x,
    [r["bet"]["point"] for r in rows],
    s=47,
    fc="white",
    ec=leaf,
    lw=1.7,
    label="Point floor",
    zorder=4,
)
ax.scatter(x, [r["bet"]["floor"] for r in rows], s=31, color=sea, label="Adjusted lower floor", zorder=5)
ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=11, handletextpad=0.35)
bar(f, 0.67, 0.236, 0.28, 0.47, green)
label(f, 0.688, 0.659, "DECISION BOUNDARY", 10.8, sea, True)
for j, row in enumerate(rows[-2:]):
    y = 0.57 - 0.179 * j
    label(f, 0.688, y, f"{row['blocks']:,} blocks", 12, ink, True)
    label(f, 0.688, y - 0.066, f"{row['bet']['floor']:.2%}", 18, orange if j == 0 else sea, True)
    label(f, 0.688, y - 0.124, f"Point floor   {row['bet']['point']:.2%}", 10.4, gray)
finish(
    f,
    "01-refined-grid",
    "At 11,500 the point estimate passes, but its uncertainty-adjusted lower bound falls short.",
    "Seed 45  /  200,000 cohorts per setting  /  432 marginal lower limits  /  A grid crossing does not identify the exact minimum.",
)

f = start(
    2,
    "FALSE APPROVALS",
    "The fixed betting rule clears all 8,577 checks",
    "Each true-null marginal and each null-bearing joint test is counted. The target is a one-sided 5% false-positive rate.",
)
ax = f.add_axes([0.242, 0.315, 0.644, 0.355])
style(ax, "x")
ax.set_xlim(-0.002, 0.081)
ax.set_ylim(2.6, -0.57)
ax.set_xticks(np.arange(0, 0.081, 0.01))
ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
ax.set_yticks([0, 1, 2], ["Block normal", "Mixture betting", "Hoeffding"])
ax.axvline(0.05, ls=(0, (4, 3)), c=gray)
for i, (meth, c) in enumerate([("normal", orange), ("bet", sea), ("hoeffding", leaf)]):
    v = h["calibration"][meth]["worst"]
    ax.plot([v["lower"], v["upper"]], [i, i], c=c, lw=3)
    ax.scatter([v["observed"]], [i], s=65, c=c, zorder=4)
    ax.text(v["upper"] + 0.002, i, f"{v['observed']:.3%}", va="center", color=c, weight="bold")
ax.set_xlabel("Largest simulated rejection rate and adjusted limits", labelpad=10)
label(f, 0.048, 0.194, "Worst upper limit for betting", 12, gray, True)
label(f, 0.358, 0.194, f"{h['calibration']['bet']['worst']['upper']:.3%}", 15, sea, True)
label(f, 0.54, 0.194, "Joint decisions only", 12, gray, True)
label(f, 0.783, 0.194, f"{h['calibration']['bet']['worst_joint']['upper']:.3%}", 15, sea, True)
finish(
    f,
    "02-false-approvals",
    "The normal approximation still had 37 violations. Hoeffding had no joint successes on the validation grid.",
    "Seed 44  /  20,000 cohorts per setting  /  One-sided limits account for all 8,577 checks separately by direction and method.",
)
q = data("qualification")
r = data("residual")
p = q["supply"]
agree = q["agreement"]
models = q["models"]
assert not any(q[k] for k in ("training", "scientific_release", "enrollment"))
assert q["method"] == "automated_proxy_only" and q["pixels"]["retrieved"] == 796
f = start(
    3,
    "VISUAL GENOME   /   DRAW",
    "A fixed sample with no replacements",
    "The unit is a reciprocal pair of training photographs. All 400 pairs stay in the denominator, including identity quarantines.",
)
for j, (v, t, e) in enumerate(
    [
        ("17,514", "Candidate blocks", "Verified PR 107 frame"),
        ("400", "Selected blocks", "Without replacement"),
        ("800", "Photographs", "Retired permanently"),
        ("1,600", "Expressions", "Two per photograph"),
    ]
):
    x = 0.048 + j * 0.23
    bar(f, x, 0.505, 0.212, 0.2, green if j == 1 else sky)
    label(f, x + 0.013, 0.651, v, 20, sea if j == 1 else leaf, True)
    label(f, x + 0.013, 0.587, t, 12.3, ink, True)
    label(f, x + 0.013, 0.539, e, 10.5, gray)
label(f, 0.048, 0.432, "Before either detector saw its unmarked images", 13, ink, True)
for j, (val, msg) in enumerate(
    [
        ("796", "Training photos passed the retrieval, dimensions and orientation checks."),
        ("4", "Repeated original identities were quarantined before access."),
        ("3,888", "Earlier RefCLEF images were checked for overlap with the available pilot pixels."),
    ]
):
    y = 0.359 - 0.078 * j
    label(f, 0.048, y, val, 15, orange if j == 1 else sea, True)
    label(f, 0.15, y, msg, 11.65, gray)
finish(
    f,
    "03-draw",
    "No matches were detected within the 796 or against this RefCLEF archive. Historical coverage is incomplete.",
    "No protected RefCLEF photo was allocated. Identity clearance and transfer to new data remain unresolved.",
)
f = start(
    4,
    "BLIND LOCALIZATION",
    "How often did a detector find the assigned region?",
    "One phrase and one unmarked photo per call. Two complete prediction logs were locked before comparison to reference boxes.",
)
ax = f.add_axes([0.284, 0.284, 0.592, 0.369])
style(ax, "x")
ax.set_ylim(1.53, -0.54)
ax.set_xlim(0, 1.017)
ax.set_xticks(np.arange(0, 1.01, 0.2))
ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
ax.set_yticks([0, 1], ["Grounding DINO Tiny", "OWLv2 Base Ensemble"])
for key, offset, c, t in [
    ("correct", -0.155, sea, "Assigned region"),
    ("wrong_target", 0.155, orange, "Other region"),
]:
    vals = [models[name][key] for name in ("dino", "owl")]
    ys = np.arange(2) + offset
    ax.barh(ys, np.array(vals) / 1600, height=0.247, color=c, label=t)
    for y, val in zip(ys, vals, strict=True):
        ax.text(
            val / 1600 + 0.013,
            y,
            f"{val:,}   ({val / 1600:.2%})",
            va="center",
            color=c,
            weight="bold",
            fontsize=11,
        )
ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.015), frameon=False)
ax.set_xlabel("Share of all 1,600 scheduled expressions", labelpad=9)
label(f, 0.048, 0.182, "Both detectors hit the assigned region", 12.5, ink, True)
label(f, 0.50, 0.182, f"{agree['both_hit']:,} / 1,600   ({agree['both_hit'] / 1600:.2%})", 14, sea, True)
finish(
    f,
    "04-localization",
    "Hits need IoU ≥ 0.50 and strictly higher overlap than the competing target. Missing predictions stay in the denominator.",
    "These are frozen detector diagnostics. The pilot did not run a SoftWhere reader, estimate human agreement or update a model.",
)
f = start(
    5,
    "PAIR SURVIVAL",
    "A block needs eight successful localizations",
    "Two detectors × two expressions × two photos. Even one definite miss rules out a block under the registered proxy.",
)
items = [
    ("Blocks drawn", 400),
    ("All detector results available", agree["fully_observed"]),
    ("DINO alone hits all four", models["dino"]["all_four"]),
    ("OWLv2 alone hits all four", models["owl"]["all_four"]),
    ("Both hit all four", agree["both_models_four"]),
    ("Automated passes", p["confirmed"]),
]
ax = f.add_axes([0.34, 0.256, 0.526, 0.445])
style(ax, "x")
ax.set_xlim(0, 438)
ax.set_ylim(len(items) - 0.47, -0.52)
ax.set_yticks(range(len(items)), [k for k, _ in items])
ax.set_xticks([0, 100, 200, 300, 400])
ax.axvline(299, color=orange, lw=1.4, ls="--")
for i, (_, v) in enumerate(items):
    ax.barh(i, v, height=0.55, color=gray if i <= 1 else leaf if i <= 3 else sea)
    ax.text(v + 7, i, str(v), va="center", weight="bold", fontsize=12)
ax.set_xlabel("Blocks out of 400", labelpad=10)
label(
    f,
    0.048,
    0.182,
    "Dashed line   /   299 passing blocks required before additional reserves.",
    11.5,
    orange,
    True,
)
finish(
    f,
    "05-survival",
    f"{p['confirmed']} automated passes, {p['failed']} definite machine-rule failures, {p['unresolved']} unresolved. All 400 drawn blocks are retired.",
    "Detector-specific rows are separate views of the same sample. A failed machine check cannot establish annotation invalidity.",
)
f = start(
    6,
    "RESIDUAL INVENTORY",
    "What could remain after retiring the pilot?",
    "One-sided 95% lower bound for remaining blocks under the fixed automated rule. The 400 sampled blocks never return.",
)
ax = f.add_axes([0.114, 0.256, 0.51, 0.441])
style(ax, "y")
ax.set_ylim(-550, 18000)
ax.set_xlim(-10, 411)
ax.set_xticks([0, 100, 200, 300, 400])
ax.yaxis.set_major_formatter(FuncFormatter(blocks))
ax.axhline(12128, c=orange, ls=(0, (5, 3)))
ax.plot(np.arange(401), r["lower"], c=leaf, lw=2.2)
ax.scatter([299], [r["lower"][299]], s=63, color=orange, zorder=5)
ax.scatter([p["confirmed"]], [p["conservative_lower"]], s=63, color=sea, zorder=5)
ax.annotate(
    "299 needed",
    (299, 12130),
    xytext=(155, 14100),
    arrowprops={"arrowstyle": "->", "color": orange},
    color=orange,
    weight="bold",
)
ax.set_ylabel("Remaining usable blocks", labelpad=8)
ax.set_xlabel("Automated passes out of 400", labelpad=10)
bar(f, 0.665, 0.256, 0.283, 0.44, sky)
for j, (name, value) in enumerate(
    [
        ("Confirmed only", p["conservative_lower"]),
        ("All unresolved pass", p["optimistic_lower"]),
        ("Reader + menu target", 12128),
    ]
):
    y = 0.638 - j * 0.134
    label(f, 0.686, y, name, 11.7, gray)
    label(f, 0.686, y - 0.06, f"{value:,}", 17, sea if j != 2 else orange, True)
finish(
    f,
    "06-residual",
    "Even the optimistic lower-bound sensitivity must clear 12,128 blocks before any additional deductions.",
    "Capacity applies only to the frozen automated predicate. Unchecked history, data rights and future reserves prevent release.",
)
