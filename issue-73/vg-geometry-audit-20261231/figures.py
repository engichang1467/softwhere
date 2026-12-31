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


h = data("study")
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
    label(f, 0.081, 0.927, "SOFTWHERE     /     PR 109     /     " + section, 11.2, sea, True)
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


D, O = [h["secondary"][n] for n in ("dino", "owl")]


def box(f, x, y, w, h, color):
    f.patches.append(Rectangle((x, y), w, h, color=color, transform=f.transFigure, lw=0, zorder=-2))


def tag(f, x, y, t, c):
    bar(f, x, y - 0.007, 0.013, 0.014, c)
    label(f, x + 0.021, y, t, 11.9, c, True)


def plot_header(f):
    tag(f, 0.062, 0.707, "Grounding DINO", sea)
    tag(f, 0.285, 0.707, "OWLv2", leaf)


f = start(
    1,
    "PAIRED TESTS",
    "Pairing matters even when exact boxes miss",
    "Net advantage in percentage points. Each panel has its own scale. Thin bars are multiplicity-adjusted intervals.",
)
for u, (key, title, high, delta) in enumerate(
    [
        ("D", "Assignment wins minus losses", 108, 20),
        ("G", "Center advantage minus strict advantage", 39, 10),
    ]
):
    left = 0.061 + 0.471 * u
    label(f, left, 0.685, title, 13, ink, True)
    ax = f.add_axes([left, 0.268, 0.401, 0.270])
    style(ax, "x")
    ax.set_xlim(0, high)
    ax.set_xticks(range(0, high, delta))
    ax.set_yticks([])
    ax.set_ylim(-0.6, 1.6)
    for j, (name, k, c) in enumerate([("Grounding DINO", "dino", sea), ("OWLv2", "owl", leaf)]):
        m, l, r, a, b = h["primary"][k + "_" + key][:5]
        y = 1 - j
        ax.text(0, y + 0.22, name, fontsize=11.5, color=c, weight="bold")
        ax.hlines(y, a, b, color=c, lw=1.9)
        ax.vlines([a, b], y - 0.056, y + 0.056, color=c, lw=1.6)
        ax.hlines(y, l, r, color=c, lw=5)
        ax.scatter([m], [y], s=74, zorder=4, fc=c, ec="white", lw=1.2)
        ax.text(
            high,
            y + 0.22,
            f"+{m:.1f}   [{a:.1f}, {b:.1f}]",
            ha="right",
            fontsize=11.6,
            color=ink,
            weight="bold",
        )
    ax.set_xlabel("Percentage points", labelpad=9)
finish(
    f,
    "01-assignment-gap",
    "All four adjusted intervals exclude zero. Neither endpoint measures human semantic accuracy.",
    "400 donor blocks resampled together 50,000 times   /   Thick bars 95%    +    thin bars 98.75%    /    Seed 109",
)

f = start(
    2,
    "DISCRIMINATION",
    "One good match can carry a photo",
    "The two assignments use the same recorded boxes. Requiring a win on both requests is a stronger diagnostic.",
)
plot_header(f)


def pairbar(ax, labels, rows, limit=100):
    style(ax, "x")
    ax.set_xlim(0, limit)
    ax.set_yticks(range(len(labels)), labels, fontsize=12)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(100, 0))
    for j, c in enumerate([sea, leaf]):
        x = [r[j] for r in rows]
        y = np.arange(len(labels)) - 0.172 + 0.344 * j
        ax.barh(y, x, height=0.267, color=c)
        for k, z in enumerate(x):
            ax.text(z + 1, y[k], f"{z:.1f}%", color=c, va="center", fontsize=11.5, weight="bold")


pairbar(
    f.add_axes([0.302, 0.24, 0.626, 0.392]),
    [
        "Each request favors its box",
        "Both requests favor theirs",
        "Center in assigned box",
        "Strict hit on assigned box",
    ],
    [
        (D["preference"], O["preference"]),
        (D["dual_preference"], O["dual_preference"]),
        (D["center"], O["center"]),
        (565 / 16, 530 / 16),
    ],
)
finish(
    f,
    "02-both-requests",
    "Both predictions favored their respective targets in 55.5% and 60.4% of photographs.",
    "Per-request rates use 1,600 slots. The dual preference rate uses 800 photos. Missing slots contribute zero.",
)

f = start(
    3,
    "GEOMETRY",
    "Most misses cannot be fixed by moving the box",
    "Keep each predicted width and height. Even with perfect translation, most missed boxes cannot reach IoU 0.50.",
)
tag(f, 0.056, 0.693, "Size or shape precludes 0.50", sea)
tag(f, 0.429, 0.693, "0.50 attainable by translation", orange)
for j, (name, q, n) in enumerate([("Grounding DINO", D, 1027), ("OWLv2", O, 1058)]):
    y = 0.50 - j * 0.183
    label(f, 0.056, y + 0.044, name, 12.2, ink, True)
    label(f, 0.056, y + 0.006, f"{n:,} misses", 11.1, gray)
    wid = 0.64 * q["incompatible"] / 100
    bar(f, 0.206, y - 0.011, wid, 0.076, sea)
    bar(f, 0.206 + wid, y - 0.011, 0.64 - wid, 0.076, orange)
    label(f, 0.224, y + 0.027, f"{q['incompatible']:.1f}%", 13.8, "white", True)
    label(f, 0.863, y + 0.027, f"{q['translatable']:.1f}%", 13.8, orange, True)
label(f, 0.206, 0.212, "0%", 10.6, gray)
label(f, 0.846, 0.212, "100% of located misses", 10.6, gray, False, "right")
finish(
    f,
    "03-extent-limit",
    "This is an upper bound that uses the answer box. Reaching 0.50 would still require the correct target.",
    "Grounding DINO 1,592 located minus 565 hits   /   OWLv2 1,588 located minus 530 hits   /   Rounded to 0.1 point",
)

f = start(
    4,
    "SCALE",
    "Smaller regions have lower hit rates",
    "Assigned center containment and strict hit rate by target share of the photo. Values are rounded to the nearest five points.",
)
for x, t in [(0.47, "Grounding DINO"), (0.789, "OWLv2")]:
    label(f, x, 0.678, t, 13, ink, True, "center")
for j in range(4):
    label(f, 0.39 + j * 0.159, 0.623, ["Center", "Strict"][j % 2], 11, gray, True, "center")
for i, t in enumerate(["Below 1%", "1% to below 10%", "At least 10%"]):
    y = 0.51 - 0.117 * i
    label(f, 0.075, y + 0.003, t, 13, ink, True)
    for j in range(4):
        x = 0.39 + j * 0.159
        val = h["strata"]["relative"][4 * i + j]
        color = np.array(mpl.colors.to_rgb([sea, leaf][j // 2])) * val / 91 + np.ones(3) * (
            1 - val / 91
        )
        bar(f, x - 0.074, y - 0.052, 0.148, 0.105, color)
        label(f, x, y, f"{val}%", 15, "white" if val >= 60 else ink, True, "center")
finish(
    f,
    "04-target-size",
    "The size gradient is descriptive. The regions also differ in language, context and composition.",
    "Original 1,600 slots per detector   /   Area measured in native coordinates   /   No cross-classified subgroup releases",
)

f = start(
    5,
    "DECISION COST",
    "609 evaluations reproduced all 400 decisions",
    "Simulation on frozen records. Stop after the first definitive failure. Unavailable outputs never count as observed misses.",
)
x0, x1 = 0.296, 0.794
for j, (name, n, c) in enumerate(
    zip(["Complete blind study", "DINO first", "OWLv2 first"], h["evaluations"], [gray, sea, leaf])
):
    y = 0.609 - j * 0.150
    label(f, 0.062, y, name, 12.8, ink, True)
    bar(f, x0, y - 0.033, x1 - x0, 0.066, sky)
    bar(f, x0, y - 0.033, (x1 - x0) * n / 3180, 0.066, c)
    label(f, 0.826, y, f"{n:,}", 15, c, True)
    if j:
        label(f, x1 - 0.014, y, f"{100 - 100 * n / 3180:.2f}% fewer", 11.7, ink, True, "right")
label(f, 0.295, 0.204, "0", 10.8, gray)
label(f, x1, 0.204, "3,180 box-producing evaluations", 10.8, gray, False, "right")
finish(
    f,
    "05-decision-work",
    "The savings apply to pass/fail screening. A full disagreement study still needs both panels.",
    "3 passes   /   397 exclusions   /   0 unresolved in both orders   /   Evaluation counts do not measure elapsed time",
)

f = start(
    6,
    "ROUTING LIMITS",
    "Perfect routing still falls short",
    "How many blocks could the two saved proposals support? Reference-assisted ceilings are diagnostic only.",
)
ax = f.add_axes([0.31, 0.25, 0.604, 0.414])
style(ax, "x")
ys = [
    "Original eight hits",
    "Choose either whole model",
    "Choose per expression",
    "Even with regrouping",
]
ax.set_yticks(range(4), ys, fontsize=11.9)
low = h["routing_bin_low"]
ax.set_xlim(0, 340)
ax.set_xticks([0, 50, 100, 150, 200, 250, 300])
ax.set_ylim(3.60, -0.9)
ax.axvline(299, color=orange, ls="--", lw=1.5)
ax.text(
    299,
    -0.64,
    "299 required",
    color=orange,
    weight="bold",
    fontsize=11.2,
    ha="center",
    bbox=dict(facecolor="white", edgecolor="none", pad=2),
)
for i, (value, t) in enumerate(
    [
        (3, "3 observed"),
        (15, "15 maximum"),
        (low + 9, f"{low}–{low + 9} grouped"),
        (h["repacking_bound"], "≤190"),
    ]
):
    c = sea if i == 0 else leaf
    ax.barh(i, value, height=0.45, color=c)
    if i == 2:
        ax.barh(i, low, height=0.45, color=sky)
    ax.text(value + 6, i, t, color=c, va="center", weight="bold", fontsize=11.8)
ax.set_xlabel("Blocks out of 400", labelpad=9)
finish(
    f,
    "06-routing-bound",
    "Even granting every missing opportunity and ignoring the original pairing leaves a shortfall of at least 109.",
    "751 distinct strict hits   +   12 incomplete expressions   /   Four distinct successes needed per block   /   No reassignment",
)
