"""Make the six aggregate figures using the supplied public JSON files."""

from pathlib import Path
import json
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parent
import math
from statistics import NormalDist


def read(filename):
    return json.loads((root / (filename + ".json")).read_bytes())


inv, pl, sp, mc, me, decision = map(read, "inventory planning supply calibration menu decision".split())
p = inv["plus"]
c = inv["clef"]
assert decision["even_perfect_supply_fails"] and decision["release"] == "hold"


def scenario(rho=1.0, effect=1.0, scales=(20, 24), target=0.8):
    vals = [
        x
        for x in pl["scenarios"]
        if x["scales_pp"] == list(scales)
        and x["delta_pp"] == effect
        and x["rho"] == rho
        and x["target"] == target
    ]
    assert len(vals) == 1
    return vals[0]


def demand(pairing="exact", unit="perfect", sc="perfect", scope="ceiling", policy="rho=1"):
    a = [
        r
        for r in sp["scenarios"]
        if r["scope"] == scope
        and r["policy"] == policy
        and r["pairing"] == pairing
        and r["unit"] == unit
        and r["scenario"] == sc
    ]
    assert len(a) == 1
    return a[0]["total"]


ink, accent, sea = "#112D44", "#1558A0", "#007768"
orange, sand, light, gray = "#B44720", "#F3B875", "#E2EAF0", "#485F73"
mpl.rcParams.update(
    {
        "text.parse_math": False,
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": light,
        "axes.labelcolor": ink,
        "xtick.color": gray,
        "ytick.color": gray,
        "text.color": ink,
        "axes.titlecolor": ink,
    }
)


def start(i, tag, title, subtitle):
    f = plt.figure(figsize=(13, 7.5), facecolor="white")
    f.patches.append(Rectangle((0.048, 0.933), 0.022, 0.012, transform=f.transFigure, color=sea))
    f.text(
        0.08, 0.931, "SOFTWHERE     /     PR 106     /     " + tag, fontsize=11, weight="bold", color=sea
    )
    f.text(0.948, 0.931, f"{i:02d}   /   06", ha="right", weight="bold", fontsize=11, color=gray)
    f.text(0.048, 0.851, title, fontsize=23, weight="bold")
    f.text(0.048, 0.794, subtitle, fontsize=12.3, color=gray)
    return f


def end(f, path, footer):
    f.text(0.048, 0.042, footer, fontsize=10.7, color=gray)
    f.savefig(root / (path + ".png"), dpi=136)
    plt.close(f)


def graph(ax, xmax, xlabel, horizontal=True):
    ax.set_ylim(0, 1.01)
    ax.set_xlim(0, xmax)
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.tick_params(length=0, pad=7, labelsize=11)
    ax.grid(axis="y", color=light, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, fontsize=11, labelpad=9)
    if horizontal:
        ax.axhline(0.8, ls=(0, (4, 3)), c=gray, lw=1)


def block(f, x, y, w, h, color, edge=None, rad=0):
    f.patches.append(Rectangle((x, y), w, h, color=color, lw=0, transform=f.transFigure, zorder=rad))


def label(f, x, y, string, size=12, color=ink, weight="normal", align="left"):
    f.text(x, y, string, fontsize=size, color=color, weight=weight, ha=align, va="center")


badge = "#ECF3F8"
green = "#E4F4F0"
blush = "#FFF1E8"

# Source accounting. All numerical labels count photos unless marked as blocks.
f = start(
    1,
    "SOURCE AUDIT",
    "How many independent photographs remain?",
    "One photo is one unit of exposure. More descriptions of the same photo cannot make it independent.",
)
for i, (t, v, cap, shade, col) in enumerate(
    [
        ("RefCOCO+   /   TRAIN", p["fresh"], "fresh photos after prior exposure", blush, orange),
        ("RefCLEF   /   PROTECTED", c["protected"], "technically screened, unallocated", badge, accent),
        (
            "RefCLEF   /   ISSUE #80",
            inv["roles"]["80"]["primary"]["exact"],
            "candidate blocks after retirement",
            green,
            sea,
        ),
    ]
):
    x = 0.048 + i * 0.308
    block(f, x, 0.518, 0.286, 0.196, shade)
    label(f, x + 0.016, 0.671, t, 10.4, col, "bold")
    label(f, x + 0.016, 0.614, f"{v:,}", 23, ink, "bold")
    label(f, x + 0.016, 0.556, cap, 10.5, gray)
label(f, 0.048, 0.448, "RefCOCO+    /    All 16,992 training photographs accounted for", 13, ink, "bold")
label(
    f,
    0.048,
    0.393,
    "15,260 fit      +      1,699 development      +      32 engineering      +      1 quarantined duplicate",
    12,
    gray,
)
label(
    f,
    0.048,
    0.303,
    "RefCLEF    /    From the independent split check to the protected pool",
    13,
    ink,
    "bold",
)
for j, (k, name) in enumerate(
    [
        ("training", "UNC training"),
        ("exclusive", "Exclusive train"),
        ("groups", "Duplicate groups"),
        ("technical", "Technical screen"),
        ("protected", "Protected"),
    ]
):
    x = 0.048 + 0.184 * j
    label(f, x, 0.224, f"{c[k]:,}", 18, sea if j == 4 else accent, "bold")
    label(f, x, 0.167, name, 10.6, gray)
    if j < 4:
        label(f, x + 0.134, 0.224, "→", 17, gray)
end(
    f,
    "01-inventory",
    "The 400 retired pilot photos are already inside the 3,888 reservations. None were deducted from the protected pool.",
)

# Dependence sensitivity. Each curve assumes the upper SD limits from PR 101.
z = NormalDist()


def power(n, rho):
    p = z.cdf(math.sqrt(n) / 20 - z.inv_cdf(0.95))
    a = z.cdf(math.sqrt(2 * n / (1 + rho)) / 24 - z.inv_cdf(0.95))
    return max(0.0, 2 * (p + a) - 3)


f = start(
    2,
    "ISSUE #80   /   READER TESTS",
    "How many blocks would support all four tests?",
    "The curves hold the gain at +1 percentage point for each reader and comparison. Each block uses two photos.",
)
ax = f.add_axes([0.109, 0.261, 0.537, 0.425])
graph(ax, 7000, "Independent reciprocal blocks")
ax.set_ylim(-0.04, 1.03)
ax.set_xticks([0, 1600, 3200, 4800, 6400])
ax.xaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n:,.0f}"))
ax.axvline(1600, c=gray, ls=":", lw=1.2)
ax.text(1650, 0.95, "Original plan", fontsize=10, color=gray, va="top")
for rho, col, style in ((0, accent, "--"), (0.5, sea, "-."), (1, orange, "-")):
    x = np.arange(0, 7001, 10)
    ax.plot(x, [power(n, rho) for n in x], color=col, label=f"ρ = {rho:g}", lw=2.5, ls=style)
    k = scenario(rho)["sufficient"]
    assert power(k - 1, rho) < 0.8 <= power(k, rho)
    ax.scatter(k, 0.8, s=52, color=col, zorder=4)
ax.set_ylabel("Joint power floor", fontsize=11)
ax.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.005), frameon=False, ncol=3, fontsize=11)
block(f, 0.686, 0.248, 0.258, 0.474, badge)
label(f, 0.705, 0.672, "FIRST 80% CROSSING", 11, ink, "bold")
label(f, 0.705, 0.605, "Correlation", 10.8, gray)
label(f, 0.926, 0.605, "Blocks", 10.8, gray, "bold", "right")
for j, r in enumerate([0, 0.25, 0.5, 0.75, 1]):
    y = 0.542 - 0.063 * j
    label(f, 0.705, y, f"{r:.2f}", 12, gray)
    label(f, 0.926, y, f"{scenario(r)['sufficient']:,}", 13, orange if r == 1 else ink, "bold", "right")
label(
    f,
    0.048,
    0.114,
    "At 5,390 blocks the conservative floor is 79.9922%. One more block raises it to 80.0040%.",
    12.6,
    ink,
    "bold",
)
end(
    f,
    "02-power",
    "ρ measures correlation between paired photo differences. A zero floor leaves actual joint power unknown.",
)


f = start(
    3,
    "SENSITIVITY",
    "The size of the assumed gain matters",
    "First whole-block count with an 80% joint floor at perfect within-pair correlation. Cells count independent blocks.",
)
for j, title in enumerate(["+0.5 pp", "+1.0 pp", "+1.5 pp", "+2.0 pp"]):
    x = 0.371 + j * 0.148
    label(f, x + 0.069, 0.688, title, 13, accent if j == 1 else gray, "bold", "center")
label(f, 0.048, 0.688, "Content / additions SD", 12, gray, "bold")
for i, (name, scales) in enumerate(
    [
        ("Earlier assumption", (12, 16)),
        ("Published pilot limits", (20, 24)),
        ("Limits inflated by 25%", (25, 30)),
    ]
):
    y = 0.544 - i * 0.14
    label(f, 0.048, y + 0.073, name, 12.7, ink, "bold")
    label(f, 0.048, y + 0.029, f"{scales[0]} pp / {scales[1]} pp", 11.4, gray)
    for j, e in enumerate([0.5, 1, 1.5, 2]):
        x = 0.371 + j * 0.148
        selected = i == j == 1
        block(f, x, y, 0.139, 0.118, sea if selected else (green if i == 1 or j == 1 else badge))
        label(
            f,
            x + 0.069,
            y + 0.057,
            f"{scenario(1, e, scales)['sufficient']:,}",
            16,
            "white" if selected else ink,
            "bold",
            "center",
        )
label(
    f,
    0.048,
    0.159,
    "The registered alternative stays at +1 pp. Choosing +2 pp would make the design easier to pass on paper.",
    12.1,
    ink,
    "bold",
)
end(
    f,
    "03-sensitivity",
    "SD is standard deviation. pp means percentage points. These scenarios cannot establish the gain that either reader will achieve.",
)

f = start(
    4,
    "RECRUITMENT",
    "Even perfect screening leaves a shortfall",
    "Additional photos needed for 5,391 reader blocks and a separate 128-block menu panel. No protected data were used.",
)
ax = f.add_axes([0.339, 0.233, 0.557, 0.452])
pool = c["protected"]
names = [
    "Protected pool ceiling",
    "Any within-role pairing¹",
    "Matched geometry¹",
    "Historical photo yield²",
    "Historical intact-block yield²",
]
x = [
    pool,
    demand("arithmetic"),
    demand(),
    demand("exact", "photo", "historical"),
    demand("exact", "block", "historical"),
]
assert x[1] - pool == decision["optimistic_shortfall"]
ax.set_xlim(0, 49500)
ax.set_ylim(4.52, -0.55)
ax.set_yticks(range(5), names)
ax.tick_params(length=0, pad=9, labelsize=11)
ax.set_xticks([0, 10000, 20000, 30000, 40000])
ax.xaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n:,.0f}"))
ax.spines["left"].set_visible(False)
ax.set_axisbelow(True)
ax.grid(axis="x", color=light)
ax.barh(range(5), x, color=[sea, orange, orange, accent, accent], height=0.51)
ax.axvline(pool, c=sea, ls=(0, (3, 2)), lw=1)
for i, v in enumerate(x):
    ax.text(v + 715, i, f"{v:,}", va="center", fontsize=11.7, weight="bold", color=ink)
label(
    f,
    0.048,
    0.124,
    "¹ Perfect qualification, including hypothetical reserves. The looser count ignores geometric compatibility.",
    11.5,
    ink,
    "bold",
)
end(
    f,
    "04-supply",
    "² Conditional on historical yields, 95% supply per stage. Photo yield assumes perfect pairing. No reserve was released.",
)


f = start(
    5,
    "SYNTHETIC CALIBRATION",
    "Ignoring paired photos can inflate false positives",
    "Four additions at 1,600 blocks under a zero effect. The synthetic distribution allows ties and symmetric 100 pp changes.",
)
ax = f.add_axes([0.111, 0.24, 0.793, 0.436])
cells = [
    r
    for r in mc["cells"]
    if r["blocks"] == 1600
    and r["delta_pp"] == 0
    and r["comparison"] == "additions"
    and r["positive_pp"] == r["negative_pp"] == 100
]
assert [r["rho"] for r in cells] == [0, 0.5, 1.0]
ax.set_ylim(0, 0.15)
ax.set_xlim(-0.5, 2.5)
ax.set_xticks(range(3), ["0   /   Independent", "0.5   /   Partly linked", "1   /   Identical changes"])
ax.set_yticks([0, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15])
ax.yaxis.set_major_formatter(PercentFormatter(1, 1))
ax.tick_params(length=0, pad=7, labelsize=11)
ax.set_axisbelow(True)
ax.grid(axis="y", color=light)
ax.axhline(0.05, c=gray, ls=(0, (5, 3)), lw=1.3)
for key, off, col, desc in (
    ("cluster", -0.146, sea, "Block-aware normal test"),
    ("naive", 0.146, orange, "Photo independence assumed"),
):
    xpos = np.arange(3) + off
    y = np.array([r[key]["probability"] for r in cells])
    limits = np.abs(np.array([[r[key][k] for r in cells] for k in ("low", "high")]) - y)
    ax.bar(xpos, y, width=0.266, color=col, label=desc)
    ax.errorbar(xpos, y, yerr=limits, fmt="none", color=ink, capsize=3, lw=1.2)
    for i, v in zip(xpos, y):
        ax.text(i, v + 0.009, f"{v:.3%}", ha="center", weight="bold", fontsize=11.5)
ax.legend(loc="lower left", bbox_to_anchor=(-0.023, 1.002), frameon=False, ncol=2, fontsize=11.4)
ax.text(2.48, 0.053, "5% target", color=gray, fontsize=10, ha="right")
label(
    f,
    0.048,
    0.119,
    "With identical changes, treating two photos as independent more than doubles the nominal 5% error rate.",
    12,
    ink,
    "bold",
)
end(
    f,
    "05-calibration",
    "Intervals show 95% Wilson simulation uncertainty across 20,000 trials. These are normal-test diagnostics.",
)

f = start(
    6,
    "ISSUE #76   /   MENU FEASIBILITY",
    "Can a request-specific layout beat a shared one?",
    "One-reader pass probability in a hypothetical 256-photo menu study. Both frozen readers must pass all five checks each.",
)
ax = f.add_axes([0.324, 0.276, 0.587, 0.40])
ax.set_axisbelow(True)
ax.grid(axis="x", color=light)
ax.set_ylim(2.52, -0.57)
ax.set_xlim(0, 1.1)
ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
ax.set_yticks(
    range(3),
    ["Shared layout   /   50 pp", "Default or random   /   50 pp", "Default or random   /   100 pp"],
)
ax.tick_params(length=0, pad=8, labelsize=11)
ax.spines["left"].set_visible(False)
for off, val, col, desc in [
    (-0.159, 1, accent, "True gain of 1 pp"),
    (0.159, 2, sea, "True gain of 2 pp"),
]:
    vals = [r[f"prob_at_{val}pp"] for r in me["oracle"]]
    ax.barh(np.arange(3) + off, vals, height=0.265, color=col, label=desc)
    for i, v in enumerate(vals):
        ax.text(v + 0.013, i + off, f"{v:.2%}", fontsize=10.6, weight="bold", va="center")
ax.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.004), frameon=False, ncol=2, fontsize=11.5)
label(
    f,
    0.048,
    0.157,
    "The shared test requires a lower bound above zero. Default and random require a lower bound above +1 pp.",
    11.8,
    ink,
    "bold",
)
label(
    f,
    0.048,
    0.108,
    "For those two controls a true +1 pp lies on the null boundary. Row labels give the gain on an improving photo.",
    11.3,
    gray,
)
end(
    f,
    "06-menu",
    "Single-jump scenarios with 20,000 bootstrap resamples. Margin and targeted additions still need independent calibration.",
)
