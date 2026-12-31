"""Draw only public aggregated measurements. No cloud resources required."""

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


h = data("audit")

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
    label(f, 0.081, 0.927, "SOFTWHERE     /     PR 113     /     " + section, 11.2, sea, True)
    label(f, 0.95, 0.927, f"{i:02d}   /   08", 11, gray, True, "right")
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


nets = ["dino", "owl"]
title = ["Grounding DINO", "OWLv2"]
cmap = [sea, leaf]
d = h["models"]["dino"]
o = h["models"]["owl"]

models = [d, o]


def tag(f, x, y, t, c):
    bar(f, x, y - 0.007, 0.012, 0.014, c)
    label(f, x + 0.019, y, t, 11, c, True)


def legend(f):
    tag(f, 0.055, 0.704, "Grounding DINO", sea)
    tag(f, 0.292, 0.704, "OWLv2", leaf)


def pct(x):
    return "N/A" if x is None else f"{100 * x:.1f}%"


n = h["n"]
power = data("power")
roles = ["displaced", "incumbent", "noun", "generic"]
controls = roles[1:]
short = ["Own color", "Kept color", "Noun only", "Generic"]


def store_plot(num, f, foot, src):
    names = [
        "01-original-vs-repair",
        "02-correspondence",
        "03-opportunities",
        "04-controls",
        "05-harm",
        "06-verification",
        "07-power",
        "08-planning",
    ]
    finish(f, names[num - 1], foot, src)


def pane(f, xy, axis="x"):
    ax = f.add_axes(xy)
    style(ax, axis)
    return ax


def fmt(x):
    return f"{x:+.2f}"


def center(f, x, y, t, c=ink, bold=False, fs=11.6):
    label(f, x, y, t, fs, c, bold, "center")


def pad(f, x, y, w, hue, txt):
    bar(f, x, y - 0.023, w, 0.046, hue)
    center(f, x + w / 2, y, txt, ink, True, 10.6)


src = f"Independent Open Images train audit   /   {n} photos   /   Same photos for all comparisons   /   No training"

f = start(
    1,
    "MAIN RESULT",
    "Does a second box recover both targets?",
    "Success requires both centers inside their assigned masks. Each replacement policy averages the two ways to keep one box.",
)
legend(f)
rates = np.array(
    [[100 * d["top"] / n] + [50 * sum(d["rules"][s]["hits"]) / n for s in roles] for d in models]
)
ax = pane(f, [0.185, 0.215, 0.73, 0.425])
for idx, vals in enumerate(rates):
    y = np.arange(5) * -1 + (0.158 if idx == 0 else -0.158)
    ax.barh(y, vals, height=0.266, color=cmap[idx])
    for yi, v in zip(y, vals, strict=True):
        ax.text(v + 1, yi, f"{v:.2f}%", va="center", fontsize=10.4, color=cmap[idx], weight="bold")
ax.set_yticks(-np.arange(5), ["Original tops", *short])
ax.set_ylim(-4.55, 0.55)
ax.set_xlim(0, max(80, rates.max() + 12))
ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
ax.axhline(-0.5, c=line)
g = [d["rules"]["displaced"]["gain"] for d in models]
store_plot(
    1,
    f,
    f"Own-color repair versus original    /    Grounding DINO   {fmt(g[0]['pp'])} pp          OWLv2   {fmt(g[1]['pp'])} pp",
    src,
)

f = start(
    2,
    "PRIMARY ESTIMATES",
    "Does using the displaced request help?",
    "Own color minus the comparator, with common replacement opportunities and fallback to both original boxes elsewhere.",
)
legend(f)
ax = pane(f, [0.196, 0.24, 0.70, 0.39])
rows = [d["contrasts"][s]["effect"] for s in controls for d in models]
ax.axvline(0, color=gray, lw=1.1)
ax.axvline(1, color=orange, lw=1.2, ls="--")
mx = max([abs(r[k]) for k in ("lo", "hi") for r in rows]) * 1.15 + 0.5
ax.set_xlim(min(-1.4, min(r["lo"] for r in rows) - 1.1), mx * 1.25)
for i, v in enumerate(rows):
    j = i % 2
    y = -(i // 2) + (0.17 if j == 0 else -0.17)
    ax.plot([v["lo"], v["hi"]], [y, y], color=cmap[j], lw=3.1, solid_capstyle="round")
    ax.scatter([v["pp"]], [y], color=cmap[j], s=80, edgecolors="white", zorder=3)
    ax.text(
        v["hi"] + 0.02 * mx, y, fmt(v["pp"]), va="center", fontsize=10.5, color=cmap[j], weight="bold"
    )
ax.set_ylim(-2.53, 0.53)
ax.set_yticks([0, -1, -2], ["vs kept color", "vs noun only", "vs generic*"])
ax.set_xlabel("Difference in percentage points")
ax.axhline(-1.5, color=line)
store_plot(
    2,
    f,
    "Solid bars show nominal 95% bootstrap intervals. The orange line marks the +1 pp point-estimate rule.",
    "The four primary tests also require an e-value of 80 each.   /   *Generic is secondary.   /   50,000 paired draws",
)

f = start(
    3,
    "MATCHING",
    "Where can both policies replace a box?",
    "Counts of triggered choices, two choices per photo with overlapping top boxes. Each pairwise test uses its own shared set.",
)
cols = [sea, leaf, "#E1914B", "#C5D5DF"]
for i, name in enumerate(["Both available", "Own only", "Control only", "Neither"]):
    tag(f, 0.06 + i * 0.219, 0.692, name, cols[i])
cats = ["both", "own_only", "other_only", "neither"]
ax = pane(f, [0.236, 0.223, 0.65, 0.39])
ticks = []
for i in range(6):
    m = models[i // 3]
    bar_data = m["contrasts"][controls[i % 3]]["resources"]
    y = -i - (0.44 if i >= 3 else 0)
    ticks.append(y)
    start_x = 0
    for j, k in enumerate(cats):
        a = bar_data[k]
        ax.barh([y], [a], left=start_x, height=0.63, color=cols[j])
        if a >= 0.062 * 2 * max(r["trigger"] for r in models):
            ax.text(
                start_x + a / 2,
                y,
                str(a),
                color="white" if j < 2 else ink,
                ha="center",
                va="center",
                fontsize=10.2,
                weight="bold",
            )
        start_x += a
    ax.text(start_x + 4, y, str(start_x), va="center", color=gray, fontsize=10.5)
ax.set_xlim(0, max(r["trigger"] for r in models) * 2.17 + 9)
ax.set_yticks(ticks, [f"{'DINO' if i < 3 else 'OWLv2'}   /   {short[i % 3 + 1]}" for i in range(6)])
ax.set_xlabel("Triggered choices")
store_plot(
    3,
    f,
    "Only the green segment allows substitutions in the matched comparison. Everyone stays in the denominator.",
    "A missing or overlapping alternate forces fallback on that choice.   /   Exact counts for all segments appear in the report.",
)

f = start(
    4,
    "SENSITIVITY",
    "Separate availability from correspondence",
    "Own-color advantage in percentage points. Read across each row to see how equalizing replacement opportunities changes the effect.",
)
for j, t in enumerate(["As available", "Pair matched", "All four matched"]):
    pad(f, 0.332 + j * 0.207, 0.677, 0.195, sky, t)
for i in range(6):
    det = i // 3
    r = models[det]["contrasts"][controls[i % 3]]
    y = 0.598 - 0.069 * i - (0.043 if i >= 3 else 0)
    label(f, 0.055, y, ["DINO", "OWLv2"][det] + "  /  " + short[1 + i % 3], 11, cmap[det], True)
    for j, t in enumerate(["unmatched", "effect", "common"]):
        v = r[t]["pp"]
        bar(
            f,
            0.332 + j * 0.207,
            y - 0.031,
            0.195,
            0.062,
            green if v >= 1 else blush if v < 0 else "#F1F5F8",
        )
        center(f, 0.429 + j * 0.207, y, fmt(v), sea if v >= 1 else orange if v < 0 else gray, True, 12)
store_plot(
    4,
    f,
    "Green marks estimates at or above +1 pp. Shading carries no statistical decision.",
    "Kept color equals swapped assignment. A random assignment averages own and kept on the identical shared opportunities.",
)

f = start(
    5,
    "SAFETY",
    "How often does the repair break a valid pair?",
    "Gross harm counts a photo once if either order breaks an originally correct pair. The denominator includes all enrolled photos.",
)
tag(f, 0.07, 0.695, "Observed harm", sea)
tag(f, 0.325, 0.695, "One-sided 97.5% upper limit", leaf)
tag(f, 0.705, 0.695, "2% maximum", orange)
ax = pane(f, [0.205, 0.265, 0.677, 0.338])
ax.axvline(2, color=orange, lw=1.6, ls="--")
scale = max(3, max(m["harm"]["bound"] for m in models) * 100)
for i, m in enumerate(models):
    v = 100 * m["harm"]["any"] / n
    ub = 100 * m["harm"]["bound"]
    ax.plot([v, ub], [-i] * 2, color=leaf, lw=2.8)
    ax.plot(ub, -i, "|", color=leaf, ms=21, mew=2.7)
    ax.scatter([v], [-i], color=sea, s=90, zorder=3)
    ax.text(
        v,
        0.183 - i,
        f"{v:.2f}%   ({m['harm']['any']} photos)",
        ha="center" if v > scale * 0.18 else "left",
        color=sea,
        fontsize=10.9,
        weight="bold",
    )
    ax.text(
        ub + 0.035 * scale,
        -i,
        f"{ub:.2f}%",
        ha="left",
        va="center",
        color=leaf,
        fontsize=11.6,
        weight="bold",
    )
ax.set_ylim(-1.45, 0.52)
ax.set_yticks([0, -1], title)
ax.set_xlim(-0.04 * scale, scale * 1.21)
ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=1))
ax.set_xlabel("Share of the full panel")
store_plot(
    5,
    f,
    "A detector clears the safety test only if its blue upper limit is at or below the dashed line.",
    "Dividing by originally correct pairs instead gives the separate conditional risk in the report. Rescues never cancel a harm.",
)

f = start(
    6,
    "FROZEN VERIFIER",
    "Which pairs can CLIPSeg safely accept?",
    "Each row uses one fixed incumbent choice. The dot shows the observed rate and the left cap shows its exact lower limit.",
)
legend(f)
for col, (field, th, subtitle) in enumerate(
    [("precision", 90, "Precision among accepted pairs"), ("coverage", 20, "Coverage over all photos")]
):
    x = 0.158 + col * 0.426
    ax = pane(f, [x, 0.238, 0.333, 0.346])
    ax.axvline(th, ls="--", color=orange, lw=1.45)
    center(f, x + 0.166, 0.641, subtitle, ink, True, 11.3)
    for i in range(4):
        d = models[i // 2]["verifier"][i % 2 + 1]
        lb = 100 * d[field + "_lb"]
        v = 100 * (d[field] or 0)
        ax.plot([lb, v], [-i, -i], lw=2.2, color=cmap[i // 2])
        ax.plot(lb, -i, "|", color=cmap[i // 2], ms=14, mew=1.8)
        ax.scatter(v, -i, s=48, color=cmap[i // 2], zorder=3)
        ax.text(
            lb - 3.2 if col == 0 else v + 2.5,
            -i,
            f"{lb:.1f}%",
            va="center",
            ha="right" if col == 0 else "left",
            color=cmap[i // 2],
            fontsize=10.45,
            weight="bold",
        )
    ax.set_yticks(
        [0, -1, -2, -3], ["DINO 1", "DINO 2", "OWLv2 1", "OWLv2 2"] if col == 0 else [""] * 4
    )
    ax.set_xlim(0, 104 if col == 0 else 75)
    ax.set_ylim(-3.55, 0.55)
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
store_plot(
    6,
    f,
    "Labels give lower limits. All four rows must clear both the 90% precision and 20% coverage thresholds.",
    "Each limit uses a one-sided error of 0.00625. Orange lines show required minima. The two choices share the same images.",
)

f = start(
    7,
    "POWER AT ENROLLMENT",
    f"What can {n} photos detect?",
    "Probability that one comparison clears the registered e-value test, given the assumed true gain and distribution of score differences.",
)
for i, t in enumerate(["±½  /  8%", "±½  /  16%", "±½  /  32%", "±1  /  4%", "±1  /  10%"]):
    pad(f, 0.223 + 0.147 * i, 0.671, 0.135, green if i == 1 else sky, t)
scenarios = [(0.5, 0.08), (0.5, 0.16), (0.5, 0.32), (1.0, 0.04), (1.0, 0.10)]


def rates(j, q, gain):
    return sorted(
        [r for r in power["rates"] if (r["jump"], r["q"], r["gain"]) == (j, q, gain)],
        key=lambda v: v["n"],
    )


for i, g in enumerate([0.01, 0.02, 0.03]):
    y = 0.565 - i * 0.121
    label(f, 0.056, y, f"+{i + 1} pp gain", 12.7, ink, True)
    for j, (jump, q) in enumerate(scenarios):
        v = next(z for z in rates(jump, q, g) if z["n"] == n)["power"]
        x = 0.223 + 0.147 * j
        bar(f, x, y - 0.048, 0.135, 0.096, "#EFF5F8" if j != 1 else "#DAF1EB")
        bar(f, x, y - 0.048, v * 0.135, 0.009, leaf if j != 1 else sea)
        center(f, x + 0.0675, y, f"{100 * v:.2f}%", sea if j == 1 else ink, True, 12.1)
center(
    f,
    0.524,
    0.197,
    "Column headings give jump size and fraction of nonzero photos. The shaded green column is the reference.",
    gray,
    False,
    10.9,
)
store_plot(
    7,
    f,
    "A missed primary test cannot rule out small gains. These are planning scenarios, independent of the outcomes.",
    "One-sided error 0.0125 per test   /   95% marginal power would guarantee at least 80% for four tests under equal scenarios.",
)

f = start(
    8,
    "SAMPLE SIZE",
    "How large would a four-comparison study need to be?",
    "Conservative joint power floor under the reference scenario. Curves connect evaluated grid sizes without assuming independence.",
)
ax = pane(f, [0.12, 0.245, 0.807, 0.357], "y")
for i, g in enumerate([0.01, 0.02, 0.03]):
    r = rates(0.5, 0.16, g)
    minimum = next(x["n"] for x in r if x["joint"] >= 0.8)
    color = [leaf, sea, orange][i]
    tag(f, 0.10 + i * 0.292, 0.693, f"+{i + 1} pp    /    {minimum:,} photos", color)
    ax.plot([x["n"] for x in r], [100 * x["joint"] for x in r], ".-", lw=2, color=color)
    ax.scatter(
        [minimum],
        [100 * next(x["joint"] for x in r if x["n"] == minimum)],
        s=68,
        color=color,
        edgecolor="white",
        zorder=4,
    )
ax.axhline(80, color=gray, ls="--", lw=1.25)
ax.axvline(n, color=gray, ls=":", lw=1.7)
ax.text(n * 1.04, 42, f"{n} enrolled", color=gray, fontsize=10.9)
ax.set_xscale("log")
ax.set_xticks([100, 300, 1000, 3000, 10000, 30000])
ax.xaxis.set_major_formatter(FuncFormatter(blocks))
ax.set_ylim(-3, 105)
ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
ax.set_xlabel("Independent photos, logarithmic scale")
store_plot(
    8,
    f,
    "The highlighted points are the first tested sizes above the 80% floor. Exact minima may lie between them.",
    "Reference model   /   16% nonzero half-step differences   /   Joint floor = max(0, 4 × marginal power − 3).",
)
