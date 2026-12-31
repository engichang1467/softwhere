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
    "#00796C",
    "#2458A0",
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
    label(f, 0.081, 0.927, "SOFTWHERE     /     PR 116     /     " + section, 11.2, sea, True)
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


n = h["n"]

names = ["DINO", "OWLv2"]
keys = ["dino", "owl"]
labels = ["DINO    /    1", "DINO    /    2", "OWLv2    /    1", "OWLv2    /    2"]
slots = ["original", "first", "second"]
six = [h["cells"][k][z] for k in keys for z in slots]
rows = [six[i] for i in [1, 2, 4, 5]]
plots = [
    "01-coverage-control",
    "02-paired-ranking",
    "03-exchanges",
    "04-error-patterns",
    "05-cap-cost",
    "06-containment",
    "07-precision-coverage",
    "08-useful-capacity",
]


def end(f, i, t, b):
    finish(f, plots[i - 1], t, b)


def center(f, x, y, t, c=ink, bold=False, sz=11.5):
    label(f, x, y, t, sz, c, bold, "center")


def tag(f, x, y, t, c):
    bar(f, x, y - 0.007, 0.012, 0.014, c)
    label(f, x + 0.019, y, t, 11, c, True)


def panel(f, rect, dim="x"):
    ax = f.add_axes(rect)
    style(ax, dim)
    return ax


def header(f, x, y, w, title, c=sky):
    bar(f, x, y - 0.024, w, 0.048, c)
    center(f, x + w / 2, y, title, ink, True, 10.5)


def pct(v):
    return f"{100 * v:.2f}%"


def sign(x):
    return f"{x:+.2f}"


def wrap(ax):
    ax.set_yticks(-np.arange(4), labels)
    ax.set_ylim(-3.53, 0.53)


def loss(c, k, field):
    return c["scale"][field] - c["probes"][k][field]


def budget(c):
    return c["scale"]["tp"] + c["scale"]["fp"]


def rate(t):
    return t["tp"] / (t["tp"] + t["fp"])


foot = "PR #115 replay   /   Same 654 photographs   /   Slots 1 and 2 identify which top box was kept in each repair."
f = start(
    1,
    "EQUAL COVERAGE",
    "Does scaling pick better pairs at the same volume?",
    "Change in correct admissions per 100 photos. The blue comparison uses the original global rule, which approved fewer pairs.",
)
tag(f, 0.054, 0.691, "Scale minus original fixed", leaf)
tag(f, 0.438, 0.691, "Scale minus coverage-matched global", sea)
ax = panel(f, [0.183, 0.237, 0.705, 0.382])
for i, r in enumerate(rows):
    for j, v in enumerate([100 * (r["scale"]["tp"] - r["fixed"]["tp"]) / n, r["equal"]["yield_pp"]]):
        c = [leaf, sea][j]
        y = -i + 0.17 - 0.34 * j
        ax.barh(y, v, height=0.265, color=c)
        ax.text(v + 0.12, y, sign(v) + " pp", va="center", weight="bold", fontsize=10.8, color=c)
wrap(ax)
ax.set_xlim(0, 11.1)
ax.set_xlabel("Paired change in useful yield (percentage points)")
end(
    f,
    1,
    "The 7.80–9.02 pp advantage shrinks to 0.00–1.07 pp when the number of approvals is equal.",
    foot,
)

f = start(
    2,
    "MATCHED UNCERTAINTY",
    "All four adjusted intervals include zero",
    "Scaled minus matched-global yield. Each bootstrap draw gets its own approval count and freshly matched reference.",
)
tag(f, 0.057, 0.688, "Nominal 95% interval", sea)
tag(f, 0.35, 0.688, "98.75% interval", leaf)
tag(f, 0.656, 0.688, "Zero difference", orange)
ax = panel(f, [0.19, 0.24, 0.702, 0.383])
ax.axvline(0, color=orange, ls="--", lw=1.45)
for i, r in enumerate(rows):
    t = r["equal"]
    ax.plot(t["adjusted"], [-i, -i], color=leaf, lw=2.1, marker="|", ms=10)
    ax.plot(t["nominal"], [-i, -i], color=sea, lw=6, solid_capstyle="round")
    ax.scatter(t["yield_pp"], -i, c=ink, s=66, edgecolor="white", zorder=5)
    ax.text(
        t["adjusted"][1] + 0.09, -i, sign(t["yield_pp"]), va="center", fontsize=10.6, weight="bold"
    )
wrap(ax)
ax.set_xlim(-1.55, 3.13)
ax.set_xlabel("Difference in percentage points")
end(
    f,
    2,
    "No repaired setting passed the predeclared stability criterion. The data do not establish equivalence.",
    "50,000 paired whole-photo draws   /   PCG64 seed 116   /   Bonferroni percentile intervals across four comparisons",
)

f = start(
    3,
    "ADMISSION EXCHANGES",
    "Which approvals changed under equal coverage?",
    "Columns show correct and incorrect pairs unique to each rule. Each row compares two sets of equal size.",
)
for j, t in enumerate(["Scale only", "Global only", "Common", "Budget", "Net correct"]):
    header(f, 0.196 + j * 0.153, 0.681, 0.144, t, green if j == 0 else sky)
for i, c in enumerate(rows):
    e = c["equal"]
    y = 0.578 - 0.098 * i
    label(f, 0.051, y, labels[i], 11, ink, True)
    for j, s in enumerate(["scale", "global"]):
        x = 0.196 + 0.153 * j
        a = e[s + "_only_correct"]
        b = e[s + "_only_error"]
        bar(f, x, y - 0.037, 0.144, 0.074, "#F2F6F8")
        bar(f, x, y - 0.037, 0.144 * a / (a + b), 0.009, sea)
        bar(f, x + 0.144 * a / (a + b), y - 0.037, 0.144 * b / (a + b), 0.009, orange)
        center(f, x + 0.072, y + 0.004, f"{a:g} / {b:g}", ink, True, 12.7)
    for j, v in enumerate([f"{e['common']:g}", str(budget(c)), f"{c['scale']['tp'] - e['tp']:+g}"]):
        center(f, 0.574 + 0.153 * j, y, v, sea if j == 2 else ink, True, 13.3)
tag(f, 0.198, 0.193, "Correct", sea)
tag(f, 0.388, 0.193, "Errors", orange)
end(
    f,
    3,
    "At the same volume, every extra correct approval replaces one error. Net differences were 2, 0, 6 and 7 pairs.",
    "Values are counts per setting. No observed cutoff needed fractional allocation. Repeated observations still matter in resampling.",
)

f = start(
    4,
    "ERROR MECHANISMS",
    "Competing points were more common in new errors",
    "Newly approved pairs only. Each percentage is rounded separately to the nearest 5 points under the disclosure protocol.",
)
tag(f, 0.055, 0.69, "97 wrong admission events", orange)
tag(f, 0.433, 0.69, "220 correct admission events", sea)
ax = panel(f, [0.306, 0.232, 0.58, 0.389])
fields = ["competes", "outside", "overreach", "elongated", "pointer_correct"]
for j, key in enumerate(["wrong", "correct"]):
    for i, key2 in enumerate(fields):
        v = h["patterns"][key][key2]
        c = [orange, sea][j]
        y = -i + 0.17 - 0.34 * j
        ax.barh(y, v, color=c, height=0.265)
        ax.text(v + 1.4, y, f"~{v}%", color=c, va="center", weight="bold", fontsize=10)
ax.set_yticks(
    -np.arange(5),
    [
        "Rival as close or closer",
        "Peak outside rectangle",
        "Beyond half-separation",
        "Elongated box",
        "Both pointers correct",
    ],
)
ax.set_ylim(-4.56, 0.56)
ax.set_xlim(0, 100)
ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
ax.set_xlabel("Share of new admission events")
end(
    f,
    4,
    "Elongation was about equally common. Exceeding half the separation also affected many correct admissions.",
    "Repeated events share photos. The three geometry flags in the middle apply to slots that failed the old distance limit.",
)

f = start(
    5,
    "SEPARATION CAP",
    "Does the cap remove errors selectively?",
    "The candidate caps each scaled radius at half the smaller within-instrument separation. All scaled approvals face the same check.",
)
tag(f, 0.064, 0.686, "Fraction of wrong approvals removed", sea)
tag(f, 0.513, 0.686, "Fraction of correct approvals lost", orange)
ax = panel(f, [0.178, 0.233, 0.712, 0.388])
for i, c in enumerate(rows):
    for j, key in enumerate(["fp", "tp"]):
        u = loss(c, "cap", key)
        den = c["scale"][key]
        t = u * 100 / den
        color = [sea, orange][j]
        y = -i + 0.17 - 0.34 * j
        ax.barh(y, t, color=color, height=0.266)
        ax.text(
            t + 1, y, f"{t:.1f}%   ({u}/{den})", va="center", fontsize=10.6, weight="bold", color=color
        )
wrap(ax)
ax.set_xlim(0, 76)
ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
ax.set_xlabel("Share of the scaled rule’s decisions removed within each class")
end(
    f,
    5,
    "The cap removed a greater fraction of errors in every setting, but it lost 29–44 correct approvals per setting.",
    foot,
)

f = start(
    6,
    "VETO COST",
    "How many correct pairs does each veto sacrifice?",
    "Every probe starts with the scaled approvals. Each entry reports correct approvals lost / incorrect approvals removed.",
)
for j, t in enumerate(["Separation cap", "Rectangle containment", "Long-box check"]):
    header(f, 0.244 + 0.234 * j, 0.684, 0.217, t)
for i, c in enumerate(rows):
    y = 0.573 - i * 0.102
    label(f, 0.057, y, labels[i], 11.5, ink, True)
    for j, k in enumerate(["cap", "inside", "long_box"]):
        x = 0.244 + j * 0.234
        p = c["probes"][k]
        txt = (
            f"{loss(c, k, 'tp')} / {loss(c, k, 'fp')}"
            if j < 2
            else f"{p['tp_removed'][0]}–{p['tp_removed'][1]} / {p['fp_removed'][0]}–{p['fp_removed'][1]}"
        )
        bar(f, x, y - 0.037, 0.217, 0.074, [blush, green, sky][j])
        center(f, x + 0.108, y, txt, [orange, sea, ink][j], True, 13)
end(
    f,
    6,
    "Containment sacrificed fewer correct approvals than the cap. It still left too many errors to meet the precision target.",
    "Long-box counts are shown as protected ranges. The order-specific point counts would reveal a sparse diagnostic.",
)

f = start(
    7,
    "CAP CRITERIA",
    "The cap misses the precision target in all four settings",
    "Dots show observed rates. Left caps give the one-sided exact lower limits. Dashed lines mark the 90% and 20% requirements.",
)
tag(f, 0.053, 0.69, "Grounding DINO", sea)
tag(f, 0.356, 0.69, "OWLv2", leaf)
for j, t in enumerate(["Precision among approvals", "Coverage over all photos"]):
    x = 0.163 + 0.42 * j
    center(f, x + 0.16, 0.625, t, ink, True, 11.2)
    ax = panel(f, [x, 0.226, 0.316, 0.324])
    ax.axvline([90, 20][j], color=orange, lw=1.6, ls="--")
    for i, c in enumerate(rows):
        b = c["probes"]["cap"]
        l = 100 * b[("precision_lb", "coverage_lb")[j]]
        r = 100 * (rate(b) if j == 0 else (b["tp"] + b["fp"]) / n)
        color = sea if i < 2 else leaf
        ax.plot([l, r], [-i, -i], lw=2.25, color=color)
        ax.plot(l, -i, "|", color=color, ms=13, mew=1.6)
        ax.scatter(r, -i, color=color, s=45, zorder=3)
        ax.text(
            r + [0.9, 0.25][j], -i, f"{r:.1f}%", va="center", fontsize=9.8, color=color, weight="bold"
        )
    ax.set_yticks(-np.arange(4), labels if j == 0 else [""] * 4)
    ax.set_xlim([(59, 96), (12, 25)][j])
    ax.set_ylim(-3.51, 0.51)
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
end(
    f,
    7,
    "Observed coverage reached 20.18–21.87%, but observed precision reached just 79.55–86.67%.",
    "Labels give observed rates. All eight descriptive lower limits fall below the respective target. No new certification.",
)

f = start(
    8,
    "OPPORTUNITY",
    "Are enough correct candidates available in principle?",
    "Among all pairs passing both spacing checks, compare actual correct approvals to the best possible count at the scaled volume.",
)
tag(f, 0.053, 0.683, "Approved and correct", sea)
tag(f, 0.354, 0.683, "Remaining room at this budget", leaf)
ax = panel(f, [0.186, 0.229, 0.68, 0.395])
for i, c in enumerate(rows):
    e = c["equal"]
    seen = c["scale"]["tp"]
    u = e["tp_ceiling"] - seen
    for a, w, hue in [(0, seen, sea), (seen, u, leaf)]:
        ax.barh(-i, w, left=a, height=0.57, color=hue)
        ax.text(a + w / 2, -i, str(int(w)), color="white", ha="center", va="center", weight="bold")
    ax.text(
        seen + u + 3, -i, f"{c['eligible_correct']} eligible", color=gray, fontsize=10.5, va="center"
    )
wrap(ax)
ax.set_xlim(0, 248)
ax.set_xlabel("Correct pairs per 654 photos")
end(
    f,
    8,
    "Each setting has enough eligible correct pairs to fill every approval slot if a perfect ranking were available.",
    "The upper bound uses masks and cannot be achieved by consulting those labels in deployment. It does not promise a feasible rule.",
)
