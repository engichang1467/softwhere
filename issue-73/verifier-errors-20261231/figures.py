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
    label(f, 0.081, 0.927, "SOFTWHERE     /     PR 114     /     " + section, 11.2, sea, True)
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
keys = ("dino", "owl")
names = ["DINO", "OWLv2"]
full = ["Grounding DINO", "OWLv2"]
orders = ("original", "first", "second")
short = ["DINO   /   1", "DINO   /   2", "OWLv2   /   1", "OWLv2   /   2"]
allrows = [h["cells"][m][o] for m in keys for o in orders]
rows = [allrows[i] for i in [1, 2, 4, 5]]
fixed = [r["tables"]["fixed"] for r in rows]
cmap = [sea, leaf]
effects = h["effects"]


def end(f, i, summary, note):
    names = [
        "01-useful-yield",
        "02-why-pairs-fail",
        "03-correct-but-rejected",
        "04-relaxation-costs",
        "05-swap-audit",
        "06-certification",
        "07-clean-admission",
        "08-factorial-effects",
    ]
    finish(f, names[i - 1], summary, note)


def center(f, x, y, t, color=ink, bold=False, sz=11.7):
    label(f, x, y, t, sz, color, bold, "center")


def tag(f, x, y, t, c):
    bar(f, x, y - 0.007, 0.012, 0.014, c)
    label(f, x + 0.019, y, t, 11, c, True)


def panel(f, coords):
    ax = f.add_axes(coords)
    style(ax, "x")
    return ax


def keyrow(f, x, y, t, width, color=sky):
    bar(f, x, y - 0.023, width, 0.046, color)
    center(f, x + width / 2, y, t, ink, True, 10.7)


def pp(x):
    return f"{x:+.2f}"


def change(r, key, metric):
    return r["tables"][key][metric] - r["tables"]["fixed"][metric]


base = "Open Images training split   /   344 retired photographs   /   Slots 1 and 2 indicate which original box the repair kept."

f = start(
    1,
    "REPAIR EFFECT",
    "How much of the repair survives verification?",
    "Average gain over the original detector in percentage points. Each photograph contributes equally across two repair orders.",
)
tag(f, 0.06, 0.688, "Additional correct pairs", leaf)
tag(f, 0.365, 0.688, "Additional correct pairs accepted", sea)
tag(f, 0.707, 0.688, "Additional errors accepted", orange)
ax = panel(f, [0.21, 0.246, 0.683, 0.367])
for i, k in enumerate(keys):
    v = effects[k]
    g = v["useful"]["complete"]["pp"]
    for j, rate in enumerate([g, v["useful"]["fixed"]["pp"], v["false"]["fixed"]["pp"]]):
        y = -i + 0.238 * (1 - j)
        c = [leaf, sea, orange][j]
        ax.barh(y, rate, color=c, height=0.20)
        ax.text(rate + 0.45, y, pp(rate) + " pp", va="center", fontsize=11.2, weight="bold", color=c)
ax.set_yticks([0, -1], full)
ax.set_xlim(0, 30)
ax.set_ylim(-1.48, 0.48)
ax.set_xlabel("Change in share of all photographs (pp)")
end(
    f,
    1,
    "Both detectors gained 16.5 correct admissions on average per 344 photos. Most newly correct pairs were rejected.",
    "The adjusted 95% interval for the useful gain was +2.47 to +7.41 pp for each detector. False-approval changes were sparse.",
)

f = start(
    2,
    "REJECTIONS",
    "Every rejected correct pair failed the distance check",
    "Of the two disjoint failure groups below, the first meets both spacing requirements. The second also fails pointer spacing.",
)
tag(f, 0.056, 0.69, "Distance alone", sea)
tag(f, 0.324, 0.69, "Distance and pointer spacing", leaf)
ax = panel(f, [0.185, 0.233, 0.685, 0.39])
for i, r in enumerate(rows):
    a, b = [r["rejections"][k] for k in ("distance", "joint")]
    total = a + b
    ax.barh(-i, a, color=sea, height=0.60)
    ax.barh(-i, b, left=a, color=leaf, height=0.60)
    ax.text(
        a / 2,
        -i,
        f"{a}    ({100 * a / total:.1f}%)",
        ha="center",
        va="center",
        weight="bold",
        color="white",
    )
    ax.text(a + b / 2, -i, str(b), ha="center", va="center", weight="bold", color="white")
    ax.text(total + 2, -i, f"{total} missed", va="center", color=gray)
ax.set_xlim(0, 161)
ax.set_yticks(-np.arange(4), short)
ax.set_xlabel("Correct detector pairs rejected, by retained slot")
end(
    f,
    2,
    "No correct pair failed only spacing. The distance-only share exceeded 50% in all four repaired settings.",
    base,
)

f = start(
    3,
    "REFERENCE MASKS",
    "How often were both instruments right?",
    "Each highlighted rejection had both detector centers and both pointer peaks inside their assigned masks.",
)
for i, s in enumerate(short):
    x = 0.05 + 0.229 * i
    v = rows[i]["both_right_rejected"]
    count = fixed[i]["fn"]
    keyrow(f, x, 0.687, s, 0.207, green if i < 2 else sky)
    center(f, x + 0.1035, 0.561, f"{v} / {count}", cmap[i // 2], True, 23)
    center(f, x + 0.1035, 0.49, "false rejections", gray, False, 10.7)
    bar(f, x + 0.018, 0.396, 0.171, 0.038, line)
    bar(f, x + 0.018, 0.396, 0.171 * v / count, 0.038, cmap[i // 2])
    center(f, x + 0.1035, 0.323, f"{100 * v / count:.1f}%", cmap[i // 2], True, 18)
    center(f, x + 0.1035, 0.242, "both on target", gray, True, 10.6)
end(
    f,
    3,
    "Between 34 and 41 correct pairs per setting were rejected even though both methods hit both assigned targets.",
    "Distances use continuous coordinates. The binary reference checks the floored center or peak against its assigned instance mask.",
)

f = start(
    4,
    "ABLATIONS",
    "What does each relaxed check admit?",
    "Each entry shows extra correct / extra incorrect admissions over the fixed screen for the same repaired predictions.",
)
for i, s in enumerate(short):
    keyrow(f, 0.343 + i * 0.152, 0.69, s, 0.142)
for j, (k, t) in enumerate(
    [
        ("spacing", "Remove distance"),
        ("distance", "Remove both spacing checks"),
        ("omit_detector", "Remove detector spacing"),
        ("omit_pointer", "Remove pointer spacing"),
        ("exchange", "Also permit swapped matches"),
        ("complete", "Remove all geometry"),
    ]
):
    y = 0.609 - j * 0.075
    label(f, 0.051, y, t, 11.1, ink, True)
    for i, r in enumerate(rows):
        x = 0.343 + i * 0.152
        a = change(r, k, "tp")
        b = change(r, k, "fp")
        bar(f, x, y - 0.033, 0.142, 0.066, blush if b > a else "#F0F5F7")
        center(f, x + 0.071, y, f"+{a}   /   +{b}", orange if b > a else gray, True)
end(
    f,
    4,
    "Dropping distance added 65–80 correct pairs and 82–93 errors. Dropping spacing alone added only errors.",
    "Orange means more new errors than new correct pairs. These probes keep the proposals, masks and reference assignments fixed.",
)

f = start(
    5,
    "CORRESPONDENCE",
    "Would accepting swapped matches help?",
    "Permit either assignment of the pointer peaks at the original distance and spacing cutoffs. The mask labels stay in the original order.",
)
tag(f, 0.055, 0.686, "Extra correct pairs", sea)
tag(f, 0.349, 0.686, "Extra incorrect pairs", orange)
ax = panel(f, [0.19, 0.234, 0.712, 0.387])
for i, r in enumerate(rows):
    for j, metric in enumerate(["tp", "fp"]):
        v = change(r, "exchange", metric)
        c = [sea, orange][j]
        y = -i + 0.16 - j * 0.32
        ax.barh(y, v, height=0.26, color=c)
        ax.text(v + 0.37, y, str(v), color=c, va="center", weight="bold")
ax.set_xticks(range(0, 23, 2))
ax.set_yticks(-np.arange(4), short)
ax.set_xlim(0, 22)
ax.set_xlabel("Additional admissions at the same spacing rule")
end(
    f,
    5,
    "Even the most favorable order admits ten additional errors for each additional correct pair.",
    "The crossed assignment is a diagnostic. The detector still has to locate the two instances in the order requested.",
)

f = start(
    6,
    "ACCEPTANCE LIMITS",
    "Can the repaired verifier meet the original requirements?",
    "Each line joins the protected lower limit at left to the observed rate at right. Orange marks the minimum acceptable lower limit.",
)
tag(f, 0.068, 0.689, "DINO", sea)
tag(f, 0.239, 0.689, "OWLv2", leaf)
for j, (title, cut) in enumerate(
    [("Precision among accepted pairs", 90), ("Coverage over all photos", 20)]
):
    x = 0.152 + j * 0.436
    center(f, x + 0.165, 0.627, title, ink, True, 11.4)
    ax = panel(f, [x, 0.237, 0.323, 0.326])
    ax.axvline(cut, color=orange, ls="--", lw=1.8)
    for i, (r, t) in enumerate(zip(rows, fixed, strict=True)):
        a = t["tp"] + t["fp"]
        v = 100 * (a / n if j else t["tp"] / a)
        l = 100 * r["original_bounds"][j]
        c = cmap[i // 2]
        ax.plot([l, v], [-i, -i], lw=2.3, color=c)
        ax.plot(l, -i, "|", color=c, ms=15, mew=1.8)
        ax.scatter(v, -i, s=47, color=c, zorder=4)
        ax.text(
            l - 1.2, -i, f"{l:.1f}%", ha="right", va="center", color=c, weight="bold", fontsize=10.7
        )
    ax.set_yticks(-np.arange(4), short if not j else [""] * 4)
    ax.set_xlim((63, 100) if not j else (6, 30))
    ax.set_ylim(-3.5, 0.5)
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
end(
    f,
    6,
    "No setting clears either limit. The strongest lower limits are 79.32% precision and 18.86% coverage.",
    "Labels give exact lower limits under the eight original bounds. The separate 48-bound diagnostic family is available in the tables.",
)

f = start(
    7,
    "OPTIMISTIC LIMIT",
    "Can perfect additional approvals rescue the screen?",
    "Keep every existing approval. Add correct pairs one by one with no extra errors. Check both original bounds after each addition.",
)
for i, t in enumerate(["Correct now", "Correct available", "Clean additions needed", "Result"]):
    x, w = [(0.211, 0.143), (0.365, 0.155), (0.531, 0.213), (0.755, 0.182)][i]
    keyrow(f, x, 0.689, t, w)
for i, (r, t) in enumerate(zip(rows, fixed, strict=True)):
    y = 0.588 - i * 0.101
    extra = r["ceiling"]["min_clean"]
    label(f, 0.05, y, short[i], 11.5, cmap[i // 2], True)
    center(f, 0.282, y, str(t["tp"]), ink, True, 14)
    center(f, 0.443, y, str(t["fn"]), gray, False, 13.5)
    center(f, 0.637, y, "—" if extra is None else f"+{extra}", ink, True, 14)
    bar(f, 0.755, y - 0.035, 0.182, 0.07, blush if extra is None else green)
    center(
        f,
        0.846,
        y,
        "Impossible" if extra is None else "Oracle only",
        orange if extra is None else sea,
        True,
    )
end(
    f,
    7,
    "Two settings cannot pass while retaining every existing error, even if all remaining correct pairs are admitted.",
    "The two feasible counts assume access to the reference masks. A deployable rule would also need to prevent false approvals.",
)

f = start(
    8,
    "UNCERTAINTY",
    "How the two checks change the repair effect",
    "Mean of the two repair orders minus the original, in percentage points. Lines show intervals adjusted across all 28 contrasts.",
)
tag(f, 0.054, 0.697, "Grounding DINO", sea)
tag(f, 0.30, 0.697, "OWLv2", leaf)
labels = [
    "No geometry",
    "Distance only",
    "Spacing only",
    "Fixed",
    "D effect",
    "S effect",
    "Interaction",
]
for j, out in enumerate(("useful", "false")):
    x = 0.194 + j * 0.408
    center(
        f,
        x + 0.163,
        0.64,
        ["Correct approvals / all photos", "False approvals / all photos"][j],
        ink,
        True,
        11.3,
    )
    ax = panel(f, [x, 0.225, 0.318, 0.365])
    ax.axvline(0, color=gray, lw=1.0)
    ax.axhline(-3.5, color=gray, lw=0.8, ls="--")
    for u, k in enumerate(keys):
        for i, key in enumerate(["complete", "distance", "spacing", "fixed", "D", "S", "interaction"]):
            t = effects[k][out][key]
            y = -i + 0.15 - 0.30 * u
            ax.plot(t["adjusted"], [y, y], lw=2.1, color=cmap[u], solid_capstyle="round")
            ax.scatter(t["pp"], y, s=29, color=cmap[u], zorder=3, edgecolor="white", linewidths=0.5)
    ax.set_yticks(-np.arange(7), labels if j == 0 else [""] * 7)
    ax.set_xlim((-22, 33) if j == 0 else (-46, 42))
    ax.set_ylim(-6.5, 0.52)
    ax.tick_params(axis="both", labelsize=10.4, pad=4)
end(
    f,
    8,
    "The fixed screen preserves a +4.80 pp gain. Changes in false approvals are sparse and uncertain.",
    "The lower three rows describe how enabling each check changes the repair effect, with each photo held together in resampling.",
)
