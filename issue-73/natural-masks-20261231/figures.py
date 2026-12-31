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
v = data("performance")
power = data("power")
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
    label(f, 0.081, 0.927, "SOFTWHERE     /     PR 111     /     " + section, 11.2, sea, True)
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
pointer = h["pointer"]
models = [d, o]


def tag(f, x, y, t, c):
    bar(f, x, y - 0.007, 0.012, 0.014, c)
    label(f, x + 0.019, y, t, 11, c, True)


def legend(f):
    tag(f, 0.055, 0.704, "Grounding DINO", sea)
    tag(f, 0.292, 0.704, "OWLv2", leaf)


def pct(x):
    return "N/A" if x is None else f"{100 * x:.1f}%"


f = start(
    1,
    "EXACT POWER",
    "450 photos clear the planning target at 30% discordance",
    "Probability both detectors beat their controls under a +10 percentage point effect. Curves are conservative lower bounds.",
)
ax = f.add_axes([0.105, 0.252, 0.56, 0.43])
style(ax, "y")
for q, c in [(0.2, gray), (0.3, sea), (0.4, leaf), (0.5, orange)]:
    sub = [r for r in power if r["discordance"] == q and r["difference"] == 0.10]
    ax.plot([r["n"] for r in sub], [r["joint_lower"] for r in sub], color=c, lw=2.6, marker="o", ms=4)
ax.set_ylim(-0.025, 1.04)
ax.set_xlim(235, 612)
ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
ax.set_xticks([250, 300, 350, 400, 450, 500, 600])
ax.set_xlabel("Independent photographs", labelpad=9)
ax.axhline(0.80, color=orange, ls="--", lw=1.2)
ax.axvline(450, color=gray, ls=":", lw=1.2)
label(f, 0.707, 0.655, "DISCORDANCE", 10.8, gray, True)
label(f, 0.936, 0.655, "AT 450", 10.8, gray, True, "right")
for j, (q, c) in enumerate([(0.2, gray), (0.3, sea), (0.4, leaf), (0.5, orange)]):
    a = next(r for r in power if r["discordance"] == q and r["difference"] == 0.10 and r["n"] == 450)
    y = 0.564 - j * 0.081
    tag(f, 0.708, y, pct(q), c)
    label(f, 0.938, y, f"{100 * a['joint_lower']:.2f}%", 12.5, c, True, "right")
finish(
    f,
    "01-power",
    "At 450 the lower bound is 94.16% in the planned case and 67.73% at 50% discordance.",
    "Exact conditional McNemar cutoffs   /   One-sided 0.025 per detector   /   Dashed line at 80%   /   No independence assumed across detectors",
)

f = start(
    2,
    "ENROLLMENT",
    "450 photographs qualified from 1,971 screened",
    "Each accepted image has two objects of the same annotated category, different color labels and two disjoint instance masks.",
)
labels = ["Enrolled", "Unstable color", "Same color", "Mask or geometry"]
vals = [v[k] for k in ("photo_count", "color_unstable", "same_color", "geometric_rejects")]
for i, (desc, num) in enumerate(zip(labels, vals)):
    y = 0.619 - i * 0.102
    label(f, 0.056, y, desc, 11.6, ink, True)
    bar(f, 0.262, y - 0.025, 0.358, 0.05, sky)
    bar(f, 0.262, y - 0.025, 0.358 * num / 800, 0.05, sea if i == 0 else leaf)
    label(f, 0.642, y, f"{num:,}", 12.4, ink, True)
bar(f, 0.733, 0.245, 0.219, 0.453, green)
label(f, 0.761, 0.629, "SCREEN YIELD", 10, sea, True)
label(f, 0.761, 0.534, pct(v["photo_count"] / v["screened"]), 23, ink, True)
label(f, 0.761, 0.438, "450 author profiles", 11, ink, True)
label(f, 0.761, 0.376, "52 object categories", 11, ink)
label(f, 0.761, 0.309, "13 prefetched, unused", 11, ink)
finish(
    f,
    "02-enrollment",
    "Both color rules reject many candidates. The final cohort favors distinguishable colors and separated instances.",
    "Google Open Images training annotations   /   3,314 source-author candidates   /   No held-out split or raw image is shown",
)

f = start(
    3,
    "CORRESPONDENCE",
    "Does keeping the original assignment improve paired hits?",
    "The comparison keeps the predicted points fixed and changes their pairing with requests. Both targets must be hit.",
)
legend(f)
rows = [
    ("Full color phrase", d["counts"]["color"], o["counts"]["color"]),
    ("Order stripped", d["counts"]["sorted"], o["counts"]["sorted"]),
]
ax = f.add_axes([0.216, 0.285, 0.436, 0.348])
style(ax, "x")
ax.set_xlim(0, 1)
ax.set_ylim(1.57, -0.57)
ax.set_yticks([0, 1], [r[0] for r in rows], fontsize=12)
ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
for j, c in enumerate(cmap):
    for i, row in enumerate(rows):
        z = row[j + 1]
        y = i + (j - 0.5) * 0.40
        a, b = z["ci"]
        ax.hlines(y, a, b, color=c, lw=2)
        ax.vlines([a, b], y - 0.05, y + 0.05, color=c)
        ax.scatter(z["both"] / 450, y, c=c, s=73, ec="white", lw=1.2, zorder=3)
        ax.text(
            min(b + 0.023, 0.82),
            y,
            pct(z["both"] / 450),
            color=c,
            weight="bold",
            fontsize=11.2,
            va="center",
        )
bar(f, 0.707, 0.221, 0.24, 0.463, sky)
label(f, 0.733, 0.627, "PAIRED GAIN", 10.9, gray, True)
for j, r in enumerate(models):
    x = r["primary"]
    lo, hi = x["bootstrap"][2:]
    y = 0.549 - j * 0.179
    label(f, 0.733, y, title[j], 10.8, cmap[j], True)
    label(f, 0.733, y - 0.06, f"{x['effect_pp']:+.2f} pp", 16.2, ink, True)
    label(f, 0.733, y - 0.119, f"97.5%   [{lo:+.2f}, {hi:+.2f}]", 10.5, gray)
finish(
    f,
    "03-correspondence",
    "A paired gain here concerns point-to-mask assignment. It does not estimate a reader or selector effect.",
    "Bars show exact 95% intervals per rate. Gain intervals use the same 50,000 whole-photo bootstrap draws. Units are percentage points.",
)

f = start(
    4,
    "PROMPT CONTROLS",
    "Paired mask success by request type",
    "Color, layout and noun controls use 450 photographs. Relative size uses only the 252 pairs with area ratio at least 1.5.",
)
legend(f)
for k, txt in enumerate(
    ["Color", "Order stripped", "Phrase blind", "Noun only", "Position", "Size", "Position prior"]
):
    key = ["color", "sorted", "blind", "noun", "axis", "size", "spatial"][k]
    x = 0.232 + k * 0.101
    label(f, 0.055, 0.641 - 0.061 * k, txt, 11.1, ink, True)
    for m, model in enumerate(models):
        t = model["counts"][key]
        frac = t["both"] / t["n"]
        x = 0.245 + 0.366 * m
        y = 0.641 - 0.061 * k
        bar(f, x, y - 0.015, 0.244, 0.030, line)
        if frac:
            bar(f, x, y - 0.015, 0.244 * frac, 0.03, cmap[m])
        label(f, x + 0.254, y, pct(frac), 11, cmap[m], True)
label(f, 0.245, 0.704, "", 10)
finish(
    f,
    "04-control-levels",
    "Position and size prompts are secondary checks. The position prior uses the requested side without an image.",
    "Noun only repeats one prediction. Phrase blind ranks two distinct proposals. Order stripped keeps the full proposals.",
)

f = start(
    5,
    "INSTANCE ERRORS",
    "What happened to the two requested targets?",
    "Every color request pair falls into one of four categories. A single assigned hit is insufficient for paired success.",
)
cc = [sea, leaf, orange, "#747F93"]
titles = ["Both correct", "Both reversed", "Same target", "Other"]
for i, t in enumerate(titles):
    tag(f, 0.055 + 0.235 * i, 0.695, t, cc[i])
for j, r in enumerate([d["counts"]["color"], o["counts"]["color"], pointer["color"]]):
    y = 0.56 - j * 0.119
    x = 0.246
    label(f, 0.054, y, (title + ["CLIPSeg"])[j], 12.5, ink, True)
    for i, k in enumerate(("both", "reversed", "collapsed", "residual")):
        v0 = r[k]
        if v0:
            w = 0.684 * v0 / 450
            bar(f, x, y - 0.036, w, 0.072, cc[i])
            if v0 >= 27:
                label(f, x + w / 2, y, str(v0), 11.5, "white", True, "center")
            x += w
label(f, 0.245, 0.212, "0", 10.3, gray)
label(f, 0.93, 0.212, "450 photos per model", 10.3, gray, False, "right")
finish(
    f,
    "05-point-errors",
    "Same-target collapse accounts for 258 DINO pairs and 190 OWLv2 pairs. Reordering these points cannot rescue them.",
    "Other includes a point outside the two masks or a missing point. Totals for every segment appear in the report.",
)

f = start(
    6,
    "VERIFIER SAFETY",
    "Can a separate point prediction certify both hits?",
    "Acceptance needs within-request agreement and separation between the two requests. Every accept and every reject was scored.",
)
legend(f)
for j, (key, goal, t) in enumerate(
    [("precision", 0.90, "Accepted precision"), ("coverage", 0.20, "Coverage")]
):
    off = 0.09 + 0.476 * j
    label(f, off, 0.62, t, 13.3, ink, True)
    ax = f.add_axes([off, 0.285, 0.368, 0.268])
    style(ax, "x")
    ax.set_xlim(-0.02, 1.04)
    ax.set_ylim(-0.4, 1.5)
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.axvline(goal, color=orange, ls="--", lw=1.5)
    for k, m in enumerate(models):
        y = 1 - k
        s = m["proxy"]
        point = s[key]
        lower = s[key + "_lower"]
        ax.text(
            0.005,
            y + 0.205,
            f"{title[k]}   {pct(point)}   /   lower {pct(lower)}",
            fontsize=10.6,
            color=cmap[k],
            weight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=1),
        )
        if point is not None:
            ax.hlines(y, lower, point, color=cmap[k], lw=3)
            ax.vlines(lower, y - 0.07, y + 0.07, color=cmap[k], lw=2)
            ax.scatter([point], [y], c=cmap[k], s=55, zorder=3)
    label(f, off, 0.19, f"Required lower limit   {goal:.0%}", 10.2, orange, True)
finish(
    f,
    "06-verification",
    "Both models fell short of the coverage limit. Only OWLv2 met the required lower bound on precision.",
    "One-sided exact binomial limits, 0.0125 per bound   /   Target precision 90%   /   Target coverage 20%",
)

f = start(
    7,
    "STRATA",
    "Do the results vary with target area and clutter?",
    "Rates are rounded to five percentage points. Panels use the smaller mask and presence of other segmented classes.",
)
for j, t in enumerate(title):
    label(f, 0.413 + j * 0.357, 0.683, t, 13, ink, True, "center")
for j in range(8):
    label(
        f,
        0.28 + j * 0.09,
        0.616,
        ["Full", "Sorted", "Blind", "Accept"][j % 4],
        10.4,
        gray,
        True,
        "center",
    )
for i, (g, txt) in enumerate(
    zip(
        ("small", "medium", "large", "other_labels", "pair_label_only"),
        ("Below 5%", "5% to below 10%", "At least 10%", "Other labels", "Pair label only"),
    )
):
    y = 0.548 - i * 0.071 - (i // 3) * 0.041
    count = d["strata"][g]["n"]
    label(f, 0.05, y, txt, 10.8, ink, True)
    label(f, 0.225, y, str(count), 10.7, gray, False, "right")
    for j in range(8):
        x = 0.28 + j * 0.09
        score = models[j // 4]["strata"][g]["rates"][j % 4]
        mix = score * 0.009
        rgb = mix * np.array(mpl.colors.to_rgb(cmap[j // 4])) + (1 - mix) * np.ones(3)
        bar(f, x - 0.042, y - 0.032, 0.084, 0.064, rgb)
        label(f, x, y, f"{score}%", 10.6, "white" if score >= 68 else ink, True, "center")
finish(
    f,
    "07-subgroups",
    "The first three rows and the last two rows partition the same 450 photos in different ways.",
    "Full, sorted and blind show paired success. Accept shows agreement coverage, independent of the two reference masks.",
)

f = start(
    8,
    "ROBUSTNESS",
    "How far can three borderline photos move the result?",
    "Each line spans every reachable result if any three photos change outcome. These are sensitivity ranges, not confidence intervals.",
)
for j, m in enumerate(models):
    x = 0.055 + j * 0.46
    c = cmap[j]
    label(f, x, 0.664, title[j], 14, c, True)
    for i, (k, t) in enumerate(
        [
            ("gain", "Paired gain"),
            ("p", "One-sided p"),
            ("precision_lower", "Precision limit"),
            ("coverage_lower", "Coverage limit"),
        ]
    ):
        a, b = m["sensitivity"][k]
        v0 = (
            f"{a:+.2f} to {b:+.2f} pp"
            if k == "gain"
            else f"{a:.3g} to {b:.3g}"
            if k == "p"
            else f"{a:.1%} to {b:.1%}"
        )
        y = 0.551 - i * 0.088
        bar(f, x, y - 0.034, 0.419, 0.069, green if not j else sky)
        label(f, x + 0.012, y, t, 10.9, ink, True)
        label(f, x + 0.405, y, v0, 11.3, c, True, "right")
finish(
    f,
    "08-sensitivity",
    "No photo was redrawn or relabeled. This check keeps the complete denominator of 450 fixed.",
    "Enrollment check   /   Three color decisions differed with integer HSV   /   Perturbations were registered before model results",
)
