"""Draw only public aggregated measurements. No cloud resources required."""

import json
from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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
    label(f, 0.081, 0.927, "SOFTWHERE     /     PR 112     /     " + section, 11.2, sea, True)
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


def horizontal(f, rows, labels):
    for j, name in enumerate(title):
        off = 0.265 + 0.352 * j
        c = cmap[j]
        label(f, off, 0.705, name, 12.6, c, True)
        for i, (a, t) in enumerate(zip(rows, labels, strict=True)):
            y = 0.615 - i * 0.38 / (len(rows) - 1)
            val = a[j]
            if not j:
                label(f, 0.048, y, t, 11.4, ink, True)
            bar(f, off, y - 0.020, 0.233, 0.040, line)
            if val > 0:
                bar(f, off, y - 0.020, 0.233 * val / 450, 0.040, c)
            label(f, off + 0.243, y, f"{val:g}", 11.1, c, True)


f = start(
    1,
    "CANDIDATE SETS",
    "Most target pairs exist in the four saved points",
    "Counts out of 450 photos. Top predictions are observed. The lower three rows let the reference masks select the best pair.",
)
keys = ["top", "assigned", "matching", "union"]
horizontal(
    f,
    [[m["reach"][k] for m in models] for k in keys],
    ["Original top points", "Keep request ownership", "Allow assignment swap", "Pool both requests"],
)
finish(
    f,
    "01-reachability",
    "Keeping each request’s own candidates reaches 391 DINO and 377 OWLv2 pairs with an answer key.",
    "Each request supplies its top proposal and one spatially distinct alternate. The last three rows are upper bounds.",
)

f = start(
    2,
    "COLLAPSE",
    "Both requests often have the missing target in reserve",
    "Restrict to photos where the top points hit one instance. Count which alternates reach the other mask.",
)
labels = ["Both alternates", "Wrong slot only", "Correct slot only", "Neither"]
colors = [sea, leaf, orange, "#727F92"]
for j, t in enumerate(labels):
    tag(f, 0.054 + 0.225 * j, 0.68, t, colors[j])
for i, m in enumerate(models):
    x = 0.218
    y = 0.528 - 0.197 * i
    r = m["reach"]
    label(f, 0.051, y + 0.02, title[i], 12.4, ink, True)
    label(f, 0.051, y - 0.035, f"{r['collapsed']} collapses", 11.3, gray)
    for j, k in enumerate(("both_alt", "wrong_only", "right_only", "neither")):
        val = r[k]
        w = 0.687 * val / r["collapsed"]
        bar(f, x, y - 0.042, w, 0.084, colors[j])
        if w >= 0.045:
            label(f, x + w / 2, y, str(val), 12, "white", True, "center")
        else:
            bar(f, x + w / 2, y + 0.04, 0.001, 0.028, colors[j])
            label(f, x + w / 2, y + 0.082, str(val), 10.2, colors[j], True, "center")
        x += w
    label(
        f,
        0.218,
        y - 0.085,
        f"Correct ownership can rescue {r['collapsed_saved']}/{r['collapsed']} ({r['collapsed_saved'] / r['collapsed']:.1%})",
        11.8,
        ink,
        True,
    )
finish(
    f,
    "02-same-target",
    "The slot that missed can recover the target in about 88% of DINO and 89% of OWLv2 collapses.",
    "Wrong and correct refer to the original requests. An alternate can hit the other mask even when it belongs to the wrong request.",
)

f = start(
    3,
    "FIXED REPAIR",
    "A simple overlap rule recovers many pairs without masks",
    "Expected correct photos out of 450. Use each choice of retained request with equal probability. No best-choice selection.",
)
arms = ["generic", "noun", "incumbent", "displaced"]
horizontal(
    f,
    [[m["reach"]["top"] for m in models]]
    + [[m["policies"][k]["success"] for m in models] for k in arms],
    [
        "Keep both top points",
        "Generic alternate",
        "Noun alternate",
        "Kept request’s alternate",
        "Replaced request’s own",
    ],
)
finish(
    f,
    "03-fixed-repair",
    "The replaced request’s own alternate wins over generic. Noun-only and kept-request alternatives are close.",
    "Trigger at top-box IoU above 0.50. Attempt only one replacement. Decimal values average both choices of which request to keep.",
)

f = start(
    4,
    "PAIRED INFERENCE",
    "All six registered lower limits are above zero",
    "Differences in percentage points. Intervals use the same 50,000 resamples of complete photographs for both detectors.",
)
legend(f)
ax = f.add_axes([0.283, 0.244, 0.496, 0.407])
style(ax, "x")
ax.set_xlim(-1, 50)
ax.set_xticks([0, 10, 20, 30, 40, 50])
ax.set_yticks(
    [0, 1, 2],
    [
        "Proposal room minus\nfalse rejections",
        "Own repair minus\nunchanged",
        "Own repair minus\ngeneric repair",
    ],
    fontsize=11.8,
)
ax.set_ylim(2.54, -0.57)
for i, k in enumerate(["priority", "repair_top", "repair_generic"]):
    for j, m in enumerate(models):
        p, a, b, l, u = m["estimates"][k]
        y = i + (j - 0.5) * 0.4
        c = cmap[j]
        ax.hlines(y, l, u, color=c, lw=1.6)
        ax.hlines(y, a, b, color=c, lw=5)
        ax.vlines([l, u], y - 0.074, y + 0.074, color=c, lw=1.4)
        ax.scatter(p, y, s=65, ec="white", lw=1, c=c, zorder=4)
        ax.text(
            51,
            y,
            f"{p:+.2f}  [{l:.2f}, {u:.2f}]",
            va="center",
            ha="left",
            fontsize=10.8,
            color=c,
            weight="bold",
            clip_on=False,
        )
finish(
    f,
    "04-paired-effects",
    "The rule qualifies for a fresh test. Its advantage over simpler noun and kept-request controls is still open.",
    "Thick lines are nominal 95% limits. Thin bars and printed bounds use 99.1667% intervals for six comparisons. Seed 112.",
)

f = start(
    5,
    "BOTH BLIND ORDERS",
    "Assignment still helps after averaging both blind orders",
    "All values use 450 photos. The exact comparison averages both possible assignments of the same two points.",
)
names = ["Original assignment", "One coordinate order", "Mean of both orders"]
for j, m in enumerate(models):
    r = m["reach"]
    left = 0.065 + 0.471 * j
    c = cmap[j]
    label(f, left, 0.678, title[j], 13.3, c, True)
    for i, t in enumerate([r["top"], [70, 98][j], r["order_mean"]]):
        x = left + 0.136 * i
        bar(f, x, 0.305, 0.103, t / 200 * 0.276, c if i == 0 else "#BCCBD9")
        label(
            f,
            x + 0.0515,
            0.343 + t / 200 * 0.276,
            pct(t / 450),
            12.2,
            c if i == 0 else gray,
            True,
            "center",
        )
        label(
            f,
            x + 0.0515,
            0.257,
            ["Assigned", "One order", "Both orders"][i],
            10.2,
            ink,
            True,
            "center",
        )
    label(
        f, left, 0.195, f"Exact advantage   +{m['estimates']['exact_gain'][0]:.2f} pp", 11.6, c, True
    )
finish(
    f,
    "05-order-averaging",
    "A blind assignment can succeed on only one of two orders when the top points already cover both masks.",
    "The original single-order figures are from PR #111. Incomplete coverage contributes zero under both assignments.",
)

f = start(
    6,
    "FALSE REJECTIONS",
    "Most false rejections came from distance alone",
    "Mutually exclusive reasons among valid pairs rejected by the original CLIPSeg screen. Neither detector was rerun.",
)
for j, t in enumerate(["Distance alone", "Separation alone", "Both checks"]):
    tag(f, 0.056 + 0.287 * j, 0.707, t, [sea, orange, leaf][j])
for i, m in enumerate(models):
    r = m["verification"]
    x = 0.211
    y = 0.54 - i * 0.206
    label(f, 0.054, y + 0.02, title[i], 12, ink, True)
    label(f, 0.054, y - 0.034, f"{r['fn']} valid rejects", 10.9, gray)
    for j, k in enumerate(("distance", "separation", "joint")):
        t = r[k]
        w = 0.70 * t / r["fn"]
        bar(f, x, y - 0.039, w, 0.078, [sea, orange, leaf][j])
        if j != 1:
            label(f, x + w / 2, y, f"{t}    ({t / r['fn']:.1%})", 11.8, "white", True, "center")
        else:
            label(f, x + w / 2, y + 0.073, str(t), 11, orange, True, "center")
        x += w
    label(
        f,
        0.212,
        y - 0.087,
        f"CLIPSeg itself hit both targets in {r['pointer_correct']} of these {r['fn']} cases.",
        11,
        ink,
        True,
    )
finish(
    f,
    "06-false-rejections",
    "Only one false rejection per detector involved separation alone. There were no missing pointer results.",
    "Distance is between the detector and pointer on each request. Separation is within the detector or within the pointer pair.",
)

f = start(
    7,
    "OMISSION AUDIT",
    "Omitting a check also admits new errors",
    "Additional accepted photographs on the original top predictions. Removing one condition cannot fix a failure of both.",
)
tag(f, 0.056, 0.7, "Additional correct accepts", sea)
tag(f, 0.36, 0.7, "Additional false accepts", orange)
for j, m in enumerate(models):
    v0 = m["verification"]
    for i, k in enumerate(["distance", "separation"]):
        y = 0.596 - 0.112 * i - 0.254 * j
        if i == 0:
            label(f, 0.049, y, title[j], 11.4, ink, True)
        label(f, 0.201, y, ["Omit distance", "Omit separation"][i], 11.3, ink)
        for s, t in enumerate([v0[k], v0["extra_fp_without_" + k]]):
            x = 0.365 + 0.304 * s
            bar(f, x, y - 0.023, 0.235, 0.046, line)
            bar(f, x, y - 0.023, 0.235 * t / 70, 0.046, [sea, orange][s])
            label(f, x + 0.244, y, str(t), 12.4, [sea, orange][s], True)
finish(
    f,
    "07-verifier-cost",
    "Removing separation alone would admit 61 false pairs for DINO and 35 for OWLv2, for one valid pair each.",
    "Diagnostic omissions use the same 0.10 diagonal boundaries. The original verifier remains unchanged and unapproved.",
)

f = start(
    8,
    "STRATA",
    "Collapse, recoverable pairs and rejected valid pairs",
    "Rates rounded to five percentage points. The first three rows and last two rows partition the same 450 photos.",
)
for j, t in enumerate(title):
    label(f, 0.409 + j * 0.366, 0.683, t, 13, ink, True, "center")
for j in range(8):
    label(
        f,
        0.269 + j * 0.091,
        0.616,
        ["Collapse", "Room", "FN / all", "FN / valid"][j % 4],
        10.1,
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
    y = 0.548 - i * 0.071 - (i // 3) * 0.04
    count = d["groups"][g]["n"]
    label(f, 0.05, y, txt, 10.8, ink, True)
    label(f, 0.213, y, str(count), 10.7, gray, False, "right")
    for j in range(8):
        x = 0.269 + j * 0.091
        score = models[j // 4]["groups"][g][("collapse", "room", "fn", "fn_given_valid")[j % 4]]
        mix = (score or 0) * 0.011
        rgb = mix * np.array(mpl.colors.to_rgb(cmap[j // 4])) + (1 - mix) * np.ones(3)
        bar(f, x - 0.043, y - 0.032, 0.086, 0.064, rgb if score is not None else "#F0F3F6")
        label(
            f,
            x,
            y,
            f"{score}%" if score is not None else "—",
            10.6,
            (ink if score is not None else gray),
            True,
            "center",
        )
finish(
    f,
    "08-subgroup-rates",
    "Room is the additional pair coverage possible with an answer key. FN means a rejected valid detector pair.",
    "Groups use the smaller instance area or additional class labels. A dash indicates a withheld partition, never zero.",
)
