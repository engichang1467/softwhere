"""Draw only public synthetic evidence. No cloud resources required."""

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


h = data("results")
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
    label(f, 0.081, 0.927, "SOFTWHERE     /     PR 110     /     " + section, 11.2, sea, True)
    label(f, 0.95, 0.927, f"{i:02d}   /   05", 11, gray, True, "right")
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


models = h["models"]
pairs = data("decisions")
panel = data("panel")
assert h["pass"]
keys = ["full", "noun", "blind", "sorted"]
captions = ["Full phrase", "Noun only", "Phrase blind", "Order stripped"]
names = ["dino", "owl"]
colors = [sea, leaf]
titles = ["Grounding DINO", "OWLv2"]


def tag(f, x, y, t, c):
    bar(f, x, y - 0.007, 0.012, 0.014, c)
    label(f, x + 0.019, y, t, 11.5, c, True)


def legend(f):
    tag(f, 0.055, 0.706, "Grounding DINO", sea)
    tag(f, 0.287, 0.706, "OWLv2", leaf)


f = start(
    1,
    "PAIRED GROUNDING",
    "Both detectors passed all 32 full-phrase scenes",
    "Success requires both queries to land inside their assigned masks. Bars show exact 95% scene intervals.",
)
legend(f)
ax = f.add_axes([0.215, 0.242, 0.694, 0.407])
style(ax, "x")
ax.set_xlim(-3, 111)
ax.set_ylim(3.6, -0.75)
ax.set_yticks(range(4), captions, fontsize=12)
ax.set_xticks([0, 25, 50, 75, 100])
ax.xaxis.set_major_formatter(PercentFormatter(100, 0))
ax.axvline(75, color=orange, ls="--", lw=1.5)
ax.text(
    75,
    -0.56,
    "24 of 32",
    color=orange,
    ha="center",
    weight="bold",
    bbox=dict(fc="white", ec="none", pad=2),
)
for i, k in enumerate(keys):
    for j, (n, c) in enumerate(zip(names, colors)):
        s = models[n]["scores"][k]
        y = i + (j - 0.5) * 0.345
        a, b = np.array(s["interval"]) * 100
        x = 100 * s["both"] / 32
        ax.hlines(y, a, b, color=c, lw=3, zorder=2)
        ax.vlines([a, b], y - 0.062, y + 0.062, color=c, lw=1.6)
        ax.scatter(x, y, s=87, c=c, ec="white", lw=0.9, zorder=3)
        ax.text(
            max(78, b + 2.3) if 72 < b + 2.3 < 76 else b + 2.3,
            y,
            f"{s['both']}/32",
            va="center",
            fontsize=11.4,
            weight="bold",
            color=c,
        )
finish(
    f,
    "01-paired-success",
    "The strongest control reached 17 of 32. The full-phrase interval runs from 89.1% to 100%.",
    "32 independent scenes per detector   /   Same masks across conditions   /   Order stripped reuses the full predictions",
)

f = start(
    2,
    "POINT OUTCOMES",
    "The noun alone cannot tell the targets apart",
    "Correct, alternate and outside count all 64 requests per condition. Both predictions must be correct for a scene to pass.",
)
tag(f, 0.056, 0.699, "Assigned mask", sea)
tag(f, 0.28, 0.699, "Alternate mask", leaf)
tag(f, 0.513, 0.699, "Outside both masks", orange)
for j, (n, t) in enumerate(zip(names, titles)):
    off = 0.203 + 0.397 * j
    label(f, off + 0.163, 0.626, t, 12.5, ink, True, "center")
    for i, k in enumerate(keys):
        y = 0.523 - i * 0.097
        if j == 0:
            label(f, 0.053, y, captions[i], 11.6, ink, True)
        x = off
        s = models[n]["scores"][k]
        for col, c in zip(["hit", "other", "outside"], [sea, leaf, orange]):
            num = s[col]
            if not num:
                continue
            w = 0.337 * num / 64
            bar(f, x, y - 0.031, w, 0.062, c)
            label(f, x + w / 2, y, str(num), 11.4, "white", True, "center")
            x += w
finish(
    f,
    "02-point-outcomes",
    "Both noun-only queries returned the same point. One point hit per scene still means zero paired successes.",
    "No unavailable slots   /   Exact native pixel masks   /   Other detector outputs did not enter the prompts",
)

f = start(
    3,
    "PAIRED COMPARISONS",
    "The advantage persists against two distinct proposals",
    "Within each scene, compare full phrases with the same detector under a control. Both predictions use the same image.",
)
tag(f, 0.053, 0.709, "Full alone succeeds", sea)
tag(f, 0.30, 0.709, "Tied outcome", gray)
label(f, 0.728, 0.704, "Difference", 10.6, ink, True)
label(f, 0.853, 0.704, "Holm p", 10.6, ink, True)
for i, r in enumerate(h["comparisons"]):
    y = 0.613 - i * 0.068 - (i // 3) * 0.047
    t = titles[names.index(r["model"])] if i % 3 == 0 else ""
    if t:
        label(f, 0.049, y, t, 10.7, leaf, True)
    label(f, 0.213, y, captions[keys.index(r["control"])], 11.3, ink, True)
    x = 0.371
    for what, c, tc in [("wins", sea, "white"), ("ties", line, ink)]:
        a = r[what]
        if a:
            w = 0.315 * a / 32
            bar(f, x, y - 0.024, w, 0.048, c)
            label(f, x + w / 2, y, str(a), 11.2, tc, True, "center")
            x += w
    label(f, 0.728, y, f"+{r['pp']:.2f} pp", 11.3, ink, True)
    label(f, 0.853, y, f"{r['adjusted']:.2e}", 11.3, ink, True)
finish(
    f,
    "03-paired-contrasts",
    "No scene was won by a control alone. The prespecified pass rule uses counts, independently of these p-values.",
    "Six one-sided exact McNemar comparisons    /    Holm adjustment    /    pp = percentage points",
)

f = start(
    4,
    "SCENE BY SCENE",
    "Where did the control assign the wrong color?",
    "Each column is one scene. Both rows for a condition use the same two masks and query order.",
)
for x, t, c in [
    (0.055, "Both correct", sea),
    (0.27, "Reversed", leaf),
    (0.46, "Same target", orange),
    (0.69, "Other outcome", "#657288"),
]:
    tag(f, x, 0.706, t, c)
group = {
    "both": (sea, "+"),
    "reversed": (leaf, "R"),
    "collapsed": (orange, "C"),
    "residual": ("#657288", "·"),
}
for i in range(32):
    x = 0.259 + i * 0.02155
    label(f, x + 0.009, 0.642, f"{i + 1:02d}", 8.2, gray, False, "center")
    for j, n in enumerate(names):
        for a, k in enumerate(keys):
            y = 0.576 - a * 0.108 - j * 0.046
            if not i:
                if not j:
                    label(f, 0.046, y - 0.022, captions[a], 10.7, ink, True)
                label(f, 0.207, y, ["DINO", "OWL"][j], 9, gray, True)
            event = next(
                r["pair"] for r in pairs if r["scene"] == i and r["model"] == n and r["arm"] == k
            )
            c, m = group[event]
            bar(f, x, y - 0.020, 0.0196, 0.04, c)
            label(f, x + 0.0097, y, m, 9.8, "white", True, "center")
finish(
    f,
    "04-scene-outcomes",
    "The phrase-blind DINO proposals covered both shapes every time. Fifteen assignments were reversed.",
    "Display IDs run from 01 to 32, in generator order. C = both centers on the same instance. Dots include off-target points.",
)

f = start(
    5,
    "SCENE MIX",
    "The full phrases passed across both shapes and layouts",
    "Counts are complete paired successes. The same 32 scenes contribute to each partition.",
)
groups = ["circle", "square", "horizontal", "vertical"]
for j, title in enumerate(titles):
    label(f, 0.4 + j * 0.36, 0.672, title, 13, ink, True, "center")
for j in range(8):
    label(
        f,
        0.265 + j * 0.09,
        0.603,
        ["Full", "Noun", "Blind", "Sorted"][j % 4],
        10.3,
        gray,
        True,
        "center",
    )
for i, k in enumerate(groups):
    y = 0.51 - i * 0.087 - (i // 2) * 0.036
    label(f, 0.047, y, k.title(), 12.4, ink, True)
    for j in range(8):
        row = models[names[j // 4]]["strata"][k]
        total = row["n"]
        val = row[keys[j % 4]]
        x = 0.265 + j * 0.09
        color = [sea, leaf][j // 4]
        tone = np.array(mpl.colors.to_rgb(color)) * val / total * 0.9 + np.ones(3) * (
            1 - val / total * 0.9
        )
        bar(f, x - 0.042, y - 0.04, 0.083, 0.078, tone)
        label(
            f, x, y, f"{val}/{total}", 11.4, ("white" if val >= 0.79 * total else ink), True, "center"
        )
finish(
    f,
    "05-shape-layout",
    "All full-phrase cells were at ceiling. The sample cannot distinguish the two detectors by accuracy.",
    "14 circle and 18 square scenes   /   15 horizontal and 17 vertical layouts   /   Descriptive only",
)
