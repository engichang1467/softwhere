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
    label(f, 0.081, 0.927, "SOFTWHERE     /     PR 115     /     " + section, 11.2, sea, True)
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
power = data("power")
names = ["DINO", "OWLv2"]
keys = ["dino", "owl"]
labels = ["DINO    /    1", "DINO    /    2", "OWLv2    /    1", "OWLv2    /    2"]
slots = ["original", "first", "second"]
six = [h["cells"][k][z] for k in keys for z in slots]
rows = [six[i] for i in [1, 2, 4, 5]]
plots = [
    "01-useful-admissions",
    "02-paired-gains",
    "03-approval-movements",
    "04-safety-limits",
    "05-radius-changes",
    "06-verifier-errors",
    "07-paired-power",
    "08-joint-power",
]


def end(f, i, t, b):
    finish(f, plots[i - 1], t, b)


def center(f, x, y, t, c=ink, bold=False, sz=11.4):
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
    center(f, x + w / 2, y, title, ink, True, 10.6)


def pct(x):
    return "n/a" if x is None else f"{100 * x:.2f}%"


def sign(x):
    return f"{x:+.2f}"


def pair_key(f):
    tag(f, 0.06, 0.688, "Fixed distance", leaf)
    tag(f, 0.31, 0.688, "Half of predicted box diagonal", sea)


def paired_bars(f, fn, number=False):
    v = np.array([[fn(row[k]) for row in rows] for k in ("fixed", "scale")])
    high = max(v.max(), 1)
    ax = panel(f, [0.185, 0.234, 0.716, 0.384])
    for j, c in enumerate([leaf, sea]):
        ys = -np.arange(4) + 0.167 - j * 0.334
        ax.barh(ys, v[j], height=0.26, color=c)
        for y, t in zip(ys, v[j], strict=True):
            ax.text(
                t + 0.016 * high,
                y,
                str(int(t)) if number else f"{t:.2f}%",
                va="center",
                weight="bold",
                fontsize=10.55,
                color=c,
            )
    ax.set_yticks(-np.arange(4), labels)
    ax.set_ylim(-3.51, 0.51)
    ax.set_xlim(0, high * 1.215)
    if not number:
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    return ax


foot = f"Open Images training split   /   {n} fresh photos   /   1 and 2 identify the original box kept during overlap repair."
f = start(
    1,
    "PRIMARY OUTCOME",
    "How many correct pairs did each rule approve?",
    "Useful yield counts photos on which both detector centers hit the assigned masks and the screen accepts the pair.",
)
pair_key(f)
ax = paired_bars(f, lambda t: 100 * t["useful"])
ax.set_xlabel("Correct approvals as a share of all photographs")
gains = [r["effects"]["useful"]["pp"] for r in rows]
end(
    f,
    1,
    f"Changing the radius moved useful yield by {sign(min(gains))} to {sign(max(gains))} percentage points across the four repaired settings.",
    foot,
)

f = start(
    2,
    "PAIRED COMPARISONS",
    "Is the change consistent across photographs?",
    "Scale-aware minus fixed useful yield. Each comparison uses the same photos, predicted boxes, pointer peaks and reference order.",
)
tag(f, 0.054, 0.683, "Nominal 95% interval", sea)
tag(f, 0.345, 0.683, "Bonferroni interval", leaf)
tag(f, 0.663, 0.683, "Zero change", orange)
ax = panel(f, [0.19, 0.245, 0.691, 0.366])
ax.axvline(0, color=orange, ls="--", lw=1.5)
vals = [r["effects"]["useful"] for r in rows]
lo = min(0, min(r["adjusted"][0] for r in vals))
hi = max(0, max(r["adjusted"][1] for r in vals))
span = max(hi - lo, 1.0)
ax.set_xlim(lo - 0.09 * span, hi + 0.21 * span)
for i, t in enumerate(vals):
    ax.plot(t["adjusted"], [-i, -i], color=leaf, lw=2.4, marker="|", ms=10)
    ax.plot(t["nominal"], [-i, -i], color=sea, lw=6, solid_capstyle="round")
    ax.scatter(t["pp"], -i, c=ink, edgecolor="white", zorder=5, s=60)
    ax.text(t["adjusted"][1] + span * 0.03, -i, sign(t["pp"]), va="center", color=ink, weight="bold")
ax.set_ylim(-3.5, 0.5)
ax.set_yticks(-np.arange(4), labels)
ax.set_xlabel("Paired change in percentage points")
passed = sum(r["change"]["positive"] for r in rows)
end(
    f,
    2,
    f"{passed} of 4 settings passed the registered one-sided exact test for a positive gain.",
    "50,000 common whole-photo resamples   /   Exact tests use 0.0125 each   /   The intervals describe uncertainty.",
)

f = start(
    3,
    "MOVEMENT",
    "What changed when the radius changed?",
    "Each count is a transition for one setting. A correct approval lost and an error removed have different consequences.",
)
columns = [
    ("correct_added", "Correct added"),
    ("correct_lost", "Correct lost"),
    ("errors_added", "Errors added"),
    ("errors_removed", "Errors removed"),
]
mx = max(1, max(t["change"][k] for t in rows for k, _ in columns))
for j, (k, title) in enumerate(columns):
    x = 0.231 + j * 0.181
    good = j in (0, 3)
    header(f, x, 0.678, 0.169, title, green if good else blush)
    for i, t in enumerate(rows):
        y = 0.569 - i * 0.103
        if j == 0:
            label(f, 0.062, y, labels[i], 11.5, ink, True)
        v = t["change"][k]
        bar(f, x, y - 0.038, 0.169, 0.076, "#F3F6F9")
        bar(f, x, y - 0.038, 0.169 * v / mx, 0.008, sea if good else orange)
        center(f, x + 0.0845, y + 0.003, str(v), sea if good else orange, True, 14)
end(
    f,
    3,
    "The two green columns are favorable. The two orange columns capture the price paid for changing the distance rule.",
    "Classification of each decision is fixed by the two annotated masks. Bar lengths use the same count scale throughout.",
)

f = start(
    4,
    "VERIFICATION LIMITS",
    "Can the candidate meet both requirements?",
    "Dots show observed scale-aware rates. Each line starts at the one-sided exact lower confidence limit. The target is dashed.",
)
tag(f, 0.061, 0.693, "Grounding DINO", sea)
tag(f, 0.338, 0.693, "OWLv2", leaf)
tag(f, 0.59, 0.693, "Required minimum", orange)
for j, (metric, cut, title) in enumerate(
    [("precision", 90, "Precision among approvals"), ("coverage", 20, "Coverage over the full panel")]
):
    x = 0.166 + j * 0.414
    center(f, x + 0.16, 0.623, title, ink, True, 11.5)
    ax = panel(f, [x, 0.242, 0.313, 0.317])
    limits = [100 * r["scale"][metric + "_lb"] for r in rows]
    rates = [100 * (r["scale"][metric] or 0) for r in rows]
    start_x = min(min(limits), cut)
    span = max(12, max(max(rates), cut) - start_x)
    ax.axvline(cut, ls="--", color=orange, lw=1.5)
    for i, (l, v) in enumerate(zip(limits, rates, strict=True)):
        c = [sea, leaf][i // 2]
        ax.plot([l, v], [-i, -i], c=c, lw=2.5)
        ax.plot(l, -i, "|", color=c, ms=15, mew=1.5)
        ax.scatter(v, -i, color=c, s=48, zorder=4)
        ax.text(
            l - 0.038 * span,
            -i,
            f"{l:.1f}%",
            color=c,
            weight="bold",
            fontsize=10,
            va="center",
            ha="right",
        )
    ax.set_xlim(start_x - 0.27 * span, start_x + 1.13 * span)
    ax.set_ylim(-3.54, 0.54)
    ax.set_yticks(-np.arange(4), labels if j == 0 else [""] * 4)
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
count = sum(t["scale"]["passes"] for t in rows)
end(
    f,
    4,
    f"{count} of 4 settings cleared the protected lower limits of 90% precision and 20% coverage.",
    "Labels give the lower limits. All eight must pass. The fixed control is descriptive only.",
)

f = start(
    5,
    "GEOMETRY",
    "Which pairs face a tighter or looser distance check?",
    "The fixed radius is 73.26 px. A predicted box diagonal below 146.51 px tightens its test. Larger boxes receive more room.",
)
palette = [leaf, sea, "#98641C", "#A5B3BE"]
for j, t in enumerate(["Tighter", "Looser", "Mixed", "Equal or missing"]):
    tag(f, 0.064 + 0.219 * j, 0.685, t, palette[j])
ax = panel(f, [0.18, 0.225, 0.721, 0.386])
for i, r in enumerate(rows):
    x = 0
    a, b, c, d, e = r["radii"]
    for v, hue in zip([b, c, d, a + e], palette, strict=True):
        width = 100 * v / n
        ax.barh(-i, width, left=x, color=hue, height=0.60)
        if width > 6.2:
            ax.text(x + width / 2, -i, str(v), ha="center", va="center", weight="bold", color="white")
        x += width
ax.set_yticks(-np.arange(4), labels)
ax.set_xlim(0, 100)
ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
ax.set_xlabel("Share of photos, with counts inside larger segments")
end(
    f,
    5,
    "Mixed pairs have one smaller and one larger radius. A changed radius does not guarantee a changed decision.",
    "Tighter and looser mean at least one radius moved in that direction and neither moved in the opposite direction.",
)

f = start(
    6,
    "ERROR ACCOUNTING",
    "What happens to wrong approvals and correct rejections?",
    "Left, errors approved by each rule. Right, rejected pairs where both centers and both peaks were inside their assigned masks.",
)
pair_key(f)
for j, (field, title) in enumerate(
    [("fp", "Wrong approvals"), ("both_right_missed", "Both instruments right but rejected")]
):
    x = 0.165 + j * 0.41
    center(f, x + 0.162, 0.626, title, ink, True, 11.1)
    ax = panel(f, [x, 0.236, 0.313, 0.331])
    mx = max(1, max(r[k][field] for r in rows for k in ("fixed", "scale")))
    for i, r in enumerate(rows):
        for u, k in enumerate(["fixed", "scale"]):
            y = -i + 0.17 - 0.34 * u
            v = r[k][field]
            color = [leaf, sea][u]
            ax.barh(y, v, height=0.267, color=color)
            ax.text(v + 0.027 * mx, y, str(v), color=color, weight="bold", fontsize=10, va="center")
    ax.set_yticks(-np.arange(4), labels if j == 0 else [""] * 4)
    ax.set_xlim(0, 1.21 * mx)
    ax.set_ylim(-3.55, 0.55)
    ax.set_xlabel("Photographs")
end(
    f,
    6,
    "Both measures count errors, so lower is better. The second is a subset of all false rejections.",
    foot,
)

f = start(
    7,
    "PROSPECTIVE POWER",
    "How well could this study detect a useful-yield gain?",
    "Exact one-sided paired-test power per repaired setting at 10% discordance. Differences are hypothetical population gains.",
)
for i, (k, c) in enumerate([(1000, leaf), (n, sea)]):
    tag(f, 0.062 + i * 0.309, 0.684, f"{k:,} photos  /  " + ("planned" if i == 0 else "enrolled"), c)
ax = panel(f, [0.109, 0.244, 0.807, 0.363], "y")
for i, (k, c) in enumerate([(1000, leaf), (n, sea)]):
    v = sorted(
        [t for t in power["paired"] if t["n"] == k and t["discordance"] == 0.10 and t["gain"] > 0],
        key=lambda t: t["gain"],
    )
    xs = np.arange(1, 6) - 0.17 + i * 0.34
    p = [100 * t["power"] for t in v]
    ax.bar(xs, p, width=0.314, color=c)
    for xx, pp in zip(xs, p):
        ax.text(xx, pp + 2.2, f"{pp:.1f}%", ha="center", color=c, weight="bold", fontsize=10.1)
ax.set_ylim(0, 115)
ax.set_yticks([0, 25, 50, 75, 100])
ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
ax.set_xticks(range(1, 6), [f"+{i} pp" for i in range(1, 6)])
ax.set_xlabel("True improvement in correct admissions over the full panel")
end(
    f,
    7,
    "At a 4 pp gain, power fell from 96.0% to 82.8% per setting. A 1 pp gain would be difficult to detect.",
    "This calculation integrates the exact conditional win test over the random discordant count. It does not include certification.",
)

f = start(
    8,
    "JOINT POWER",
    "How much assurance was lost to limited supply?",
    "Illustrative design assumptions of +4 pp gain, 10% discordance, 97% precision and 30% coverage in every setting.",
)
for i, (tagline, c) in enumerate(
    [("Four benefit tests", leaf), ("Four safety decisions", sea), ("All requirements", orange)]
):
    tag(f, 0.063 + i * 0.287, 0.683, tagline, c)
ax = panel(f, [0.111, 0.243, 0.799, 0.358], "y")
grid = sorted([r for r in power["joint"] if r["n"] <= 2000], key=lambda r: r["n"])
for metric, c in zip(["four_paired", "four_gate", "all"], [leaf, sea, orange]):
    ax.plot([r["n"] for r in grid], [100 * r[metric] for r in grid], marker=".", lw=2.1, color=c)
ax.axvline(n, ls=":", lw=1.5, color=gray)
ax.axvline(1000, ls=":", lw=1.5, color=gray)
ax.axhline(80, ls="--", color=gray, lw=1)
ax.text(n - 20, 45, "654 enrolled", ha="right", va="center", color=gray, fontsize=10.6)
ax.text(1023, 45, "1,000 planned", ha="left", va="center", color=gray, fontsize=10.6)
ax.set_ylim(-3, 105)
ax.set_xlim(80, 2020)
ax.set_xticks([100, 400, 654, 1000, 1200, 1500, 2000])
ax.xaxis.set_major_formatter(FuncFormatter(blocks))
ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
ax.set_xlabel("Independent photographs")
end(
    f,
    8,
    "The conservative all-pass floor fell from 81.5% to zero. Zero means there is no positive guarantee.",
    "Lines connect evaluated sizes. Bounds use the union inequality and do not assume independence between the four settings.",
)
