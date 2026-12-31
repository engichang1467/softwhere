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


h = data("inventory")
power = data("power")
demo = data("synthetic")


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
    label(f, 0.081, 0.927, "SOFTWHERE     /     PR 117     /     " + section, 11.2, sea, True)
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


plots = [
    "01-retained-signals",
    "02-common-boxes",
    "03-identical-peaks",
    "04-contrast-rule",
    "05-power-bottleneck",
    "06-shared-error-power",
    "07-precision-coverage",
    "08-supply-scenarios",
]


def end(f, i, summary, src):
    finish(f, plots[i - 1], summary, src)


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
    center(f, x + w / 2, y, title, ink, True, 10.7)


def pct(v):
    return f"{v * 100:.2f}%"


def view(v, n):
    return f"{n - 10:,}–{n:,}" if v == "high" else "0–9" if v == "low" else f"{v:,}"


def rates(family, n, p, q):
    return next(
        x
        for x in power["sensitivity"]
        if x["family"] == family and x["n"] == n and x["parameter"] == p and x["rate"] == q
    )


def point(n):
    return next(r for r in power["joint"] if r["n"] == n)


def sizes(lo=0, hi=15000):
    return [r for r in power["grid"] if lo <= r <= hi]


models = h["models"]
f = start(
    1,
    "ARCHIVE",
    "What survived the original inference run?",
    "Each instrument processed 1,308 distinct color requests on 654 photos. Another 16 responses per instrument checked repeatability.",
)
for j, (name, key) in enumerate([("Grounding DINO", "dino"), ("OWLv2", "owl"), ("CLIPSeg", "clip")]):
    x = 0.308 + j * 0.211
    header(f, x, 0.69, 0.199, name)
    d = models[key]
    for i, title in enumerate(
        [
            "Distinct responses",
            "Scored top box",
            "Scored alternate",
            "Saved peak coordinates",
            "Dense query fields",
            "Explicit 2 × 2 score matrices",
        ]
    ):
        y = 0.608 - i * 0.074
        if j == 0:
            label(f, 0.05, y, title, 10.9, ink, True)
        items = [
            f"{d['unique']:,}",
            view(d.get("top"), 1308) if j < 2 else "—",
            view(d.get("alternate"), 1308) if j < 2 else "—",
            "1,308" if j == 2 else "—",
            "0" if j == 2 else "—",
            "0",
        ]
        t = items[i]
        bg, fg = (blush, orange) if t == "0" else (line, gray) if t == "—" else (green, sea)
        bar(f, x, y - 0.031, 0.199, 0.062, bg)
        center(f, x + 0.0995, y, t, fg, True, 12.6)
end(
    f,
    1,
    "The archived CLIPSeg outputs contain peak coordinates. None contain field values, a second peak or a peak score.",
    "A dash marks an inapplicable field. Ranges protect counts near the endpoints. Audit scope is the sealed PR #115 bundle.",
)

f = start(
    2,
    "COMMON REGIONS",
    "A repeated proposal index does not guarantee a shared box",
    "Number of photos with the same proposal index or exactly matching box coordinates under both original color requests.",
)
tag(f, 0.057, 0.685, "DINO, protected range", leaf)
tag(f, 0.37, 0.685, "OWLv2, observed count", sea)
ax = panel(f, [0.285, 0.24, 0.58, 0.375])
fields = ["shared_index", "shared_geometry", "original", "first", "second"]
for j, name in enumerate(["dino", "owl"]):
    for i, key in enumerate(fields):
        v = models[name]["paired"][key]
        y = -i + 0.155 - j * 0.31
        c = [leaf, sea][j]
        if isinstance(v, int):
            ax.barh(y, v, height=0.225, color=c)
            ax.text(v + 11, y, str(v), va="center", color=c, weight="bold", fontsize=10)
        else:
            lo, hi = (0, 9) if v == "low" else (644, 654)
            ax.plot([lo, hi], [y, y], lw=6, c=c, solid_capstyle="round")
            ax.text(hi + 15, y, view(v, 654), color=c, va="center", weight="bold", fontsize=10)
ax.axhline(-1.5, c=gray, ls="--", lw=0.8)
ax.set_xlim(-6, 734)
ax.set_xticks([0, 100, 200, 300, 400, 500, 600])
ax.set_yticks(
    -np.arange(5),
    [
        "Any index in common",
        "Any rectangle in common",
        "Both original boxes",
        "Both boxes, keep 1",
        "Both boxes, keep 2",
    ],
)
ax.set_xlabel("Photographs out of 654")
end(
    f,
    2,
    "OWLv2 supports a partial geometry check for 482 repaired pairs per order. DINO has fewer than 10 per order.",
    "The last three rows require both selected boxes to be distinct and present in both lists. Coordinate equality alone cannot prove identity.",
)

f = start(
    3,
    "SYNTHETIC CONTROL",
    "The same peak can hide opposite spatial evidence",
    "Constructed 352 × 352 logit fields. The white star marks the same single maximum in each version of a request.",
)
from matplotlib.colors import ListedColormap

palette = ListedColormap(["#B85232", "#E5ECF1", "#00796C", "#00796C"])
for j, name in enumerate(["Supports the assignment", "Opposes the assignment"]):
    header(f, 0.064 + 0.457 * j, 0.685, 0.414, name, green if j == 0 else blush)
    for q in range(2):
        m = np.zeros((352, 352), float)
        sign = (-1) ** (q + j)
        m[80:272, 32:144] = sign
        m[80:272, 208:320] = -sign
        m[176, [88, 264]] = 0
        m[176, 88 + 176 * q] = 2
        ax = f.add_axes([0.059 + 0.457 * j + 0.206 * q, 0.267, 0.213, 0.335])
        ax.imshow(m, cmap=palette, vmin=-1.5, vmax=2.5, interpolation="nearest")
        for x in (32, 208):
            ax.add_patch(Rectangle((x - 0.5, 79.5), 112, 192, fill=False, lw=1.2, edgecolor=ink))
        ax.scatter(
            [88 + 176 * q], [176], marker="*", s=205, color="white", edgecolor=ink, linewidths=1.0
        )
        ax.set_axis_off()
        center(f, 0.165 + 0.457 * j + 0.206 * q, 0.244, "Request " + str(q + 1), ink, True, 10.6)
tag(f, 0.254, 0.184, "Higher values", sea)
tag(f, 0.458, 0.184, "Lower values", "#B85232")
tag(f, 0.651, 0.184, "Zero", "#DCE6EB")
end(
    f,
    3,
    "Peak heights, peak coordinates and per-request histograms match exactly. Only the distribution across regions changes.",
    "Synthetic data only. The star is enlarged for visibility. The two original peaks are at native column 88 or 264 and row 176.",
)

f = start(
    4,
    "METHOD CHECK",
    "Compare each request with both competing regions",
    "Fractional midrank means in the two exclusive supports. The candidate requires a positive assigned-minus-competing difference twice.",
)
for j, key in enumerate(["supports_assignment", "opposes_assignment"]):
    x = 0.075 + 0.46 * j
    r = demo[key]
    header(
        f,
        x,
        0.682,
        0.39,
        "Supports the assignment" if j == 0 else "Opposes the assignment",
        green if not j else blush,
    )
    for l in range(2):
        center(f, x + 0.177 + l * 0.144, 0.593, "Box " + str(l + 1), gray, True, 11)
    for i in range(2):
        label(f, x, 0.51 - i * 0.115, f"Request {i + 1}", 10.6, ink, True)
        for l, z in enumerate(r["means"][i]):
            left = x + 0.107 + l * 0.144
            bar(f, left, 0.458 - i * 0.115, 0.139, 0.105, sea if z > 0.5 else sky)
            center(
                f, left + 0.0695, 0.51 - i * 0.115, f"{z:.5f}", "white" if z > 0.5 else ink, True, 13
            )
    center(
        f,
        x + 0.197,
        0.264,
        f"Minimum margin   {r['margin']:+.6f}",
        sea if not j else orange,
        True,
        12.9,
    )
    center(
        f,
        x + 0.197,
        0.201,
        "ACCEPT" if r["accepted"] else "ABSTAIN",
        sea if not j else orange,
        True,
        10.8,
    )
end(
    f,
    4,
    "One stored peak pair is consistent with both decisions. The historical score is therefore not identifiable from peaks.",
    "This verifies information loss under the proposed readout. It gives no estimate of performance on real photographs.",
)

f = start(
    5,
    "POWER MODEL",
    "A small reduction in shared errors sets the pace",
    "Power per detector and repair order, plus a conservative lower bound for satisfying all 12 requirements together.",
)
for j, (t, c) in enumerate(
    [
        ("Useful gain", leaf),
        ("Shared error drop", sea),
        ("Both safety limits", "#7951A0"),
        ("All-pass floor", orange),
    ]
):
    tag(f, 0.055 + j * 0.225, 0.686, t, c)
ax = panel(f, [0.114, 0.24, 0.799, 0.376], "y")
ns = sizes()
for field, c in [("useful", leaf), ("gate", "#7951A0"), ("shared", sea), ("floor", orange)]:
    ax.plot(ns, [100 * point(k)[field] for k in ns], c=c, lw=2.2)
ax.axhline(80, color=gray, lw=1.1, ls="--")
ax.axvline(10500, color=gray, lw=1.2, ls=":")
ax.scatter(10500, 100 * point(10500)["floor"], color=orange, edgecolor="white", s=85, zorder=3)
ax.text(10900, 62, "10,500 photos\n80.89% floor", fontsize=11.2, color=orange, weight="bold")
ax.set_xticks([500, 3000, 5000, 7500, 10500, 13000, 15000])
ax.xaxis.set_major_formatter(FuncFormatter(blocks))
ax.set_ylim(-4, 105)
ax.set_xlim(200, 15400)
ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
ax.set_xlabel("Eligible validation photographs, excluding calibration")
end(
    f,
    5,
    "At 10,000 photos the all-pass floor is 76.28%. The next two tested sizes clear 80%.",
    "Assumptions   /   Useful yield +2 pp, shared errors −0.5 pp, precision 95%, coverage 30%. No performance has been measured.",
)

f = start(
    6,
    "EFFECT SENSITIVITY",
    "What if the shared-error reduction is smaller?",
    "Exact one-sided power for a single shared-error test at 10,500 validation photographs. Each column sets a discordance rate.",
)
for j, q in enumerate([0.01, 0.015, 0.03]):
    x = 0.24 + 0.235 * j
    header(f, x, 0.686, 0.219, f"{100 * q:g}% discordant", green if j == 1 else sky)
    for i, d in enumerate([0.0025, 0.005, 0.01]):
        t = rates("shared", 10500, d, q)["power"]
        y = 0.56 - 0.132 * i
        if not j:
            label(f, 0.053, y, f"{100 * d:g} pp reduction", 11.5, ink, True)
        bar(f, x, y - 0.052, 0.219, 0.104, "#ECF6F2" if t >= 0.95 else "#F0F4F7")
        bar(f, x, y - 0.052, 0.219 * t, 0.01, sea if t >= 0.95 else leaf)
        center(f, x + 0.1095, y, pct(t), ink, True, 14.6)
center(
    f,
    0.506,
    0.18,
    "Discordance is the probability that the two rules differ on a shared wrong-target approval.",
    gray,
    False,
    10.8,
)
end(
    f,
    6,
    "Halving the assumed reduction from 0.50 to 0.25 pp cuts reference power from 95.23% to 31.61%.",
    "Each photo is one paired observation. The actual shared-error frequency and discordance are unknown.",
)

f = start(
    7,
    "PRECISION AND COVERAGE",
    "Passing both limits depends on how often the rule accepts",
    "Illustrative per-setting probability of clearing both protected lower bounds at 1,000 validation photos. No outcome data enter the model.",
)
for j, c in enumerate([0.20, 0.25, 0.30, 0.40]):
    x = 0.241 + j * 0.18
    header(f, x, 0.682, 0.166, f"{int(c * 100)}% coverage")
    for i, p in enumerate([0.90, 0.93, 0.95, 0.97]):
        t = rates("gate", 1000, p, c)["power"]
        y = 0.57 - 0.103 * i
        if not j:
            label(f, 0.053, y, f"{int(p * 100)}% precision", 11.6, ink, True)
        color = blush if t < 0.25 else green if t > 0.80 else sky
        bar(f, x, y - 0.042, 0.166, 0.084, color)
        center(f, x + 0.083, y, pct(t), orange if t < 0.25 else sea if t > 0.80 else ink, True, 12.6)
end(
    f,
    7,
    "At 95% true precision, moving from 25% to 30% coverage raises gate power from 56.46% to 73.33%.",
    "Two bounds per primary setting, each at one-sided error 0.00625. The full numerical grid includes standalone 99% scenarios.",
)

f = start(
    8,
    "RECRUITMENT",
    "How large a candidate pool would be needed?",
    "Illustrative screening burden for 4,615 calibration and 10,500 validation photographs. Each must be eligible, disjoint and unused.",
)
ax = panel(f, [0.299, 0.245, 0.582, 0.394])
values = [0.05, 0.10, 654 / 5740, 0.20, 0.30]
for i, v in enumerate(values):
    value = int(np.ceil(15115 / v))
    color = orange if i == 2 else leaf
    ax.barh(-i, value, height=0.57, color=color)
    ax.text(value + 6000, -i, f"{value:,}", va="center", fontsize=11.1, color=color, weight="bold")
ax.set_yticks(-np.arange(5), ["5% yield", "10% yield", "11.39% prior yield", "20% yield", "30% yield"])
ax.set_xlim(0, 370000)
ax.set_xticks([0, 100000, 200000, 300000])
ax.xaxis.set_major_formatter(FuncFormatter(blocks))
ax.set_xlabel("Candidate photos at each assumed realized yield")
end(
    f,
    8,
    "Repeating PR #115’s screening yield would require about 132,661 candidates. No such fresh pool is confirmed.",
    "The estimates assume a fixed yield. Prior cohorts are retired and cannot contribute validation units.",
)
