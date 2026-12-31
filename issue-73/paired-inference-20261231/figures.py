"""Make the six aggregate figures using the supplied public JSON files."""

from pathlib import Path
import json
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter
from matplotlib.patches import Rectangle


root = Path(__file__).resolve().parent


def data(filename):
    return json.loads((root / (filename + ".json")).read_bytes())


head, grid, source, boot, bridge = map(
    data, ["inference", "validation", "sources", "bootstrap", "capacity"]
)
n = head["first_tested"]
assert n == 12000 and head["training"] is False and not any(source["authorized"].values())
m = n + 128
labels = ["Flickr30k Entities", "VG region phrases", "GQA object labels"]
pools = [source[z] for z in ("flickr_entities", "vg_phrases", "gqa_names")]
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
        0.08,
        0.931,
        "SOFTWHERE     /     PR 107     /     " + tag,
        fontsize=11,
        weight="bold",
        color=sea,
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
    f.patches.append(
        Rectangle((x, y), w, h, color=color, lw=0, transform=f.transFigure, zorder=rad)
    )


def label(f, x, y, string, size=12, color=ink, weight="normal", align="left"):
    f.text(x, y, string, fontsize=size, color=color, weight=weight, ha=align, va="center")


badge = "#ECF3F8"
green = "#E4F4F0"
blush = "#FFF1E8"
f = start(
    1,
    "NULL CALIBRATION",
    "Which test controls false approvals?",
    "Worst simulated rejection across 1,906 true-null checks. Whiskers use a separate 95% familywise adjustment in each direction.",
)
ax = f.add_axes([0.262, 0.318, 0.637, 0.359])
ax.set_ylim(2.58, -0.55)
ax.set_xlim(-0.002, 0.082)
ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
ax.set_xticks(np.arange(0, 0.081, 0.01))
ax.set_yticks([0, 1, 2], ["Blocked normal", "Mixture betting", "Hoeffding"])
ax.tick_params(length=0, pad=9, labelsize=11.7)
ax.set_axisbelow(True)
ax.grid(axis="x", color=light)
ax.axvline(0.05, color=gray, ls=(0, (4, 2)), lw=1.2)
ax.text(0.049, -0.42, "5% limit", ha="right", va="center", fontsize=10, color=gray)
ax.spines["left"].set_visible(False)
for i, (key, col) in enumerate(zip(("normal", "bet", "hoeffding"), (orange, sea, accent))):
    row = head["calibration"][key]["worst"]
    ax.plot([row["lower"], row["upper"]], [i, i], lw=3, color=col)
    ax.scatter(row["observed"], i, c=col, s=72, zorder=3)
    ax.text(
        row["upper"] + 0.002,
        i,
        f"{row['observed']:.2%}",
        va="center",
        fontsize=11,
        color=col,
        weight="bold",
    )
ax.set_xlabel("Simulated false-positive rate", labelpad=11)
label(
    f,
    0.049,
    0.172,
    "Mixture betting cleared all 1,906 checks. Its largest adjusted upper limit was 0.539%.",
    13,
    sea,
    "bold",
)
label(
    f,
    0.049,
    0.112,
    "The normal approximation exceeded 5% on 120 checks after adjustment. Another 1,045 were unresolved.",
    11.5,
    ink,
)
end(
    f,
    "01-calibration",
    "20,000 cohorts per setting. Seed 42. These are synthetic tests, including scenarios where just one of four effects is zero.",
)

f = start(
    2,
    "PAIRED RESAMPLING",
    "Two linked photos can behave like one observation",
    "In a synthetic null with identical paired changes, treating the photographs as independent inflated the bootstrap error.",
)
ax = f.add_axes([0.105, 0.267, 0.53, 0.432])
ax.set_ylim(0, 0.16)
ax.set_yticks([0, 0.05, 0.10, 0.15])
ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
ax.grid(axis="y", color=light)
ax.tick_params(length=0, pad=8)
ax.set_axisbelow(True)
ax.set_xticks([0, 1], ["Resample whole blocks", "Resample photos"])
row = next(t for t in boot if t["delta_pp"] == 0 and t["contrast"] == "additions")
for i, key, col in [(0, "block", sea), (1, "photo_naive", orange)]:
    t = row[key]["infinite"]
    v = t["probability"]
    ax.bar(i, v, width=0.58, color=col)
    ax.errorbar(i, v, yerr=[[v - t["low"]], [t["high"] - v]], color=ink, capsize=5)
    ax.text(i, v + 0.012, f"{v:.3%}", ha="center", weight="bold", color=col)
ax.axhline(0.05, color=gray, ls="--")
ax.set_ylabel("Null pass rate", labelpad=10)
block(f, 0.68, 0.257, 0.263, 0.453, badge)
label(f, 0.703, 0.652, "FINITE BOOTSTRAP", 11, ink, "bold")
for j, k in enumerate(["block", "photo_naive"]):
    pp = row[k]
    label(f, 0.703, 0.561 - j * 0.16, ["Intact blocks", "Separate photos"][j], 11.5, gray)
    label(
        f,
        0.703,
        0.500 - j * 0.16,
        f"{pp['finite_lower']:.3%} to {pp['finite_upper']:.3%}",
        12.4,
        ink,
        "bold",
    )
label(
    f,
    0.048,
    0.145,
    "The bars use the limiting percentile decision. Whiskers show pointwise 95% Monte Carlo uncertainty.",
    11.75,
    ink,
    "bold",
)
end(
    f,
    "02-bootstrap",
    "The right panel bounds interpolation at 20,000 bootstrap draws. These intervals do not describe historical reader accuracy.",
)

f = start(
    3,
    "VALIDATION   /   SEED 43",
    "The first passing grid point is 12,000 blocks",
    "Worst of 12 scenarios at each size for a true +1 pp gain in both contrasts and both readers. The target is 80%.",
)
ax = f.add_axes([0.103, 0.259, 0.56, 0.443])
graph(ax, 24400, "Independent reciprocal blocks", False)
ax.set_xticks([0, 4000, 8000, 12000, 16000, 20000, 24000])
ax.xaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{t / 1000:.0f}k" if t else "0"))
ax.set_ylim(-0.035, 1.05)
ax.axhline(0.8, c=gray, ls=(0, (3, 2)))
for key, col, marker in (("normal", orange, "s"), ("bet", sea, "o"), ("hoeffding", accent, "x")):
    ax.scatter(
        [x["blocks"] for x in head["floors"]],
        [x[key]["floor"] for x in head["floors"]],
        s=87 if key == "bet" else 45,
        color=col,
        marker=marker,
        zorder=4,
        label={"bet": "Betting", "normal": "Normal diagnostic", "hoeffding": "Hoeffding"}[key],
    )
ax.legend(
    frameon=False,
    loc="lower left",
    bbox_to_anchor=(-0.04, 0.98),
    ncol=3,
    fontsize=10.0,
    columnspacing=0.85,
    handletextpad=0.2,
)
ax.set_ylabel("Adjusted joint power floor")
block(f, 0.702, 0.257, 0.241, 0.472, green)
label(f, 0.717, 0.674, "BETTING FLOOR", 10.8, sea, "bold")
for j, item in enumerate(head["floors"][4:8]):
    y = 0.593 - j * 0.09
    label(f, 0.718, y, f"{item['blocks']:,}", 11.6, ink)
    label(f, 0.924, y, f"{item['bet']['floor']:.2%}", 12.1, sea, "bold", "right")
label(
    f,
    0.048,
    0.13,
    "No sizes between 8,000 and 12,000 were tested. The normal diagnostic failed calibration.",
    12.3,
    ink,
    "bold",
)
end(
    f,
    "03-power",
    "Limits protect 432 marginal estimates per method. The four-test floor avoids assuming independent reader decisions.",
)
f = start(
    4,
    "TRAINING METADATA",
    "What survived each source screen?",
    "The columns count distinct training photos up to the last two steps. A reciprocal block consumes two photos.",
)
titles = ["Flickr30k Entities", "VG region phrases", "GQA object labels"]
for j, t in enumerate(titles):
    x = 0.359 + 0.2 * j
    label(f, x + 0.091, 0.691, t, 11.0, (accent, sea, sea)[j], "bold", "center")
fields = [
    ("Admitted to geometry screen", "screened"),
    ("Disjoint boxes", "disjoint_geometry"),
    ("Unique text and usable sites", "usable_metadata"),
    ("Unmatched photos", "odd_photos"),
    ("Matched donor blocks", "geometry_blocks"),
    ("Scientifically cleared", "accredited"),
]
for j, (name, field) in enumerate(fields):
    y = 0.615 - j * 0.081
    col = green if field == "geometry_blocks" else blush if field == "accredited" else badge
    block(f, 0.048, y - 0.034, 0.9, 0.068, col)
    label(f, 0.062, y, name, 11.5, ink, "bold" if j > 3 else "normal")
    for i, row in enumerate(pools):
        label(
            f,
            0.45 + 0.20 * i,
            y,
            f"{row[field]:,}",
            13,
            orange if j == 5 else ink,
            "bold" if j > 3 else "normal",
            "center",
        )
label(
    f,
    0.048,
    0.124,
    "Visual Genome (VG) and GQA share the same training photographs. Their counts cannot be added.",
    12,
    ink,
    "bold",
)
end(
    f,
    "04-sources",
    "GQA object names serve as a geometry proxy. Verbatim regions and caption spans still need independent language review.",
)

f = start(
    5,
    "IDENTITY CHECKS",
    "How 74,942 GQA training keys became 35,368 candidates",
    "Sequential exclusions within the Visual Genome training projection. A missing COCO link cannot establish independence.",
)
ex = source["exclusions"]
assert ex["train"] == 74942 and ex["identity_candidates"] == 35368
base = ex["train"]
colors = [orange, accent, accent, accent, sea]
items = [
    ("COCO identifier present", "coco_link"),
    ("Missing Flickr identifier", "missing_identity"),
    ("Repeated Flickr identifier", "repeated_identity"),
    ("Flickr30k membership", "flickr_overlap"),
    ("Remain for proxy checks", "identity_candidates"),
]
x = 0.048
for i, (name, k) in enumerate(items):
    w = 0.9 * ex[k] / base
    block(f, x, 0.632, w, 0.075, colors[i])
    if w > 0.1:
        label(f, x + 0.015, 0.669, f"{ex[k]:,}   /   {name}", 11.2, "white", "bold")
    x += w
label(f, 0.06, 0.56, "EXCLUSION OR RETENTION", 10.5, gray, "bold")
label(f, 0.533, 0.56, "PHOTOS", 10.5, gray, "bold", "right")
label(f, 0.946, 0.56, "RUNNING BALANCE", 10.5, gray, "bold", "right")
for i, (name, k) in enumerate(items):
    y = 0.49 - 0.065 * i
    if i != 4:
        base -= ex[k]
    block(f, 0.062, y - 0.012, 0.009, 0.023, colors[i])
    label(f, 0.089, y, name, 12, ink, "bold" if i == 4 else "normal")
    label(f, 0.533, y, ("−" if i != 4 else "") + f"{ex[k]:,}", 12.2, colors[i], "bold", "right")
    label(f, 0.946, y, f"{base:,}", 12.2, ink, "bold", "right")
label(
    f,
    0.048,
    0.112,
    "Only training-allowlisted parent records entered phrase parsing. No image pixels were used.",
    12,
    ink,
    "bold",
)
end(
    f,
    "05-overlap",
    "The counts reflect recorded metadata in this order. Missing or recycled IDs and visual near-duplicates still require a separate audit.",
)

f = start(
    6,
    "FEASIBILITY",
    "Can a single source cover both planned stages?",
    "The first passing grid point needs 12,000 reader blocks plus 128 disjoint menu blocks. The dashed line marks that total.",
)
ax = f.add_axes([0.257, 0.263, 0.655, 0.404])
ax.set_xlim(0, 20200)
ax.set_xticks(range(0, 20001, 4000))
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.set_ylim(2.55, -0.55)
ax.set_yticks([0, 1, 2], labels)
ax.grid(axis="x", color=light)
ax.set_axisbelow(True)
ax.tick_params(length=0, pad=8, labelsize=10.8)
ax.spines["left"].set_visible(False)
for j, (k, col, desc) in enumerate(
    [
        ("geometry_blocks", accent, "Technical ceiling"),
        ("retain75_blocks", sea, "After 25% block loss"),
        ("intact_yield_expected_blocks", orange, "Historical intact yield"),
    ]
):
    vals = [a[k] for a in pools]
    y = np.arange(3) + 0.243 * (j - 1)
    ax.barh(y, vals, height=0.21, color=col, label=desc)
    for t, v in zip(y, vals, strict=True):
        ax.text(v + 200, t, f"{v:,.0f}", va="center", fontsize=9.5, weight="bold")
ax.axvline(m, c=ink, ls="--", lw=1.4)
ax.legend(
    loc="lower left",
    bbox_to_anchor=(-0.28, 1.018),
    frameon=False,
    fontsize=10.4,
    ncol=3,
    columnspacing=1.4,
)
ax.set_xlabel("Potential blocks within one source", labelpad=10, fontsize=11)
label(
    f,
    0.048,
    0.12,
    "VG has 1,007 spare blocks after a 25% loss. None of the historical yield scenarios meets the target.",
    12.2,
    ink,
    "bold",
)
end(
    f,
    "06-supply",
    "Historical yield applies a 20.61% RefCLEF machine-screen rate. It is a sensitivity check. No source is cleared for enrollment.",
)
