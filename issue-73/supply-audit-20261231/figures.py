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


d = data("supply")
oi = d["openimages"]
a = oi["all"]
z = oi["frozen"]
p = d["paco"]
b = d["nutb"]
u = d["nutb_upper"]
m = d["nut365"]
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
    label(f, 0.081, 0.927, "SOFTWHERE     /     PR 118     /     " + section, 11.2, sea, True)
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
    "01-supply-decision",
    "02-open-images",
    "03-author-exclusions",
    "04-parent-overlap",
    "05-color-information",
    "06-annotation-gaps",
    "07-model-lineage",
    "08-recruitment",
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


def comma(n):
    return f"{n:,}"


def details(f, y, t, sub, num, c):
    label(f, 0.049, y, t, 12.7, c, True)
    label(f, 0.049, y - 0.040, sub, 10.8, gray)
    label(f, 0.95, y - 0.016, comma(num), 20, c, True, "right")


def band(f, x, y, w, t, datum, caption, shade=sky, c=leaf):
    bar(f, x, y, w, 0.152, shade)
    label(f, x + 0.016, y + 0.116, t, 10.45, c, True)
    label(f, x + 0.016, y + 0.071, datum, 19.1, c, True)
    label(f, x + 0.016, y + 0.027, caption, 10.0, ink)


def slope(f, keys, cols, left=0.30, top=0.66, step=0.09):
    for i, (title, l, h) in enumerate(keys):
        y = top - i * step
        if i % 2 == 0:
            bar(f, 0.046, y - step * 0.445, 0.905, step * 0.89, "#F3F7F9")
        label(f, 0.056, y, title, 11.4, ink, True)
        for j, (n, c) in enumerate(((l, leaf), (h, sea))):
            x = left + 0.32 * j
            label(f, x + 0.247, y, comma(n), 12.6, c, True, "right")
            if n:
                bar(f, x, y - 0.012, 0.156 * n / cols[j], 0.024, c)


def splithead(f, left, title1, title2):
    label(f, 0.056, 0.716, "PHOTO FILTER", 10, gray, True)
    for i, t in enumerate([title1, title2]):
        label(f, left + i * 0.32, 0.716, t, 10, [leaf, sea][i], True)


f = start(
    1,
    "SUPPLY DECISION",
    "No audited source clears the 15,115-photo requirement",
    "Calibration needs 4,615 photos. Independent validation needs 10,500 more. One author can contribute once.",
)
band(f, 0.047, 0.562, 0.275, "FROZEN OPEN IMAGES", "0", "unused author slots", blush, orange)
band(f, 0.339, 0.562, 0.292, "EXPANDED LABELS", "5,700", "slots before other prior use")
band(
    f,
    0.648,
    0.562,
    0.303,
    "ADDITIONAL EXCLUSIONS",
    "3,264",
    "slots in the sensitivity check",
    green,
    sea,
)
tag(f, 0.055, 0.480, "Available slots, expanded labels", sea)
tag(f, 0.49, 0.480, "Shortfall before visual checks", orange)
for j, (z1, name) in enumerate(
    [(a["maximum"], "Open Images"), (a["after_supplement"], "Plus prior credits")]
):
    y = 0.381 - 0.112 * j
    x = 0.245
    w = 0.69
    label(f, 0.054, y, name, 11.5, ink, True)
    s = w * z1 / 15115
    bar(f, x, y - 0.033, s, 0.066, sea)
    bar(f, x + s, y - 0.033, w - s, 0.066, blush)
    center(f, x + s * 0.5, y, comma(z1), "white", True, 12.5)
    center(f, x + s + (w - s) * 0.5, y, comma(15115 - z1) + " short", orange, True, 12.2)
end(
    f,
    1,
    "No photo was admitted. The broader vocabulary is a diagnostic and includes unsuitable labels.",
    "Open Images training metadata  /  One matched author per known duplicate component  /  No pixels or outcomes",
)

f = start(
    2,
    "SOURCE SCREEN",
    "How many photos have two suitable annotations?",
    "Each row counts unique photos. Bar lengths use the same linear scale in both columns.",
)
rows = [
    ("Exactly two records", "two"),
    ("Distinct mask paths", "distinct"),
    ("Quality and clicks", "quality"),
    ("Valid boxes", "geometry"),
    ("Attribution and rotation", "attributed"),
    ("Outside source ledger", "never_listed"),
]
splithead(f, 0.35, "FROZEN VOCABULARY", "ALL 350 LABELS")
slope(f, [(t, z[k], a[k]) for t, k in rows], [a["two"]] * 2, 0.35, 0.653, 0.08)
end(
    f,
    2,
    "The frozen screen leaves 24,092 photos before prior-frame and author exclusions.",
    "944,037 training photos  /  2,686,666 mask rows  /  Predicted IoU ≥ 0.80 and both sides ≥ 10% per box",
)

f = start(
    3,
    "INDEPENDENCE",
    "Author reuse exhausts the frozen vocabulary",
    "Left to right, each step keeps a subset of the previous photo IDs. The last column counts independent author slots.",
)
x = [0.054, 0.281, 0.51, 0.739]
for j, t in enumerate(["After ledger", "Unused identity", "Unused owner", "Matched slots"]):
    header(f, x[j], 0.685, 0.20, t, sky)
for j, (title, hue, w, subtitle) in enumerate(
    [
        ("FROZEN", leaf, z, "All 15,038 unused photos share a known owner with a retired photo."),
        (
            "ALL LABELS",
            sea,
            a,
            "9,825 unconflicted components share 5,700 owners. The owner cap binds.",
        ),
    ]
):
    y = 0.54 - j * 0.206
    for i, k in enumerate(["never_listed", "unused_identity", "unused_owner", "maximum"]):
        center(f, x[i] + 0.1, y, comma(w[k]), hue, True, 19)
        if i < 3:
            center(f, x[i] + 0.213, y, "→", gray, True, 16)
    label(f, 0.058, y - 0.072, title, 10.7, hue, True)
    label(f, 0.190, y - 0.072, subtitle, 11.2, gray)
end(
    f,
    3,
    "Five additional credit inventories remove 2,436 more author slots in the expanded diagnostic.",
    "3,314 + 5,740 retired photographs, including unused rows  /  Graph matching verified against a vertex cover and SQL",
)

f = start(
    4,
    "PHOTO IDENTITY",
    "COCO and LVIS share 8,541 technical candidates",
    "Disjoint regions below represent photo IDs. Different annotations of the same photo count once.",
)
for row, tagname, key in [(0, "All categories", "technical"), (1, "Exact names", "frozen")]:
    y = 0.535 - row * 0.188
    r = d["overlap"][key]
    label(
        f,
        0.05,
        y + 0.074,
        tagname + "    /    " + comma(r["canonical"]) + " in the union",
        12.4,
        ink,
        True,
    )
    join = r["intersection"]
    sizes = [d["coco"][key] - join, join, d["lvis"][key] - join]
    left = 0.05
    for name, n, col in zip(
        ["COCO only", "Shared", "LVIS only"], sizes, [leaf, sea, "#54657E"], strict=True
    ):
        w = 0.897 * n / 26426.0
        bar(f, left, y - 0.039, w, 0.078, col)
        center(f, left + w * 0.5, y, comma(n), "white", True, 12)
        left += w
tag(f, 0.05, 0.702, "COCO only", leaf)
tag(f, 0.275, 0.702, "Shared", sea)
tag(f, 0.48, 0.702, "LVIS only", "#54657E")
label(
    f,
    0.052,
    0.221,
    "14,876 exact-name candidates fall 239 short even before historical exclusions.",
    12.5,
    orange,
    True,
)
end(
    f,
    4,
    "All 26,426 originals are already on the conservative historical list.",
    "COCO train2017 + LVIS v1 train  /  Polygon checks and ≥ 1% area  /  LVIS non-exhaustive categories excluded",
)

f = start(
    5,
    "ATTRIBUTE SUPPORT",
    "PACO lacks paired dominant-color evidence",
    "Whole objects only. Each group contains two same-category annotations in one training photograph.",
)
band(f, 0.047, 0.551, 0.277, "EXACTLY TWO OBJECTS", "14,407", "photo and category groups")
band(f, 0.343, 0.551, 0.287, "PHOTOGRAPHS", "12,701", "counted once per image", green, sea)
band(
    f, 0.648, 0.551, 0.303, "BOTH COLORS RECORDED", "0", "groups with two single labels", blush, orange
)
for j, (name, n) in enumerate(
    zip(["Neither object", "One object", "Both objects"], p["pair_color_counts"], strict=True)
):
    y = 0.465 - j * 0.103
    label(f, 0.054, y, name, 12.4, ink, True)
    if n:
        bar(f, 0.26, y - 0.022, 0.52 * n / max(p["pair_color_counts"]), 0.044, [leaf, sea, orange][j])
    label(f, 0.9, y, comma(n), 13, [leaf, sea, orange][j], True, "right")
end(
    f,
    5,
    "Missing color evidence cannot distinguish a different-color pair from a same-color pair.",
    "PACO-LVIS training  /  217,117 whole objects  /  395,071 part records removed  /  All 45,790 photos overlap LVIS",
)
f = start(
    6,
    "SOURCE RECONCILIATION",
    "The COCONut releases leave different gaps",
    "Counts follow separate projections. The B release reuses COCO. Its extension draws from Objects365.",
)
rows = [
    ("Source records", "241,602", "241,602", "103,010"),
    ("Joinable under this rule", "65,605", "241,602", "34,356"),
    ("Two thing segments¹", "22,360", "84,449", "11,276"),
    ("Both areas ≥ 1%", "155", "567", "6,262"),
    ("Noncrowd documented²", "155", "567", "0"),
    ("Cleared for enrollment", "0", "0", "0"),
]
for x, w, title in [
    (0.048, 0.299, "PHOTO FILTER"),
    (0.356, 0.184, "B  /  CODE MATCH"),
    (0.546, 0.198, "B  /  CODE IGNORED"),
    (0.752, 0.201, "OBJECTS365"),
]:
    header(f, x, 0.70, w, title)
for j, (k, t, g, v) in enumerate(rows):
    y = 0.625 - j * 0.067
    if j % 2 == 0:
        bar(f, 0.048, y - 0.026, 0.905, 0.052, "#F3F7F9")
    label(f, 0.061, y, k, 11.1, ink, True)
    for x, txt in zip([0.448, 0.645, 0.850], [t, g, v], strict=True):
        center(f, x, y, txt, orange if j == 5 else ink, True, 12.3)
label(
    f,
    0.048,
    0.209,
    "¹ Same category, distinct IDs. B also requires noncrowd. The extension lacks that flag on linked things.",
    10.2,
    gray,
)
label(
    f,
    0.048,
    0.171,
    "² Among photos with two reported areas. Missing fields leave physical eligibility unknown.",
    10.2,
    gray,
)
end(
    f,
    6,
    "Ignoring a derivative license-code mismatch is a sensitivity check. Rights remain unresolved.",
    "Hugging Face training releases  /  Separate Kaggle cross-check in the report  /  No raster access",
)

f = start(
    7,
    "MODEL PROVENANCE",
    "What the frozen checkpoint histories establish",
    "These are source relationships. Exact image-level training membership remains unresolved.",
)
for x, w, t in [
    (0.046, 0.201, "CHECKPOINT"),
    (0.258, 0.309, "DOCUMENTED SOURCE"),
    (0.577, 0.375, "LIMIT ON INTERPRETATION"),
]:
    header(f, x, 0.692, w, t)
rows = [
    (
        "Grounding DINO",
        "Swin-T / Tiny",
        ["Objects365 v1, GoldG, Cap4M", "GoldG includes VG and Flickr30k"],
        ["Objects365 carries overlap risk.", "Separate Tiny from the larger variants."],
    ),
    (
        "OWLv2",
        "B/16 ensemble",
        ["LVIS-base tuning, WebLI", "and teacher-generated boxes"],
        ["LVIS is a tuning source. Open Images", "vocabulary alone does not prove reuse."],
    ),
    (
        "CLIPSeg",
        "rd64 refined",
        ["CLIP backbone and", "PhraseCut-family supervision"],
        ["PhraseCut derives from Visual Genome.", "Web pretraining is incompletely known."],
    ),
]
for i, (name, v, train, limit) in enumerate(rows):
    y = 0.597 - 0.145 * i
    if i % 2 == 0:
        bar(f, 0.046, y - 0.078, 0.905, 0.133, "#F3F7F9")
    label(f, 0.055, y + 0.009, name, 11.8, ink, True)
    label(f, 0.055, y - 0.037, v, 10.9, sea)
    for j in range(2):
        label(f, 0.268, y + 0.009 - j * 0.046, train[j], 11.0, ink)
        label(f, 0.584, y + 0.009 - j * 0.046, limit[j], 10.9, ink)
end(
    f,
    7,
    "No source is certified unseen by all three checkpoints.",
    "Pinned revisions and source links on report pages 11–12  /  VG = Visual Genome",
)

f = start(
    8,
    "RECRUITMENT",
    "At the historical yield, plan for 135,436 candidates",
    "Two separate allocations target at least 97.5% recruitment probability per panel, assuming a known constant yield.",
)
tag(f, 0.05, 0.705, "Calibration panel", leaf)
tag(f, 0.292, 0.705, "Validation panel", sea)
label(f, 0.945, 0.705, "CANDIDATES", 10, gray, True, "right")
for idx, (tick, r) in enumerate(
    zip(["5%", "10%", "11.39%*", "15%", "20%", "30%"], d["planning"], strict=True)
):
    y = 0.628 - idx * 0.0774
    if idx == 2:
        bar(f, 0.045, y - 0.033, 0.908, 0.066, green)
    label(f, 0.061, y, tick, 11.8, ink, True)
    l = r["calibration"]
    h = r["validation"]
    bar(f, 0.176, y - 0.018, l / 475000, 0.036, leaf)
    bar(f, 0.176 + l / 475000, y - 0.018, h / 475000, 0.036, sea)
    label(f, 0.94, y, comma(l + h), 12, ink, True, "right")
end(
    f,
    8,
    "*PR #115 observed 654 / 5,740. This scenario allocates 41,613 for calibration and 93,823 for validation.",
    "Exact binomial tails  /  ≥95% combined recruitment by union bound  /  A new source needs its own yield estimate",
)
