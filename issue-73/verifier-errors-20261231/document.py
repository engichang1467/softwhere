"""PR 114 offline verifier audit. No case records, credentials or image dependencies."""

from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from pathlib import Path
import json
from PIL import Image
import pypdf
import pypdfium2

folder = Path(__file__).resolve().parent


def data(name):
    return json.loads((folder / (name + ".json")).read_bytes())


record = data("audit")
S = record["cells"]

images = sorted(folder.glob("0[1-8]-*.png"))
assert len(images) == 8
root = "https://github.com/engichang1467/softwhere"
commit = "93a29960819c5d78abb0aa3c5210d45cff2161f4"
base = folder / "verifier-error-audit.pdf"
C = canvas.Canvas(str(base), pagesize=(640, 825), pageCompression=1, invariant=1)
C.setTitle("SoftWhere | Why the verifier rejects correct pairs")
C.setAuthor("SoftWhere research team")
ink = "#122F43"
teal = "#007B73"
blue = "#2655A2"
rust = "#AA4720"
gray = "#4A6275"
light = "#E5ECEF"


def text(x, y, t, size=11, bold=False, color=ink, width=562, url=None):
    face = "Helvetica-Bold" if bold else "Helvetica"
    w = C.stringWidth(t, face, size)
    assert w <= width and x + w <= 616 and y >= 20, (t, w, x, y)
    C.setFillColor(HexColor(color))
    C.setFont(face, size)
    C.drawString(x, y, t)
    if url:
        C.linkURL(url, (x, y - 2, x + w, y + size + 1), relative=0, thickness=0)


def para(y, t, size=11, width=559):
    for line in simpleSplit(t, "Helvetica", size, width):
        text(36, y, line, size, width=width + 1)
        y -= size * 1.44
    return y - 11


def page(i):
    C.setFillColor(HexColor(teal))
    C.rect(0, 817, 640, 8, stroke=0, fill=1)
    text(36, 789, "SOFTWHERE    /    TEXTAWARE     +     PAIRED STUDIES", 10, True, teal)
    text(535, 789, f"{i:02d}   /   12", 10, True, gray)
    C.setStrokeColor(HexColor(light))
    C.line(36, 51, 604, 51)
    for x, t, src in [
        (36, "Issue #73", "/issues/73"),
        (120, "Registration", "/issues/73#issuecomment-8246498888"),
        (220, "Prior study", "/pull/113#issuecomment-8246259724"),
        (350, "PR #114", "/pull/114"),
        (435, "Revision " + commit[:10], "/commit/" + commit),
    ]:
        text(x, 30, t, 9, True, blue, url=root + src)


def note(y, t):
    text(36, y, t, 13, True, teal)
    return y - 23


def table(y, head, rows, widths):
    for j, row in enumerate([head] + rows):
        x = 36
        if j % 2 == 0:
            C.setFillColor(HexColor("#EDF3F6"))
            C.rect(36, y - 8, sum(widths), 24, stroke=0, fill=1)
        for z, w in zip(row, widths, strict=True):
            text(x + 6, y, str(z), 10, j == 0, teal if j == 0 else ink, w - 10)
            x += w
        y -= 24
    return y - 12


def end(y):
    assert y > 56, y
    C.showPage()


def chart(i):
    page(i + 1)
    C.drawImage(
        str(images[i - 1]), 27, 437, width=586, height=338, preserveAspectRatio=True, anchor="c"
    )
    C.setStrokeColor(HexColor(light))
    C.line(36, 432, 604, 432)
    return 407


n = record["n"]
names = ["DINO", "OWLv2"]
keys = ["dino", "owl"]
orders = ["original", "first", "second"]
allcells = [(names[i], j, S[k][o]) for i, k in enumerate(keys) for j, o in enumerate(orders)]
cells = [(m, j, d) for m, j, d in allcells if j]


def val(x):
    return f"{x:+.2f}"


def pct(x):
    return f"{100 * x:.2f}%"


def interval(v):
    return f"{val(v[0])} to {val(v[1])}"


def pair(t):
    return f"{t['tp']} / {t['fp']}"


def change(z, p):
    d = z["tables"]
    return " / ".join(f"+{d[p][k] - d['fixed'][k]}" for k in ("tp", "fp"))


def fixed(z):
    return z["tables"]["fixed"]


effects = record["effects"]
page(1)
text(36, 742, "Why the verifier rejects correct pairs", 23, True)
text(
    36,
    711,
    "PR #114    /    Offline audit of 3,520 locked responses    /    31 December 2026",
    11,
    True,
    gray,
)
y = para(
    680,
    "The overlap repair finds many more correct pairs. Only a fraction of that gain reaches the accepted dataset. On 344 retired photos, the fixed verifier rejected every missed correct pair because at least one matched center and peak were too far apart. In about 40% of those rejections the two pointer peaks were also too close to each other.",
    11.4,
)
y = note(y - 4, "How much of the improvement survives?")
y = table(
    y,
    ["Detector", "Raw gain", "Useful gain", "Adjusted interval", "Error gain", "Adjusted interval"],
    [
        [
            m,
            val(v["useful"]["complete"]["pp"]),
            val(v["useful"]["fixed"]["pp"]),
            interval(v["useful"]["fixed"]["adjusted"]),
            val(v["false"]["fixed"]["pp"]),
            interval(v["false"]["fixed"]["adjusted"]),
        ]
        for m, v in zip(names, [effects[k] for k in keys])
    ],
    [71, 70, 76, 133, 72, 138],
)
y = para(
    y,
    "All entries are changes in percentage points (pp) over the original predictions, averaged over both choices of retained box. Useful gain counts correct approvals. Error gain counts incorrect approvals. The denominator is all 344 photographs. Rare errors make the latter intervals uncertain.",
    10.6,
)
y = note(y - 3, "Three decisions")
for tag, t in [
    (
        "INVESTIGATE",
        "Distance is the first diagnostic priority. Distance alone accounts for 58.8% to 59.7% of false rejections in each repaired setting.",
    ),
    (
        "RETAIN",
        "Keep the original rule for comparisons. Omitting distance adds 82 to 93 errors per setting. Permitting swapped matches adds 14 to 20.",
    ),
    (
        "HOLD",
        "The original certification failed. Do not release the panel or resume selector training. A reanalysis of these same photos cannot independently certify a successor.",
    ),
]:
    text(36, y, tag, 10, True, rust if tag == "HOLD" else teal)
    for row in simpleSplit(t, "Helvetica", 10.8, 446):
        text(151, y, row, 10.8, width=449)
        y -= 16
    y -= 13
y = para(
    y,
    "The trigger, detector boxes, CLIPSeg peaks, correspondence, reference masks and thresholds come from PR #113. Only the error accounting changes. No new model calls, optimization, data collection or reader evaluation.",
    10.7,
)
end(y)

y = chart(1)
y = note(y, "The accepted workload")
y = table(
    y,
    ["Detector", "Keep", "Correct", "TP", "FP", "FN", "TN", "Recall", "Yield"],
    [
        [
            m,
            j or "Original",
            t["tp"] + t["fn"],
            t["tp"],
            t["fp"],
            t["fn"],
            t["tn"],
            pct(t["tp"] / (t["tp"] + t["fn"])),
            pct(t["tp"] / n),
        ]
        for m, j, d in allcells
        for t in [fixed(d)]
    ],
    [74, 69, 68, 44, 44, 44, 50, 84, 83],
)
y = para(
    y,
    "TP and FP count correct and incorrect accepted pairs. FN and TN count correct and incorrect rejected pairs. Recall is TP divided by all correct pairs. Useful yield is TP divided by 344. A correct pair requires both detector centers inside the corresponding masks. The two orders are correlated views of the same photographs.",
    10.55,
)
end(y)

y = chart(2)
y = note(y, "Mutually exclusive reasons for rejecting a correct pair")
y = table(
    y,
    ["Detector", "Keep", "All FN", "D only", "S only", "D and S", "Missing", "D only / FN"],
    [
        [
            m,
            j or "Original",
            fixed(d)["fn"],
            z["distance"],
            z["spacing"],
            z["joint"],
            z["missing"],
            pct(z["distance"] / fixed(d)["fn"]),
        ]
        for m, j, d in allcells
        for z in [d["rejections"]]
    ],
    [76, 71, 58, 59, 59, 76, 68, 93],
)
y = para(
    y,
    "D requires each detector center and its matched CLIPSeg peak to be at most 10% of the image diagonal apart. S requires at least that separation within each instrument. Equality passes. Both failures count together only in the joint column. The preregistered majority decision requires the same category above half in all four repaired rows.",
    10.55,
)
end(y)

y = chart(3)
y = note(y, "Why agreement and target identity differ")
y = para(
    y,
    "A correct pair can contain distant points on the same instance. Across the repaired settings, 29.4% to 32.0% of the rejected correct pairs had all four points on their assigned masks. A failed distance check identifies a geometric mismatch. It cannot tell us which instrument, if either, misunderstood the request.",
    11,
)
y = note(y - 1, "Which wrong predictions survived?")
y = para(
    y,
    "Across the full audit, the verifier accepted examples with reversed targets, a detector point outside the two target masks, and both detector points outside. We observed shared wrong-instance agreement, detector errors despite correct pointers, and other residual errors. We found no accepted detector collapse onto one annotated target.",
    10.9,
)
y = para(
    y,
    "These are existence statements over all six settings. Each fixed cell has only 6 to 10 false approvals. We withheld error-type counts by instrument and order. A point outside both targets need not be background, and a wrong center need not imply an invalid bounding box.",
    10.9,
)
end(y)

y = chart(4)
y = note(y, "Fixed ablations with the same predictions")
y = table(
    y,
    ["Detector", "Keep", "Neither", "D alone", "S alone", "Both", "Exchange"],
    [
        [
            m,
            str(j),
            *[pair(d["tables"][x]) for x in ("complete", "distance", "spacing", "fixed", "exchange")],
        ]
        for m, j, d in cells
    ],
    [72, 48, 91, 88, 91, 76, 94],
)
y = para(
    y,
    "Each cell gives absolute correct / incorrect admissions. D alone keeps the distance test. S alone keeps both spacing checks. Neither still requires complete coordinates. The exchange probe permits either pairing at the original spacing threshold. Its labels remain tied to the original requests.",
    10.55,
)
y = para(
    y,
    "With distance active, disabling one spacing check at a time did not recover a single correct repaired pair. Disabling both spacing checks added one to three errors per repaired setting. All 42 rows and their rates are in screens.csv.",
    10.55,
)
end(y)

y = chart(5)
y = note(y, "Permutation feasibility after both spacing checks")
y = table(
    y,
    ["Detector", "Keep", "Direct only", "Crossed only", "Both", "Neither", "Extra TP / FP"],
    [
        [m, j or "Original", b["direct"], b["crossed"], b["both"], b["neither"], change(d, "exchange")]
        for m, j, d in allcells
        for b in [d["correspondence"]]
    ],
    [73, 77, 88, 94, 57, 67, 104],
)
y = para(
    y,
    "A crossed-only match means the two original correspondences fail the joint distance test, but swapping pointers satisfies it. A crossed match does not license changing which instance a detector center must hit. Most crossed-only admissions would be errors. Permuting the mapping cannot explain most missed correct pairs.",
    10.55,
)
end(y)

y = chart(6)
y = note(y, "The registered certification decision remains unchanged")
y = table(
    y,
    ["Detector", "Keep", "Precision", "Lower limit", "Coverage", "Lower limit", "Status"],
    [
        [
            m,
            j,
            pct(t["tp"] / a),
            pct(d["original_bounds"][0]),
            pct(a / n),
            pct(d["original_bounds"][1]),
            "HOLD",
        ]
        for m, j, d in cells
        for t in [fixed(d)]
        for a in [t["tp"] + t["fp"]]
    ],
    [76, 53, 84, 93, 88, 94, 73],
)
y = para(
    y,
    "Precision is the fraction of accepted pairs that are correct. Coverage is the fraction of all photos accepted. The minimum protected rates are 90% and 20% respectively. The table uses the original exact one-sided bounds with error 0.05/8 each. No repaired cell cleared even one lower-bound requirement.",
    10.7,
)
y = para(
    y,
    "We also calculate a separate diagnostic family across all six settings and four factorial rules with error 0.05/48 for each of 48 lower bounds. The joint requirement concerns both measures. Zero accepts fails.",
    10.6,
)
end(y)

y = chart(7)
y = note(y, "What an ideal admission rule could do")
y = table(
    y,
    ["Detector", "Keep", "Max TP", "Max yield", "Prior FP", "More needed", "Best-case result"],
    [
        [
            m,
            j,
            c["maximum"],
            pct(c["maximum"] / n),
            fixed(d)["fp"],
            c["min_clean"] if c["min_clean"] is not None else "-",
            "Oracle only" if c["min_clean"] is not None else "Impossible",
        ]
        for m, j, d in cells
        for c in [d["ceiling"]]
    ],
    [73, 45, 72, 82, 70, 105, 115],
)
y = para(
    y,
    "Max yield is the share of detector-correct photos under a perfect truth filter. For the separate expansion bound, keep every existing acceptance, including the errors, and add only correct pairs. Enumerate counts up to all false rejections. The first count clearing both original binomial lower limits is shown above.",
    10.6,
)
y = para(
    y,
    "The two impossible rows require removing some prior errors or changing the detector predictions to qualify on this panel. No amount of additional clean admissions alone can do it. The other rows require 87 and 101 extra clean approvals, even under ideal selection.",
    10.6,
)
end(y)

y = chart(8)
y = note(y, "Changes under the original fixed verifier")
y = table(
    y,
    ["Detector", "Outcome", "Effect pp", "Nominal 95%", "Adjusted interval", "Sparse"],
    [
        [
            m,
            name,
            val(z["pp"]),
            interval(z["nominal"]),
            interval(z["adjusted"]),
            "Yes" if z["sparse"] else "No",
        ]
        for k, m in zip(keys, names)
        for t, name in [("useful", "Correct"), ("false", "Wrong")]
        for z in [effects[k][t]["fixed"]]
    ],
    [82, 73, 77, 126, 134, 69],
)
y = para(
    y,
    "The fixed verifier gives a positive useful-yield gain under both adjusted intervals. For wrong admissions the adjusted intervals include zero. Each wrong-admission contrast has fewer than 10 photographs with nonzero movement. A sparse bootstrap cannot establish safety or equivalence.",
    10.65,
)
y = para(
    y,
    "The interaction is how much enabling both checks changes the benefit of repair beyond the sum of their individual effects. It is a property of this rule and dataset. It does not identify the origin of the model errors.",
    10.55,
)
end(y)

page(10)
text(36, 742, "Full factorial estimates", 21, True)
y = para(
    708,
    "All values are percentage-point effects on the share of 344 photographs. In each screen, average the two retained slots, then subtract the original outcome on the same photograph. Positive wrong-approval effects mean more errors. The two reported outcomes together equal the change in coverage.",
    10.9,
)
for name, tag in (("Useful yield", "useful"), ("False approvals over the entire panel", "false")):
    y = note(y - 3, name + "   /   point change and adjusted interval")
    y = table(
        y,
        ["Screen or effect", "DINO", "Adjusted interval", "OWLv2", "Adjusted interval"],
        [
            [lab, val(d["pp"]), interval(d["adjusted"]), val(o["pp"]), interval(o["adjusted"])]
            for key, lab in zip(
                ("complete", "distance", "spacing", "fixed", "D", "S", "interaction"),
                (
                    "No geometry",
                    "D only",
                    "S only",
                    "Both checks",
                    "D effect",
                    "S effect",
                    "Interaction",
                ),
            )
            for d, o in [(effects["dino"][tag][key], effects["owl"][tag][key])]
        ],
        [136, 63, 151, 64, 147],
    )
y = para(
    y,
    "For each contrast we drew 50,000 common whole-photo bootstrap resamples with NumPy PCG64 seed 114. Nominal intervals use percentiles 2.5 and 97.5. The 28-contrast family uses Bonferroni tail probabilities of 0.05/56 with linear interpolation. All intervals describe this retrospective analysis.",
    10.5,
)
y = para(
    y,
    "For changes z, D effect = ((zD - z0) + (zDS - zS)) / 2. Exchange D and S for the S effect. Interaction = zDS - zD - zS + z0. The supplementary contrasts.csv contains both intervals and sparse and constant flags.",
    10.3,
)
end(y)

page(11)
text(36, 742, "Scope, custody and independent verification", 20.2, True)
y = note(707, "A secondary analysis of a retired pilot")
y = para(
    y,
    "Use the same 344 screened Open Images training photographs from 1,330 candidates in PR #113. Each photo has disjoint masks for two same-category instances with distinct colors. The reference order binds each request to its designated mask. Selection favors clear colors and cannot establish transfer to more ambiguous descriptions. Original results were known before this audit.",
    10.85,
)
y = note(y - 3, "Only the locked numerical predictions and reference masks were scored")
y = table(
    y,
    ["Source", "Substantive", "Repeats", "Total"],
    [
        ["Grounding DINO tiny", "1,376", "32", "1,408"],
        ["OWLv2 base ensemble", "1,376", "32", "1,408"],
        ["CLIPSeg", "688", "16", "704"],
        ["All instruments", "3,440", "80", "3,520"],
    ],
    [221, 143, 103, 94],
)
y = para(
    y,
    "No new RGB access or model call was needed. Repeats checked consistency only. The repair uses one saved alternate after top-box IoU exceeds 0.50, keeping one box fixed and requiring at most 0.50 overlap with it. Compute distances in continuous coordinates on the 518-square input. Floor each coordinate for mask lookup. The distance radius is about 73.26 pixels.",
    10.6,
)
y = note(y - 2, "Evidence checks")
y = para(
    y,
    "The host checked roster and queue commitments, author uniqueness, retired status, mask and model hashes, global receipt binding and repeatability. The prior audit and power files reproduced byte for byte. This checks present consistency with the published evidence. No independently timestamped private commitment was available to prove custody through time.",
    10.6,
)
y = para(
    y,
    "Both final passes agreed, including all original quantities after the reporting expansion. An independent script rebuilt proposal substitution and geometry, verified identities and recomputed all 28 intervals by directly sampling intact photographs. The public verifier independently inverts binomial tails for both admission limits. Source images and sparse instrument intersections stay private.",
    10.6,
)
y = para(
    y,
    "CPU only on the existing AMD EPYC 9B14 host. The measured passes took 14 and 15 seconds including parent replay. Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1 and Pillow 13.0.0. No TPU work, training steps, W&B run, XProf trace or changes to operating defaults.",
    10.6,
)
end(y)

page(12)
text(36, 742, "A more discriminating next test", 21, True)
y = para(
    708,
    "Preserve the frozen screen as the comparison. The audit points toward center-to-peak displacement within objects and mistakes that are close in image space. A wider acceptance rule that must keep all existing errors cannot resolve both problems. The next test should allow bad approvals to be withdrawn.",
    11.2,
)
y = note(y - 3, "Proposed, subject to a new registration")
y = para(
    y,
    "On a fresh, independently masked panel, compare fixed global distance with one predeclared scale-aware rule using only predicted box dimensions. Allow tightening as well as loosening. Keep request correspondence, spacing and detector outputs fixed. Lock both decisions before reading masks. Measure true gains and losses, vetoed errors and new errors. Recheck joint precision and coverage before any eligibility change.",
    10.95,
)
y = para(
    y,
    "Only preregister a new panel after estimating its joint power and documenting the authority to use it. This audit clears no reader or training gate. The scale-aware idea is an untested hypothesis.",
    10.95,
)
y = note(y - 3, "Research basis and implementation")
for label, target in [
    (
        "CLIPSeg, CVPR 2022    /    Prompt-conditioned segmentation",
        "https://openaccess.thecvf.com/content/CVPR2022/html/Luddecke_Image_Segmentation_Using_Text_and_Image_Prompts_CVPR_2022_paper.html",
    ),
    (
        "TIDE, ECCV 2020    /    Error decomposition and oracle caveats",
        "https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123480562.pdf",
    ),
    (
        "Selective Classification, NeurIPS 2017    /    Risk and coverage",
        "https://proceedings.neurips.cc/paper_files/paper/2017/file/4a8423d5e91fda00bb7e46540e2b0cf1-Paper.pdf",
    ),
    (
        "Open Images    /    Google annotations, CC BY 4.0",
        "https://storage.googleapis.com/openimages/web/factsfigures_v7.html",
    ),
    (
        "Immutable registration",
        root + "/blob/ecc525ecc1aeaf8723affa0c2645944edefc3b56/docs/research/pr114-verifier-audit.md",
    ),
    ("Screen definitions and bootstrap", root + "/blob/" + commit + "/tools/oi_verifier.py"),
    ("Sealed receipt replay", root + "/blob/" + commit + "/tools/oi_verifier_audit.py"),
    ("Synthetic regression fixtures", root + "/blob/" + commit + "/tests/test_oi_verifier.py"),
]:
    text(36, y, label, 10.5, True, blue, url=target)
    y -= 17.5
y = para(
    y - 4,
    "Exa Advanced Search and Agent Ultra assisted source discovery. CLIPSeg predicts maps. A single maximum is our point readout. TIDE motivates isolating overlapping errors. Selective classification distinguishes risk on accepted examples from coverage. None of these papers validates our 10% cutoff.",
    10.55,
)
y = note(y - 2, "Reproduce the public evidence")
y = para(
    y,
    "Check SHA256SUMS. Run python verify_aggregates.py beside audit.json, then tables.py, figures.py and document.py. The full private check additionally requires the original lock, its private pins and masks. All eight figures and twelve pages appear in both GitHub comments.",
    10.55,
)
end(y)
C.save()

reader = pypdf.PdfReader(base)
assert len(reader.pages) == 12 and all(p.extract_text().strip() for p in reader.pages)
doc = pypdfium2.PdfDocument(str(base))
sheet = Image.new("RGB", (3 * 416, 4 * 532), "#CFD9E0")
for i in range(12):
    image = doc[i].render(scale=1.65).to_pil()
    image.save(folder / f"page-{i + 1:02}.png", optimize=True)
    image.thumbnail((408, 524))
    sheet.paste(image, (416 * (i % 3) + 4, 532 * (i // 3) + 4))
sheet.save(folder.parent / "overview-114.png")
print(len(reader.pages), "pages", sum(len(t.get("/Annots", [])) for t in reader.pages), "links")
