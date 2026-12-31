"""PR 116 error attribution. No case records, credentials or image dependencies."""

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
commit = "ffe48542611e4993bd12704bd86b74c2431257bb"
base = folder / "false-approval-audit.pdf"
C = canvas.Canvas(str(base), pagesize=(640, 825), pageCompression=1, invariant=1)
C.setTitle("SoftWhere | Why extra approvals failed")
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
        (120, "Registration", "/issues/73#issuecomment-8247937410"),
        (220, "Prior study", "/pull/115#issuecomment-8247728133"),
        (350, "PR #116", "/pull/116"),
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
allrows = [
    (m, j, S[k][o])
    for m, k in zip(("DINO", "OWLv2"), ("dino", "owl"))
    for j, o in enumerate(("original", "first", "second"))
]
rows = [x for x in allrows if x[1]]


def pct(x):
    return f"{100 * x:.2f}%"


def prec(x):
    return pct(x["tp"] / (x["tp"] + x["fp"]))


def vol(x):
    return x["tp"] + x["fp"]


def pp(x):
    return f"{x:+.2f}"


def interval(x):
    return " to ".join(pp(v) for v in x)


def pair(z):
    return f"{z['tp']:g} / {z['fp']:g}"


def gone(c, k):
    return " / ".join(str(c["scale"][v] - c["probes"][k][v]) for v in ("tp", "fp"))


def keep(c, s):
    return f"{s} / {c['scale']['tp']}"


page(1)
text(36, 742, "Why did extra approvals fail?", 23, True)
text(36, 708, "PR #116    /    Retrospective audit    /    31 December 2026", 11, True, gray)
y = para(
    678,
    "We compared predicted-box scaling with a global distance rule allowed to approve exactly as many pairs. Scaling admitted 0 to 7 more correct pairs per 654 photos. Every adjusted interval included zero. The large gain over the earlier fixed limit therefore leaves the benefit of scaling itself unresolved.",
    11.7,
)
y = note(y - 2, "The decision on a new separation-cap trial")
for name, status, sentence in [
    (
        "Ranking",
        "HOLD",
        "At equal coverage, no detector and retained-slot setting showed a strictly positive adjusted lower bound.",
    ),
    (
        "Selective veto",
        "PASS",
        "In every setting the cap removed a larger fraction of errors than of correct approvals.",
    ),
    (
        "Operating rates",
        "HOLD",
        "Observed coverage exceeded 20% throughout. Precision reached only 79.55% to 86.67%, below the required 90%.",
    ),
]:
    text(36, y, name, 10.7, True)
    text(153, y, status, 10.6, True, teal if status == "PASS" else rust)
    for t in simpleSplit(sentence, "Helvetica", 10.65, 388):
        text(219, y, t, 10.65, width=390)
        y -= 15.8
    y -= 12
y = note(y - 10, "Stop this cap design")
y = para(
    y,
    "Only one of the three registered conditions passed. Do not advance this cap to an independent validation run or substitute a different veto. Keep the original scientific panels, reader replay and training paused. The existing acceptance criteria and implementation defaults remain unchanged.",
    11.25,
)
y = note(y - 4, "Evidence and scope")
y = para(
    y,
    "The audit used the complete PR #115 lock. It covers two detectors, three choices of retained prediction, six equal-volume comparisons, 18 veto evaluations and 50,000 common photograph resamples. No new RGB data, inference, training, model selection or threshold grid was needed.",
    10.95,
)
y = para(
    y,
    "The 97 new error events and 220 new correct admissions are repeated occurrences across the four repaired settings. They are not independent photos. Findings concern point localization on a selected population and do not establish a downstream reader gain.",
    10.8,
)
end(y)

y = chart(1)
y = note(y, "Three approaches compared on the same predicted points")
y = table(
    y,
    ["Detector", "Keep", "Fixed TP / FP", "Scaled TP / FP", "Global TP / FP", "Budget"],
    [
        [m, i or "Top", pair(c["fixed"]), pair(c["scale"]), pair(c["equal"]), vol(c["scale"])]
        for m, i, c in allrows
    ],
    [75, 62, 109, 112, 117, 85],
)
y = para(
    y,
    "TP / FP counts correct and erroneous admissions. A correct pair requires both detector centers in their own assigned reference masks. The budget counts all approvals under the scaled rule and its matched global comparator. Top uses both original boxes. The repair preserves slot 1 or 2. Only the four repaired rows are primary.",
    10.5,
)
end(y)

y = chart(2)
y = note(y, "Scaled minus matched-global differences in percentage points")
y = table(
    y,
    ["Detector", "Slot", "Yield pp", "Nominal 95%", "Adjusted interval", "Precision pp"],
    [
        [
            m,
            i,
            pp(e["yield_pp"]),
            interval(e["nominal"]),
            interval(e["adjusted"]),
            pp(e["precision_pp"]),
        ]
        for m, i, c in rows
        for e in [c["equal"]]
    ],
    [74, 45, 74, 128, 132, 108],
)
y = para(
    y,
    "Useful yield is the correct count divided by 654. Precision divides by the approval count. Equal volume makes the useful count difference equal to the number of errors avoided. The intervals measure useful-yield differences. All adjusted intervals include zero. Exact volume matching uses information about this cohort and is retrospective.",
    10.6,
)
y = para(
    y,
    "No observed cutoff split a tied boundary group. The same tie rule was used in every resample. The four primary intervals use Bonferroni tails of 0.00625.",
    10.55,
)
end(y)

y = chart(3)
y = note(y, "How the scaled approvals differ from the original PR #115 check")
y = table(
    y,
    ["Detector", "Keep", "Correct added", "Correct lost", "Errors added", "Retained", "Revoked"],
    [
        [
            m,
            j or "Top",
            *[
                q[k]
                for k in (
                    "correct_added",
                    "correct_lost",
                    "errors_added",
                    "errors_retained",
                    "errors_removed",
                )
            ],
        ]
        for m, j, c in allrows
        for q in [c["movement"]]
    ],
    [75, 61, 100, 86, 92, 76, 71],
)
y = para(
    y,
    "Retained and revoked refer to errors of the original fixed rule. The four repaired settings contributed 97 new error events and 220 new correct events. Adding these over settings describes repeated decisions, not distinct photos. The chart and table deliberately use different baselines.",
    10.6,
)
end(y)

y = chart(4)
y = note(y, "What the geometry tells us")
y = para(
    y,
    "A competitor is as close or closer when either a peak is no farther from the other center, or a center is no farther from the other peak. This happened in roughly 55% of new errors and 15% of newly correct approvals. It is a clue to ambiguity, not proof that the model chose the wrong object for that reason.",
    10.8,
)
y = para(
    y,
    "For the slots exceeding the old distance limit, we checked whether the peak lay outside its own closed rectangle, the distance exceeded half the smaller separation, or aspect ratio was at least 2:1. A point outside a rectangle can still land in the instance mask. Full vetoes test all applicable slots and may also remove inherited approvals.",
    10.8,
)
y = note(y, "Where the points landed")
y = para(
    y,
    "Around 60% of newly wrong pairs had a detector center on the competing target. Finer location categories are protected. Relative to the annotated masks, outside both targets can mean an unannotated object or another location. It does not establish background.",
    10.7,
)
end(y)

y = chart(5)
y = note(y, "How the cap changes the parent scaled decisions")
y = table(
    y,
    ["Detector", "Slot", "Correct lost", "Errors removed", "Loss rate", "Removal rate"],
    [
        [
            m,
            i,
            a["tp"] - p["tp"],
            a["fp"] - p["fp"],
            pct(1 - p["tp"] / a["tp"]),
            pct(1 - p["fp"] / a["fp"]),
        ]
        for m, i, c in rows
        for a, p in [(c["scale"], c["probes"]["cap"])]
    ],
    [78, 60, 100, 115, 97, 111],
)
y = para(
    y,
    "Each scaled distance limit is additionally restricted to half the smaller of detector separation and pointer separation. The cap removes 40.00% to 57.14% of errors but also 20.71% to 29.53% of correct approvals. This passes the proportional-removal condition alone.",
    10.6,
)
y = para(
    y,
    "The two percentages use different denominators. In absolute counts the cap sacrificed more correct pairs than it removed errors in all four settings.",
    10.6,
)
end(y)

y = chart(6)
y = note(y, "Separate diagnostics against the same scaled baseline")
y = table(
    y,
    ["Detector", "Slot", "Cap TP / FP", "Contain TP / FP", "Contain precision", "Contain coverage"],
    [
        [m, i, pair(c["probes"]["cap"]), pair(t), prec(t), pct(vol(t) / n)]
        for m, i, c in rows
        for t in [c["probes"]["inside"]]
    ],
    [73, 44, 92, 110, 120, 120],
)
y = para(
    y,
    "Containment requires both peaks within their predicted rectangles. It removed 6-11 errors and lost 7-8 correct pairs. The long-box check restores the old limit only for slots with aspect ratio at least 2:1. Its protected spans are disclosure ranges, not confidence intervals. Full derived ranges are included in vetoes.csv.",
    10.6,
)
y = para(
    y,
    "No checks were combined or selected for promotion. A different rule would need its own hypothesis and independent evaluation.",
    10.65,
)
end(y)

y = chart(7)
y = note(y, "A prioritization decision, not a deployment test")
y = table(
    y,
    ["Detector", "Slot", "Precision", "Lower limit", "Coverage", "Lower limit", "Useful yield"],
    [
        [
            m,
            i,
            prec(c),
            pct(c["precision_lb"]),
            pct(vol(c) / n),
            pct(c["coverage_lb"]),
            pct(c["tp"] / n),
        ]
        for m, i, r in rows
        for c in [r["probes"]["cap"]]
    ],
    [74, 42, 89, 92, 85, 89, 90],
)
y = para(
    y,
    "For follow-up priority the observed precision needed to reach 90% and observed coverage 20% in each setting. Every precision value misses the requirement. The separate one-sided exact confidence limits use error 0.05/8 per bound and are descriptive on this retired cohort.",
    10.6,
)
y = para(
    y,
    "Even the strongest precision lower limit is below 78%. A more permissive interpretation of the uncertainty cannot make the observed precision reach 90%.",
    10.6,
)
end(y)

y = chart(8)
y = note(y, "What the oracle measures")
y = table(
    y,
    ["Detector", "Keep", "Eligible", "Eligible correct", "Budget", "Ceiling TP", "Scaled TP"],
    [
        [
            m,
            j or "Top",
            c["eligible"],
            c["eligible_correct"],
            vol(c["scale"]),
            c["equal"]["tp_ceiling"],
            c["scale"]["tp"],
        ]
        for m, j, c in allrows
    ],
    [78, 64, 76, 106, 71, 86, 80],
)
y = para(
    y,
    "The diagnostic ceiling equals the smaller of the number of eligible correct photos and the scaled approval budget. Eligibility here means only complete coordinates and both spacing gates. It gives no permission to enroll an image. Filling those slots using truth would leak the reference into the decision.",
    10.5,
)
end(y)

page(10)
text(36, 742, "How the new errors were attributed", 21, True)
y = para(
    705,
    "We examined scaled approvals that the original fixed rule rejected. A single photo can appear in several settings. The 97 error events and 220 correct events are descriptive pools. Percentages here are rounded independently to five points to protect uncommon mechanisms.",
    11.2,
)
y = note(y - 3, "Three mutually exclusive types of new error")
y = table(
    y,
    ["Mechanism", "Approximate share of 97 events"],
    [
        ["Shared wrong-instance agreement", "40%"],
        ["Correct pointer pair despite detector error", "35%"],
        ["Other detector and pointer errors", "30%"],
    ],
    [329, 230],
)
y = para(
    y,
    "The three displayed values sum to 105% because they are rounded separately. We have not renormalized them. Shared wrong-instance agreement means that on at least one failed request the detector and pointer hit the same competing annotated target. It takes precedence over other residual errors.",
    10.75,
)
y = para(
    y,
    "When both methods agree on the wrong instance, making their distance limit tighter may still admit the error. A correct pointer pair alongside a detector miss is a different problem. Agreement alone cannot certify the identity of the referent.",
    10.75,
)
y = note(y, "What was withheld")
y = para(
    y,
    "The detector-only partition covers reversal, collapse, one center outside and two centers outside. At least one part did not meet the disclosure requirement, so the entire split is withheld. No case intersections, coordinates, masks, prompts or receipts are included. The long-box veto is interval-valued because exact differences would reveal protected mechanism counts.",
    10.65,
)
y = para(
    y,
    "These decisions were documented before outcome analysis. The private exact replay and the public summary were checked independently. Only full-panel counts, protected bands and uncertainty summaries were exported.",
    10.65,
)
y = note(y, "Implication")
y = para(
    y,
    "The evidence motivates measuring target identity separately from spatial agreement. It cannot establish why a model made a particular error or whether a learned visual selector improved any downstream answer.",
    10.75,
)
end(y)

page(11)
text(36, 742, "Design, computation and checks", 21, True)
y = note(705, "A paired replay with no new visual inference")
y = para(
    y,
    "Use 654 retired Open Images training photographs with two same-category targets, different colors and disjoint instance masks. Grounding DINO, OWLv2 and CLIPSeg each supplied 1,324 locked responses, including 16 repeated requests. The 48 repeats verified consistency and provided no additional observations.",
    10.8,
)
y = para(
    y,
    "The 518-square input has an original distance limit of 73.26 pixels. Both center and peak separations must reach that limit. The scaled rule uses the half-diagonal of each selected predicted box. The repair keeps one top prediction and conditionally replaces the other with a saved alternate after overlap above 0.50. Continuous distances precede floored mask lookup.",
    10.75,
)
y = note(y - 2, "Match the approval count before scoring")
y = para(
    y,
    "Rank complete spacing-eligible pairs by their larger detector-to-pointer distance. Admit K pairs, where K is the scaled rule's count. Below the cutoff assign weight one. At a split tie assign each tied observation the remaining capacity divided by the tie count. Recompute K and the boundary within each of 50,000 common whole-photo draws using PCG64 seed 116. No correctness label defines membership.",
    10.75,
)
y = para(
    y,
    "Two-sided linear percentile intervals use 0.025 tails, and 0.00625 for the adjusted primary comparisons. Across resamples, we compared a frequency-weighted implementation with a separate implementation that sorts repeated rows from scratch. The same adaptive matching procedure is required in both.",
    10.75,
)
y = note(y - 2, "Execution record")
y = para(
    y,
    "On the existing AMD EPYC 9B14 CPU host, both complete audit passes took 19 seconds each, including parent reconstruction. Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1 and Pillow 13.0.0. PR #115's public metrics, power file and private decision commitment reproduced exactly. Present consistency cannot independently prove historical custody.",
    10.65,
)
y = para(
    y,
    "All 300,000 resampled comparisons and 18 vetoes were checked. No new model call, RGB access, training, TPU job, W&B run or XProf trace was required. Existing infrastructure costs were not separately metered.",
    10.65,
)
end(y)

page(12)
text(36, 742, "Decision and next research question", 21, True)
y = note(705, "Do not advance the separation cap")
y = para(
    y,
    "The cap filtered out a larger fraction of errors than of correct pairs, but its precision was inadequate. The evidence also failed to establish a consistent equal-volume ranking advantage. Neither containment nor an aspect-ratio veto was eligible to replace it.",
    11.2,
)
y = note(y - 2, "Proposed next question")
y = para(
    y,
    "Can a different frozen source of instance evidence reduce shared wrong-target approvals at the same volume? Before spending compute, audit what is available beyond a single peak. Preregister one comparison with the same detector predictions, a separately calibrated global comparator and independent masks. Require fewer errors while preserving useful yield, precision and coverage.",
    11.1,
)
y = para(
    y,
    "The panel is retired. Do not fit a new threshold or reuse it for confirmation. The original reader and training holds remain active. No follow-up trial has been launched.",
    10.85,
)
y = note(y - 2, "Primary sources and implementation")
for label, url in [
    (
        "Selective classification   /   Risk and coverage",
        "https://jmlr.org/papers/volume24/21-0048/21-0048.pdf",
    ),
    (
        "TIDE   /   Independent error interventions",
        "https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123480562.pdf",
    ),
    (
        "CLIPSeg   /   Prompt-conditioned segmentation",
        "https://openaccess.thecvf.com/content/CVPR2022/papers/Luddecke_Image_Segmentation_Using_Text_and_Image_Prompts_CVPR_2022_paper.pdf",
    ),
    ("OCDet   /   Center-distance conventions", "https://arxiv.org/html/2411.15653"),
    (
        "Open Images   /   Google annotations, CC BY 4.0",
        "https://storage.googleapis.com/openimages/web/factsfigures_v7.html",
    ),
    (
        "Preregistration",
        root + "/blob/de9787db94090f286b64253dea31e23398c0f715/docs/research/pr116-false-approvals.md",
    ),
    ("Disclosure clarification", root + "/issues/73#issuecomment-8248008511"),
    ("Geometry, matching and resampling", root + "/blob/" + commit + "/tools/false_approval.py"),
    (
        "Offline audit and disclosure checks",
        root + "/blob/" + commit + "/tools/false_approval_audit.py",
    ),
    ("Synthetic regression tests", root + "/blob/" + commit + "/tests/test_false_approval.py"),
]:
    text(36, y, label, 10.5, True, blue, url=url)
    y -= 18
y = para(
    y - 4,
    "Exa Advanced Search and Agent Ultra assisted discovery of research on risk and coverage, geometry and wrong-instance errors. The matching procedure and decision criteria are local to this study.",
    10.55,
)
y = para(
    y,
    "Check SHA256SUMS, then run verify_aggregates.py, tables.py, figures.py and document.py beside audit.json. The separate private reconstruction requires authorized archives. Both GitHub results comments include all figures and report pages.",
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
sheet.save(folder.parent / "overview-116.png")
print(len(reader.pages), "pages", sum(len(t.get("/Annots", [])) for t in reader.pages), "links")
