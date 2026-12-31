"""PR 112 offline replay. No case records, credentials or image dependencies."""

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
S = record["models"]

images = sorted(folder.glob("0[1-8]-*.png"))
assert len(images) == 8
root = "https://github.com/engichang1467/softwhere"
commit = "58e5835dd882e97f9aaca178e793f9a49458c9da"
base = folder / "offline-collapse-audit.pdf"
C = canvas.Canvas(str(base), pagesize=(640, 825), pageCompression=1, invariant=1)
C.setTitle("SoftWhere | Offline analysis of paired localization failures")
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
        (120, "Registration", "/issues/73#issuecomment-8245234470"),
        (220, "Prior study", "/pull/111#issuecomment-8245108609"),
        (350, "PR #112", "/pull/112"),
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


names = ["dino", "owl"]
titles = ["Grounding DINO", "OWLv2"]


def value(m, key):
    return S[m]["reach"][key]


def policy(m, key):
    return S[m]["policies"][key]


def pct(x):
    return f"{x:.2%}"


def interval(v):
    return f"[{v[0]:+.2f}, {v[1]:+.2f}]"


page(1)
text(36, 734, "Can the saved boxes recover", 27, True)
text(36, 699, "the missing target?", 27, True)
text(
    36,
    664,
    "PR #112    /    31 December 2026    /    Offline audit of 450 retired Open Images photographs",
    11.6,
    False,
    gray,
)
for i, (tag, val) in enumerate(
    [("PHOTOGRAPHS", "450"), ("DINO GAIN", "+25.11 pp"), ("OWLv2 GAIN", "+18.89 pp")]
):
    x = 36 + 193 * i
    text(x, 605, tag, 10, True, teal)
    text(x, 565, val, 24, True)
C.setFillColor(HexColor("#E5F4EF"))
C.rect(36, 450, 566, 86, stroke=0, fill=1)
text(51, 506, "DECISION    /    PROPOSE A NEW VALIDATION PANEL", 10.7, True, teal)
text(51, 475, "Test proposal diversity first. Keep training paused.", 16, True)
y = para(
    416,
    "The original detector often selected the same object for two different color requests. When the top boxes overlapped strongly, a fixed rule kept one and tried the other request’s saved alternate. The rule used no answer mask, no new model calls and no fitting.",
    11.4,
)
y = note(y, "What improved")
y = para(
    y,
    "Averaging the two choices of which box to keep raised paired success from 32.22% to 57.33% for Grounding DINO and from 40.44% to 59.33% for OWLv2. The repair exceeded the unchanged baseline and the generic alternate on both detectors. Noun-only and kept-request alternatives came much closer.",
    11.4,
)
y = note(y, "What remains unresolved")
y = para(
    y,
    "A higher success rate on a retired panel cannot establish a prospective benefit. The original CLIPSeg verifier still fails its requirements. No improvement in enrollment, reader performance or selector utility has been established. All 450 photos remain excluded.",
    11.4,
)
y = para(
    y,
    "Pages 2-6 examine proposals, repairs and order. Pages 7-9 cover rejection mechanisms and subgroup checks. Pages 10-12 give verification, next decisions and reproduction details.",
    10.5,
)
end(y)

y = chart(1)
y = note(y, "The saved set has up to four candidate points")
y = para(
    y,
    "For each color request use its top proposal and the first subsequent valid box with intersection over union (IoU) at most 0.50 relative to that request’s top box. Both detectors retained an alternate for all 900 requests. Only these selected proposals survived the original run.",
)
y = table(
    y,
    ["How far the answer key can reach", "DINO", "OWLv2"],
    [
        ("Original paired hits", "145", "182"),
        ("Additional hits keeping request ownership", "+246", "+195"),
        ("Additional reach by reversing correspondence", "+10", "+9"),
        ("Additional reach by pooling both requests", "+0", "+2"),
        ("Unreachable in the four saved points", "49", "62"),
    ],
    [378, 95, 87],
)
y = para(
    y,
    "Each row after the baseline adds a distinct set of photos. Mask-based choice can use the answers. Its 86.89% and 83.78% ownership-preserving ceilings are not achievable performance estimates.",
)
end(y)

y = chart(2)
y = note(y, "Which alternate reaches the instance the top pair missed?")
y = table(
    y,
    ["Among the original same-target failures", "DINO", "OWLv2"],
    [
        ("Both requests' alternates reach it", "201", "156"),
        ("Only the originally wrong request's alternate", "26", "14"),
        ("Only the originally correct request's alternate", "6", "5"),
        ("Neither alternate", "25", "15"),
        ("All original same-target failures", "258", "190"),
    ],
    [375, 94, 91],
)
y = para(
    y,
    "A collapse means both centers landed inside one foreground instance. The centers need not be identical. Because the masks are disjoint, exactly one of the two original slots is correct in such a pair.",
)
y = para(
    y,
    "For DINO, 201 + 26 = 227 collapses admit a correct replacement for the wrong slot. For OWLv2, 156 + 14 = 170. The correct slot alone can supply the missing instance in another six and five cases, but only if the request correspondence is changed.",
)
end(y)

y = chart(3)
y = note(y, "One decision, no mask at selection time")
y = para(
    y,
    "If the original boxes overlap by more than 0.50 IoU, keep one. Use the displaced request's alternate only if valid and at most 0.50 IoU with the kept box. Otherwise keep the original pair. Score both choices of kept request and average equally within each photo.",
)
y = table(
    y,
    ["Trigger and selection", "DINO", "OWLv2"],
    [
        ("Trigger fired", "270", "204"),
        ("Triggered pairs that had collapsed", "256", "188"),
        ("Trigger precision / recall for collapse", "94.81% / 99.22%", "92.16% / 98.95%"),
        ("Correct pairs gained / lost, expected", "113 / 0", "85 / 0"),
    ],
    [301, 132, 127],
)
y = para(
    y,
    "All observed rescues came from collapsed pairs. Zero losses in this replay do not guarantee safety elsewhere. The replacement rule was not allowed to pick the better of two outcomes. Fractional totals are expected photograph equivalents.",
)
end(y)

y = chart(4)
y = note(y, "Six protected contrasts, each using the complete photo as a unit")
y = para(
    y,
    "The first contrast subtracts rejected correct pairs from additional correct pairs reachable using request-preserving candidate choice. It compares two upper bounds on different interventions. It is a rule for prioritizing work, not the measured benefit of a repair.",
)
y = table(
    y,
    ["Gain in pp", "Detector", "Nominal 95%", "Adjusted 99.1667%"],
    [
        (label, short, interval(S[m]["estimates"][k][1:3]), interval(S[m]["estimates"][k][3:]))
        for label, k in [
            ("Priority", "priority"),
            ("Own vs top", "repair_top"),
            ("Own vs generic", "repair_generic"),
        ]
        for m, short in zip(names, ["DINO", "OWL"])
    ],
    [132, 89, 165, 172],
)
y = para(
    y,
    "Both priority lower limits are positive. The repair also clears its two registered comparisons on both detectors. The analysis nominates a future study only.",
)
end(y)

y = chart(5)
y = note(y, "Average over every possible assignment")
y = para(
    y,
    "For fixed top points on two disjoint masks, assigned success A and reversed success R cannot both occur. A uniformly random assignment has expected success (A + R) / 2. The advantage of retaining the original assignment is (A - R) / 2. A collapsed or outside pair contributes zero.",
)
y = table(
    y,
    ["Original pairing", "DINO", "OWLv2"],
    [
        ("Assigned / reversed", "145 / 4", "182 / 7"),
        ("Both targets reached in either order", "149", "189"),
        ("Exact blind success, expected", "74.5 / 450", "94.5 / 450"),
        ("Exact assignment gain, pp", "+15.67", "+19.44"),
        ("Nominal 95% interval, pp", *[interval(S[m]["estimates"]["exact_gain"][1:]) for m in names]),
    ],
    [277, 143, 140],
)
y = para(
    y,
    "The earlier coordinate-sorted control succeeded on 70 and 98 photos. The exact mean integrates the two possible assignments without generating another random order. Both estimates concern the same 450 photos.",
)
end(y)

y = chart(6)
y = note(y, "Disjoint rejection causes on the original valid predictions")
y = table(
    y,
    ["Reason", "DINO per 74 rejects", "OWL per 105 rejects"],
    [
        ("Distance only", "56   /   75.68%", "70   /   66.67%"),
        ("Separation only", "1   /   1.35%", "1   /   0.95%"),
        ("Both", "17   /   22.97%", "34   /   32.38%"),
        ("Missing pointer", "0", "0"),
    ],
    [252, 153, 155],
)
y = para(
    y,
    "All 74 and 105 rejected pairs were correct according to the original masks. They represent 51.03% and 57.69% of the correct detector pairs. On the complete roster, the corresponding proportions are 16.44% and 23.33%.",
)
y = para(
    y,
    "A verifier can reject even when the pointer and detector both hit their assigned masks. In this case they can still be far apart within one object or too close across objects. These counts describe failures of the checks and do not establish their underlying visual cause.",
)
end(y)

y = chart(7)
y = note(y, "Keep the original verifier decision")
y = para(
    y,
    "For each request, agreement requires distance at most 10% of the image diagonal. Each system's points must also be separated by at least 10%. These are independent conditions on the same two pairs of coordinates. Equality passes. Omitting either alone leaves joint failures rejected.",
)
y = table(
    y,
    ["Condition checked", "DINO precision", "OWL precision"],
    [
        ("Original screen", "71 / 74    95.95%", "77 / 79    97.47%"),
        ("Ignore distance", "127 / 146    86.99%", "147 / 196    75.00%"),
        ("Ignore separation", "72 / 136    52.94%", "78 / 115    67.83%"),
    ],
    [260, 154, 146],
)
y = para(
    y,
    "Removing separation helps only one valid case per detector at a large error cost. These are counterfactual counts, with no threshold search. The original acceptance rule already failed the required precision or coverage bounds. It was not applied to the repaired pairs.",
)
end(y)

y = chart(8)
y = note(y, "Interpret the denominators carefully")
y = para(
    y,
    "The smaller mask covers less than 5% of the 518-square image in 267 photos, 5% to below 10% in 115 and at least 10% in 68. Another segmented class is present in 196 photos. The other 254 have only the pair category labeled. Missing annotations can obscure actual clutter.",
)
y = para(
    y,
    "The first three columns for each detector divide by all photographs in the group. The fourth divides by detector-correct pairs in the group. Collapse and additional reach are different measures, even when rounded percentages coincide.",
)
y = note(y, "Disclosure and selection")
y = para(
    y,
    "Groups need at least 30 denominator photos, 10 events and 10 non-events. We withhold an entire rate within a partition when needed to protect small complementary cells. Rounded rejection rates were also checked against the previous published margins. No analysis crosses area, clutter and detector identities.",
)
y = para(
    y,
    "This cohort was selected for color stability and separation. The group differences do not identify causal effects of object size, language complexity or image clutter.",
)
end(y)

page(10)
text(36, 734, "How much does the replacement prompt matter?", 22, True)
y = note(691, "The generic comparison tests the entire decision rule")
y = para(
    y,
    "Requiring the alternate to be distinct from the retained box changes the number of replacements. Generic proposals qualified less often than the displaced request's own proposals. Their difference combines candidate availability and assignment quality.",
)
y = table(
    y,
    ["Detector and source", "Changed", "Rescued", "Lost", "Success", "Rate"],
    [
        (
            prefix + " / " + tag,
            f"{p['changed']:g}",
            f"{p['rescues']:g}",
            f"{p['harms']:g}",
            f"{p['success']:g}",
            pct(p["success"] / 450),
        )
        for m, prefix in zip(names, ["DINO", "OWL"])
        for k, tag in [
            ("displaced", "own"),
            ("incumbent", "kept"),
            ("noun", "noun"),
            ("generic", "generic"),
        ]
        for p in [policy(m, k)]
    ],
    [166, 78, 78, 55, 90, 93],
)
y = note(y, "The noun and kept-request controls make a stronger challenge")
y = para(
    y,
    "Compared with the noun alternate, the displaced request's own alternate adds only 2.22 pp for Grounding DINO and 2.56 pp for OWLv2. Compared with the kept request's alternate, the gaps are 2.11 and 1.00 pp. Neither comparison was in the adjusted primary family. These are exploratory differences.",
)
y = para(
    y,
    "Both requests frequently have access to the other instance. This supports a proposal-diversity hypothesis. It does not isolate a language-specific advantage, and this experiment is not a live SoftWhere selector evaluation.",
)
y = note(y, "What the exact averaging means")
y = para(
    y,
    "A trigger has two possible choices of which request to keep. Each gets weight one half, even when a replacement is unavailable. A fractional count reflects an expectation over these choices, not a partial photograph or extra data.",
)
end(y)

page(11)
text(36, 736, "Methods, verification and limits", 22, True)
y = note(692, "What was available")
y = para(
    y,
    "The frozen PR #111 panel has 450 photographs, 900 color requests and original reference masks for two objects of the same class. The stored detector records contain selected proposals, not all raw boxes. The separate CLIPSeg records contain one peak per request, not the full segmentation maps. No new detector or reader ran.",
)
y = para(
    y,
    "The replay used 3,236 integrity-checked receipts per detector and 916 for CLIPSeg. It checked every queue, repeated task, roster assignment, exclusion record and mask hash before scoring. The separate input snapshot was taken before this audit. The published parent outcomes and artifact checksum provide an additional check on the baseline.",
)
y = note(y, "Uncertainty is conditional on this panel")
y = para(
    y,
    "Seed 112 drives 50,000 NumPy PCG64 bootstrap draws of 450 complete photographs. Each draw contains all outcomes for both detectors and all repair choices. Percentile interpolation is linear. The four repair tests and two priority tests use Bonferroni limits with tail error 0.05/12. Other intervals are descriptive.",
)
y = table(
    y,
    ["Nominal 95% interval, pp", "DINO", "OWLv2"],
    [
        (tag, *[interval(S[m]["estimates"][key][1:3]) for m in names])
        for tag, key in [
            ("Additional reachable pairs", "assigned_room"),
            ("Rejected valid pairs / 450", "rejected_valid"),
            ("Exact assignment advantage", "exact_gain"),
        ]
    ],
    [233, 162, 165],
)
y = note(y, "Software checks")
y = para(
    y,
    "The network-isolated CPU replays took 9 and 8 seconds and produced identical aggregate bytes. Another implementation checked candidate sets, trigger decisions, verifier causes and all 36 interval endpoints using frequency-weighted draws. Worker and archive checks found no change to the original lock. There was no profiling or training workload.",
)
end(y)

page(12)
text(36, 735, "What should be tested next?", 23, True)
y = note(688, "Proposed PR #113   /   Independent validation of the fixed repair")
y = para(
    y,
    "Use fresh, independently cleared photographs with distinct source authors, same-class distractors and verified instance masks. Freeze the trigger and four candidate sources in advance. Match proposal opportunity explicitly. Power the comparisons against noun and kept-request controls using a declared useful incremental effect.",
)
y = para(
    y,
    "Measure recovered pairs and newly broken pairs separately. Include a prompt-permuted control, keep every failure and predefine harm, precision and coverage limits. A separate study would be needed to test a learned or pointer-guided choice of which prediction to keep.",
)
y = note(y, "Holds that remain in force")
y = para(
    y,
    "This analysis uses the same retired, color-screened sample that motivated the hypothesis. It cannot establish performance on new data, human language understanding, a valid enrollment service, speedup or a downstream reader benefit. No acceptance rule or default changed. Issues #80 and #76 remain blocked. Issue #77 and the historical replay remain paused.",
)
y = note(y, "Evidence and reproduction")
for name, src in [
    ("Issue #73   /   Preregistration", root + "/issues/73#issuecomment-8245234470"),
    (
        "PR #112   /   Immutable protocol",
        root
        + "/blob/819b23e28cd00df2c34d3d3627adcc72c46df944/docs/research/pr112-offline-collapse.md",
    ),
    (
        "PR #112   /   Reachability, alternatives and agreement checks",
        root + "/blob/" + commit + "/tools/oi_failure.py",
    ),
    ("PR #112   /   Replay and privacy controls", root + "/blob/" + commit + "/tools/oi_replay.py"),
    ("PR #112   /   Regression fixtures", root + "/blob/" + commit + "/tests/test_oi_replay.py"),
    ("PR #111   /   Original mask validation", root + "/pull/111#issuecomment-8245108609"),
    ("PR #110   /   Prior synthetic control", root + "/pull/110#issuecomment-8243900845"),
    ("PR #109   /   Geometric failure analysis", root + "/pull/109#issuecomment-8243042279"),
    (
        "Open Images   /   Image metadata, mask construction and license terms",
        "https://storage.googleapis.com/openimages/web/factsfigures_v7.html",
    ),
]:
    text(36, y, name, 10.4, True, blue, url=src)
    y -= 18
y -= 7
y = para(
    y,
    "Google Open Images provides the annotations under CC BY 4.0. No individual photograph, mask, prompt, outcome record, source location or image fingerprint appears in this public report.",
    10,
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
sheet.save(folder.parent / "overview-112.png")
print(len(reader.pages), "pages", sum(len(t.get("/Annots", [])) for t in reader.pages), "links")
