"""Nine-page public review. Only PR #109 aggregate files are inputs."""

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


record = data("study")
S = record["secondary"]
P = record["primary"]
images = sorted(folder.glob("0[1-6]-*.png"))
assert len(images) == 6
root = "https://github.com/engichang1467/softwhere"
commit = "816c0e66d87804017a7bdfc7da6635113b2592b6"
base = folder / "frozen-geometry-audit.pdf"
C = canvas.Canvas(str(base), pagesize=(640, 825), pageCompression=1, invariant=1)
C.setTitle("SoftWhere | Target discrimination and frozen box geometry")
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
    text(535, 789, f"0{i}   /   09", 10, True, gray)
    C.setStrokeColor(HexColor(light))
    C.line(36, 51, 604, 51)
    for x, t, src in [
        (36, "Issue #73", "/issues/73"),
        (120, "Registration", "/issues/73#issuecomment-8242687054"),
        (220, "Prior study", "/pull/108#issuecomment-8242502908"),
        (350, "PR #109", "/pull/109"),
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


page(1)
text(36, 734, "Do the predictions distinguish", 27, True)
text(36, 700, "the targets when the boxes miss?", 27, True)
text(
    36,
    664,
    "PR #109    /    31 December 2026    /    Offline audit of the Visual Genome pilot",
    12.4,
    False,
    gray,
)
for i, (tag, value) in enumerate(
    [("RETIRED BLOCKS", "400"), ("ORIGINAL PASSES", "3 / 400"), ("FEWEST EVALUATIONS", "609")]
):
    x = 36 + 192 * i
    text(x, 605, tag, 10, True, teal)
    text(x, 566, value, 26, True)
C.setFillColor(HexColor("#E5F4EF"))
C.rect(36, 452, 566, 85, stroke=0, fill=1)
text(51, 506, "DECISION    /    PRESERVE THE FAILURE AND KEEP TRAINING PAUSED", 10.8, True, teal)
text(51, 475, "Test the measurement before buying more labels.", 16, True)
y = para(
    417,
    "Both frozen detectors usually assigned more overlap to the original pair of requests than to the reversed pair. On individual requests, the predicted center also favored the assigned region more often than the strict overlap test did. Neither result establishes semantic correctness.",
    11.4,
)
y = note(y - 4, "The main constraint is the size and shape of the saved boxes")
y = para(
    y,
    "Even perfect translation at the original width and height would leave 93.7% of Grounding DINO misses and 88.0% of OWLv2 misses below 0.50 intersection over union. No router choosing between the saved boxes can reach the required 299 passing pairs.",
    11.4,
)
y = note(y - 4, "The efficient option depends on the research question")
y = para(
    y,
    "For a pass/fail decision alone, checking OWLv2 first and stopping on a decisive miss reproduced every original decision with 609 of 3,180 evaluations. An agreement study needs complete records. No inference was timed and no new images were accessed.",
    11.4,
)
y = para(
    y,
    "Pages 2-4 cover paired evidence and geometry. Pages 5-7 examine target scale, cost and supply. Pages 8-9 give the audit record, literature and proposed experiments.",
    10.6,
)
end(y)

y = chart(1)
y = note(y, "Two contrasts for each detector")
y = para(
    y,
    "D is the share of photographs where the sum of assigned overlaps beats the reversed assignment, minus the share where it loses. G measures how much larger the assigned-minus-alternate advantage is for center containment than for strict hits. Units are percentage points (pp).",
)


def span(x):
    return f"[{x[0]:.1f}, {x[1]:.1f}]"


values = []
for label, k in [("DINO D", "dino_D"), ("OWL D", "owl_D"), ("DINO G", "dino_G"), ("OWL G", "owl_G")]:
    t = P[k]
    values.append((label, f"+{t[0]:.1f}", span(t[1:3]), span(t[3:5]), str(t[5]), span(t[6:8])))
y = table(
    y,
    ["Test", "Net pp", "95%", "98.75%", "Observed", "Missing bounds"],
    values,
    [76, 62, 111, 110, 78, 126],
)
y = note(y, "How missing predictions enter")
y = para(
    y,
    "Each missing photo contributes zero to D and each missing expression zero to G. Observed means omit missing units. The final column allows each unobserved contribution to take its full range, from -1 to +1 for D or -2 to +2 for G. These bounds describe missing data only.",
)
end(y)

y = chart(2)
y = note(y, "Two requests can point to different regions in the same photo")
y = para(
    y,
    "Both assigned IoUs exceed their respective alternatives on only 55.5% and 60.4% of photos. One strong match can compensate for a poor second match in D. With the same predictions, reversing assignments negated every signed endpoint. Duplicating either box or using a fixed image center gave zero signed advantage on complete pairs.",
)
y = table(
    y,
    ["Metric", "Grounding DINO", "OWLv2"],
    [
        ("Mean assigned / alternate IoU (%)", "34.5 / 3.3", "33.6 / 1.8"),
        ("Mean half-margin, all photos (pp)", "31.2", "31.7"),
        ("Center in assigned / alternate (%)", "49.7 / 4.6", "59.7 / 3.1"),
        ("Strict hits, assigned / alternate", "565 / 15", "530 / 12"),
        ("Equal overlaps, all 1,600 slots (%)", "5.2", "13.8"),
    ],
    [286, 145, 128],
)
y = para(
    y,
    "For OWLv2, 88.5% of photos were assigned wins, 4.0% reversals and 6.5% ties. The remaining slots lacked a complete pair. The DINO partition and rare disagreement breakdowns are withheld to prevent reconstruction. A swap changes the scoring labels, never the detector input.",
)
end(y)

y = chart(3)
y = note(y, "Could a position correction ever be enough?")
y = para(
    y,
    "The maximum possible intersection m is the smaller width times the smaller height. For predicted and reference areas A and B, the overlap ceiling is m / (A + B - m). This keeps the clipped size fixed. A translation ceiling below 0.50 rules out a position-only repair at this target.",
)
y = table(
    y,
    ["Prediction area / target area", "Grounding DINO", "OWLv2"],
    [
        ("Below half", "6.0%", "26.8%"),
        ("Half through double", "41.5%", "44.8%"),
        ("Above double", "52.4%", "28.4%"),
    ],
    [285, 146, 126],
)
y = note(y, "Which failure merits a new test?")
y = para(
    y,
    "Grounding DINO often returned a much larger rectangle. OWLv2 showed both undersizing and oversizing. A future study can test object-versus-region annotation scope independently. Translation bounds cannot establish the correct referent, isolate the reason for the mismatch or count any additional passes.",
)
end(y)

y = chart(4)
y = note(y, "Native area and wording give complementary context")
y = table(
    y,
    ["Target group", "DINO center / hit", "OWL center / hit"],
    [
        ("Below 9,216 square pixels", "40% / 25%", "55% / 30%"),
        ("At least 9,216 square pixels", "65% / 50%", "70% / 40%"),
        ("No deictic word flagged", "50% / 35%", "60% / 35%"),
        ("Deictic word flagged", "50% / 35%", "60% / 30%"),
    ],
    [267, 143, 150],
)
y = para(
    y,
    "The two groupings are separate. Native area refers to the annotated box before resizing. The original word flag marks terms such as this, here or they and does not automatically identify ambiguous requests. All rates are rounded to five percentage points.",
)
y = note(y, "Implication for a future verifier")
y = para(
    y,
    "Audit small and large regions separately in fresh data. A verifier that keeps only easy, large targets can make its precision look better while changing the research population. Sample rejected cases as well as accepted cases and retain the selection probabilities.",
)
end(y)

y = chart(5)
y = note(y, "Simulate stopping without changing the original study")
y = para(
    y,
    "First check identity exclusions. For each remaining block, check all four expressions in the original order for the first detector, then the second. A missing observation does not decide a block. The first definitive miss ends a pass/fail screen. An incomplete block with no decisive outcome stays unresolved.",
)
y = table(
    y,
    ["Plan", "Evaluations", "Avoided", "Work reduction"],
    [
        ("Complete queues", "3,180", "0", "0%"),
        ("Grounding DINO first", "629", "2,551", "80.22%"),
        ("OWLv2 first", "609", "2,571", "80.85%"),
    ],
    [200, 115, 97, 150],
)
y = note(y, "These counts cannot predict the runtime")
y = para(
    y,
    "The original 3,200 scheduled slots included 16 unavailable records and four overlength abstentions. The simulation counts box-producing work only. The two models can have different costs. A timed evaluation must also measure batches, loading, scheduling and verification. The original study remains fully populated.",
)
end(y)

y = chart(6)
y = note(y, "An upper bound without another model call")
y = para(
    y,
    "DINO supplies 565 strict hits and OWLv2 supplies 530. They share 344. An oracle choosing either saved box therefore has 751 distinct successful expressions. Granting 12 additional successes for every incomplete expression, even if already covered, gives at most floor(763 / 4) = 190 blocks.",
)
y = note(y, "The original pairing makes that ceiling much smaller")
y = para(
    y,
    "Choosing one model per block yields no more than 10 + 8 - 3 = 15 successes. Choosing per expression while preserving the original pairs gives a grouped range of 15 to 24. The grouped count protects small cells. Both scenarios use reference information. No original decision changes.",
)
y = note(y, "Stop condition for any future 299-of-400 screen")
y = para(
    y,
    "If another study uses the same fixed sample and threshold, the 102nd definitive failure makes 299 passes impossible. An early futility rule would have to be registered first. A truncated study cannot estimate full-cohort disagreement or inherit the fixed-sample supply analysis.",
)
end(y)

page(8)
text(36, 733, "Reproduction and safeguards", 23, True)
y = note(688, "What the audit accessed")
y = para(
    y,
    "PR #108 drew 400 training-only reciprocal donor pairs from 17,514 candidates. All 800 photographs are permanently excluded. We used locked rectangles and metadata only. Four repeated identities were quarantined in the original study. Grounding DINO returned 1,592 boxes and OWLv2 returned 1,588. Neither detector ran again.",
)
y = para(
    y,
    "After explicit authorization, 796 temporary JPEGs were checked against the roster and deleted. The directory was empty afterward. The sealed inputs, predictions, image fingerprints and exclusion register were checked for changes. No fingerprints, private digests, IDs, phrases or rectangles are included in the publication.",
)
y = note(y, "Geometry and uncertainty")
y = para(
    y,
    "Coordinates are continuous, clipped once at the image bounds, with left and top included and right and bottom excluded. The assigned box must have intersection over union (IoU) of at least 0.50 and exceed overlap with the other region. A zero-area box has no center hit. D ties include differences within 1e-12 of zero.",
)
y = para(
    y,
    "The two photographs and four expressions in each donor pair remain together across both detectors. A common NumPy PCG64 stream with seed 109 generated 50,000 resamples of 400 blocks. We used linear percentile endpoints, nominal 95% and Bonferroni 98.75% for four endpoints. These intervals assume independent blocks. The pilot motivated this audit, so fresh confirmation remains necessary.",
)
y = note(y, "Verification and scope")
y = para(
    y,
    "The analysis ran twice in a network-isolated CPU environment. A separate implementation used scalar rectangle arithmetic, integer block weights and prefix counts to check estimates, intervals, geometry and stopping decisions. The automated tests cover locked inputs, swapping, missingness, clipping, bootstrap and disclosure controls. Public checks can verify the aggregate arithmetic without seeing raw records.",
)
y = para(
    y,
    "No person rated an example. No new model inference, OpenAI API labeling, training, W&B session or XProf capture occurred. The default readers remain unchanged. These diagnostic results do not authorize Issue #80, Issue #76 or selector training.",
)
end(y)

page(9)
text(36, 733, "Which experiment is worth doing next?", 22, True)
y = note(690, "1    Separate controlled target choice from box fitting")
y = para(
    y,
    "Proposed PR #110. Construct 32 independent synthetic scenes with two disjoint, known masks and randomized attribute placements. Randomize request order independently of the picture. Require both requests to point into their own masks. Compare full phrases with noun-only and phrase-blind controls. Lock all rules before running.",
)
y = para(
    y,
    "A proposed engineering check is at least 24 of 32 correct pairs per detector, with no blind control clearing the same bar. An independent random assignment gets there with probability about 0.0035. Stop on failure or leakage. Passing would establish fixture competence only.",
)
y = note(y, "2    Check natural targets before relying on an automated verifier")
y = para(
    y,
    "Test a frozen pointer against verified masks on independent, cleared natural images. Include same-category distractors, size-matched controls, and an audit of both accepted and rejected cases. Record precision, coverage, rejected valid cases, failures, latency and cost at matched budgets. A box center derived from the same detector is not independent evidence.",
)
y = note(y, "3    Revisit supply and power only after validation")
y = para(
    y,
    "Require a new eligibility rule to earn its own validity and supply estimates. Preserve all exclusions. PR #108 still requires 12,000 independent reader blocks plus 128 disjoint menu blocks under its planning assumptions. Dense reader engineering can use synthetic fixtures in parallel. No reader or training run is authorized by these recommendations.",
)
y = note(y, "Evidence and methods")
for t, link in [
    ("Issue #73   /   Preregistered audit", root + "/issues/73#issuecomment-8242687054"),
    (
        "PR #108   /   Power and the original machine screen",
        root + "/pull/108#issuecomment-8242502908",
    ),
    (
        "PR #109   /   Locked input checks and aggregate release",
        root + "/blob/" + commit + "/tools/vg_localization_audit.py",
    ),
    (
        "PR #109   /   Geometry, bootstrap and stopping rules",
        root + "/blob/" + commit + "/tools/vg_localization.py",
    ),
    ("Visual Genome   /   Krishna et al.", "https://arxiv.org/abs/1602.07332"),
    (
        "ARPGrounding   /   Same-image compositional controls",
        "https://openaccess.thecvf.com/content/CVPR2024/html/Zeng_Investigating_Compositional_Challenges_in_Vision-Language_Models_for_Visual_Grounding_CVPR_2024_paper.html",
    ),
    ("TIDE   /   Error isolation", "https://arxiv.org/abs/2008.08115"),
    ("Winoground   /   Crossed assignments", "https://arxiv.org/abs/2204.03162"),
    ("Molmo and PixMo   /   Pointing evaluation", "https://arxiv.org/pdf/2409.17146#page=14"),
    ("PointArena   /   Language-guided points and masks", "https://arxiv.org/abs/2505.09990"),
    (
        "Visual Referring Expression Recognition   /   Shortcut controls",
        "https://aclanthology.org/N18-2123/",
    ),
]:
    text(36, y, t, 10, True, blue, url=link)
    y -= 17
end(y)
C.save()
reader = pypdf.PdfReader(base)
assert len(reader.pages) == 9 and all(p.extract_text().strip() for p in reader.pages)
doc = pypdfium2.PdfDocument(str(base))
sheet = Image.new("RGB", (3 * 418, 3 * 538), "#CFD9E0")
for i in range(9):
    image = doc[i].render(scale=1.65).to_pil()
    image.save(folder / f"page-{i + 1:02}.png", optimize=True)
    image.thumbnail((410, 528))
    sheet.paste(image, (418 * (i % 3) + 4, 538 * (i // 3) + 4))
sheet.save(folder.parent / "overview-109.png")
print(len(reader.pages), "pages", sum(len(t.get("/Annots", [])) for t in reader.pages), "links")
