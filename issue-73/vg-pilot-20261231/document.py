"""Nine-page public review. Only PR #108 aggregate files are inputs."""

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


h, q, r = map(data, ("power", "qualification", "residual"))
p = q["supply"]
m = q["models"]
a = q["agreement"]
assert p["confirmed"] + p["unresolved"] + p["failed"] == 400
assert h["first_passing"] == 12000 and h["statistical_screen"]
assert q["scientific_release"] is False and not q["training"]
images = sorted(folder.glob("0[1-6]-*.png"))
assert len(images) == 6
root = "https://github.com/engichang1467/softwhere"
commit = "d3dee04c9f6839a185d26ac628d54a00e7f52863"
base = folder / "vg-pilot-and-power.pdf"
C = canvas.Canvas(str(base), pagesize=(640, 825), pageCompression=1, invariant=1)
C.setTitle("SoftWhere | Paired power and automated Visual Genome qualification")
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
        (120, "Registration", "/issues/73#issuecomment-8241735879"),
        (220, "Automation rules", "/issues/73#issuecomment-8241810929"),
        (350, "PR #108", "/pull/108"),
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
text(36, 734, "Can Visual Genome support", 27, True)
text(36, 700, "the planned reader study?", 27, True)
text(
    36,
    663,
    "PR #108    /    31 December 2026    /    Automated qualification and power",
    12.4,
    False,
    gray,
)
for i, (tag, value) in enumerate(
    [
        ("POWER FLOOR", "83.02%"),
        ("BLOCKS PASSING", f"{p['confirmed']} / 400"),
        ("MINIMUM PASSES", "299 / 400"),
    ]
):
    x = 36 + 192 * i
    text(x, 605, tag, 10, True, teal)
    text(x, 566, value, 26, True)
C.setFillColor(HexColor("#FDF1E9"))
C.rect(36, 450, 566, 86, stroke=0, fill=1)
text(51, 506, "DECISION    /    KEEP TRAINING PAUSED", 11, True, rust)
text(51, 475, "The power target was met. Too few blocks passed the screen.", 15.1, True)
y = para(
    415,
    "The first tested size with at least 80% adjusted joint power was 12,000 independent donor blocks. At 11,500, the unadjusted floor passed but the uncertainty-adjusted floor fell to 79.56%. No intermediate size was tested. An additional, disjoint 128 blocks are needed for the menu study.",
    11.4,
)
y = note(y - 6, "What the qualification pilot found")
y = para(
    y,
    f"The fixed two-detector rule accepted {p['confirmed']} blocks, rejected {p['failed']} and left {p['unresolved']} unresolved. The one-sided 95% lower bound on usable residual blocks under this machine rule is {p['conservative_lower']:,}. Counting every unresolved block as a success changes that lower bound to {p['optimistic_lower']:,}. The current reader and menu plan would need 12,128 before other reserves.",
    11.4,
)
y = note(y - 6, "Scope of the decision")
y = para(
    y,
    "All 400 sampled pairs are retired. The pilot used no human ratings or paid inference. It measured whether two fixed models localized all four assigned regions in each pair. It cannot establish human agreement or reader effectiveness. No scientific cohort was released.",
    11.4,
)
y = para(
    y - 4,
    "Pages 2-3 cover statistical validation. Pages 4-7 describe the draw, model outcomes and capacity bounds. Pages 8-9 explain limitations, reproduction and next decisions.",
    10.5,
)
end(y)

y = chart(1)
y = note(y, "Why the crossing stayed at 12,000")
y = para(
    y,
    "The simulated target is a gain of one percentage point (pp) over zero for each of four contrasts. B42 and B43 must each benefit from correct patch content and four targeted additions. Content and addition SD assumptions remain 20 and 24 pp. Each reciprocal block keeps both photographs and their two expressions together.",
)
y = note(y - 4, "Separating the point estimate from simulation uncertainty")
y = para(
    y,
    "At 11,500 the point floor was 80.228%. The adjusted lower floor was 79.562% and the separately adjusted upper sensitivity was 80.877%. The lower bound misses the target by 0.438 pp. This leaves the crossing uncertain at that size. At 12,000 the point floor was 83.624% and the lower floor was 83.019%.",
)
y = note(y - 4, "Comparison with PR #107")
y = para(
    y,
    "The previous lower floor at 12,000 was 81.44%. This run uses a fresh seed and ten times as many validation trials per scenario. Different draws and the smaller simulation penalty can change the floor. No model improved as a consequence of this refinement. The actual reader effect is still unknown.",
)
end(y)

y = chart(2)
y = note(y, "Preserving dependence")
y = para(
    y,
    "Each signed block difference X lies between -1 and 1. For each fixed weight 1/8, 1/4, 1/2 and 7/8, multiply 1 + weight times X across blocks and average the four products. Require the terminal mixture to strictly exceed 20. Near the threshold, verify the calculation using the exact integer lattice. This method needs independent blocks with a common null mean or nonpositive conditional means.",
)
y = note(y - 4, "Which assumptions were challenged")
y = para(
    y,
    "Nine sizes each use 365 distinct calibration settings. They include ties, both skew directions, negative changes, one zero among three strong effects, and independent, shared, partially shared and reversed quantile shocks. The 3,285 settings account for 65.7 million synthetic cohorts, with 20,000 per setting.",
)
y = note(y - 4, "How to interpret the intervals")
y = para(
    y,
    "The error check uses one-sided Clopper-Pearson limits at 0.05 divided by 8,577. Upper and lower directions are protected separately. Independent seed 45 supplies another 21.6 million cohorts. For each validation scenario sum four adjusted marginal lower limits, subtract three and clip at zero. Then take the worst of twelve scenarios per size.",
)
end(y)
y = chart(3)
y = note(y, "How we sampled")
y = para(
    y,
    "We reproduced the train-only PR #107 frame. It contains 35,354 technical photos grouped by rounded letterbox geometry. Matching consecutive candidates with the same fully supported patch positions yields 17,514 blocks and 326 unmatched photos. We ranked the canonical unordered pairs with the committed private key and retained the first 400.",
)
y = note(y - 4, "How we fixed the reference targets")
y = para(
    y,
    "Within each photo, identify unique coordinates and distinct normalized descriptions. Enumerate disjoint pairs and select one using a separate keyed ordering. Independently decide expression order. Keep the assigned verbatim spans, with no replacements. Repeating the draw reproduced the private assignment exactly.",
)
y = note(y - 4, "Which checks were possible")
y = para(
    y,
    f"The 1,600 expressions included {q['description']['small']:,} reference boxes below 9,216 native square pixels. Four repeated source identities were quarantined before downloading pixels. The other 796 photos matched native size and orientation. The comparison archive contained 3,888 earlier RefCLEF photos. Source-wide pixel independence, broader pretraining exposure and individual rights remain unresolved.",
)
end(y)

y = chart(4)
y = note(y, "How the automated review stayed blind")
y = para(
    y,
    "Describe retained the original region wording and checked ownership and input length. Locate used two separate frozen detectors. Each saw only its expression and an unmarked photograph. The alternative expression, target coordinates, donor, other predictions and previous evaluation were withheld. We sealed all 3,200 scheduled records, including missing inputs, before Verify.",
)
y = note(y - 4, "Complete accounting of expression slots")
y = table(
    y,
    ["Detector", "Located", "Too long", "No image", "Hit", "Other target"],
    [
        (
            name,
            *[m[k][mkey] for mkey in ["located", "abstain", "unavailable", "correct", "wrong_target"]],
        )
        for k, name in [("dino", "Grounding DINO"), ("owl", "OWLv2")]
    ],
    [139, 77, 78, 87, 67, 111],
)
y = para(
    y,
    "The top box was chosen without confidence tuning. An assigned hit must overlap its own target by at least 0.50 IoU and beat the other box. The other-target check reverses the comparison. Models can miss both. Token-limit abstentions and unavailable inputs remain in the full denominator.",
    10.8,
)
end(y)

y = chart(5)
y = note(y, "From expression scores to a single pair decision")
y = para(
    y,
    f"Both hit on {a['both_hit']:,} of 1,600 expressions. On {a['both_located']:,} with both predictions, hit or miss agreed about {a['agreement_pct_nearest_5']}% of the time (nearest 5 points to protect rare combinations). Shared misses count as agreement. DINO favored the assigned box on 1,219 expressions and OWLv2 on 1,233, often below the required overlap.",
)
y = note(y - 4, "Why the strict rule can reject useful data")
y = para(
    y,
    "Each block has four target expressions. All eight model-target decisions must succeed, with valid identities and geometry. One definite miss rejects the block. Where there is no decisive failure but a necessary record is absent, the block remains unresolved. Identity quarantines are structural failures. A correct annotation can still be rejected because the detector returned a tighter object box or a different level of granularity.",
)
y = note(y - 4, "Scope of inference")
y = para(
    y,
    "The measured outcome is survival under a particular automated predicate. It is not the proportion of semantically valid annotations. The rule can favor familiar objects, exclude relational descriptions and compound two detectors' errors. The detectors have related training provenance. No study reader or language backbone was evaluated here.",
)
end(y)

y = chart(6)
y = note(y, "Finite-population inference")
y = para(
    y,
    "For x passing blocks, invert the hypergeometric upper tail over the fixed 17,514-block population and 400 sampled blocks. Find the smallest total K whose probability of at least x sampled successes exceeds 0.05. The residual lower bound is K minus x. The pilot removes every sampled pair, while only its successes count toward the estimated qualifying total.",
)
y = table(
    y - 1,
    ["Other block deductions", "Required residual", "Minimum pilot passes"],
    [
        (f"{v['deductions']:,}", f"{v['required']:,}", f"{v['minimum']} / 400")
        for v in r["table"]
        if v["blocks"] == 12000
    ],
    [206, 171, 182],
)
y = para(
    y,
    f"The optimistic assignment yields a separate one-sided upper limit of {p['optimistic_upper']:,} residual blocks. It does not form a two-sided 95% interval with the lower limit. Additional reserves are illustrative. They cannot release any data. Sample-dependent duplicate discovery or alternative matching rules would require reassessment.",
    10.6,
)
end(y)

page(8)
text(36, 735, "Verification, limitations and data handling", 23, True)
y = note(690, "Model and data provenance")
y = para(
    y,
    "We used the original Visual Genome region descriptions with the GQA training key filter from PR #107. The two public model revisions were pinned before selection. We ran Grounding DINO Tiny and OWLv2 Base Patch16 Ensemble as independent offline processes using FP32 CPU computation with model updates disabled. Neither model saw the reference box before the global lock.",
)
y = para(
    y,
    "Grounding DINO Tiny lists GoldG, which includes Visual Genome. OWLv2 research describes Visual Genome-derived vocabulary, a related pseudo-labeling lineage and image filtering for WebLI. These facts raise a shared-exposure risk. The exact intersection of this pilot with either detector's training data is unknown. Blind scoring prevents direct reference revelation but cannot erase pretraining exposure.",
)
y = note(y - 4, "Duplicate coverage")
y = para(
    y,
    "We checked JPEG equality, decoded RGB identity and connected components from two perceptual tests. The difference-hash criterion used Hamming distance at most 3 and grayscale mean absolute error at most 3. The perceptual-hash criterion used distance at most 6 and RGB thumbnail error at most 16. We observed no links within the retrieved pilot or against the available RefCLEF archive. The check excludes no unexamined history.",
)
y = note(y - 4, "Data handling and reproduction")
y = para(
    y,
    "All 800 source identities were retired and their exclusion ledger verified. Raw images, case-level labels, detector answers and the private draw key are excluded from publication. Image fingerprints stayed on the private host. The public study data contain only aggregates, model provenance, sensitivity curves and code. No human or paid model calls were used.",
)
y = para(
    y,
    "Independent reruns of the power calculations produced identical outputs with different worker counts. The public verifier reconstructs binomial tail decisions, the entire residual bound curve and every threshold check. The PR records the tested version, corrections, and final regression status. Reproducing the exact blind draw requires the original custodian-held key.",
    10.7,
)
end(y)

page(9)
text(36, 732, "What should change before a larger study?", 22, True)
y = note(689, "1     Keep the method and supply decisions separate")
y = para(
    y,
    "The fixed betting procedure cleared the tested statistical conditions. That does not release a scientific panel. A 12,000-block reader design would still require two qualified frozen readers, a disjoint menu cohort and independent confirmation. The original pilot and the newly retired Visual Genome sample must stay excluded.",
)
y = note(y - 5, "2     Diagnose the automated rule outside this sample")
y = para(
    y,
    "Measure how box granularity, text length and competing referents affect automated qualification on a separate authorized diagnostic. Include synthetic controls with known targets and known ambiguity. Test one change at a time. Do not adjust this pilot's threshold after inspecting outcomes, substitute a different detector on failures or redefine the endpoint to improve the count.",
)
y = note(y - 5, "3     Require evidence before any switch")
y = para(
    y,
    "Register a separate, independently validated eligibility measure and estimate whole-block retention before committing new data. Recheck rights, prior exposure, duplicate components and future held-out reserves. Keep Issues #80 and #76 blocked. No selector fit, model switch, historical replay, new paid labeling campaign or training expansion follows from this report.",
)
y = note(y - 5, "Evidence and further reading")
for title, url in [
    ("Issue #73   /   Preregistration", root + "/issues/73#issuecomment-8241735879"),
    ("PR #108   /   Pre-draw machine-only amendment", root + "/pull/108#issuecomment-8241808674"),
    ("PR #107   /   Earlier calibration and source frame", root + "/pull/107#issuecomment-8239958678"),
    ("PR #108   /   Refined grid", root + "/blob/" + commit + "/tools/refine_joint_power.py"),
    (
        "PR #108   /   Qualification and finite-population bounds",
        root + "/blob/" + commit + "/tools/vg_machine_pilot.py",
    ),
    (
        "Visual Genome   /   Krishna et al.   /   Region pairing and measurement derived for this study",
        "https://doi.org/10.1007/s11263-016-0981-7",
    ),
    (
        "Visual Genome   /   Dataset card and attribution",
        "https://huggingface.co/datasets/ranjaykrishna/visual_genome",
    ),
    (
        "Grounding DINO Tiny   /   Training sources",
        "https://github.com/IDEA-Research/GroundingDINO#model-zoo",
    ),
    (
        "Grounding DINO   /   GoldG annotation sources, Appendix B",
        "https://arxiv.org/pdf/2303.05499#page=20",
    ),
    ("OWLv2   /   Data, vocabulary and pseudo-label teachers", "https://arxiv.org/pdf/2306.09683"),
    ("Waudby-Smith and Ramdas   /   Estimating means by betting", "https://arxiv.org/abs/2010.09686"),
]:
    text(36, y, title, 10, True, blue, url=url)
    y -= 18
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
sheet.save(folder.parent / "overview-108.png")
print(len(reader.pages), "pages", sum(len(t.get("/Annots", [])) for t in reader.pages), "links")
