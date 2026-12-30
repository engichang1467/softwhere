"""Render the public RefCLEF variance brief from the checked aggregates."""

from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from pathlib import Path
import json
import sys
from PIL import Image
import pypdf
import pypdfium2

folder = Path(__file__).resolve().parent
images = sorted(folder.glob("0[1-6]-*.png"))
assert len(images) == 6


def read(name):
    return json.loads((folder / (name + ".json")).read_bytes())


inv, plan, sup, cal, menu, d = map(read, "inventory planning supply calibration menu decision".split())
assert d["optimistic_shortfall"] == 868 and d["release"] == "hold"
assert len(plan["scenarios"]) == 120 and len(cal["cells"]) == 48
assert len(sup["scenarios"]) == 252
repo = "https://github.com/engichang1467/softwhere"
pr = "106"
commit = sys.argv[1]
assert len(commit) == 40 and all(c in "0123456789abcdef" for c in commit)
base = folder / "joint-power-audit.pdf"
C = canvas.Canvas(str(base), pagesize=(640, 825), pageCompression=1, invariant=1)
C.setTitle("SoftWhere | Joint power and independent photo supply")
C.setAuthor("SoftWhere research team")
ink = "#122F43"
teal = "#007B73"
blue = "#3565BD"
rust = "#AA4720"
gray = "#4A6275"
light = "#E5ECEF"


def txt(x, y, t, size=11, b=False, col=ink, limit=575, link=None):
    face = "Helvetica-Bold" if b else "Helvetica"
    w = C.stringWidth(t, face, size)
    assert w <= limit and x + w <= 621 and y > 17, (t, w, x, y)
    C.setFillColor(HexColor(col))
    C.setFont(face, size)
    C.drawString(x, y, t)
    if link:
        C.linkURL(link, (x, y - 2, x + w, y + size + 1), relative=0, thickness=0)


def para(y, t, sz=11, x=36, width=559):
    for line in simpleSplit(t, "Helvetica", sz, width):
        txt(x, y, line, sz, False, ink, width + 2)
        y -= sz * 1.46
    return y - 11


def page(i):
    C.setFillColor(HexColor(teal))
    C.rect(0, 817, 640, 8, stroke=0, fill=1)
    txt(36, 789, "SOFTWHERE    /    TEXTAWARE     +     STUDY DESIGN", 10, True, teal)
    txt(535, 789, f"0{i}   /   09", 10, True, gray)
    C.setStrokeColor(HexColor(light))
    C.line(36, 51, 604, 51)
    txt(36, 30, "Issue #73", 9, True, blue, link=repo + "/issues/73")
    txt(108, 30, "Protocol", 9, True, blue, link=repo + "/issues/73#issuecomment-8231495933")
    txt(181, 30, "Pilot", 9, True, blue, link=repo + "/pull/101#issuecomment-8231315649")
    txt(281, 30, "PR #" + pr, 9, True, blue, link=repo + "/pull/" + pr)
    txt(365, 30, "Code " + commit[:10], 9, True, blue, link=repo + "/commit/" + commit)
    txt(499, 30, "Design audit", 9, True, gray)


def note(y, t):
    txt(36, y, t, 13, True, teal)
    return y - 22


def subtable(y, headers, rows, widths):
    for j, row in enumerate([headers] + rows):
        x = 36
        if j % 2 == 0:
            C.setFillColor(HexColor("#EDF3F6"))
            C.rect(36, y - 8, sum(widths), 24, stroke=0, fill=1)
        for z, w in zip(row, widths, strict=True):
            txt(x + 6, y, str(z), 10, j == 0, teal if j == 0 else ink, w - 10)
            x += w
        y -= 24
    return y - 12


def finish(y):
    assert y > 57, y
    C.showPage()


def chart(i):
    page(i + 1)
    C.drawImage(str(images[i - 1]), 27, 437, width=586, height=338, preserveAspectRatio=True, anchor="c")
    C.setStrokeColor(HexColor(light))
    C.line(36, 432, 604, 432)
    return 407


page(1)
txt(36, 737, "Can SoftWhere test a one-point gain", 26, True)
txt(36, 703, "with the photographs on hand?", 26, True)
txt(36, 667, "RefCLEF and RefCOCO+    /    Offline design audit    /    PR #106", 13, False, gray)
for j, (heading, value) in enumerate(
    [("BLOCKS REQUIRED", "5,391"), ("MINIMUM NEW PHOTOS", "9,648"), ("PROTECTED PHOTOS", "8,780")]
):
    x = 36 + j * 192
    txt(x, 604, heading, 10, True, teal)
    txt(x, 564, value, 28, True)
C.setFillColor(HexColor("#FDF1E9"))
C.rect(36, 452, 566, 86, stroke=0, fill=1)
txt(51, 506, "KEEP THE DESIGN ON HOLD", 11, True, rust)
txt(51, 477, "Even perfect qualification leaves a gap of 868 photographs.", 16, True)
y = para(
    416,
    "Neither source can support this conservative design with the current inventory. Even if every protected photo qualified, every reserve were approved and geometric restrictions were removed within each role, the project would still lack 868 photos across the reader and menu stages.",
    11.6,
)
y = note(y - 6, "Which question the calculation answers")
y = para(
    y,
    "If a one percentage point gain is real in each of four comparisons, how many independent donor blocks would we need for at least an 80% joint power floor? We used the dispersion limits released in PR #101 and stressed dependence within each two-photo block. The result concerns study design. It cannot tell us whether the readers benefit from the patches.",
    11.3,
)
y = note(y - 6, "What to do now")
y = para(
    y,
    "Keep the reserved images sealed. Before enrolling anyone or scoring more photographs, independently justify the effect size, validate block-level inference under sparse outcomes and establish a credible supply of new, eligible images. The separate ten-check menu study also needs its own evidence.",
    11.3,
)
y = para(
    y - 8,
    "Pages 2-4 reconcile the data and power assumptions. Pages 5-7 cover recruitment, false positives and the menu pilot. Pages 8-9 document reproduction and decisions.",
    10.5,
)
finish(y)

y = chart(1)
y = note(y, "Why RefCOCO+ cannot supply a fresh panel")
y = para(
    y,
    "The pinned training inventory contains 42,278 targets and 120,191 expressions. Before exposure exclusions, 9,262 photos had disjoint boxes with different descriptions. The original split, engineering and duplicate records account for every photo. More expressions cannot restore photographic independence. Official validation and test material stays sealed.",
)
y = note(y - 4, "Why the fallback also falls short")
y = para(
    y,
    "Of 17,978 RefCLEF training images, 1,195 also appeared under other split tags. Collapsing 357 aliases leaves 16,426 groups. Exclude 55 potentially conflicting groups and 3,703 without a valid pair. This yields 12,668 technically screened representatives. The 3,888 original reservations include all 400 pilot photos and their duplicate-group exclusions.",
)
y = note(y - 4, "Which blocks remain")
y = para(
    y,
    "The reader panel retains 329 intact primary blocks and 205 unused reconstructed pairs. The separate menu panel has 26 intact primary blocks and 32 possible reconstructions. Neither count establishes semantic or human eligibility. RefCOCOs stays a stress test. RefCOCOg stays protected for transfer.",
)
finish(y)

y = chart(2)
y = note(y, "What must succeed together")
y = para(
    y,
    "For each frozen reader, compare original versus donor pixels at the same K72 recipient sites and prefix. Also compare four box-guided versus uniform additions to a 68-site core. The first unit averages four paired success differences per block. The second averages two per photo. Invalid boxes count as misses. All four one-sided 95% lower bounds must exceed zero.",
)
y = note(y - 4, "How the power bounds work")
y = para(
    y,
    "For B blocks, use B content units and 2B/(1 + rho) effective addition units. With a 1 pp alternative and SD limits of 20 and 24 pp, the normal marginal power is the standard normal CDF at sqrt(effective count)/SD minus 1.644854. The four-test floor is their sum minus three, clipped at zero. The smallest marginal is the upper bound. No independence across tests is assumed.",
)
y = note(y - 4, "Why there are two thresholds")
y = para(
    y,
    "At perfect within-pair dependence, even the most favorable joint bound needs 3,562 blocks. The conservative floor reaches 80% at 5,391. The latter is a sufficient size under this planning model. A 90% floor would need 6,558. The actual correlation and empirical study power remain unknown.",
)
finish(y)

y = chart(3)
y = note(y, "Sensitivity is not permission to change the question")
y = para(
    y,
    "The +1 pp improvement is a hypothetical true gain above a zero reader threshold. It is not an observed result. The menu comparisons against default and random have a different threshold. Increasing the assumed reader gain to +2 pp would reduce the block requirement to 1,348. That is meaningful only if independent evidence justifies designing for a larger effect.",
)
y = note(y - 4, "How much could the current design detect?")
y = subtable(
    y - 2,
    ["Reader blocks", "Source", "Independent photos", "Perfect dependence"],
    [
        ("534", "Primary candidates", "2.66 pp", "3.18 pp"),
        ("624", "Including reserves", "2.46 pp", "2.94 pp"),
        ("1,600", "Original target", "1.54 pp", "1.84 pp"),
    ],
    [111, 150, 148, 150],
)
y = para(
    y,
    "Each entry is the smallest common improvement giving an 80% normal planning floor, rounded to two decimals. The 20/24 pp limits transfer from reconstructed singletons only as assumptions. No reader effect or suppressed diagnostic has been reconstructed.",
    10.7,
)
finish(y)

y = chart(4)
y = note(y, "The smallest deficit is deliberately optimistic")
y = para(
    y,
    "Add the separately matched reserves only as a sensitivity. Ignoring geometry within roles, at most 626 reader and 69 menu blocks remain. The minimum fresh demand is twice the sum of 5,391 minus 626 and 128 minus 69. Enforcing matched geometry lowers capacity to 624 and 67, raising demand to 9,656 photos. Keeping to primary exact matches requires 9,854.",
)
y = note(y - 4, "Recruitment probability is a different question from power")
y = para(
    y,
    "With historical rates fixed, invert the binomial distribution separately for each role. A 95% supply probability for each gives a joint floor of 90%. We use the pre-pilot qualification yield, then subtract the retired pilot only from available stock. For reader and menu panels, the intact yields are 371/1,800 and 33/144. Optimistic photo yields are 1,654/3,600 and 139/288.",
)
y = note(y - 4, "What the estimates leave out")
y = para(
    y,
    "The optimistic photo model assumes independent qualification and perfect pairing of successes. Domain shift, duplicate losses, human eligibility or the need to reserve later training and confirmation data can increase demand. The historical rates are machine screen results. They do not measure independent human agreement.",
)
finish(y)

y = chart(5)
y = note(y, "Stress-testing the standard errors")
y = para(
    y,
    "We generated 20,000 synthetic cohorts per setting with seed 42. Values could be positive, negative or zero. We matched the specified means and dispersions, including skewed zero-mean cases. Copying the first photo difference with probability rho and otherwise sampling independently creates the desired within-block correlation.",
)
y = note(y - 4, "What fails under dependence")
y = para(
    y,
    "For identical paired photo changes with equal 100 pp jumps, the naive normal test rejected 12.395% of true nulls (95% Wilson interval 11.946-12.859%). The block-aware estimate was 5.100% (4.804-5.414%). Across all 32 null cases, seven block-aware pointwise intervals also lay above 5%. Skewed content changes reached 6.015% at 1,600 blocks.",
)
y = note(y - 4, "What that means for the registered analysis")
y = para(
    y,
    "These examples identify a risk in the normal approximation. They do not directly measure the error of the original photo percentile bootstrap. The intervals quantify Monte Carlo uncertainty within each setting. They are not simultaneous across the stress grid. Neither method is promoted here.",
)
finish(y)

y = chart(6)
y = note(y, "The shared-layout control is mandatory for both readers")
y = para(
    y,
    "Let each expression have a set of successful layouts. A photo contributes 50 pp over the shared oracle only if both sets are nonempty and disjoint. Three such photos among 256 pass the seed-42 check. At exactly three events, the pass probability over repeated bootstrap seeds is only 76.78%. Keep ties and the full denominator.",
)
y = note(y - 4, "Ten checks need ten sources of evidence")
y = para(
    y,
    "At a true shared advantage of +1 pp the one-reader pass probability is 85.66%. The dependence-agnostic floor for two readers is 71.32%. Against default and random the threshold is strictly above 1 pp. A true +1 pp therefore measures boundary error for those comparisons. Conditional on 50 or 100 pp improvements, seed 42 first passes at 11 or 7 events.",
)
y = note(y - 4, "Which evidence is missing")
y = para(
    y,
    "Equal failure allocation across ten checks would require 98% marginal power. The associated normal planning targets are 0.327 SD for 128 independent margin blocks and 0.231 SD for 256 independent targeted-addition photos, or 0.327 SD with perfectly linked pairs. Their actual menu-specific distributions are unknown. Joint menu power is unestimated.",
)
finish(y)

page(8)
txt(36, 736, "Reproduction and checks", 25, True)
y = note(692, "The input boundary")
y = para(
    y,
    "The registered source manifest fixes eight already-public JSON files to exact Git commits and SHA-256 values. The analysis refused changed bytes. We ran on the existing cloud host using isolated CPU processes. No project key, TPU kernels, decoder, private label, unallocated image or fresh annotation was needed. Nothing ran against an official evaluation split.",
)
y = note(y - 4, "A separate bootstrap check")
y = para(
    y,
    "For sparse symmetric 100 pp jump sizes, we computed the probability that an empirical bootstrap mean is nonpositive. With 20,000 resamples the linear fifth percentile lies between ranks 1,000 and 1,001. At exactly 1,000 nonpositive draws the signs alone need not resolve the result. The table rounds the bounds outward at 1,600 independent units.",
)
y = subtable(
    y - 2,
    ["Comparison", "Assumed gain", "Finite-draw bracket", "Infinite-draw estimate"],
    [
        ("Content", "Zero", "4.557-4.562%", "4.56%"),
        ("Content", "+1 pp", "62.329-62.348%", "62.41%"),
        ("Linked additions", "Zero", "4.633-4.638%", "4.60%"),
        ("Linked additions", "+1 pp", "48.987-49.007%", "48.91%"),
    ],
    [125, 108, 155, 171],
)
y = para(
    y,
    "These brackets concern interpolation alone. The 95% pointwise Wilson intervals for the two +1 pp infinite-draw simulations are 61.74-63.08% and 48.22-49.60%. They measure uncertainty across synthetic cohorts. None of these rates comes from a real photograph.",
    10.7,
)
y = note(y - 5, "Verification record")
y = para(
    y,
    "Two complete runs reproduced six JSON files byte for byte. A second implementation checked both sides of 240 integer boundaries in 120 planning scenarios, 252 supply combinations, three menu thresholds and the 48 calibration settings. The focused suite passed 144 tests. The aggregate command uses Python 3.12, NumPy 2.5.5 and SciPy 1.18.1.",
    10.9,
)
y = para(
    y,
    "Use the linked PR for the exact tested commit, independent checks, public input retrieval, fresh output directory command and final CI record. PR #101 contains the preceding reader execution. This study made no new accelerator measurements.",
    10.7,
)
finish(y)

page(9)
txt(36, 738, "Decisions before another image is used", 24, True)
y = note(696, "1     Protect the existing research split")
y = para(
    y,
    "Carry the pilot exclusion register into every future roster. Keep original links, matching rules and alternates separate. No new images have been allocated. Rewording a previously used picture or exchanging its donor does not create a fresh independent photograph.",
)
y = note(y - 4, "2     Choose the inference rule prospectively")
y = para(
    y,
    "Validate a method that respects reciprocal blocks and rare, asymmetric changes. Preserve the two readers and the four mandatory outcomes. Test null behavior under ties and realistic dependence before accepting an 80% power calculation. Any change to the current addition resampling unit requires a new registration.",
)
y = note(y - 4, "3     Decide whether an independent source can supply the study")
y = para(
    y,
    "Seek a genuinely independent source or document a narrower, exploratory claim. Verify rights, historical exposure, duplicate groups, language differences and human eligibility. Establish the additional supply needed after setting aside fitting, tuning, transfer and untouched confirmation cohorts. Do not switch sources after observing a model result.",
)
y = note(y - 4, "4     Keep the scientific sequence intact")
y = para(
    y,
    "Resolve the #74, #75 and #78 prerequisites, independent eligibility and reader design before Issue #80. Only successful reader validation permits the disjoint Issue #76 menu study. Both frozen readers must pass the shared-layout oracle as well as all other criteria before Issue #77 training can be considered. Keep Issue #79 confirmation separate.",
)
y = note(y - 3, "Evidence and implementation")
for title, path in [
    ("Issue #73   /   Source hierarchy and scientific gates", "/issues/73#issuecomment-8111330163"),
    ("Issue #73   /   RefCOCO+ historical exposure", "/issues/73#issuecomment-8111695046"),
    ("Issue #73   /   RefCLEF UNC training reservations", "/issues/73#issuecomment-8112777230"),
    ("PR #98   /   Original panel counts", "/pull/98#issuecomment-8227813622"),
    ("PR #99   /   Donor reconstruction", "/pull/99#issuecomment-8228770861"),
    ("Issue #76   /   Independent shared-layout requirement", "/issues/76#issuecomment-8151594528"),
    ("PR #106   /   Source manifest", "/blob/" + commit + "/docs/refclef-design-sources.json"),
    ("PR #106   /   Offline analysis code", "/blob/" + commit + "/tools/refclef_joint_design.py"),
]:
    txt(36, y, title, 10, True, blue, link=repo + path)
    y -= 18
finish(y)
C.save()
doc = pypdf.PdfReader(base)
assert len(doc.pages) == 9 and all(z.extract_text().strip() for z in doc.pages)
pdf = pypdfium2.PdfDocument(str(base))
sheet = Image.new("RGB", (3 * 418, 3 * 538), "#CFD9E0")
for i in range(9):
    im = pdf[i].render(scale=1.65).to_pil()
    im.save(folder / f"page-{i + 1:02}.png", optimize=True)
    im.thumbnail((410, 528))
    sheet.paste(im, (418 * (i % 3) + 4, 538 * (i // 3) + 4))
sheet.save(folder.parent / "overview-106.png")
print(len(doc.pages), "pages,", sum(len(z.get("/Annots", [])) for z in doc.pages), "links")
