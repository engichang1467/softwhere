"""Render the public paired inference brief from the checked aggregates."""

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


h, tests, v, b, s, c = map(read, "inference simulation validation bootstrap sources capacity".split())
assert len(tests) == 838 and len(v) == 324 and h["first_tested"] == 12000
assert not any(s["authorized"].values()) and not h["training"]
repo = "https://github.com/engichang1467/softwhere"
pr = "107"
commit = sys.argv[1]
assert len(commit) == 40 and all(c in "0123456789abcdef" for c in commit)
base = folder / "paired-inference-and-supply.pdf"
C = canvas.Canvas(str(base), pagesize=(640, 825), pageCompression=1, invariant=1)
C.setTitle("SoftWhere | Paired inference and independent photo supply")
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
    txt(36, 789, "SOFTWHERE    /    TEXTAWARE     +     PAIRED INFERENCE", 10, True, teal)
    txt(535, 789, f"0{i}   /   09", 10, True, gray)
    C.setStrokeColor(HexColor(light))
    C.line(36, 51, 604, 51)
    txt(36, 30, "Issue #73", 9, True, blue, link=repo + "/issues/73")
    txt(108, 30, "Protocol", 9, True, blue, link=repo + "/issues/73#issuecomment-8239427332")
    txt(181, 30, "PR #106", 9, True, blue, link=repo + "/pull/106#issuecomment-8232168573")
    txt(281, 30, "PR #" + pr, 9, True, blue, link=repo + "/pull/" + pr)
    txt(365, 30, "Code " + commit[:10], 9, True, blue, link=repo + "/commit/" + commit)
    txt(499, 30, "Source audit", 9, True, gray)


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
txt(36, 737, "Can paired evidence support", 27, True)
txt(36, 702, "a one-point grounding claim?", 27, True)
txt(36, 665, "SoftWhere TextAware    /    31 December 2026    /    PR #107", 13, False, gray)
for j, (name, value) in enumerate(
    [
        ("NULL CHECKS PASSED", "1,906 / 1,906"),
        ("FIRST PASSING SIZE", "12,000 blocks"),
        ("JOINT FLOOR", "81.44%"),
    ]
):
    x = 36 + j * 193
    txt(x, 605, name, 9.6, True, teal)
    txt(x, 570, value, 21, True)
C.setFillColor(HexColor("#EFF6F5"))
C.rect(36, 452, 568, 84, stroke=0, fill=1)
txt(50, 506, "DECISION    /    KEEP TRAINING PAUSED", 10.8, True, teal)
txt(50, 476, "Investigate Visual Genome eligibility before spending on readers.", 15, True)
y = para(
    414,
    "A conservative test kept false approvals below the registered limit across the synthetic stress grid. Its cost is sample size. The first tested design to clear the joint target requires 12,000 reciprocal pairs for two readers plus a separate 128 pairs for the menu assessment. That is 24,256 distinct photos before setting aside fitting, transfer and confirmation data.",
    11.4,
)
y = note(y - 6, "One candidate warrants further investigation")
y = para(
    y,
    "Visual Genome offers 17,514 possible blocks using region text, enough on paper even after a hypothetical 25% loss. But at least 69.25% must survive independent review. Historical RefCLEF screening rates would fall far short. Flickr30k supplies only 8,186 technical blocks. GQA and Visual Genome use the same underlying photo family.",
    11.3,
)
y = note(y - 6, "What this study establishes")
y = para(
    y,
    "These results concern inference and inventory. No accuracy outcome was measured. No new image pixels were downloaded. The published readers stayed frozen and all protected photographs remained sealed. We did not clear any new image for training, assessment or scientific confirmation.",
    11.3,
)
y = para(
    y - 7,
    "Pages 2-4 explain error control and power. Pages 5-7 audit source capacity. Pages 8-9 document reproducibility and the next decisions.",
    10.7,
)
finish(y)

y = chart(1)
y = note(y, "Why the test works")
y = para(
    y,
    "One reciprocal block has two photographs and two requests per photo. Average four signed paired success differences into X, between -1 and 1. For each fixed weight 1/8, 1/4, 1/2 and 7/8, multiply the factors 1 + weight times X across blocks. Reject a nonpositive mean only when the average of the four products exceeds 20.",
)
y = note(y - 5, "Conditions on the guarantee")
y = para(
    y,
    "Under a common nonpositive mean and independent blocks, or nonpositive means conditional on previous blocks, each nonnegative product has expectation at most one. Markov's inequality bounds the rejection probability by 5%. All four endpoints must reject. This intersection-union rule does not require independent endpoints. Arbitrary dependence between blocks is outside the guarantee.",
)
y = note(y - 5, "What the simulations checked")
y = para(
    y,
    "Seed 42 generated 730 settings with 20,000 trials each, including asymmetric changes, ties, negative effects and three strong improvements beside one true null. Of 1,906 comparisons, 634 concern all four decisions together and 1,272 concern true-null components. The worst joint upper limit was 0.526%. All Hoeffding checks passed, but that rule was insensitive on the validation grid.",
)
finish(y)

y = chart(2)
y = note(y, "A direct check of the resampling unit")
y = para(
    y,
    "Hold the number of independent blocks at 1,600. In this sparse stress case the two photo differences in each block are identical. Resampling both as separate observations counts redundant information twice. Whole-block resampling keeps that link intact. The simulated false-positive rate falls from 12.045% to 4.550% under the limiting bootstrap rule.",
)
y = note(y - 5, "Interpolation and simulation uncertainty")
y = para(
    y,
    "We calculated the conditional probability of a nonpositive bootstrap mean. With 20,000 draws, the linear fifth percentile uses ranks 1,000 and 1,001. Bounds on the ambiguous interpolation case are separate from the uncertainty across synthetic cohorts, shown by the whiskers. The two sources of uncertainty should not be combined as one confidence interval.",
)
y = note(y - 5, "Why a larger rejection rate can mislead")
y = para(
    y,
    "Under a true +1 pp addition gain, the limiting bootstrap passes 48.785% of whole-block trials and 67.970% of naive trials. The latter also rejects too frequently under the null. This synthetic example does not retrospectively quantify error in earlier TextAware studies. No photo outcomes were retrieved.",
)
finish(y)

y = chart(3)
y = note(y, "Which effects and correlations matter")
y = para(
    y,
    "The four endpoints are content and four additions for each of two frozen readers. A +1 percentage point gain over zero is the planning alternative. Use 20 pp block and 24 pp photo standard deviations from PR #101 as sensitivity inputs. Simulate compact and sparse symmetric changes and two skew directions. For additions, pair photos with correlation 0, 0.5 or 1.",
)
y = note(y - 5, "The conservative power calculation")
y = para(
    y,
    "The independent seed-43 grid has nine sizes, four distributions and three correlations. Use a one-sided Clopper-Pearson lower limit with error 0.05 divided by 432 for every marginal. Sum the four limits and subtract three, clipping at zero. Take the smallest result across the twelve scenarios at each size. This construction avoids multiplying the four test probabilities.",
)
y = note(y - 5, "Interpret the gap between tested sizes carefully")
y = para(
    y,
    "At 12,000 blocks the limiting scenario combines rare losses with perfectly paired changes. The independence simulation observed 84.36% joint passage in that case. The adjusted floor was 81.44%. At 8,000 it was 26.98%. A zero floor under the earlier 5,391-block design does not mean zero true power. No minimum between grid points was estimated.",
)
finish(y)

y = chart(4)
y = note(y, "Flickr30k Entities")
y = para(
    y,
    "The authors' training list contains 29,783 unique IDs with zero overlap against the held-out membership lists. We removed 21 training photos listed for unrelated captions. The remaining 29,762 XML filenames matched their training keys. Every positive phrase ID resolved. Of these photos, 25,605 had disjoint boxes and 16,682 retained two unique caption spans with valid sites.",
)
y = note(y - 5, "What counts as a possible pair")
y = para(
    y,
    "Use half-open geometry from inclusive annotation coordinates. Require a single valid physical box per selected chain, reject scene and unboxed chains and shared coordinates, and calculate normalized phrase ownership before filtering. Pair distinct photos within identical rounded 518-pixel letterboxes with at least 84 fully supported sites. Reconcile adjacency counts with odd class remainders.",
)
y = note(y - 5, "Limits on the text")
y = para(
    y,
    "A noun phrase may rely on its caption. A region description may name an interaction or a scene. An object label is only a geometry proxy. Our automated checks cannot determine whether a person could recover exactly one target using that expression alone. No source has passed independent eligibility.",
)
finish(y)

y = chart(5)
y = note(y, "One image family, two proxy screens")
y = para(
    y,
    "We read the explicit GQA training scene graph member and no evaluation graph member. The Visual Genome image metadata matched all 74,942 training keys and dimensions. We applied the COCO, missing identity, repeated identity and Flickr30k membership exclusions in the order shown. Identity counts are conditional on this order.",
)
y = note(y - 5, "How annotation isolation was checked")
y = para(
    y,
    "The Visual Genome region archive is unsplit. We scanned the container as bytes. A second parser tracked quoted strings and balanced object boundaries. Both had to agree on the exact byte span before decoding an allowlisted training parent. We checked each region's parent image key and rejected missing or duplicate joins. The two passes reproduced all reported totals.",
)
y = note(y - 5, "What identity keys cannot prove")
y = para(
    y,
    "The COCO field can be missing. An identifier can change between releases or refer to a near-duplicate. We did not check image pixels, source-wide JPEG hashes, perceptual matches or previous pretraining exposure. No GQA question was used as a referring expression. None of these counts certifies novelty.",
)
finish(y)

y = chart(6)
y = note(y, "Compare both planning rules")
y = subtable(
    y - 3,
    ["One source at a time", "Blocks", "vs 5,519", "vs 12,128", "After loss*"],
    [
        (
            name,
            f"{row['geometry_blocks']:,}",
            f"{row['geometry_blocks'] - 5519:+,}",
            f"{row['geometry_blocks'] - 12128:+,}",
            f"{row['retain75_blocks'] - 12128:+,}",
        )
        for name, row in zip(
            ["Flickr30k Entities", "VG region phrases", "GQA names"],
            [s["flickr_entities"], s["vg_phrases"], s["gqa_names"]],
            strict=True,
        )
    ],
    [158, 90, 91, 103, 117],
)
y = para(
    y,
    "* Surplus or deficit after losing 25% of whole blocks against the new 12,128 total. The older 5,519 total combines PR #106's normal planning size with 128 menu blocks. Matching a number alone cannot validate an inference procedure.",
    10.7,
)
y = note(y - 3, "The qualification rate is decisive")
y = para(
    y,
    "For Visual Genome, 69.25% of current blocks would have to survive. The prior 20.61% RefCLEF intact rate projects to about 3,610 blocks. Even applying 45.94% historical photo yield and pairing every success perfectly projects to only 8,122 blocks. These are conditional expectations before reserving the menu. Neither is a measured Visual Genome yield.",
    10.8,
)
finish(y)

page(8)
txt(36, 735, "What was executed and verified", 25, True)
y = note(689, "Two separate CPU workstreams")
y = para(
    y,
    "The full analysis ran on the cloud CPU with external networking disabled for computation. Downloads were limited to source documentation and publicly distributed metadata. Training annotations were selected by positive membership. The audit did not run an optimizer, decoder, paid labeling call, evaluation on an official held-out split or accelerator job.",
)
y = note(y - 3, "Numerical tests")
y = para(
    y,
    "We varied the dependence between block scores using independent, partially shared, shared and reader-reversed quantiles. These are synthetic dependence stress tests. Shared quantile ranks need not imply unit Pearson correlation or reconstruct the original prediction table. The implementation checks the four-way intersection, ternary moments and photo-pair covariance.",
)
y = para(
    y,
    "The main simulation used 838 settings times 20,000 cohorts, or 16.76 million synthetic trials. The separate bootstrap diagnostic used four additional settings. Candidate acceptance uses 1,906 one-sided upper limits with error 0.05/1,906. Lower limits use a separate allocation for each direction. Arithmetic close to the betting boundary falls back to exact integer comparison.",
)
y = note(y - 4, "Independent cross-checks")
y = para(
    y,
    "Repeated runs with different worker counts matched byte for byte. An independent verification script checked the binomial tails, intersection counts, power bounds, source arithmetic and nonrelease decisions. The focused regression run passed all 191 tests. The PR includes the final CI status and exact reproduction commands.",
)
y = note(y - 4, "Limits of the data audit")
y = para(
    y,
    "RefCOCO+ still has no fresh training photos under the original exclusions. ReferItGame shares the IAPR family with RefCLEF. The prior 329 intact blocks and 8,780 protected photos are unchanged. The 400 variance-pilot photos and their connected duplicates remain retired from fitting, transfer and confirmation. No sources were pooled.",
)
y = note(y - 4, "Reuse")
y = para(
    y,
    "Image rights and annotation licenses must be checked separately. The Flickr30k image provider restricts use to research and education under its terms. No image, phrase, case ID, split list or source archive is distributed in the public evidence.",
)
finish(y)

page(9)
txt(36, 735, "Decisions before the next experiment", 24, True)
y = note(690, "1     Audit the strongest candidate independently")
y = para(
    y,
    "Prioritize the Visual Genome region descriptions on the GQA training key set. Verify processing rights, prior exposure, JPEG and decoded-pixel identity, perceptual duplicates and connected groups. Reserve photographic groups separately for fitting, assessment, transfer and confirmation. Perform independent blinded review of phrase specificity and donor suitability.",
)
y = note(y - 4, "2     Measure survival before committing to a large study")
y = para(
    y,
    "The planning threshold is 12,128 surviving blocks under the tested plan before other research allocations. A new protocol should measure intact-pair survival with a prespecified lower confidence bound. If it cannot support the required cohort, report the shortfall. Do not rescue a primary result by pooling the proxy counts or changing the endpoint.",
)
y = note(y - 4, "3     Keep the statistical and scientific decisions distinct")
y = para(
    y,
    "A denser, independently seeded grid between 8,000 and 12,000 could refine the planning range. It would not substitute for an actual variance and dependence audit on a new source. Keep the original inference registration in force until an amendment is approved. Passing Issue #80 permits only the disjoint menu study. Both readers must then pass all five requirements each under Issue #76 before Issue #77 can be considered.",
)
y = note(y - 5, "Methods, archives and source notes")
for title, link in [
    ("Issue #73   /   Preregistered analysis", repo + "/issues/73#issuecomment-8239427332"),
    ("PR #107   /   Frozen cell counts", repo + "/pull/107#issuecomment-8239502344"),
    (
        "Implementation   /   Dependence-aware calibration",
        repo + "/blob/" + commit + "/tools/paired_calibration.py",
    ),
    (
        "Implementation   /   Source screening and file commitments",
        repo + "/blob/" + commit + "/tools/grounding_source_screen.py",
    ),
    ("Waudby-Smith and Ramdas   /   Bounded means by betting", "https://arxiv.org/abs/2010.09686"),
    (
        "Plummer et al.   /   Flickr30k Entities",
        "https://github.com/BryanPlummer/flickr30k_entities/tree/68b3d6f12d1d710f96233f6bd2b6de799d6f4e5b",
    ),
    ("Flickr30k   /   Image access terms", "https://shannon.cs.illinois.edu/DenotationGraph/data/"),
    (
        "Hudson and Manning   /   GQA split and scene graphs",
        "https://cs.stanford.edu/people/dorarad/gqa/download.html",
    ),
    ("Krishna et al.   /   Visual Genome releases", "https://visualgenome.org/api/v0/api_home"),
    ("Visual Genome   /   Image and region fields", "https://visualgenome.org/api/v0/api_readme"),
]:
    txt(36, y, title, 10, True, blue, link=link)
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
sheet.save(folder.parent / "overview-107.png")
print(len(doc.pages), "pages,", sum(len(z.get("/Annots", [])) for z in doc.pages), "links")
