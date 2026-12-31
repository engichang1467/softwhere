"""PR 117 prospective instance evidence. No case records, credentials or image dependencies."""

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


record = data("inventory")
S = record["models"]

images = sorted(folder.glob("0[1-8]-*.png"))
assert len(images) == 8
root = "https://github.com/engichang1467/softwhere"
commit = "f1b6228148b13e639439b7a79cceddb0801170e1"
base = folder / "instance-evidence.pdf"
C = canvas.Canvas(str(base), pagesize=(640, 825), pageCompression=1, invariant=1)
C.setTitle("SoftWhere | What the stored peaks cannot tell us")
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
        (120, "Registration", "/issues/73#issuecomment-8248633591"),
        (220, "Prior study", "/pull/116#issuecomment-8248393187"),
        (350, "PR #117", "/pull/117"),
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


power = data("power")
demo = data("synthetic")


def pct(v):
    return f"{100 * v:.2f}%"


def sensitivity(f, n, q, d):
    return next(
        v
        for v in power["sensitivity"]
        if v["family"] == f and v["n"] == n and v["rate"] == q and v["parameter"] == d
    )


def point(n):
    return next(t for t in power["joint"] if t["n"] == n)


page(1)
text(36, 742, "What the stored peaks cannot tell us", 22.5, True)
text(
    36,
    711,
    "PR #117    /    Archive audit and prospective design    /    31 December 2026",
    11.1,
    True,
    gray,
)
y = para(
    680,
    "We checked all 3,972 locked responses from the earlier 654-photo study. CLIPSeg saved one point per request. Its spatial fields are absent. Two synthetic fields can have the same highest point and the same values, yet support opposite assignments. A real-image test of the proposed rule will require new evidence.",
    11.6,
)
y = note(y - 4, "What is complete")
for tag, s in [
    (
        "AUDITED",
        "Receipt integrity, model and field inventory, exact cross-query box availability and archive limitations.",
    ),
    (
        "TESTED",
        "A deterministic two-region contrast with synthetic counterexamples, numerical controls and independent power calculations.",
    ),
    (
        "REGISTERED",
        "One prospective comparison with frozen proposals, independent calibration and a separate validation cohort.",
    ),
    (
        "ON HOLD",
        "Acquisition, new inference, data release, reader scoring and training. No trial has been run on the proposed validation population.",
    ),
]:
    text(36, y, tag, 10, True, rust if tag == "ON HOLD" else teal)
    for ln in simpleSplit(s, "Helvetica", 10.85, 442):
        text(153, y, ln, 10.85, width=449)
        y -= 16
    y -= 12
y = note(y - 1, "Planning target, conditional on the registered alternatives")
y = table(
    y,
    ["Calibration", "Validation", "Total eligible", "All-pass floor", "Image requests"],
    [["4,615", "10,500", "15,115", "80.89%", "90,786"]],
    [103, 101, 108, 109, 139],
)
y = para(
    y,
    "The smallest planned effect is a 0.5 percentage point (pp) reduction in approvals where both instruments hit the same wrong target. If the reduction is half that size, the design loses most of its assurance. These are scenario calculations. An eligible new source has not been established.",
    10.8,
)
y = para(
    y,
    "The most useful next decision is whether an independent, licensed cohort can support the design. No change to the earlier failed verifier certification follows.",
    10.65,
)
end(y)

y = chart(1)
y = note(y, "Archive boundary")
y = table(
    y,
    ["Instrument", "Records", "Distinct requests", "Repeats", "Retained output"],
    [
        ["Grounding DINO tiny", "1,324", "1,308", "16", "Box, index, score"],
        ["OWLv2 base ensemble", "1,324", "1,308", "16", "Box, index, score"],
        ["CLIPSeg", "1,324", "1,308", "16", "One x-y peak"],
    ],
    [141, 83, 120, 75, 141],
)
y = para(
    y,
    "The sealed PR #115 bundle contains 3,924 substantive model requests and 48 integrity repeats. All repeats agreed. We checked the three response directories, frozen manifests, model file list and the global lock. No per-request companion file preserved a spatial field. Other backups were outside the audit.",
    10.7,
)
y = para(
    y,
    "The archive can reproduce the earlier point-distance checks. The saved masks are evaluation references and must not supply the missing predictor evidence.",
    10.6,
)
end(y)

y = chart(2)
y = note(y, "When are two requests scored on exactly the same two rectangles?")
y = table(
    y,
    ["Detector", "Common index", "Any exact box", "Original pair", "Keep 1", "Keep 2"],
    [["DINO", "644-654", "0-9", "0-9", "0-9", "0-9"], ["OWLv2", "619", "619", "163", "482", "482"]],
    [81, 109, 105, 101, 82, 82],
)
y = para(
    y,
    "The original pair uses the two top choices. Each repaired order retains one and conditionally replaces the other from that request's saved alternate. A common index alone can refer to different coordinates. Exact coordinate equality is necessary for reconstructing a score table from saved rectangles, but cannot establish object identity or probability calibration.",
    10.65,
)
y = para(
    y,
    "The two OWLv2 repaired rows each cover 73.70% of the photos. Their overlap is not reported. Selecting only the observable subset would condition the study on the detector outputs. It cannot replace the four primary settings.",
    10.65,
)
end(y)

y = chart(3)
y = note(y, "An explicit counterexample")
y = para(
    y,
    "Two 352-square synthetic maps have a left and a right region, each 112 cells wide and 192 cells tall. The two query peaks remain at row 176 and columns 88 and 264 respectively. Their height is 2. Only the values spread across the two region interiors change. Each query has the same histogram in both versions.",
    10.9,
)
y = table(
    y,
    ["Synthetic version", "Stored peaks", "Spacing", "Minimum margin", "Decision"],
    [
        [t, "Identical", "Pass", f"{demo[k]['margin']:+.6f}", v]
        for k, t, v in [
            ("supports_assignment", "Assigned support", "Accept"),
            ("opposes_assignment", "Rival support", "Abstain"),
        ]
    ],
    [141, 104, 78, 136, 101],
)
y = para(
    y,
    "Any computation using only these archived maxima would see identical evidence. The proposed dense readout distinguishes the cases. This is a mathematical example of information loss, not an accuracy measurement on photographs.",
    10.5,
)
end(y)

y = chart(4)
y = note(y, "One preregistered rule")
y = para(
    y,
    "Rank all finite field values separately within each query using fractional midranks. For each of the two selected boxes, subtract the shared intersection. Compute each query's mean rank in each exclusive region using fractional pixel areas. For each query subtract the rival mean from its assigned mean. Take the smaller of the two differences.",
    10.8,
)
y = para(
    y,
    "Both contrasts must exceed 1e-12. Keep the previous within-instrument spacing tests. An exclusive support below 256 native area units or below 10% of its own box causes abstention. Preserve denominators, including abstentions. Malformed or nonfinite evidence halts the trial.",
    10.8,
)
y = para(
    y,
    "This reuses the same CLIPSeg signal as the peak. It is not independent corroboration. Ranking also removes absolute confidence, so two weak maps can still favor their assigned boxes.",
    10.7,
)
end(y)

y = chart(5)
y = note(y, "Exact marginal power and conditional lower bound")
y = table(
    y,
    ["Validation n", "Useful gain", "Shared error", "Both limits", "All-pass floor"],
    [
        [f"{n:,}", *[pct(point(n)[k]) for k in ("useful", "shared", "gate", "floor")]]
        for n in [654, 1000, 5000, 10000, 10500, 11000]
    ],
    [108, 107, 109, 106, 130],
)
y = para(
    y,
    "Each row uses a 2 pp useful gain at 10% discordance, a 0.5 pp shared-error reduction at 1.5% discordance, and 95% precision at 30% coverage. The floor is a worst-case guarantee from these marginal assumptions. A zero floor supplies no positive assurance. It is not a probability estimate.",
    10.55,
)
end(y)

y = chart(6)
y = note(y, "The largest uncertainty in the design")
y = table(
    y,
    ["Target change", "Discordance", "0.5 pp", "1 pp", "2 pp", "4 pp"],
    [
        [
            "Useful gain",
            "10%",
            *[pct(sensitivity("useful", 10500, 0.1, d)["power"]) for d in (0.005, 0.01, 0.02, 0.04)],
        ]
    ],
    [130, 100, 82, 82, 82, 84],
)
y = para(
    y,
    "A shared-error event means a pair was approved even though the detector and the original CLIPSeg peak hit the same wrong competing mask for at least one request. The event definition is identical under both rules. A higher shared-error reduction means fewer such approved mistakes.",
    10.65,
)
y = para(
    y,
    "The test depends on discordant outcomes: a shared error approved by only one rule. The gain in correct approvals can be large while this rarer reduction is too small to detect. At a 0.25 pp drop and 1.5% discordance, the 31.61% marginal power cannot support the proposed joint assurance.",
    10.65,
)
end(y)

y = chart(7)
y = note(y, "Protected precision and coverage")
y = table(
    y,
    ["Validation n", "Min. approved", "Min. correct at that count", "Minimum observed coverage"],
    [
        [f"{i:,}", f"{v:,}", f"{w:,}", pct(v / i)]
        for i, v, w in [(654, 158, 152), (1000, 233, 221), (4615, 992, 917), (10500, 2204, 2019)]
    ],
    [101, 100, 165, 194],
)
y = para(
    y,
    "For each setting, invert the exact upper binomial tail at a single-bound error of 0.00625. The coverage cutoff must hold first. The required number correct then depends on the actual number accepted. The table gives that requirement at the minimum approval count only.",
    10.55,
)
y = para(
    y,
    "When the two marginal assumptions cannot co-exist, the public grid leaves the combined floor blank. The standalone powers remain valid for those individual scenarios.",
    10.55,
)
end(y)

y = chart(8)
y = note(y, "Estimated workload, excluding retries")
y = table(
    y,
    ["Panel", "Eligible photos", "Model responses", "Integrity repeats", "Raw map size"],
    [
        [k, f"{count:,}", f"{6 * count + 48:,}", "48", f"{count * 2 * 352 * 352 * 4 / 2**30:.2f} GiB"]
        for k, count in [("Calibration", 4615), ("Validation", 10500)]
    ]
    + [["Total", "15,115", "90,786", "96", "13.95 GiB"]],
    [115, 108, 119, 118, 100],
)
y = para(
    y,
    "Each photograph needs two requests per frozen instrument. A pair of 352-square FP32 maps requires 991,232 bytes. The footprint above counts unique fields only and excludes images, masks, checksums, duplicates and execution overhead. There is no approved new compute allocation.",
    10.55,
)
y = para(
    y,
    "At the prior 654/5,740 yield, the implied screening volume is about 132,661 candidates. That earlier frame is exhausted. A separate feasibility audit must precede acquisition.",
    10.55,
)
end(y)

page(10)
text(36, 740, "Prospective test and controls", 21, True)
y = note(708, "Freeze two independent panels")
y = para(
    y,
    "Select two disjoint groups of eligible photos before running either method. Exclude the full earlier 3,314 and 5,740 candidate frames, related images and protected panels. Use a single representative per author and duplicate component. Mask-based eligibility is kept separate from scoring. Neither model nor the person or process freezing the predictions may consult validation outcomes.",
    10.8,
)
y = note(y, "Operational global comparator")
y = para(
    y,
    "For each detector and repair order, count how many calibration photos the candidate accepts. Among complete, spacing-eligible photos, sort the larger center-to-corresponding-peak distance, with an independently seeded hash resolving ties. Freeze a cutoff at the same count. If the candidate accepts none, stop. If it accepts every eligible pair, the comparator accepts all eligible pairs.",
    10.8,
)
y = para(
    y,
    "The comparator is frozen before validation. For eight calibration distributions the DKW inequality and a union bound give 16 exp(-2 n x 0.025 squared) at most 0.05 for n = 4,615. With iid draws from the same population, the two true coverage rates then differ by at most 5 pp with 95% confidence. Realized validation coverage can differ. This is separate from the power calculation.",
    10.8,
)
y = note(y, "Endpoint definitions")
y = para(
    y,
    "A useful approval requires both detector centers in their named instance masks. Compare accepted useful indicators and accepted shared-error indicators on the same photos. For each setting, require a positive useful gain and a positive shared-error reduction using exact one-sided McNemar tests at 0.05/8. Separately require one-sided precision and coverage lower bounds of at least 90% and 20% with error 0.05/8 each.",
    10.75,
)
y = para(
    y,
    "The four repaired settings are Grounding DINO and OWLv2, each retaining the first or second original box. Original tops, global 0.10-diagonal, half-box-diagonal, swapped and duplicate queries and the adaptive equal-volume comparison are secondary controls. No fitted rule can replace a failed primary candidate.",
    10.7,
)
y = para(
    y,
    "Use 50,000 common whole-photo resamples, seed 117. Recompute volume matching and fractional tie weights within each diagnostic draw. The adaptive diagnostic does not enter the exact paired tests. The primary comparisons remain paired to the separately calibrated global rule.",
    10.6,
)
end(y)

page(11)
text(36, 740, "Planning assumptions and numerical audit", 20, True)
y = note(708, "Twelve required events")
y = para(
    y,
    "For positive change d and discordance q, draw the nonzero count from Bin(n,q). Conditional on that count, the probability of a favorable direction is (1 + d/q)/2. Sum the exact tails above the preregistered critical count. For precision p and coverage c, integrate the conditional precision tail over Bin(n,c) acceptance counts satisfying the coverage limit. This preserves dependence between the two limits.",
    10.65,
)
y = para(
    y,
    "Let E, H and S denote marginal useful-gain power, shared-error reduction power and the probability of clearing both protected limits in one setting. Under common alternatives across settings the floor is max(0, 4 times (E + H + S) minus 11). This avoids assuming independence across detectors, orders or endpoints. The floor is conditional on the calibrated comparator, not a guarantee of calibration success.",
    10.65,
)
y = note(y, "Compatibility check")
y = para(
    y,
    "The new shared errors unique to the candidate are a subset of all its incorrect admissions. At 1.5% discordance and a 0.5 pp reduction, this subset has expected mass 0.5%. At 99% precision and 30% coverage, total error mass is only 0.3%. Those assumptions cannot coexist. We withheld 172 combined floors while preserving the individual gate probabilities. The reference target was unchanged.",
    10.7,
)
y = note(y, "Independent checks")
y = para(
    y,
    "A separate binomial-tail inversion reproduced all 2,021 sensitivity rows and 43 joint rows. The final two offline runs took 24 seconds each. They produced byte-identical inventories, synthetic results and power data. A separate implementation checked all 3,972 record bindings and common-box counts. No photograph or mask pixels were read.",
    10.65,
)
y = para(
    y,
    "An early fixture changed its score histogram when the maximum was inserted. Reserving both peak cells before changing the pattern fixed that. A second check detected FP32 normalization drift of about 1e-8. The final code converts ranks to FP64 before normalization and tests against analytic means. Independent checks also verified all pixel weights of two fractional boxes and abstention at a spacing-valid zero margin.",
    10.65,
)
end(y)

page(12)
text(36, 740, "Next decision and research basis", 21, True)
y = note(707, "Feasibility before acquisition")
y = para(
    y,
    "A new source must support the precommitted mask quality and color requirements, exclusion and rights audit, one unit per author and component, independent calibration and validation, and a practical compute budget. Verify checkpoint training overlap and document unknown web-pretraining exposure. Without sufficient supply the study remains a feasibility result.",
    10.85,
)
y = note(y - 1, "Why the candidate is limited")
y = para(
    y,
    "A comparison of two query fields on the same supports tests the spatial information discarded when saving only the maximum. It cannot supply independent evidence of object identity. A separately trained referring segmenter would be another hypothesis with its own training-overlap checks. Prompting a mask decoder with the tested detector box would condition it on that very proposal.",
    10.8,
)
y = para(
    y,
    "Exa Advanced Search and Agent Ultra helped identify primary sources and design trade-offs. The articles do not validate this particular margin, its thresholds or the assumed power alternatives.",
    10.7,
)
y = note(y, "Primary research and implementation")
for t, url in [
    (
        "CLIPSeg, CVPR 2022    /    Text-conditioned maps",
        "https://openaccess.thecvf.com/content/CVPR2022/papers/Luddecke_Image_Segmentation_Using_Text_and_Image_Prompts_CVPR_2022_paper.pdf",
    ),
    (
        "MAttNet, CVPR 2018    /    Within-image competing referents",
        "https://openaccess.thecvf.com/content_cvpr_2018/papers/Yu_MAttNet_Modular_Attention_CVPR_2018_paper.pdf",
    ),
    ("Learn then Test    /    Selective risk", "https://arxiv.org/abs/2110.01052"),
    ("LAVT    /    Separate referring-segmentation alternative", "https://github.com/yz93/LAVT-RIS"),
    (
        "CLIPSeg implementation and output contract",
        "https://huggingface.co/docs/transformers/model_doc/clipseg",
    ),
    (
        "Immutable prospective protocol",
        root
        + "/blob/8681d16ffdd70b6f86fd005e78541e36fd66ea2e/docs/research/pr117-instance-evidence.md",
    ),
    ("Receipt census", root + "/blob/" + commit + "/tools/instance_archive.py"),
    (
        "Dense support score, calibration and synthetic cases",
        root + "/blob/" + commit + "/tools/instance_support.py",
    ),
    ("Exact planning model", root + "/blob/" + commit + "/tools/instance_power.py"),
]:
    text(36, y, t, 10.55, True, blue, url=url)
    y -= 18
y = note(y - 3, "Reproduction")
y = para(
    y,
    "Check SHA256SUMS, then run verify_aggregates.py, tables.py, figures.py and document.py with the three public JSON files. Run verify_geometry.py with the tested repository on the Python path. The full evidence census requires the authorized archive. No private artifacts are included.",
    10.65,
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
sheet.save(folder.parent / "overview-117.png")
print(len(reader.pages), "pages", sum(len(t.get("/Annots", [])) for t in reader.pages), "links")
