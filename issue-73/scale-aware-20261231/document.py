"""PR 115 independent verification. No case records, credentials or image dependencies."""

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
commit = "b99a4ed8f99e76345d806c14d23cdcfff541ffb3"
base = folder / "scale-aware-validation.pdf"
C = canvas.Canvas(str(base), pagesize=(640, 825), pageCompression=1, invariant=1)
C.setTitle("SoftWhere | Scale-aware verification on fresh photos")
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
        (120, "Registration", "/issues/73#issuecomment-8247203794"),
        (220, "Prior study", "/pull/114#issuecomment-8246838436"),
        (350, "PR #115", "/pull/115"),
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


VERDICT = "The scale-aware rule increased correct approvals by 7.80 to 9.02 percentage points. It passed all four paired benefit tests and all four coverage bounds. Accepted precision declined in every setting. None cleared the required 90% precision lower limit. Keep the rule experimental."
MECHANISM = "The scaled rule reduced the count of rejected pairs with all four points on target from 48-58 to 3-5 per setting. It also added 22-28 incorrect approvals and revoked at most one. Better coverage did not give a reliable screen."
TIMING = "Screening took 263 seconds. Inference and final locking took 803 seconds including startup. DINO finished at 592 seconds, OWLv2 at 796 and CLIPSeg at 286. All workers completed in one launch. Each scoring pass took 12 seconds. No image or private record was sent to a paid inference service."
INTERPRETATION = "Most radius changes were loosenings. The rule admitted 51 to 60 additional correct pairs and lost at most one, but only 66.7% to 73.2% of the newly approved pairs were correct. High-quality agreement on the old approvals could not compensate for these errors. This is a trade-off in filtering a fixed set of predictions. It does not change the detector's underlying localization accuracy."
RECOMMENDATION = "Preregister an offline diagnosis of the new false approvals using the locked outputs. Separate competing-instance errors from points outside both targets. Measure whether the wrong cases cluster near the other center or outside the predicted rectangle. Keep these 654 photos retired. Choose any new rule before testing it on independent data. Do not use these results to release training."

n = record["n"]
power = data("power")
names = ["DINO", "OWLv2"]
models = ["dino", "owl"]
orders = ["original", "first", "second"]
allrows = [(names[i], j, S[k][o]) for i, k in enumerate(models) for j, o in enumerate(orders)]
rows = [z for z in allrows if z[1]]


def pct(v):
    return "n/a" if v is None else f"{v * 100:.2f}%"


def sign(v):
    return f"{v:+.2f}"


def test(p):
    return "Pass" if p else "Hold"


def ci(t):
    return " to ".join(sign(v) for v in t)


def pv(t):
    return f"{t:.4g}"


def show(row):
    return row["effects"]["useful"]


def num(m, k):
    return f"{m[k]['tp']} / {m[k]['fp']}"


def join(v):
    return " / ".join(str(x) for x in v)


def eff(row, k):
    t = row["effects"][k]
    return sign(t["pp"]) + "  [" + ci(t["nominal"]) + "]"


page(1)
text(36, 742, "Does adapting the radius improve verification?", 22, True)
text(
    36,
    711,
    "PR #115    /    Preregistered comparison    /    Open Images train    /    31 December 2026",
    10.5,
    True,
    gray,
)
y = para(
    680,
    "When two object descriptions refer to different instances, a verifier must decide whether a detector and an independent pointer agree on both. We compared one global tolerance with half of each predicted box's diagonal, holding all image inputs, box selections and pointer peaks fixed.",
    11.4,
)
y = note(y - 3, "Four primary settings on 654 previously unused photographs")
y = table(
    y,
    ["Detector", "Kept", "Fixed yield", "Scaled yield", "Change pp", "Benefit", "Safety"],
    [
        [
            m,
            i,
            pct(t["fixed"]["useful"]),
            pct(t["scale"]["useful"]),
            sign(show(t)["pp"]),
            test(t["change"]["positive"]),
            test(t["scale"]["passes"]),
        ]
        for m, i, t in rows
    ],
    [81, 54, 92, 93, 88, 77, 76],
)
y = para(
    y,
    "Yield is the fraction of all photos that the screen accepts and both detector centers localize correctly. pp means percentage points. A setting requires a positive paired gain plus protected precision and coverage. The four settings share all photographs.",
    10.8,
)
y = note(y - 2, "Decision")
y = para(y, VERDICT, 11.4)
y = note(y - 3, "What limits this result")
y = para(
    y,
    "The registered target was 1,000. Only 654 of 5,740 fresh candidates met the criteria, so this is a limited validation. We checked both rules on every enrolled photograph without extending the cohort. At the registered 4 pp design alternative, power per benefit test was 82.8%. The joint power calculation provides no positive guarantee at this enrollment.",
    10.9,
)
y = para(
    y,
    "This is a measurement study of frozen object detectors and a segmentation peak. It does not measure the value of TextAware selection to a reader. No training, scientific release or default change follows.",
    10.8,
)
end(y)

y = chart(1)
y = note(y, "Correct / incorrect approvals by rule")
y = table(
    y,
    ["Detector", "Keep", "Correct pairs", "Fixed TP / FP", "Scaled TP / FP", "Change pp"],
    [
        [m, i or "Top", c["valid"], num(c, "fixed"), num(c, "scale"), sign(show(c)["pp"])]
        for m, i, c in allrows
    ],
    [79, 67, 101, 110, 111, 91],
)
y = para(
    y,
    "Top means the original predictions, reported descriptively. For rows 1 and 2 the repair keeps one original box and replaces the other only on a qualifying overlap. TP counts accepted detector-correct pairs, FP accepted errors. Every row uses the same 654-photo denominator. Rejection leaves detector truth unchanged.",
    10.5,
)
end(y)

y = chart(2)
y = note(y, "The registered benefit tests")
y = table(
    y,
    ["Detector", "Keep", "Gain pp", "95% interval", "Adjusted interval", "One-sided p"],
    [
        [
            m,
            i,
            sign(show(c)["pp"]),
            ci(show(c)["nominal"]),
            ci(show(c)["adjusted"]),
            pv(c["change"]["p"]),
        ]
        for m, i, c in rows
    ],
    [79, 45, 68, 135, 135, 99],
)
y = para(
    y,
    "Conditional on the number of photographs that switch useful admission status, the exact one-sided McNemar test compares gains with losses under equal probabilities. No switches gives p = 1. A positive gain and p at most 0.0125 are required separately in each of the four repaired settings.",
    10.6,
)
y = para(
    y,
    "Intervals use 50,000 common whole-photo resamples with PCG64 seed 115. Nominal tails are 0.025 and adjusted tails 0.00625. Both policies and all detector orders stay together. These descriptive intervals do not replace the exact tests.",
    10.55,
)
end(y)

y = chart(3)
y = note(y, "Reconcile net changes with the two directions of movement")
y = table(
    y,
    ["Detector", "Keep", "TP added", "TP lost", "FP added", "FP removed", "Net TP", "Net FP"],
    [
        [
            m,
            i or "Top",
            d["correct_added"],
            d["correct_lost"],
            d["errors_added"],
            d["errors_removed"],
            c["scale"]["tp"] - c["fixed"]["tp"],
            c["scale"]["fp"] - c["fixed"]["fp"],
        ]
        for m, i, c in allrows
        for d in [c["change"]]
    ],
    [74, 60, 72, 65, 71, 88, 64, 65],
)
y = para(
    y,
    "Each new correct approval was a false rejection under the fixed screen. Each withdrawn correct approval is a new false rejection. An additional false approval admits a previously rejected error. A withdrawn false approval removes a previous mistake. The metrics evaluate the same proposals on the same photographs.",
    10.45,
)
end(y)

y = chart(4)
y = note(y, "Can the candidate meet the original certification requirements?")
y = table(
    y,
    ["Detector", "Keep", "Precision", "Lower limit", "Coverage", "Lower limit", "Status"],
    [
        [
            m,
            i,
            pct(t["precision"]),
            pct(t["precision_lb"]),
            pct(t["coverage"]),
            pct(t["coverage_lb"]),
            test(t["passes"]),
        ]
        for m, i, c in rows
        for t in [c["scale"]]
    ],
    [76, 52, 87, 95, 84, 95, 72],
)
y = para(
    y,
    "Precision is TP divided by all accepted pairs. Coverage is all approvals divided by 654. Each candidate setting needs exact one-sided binomial lower limits of at least 90% and 20% respectively. Each of the eight bounds has error 0.05/8. Zero approvals fails. The fixed rule supplies a descriptive reference only.",
    10.6,
)
y = para(
    y,
    "The useful-gain tests and certification limits are two separate protected families. All four settings must pass both requirements. No averaging can rescue a failed cell.",
    10.6,
)
end(y)

y = chart(5)
y = note(y, "Radii from selected predicted boxes only")
y = table(
    y,
    ["Detector", "Keep", "Tighter", "Looser", "Mixed", "Equal", "Missing"],
    [[m, i or "Top", s[1], s[2], s[3], s[0], s[4]] for m, i, c in allrows for s in [c["radii"]]],
    [85, 75, 82, 84, 81, 71, 81],
)
y = para(
    y,
    "The global radius R is 10% of the diagonal of a 518-square image. The candidate radius for each selected box is half its diagonal, without a floor, cap or exchange. This circle encloses the rectangle and can include substantial background for long or narrow boxes. The reference masks never enter the radius.",
    10.3,
)
y = para(
    y,
    "Both arms require detector separation and pointer separation of at least R. Only the corresponding distance tolerance changes. Equality passes. Missing proposals cannot be admitted.",
    10.3,
)
end(y)

y = chart(6)
y = note(y, "Paired changes over all photos in percentage points")
y = table(
    y,
    ["Detector", "Slot", "False yield and 95% interval", "Coverage and 95% interval"],
    [[m, i, eff(c, "error"), eff(c, "coverage")] for m, i, c in rows],
    [81, 52, 216, 212],
)
y = para(
    y,
    "An incorrect admission means at least one detector center failed its assigned mask. False yield is FP / 654. The right chart counts rejections where both centers and both segmentation peaks hit the assigned targets. This extra diagnostic cannot change the truth definition or admit new examples.",
    10.6,
)
y = para(y, MECHANISM, 10.55)
end(y)

y = chart(7)
y = note(y, "Marginal probability of meeting one benefit test")
y = table(
    y,
    ["Discordance", "1 pp", "2 pp", "3 pp", "4 pp", "5 pp"],
    [
        [
            pct(q),
            *[
                pct(
                    next(
                        r["power"]
                        for r in power["paired"]
                        if r["n"] == n and r["discordance"] == q and r["gain"] == d
                    )
                )
                for d in (0.01, 0.02, 0.03, 0.04, 0.05)
            ],
        ]
        for q in (0.06, 0.10, 0.16)
    ],
    [113, 89, 89, 89, 89, 90],
)
y = para(
    y,
    "The discordance rate q is the assumed probability of a change in useful admission status. For a true population gain d, the conditional win probability is (1 + d/q)/2. We sum the exact rejection tail over all possible counts of discordant photographs under a binomial distribution.",
    10.7,
)
y = para(
    y,
    "These scenarios were fixed before screening. The grid includes zero-effect checks and no interpolation between tested sample sizes. A missed benefit criterion cannot establish equivalent rules.",
    10.7,
)
end(y)

y = chart(8)
y = note(y, "Chance that one setting clears both safety limits at n = 654")
y = table(
    y,
    ["True precision", "20% coverage", "25% coverage", "30% coverage", "40% coverage"],
    [
        [
            pct(p),
            *[
                pct(
                    next(
                        r["power"]
                        for r in power["certify"]
                        if r["n"] == n and r["precision"] == p and r["coverage"] == c
                    )
                )
                for c in (0.20, 0.25, 0.30, 0.40)
            ],
        ]
        for p in (0.90, 0.93, 0.95, 0.97, 0.99)
    ],
    [115, 111, 111, 111, 112],
)
y = para(
    y,
    "Sum over accepted counts that clear the coverage bound, weighting by the probability of enough correct approvals conditional on that count. The all-pass floor is max(0, 4 times the sum of marginal benefit and joint safety power, minus 7). Assumptions apply equally to four cells. The bound does not require independent cells.",
    10.5,
)
y = para(
    y,
    "The assumed 97% precision is an ambitious scenario. At 95% precision and 30% coverage, the per-setting gate probability is only 46.66%.",
    10.4,
)
end(y)

page(10)
text(36, 742, "Where the fresh photographs came from", 21, True)
y = para(
    706,
    "The prior 3,314-candidate frame was exhausted. We built a new metadata frame on the Open Images training split and screened all 5,740 candidates. The cohort was frozen before model inference. Selection used only recorded provenance and the registered eligibility tests.",
    11,
)
y = note(y - 4, "Enrollment accounting")
z = record["enrollment"]
y = table(
    y,
    ["First failed check or disposition", "Photos", "Share"],
    [
        [label, v, pct(v / z["scanned"])]
        for label, v in [
            ("Overlapping or incompatible masks", 2190),
            ("Same named color", 1334),
            ("Unstable center or mask color", 1121),
            ("Insufficient mask area", 424),
            ("Failed containment", 16),
            ("Invalid source mask", 1),
            ("Additional duplicates or surplus", 0),
            ("Enrolled", 654),
        ]
    ],
    [335, 109, 117],
)
y = para(
    y,
    "We kept exactly two segmented instances of an allowed category per candidate. The expanded vocabulary, smaller boxes and permitted rectangle overlap change the population. Visible instance masks still had to be disjoint and each cover at least 1% of the 518-square input. We retained 120 nouns with up to 81 photos per noun.",
    10.7,
)
y = para(
    y,
    "At least 90% of each mask had to lie in its expanded annotation box. Modal colors had to agree in the central box crop and mask, with at least 35% and 30% support respectively. The two requests had to name different colors. These synthetic descriptions favor clear visual differences.",
    10.7,
)
y = note(y - 3, "Independence and limits")
y = para(
    y,
    "All prior frame identities, recorded authors and original digests were excluded along with earlier study exclusions. An independent audit checked 732,807 normalized image comparisons within the fresh set and against 794 retained historical inputs. Historical rejections were only available as metadata. Unknown model pretraining exposure and undetected related scenes limit independence claims.",
    10.55,
)
y = para(
    y,
    "Every newly touched candidate is retired. The recorded CC BY 2.0 attribution ledger stays private. Google Open Images annotations are under CC BY 4.0. No per-case records, masks or source images are released.",
    10.55,
)
end(y)

page(11)
text(36, 742, "Execution and checks", 21, True)
y = note(707, "Frozen models and a single blinded run")
y = table(
    y,
    ["Model", "Workers", "Color requests", "Repeats", "Total"],
    [
        ["Grounding DINO tiny", "24", "1,308", "16", "1,324"],
        ["OWLv2 base ensemble", "18", "1,308", "16", "1,324"],
        ["CLIPSeg", "6", "1,308", "16", "1,324"],
        ["Total", "48", "3,924", "48", "3,972"],
    ],
    [183, 81, 116, 93, 87],
)
y = para(
    y,
    "FP32 CPU execution on the existing AMD EPYC 9B14 host with 180 logical CPUs. Batch one, three threads per worker and model seed 111. The per-photo target permutation and the model queues use separate study-specific SHA-256 domains. We repeated one request for each model on the first 16 photographs.",
    10.75,
)
y = para(y, TIMING, 10.75)
y = note(y - 3, "Assignment before reference evaluation")
y = para(
    y,
    "Each detector supplied its first and next distinct proposal. When top-box IoU exceeded 0.50, one box stayed fixed while the displaced request used its alternate only if its overlap with the retained box was at most 0.50. All other choices retained the original pair. CLIPSeg contributed the same two spatial peaks to both rules and all orders.",
    10.65,
)
y = para(
    y,
    "The three locked queues were checked for image binding, revision, weights, completeness and agreement on all 48 repeats. Both decisions were committed before looking up detector truth on the masks. Two passes gave identical aggregate files. An independent reconstruction verified each chosen box, acceptance, movement and bootstrap interval. A separate program checked exact binomial cutoffs and all power rows.",
    10.65,
)
y = note(y - 3, "Reproduction")
y = para(
    y,
    "Python 3.12.16, PyTorch 2.15.0+cpu, Transformers 5.27.1, NumPy 2.5.5, SciPy 1.18.1 and Pillow 13.0.0. Check SHA256SUMS, run python verify_aggregates.py, then tables.py, figures.py and document.py. The private reconstruction additionally requires the sealed queues and reference masks.",
    10.65,
)
y = para(
    y,
    "The linked repository holds code, synthetic fixtures and the protocol. All public plots and tables use only aggregate data. The three models ran on CPU with no new training, accelerator workload, private external inference service, W&B run or XProf trace.",
    10.6,
)
end(y)

page(12)
text(36, 742, "Research decision and references", 21, True)
y = note(708, "Interpretation")
y = para(y, INTERPRETATION, 11.35)
y = note(y - 2, "Recommended next step")
y = para(y, RECOMMENDATION, 11.1)
y = note(y - 2, "What motivated the design")
y = para(
    y,
    "The center-to-corner convention gives a transparent geometric alternative. OCDet uses such a distance with a reference box. The PCK literature also scales distance with object dimensions. Neither establishes an appropriate tolerance for an imperfect predicted box paired with an independently estimated segmentation peak.",
    10.7,
)
y = para(
    y,
    "Exa Advanced Search and Agent Ultra assisted literature discovery. A cap based on distances between the two instances would change a second mechanism and was deferred. The sole candidate used each predicted box's half-diagonal. Reference dimensions were unavailable to both decision functions.",
    10.7,
)
y = note(y - 3, "Primary sources and implementation links")
for label, url in [
    ("OCDet, section 3.5   /   Center Alignment Score", "https://arxiv.org/html/2411.15653"),
    (
        "Viewpoints and Keypoints, section 6   /   Object-relative localization",
        "https://openaccess.thecvf.com/content_cvpr_2015/papers/Tulsiani_Viewpoints_and_Keypoints_2015_CVPR_paper.pdf",
    ),
    (
        "CLIPSeg   /   Prompt-conditioned segmentation",
        "https://openaccess.thecvf.com/content/CVPR2022/html/Luddecke_Image_Segmentation_Using_Text_and_Image_Prompts_CVPR_2022_paper.html",
    ),
    ("Learn then Test   /   Finite-sample selective risk", "https://arxiv.org/abs/2110.01052"),
    (
        "Google Open Images   /   Data and annotations",
        "https://storage.googleapis.com/openimages/web/factsfigures_v7.html",
    ),
    (
        "Precommitted protocol and sampling rules",
        root + "/blob/42875b4e1aaead9ed5f7b1a041ab4140d0019159/docs/research/pr115-scale-aware.md",
    ),
    ("Power model", root + "/blob/" + commit + "/tools/scale_power.py"),
    ("Decision rules and paired analysis", root + "/blob/" + commit + "/tools/scale_verification.py"),
    ("Synthetic regression tests", root + "/blob/" + commit + "/tests/test_scale_verification.py"),
]:
    text(36, y, label, 10.4, True, blue, url=url)
    y -= 18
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
sheet.save(folder.parent / "overview-115.png")
print(len(reader.pages), "pages", sum(len(t.get("/Annots", [])) for t in reader.pages), "links")
