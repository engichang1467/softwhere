"""PR 113 independent validation. No case records, credentials or image dependencies."""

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
commit = "7b01eef72c49c2e8d8f345a90d75a0b7aaba83b5"
base = folder / "fresh-repair-validation.pdf"
C = canvas.Canvas(str(base), pagesize=(640, 825), pageCompression=1, invariant=1)
C.setTitle("SoftWhere | Fresh validation of fixed repair and matched controls")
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
        (120, "Registration", "/issues/73#issuecomment-8245746532"),
        (220, "Prior study", "/pull/112#issuecomment-8245579208"),
        (350, "PR #113", "/pull/113"),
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


import math

MAIN_VERDICT = "The fixed repair improved pair success by 24.71 pp for Grounding DINO and 22.09 pp for OWLv2. Neither broke an originally correct pair. We could not establish that the displaced request's own color was the reason for the gain."
DECISION_TEXT = "The general repair passed on both detectors. None of four matched color-specific tests passed. The verifier failed all four repaired cells. Keep training paused and defaults unchanged."
NEXT_TEXT = "Audit the frozen verifier on these locked records. Separate distance failures from separation failures and count wrong pairs that survived both checks. Keep all thresholds fixed. Test any redesigned rule on a separate, independently registered panel before it can affect eligibility."
RUNTIME_TEXT = "Screening took 112 s. Blind inference and locking took 837 s elapsed, including startup. Running together, DINO workers finished at 615 s, OWLv2 at 830 s and CLIPSeg at 164 s. All 48 completed on the first launch. No training, W&B run or XProf trace was needed."

n = record["n"]
nets = ["dino", "owl"]
names = ["DINO", "OWLv2"]
models = list(map(S.get, nets))
sources = ["displaced", "incumbent", "noun", "generic"]
labels = ["Own", "Kept", "Noun", "Generic"]


def percent(x, d=2):
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def signed(x):
    return f"{x:+.2f}"


def ci(t):
    return f"{signed(t['lo'])} to {signed(t['hi'])}"


def decision(p):
    return "PASS" if p else "HOLD"


own = [x["rules"]["displaced"] for x in models]
primary = [
    (nm, lb, m["contrasts"][s]["effect"])
    for nm, m in zip(names, models)
    for s, lb in zip(sources[1:3], labels[1:3])
]
power = data("power")


def sensitivity(j, q, d):
    return [r for r in power["rates"] if r["jump"] == j and r["q"] == q and r["gain"] == d]


page(1)
text(36, 741, "Can one replacement repair a grounding error?", 22, True)
text(
    36,
    710,
    "PR #113    /    Prospectively registered validation    /    31 December 2026",
    11,
    True,
    gray,
)
y = para(
    681,
    "Two requests name differently colored instances of the same category. When the predicted boxes overlap, keep one prediction and try the displaced request's next distinct box. We tested the rule on fresh photographs and gave competing proposals the same opportunities to replace a box.",
    11.6,
)
y = note(y - 5, "Pair success on the independent panel")
y = table(
    y,
    ["Detector", "Original", "Own color", "Gain (pp)", "95% interval (pp)", "Gross harm"],
    [
        [
            nm,
            percent(m["top"] / n),
            percent(sum(r["hits"]) / (2 * n)),
            signed(r["gain"]["pp"]),
            ci(r["gain"]),
            percent(m["harm"]["any"] / n),
        ]
        for nm, m, r in zip(names, models, own)
    ],
    [81, 75, 83, 78, 153, 91],
)
y = para(
    y,
    "'Pair success' requires both points inside the correct instance masks on one photograph. A percentage point (pp) is an absolute difference in success rates. The orders contribute equally. The 344 photos yield an average of 85 extra correct pairs for DINO and 76 for OWLv2.",
    10.5,
)
y = note(y - 4, "Decisions fixed before the draw")
for criterion, t in [
    ("repair", "Repair versus unchanged tops"),
    ("additional", "Added value of the displaced color request"),
    ("screen", "CLIPSeg agreement as a screen"),
]:
    p = record["criteria"][criterion]
    text(36, y, decision(p), 11, True, teal if p else rust)
    text(102, y, t, 11, True)
    y -= 19
y = para(y - 4, MAIN_VERDICT, 11.3)
y = note(y - 1, "What this result licenses")
y = para(y, DECISION_TEXT, 11)
y = para(
    y,
    f"Research tracker #73  /  {n} fresh Open Images training photos  /  688 color requests  /  Two detectors, four alternate sources and one frozen pointer. All decisions apply to this selected pilot. All training and original reader evaluations remain paused.",
    10.4,
)
end(y)

y = chart(1)
y = note(y, "A replacement uses only frozen proposals")
y = para(
    y,
    "A trigger requires top-box intersection over union strictly above 0.50. Each request stores the top box and its first valid alternate at overlap at most 0.50 with its own top. The candidate must also overlap the retained box by at most 0.50. If unavailable or invalid, keep the original pair. Neither masks nor pointer scores influence these substitutions.",
    10.7,
)
y = table(
    y,
    ["Detector", "Both correct", "Same target", "Triggered", "Both trigger and collapse"],
    [
        [nm, m["top"], m["collapsed"], m["trigger"], m["triggered_collapse"]]
        for nm, m in zip(names, models)
    ],
    [75, 92, 110, 90, 194],
)
y = para(
    y,
    "The same-target count requires both centers to land in one of the two annotated masks. The geometric trigger is available at inference. It can miss a same-target error or fire on an already correct pair. The reported accuracy averages both choices of retained box and does not choose the correct one using the reference.",
    10.7,
)
end(y)

y = chart(2)
y = note(y, "Four tests of added correspondence")
y = table(
    y,
    ["Detector", "Control", "Gain pp", "95% interval", "98.75% LB", "e-value", "p upper"],
    [
        [
            nm,
            lb,
            signed(t["pp"]),
            ci(t),
            signed(t["lower"]),
            f"{math.exp(t['log_e']):.4g}",
            f"{t['p_upper']:.4g}",
        ]
        for nm, lb, t in primary
    ],
    [72, 61, 65, 126, 86, 78, 74],
)
y = para(
    y,
    "Require a point gain of at least +1 pp and an e-value of 80 or above in every row. The 98.75% one-sided lower limit is a bootstrap stability check. The registered e-test controls the decision. With few discordant photos the two approaches can differ. Only 10 to 13 photos per comparison had nonzero differences. The nominal interval for DINO versus kept color excludes zero, but its e-value falls well short of 80.",
    10.45,
)
y = para(
    y,
    "LB means lower bound. The p upper column reports min(1, 1/e), a conservative upper bound. Intervals and lower limits are in percentage points. One test unit is a photo.",
    10.45,
)
end(y)

y = chart(3)
y = note(y, "When displacement is allowed")
y = table(
    y,
    ["Detector", "Control", "Both", "Own only", "Other only", "Neither", "Out of"],
    [
        [
            nm,
            lb,
            *[
                m["contrasts"][s]["resources"][k]
                for k in ("both", "own_only", "other_only", "neither")
            ],
            2 * m["trigger"],
        ]
        for nm, m in zip(names, models)
        for s, lb in zip(sources[1:], labels[1:])
    ],
    [78, 82, 69, 85, 92, 76, 80],
)
y = para(
    y,
    "Every triggered photograph contributes two possible choices of retained slot. On each choice, shared availability activates both proposals. All other choices score the original tops for both methods. The full-panel difference therefore gives zero weight to a one-sided opportunity without changing the sample denominator.",
    10.6,
)
end(y)

y = chart(4)
y = note(y, "Absolute success under opportunity matching")
y = table(
    y,
    ["Detector", "Control", "Own", "Comparator", "Matched gain pp", "95% interval (pp)"],
    [
        [
            nm,
            lb,
            percent(z["own_hits"] / (2 * n)),
            percent(z["other_hits"] / (2 * n)),
            signed(z["effect"]["pp"]),
            ci(z["effect"]),
        ]
        for nm, m in zip(names, models)
        for s, lb in zip(sources[1:], labels[1:])
        for z in [m["contrasts"][s]]
    ],
    [70, 70, 70, 87, 124, 141],
)
y = para(
    y,
    f"Swapping the sources is exactly the kept-color policy. Averaging identity and swapped assignments gives {percent(models[0]['uniform_permutation'])} for DINO and {percent(models[1]['uniform_permutation'])} for OWLv2 on their corresponding matched sets. Requiring availability of all four sources permits {models[0]['common_orders']} and {models[1]['common_orders']} of the {2 * n} choices, respectively. Matching reduced the own-minus-noun gaps from 2.62 and 2.76 pp to 0.87 and 1.02 pp.",
    10.5,
)
end(y)

y = chart(5)
y = note(y, "Rescues and losses by source")
y = table(
    y,
    ["Model", "Source", "Offered", "Used", "Rescues 1 / 2", "Losses 1 / 2", "Gain pp", "95% interval"],
    [
        [
            nm,
            lb,
            r["offered"],
            r["changes"],
            " / ".join(map(str, r["rescues"])),
            " / ".join(map(str, r["breaks"])),
            signed(r["gain"]["pp"]),
            ci(r["gain"]),
        ]
        for nm, m in zip(names, models)
        for s, lb in zip(sources, labels)
        for r in [m["rules"][s]]
    ],
    [58, 59, 55, 45, 90, 78, 62, 116],
)
y = para(
    y,
    "Offered and used count triggered choices before and after overlap filtering. Rescues and losses show each retained slot separately. Conditional harm among original successes is "
    + percent(models[0]["harm"]["conditional"])
    + " for DINO and "
    + percent(models[1]["harm"]["conditional"])
    + " for OWLv2. A pair broken in both orders counts once for gross harm.",
    10.25,
)
end(y)

y = chart(6)
y = note(y, "Every acceptance and rejection checked against masks")
y = table(
    y,
    ["Model", "Rule", "TP", "FP", "FN", "TN", "Precision", "Coverage", "Yield"],
    [
        [
            nm,
            lb,
            v["tp"],
            v["fp"],
            v["fn"],
            v["tn"],
            percent(v["precision"]),
            percent(v["coverage"]),
            percent(v["useful"]),
        ]
        for nm, m in zip(names, models)
        for lb, v in zip(["Original", "Keep 1", "Keep 2"], m["verifier"])
    ],
    [68, 69, 40, 41, 42, 44, 93, 91, 74],
)
y = para(
    y,
    "True positives are accepted correct pairs. False positives are accepted errors. False negatives are correct pairs rejected, true negatives are rejected errors. Yield is true positives over all photos. Both corresponding distances must be at most 10% of the image diagonal, with both within-pair separations at least that large. Missing points fail.",
    10.55,
)
end(y)

y = chart(7)
y = note(y, "Sensitivity to the assumed photo-level differences")
y = table(
    y,
    ["Step", "Nonzero", "Null", "Gain 1 pp", "Gain 2 pp", "Gain 3 pp"],
    [
        [
            j,
            percent(q, 0),
            *[
                percent(next(v for v in sensitivity(j, q, delta) if v["n"] == n)["power"], 3)
                for delta in (0, 0.01, 0.02, 0.03)
            ],
        ]
        for j, q in [(0.5, 0.08), (0.5, 0.16), (0.5, 0.32), (1, 0.04), (1, 0.10)]
    ],
    [59, 90, 91, 103, 105, 112],
)
y = para(
    y,
    "The null column checks actual rejection under a zero mean. Under a specified gain, the number of nonzero changes follows a binomial distribution. Conditional on that count, each jump is positive with probability (1 + gain / (step x nonzero rate)) / 2. We sum binomial tails at the smallest winning count for each total.",
    10.4,
)
y = para(
    y,
    "These probabilities address rejection of a zero mean. They do not include the practical threshold, safety, verifier limits or the chance of meeting all requirements.",
    10.4,
)
end(y)

y = chart(8)
y = note(y, "Separate normal-model sensitivity")
y = table(
    y,
    ["Photo SD", "Gain 1 pp", "Gain 2 pp", "Gain 3 pp"],
    [
        [
            percent(sd, 0),
            *[
                f"{next(r['n95'] for r in power['normal'] if r['sd'] == sd and r['gain'] == delta):,}"
                for delta in (0.01, 0.02, 0.03)
            ],
        ]
        for sd in (0.1, 0.15, 0.2, 0.25, 0.3)
    ],
    [131, 143, 143, 145],
)
y = para(
    y,
    "The table uses a normal approximation at 95% marginal power and a one-sided error of 0.0125. The graph uses the registered discrete test. Planning results differ because of test conservatism and distributional assumptions. SD is the standard deviation of one paired difference, shown as a percentage of the full scale.",
    10.55,
)
y = para(
    y,
    "A zero joint floor means the union bound gives no positive guarantee. It does not estimate zero joint probability.",
    10.55,
)
end(y)

page(10)
text(36, 742, "Sampling, separation and custody", 21, True)
y = note(708, "How 1,330 candidates became the independent panel")
y = para(
    y,
    "Reproduce the 3,314-row Open Images training frame, including source checksums, recorded contributor identities and exclusions. Leave out the full previously touched prefix of 1,984 rows, including 13 prefetched. Screen every remaining candidate in original order. No detector prediction enters selection. No substitutions after enrollment.",
)
counts = record["screened"]["rejected"]
y = table(
    y,
    ["First exclusion or final stage", "Photos", "Share of 1,330"],
    [
        [label, count, percent(count / 1330)]
        for label, count in [
            ("Unstable or conflicting color mode", counts["unstable_color"]),
            ("Same color on both instances", counts["same_color"]),
            ("Overlapping or incompatible masks", counts["overlap"]),
            ("Insufficient area", counts["mask_size"]),
            ("Box and mask alignment", counts["alignment"]),
            ("Duplicate component", counts["duplicate"]),
            ("Retained", n),
        ]
    ],
    [301, 108, 151],
)
y = para(
    y,
    "Each target covers at least 1% of the square input. At least 90% lies within its expanded annotation box. The center and mask must have the same unique modal color at 35% and 30% support respectively. We rechecked all retained color modes and masks from the normalized inputs. Exclusion counts for rejected inputs come from the first pass.",
    10.6,
)
y = note(y - 3, "What freshness means here")
y = para(
    y,
    "The audit checked 213,796 normalized image pairs, including comparisons to 450 earlier inputs. Each enrolled source has a distinct recorded author. All 1,330 newly touched rows are retired. Metadata protects previously rejected or prefetched entries, but their pixels were unavailable for perceptual checks. Exposure in model pretraining is unknown.",
    10.6,
)
y = para(
    y,
    "This evaluation favors clear color differences in same-category pairs. Findings need independent confirmation on other attributes, relations and natural expressions. No raw photographs, expressions, prompts, identifiers or case outcomes are released.",
    10.6,
)
text(
    36,
    y,
    "Google Open Images annotations, CC BY 4.0. Recorded source images listed as CC BY 2.0.",
    10,
    True,
    blue,
    url="https://storage.googleapis.com/openimages/web/factsfigures_v7.html",
)
end(y - 16)

page(11)
text(36, 742, "Decisions and uncertainty", 21, True)
y = note(708, "Paired inference")
y = para(
    y,
    "On each photo compute the two success differences after shared fallback, then average. The possible differences are -1, -0.5, 0, +0.5 and +1. A photo can contribute to several detector and control comparisons. The 50,000 common NumPy PCG64 bootstrap resamples use seed 113, sample photos with replacement and keep every comparison together. The reported intervals use linear percentile interpolation.",
    10.8,
)
y = table(
    y,
    ["Detector", "Control", "-1", "-0.5", "Tie", "+0.5", "+1"],
    [[nm, lb, *t["counts"]] for nm, lb, t in primary],
    [107, 104, 62, 71, 79, 79, 61],
)
y = para(
    y,
    "For each bet b in {1/8, 1/4, 1/2, 3/4, 1}, form the product of 1 + b times the photo-level difference, using one factor per photo. The e-value is the mean of those five products. Its error guarantee requires independent photos with a common nonpositive null mean, or conditionally nonpositive means. Author and duplicate controls cannot guarantee this.",
    10.65,
)
y = note(y - 2, "Three separate decisions")
y = para(
    y,
    "General repair requires a gain of at least five points with a positive nominal lower limit and an exact one-sided 97.5% gross harm upper limit at most 2%, for each detector. Added value requires a gain of at least one point and an e-value of 80 in all four primary comparisons. The third decision tests the unchanged verifier.",
    10.65,
)
y = table(
    y,
    ["Detector", "Kept slot", "Precision lower", "Coverage lower", "Screen"],
    [
        [nm, i, percent(v["precision_lb"]), percent(v["coverage_lb"]), decision(v["passes"])]
        for nm, m in zip(names, models)
        for i, v in enumerate(m["verifier"][1:], 1)
    ],
    [97, 81, 137, 142, 104],
)
y = para(
    y,
    "All eight one-sided binomial bounds use error 0.00625 each. Precision requires 90% and coverage 20%. Dependence across the four cells does not relax these requirements.",
    10.4,
)
end(y)

page(12)
text(36, 742, "Reproduction and what comes next", 21, True)
y = note(708, "Frozen evaluation on the existing cloud host")
y = para(
    y,
    "FP32 CPU inference only. AMD EPYC 9B14 host with 180 logical CPUs. Grounding DINO and OWLv2 ran 1,408 requests each. CLIPSeg ran 704. All 80 duplicate requests agreed, with three threads per worker, 24 / 18 / 6 workers, batch size one and seed 111. No paid inference, optimization, TPU computation or extra capacity. Existing VM charges were not separately metered.",
)
y = para(y, RUNTIME_TEXT, 10.7)
y = para(
    y,
    "Python 3.12.16, PyTorch 2.15.0+cpu, Transformers 5.27.1, SciPy 1.18.1, NumPy 2.5.5, Pillow 13.0.0. The worker inputs and blind receipts were sealed before scoring. The scorer ran twice with identical output. An independent implementation checked the selection rule, proposal choices, all paired intervals, verifier counts and integer cutoffs. No case-level data are required for the public arithmetic checks.",
    10.7,
)
y = note(y - 1, "Review links and reproduction")
for label, url in [
    (
        "Preregistered protocol and prospective power",
        root + "/blob/4c8ae605ec1b59d42be7262fac99f76e49e28a10/docs/research/pr113-fresh-repair.md",
    ),
    ("Screening and worker queue commit", root + "/commit/ead72fdbc860defc7973063321b0f4a0a3ced638"),
    ("Fixed decision and inference code", root + "/blob/" + commit + "/tools/oi_fresh_score.py"),
    ("CPU model and source pins", root + "/blob/" + commit + "/docs/research/pr111-pins.json"),
    (
        "Regression tests for the new study",
        root + "/blob/" + commit + "/tests/test_oi_fresh_repair.py",
    ),
]:
    text(36, y, label, 10.8, True, blue, url=url)
    y -= 18
y = para(
    y - 4,
    "Check SHA256SUMS, then run python verify_aggregates.py beside audit.json and power.json. The full private replay needs the sealed queues, pinned files and normalized inputs. Figures and report scripts render only aggregates. All eight figures and each PDF page accompany the GitHub report.",
    10.7,
)
y = note(y, "Recommended decision")
y = para(y, NEXT_TEXT, 11.4)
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
sheet.save(folder.parent / "overview-113.png")
print(len(reader.pages), "pages", sum(len(t.get("/Annots", [])) for t in reader.pages), "links")
