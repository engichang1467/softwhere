"""Public 12-page scientific report from the PR 110 synthetic data bundle."""

from reportlab.lib.utils import ImageReader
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


record = data("results")
S = record["models"]
P = data("panel")
outcomes = data("decisions")
images = sorted(folder.glob("0[1-5]-*.png"))
assert len(images) == 5
root = "https://github.com/engichang1467/softwhere"
commit = "24416e6ff0fd16b4f84da9809d159b6bcacdf8e6"
base = folder / "synthetic-grounding.pdf"
C = canvas.Canvas(str(base), pagesize=(640, 825), pageCompression=1, invariant=1)
C.setTitle("SoftWhere | Synthetic color binding in same-shape pairs")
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
        (120, "Registration", "/issues/73#issuecomment-8243581037"),
        (220, "Prior study", "/pull/109#issuecomment-8243042279"),
        (350, "PR #110", "/pull/110"),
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
text(36, 735, "Can a color word select the right", 26.5, True)
text(36, 701, "instance of a repeated shape?", 26.5, True)
text(
    36, 665, "PR #110    /    31 December 2026    /    Synthetic two-target grounding", 12, False, gray
)
for i, (name, val) in enumerate(
    [("GROUNDING DINO", "32 / 32"), ("OWLv2", "32 / 32"), ("REQUIRED PER MODEL", "24 / 32")]
):
    x = 36 + 193 * i
    text(x, 606, name, 10, True, teal)
    text(x, 569, val, 25, True)
C.setFillColor(HexColor("#E6F4EF"))
C.rect(36, 452, 566, 84, stroke=0, fill=1)
text(52, 505, "DECISION   /   SYNTHETIC TEST PASSED", 11, True, teal)
text(52, 475, "Proceed to planning natural-image validation. Keep training paused.", 14, True)
y = para(
    416,
    "Each picture contains two objects of the same shape and size. Each request names a different color. To earn one success, a detector must place the center of each selected box inside the exact mask assigned to its request. With color words, both detectors selected both targets in every picture.",
    11.4,
)
y = note(y, "What changes when correspondence is removed?")
y = para(
    y,
    "Generic prompts with two distinct proposals succeeded in 17 scenes for Grounding DINO and 14 for OWLv2. Keeping the full-phrase boxes and stripping their request assignments yielded 17 for each. Every control stayed below the 24-scene threshold.",
    11.4,
)
y = note(y, "What this establishes")
y = para(
    y,
    "The instruments can bind color to location in these simple pictures. Perfect observed scores leave uncertainty, with an exact 95% lower limit of 89.1% for each. The experiment did not test a trained SoftWhere reader, natural images, complex relations or useful information gained from selected patches.",
    11.4,
)
y = para(
    y,
    "Pages 2-6 give the evidence. Pages 7-10 show all 32 inputs with scoring overlays. Pages 11-12 document the protocol, verification, remaining risks and next decision.",
    10.5,
)
end(y)

y = chart(1)
y = note(y, "The gate was fixed before the synthetic draw")
y = para(
    y,
    "A detector passes only if at least 24 of 32 full-phrase scenes succeed, every control stays below 24 and the integrity checks pass. Both detectors must pass individually. Counts are paired successes. Brackets give exact two-sided 95% binomial intervals in percent.",
)


def rate(n, k):
    z = S[n]["scores"][k]
    a, b = z["interval"]
    return f"{z['both']}/32   [{a * 100:.1f}, {b * 100:.1f}]"


y = table(
    y,
    ["Condition", "Grounding DINO", "OWLv2"],
    [
        (title, rate("dino", k), rate("owl", k))
        for title, k in [
            ("Full color phrase", "full"),
            ("Noun only", "noun"),
            ("Phrase blind", "blind"),
            ("Order stripped", "sorted"),
        ]
    ],
    [196, 185, 178],
)
y = para(
    y,
    "Both models saw the same 32 scenes. Pooling them as 64 independent tests would overstate precision. The two full-phrase results reach the same ceiling and provide no basis for ranking the models.",
)
end(y)

y = chart(2)
y = note(y, "Finding two objects and assigning their names are separate tasks")
y = para(
    y,
    "For the generic prompt, each model proposed two boxes in every scene. Grounding DINO covered both objects in all scenes but reversed 15 assignments. OWLv2 covered both objects in 29 scenes. Its remaining three scenes included a point outside the two masks.",
)
y = table(
    y,
    ["Paired outcome", "DINO blind", "OWL blind", "Sorted, each"],
    [
        ("Both assigned correctly", "17", "14", "17"),
        ("Both assignments reversed", "15", "15", "15"),
        ("Both points on the same target", "0", "0", "0"),
        ("Other outcome", "0", "3", "0"),
    ],
    [228, 109, 104, 119],
)
y = para(
    y,
    "Noun-only wording selects the same top prediction twice. It produces 32 correct points out of 64 and zero paired successes for each detector. Reusing the highest generic prediction gives the same result. A fixed point at the image center misses both masks throughout. These are software checks.",
)
end(y)

y = chart(3)
y = note(y, "How the controls work")
y = para(
    y,
    "For noun-only input we removed the color. For phrase-blind input we used the generic prompt 'an object' and assigned the two distinct ranked proposals to the hidden request order. For the extra control, we kept the two full predictions, discarded the prompt identities, then sorted by x and y. That control requires no further forward passes.",
)
y = note(y, "Paired inference")
y = para(
    y,
    "For each comparison count the scenes won only by the full condition and only by the control. Use a one-sided exact binomial tail on those discordant scenes and adjust six comparisons jointly using Holm's procedure. The largest adjusted p-value was 0.0000916. The repeated noun control has a structural disadvantage.",
)
y = para(
    y,
    "Under independent, fair request assignments, a strategy with no correspondence information has at most a one-half chance per scene. Its upper-tail probability at the 24/32 threshold is 0.00350018. This is a design property for one fixed strategy, separate from the paired tests above.",
)
end(y)

y = chart(4)
y = note(y, "The original randomized panel")
y = para(
    y,
    "Each procedure uses the same 32 independent drawings and 64 prompts. Request order and color placement have distinct random streams. The first request targets the first geometric instance in 18 scenes and the second instance in 14. No scene was replaced. Display IDs are one-based and follow generator order.",
)
y = note(y, "Reading the outcome map")
y = para(
    y,
    "A plus sign denotes two assigned hits. R means both assignments were reversed. C means the detector selected the same instance twice. A dot marks another outcome. The score checks excluded missing and invalid outputs as possible hits. All 384 detector requests returned valid top proposals.",
)
y = para(
    y,
    "The complete blind queue and its independent repeatability checks were retained. No trial stopped early. Equal paired totals for two controls do not by themselves imply identical behavior in the individual scenes.",
)
end(y)

y = chart(5)
y = note(y, "How the shapes were drawn")
y = para(
    y,
    "The renderer samples a circle or square, horizontal or vertical separation and half-size between 46 and 84 pixels. Both instances use the same geometry. Each has at least 24 pixels of edge clearance and the bounding regions have at least a 32-pixel gap. The shared background is neutral gray.",
)
y = table(
    y,
    ["Instances by color", "Count", "Instances by color", "Count"],
    [("Green", "14", "Orange", "10"), ("Purple", "13", "Blue", "8"), ("Yellow", "12", "Red", "7")],
    [181, 100, 181, 98],
)
y = para(
    y,
    "Masks use exact native pixel centers. A clipped box contributes the pixel under its continuous midpoint after flooring each coordinate. The criterion measures target acquisition at one location. A point can land inside the right mask even when the box spans a large amount of unrelated space.",
)
end(y)

source = Image.open(folder / "inputs.png")


def outcome(i, model, arm):
    return next(r for r in outcomes if r["scene"] == i and r["model"] == model and r["arm"] == arm)


def placement(x, y, sz, pt):
    return x + sz * pt[0] / 518, y + sz * (518 - pt[1]) / 518


def markers(i, x, y, sz):
    for model in ("dino", "owl"):
        for pt in outcome(i, model, "full")["points"]:
            if pt is None:
                continue
            X, Y = placement(x, y, sz, pt)
            for width, stroke in ((2.6, "#FFFFFF"), (1.2, "#102337")):
                C.setStrokeColor(HexColor(stroke))
                C.setLineWidth(width)
                if model == "dino":
                    C.circle(X, Y, 4.2, fill=0)
                else:
                    C.line(X - 3, Y, X + 3, Y)
                    C.line(X, Y - 3, X, Y + 3)
    C.setLineWidth(1)


for j in range(4):
    page(7 + j)
    text(36, 746, f"All scenes    /    {j * 8 + 1:02d} to {j * 8 + 8:02d}", 22, True)
    text(
        36,
        718,
        "Full-phrase predictions only. A ring marks DINO and a plus marks OWLv2. Symbols may overlap.",
        10.8,
        False,
        gray,
    )
    text(
        36,
        697,
        "Colors follow the actual request order. Blind and sorted outcomes appear alongside each input.",
        10.8,
        False,
        gray,
    )
    for k in range(8):
        i = j * 8 + k
        s = P[i]
        x = 36 + (k % 2) * 291
        y = 542 - (k // 2) * 150
        sx, sy = i % 8 * 518, i // 8 * 518
        tile = source.crop((sx, sy, sx + 518, sy + 518))
        C.drawImage(ImageReader(tile), x, y, width=131, height=131)
        markers(i, x, y, 131)
        x += 141
        text(x, y + 116, f"{i + 1:02d}  /  {s['shape'].title()}", 11.8, True, ink, width=134)
        text(
            x,
            y + 95,
            "1  " + s["colors"][s["targets"][0]] + "     2  " + s["colors"][s["targets"][1]],
            10.3,
            False,
            gray,
            width=132,
        )
        text(x, y + 71, "Control", 9.2, True, teal)
        text(x + 55, y + 71, "DINO", 9, True, teal)
        text(x + 100, y + 71, "OWL", 9, True, teal)
        for h, (key, tag) in enumerate([("blind", "Blind"), ("sorted", "Sorted")]):
            text(x, y + 51 - 19 * h, tag, 9)
            for rank, model in enumerate(("dino", "owl")):
                group = outcome(i, model, key)["pair"]
                name = {"both": "Hit", "reversed": "Swap", "residual": "Other", "collapsed": "Same"}[
                    group
                ]
                text(
                    x + 55 + 45 * rank,
                    y + 51 - 19 * h,
                    name,
                    9.2,
                    True,
                    teal if name == "Hit" else rust,
                )
        text(x, y + 9, s["axis"].capitalize() + " pair", 9.2, False, gray, width=124)
    text(
        36,
        66,
        "Hit = both assigned. Swap = both reversed. Other includes a point outside the two instances.",
        10,
        False,
        gray,
    )
    end(63)
page(11)
text(36, 735, "How to audit the experiment", 23, True)
y = note(685, "1    Reconstruct inputs independently")
y = para(
    y,
    "The registration links the generator to the PR #109 revision. Four domain-separated PCG64 streams choose geometry, the color pair, color placement and request order. We generated all 32 scenes once with no exclusions or replacements. A separate renderer used doubled integer pixel coordinates and matched the 32 RGB hashes, 32 mask hashes and all prompt assignments.",
)
y = note(y, "2    Lock the original predictions")
y = para(
    y,
    "Grounding DINO Tiny and OWLv2 Base Patch16 Ensemble used pinned local weights and processors. Each saw one unmarked RGB raster and one string. No metadata, mask, hidden request assignment or result from the other prompt entered the detector. Public hashes make this procedure reproducible. They offer no adversarial secrecy.",
)
y = para(
    y,
    "The models ran on the existing AMD EPYC cloud host in offline FP32 evaluation mode. We used batch one, PyTorch seed 110, 12 DINO and 8 OWLv2 workers, three threads per worker. The 384 calls and outcome lock took 175 seconds including startup. No training, paid model calls, new infrastructure, historical image access or accelerator profile was involved.",
)
y = note(y, "3    Verify exact scores and decisions")
y = para(
    y,
    "Rank by native score and then candidate index. Clip once to the raster. For the generic second point take the first valid lower-ranked proposal with IoU at most 0.50 to the first. Missing or invalid boxes cannot hit. Both identical-prompt controls reproduced the same ranked proposals. No substitutions were made.",
)
y = para(
    y,
    "After both queues were locked, we scored twice. A separate verifier reconstructed the inputs, scores, exact binomial bounds, paired tests and gate. The public bundle contains the prompts, assignments, selected proposals, decisions, indexed masks and verification code. The model weights are referenced by revision and digest.",
)
y = table(
    y,
    ["Runtime", "Value", "Runtime", "Value"],
    [
        ("Python", "3.12.16", "NumPy", "2.5.5"),
        ("PyTorch", "2.15.0+cpu", "Transformers", "5.27.1"),
        ("SciPy", "1.18.1", "Pillow", "13.0.0"),
    ],
    [139, 145, 139, 137],
)
end(y)
page(12)
text(36, 735, "What should change after a pass?", 22, True)
y = note(685, "The decision applies only to the synthetic fixture")
y = para(
    y,
    "Both detectors solved an easy color-to-instance mapping. The same-category distractor and the hidden request permutation make the comparison useful. Texture, overlapping objects, scale mismatch, relationships and natural phrasing remain untested. Both detectors reached ceiling, which limits inference about comparative quality.",
)
y = note(y, "Proposed PR #111    /    Independent natural-image masks")
y = para(
    y,
    "Preregister a separate, cleared sample with verified instance masks, same-category distractors and controlled attribute differences. Freeze the candidate proposals for a matched correspondence check. Include a pointer independent of the current detectors, order-blind and noun-only controls and target-size strata. Measure both paired mask hits and errors against the alternative.",
)
y = para(
    y,
    "Audit the accepted and rejected examples with known sampling probabilities. Report precision, missed valid targets, usable yield and total cost at matched budgets. Set the required effect and paired sample size prospectively. A point hit cannot establish shape fidelity or semantic validity on its own.",
)
y = note(y, "Preserve the earlier evidence")
y = para(
    y,
    "PR #108 retained 3 of 400 blocks against a 299-block requirement. PR #109 showed that routing among the saved proposals could not close that gap. The synthetic test cannot recover those blocks. All exclusions and the holds on Issues #80, #76 and #77 remain. No reader training or new study was launched by this decision.",
)
y = note(y, "Evidence and code")
for tag, link in [
    ("Issue #73    /    Protocol before generation", root + "/issues/73#issuecomment-8243581037"),
    (
        "PR #110    /    Generator and masked inputs",
        root + "/blob/" + commit + "/tools/synthetic_panel.py",
    ),
    (
        "PR #110    /    Blind inference and lock",
        root + "/blob/" + commit + "/tools/synthetic_blind.py",
    ),
    (
        "PR #110    /    Scoring and inference",
        root + "/blob/" + commit + "/tools/synthetic_evaluate.py",
    ),
    (
        "PR #110    /    Boundary and integrity tests",
        root + "/blob/" + commit + "/tests/test_synthetic_grounding.py",
    ),
    ("PR #109    /    Geometry and screening cost", root + "/pull/109#issuecomment-8243042279"),
    ("PR #108    /    Supply and power", root + "/pull/108#issuecomment-8242502908"),
    (
        "Grounding DINO Tiny    /    Pinned model",
        "https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71",
    ),
    (
        "OWLv2 Base Patch16 Ensemble    /    Pinned model",
        "https://huggingface.co/google/owlv2-base-patch16-ensemble/tree/cfd3195ba4ea9592eec887ded089f4c08eff231d",
    ),
]:
    text(36, y, tag, 10.3, True, blue, url=link)
    y -= 17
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
sheet.save(folder.parent / "overview-110.png")
print(len(reader.pages), "pages", sum(len(t.get("/Annots", [])) for t in reader.pages), "links")
