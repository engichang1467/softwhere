"""PR 111 aggregate report. No case records, credentials or image dependencies."""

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
V = data("performance")
P = record["pointer"]
images = sorted(folder.glob("0[1-8]-*.png"))
assert len(images) == 8
root = "https://github.com/engichang1467/softwhere"
commit = "7845cd70e8f0683e87e6be4a4e9e2178c061af26"
base = folder / "natural-mask-validation.pdf"
C = canvas.Canvas(str(base), pagesize=(640, 825), pageCompression=1, invariant=1)
C.setTitle("SoftWhere | Natural-image mask validation")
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
        (120, "Registration", "/issues/73#issuecomment-8244264716"),
        (220, "Prior study", "/pull/110#issuecomment-8243900845"),
        (350, "PR #111", "/pull/111"),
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


def pct(v, d=1):
    return "N/A" if v is None else f"{v:.{d}%}"


def success(r):
    return r["both"] / r["n"]


def status(x):
    return "PASS" if x else "HOLD"


def ci(v):
    return f"[{v[0]:+.2f}, {v[1]:+.2f}]"


def pointrow(m, key):
    r = S[m]["counts"][key]
    return f"{r['both']}/{r['n']}   {pct(success(r))}"


def gain(m):
    return S[m]["primary"]["effect_pp"]


def metric(m):
    return S[m]["proxy"]


def ps(p):
    return f"{p:.4g}"


page(1)
text(36, 734, "Can color guide two assignments", 26, True)
text(36, 699, "in a natural photograph?", 26, True)
text(
    36,
    665,
    "PR #111    /    31 December 2026    /    Controlled evaluation on Open Images training data",
    11.6,
    False,
    gray,
)
for i, (tag, value) in enumerate(
    [
        ("PHOTOGRAPHS", "450"),
        ("DINO GAIN", f"{gain('dino'):+.2f} pp"),
        ("OWLv2 GAIN", f"{gain('owl'):+.2f} pp"),
    ]
):
    x = 36 + 193 * i
    text(x, 605, tag, 10, True, teal)
    text(x, 565, value, 24, True)
C.setFillColor(HexColor("#E5F4EF"))
C.rect(36, 450, 566, 86, stroke=0, fill=1)
text(51, 506, "MEASUREMENT DECISIONS     /     TRAINING REMAINS PAUSED", 10.6, True, teal)
text(
    51,
    475,
    f"Assignment   {status(record['discrimination'])}         Independent verifier   {status(record['verifier'])}",
    16,
    True,
)
y = para(
    416,
    "In 450 real photographs, each color request referred to one of two instances of the same category. A pair succeeded only when both selected points hit the appropriate instance masks. We compared correct word-to-point assignment with sorting the very same points by position. Gains are percentage points (pp).",
    11.4,
)
y = note(y, "A separate decision for the verifier")
y = para(
    y,
    f"CLIPSeg chose points independently of the detector boxes. We scored every pair against the masks, including all rejected pairs. Agreement accepted {metric('dino')['tp'] + metric('dino')['fp']} DINO and {metric('owl')['tp'] + metric('owl')['fp']} OWLv2 pairs. The precision and coverage requirements must both hold for each detector.",
    11.4,
)
y = note(y, "What the study can establish")
y = para(
    y,
    "The photographs are natural. The color instructions are automatic and depend on reference-assisted enrollment. This is a conditional measurement study. Its results do not demonstrate that a SoftWhere reader acquired useful detail or that the task transfers to free-form human language.",
    11.4,
)
y = para(
    y,
    "Pages 2-3 describe design and selection. Pages 4-9 cover results and robustness. Pages 10-12 document execution, interpretation and reproducibility.",
    10.5,
)
end(y)

y = chart(1)
y = note(y, "Power accounts for a random number of discordant photos")
y = para(
    y,
    "The planning alternative is a ten-point gain. A full-only success has probability 0.20 and a control-only success 0.10. For every possible discordant count m, find the fair-coin rejection threshold at one-sided 0.025, compute its tail at win probability 2/3, then average over Binomial(450, 0.30).",
)
y = table(
    y,
    ["Discordance", "Marginal power", "Joint lower bound"],
    [
        ("20%", "99.79%", "99.58%"),
        ("30%", "97.08%", "94.16%"),
        ("40%", "91.16%", "82.32%"),
        ("50%", "83.87%", "67.73%"),
    ],
    [166, 186, 208],
)
y = para(
    y,
    "For two equally powered detectors the conservative floor is max(0, 2 x power - 1). At 30% discordance a five-point effect has only 45.91% marginal power. The calculation assumes independent photos and applies to a superiority test against zero, not to a guaranteed effect or verifier precision.",
)
end(y)

y = chart(2)
y = note(y, "Who entered the experiment?")
y = table(
    y,
    ["Training-only metadata step", "Remaining"],
    [
        ("Candidate label pairs with exactly two instances", "53,448"),
        ("Quality, geometry and click filters", "6,231 pairs"),
        ("One ranked label per photograph", "6,121 photos"),
        ("Complete rights, attribution and rotation records", "5,218 photos"),
        ("After original ID exclusions", "5,195 photos"),
        ("One original, author profile and source digest", "3,314 photos"),
    ],
    [400, 160],
)
y = para(
    y,
    "Proceed in frozen rank order. Stop at 450 eligible photos. The screen rejected 786 for unstable color, 672 for a shared color and 63 for mask or geometry checks. Thirteen extra prefetched photos were outside the draw. None replaced a locked measurement.",
)
y = para(
    y,
    "We retained two nonoverlapping masks per photo. Each required predicted quality at least 0.80, recorded corrective clicks, consistent source geometry, sufficient area and containment. A quality estimate is not proof of perfect boundaries.",
)
end(y)

y = chart(3)
y = note(y, "One paired contrast per detector")
y = para(
    y,
    "The control retains the two predicted centers, discards their original identities, sorts by x then y, and assigns them to the hidden slot order. A failure of either request loses the pair. We require a positive difference and an exact one-sided McNemar p-value at most 0.025 for each detector.",
)
w = []
for m, name in zip(names, titles):
    r = S[m]["primary"]
    w.append((name, str(r["wins"]), str(r["losses"]), str(r["ties"]), ps(r["p"]), status(r["pass"])))
y = table(
    y,
    ["Detector", "Full only", "Sorted only", "Tied", "Exact p", "Rule"],
    w,
    [134, 84, 97, 70, 100, 75],
)
y = para(
    y,
    "A win here means the full pairing succeeds and the sorted pairing fails. A tie includes both failing. The exact test uses only the discordant pairs. These paired changes use all 450 photographs in the denominator.",
)
y = para(
    y,
    "Nominal 95% paired intervals are "
    + ci(S["dino"]["primary"]["bootstrap"][:2])
    + " pp for Grounding DINO and "
    + ci(S["owl"]["primary"]["bootstrap"][:2])
    + " pp for OWLv2. The corrected intervals are shown above. Both use 50,000 shared bootstrap draws of whole photographs with seed 111.",
)
end(y)

y = chart(4)
y = note(y, "Secondary conditions are diagnostic")
y = table(
    y,
    ["Paired success", "Grounding DINO", "OWLv2"],
    [
        (label, pointrow("dino", k), pointrow("owl", k))
        for k, label in [
            ("color", "Color"),
            ("sorted", "Order stripped"),
            ("blind", "Generic proposals"),
            ("axis", "Relative location"),
            ("size", "Relative size"),
            ("spatial", "Position only"),
        ]
    ],
    [202, 180, 178],
)
y = para(
    y,
    "The generic prompt uses the two highest-ranked valid proposals with mutual IoU at most 0.50. Repeating one noun or generic top prediction cannot hit both disjoint masks. The fixed-center control has the same structural limitation. These three collapse checks all score zero paired hits.",
)
y = para(
    y,
    "The image-blind position prior hit both masks 84 times, more than either position prompt. Size prompts apply only to the 252 images with an area ratio of at least 1.5. These probes cannot establish an advantage from unseen natural wording.",
)
end(y)

y = chart(5)
y = note(y, "Each color instruction produces one point")
rset = [d["counts"]["color"] for d in [S["dino"], S["owl"]]] + [P["color"]]
labs = titles + ["CLIPSeg"]
y = table(
    y,
    ["Instrument", "Both", "Reversed", "Same", "Other", "95% pair interval"],
    [
        (
            n,
            *[str(r[k]) for k in ("both", "reversed", "collapsed", "residual")],
            f"{pct(r['ci'][0])} to {pct(r['ci'][1])}",
        )
        for n, r in zip(labs, rset)
    ],
    [124, 61, 80, 66, 66, 163],
)
y = table(
    y,
    ["Per 900 points", "Intended", "Alternate", "Outside", "Missing"],
    [
        (n, *[str(r[k]) for k in ("intended", "alternate", "outside", "missing")])
        for n, r in zip(labs, rset)
    ],
    [137, 103, 105, 104, 108],
)
y = para(
    y,
    "Pointing uses the floored coordinates of a clipped detector center, or the center of the maximal query-map cell for CLIPSeg. The independent pointer sees a photograph and a single request. It receives no detector proposals, reference masks or companion questions.",
)
end(y)

y = chart(6)
y = note(y, "All accepts and rejects are audited")
y = para(
    y,
    "Agree only if both corresponding points are within 0.10 image diagonals and each system's own two points are at least 0.10 diagonals apart. No reference mask enters this decision. We then score each detector against the masks on every accepted and rejected photo. Verification inclusion probability is one.",
)
y = table(
    y,
    ["Detector", "Correct accept", "False accept", "Missed valid", "Correct reject"],
    [(n, *[str(metric(m)[k]) for k in ("tp", "fp", "fn", "tn")]) for m, n in zip(names, titles)],
    [130, 116, 102, 105, 107],
)
y = table(
    y,
    ["Detector", "Precision", "Coverage", "Recall", "Good pairs / all"],
    [
        (n, *[pct(metric(m)[k]) for k in ("precision", "coverage", "recall", "yield")])
        for m, n in zip(names, titles)
    ],
    [130, 105, 101, 89, 135],
)
y = para(
    y,
    "Precision asks how many accepted cases were valid. Coverage counts all accepts among 450 photos. Recall counts accepted valid pairs among all valid pairs. A high precision at negligible coverage would not support routine use.",
)
end(y)

y = chart(7)
y = note(y, "Types of images retained by this test")
y = para(
    y,
    "The smaller reference instance took up under 5% of the image in 267 photographs, from 5% to under 10% in 115, and 10% or more in 68. Other segmented labels occurred in 196 photographs. Absence of another annotated class does not guarantee that a photo is visually simple.",
)
y = note(y, "A necessary caution about the prompts")
y = para(
    y,
    "The accepted set spans 52 categories and 11 color names. Color descriptions were constructed with a fixed HSV rule. We required a unique leading color in the central half-width and half-height region, covering at least 35% of those pixels. The same color had to account for at least 30% of the instance mask and have the highest count there.",
)
y = para(
    y,
    "These filters favor visually coherent and separated objects. References informed eligibility and wording. A high hit rate on this selected cohort would not establish natural language validity or the performance of an unfiltered screening service.",
)
end(y)

y = chart(8)
y = note(y, "The locked records were preserved")
y = para(
    y,
    "An independent check using exact integer color boundaries found three affected targets across three photographs. The original floating-point rule reproduced the stored labels with no changes. No trial photo was replaced. The additional analysis was recorded before any model outcome was examined.",
)


def yesno(x):
    return "Could change" if x[0] != x[1] else ("Always pass" if x[0] else "Always hold")


y = table(
    y,
    ["Detector", "Assignment rule", "Verifier rule"],
    [
        (t, yesno(S[m]["sensitivity"]["signal"]), yesno(S[m]["sensitivity"]["gate"]))
        for m, t in zip(names, titles)
    ],
    [170, 196, 194],
)
y = para(
    y,
    "We enumerated all contingency tables reachable by changing any three photographs. For the paired test that means changes to full-only, control-only or tied outcomes. For the verifier it means movement among any of the four accept/reject by correct/incorrect cells.",
)
y = para(
    y,
    "The resulting ranges are worst-case limits conditional on this roster. They do not model the sample that a different color procedure might have selected. Small intersections and individual records remain private.",
)
end(y)

page(10)
text(36, 734, "Execution and independence checks", 22.5, True)
y = note(691, "Which models ran?")
y = para(
    y,
    "We reused frozen Grounding DINO Tiny and OWLv2 Base Patch16 Ensemble from the synthetic pilot. A separate CLIPSeg RD64 refined model supplied query-conditioned points from its native 352-square logit map. The first maximum in raster order determines the selected cell. CLIPSeg was not fitted to these labels and does not use either detector's boxes.",
)
y = table(
    y,
    ["Frozen instrument", "Calls", "Workers", "Last worker finished"],
    [
        (name, str(record["calls"][k]), str(n), f"{V['model_s'][k]:,} s from launch")
        for k, name, n in zip(
            ["dino", "owl", "clip"], ["Grounding DINO", "OWLv2", "CLIPSeg"], [24, 18, 6]
        )
    ],
    [182, 74, 88, 216],
)
y = para(
    y,
    f"The three queues ran concurrently. End-to-end inference and locking took {V['inference_s']:,} seconds or {V['inference_s'] / 60:.1f} minutes. Screening and staging the cohort took {V['screen_s']:,} seconds separately. The times include startup and worker contention. They are not isolated model latency or a billing estimate.",
)
y = note(y, "Technical record")
y = para(
    y,
    "Each detector produced 900 color, 900 position and 504 relative-size requests, plus 450 noun and 450 generic predictions, with 32 repeated controls. CLIPSeg supplied 900 color points and 16 repeats. All 7,388 scheduled calls were locked before reference scoring. Repeated outputs matched. No GPU or TPU workload, human rating, paid model API or training checkpoint was involved.",
)
y = para(
    y,
    "Network-isolated cloud CPU workers used FP32, batch one, seed 111, three threads each and PyTorch deterministic execution. The environment used Python 3.12.16, PyTorch 2.15.0+cpu, Transformers 5.27.1, NumPy 2.5.5, Pillow 13.0.0 and SciPy 1.18.1.",
)
y = note(y, "Verification")
y = para(
    y,
    "The primary scorer ran twice. A separate implementation rebuilt assignments from the sealed queues and independently verified mask hits, acceptances, stratum rates, integer bootstrap frequencies and confidence limits. The public verifier checks decisions from aggregates without observing private examples.",
)
end(y)

page(11)
text(36, 735, "What this means for TextAware", 23.5, True)
y = note(689, "1    Target discrimination")
why = (
    "Both frozen detectors cleared the one-sided assignment test."
    if record["discrimination"]
    else "At least one detector did not clear the one-sided assignment test."
)
y = para(
    y,
    why
    + " The comparison isolates the effect of keeping the link between each color phrase and its selected point on this roster. DINO placed both points on one instance in 258 photos and OWLv2 did so in 190. These collapses cannot be repaired by swapping labels. This study did not test the reader.",
)
y = note(y, "2    Can the separate instrument approve cases?")
why = (
    "Both instruments passed the prespecified precision and coverage checks."
    if record["verifier"]
    else "The joint precision and coverage requirement failed. Do not use agreement as an eligibility rule."
)
y = para(
    y,
    why
    + " DINO missed both lower-bound requirements. OWLv2 met precision, but missed coverage. A separate prediction path does not imply independent errors. Common pretraining sources, salient backgrounds and coarse instance centers can produce agreement without correct correspondence.",
)
y = note(y, "3    Next research decision")
why = (
    "Plan a separate supply and power study. Require fresh validation before deployment."
    if record["verifier"] and record["discrimination"]
    else "Do not scale up. Test whether query-independent proposals cover both masks before adding a new verifier. Keep any proposal upper bound diagnostic. A changed rule needs prospective validation on fresh data."
)
y = para(
    y,
    why
    + " Keep the original 400 Visual Genome donor blocks retired and protect the RefCLEF reserves. Issues #80 and #76 remain gated. No selector training, historical replay, model change or run on a larger accelerator follows from this study.",
)
y = note(y, "Sources and limits of independence")
y = para(
    y,
    "The photo screen restricted each source-author profile to one photograph. Recorded originals were compared with a combined inventory of 203,315 Flickr keys from Visual Genome, Flickr30k and COCO train2017. We checked the available prior VG exclusions and verified normalized near-duplicate status within the cohort. Pseudonymous aliases, incomplete history and web pretraining overlap remain possible.",
)
y = para(
    y,
    "Open Images training masks were made using human-guided interactive segmentation. The released quality fields are estimates. There was no fresh human confirmation of the generated descriptions. Photos and credits remained private. The per-record license field is publisher metadata, not an independent guarantee of current rights.",
)
end(y)

page(12)
text(36, 735, "Provenance and reproducibility", 24, True)
y = note(689, "Data and implementation")
y = para(
    y,
    "Google Open Images training annotations are credited to Google under CC BY 4.0. The project used only photographs individually listed under CC BY 2.0 with source attribution records. The authors retain their original rights. No source pixels, masks, prompts, links to individual cases or image fingerprints are included in this public report.",
)
y = para(
    y,
    "The source table digests and verifier weights were fixed at registration. Detection used the two processors pinned by PR #110. Public results include aggregate contingency tables, confidence limits, the full prospective power grid, sensitivity bounds, plots and an independent verification script.",
)
for name, src in [
    ("Issue #73  /  Preregistration", root + "/issues/73#issuecomment-8244264716"),
    (
        "PR #111  /  Frozen protocol",
        root
        + "/blob/4ac3b9dc10e4c4d679fea8394e07c2090b1d9cc3/docs/research/pr111-natural-mask-validation.md",
    ),
    ("PR #111  /  Supplement before output access", root + "/pull/111#issuecomment-8244441901"),
    ("PR #111  /  Source pins", root + "/blob/" + commit + "/docs/research/pr111-pins.json"),
    ("PR #111  /  Exact planning calculations", root + "/blob/" + commit + "/tools/natural_power.py"),
    ("PR #111  /  Training source frame", root + "/blob/" + commit + "/tools/oi_train_frame.py"),
    (
        "PR #111  /  Color screening and task construction",
        root + "/blob/" + commit + "/tools/oi_natural_panel.py",
    ),
    ("PR #111  /  Blinded inference and locking", root + "/blob/" + commit + "/tools/oi_blind.py"),
    (
        "PR #111  /  Paired scoring and agreement checks",
        root + "/blob/" + commit + "/tools/oi_mask_audit.py",
    ),
    ("PR #111  /  Regression tests", root + "/blob/" + commit + "/tests/test_oi_mask_audit.py"),
    ("PR #110  /  Prior synthetic fixture", root + "/pull/110#issuecomment-8243900845"),
    ("PR #109  /  Extent and correspondence diagnostics", root + "/pull/109#issuecomment-8243042279"),
    (
        "Open Images  /  Mask generation and licenses",
        "https://storage.googleapis.com/openimages/web/factsfigures_v7.html",
    ),
    (
        "Open Images  /  Format, image metadata and downloads",
        "https://storage.googleapis.com/openimages/web/download_v7.html",
    ),
    (
        "Open Images  /  Official downloader",
        "https://github.com/openimages/dataset/blob/master/downloader.py",
    ),
    (
        "Annotation terms  /  Creative Commons Attribution 4.0",
        "https://creativecommons.org/licenses/by/4.0/",
    ),
    (
        "Photograph listing  /  Creative Commons Attribution 2.0",
        "https://creativecommons.org/licenses/by/2.0/",
    ),
    (
        "Grounding DINO Tiny  /  Checkpoint",
        "https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71",
    ),
    (
        "OWLv2 Base Patch16 Ensemble  /  Checkpoint",
        "https://huggingface.co/google/owlv2-base-patch16-ensemble/tree/cfd3195ba4ea9592eec887ded089f4c08eff231d",
    ),
    (
        "CLIPSeg RD64 refined  /  Checkpoint",
        "https://huggingface.co/CIDAS/clipseg-rd64-refined/tree/999e0328d9e10b484360c477313983f9afdd7050",
    ),
    (
        "CLIPSeg  /  Separately trained segmentation model and PhraseCut source",
        "https://arxiv.org/abs/2112.10003",
    ),
]:
    text(36, y, name, 10.2, True, blue, url=src)
    y -= 18.5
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
sheet.save(folder.parent / "overview-111.png")
print(len(reader.pages), "pages", sum(len(t.get("/Annots", [])) for t in reader.pages), "links")
