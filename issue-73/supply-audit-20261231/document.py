"""PR 118 supply and provenance audit. No case records, credentials or image dependencies."""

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


D = data("supply")
O = D["openimages"]
A, F = O["all"], O["frozen"]
N, U = D["nutb"], D["nutb_upper"]
P = D["paco"]

images = sorted(folder.glob("0[1-8]-*.png"))
assert len(images) == 8
root = "https://github.com/engichang1467/softwhere"
commit = "291754fd50369565dae49ff5f81f84428b5a2ea5"
base = folder / "dataset-supply.pdf"
C = canvas.Canvas(str(base), pagesize=(640, 825), pageCompression=1, invariant=1)
C.setTitle("SoftWhere | Can 15,115 independent photos be sourced?")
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
        (120, "Registration", "/issues/73#issuecomment-8249572650"),
        (220, "Prior study", "/pull/117#issuecomment-8249155800"),
        (350, "PR #118", "/pull/118"),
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
text(36, 742, "Can we source 15,115 eligible photos?", 26, True)
text(36, 709, "PR #118    /    Dataset supply and provenance    /    31 December 2026", 12, True, teal)
y = para(
    667,
    "Keep the instance-evidence study on hold. Open Images has no unused author slots under the frozen vocabulary. Every technical COCO and LVIS candidate is on the historical exclusion list. Other releases cannot currently document the remaining conditions. No photograph was admitted.",
    13,
)
y = note(y - 11, "What the next study would test")
y = para(
    y,
    "PR #117 asks whether spatial evidence inside competing predicted regions can improve paired assignment relative to a single peak without increasing shared errors. The sealed records lack dense fields. An independent study would need a fresh calibration panel and a separate validation panel.",
)
y = table(
    y - 6,
    ["Panel", "Photos", "Model requests", "Unique FP32 fields"],
    [
        ["Calibration", "4,615", "27,738", "4.26 GiB"],
        ["Validation", "10,500", "63,048", "9.69 GiB"],
        ["Combined", "15,115", "90,786", "13.95 GiB"],
    ],
    [142, 102, 150, 168],
)
y = note(y - 7, "What the audit establishes")
y = para(
    y,
    "One unit is a photograph with two assigned targets. Each needs same-class disjoint masks, distinct stable colors, a compatible owner, independent identity and source clearance. Two masks, two expressions or two dataset releases cannot make two independent photos.",
)
y = para(
    y,
    "All five AI agents recommended retaining the hold. The counts constrain this design under the registered rules. They leave the readout hypothesis and true pixel-level yield unresolved. No protected panel was opened. No RGB or mask raster was read, and no training or inference was run.",
)
y = note(y, "Reading guide")
y = para(
    y,
    "Pages 2-4 cover the shortfall and owner exclusions. Pages 5-7 examine shared sources, attributes and missing records. Pages 8-9 cover checkpoint exposure and recruitment. Pages 10-12 give the decision, controls and linked sources.",
)
end(y)

y = chart(1)
y = note(y, "Three different measurements")
y = table(
    y,
    ["Question", "Answer under the audit"],
    [
        ["Do any technical records exist?", "Yes. Open Images has 28,069 within the frozen labels."],
        ["Can fresh authors fill the panels?", "No. Even all labels leave at most 5,700 slots."],
        ["How many were admitted?", "Zero. Pixel and rights checks remain outstanding."],
    ],
    [214, 348],
)
y = para(
    y,
    "A necessary metadata screen can rule a source out. A large candidate count cannot rule one in. The expanded label set would change the population and still cover only 37.7% of the requirement with perfect downstream retention. The supplementary ceiling is 21.6%.",
)
y = note(y, "Why keep the target fixed?")
y = para(
    y,
    "The reference 80.89% joint power floor assumes the PR #117 effects and nuisance rates, including a 2 percentage point gain in useful approvals and a 0.5 point decrease in shared errors. It is conditional on recruiting the panels and preserving the design assumptions. Recruitment probability is a separate calculation. Reducing sample size or allowing repeated owners would need a new design.",
)
end(y)

y = chart(2)
y = note(y, "The denominator changes at each step")
y = para(
    y,
    "Across all 350 labels, 1,386,771 photo-category groups contain 260,855 groups with exactly two records. These represent 230,678 photos. The frozen vocabulary has 103,759 groups with exactly two records in 93,942 photos. Counting before filtering prevents a weak third object from creating a new pair.",
)
y = para(
    y,
    "Both records need distinct mask references, nonempty clicks, predicted IoU of at least 0.80 and a valid box at least 10% of the frame in each dimension. Overlapping input rectangles remain allowed. Grouping is by annotated class. Two recorded masks do not prove there were only two physical instances.",
)
y = note(y, "Provenance and orientation")
y = para(
    y,
    "The source record must indicate training, the prior CC BY 2.0 code, zero rotation, a parseable Flickr landing page, digest, named credit and owner profile. Of the 59,252 technical all-label photos, 8,285 fail this combined check. Orientation flags affect 8,180. Flags may overlap. The historical identity list removes another 126 from the attributed set.",
)
end(y)

y = chart(3)
y = note(y, "Exclusions apply to the complete historical frames")
y = para(
    y,
    "The original PR #111 rule regenerated 3,314 entries. PR #115 regenerated another 5,740 in order. Their earlier commitments matched. All 9,054 stay retired, including unused and unsuccessful cases. The source identity union separately reconciles 134,141 Visual Genome and Flickr30k entries with 118,287 COCO originals, including an overlap of 49,113.",
)
y = para(
    y,
    "The graph connects original photo IDs and exact digests before filtering. It propagates exclusions through linked records and quarantines metadata conflicts. Maximum author-to-component matching equals the distinct-owner bound, with a vertex-cover check. A second SQL count agrees at every central step. An uploader account remains a proxy for a photographer.",
)
y = note(y, "Supplementary history sensitivity")
y = para(
    y,
    "Five earlier Issue #86 credit inventories supplied 27,388 distinct credit triples for the private exclusion check. This removes 4,980 of 9,825 remaining all-label records and leaves 3,264 slots. No identity, per-inventory intersection or case record appears in the release. Perceptual independence is untested.",
)
end(y)

y = chart(4)
y = note(y, "Count the upstream photograph once")
y = table(
    y,
    ["Training source", "Photos", "Exactly two", "Box + polygon", "After flags"],
    [
        ["COCO train2017", "118,287", "42,971", "20,520", "20,520"],
        ["LVIS v1", "100,170", "47,576", "14,939", "14,447"],
        ["PACO-LVIS", "45,790", "12,701", "3,188", "3,085"],
    ],
    [153, 90, 105, 116, 98],
)
y = para(
    y,
    "Every LVIS and PACO training photo in these files matched the COCO training registry. A match requires ID, dimensions, source split, license code and Flickr identity. A valid object needs a noncrowd polygon record, a valid box at least 10% on each side, and reported area of at least 1%. LVIS category flags exclude non-exhaustive records. Exact names omit synonyms.",
)
y = para(
    y,
    "The all-label union contains 4,212 photos with the historical attribution code. A static Flickr URL identifies a photo and cannot establish authorship. All 26,426 originals are listed, regardless of rights. The conservative ledger is an exclusion rule. It does not prove an individual model saw those photos.",
)
end(y)
y = chart(5)
y = note(y, "The paired question cannot be answered with these labels")
y = para(
    y,
    "A prespecified supplement examined whole-object training annotations in PACO-LVIS. Of 612,188 records, 217,117 describe whole objects. Across those records, 47,980 have a known single dominant color ID, 4,976 have a known flag and no such ID, and 164,161 are unknown with no ID.",
)
y = para(
    y,
    "Of the 14,407 same-class pairs, 9,141 have one recorded single-color tag and 5,266 have none. No pair has two. Thus even the looser pre-geometry test has no comparable pair. Dropping the unknown partner, treating it as a mismatch or inferring color from class would change the question.",
)
y = note(y, "How a usable record would be treated")
y = para(
    y,
    "Ignore the catch-all color and collapse light and dark variants before comparing the two color families. Even distinct recorded colors would still require the frozen center and mask plurality tests. The registered center and mask thresholds are 35% and 30% respectively. PACO remains nested within LVIS and adds no photos.",
)
end(y)

y = chart(6)
y = note(y, "Two representations, one underlying family")
y = para(
    y,
    "The COCO parent registry contains 118,287 training and 123,403 unlabeled photos. The B projection has 241,602 distinct ID and dimension matches. For 175,997 entries its license number differs from the registry. This flags a metadata discrepancy. It does not resolve the legal status of the image.",
)
y = para(
    y,
    "After requiring equal codes, 155 photos have two documented noncrowd areas of at least 1%. Just 92 lie outside the source ledger. None of those carry the required attribution code. Ignoring code disagreements yields 567 area-supported photos, 312 outside the ledger and 53 with that code. They lack the remaining provenance and visual checks.",
)
y = note(y, "Objects365 requires a separate decision")
y = para(
    y,
    "Only 34,356 extension records link by ID and source filename. Their 181,486 thing segments lack crowd flags. A further 68,654 image records lack IDs. Among the unlinked annotations, 26,592 have a nominal pair. No row-order matching was used. Source authors, rights and detector-training overlap remain unresolved.",
)
end(y)

y = chart(7)
y = note(y, "Trace the checkpoint, then the source")
y = para(
    y,
    "The conversion record for Grounding DINO Tiny maps to the Swin-T OGC checkpoint. Its recipe lists Objects365, GoldG and Cap4M. Claims for larger variants cannot be transferred to Tiny. GoldG links this family to Flickr30k Entities and Visual Genome. The Objects365 subset used in the extension needs specific overlap checks.",
)
y = para(
    y,
    "OWLv2's B/16 ensemble includes LVIS-base tuning. The self-training paper describes WebLI and an OWL-ViT teacher. A curated vocabulary can expose class names without establishing training-photo membership. Indirect teacher exposure, direct supervision and exact records are different evidence.",
)
y = note(y, "What remains unknown")
y = para(
    y,
    "CLIPSeg's refined decoder is associated with the PhraseCut training family. PhraseCut derives from Visual Genome. CLIP and web pretraining leave incomplete image-level histories. A directly overlapping source could at most support explicitly labeled in-domain feasibility. A source change alone cannot support an unseen-data claim.",
)
end(y)

y = chart(8)
y = note(y, "Expected supply and recruitment assurance")
y = table(
    y,
    ["Yield", "Mean target", "Calibration", "Validation", "Panel sum"],
    [
        [
            lab,
            f"{r['expectation']:,}",
            f"{r['calibration']:,}",
            f"{r['validation']:,}",
            f"{r['calibration'] + r['validation']:,}",
        ]
        for lab, r in zip(
            ["5%", "10%", "654 / 5,740", "15%", "20%", "30%"], D["planning"], strict=True
        )
    ],
    [110, 116, 112, 112, 112],
)
y = para(
    y,
    "The mean target is the ceiling of 15,115 divided by yield. For each separate panel, choose the smallest candidate count with binomial probability of filling the panel at least 0.975. Each choice passed the preceding-integer check and a negative-binomial quantile cross-check.",
    10.4,
)
y = para(
    y,
    "The union bound needs no independence between panels. The binomial model assumes independent, constant-yield trials within each. Repeated owners, distribution shifts and clustered failures can break that assumption. Never reapply this yield to a screened pool.",
    10.4,
)
end(y)

page(10)
text(36, 740, "Which sources could change this decision?", 22, True)
y = para(
    706,
    "The audit separates a measured shortage from a missing record. A documentation review is a triage step only. No uncounted source has been assigned a numerical yield or combined with a different population.",
)
for heading, body in [
    (
        "COCONut-B and its two training exports",
        "The parquet projection read only training metadata columns. Of 1,893,325 thing segments, 1,794,276 lack reported area. The alternate JSON lists 235,665 image entries and 241,602 annotations. There are 6,024 annotation-only and 87 image-only keys, leaving 235,578 joins. Of these, 149,929 also agree on the upstream code. Their 52,772 pair proxies have no usable pair areas. The two code-filtered proxy sets differ on 31,234 IDs. Never pool these exports or add the nested S release.",
    ),
    (
        "Referring-expression datasets",
        "RefCOCO variants reuse COCO photos. RefCLEF uses a different source but remains subject to protected-panel rules and prior assignments. No protected file was opened. Visual Genome, PhraseCut and related derivatives share provenance with earlier work and checkpoint families. PR #108 remains evidence for a separate pilot only.",
    ),
    (
        "Other segmentation and detection releases",
        "ADE20K has prior project use. A fresh split and image-level rights remain unresolved. Standard Objects365 boxes alone lack reference masks. PACO-Ego4D video frames require scene and contributor grouping. SA-1B automatic masks lack the necessary independent class and color evidence. EntitySeg would need an owner and provenance audit, category mapping and a separate rights decision.",
    ),
    (
        "Evidence that could reopen acquisition",
        "Seek a documented, rights-cleared contributor registry with original IDs, separate credits and two named instance masks per candidate. Require linkage across retired and protected sources, a lawful processing and retention plan and evidence of enough distinct contributors. A new source requires a separate outcome-blind yield pilot before a confirmatory draw.",
    ),
    (
        "If independent supply remains insufficient",
        "Preserve the negative feasibility result. A smaller descriptive pilot or a clustered author design would need a new estimand, dependence model, power assessment and registration. Neither can substitute for this confirmatory design.",
    ),
]:
    y = note(y - 4, heading)
    y = para(y, body, 10.3)
end(y)

page(11)
text(36, 740, "What we verified and what stays paused", 22, True)
y = note(700, "Reproducibility")
y = para(
    y,
    "The registration preceded counting. Both pinned runs produced byte-identical aggregate exports. A separate DuckDB query replicated each Open Images decision count. Alternative grouping and polygon logic confirmed the central COCO, LVIS and PACO numbers. A second segment counter confirmed both COCONut-B views and the linked extension. The release includes the checks and 18 source digests.",
)
y = para(
    y,
    "The cloud host ran Python 3.12.16 with NumPy 2.5.5, SciPy 1.18.1, PyArrow 26.0.1 and DuckDB 2.0.1. Census computation used a network-isolated CPU process. The 226 focused tests include all 512 three-by-three bipartite graphs. Source details remain private. The public CSV tables and figures require only aggregate data.",
)
y = note(y - 3, "Recovery and exclusions")
y = para(
    y,
    "The first pass stopped on an absent derivative license table. Codes were checked against parent registries. A second pass found nonuniform Objects365 keys and isolated unjoinable records. The SQL reader required explicit CSV quote handling. Both final runs retained the original pins. No failed or unlinked result was substituted for an observation.",
)
y = note(y - 3, "Conditional resource envelope")
y = para(
    y,
    "Each eligible photo would require two queries for each of three models. Add 16 repeats per model in each panel. Storing 30,230 unique CLIPSeg fields of 352 by 352 FP32 values requires 13.95 GiB before overhead. PR #115 used 803 seconds for 3,972 requests including startup and locking, and 263 seconds for screening 5,740 candidates.",
)
y = para(
    y,
    "Linear extrapolation gives 5.10 hours for inference and locking and 1.72 hours to screen 135,436 candidates on the historical host. These are scenario estimates. They exclude sourcing, annotation, permissions, transfer, deduplication, retries, storage overhead and processor changes. The audit does not authorize future compute or enrollment.",
)
y = note(y - 3, "Release and scope")
y = para(
    y,
    "No raw image, mask, individual identifier, expression, model result or credential is included. Source metadata remains private on the audit host through verification, no later than VM teardown. Reader replay, Issues #80, #76 and #77, scientific scoring, training and production changes remain paused.",
)
end(y)

page(12)
text(36, 740, "Sources and reproducible checks", 23, True)
y = para(
    709,
    "Links open the public evidence. The accompanying sources.csv records file-level hashes and training-release locations. Public aggregate checks run without the protected exclusion histories.",
)
for title, url in [
    (
        "Open Images V7  /  training splits and licenses",
        "https://storage.googleapis.com/openimages/web/download_v7.html",
    ),
    ("MS COCO  /  annotation and image terms", "https://cocodataset.org/dataset/termsofuse.htm"),
    ("LVIS  /  relationship to COCO and federated annotations", "https://www.lvisdataset.org/dataset"),
    (
        "PACO  /  whole objects, parts and attributes",
        "https://github.com/facebookresearch/paco/blob/main/docs/PACO_DATASET.md",
    ),
    (
        "COCONut  /  training splits and parent sources",
        "https://github.com/bytedance/coconut_cvpr2024/blob/main/preparing_datasets.md",
    ),
    (
        "COCONut-B  /  alternate publisher export",
        "https://www.kaggle.com/datasets/xueqingdeng/coconut",
    ),
    ("Objects365  /  dataset terms", "https://www.objects365.org/download.html"),
    (
        "Grounding DINO Tiny  /  checkpoint conversion",
        "https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/grounding_dino/convert_grounding_dino_to_hf.py",
    ),
    ("Grounding DINO  /  pretraining data", "https://arxiv.org/abs/2303.05499"),
    (
        "OWLv2  /  ensemble configuration",
        "https://github.com/google-research/scenic/blob/main/scenic/projects/owl_vit/configs/owl_v2_clip_b16.py",
    ),
    ("OWLv2  /  teacher and label spaces", "https://arxiv.org/abs/2306.09683"),
    (
        "CLIPSeg  /  training configuration",
        "https://github.com/timojl/clipseg/blob/master/experiments/phrasecut.yaml",
    ),
    ("PhraseCut  /  Visual Genome lineage", "https://github.com/ChenyunWu/PhraseCutDataset"),
    ("PR #115  /  historical screening and performance", root + "/pull/115#issuecomment-8247728133"),
    ("PR #118  /  supplemental PACO specification", root + "/pull/118#issuecomment-8249663078"),
    (
        "Registration commit",
        root + "/blob/38e9d6c447c7e18b7e611c5a4e259271c27065aa/docs/research/pr118-supply-audit.md",
    ),
    (
        "Shared provenance and recruitment checks",
        root + "/blob/" + commit + "/tools/supply_provenance.py",
    ),
    ("Open Images counts", root + "/blob/" + commit + "/tools/supply_openimages.py"),
    ("COCO-family training counts", root + "/blob/" + commit + "/tools/supply_coco.py"),
]:
    text(36, y, title, 10.4, True, blue, url=url)
    y -= 21
y = note(y - 6, "Independent reproduction")
y = para(
    y,
    "Check SHA256SUMS. Run tables.py and verify_aggregates.py beside supply.json, then figures.py and document.py to redraw the report. Full source counts require authorized private exclusions and the exact registered training metadata. See the PR for commands and caveats.",
    10.6,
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
sheet.save(folder.parent / "overview-118.png")
print(len(reader.pages), "pages", sum(len(t.get("/Annots", [])) for t in reader.pages), "links")
