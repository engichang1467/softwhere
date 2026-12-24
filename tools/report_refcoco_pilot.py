"""Reproduce the public PR 68 CUDA snapshot offline, without weights or predictions.

python -m tools.report_refcoco_pilot --output personal/report68
python -m tools.report_refcoco_pilot --verify personal/report68

If the pilot document advances, pass --source with the original Markdown from
REPORT_COMMIT. Verification rebuilds the entire release with the same rendering
environment. Only printed numbers are available. Intervals are transcribed,
never estimated from the rounded means. No network, W&B or model imports.
"""

import argparse
import csv
import hashlib
import json
import re
from io import BytesIO, StringIO
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


REPORT_COMMIT = "129622197be88a2508ed7be2cde5906f4a9ce914"
REPORT_SHA256 = "6659edbb678c9b3aec64d94ce33b5c7f9e3d01f03d62be0a7757b29e42e513b0"
SOURCE = Path(__file__).resolve().parents[1] / "docs" / "textaware-refcoco-pilot.md"
ARMS = ("A", "C", "X", "B", "D")
SEEDS = (42, 43)
TAGS = tuple(f"{s}-{a}" for s in SEEDS for a in ARMS)
EFFECTS = tuple(f"{s}/{a}-{b}" for a, base in (("C", "A"), ("D", "B"))
                for s in SEEDS for b in (base, "swap"))
SNAPSHOT = "2026-12-24 09:08 EST"
DEV = ("valid_pct", "mean_iou", "matched_pct", "swapped_pct", "raster_matched_pct",
       "raster_swapped_pct", "text_only_pct", "hit_pct", "target_fraction",
       "donor_fraction", "padding_fraction", "jaccard", "margin_nats")
FIT = ("parameters", "peak_gib", "ce_nats", "kl_nats", "clip_pct", "step_s", "images_per_s")
CONTROL = ("x_swap_pp", "c_minus_x_swap_pp", "c_raster_swap_pp")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _number(s):
    return float(s.replace("−", "-").replace(",", "").removesuffix("%").removesuffix(" pp"))


def _table(lines, header, ids, column=0):
    """Read a fixed Markdown table with a unique, ordered sequence of row labels."""
    start, = [i for i, line in enumerate(lines) if line.startswith("| " + header)]
    rows = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        cells = [v.strip().replace("`", "").replace("**", "") for v in line[1:-1].split("|")]
        rows.append((cells.pop(column).split(" (")[0], cells))
    _check([key for key, _ in rows] == list(ids), "Missing, reordered or duplicate table rows")
    return dict(rows)


def _metrics(fields, cells):
    return dict(zip(fields, (_number(v) for cell in cells for v in cell.split(" / ")), strict=True))


def _snapshot(cells):
    progress, ce, kl, gates = cells
    step, end = (int(_number(s)) for s in progress.split(" / "))
    _check(end == 2000 and 128 <= step <= end, "Invalid continuation step")
    status = "complete" if step == end else "queued" if step == 128 else "in progress"
    row = dict(step=step, status=status, ce_nats=None, kl_nats=None,
               gate_128=None, gate_snapshot=None, layer=None)
    if status == "queued":
        _check((ce, kl, gates) == ("—", "—", "queued"), "Unexpected queued metrics")
        return row
    row.update(ce_nats=_number(ce), kl_nats=_number(kl))
    if gates != "—":
        match = re.fullmatch(r"([0-9.]+) → ([0-9.]+) \(L(\d+)\)", gates)
        _check(match, "Invalid gate measurement")
        row.update(gate_128=float(match[1]), gate_snapshot=float(match[2]), layer=int(match[3]))
    return row


def _effects(lines):
    effects = {}
    for key, cells in _table(lines, "Family | Contrast", EFFECTS, 1).items():
        family, delta, ci, adj, planned = cells
        is_mlp = "/C-" in key
        _check(family == ("Primary (contrasts)" if is_mlp else "Secondary (gated_contrasts)"), "Wrong contrast family")
        lo, hi, alo, ahi = (_number(t) for v in (ci, adj) for t in v[1:-1].split(", "))
        effects[key] = dict(family="primary" if is_mlp else "secondary", delta_pp=_number(delta),
                            lo95_pp=lo, hi95_pp=hi, lo9875_pp=alo, hi9875_pp=ahi,
                            planned_images_5pp=int(planned))
    return effects


def _checks(dev, fit, effects, controls, progress):
    """A two-decimal gap can differ by 0.015 pp after three independent roundings."""
    discrepancies = {}

    def reconcile(key, printed, difference):
        gap = round(printed - difference, 6)
        _check(abs(gap) <= .015, f"Inconsistent displayed contrast {key}")
        if gap:
            discrepancies[key] = gap

    for key, row in effects.items():
        seed, pair = key.split("/")
        a, b = pair.split("-")
        own = dev[f"{seed}-{a}"]
        base = own["swapped_pct"] if b == "swap" else dev[f"{seed}-{b}"]["matched_pct"]
        reconcile(key, row["delta_pp"], own["matched_pct"] - base)
        _check(row["lo9875_pp"] <= row["lo95_pp"] <= row["delta_pp"] <= row["hi95_pp"]
               <= row["hi9875_pp"], "Invalid interval nesting")
    for seed, row in controls.items():
        x, c = dev[seed + "-X"], dev[seed + "-C"]
        reconcile(seed + "/X-swap", row["x_swap_pp"], x["matched_pct"] - x["swapped_pct"])
        reconcile(seed + "/C-X", row["c_minus_x_swap_pp"],
                  effects[seed + "/C-swap"]["delta_pp"] - row["x_swap_pp"])
        reconcile(seed + "/C-raster", row["c_raster_swap_pp"],
                  c["raster_matched_pct"] - c["raster_swapped_pct"])
    for tag, r in dev.items():
        _check(all(0 <= r[k] <= (100 if k.endswith("_pct") else 1)
                   for k in DEV if k != "margin_nats"), "Invalid metric range")
        if tag[-1] in "AB":
            _check(r["matched_pct"] == r["swapped_pct"] and r["jaccard"] == 1
                   and r["raster_matched_pct"] == r["raster_swapped_pct"], "Image-only swap changed")
        step, rate = fit[tag]["step_s"], fit[tag]["images_per_s"]
        _check((step - .005) * (rate - .05) <= 256 <= (step + .005) * (rate + .05),
               "Rate inconsistent with rounded update duration")
        _check((progress[tag]["gate_128"] is not None) == (tag[-1] in "BD"), "Wrong gate arm")
    primary = [r for r in effects.values() if r["family"] == "primary"]
    return dict(primary_positive_estimates=sum(r["delta_pp"] > 0 for r in primary),
                primary_positive_lower_bounds=sum(r["lo9875_pp"] > 0 for r in primary),
                secondary_positive_lower_bounds=sum(r["lo9875_pp"] > 0 for r in effects.values()
                                                    if r["family"] == "secondary"),
                completed_fits=sum(r["step"] == 2000 for r in progress.values()),
                printed_minus_rounded_input_differences_pp=discrepancies)


def read_report(source=SOURCE):
    """Project an authenticated, published report onto an aggregate-only schema."""
    source = Path(source)
    _check(source.is_file() and not source.is_symlink() and source.stat().st_size < 100_000,
           "Expected a regular Markdown snapshot")
    raw = source.read_bytes()
    _check(hashlib.sha256(raw).hexdigest() == REPORT_SHA256, "Wrong PR 68 source SHA-256")
    doc = raw.decode()
    lines = doc.splitlines()
    dev = {k: _metrics(DEV, cells) for k, cells in _table(lines, "Arm | Valid", TAGS).items()}
    fit = {k: _metrics(FIT, cells) for k, cells in _table(lines, "Arm | Trainable", TAGS).items()}
    for row in fit.values():
        row["parameters"] = int(row["parameters"])
    effects = _effects(lines)
    controls = {k: _metrics(CONTROL, cells) for k, cells in
                _table(lines, "Seed | `X` swap", ("42", "43")).items()}
    progress = {k: _snapshot(cells) for k, cells in
                _table(lines, "Arm | Current step", TAGS[:5] + TAGS[5:][::-1]).items()}
    checks = _checks(dev, fit, effects, controls, progress)
    hashes = _table(lines, "Arm | Seed 42", "ABCDX")
    checkpoint = {k: hashes[k[-1]][SEEDS.index(int(k[:2]))] for k in TAGS}
    fingerprints = re.findall(r"`([a-f0-9]{64})`", doc)
    _check(len(set(fingerprints)) == len(fingerprints) == 14 and
           set(checkpoint.values()) == set(fingerprints[4:]), "Unexpected digest inventory")
    _check(SNAPSHOT in doc and "6/10" in doc and checks["completed_fits"] == 6, "Wrong snapshot")
    images, pairs, recipients, rows = (int(v.replace(",", "")) for v in re.search(
        r"([\d,]+) paired development images.*?([\d,]+) pairs.*?([\d,]+) recipient expressions.*?"
        r"([\d,]+) scored rows", doc).groups())
    _check(2 * pairs == recipients and recipients * 5 * len(TAGS) == rows, "Wrong scoring count")
    provenance = dict(report_commit=REPORT_COMMIT, report_sha256=REPORT_SHA256,
                      source_url=f"https://github.com/engichang1467/softwhere/blob/{REPORT_COMMIT}/docs/{SOURCE.name}",
                      training_128_ref="8ea75f5", continuation_patch="0940e4a",
                      device="2 × NVIDIA RTX PRO 5000 72GB Blackwell", backend="CUDA 13",
                      reporting_scope="Published rounded aggregates only", snapshot=SNAPSHOT,
                      reported_audit_sha256=fingerprints[0], reported_teacher_sha256=fingerprints[1],
                      reported_selector_sha256=dict(zip(("42", "43"), fingerprints[2:4], strict=True)),
                      reported_checkpoint_sha256=checkpoint, raw_data_verified=False,
                      wandb_readback_verified=False, xprof_available_in_report=False)
    qwen, = re.findall(r"`([a-f0-9]{40})`", doc)
    provenance["reported_qwen_revision"] = qwen
    panel = dict(images=images, pairs=pairs, recipients=recipients, rows=rows, conditions=5,
                 center_pct=4.51, budget=72, update=128, draws=20_000, bootstrap_seed=42,
                 family_size=4, effective_batch=256, horizon=2000, world_size=2,
                 per_gpu_batch=4, accumulation=32, fit_images=15262, fit_pairs=46717,
                 distillation_steps=600, fit_summary_last=32, snapshot_summary_last=50)
    return dict(provenance=provenance, panel=panel, development=dev, training=fit, effects=effects,
                controls=controls, snapshot=progress, checks=checks)


def _differences(dev):
    """Descriptive arithmetic on displayed means. Never substitute these for paired estimates."""
    within = {}
    for tag, r in dev.items():
        within[tag] = dict(matched_minus_swapped_pp=round(r["matched_pct"] - r["swapped_pct"], 2),
                           raster_matched_minus_swapped_pp=round(r["raster_matched_pct"] - r["raster_swapped_pct"], 2),
                           text_minus_matched_pp=round(r["text_only_pct"] - r["matched_pct"], 2),
                           target_minus_donor_pp=round(100 * (r["target_fraction"] - r["donor_fraction"]), 1))
    across = {a: {k.replace("_pct", "_pp"): round(dev["43-" + a][k] - dev["42-" + a][k], 4)
                  for k in DEV} for a in ARMS}
    return within, across


def wandb_summary(data):
    """Flat, finite, W&B-ready scalars. No logging and no interpolation of missing measurements."""
    result = {}
    for group in ("development", "training", "controls", "effects", "snapshot"):
        for key, row in data[group].items():
            for field, value in row.items():
                if type(value) in (int, float):
                    result[f"reported/{group}/{key}/{field}"] = value
    for group in ("checks", "panel"):
        for key, value in data[group].items():
            if type(value) in (int, float):
                result[f"reported/{group}/{key}"] = value
    return result


# Layout in 100-dpi canvas units. All text and all graphic marks are vector in the PDF.
INK, SUB, PALE, RULE = "#132e43", "#465f72", "#f0f5f7", "#d1dfe6"
TEAL, BLUE, AMBER, VIOLET = "#00756d", "#265a9d", "#a34b12", "#6e4b91"
NAMES = {"A": "Image MLP", "C": "Aware MLP", "X": "Donor MLP",
         "B": "Image gated", "D": "Aware gated"}


def _text(ax, x, y, s, size=12, color=INK, bold=False, align="left"):
    ax.text(x, y, s, ha=align, va="center", fontsize=size, color=color,
            fontweight="bold" if bold else "normal", parse_math=False)


def _rect(ax, x, y, w, h, color):
    ax.add_patch(Rectangle((x, y), w, h, fc=color, ec="none", zorder=0))


def _line(ax, x, x2, y, color=RULE, width=1):
    ax.plot([x, x2], [y, y], lw=width, color=color, solid_capstyle="round", zorder=1)


def _page(n, topic, title, subtitle, notes):
    fig = Figure(figsize=(14.4, 9), dpi=100, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1440), ylim=(900, 0))
    ax.set_axis_off()
    _rect(ax, 50, 29, 7, 20, TEAL)
    _text(ax, 70, 39, "TEXTAWARE    /    REFCOCO UNC    /    " + topic, 11, TEAL, True)
    _text(ax, 1390, 39, "K72     •     REPORTED CUDA RESULTS     /     PR 68", 10.5, SUB, True, "right")
    _text(ax, 50, 90, title, 23, INK, True)
    _text(ax, 50, 136, subtitle, 13, SUB)
    _line(ax, 50, 1390, 754)
    for i, note in enumerate(notes):
        _text(ax, 50, 782 + 29*i, note, 11.5, SUB)
    _rect(ax, 0, 847, 1440, 53, INK)
    _text(ax, 50, 873, "SOFTWHERE     /     DINOv2  +  Qwen3-1.7B     •     2 × RTX PRO 5000     •     Public aggregates at 1296221", 10.5, "white")
    _text(ax, 1390, 873, f"{n:02}   /   06", 11, "white", True, "right")
    return ax


def _header(ax, labels, y=183):
    for x, s in labels:
        _text(ax, x, y, s, 10.7, SUB, True, "center")
    _line(ax, 50, 1390, y+21)


def _rows(ax):
    for i, tag in enumerate(TAGS):
        y = 230 + i*48 + 16*(i >= 5)
        if i % 5 in (0, 2, 4):
            _rect(ax, 50, y-23, 1340, 46, PALE)
        if i == 5:
            _line(ax, 50, 1390, y-33)
        color = TEAL if tag[-1] in "ACX" else VIOLET
        _text(ax, 66, y, tag, 12, color, True)
        _text(ax, 137, y, NAMES[tag[-1]], 11.7)
        yield tag, y


def _cells(ax, y, xs, values):
    for x, value in zip(xs, values, strict=True):
        _text(ax, x, y, value, 12, align="center")


def _signed(v):
    return f"{v:+.2f}".replace("-", "−") if v else "0.00"


def _forest(data):
    ax = _page(1, "PAIRED DEVELOPMENT  /  UPDATE 128", "No reliable accuracy gain from matching sites to expressions",
               "Accuracy at box IoU ≥ 0.5, in percentage points. Positive values favor the expression-conditioned model or its matched sites.",
               ["Each image has equal weight across 1,538 images. Thick lines show 95% intervals and thin lines show 98.75% intervals.",
                "Reported bootstrap used 20,000 whole-image draws and four contrasts per connector. Seed estimates share the same images."])
    _header(ax, [(101, "Family"), (211, "Seed"), (321, "Contrast"), (934, "Δ pp"),
                 (1080, "95% interval"), (1282, "98.75% interval")])

    def pos(v):
        return 610 + 37*v

    for i, key in enumerate(EFFECTS):
        r = data["effects"][key]
        y = 234 + i*53 + 23*(i >= 4)
        primary = i < 4
        col = TEAL if primary else VIOLET
        if i % 2 == 0:
            _rect(ax, 50, y-25, 1340, 50, PALE)
        if i == 4:
            _line(ax, 50, 1390, y-38)
        seed, contrast = key.split("/")
        _text(ax, 67, y, "MLP" if primary else "Gated", 12, col, True)
        _cells(ax, y, (211, 321), (seed, contrast.replace("-", " − ")))
        for tail, width in (("9875", 1.6), ("95", 5.5)):
            _line(ax, pos(r["lo"+tail+"_pp"]), pos(r["hi"+tail+"_pp"]), y, col, width)
        ax.scatter(pos(r["delta_pp"]), y, s=68, color=col, edgecolors="white", zorder=3)
        _text(ax, 934, y, _signed(r["delta_pp"]), 13, col, True, "center")
        for x, suffix in ((1080, "95"), (1282, "9875")):
            lo, hi = (_signed(r[k+suffix+"_pp"]) for k in ("lo", "hi"))
            _text(ax, x, y, f"[{lo}, {hi}]", 12, align="center")
    for k in (-5, -2, 0, 2, 5, 7):
        ax.plot([pos(k)]*2, [205, 654], color=SUB if k == 0 else RULE, lw=1, zorder=.5)
        _text(ax, pos(k), 671, str(k).replace("-", "−"), 10, SUB, align="center")
    _text(ax, 52, 717, "PRIMARY    0/4 adjusted lower bounds above zero", 13, TEAL, True)
    _text(ax, 718, 717, "SECONDARY    D beat B in both seeds. Neither swap test passed.", 12, VIOLET, True)
    return ax


def _accuracy(data):
    ax = _page(2, "BOX ACCURACY  /  UPDATE 128", "Text alone scored higher on all four gated checkpoints",
               "Percent correct at IoU ≥ 0.5. Swapping changes the selected sites while the decoder keeps the recipient expression.",
               ["Raster order sorts projected tokens by site. M and S denote matched and swapped. Δ shows the reported paired difference in pp.",
                "Text only also removes the image marker. These comparisons cannot isolate a feed-forward shortcut or the effect of visual attention."])
    _header(ax, [(157, "Seed / arm"), (463, "Accuracy  (%)"), (772, "Matched"), (890, "Swapped"),
                 (1002, "Δ pp"), (1110, "Raster M"), (1225, "Raster S"), (1340, "Text only")])
    for tag, y in _rows(ax):
        d = data["development"][tag]
        vals = [d[k+"_pct"] for k in ("matched", "swapped", "raster_matched", "raster_swapped", "text_only")]
        for dy, v, color in ((-9, vals[0], TEAL), (0, vals[1], BLUE), (9, vals[4], AMBER)):
            _rect(ax, 295, y+dy-3, 26*v, 6, color)
        seed, arm = tag.split("-")
        delta = 0.0  # Image-only invariance was checked against the table above.
        if arm in ("C", "D"):
            delta = data["effects"][f"{seed}/{arm}-swap"]["delta_pp"]
        elif arm == "X":
            delta = data["controls"][seed]["x_swap_pp"]
        _cells(ax, y, (772, 890, 1002, 1110, 1225, 1340),
               [f"{vals[0]:.2f}", f"{vals[1]:.2f}", _signed(delta),
                *(f"{v:.2f}" for v in vals[2:])])
    for x, name, color in ((52, "Matched", TEAL), (183, "Swapped", BLUE), (314, "Text only", AMBER)):
        _rect(ax, x, 725, 18, 7, color)
        _text(ax, x+25, 728, name, 10.5, color, True)
    _text(ax, 530, 728, "Constant center box  4.51%     •     Rounded means can differ from Δ by 0.01 pp.", 11.5, SUB)
    return ax


def _seeds(data):
    ax = _page(3, "SEED DIFFERENCES  /  UPDATE 128", "Box validity and accuracy varied across the two seeds",
               "Matched sites. Each pair shows seed 42 followed by seed 43. The accuracy difference subtracts seed 42 from seed 43.",
               ["Margin is the summed true-box log probability minus the donor-box log probability, in nats. Invalid boxes count as misses.",
                "Control effects use the published contrasts. Different seed fits shared images, so their differences are descriptive."])
    _header(ax, [(150, "Arm"), (363, "Accuracy %"), (566, "Δ pp"), (772, "Valid boxes %"),
                 (1012, "Mean IoU"), (1265, "Margin (nats)")])
    for i, a in enumerate(ARMS):
        y = 236 + i*55
        if i % 2 == 0:
            _rect(ax, 50, y-25, 1340, 50, PALE)
        _text(ax, 67, y, a + "   " + NAMES[a], 12, INK, True)
        r, s = (data["development"][f"{seed}-{a}"] for seed in SEEDS)
        for x, key, precision in ((363, "matched_pct", 2), (772, "valid_pct", 1),
                                  (1012, "mean_iou", 3), (1265, "margin_nats", 3)):
            _text(ax, x, y, f"{r[key]:.{precision}f}   /   {s[key]:.{precision}f}", 12.5, align="center")
        delta = round(s["matched_pct"] - r["matched_pct"], 2)
        _text(ax, 566, y, _signed(delta), 13, TEAL if delta > 0 else AMBER, True, "center")
    _text(ax, 52, 520, "Donor training and presentation order", 16, INK, True)
    _text(ax, 52, 558, "X trained with the other expression at the selector. Each swap effect is matched minus swapped accuracy.", 12, SUB)
    _header(ax, [(110, "Seed"), (390, "X swap  (pp)"), (795, "C swap − X swap  (pp)"), (1210, "C raster swap  (pp)")], y=603)
    for i, seed in enumerate(SEEDS):
        r = data["controls"][str(seed)]
        _cells(ax, 654 + i*48, (110, 390, 795, 1210), (seed, *(_signed(r[k]) for k in CONTROL)))
    return ax


def _geometry(data):
    ax = _page(4, "GEOMETRY  /  UPDATE 128", "High box-hit rates coexisted with low grounding accuracy",
               "A hit requires one selected patch center inside the target box. Target, donor and padding are percentages of the 72 selected sites.",
               ["The source classifies all paired recipients as large using bounding-box area ≥ 96² pixels. Boxes can include background and overlap.",
                "Jaccard is intersection divided by union across the two layouts. Its complement cannot give the fraction of 72 sites replaced."])
    _header(ax, [(157, "Seed / arm"), (343, "Hit %"), (531, "Site share  (%)"), (804, "Target %"),
                 (940, "Donor %"), (1064, "Δ pp"), (1193, "Padding %"), (1335, "Jaccard")])
    for tag, y in _rows(ax):
        r = data["development"][tag]
        t, d, p = (r[k+"_fraction"]*100 for k in ("target", "donor", "padding"))
        for offset, v, color in ((-7, t, TEAL), (7, d, BLUE)):
            _rect(ax, 435, y+offset-5, 9*v, 10, color)
        _cells(ax, y, (343, 804, 940, 1064, 1193, 1335), (
            f'{r["hit_pct"]:.1f}', f"{t:.1f}", f"{d:.1f}", f"{t-d:+.1f}",
            f"{p:.1f}", f'{r["jaccard"]:.3f}'))
    _text(ax, 52, 727, "Target share", 11, TEAL, True)
    _text(ax, 186, 727, "Donor share", 11, BLUE, True)
    _text(ax, 435, 727, "Δ = target − donor. D selected 12.5% padding on seed 43 and 1.1% on seed 42.", 11.5, SUB)
    return ax


def _training(data):
    ax = _page(5, "TRAINING  /  UPDATE 128", "Gated models clipped gradients on 99.2% of updates",
               "Two GPUs, four examples per GPU, 32 accumulation steps. CE and spatial KL are averages over updates 97–128.",
               ["Clip rate covers updates 1–128. Step time is the median over updates 6–128. The reported peak GPU allocation is in GiB.",
                "Throughput describes training at effective batch 256. No batch-one inference times or accelerator profiles appear in this snapshot."])
    _header(ax, [(157, "Seed / arm"), (359, "Parameters"), (515, "CE (nats)"), (646, "KL (nats)"),
                 (841, "Clipped (%)"), (1043, "Peak GiB"), (1180, "Step (s)"), (1325, "Images/s")])
    for tag, y in _rows(ax):
        r = data["training"][tag]
        _cells(ax, y, (359, 515, 646, 936, 1043, 1180, 1325),
               (f'{r["parameters"]:,d}', f'{r["ce_nats"]:.4f}', f'{r["kl_nats"]:.4f}',
                f'{r["clip_pct"]:.1f}', f'{r["peak_gib"]:.2f}', f'{r["step_s"]:.2f}',
                f'{r["images_per_s"]:.1f}'))
        _rect(ax, 734, y-6, 148, 12, RULE)
        _rect(ax, 734, y-6, 1.48*r["clip_pct"], 12, VIOLET if tag[-1] in "BD" else TEAL)
    _text(ax, 52, 727, "Image-only A and B use fewer trainable parameters than their expression-conditioned counterparts C and D.", 11.5, SUB)
    return ax


def _progress(data):
    ax = _page(6, "TRAINING SNAPSHOT  /  24 DEC 2026, 09:08 EST", "Six fits had reached 2,000 updates at the reporting cutoff",
               "Training only. The source has no update-2,000 development scores. CE and KL cover the last 50 updates at each listed step.",
               ["Gate columns show maximum absolute tanh values at update 128 and at the snapshot. A dash denotes unavailable or inapplicable data.",
                "FP32 master weights began after update 128. Training continued at the same time, so these observations cannot isolate a precision effect."])
    _header(ax, [(157, "Seed / arm"), (460, "Updates  /  2,000"), (698, "Status"),
                 (849, "CE (nats)"), (976, "KL (nats)"), (1116, "Gate at 128"),
                 (1250, "At cutoff"), (1356, "Layer")])
    for tag, y in _rows(ax):
        r = data["snapshot"][tag]
        col = {"complete": TEAL, "in progress": AMBER, "queued": SUB}[r["status"]]
        _rect(ax, 300, y-6, 239, 12, RULE)
        _rect(ax, 300, y-6, 239*r["step"]/2000, 12, col)
        _text(ax, 607, y, f'{r["step"]:,}', 12, INK, True, "right")
        _text(ax, 698, y, r["status"], 11, col, True, "center")
        vals = ["—" if r[k] is None else f"{r[k]:.4f}" for k in ("ce_nats", "kl_nats", "gate_128", "gate_snapshot")]
        _cells(ax, y, (849, 976, 1116, 1250, 1356), (*vals, r["layer"] or "—"))
    _text(ax, 52, 727, "Seed 42 training CE crossed over for C versus A. D was already below B at update 128. The averaging windows differ.", 11.5, SUB)
    return ax


PAGES = (
    ("01-contrasts", _forest, "Eight paired accuracy contrasts with nominal and adjusted intervals"),
    ("02-accuracy", _accuracy, "Matched, swapped, raster and text-only box accuracy by seed and arm"),
    ("03-seeds", _seeds, "Seed differences in validity, IoU and margins, with donor and raster controls"),
    ("04-geometry", _geometry, "Target hits, target and donor site shares, padding and set overlap"),
    ("05-training", _training, "Update-128 training losses, clipping rates, memory use and throughput"),
    ("06-progress", _progress, "Reported progress toward 2,000 updates at the December 24 cutoff"),
)


def _figures(data):
    pages, pdf = {}, BytesIO()
    settings = {k: v for k, v in mpl.rcParamsDefault.items() if k != "backend"}
    settings.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "text.usetex": False})
    meta = {"Title": "RefCOCO UNC | Reported CUDA development pilot at update 128",
            "Creator": "SoftWhere TextAware", "CreationDate": None, "ModDate": None}
    with mpl.rc_context(settings), PdfPages(pdf, metadata=meta) as book:
        for name, draw, _ in PAGES:
            ax = draw(data)
            fig = ax.figure
            fig.canvas.draw()
            boxes = []
            for label in ax.texts:
                box = label.get_window_extent(fig.canvas.get_renderer())
                _check(fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max), f"Clipped text in {name}")
                _check(not any(box.overlaps(b) for b in boxes), f"Overlapping labels in {name}")
                boxes.append(box)
            buf = BytesIO()
            fig.savefig(buf, format="png", dpi=150, metadata={"Software": "SoftWhere TextAware"})
            pages[name + ".png"] = buf.getvalue()
            book.savefig(fig)
            fig.clear()
    pages["refcoco-pilot.pdf"] = pdf.getvalue()
    return pages


def _json(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _csv(label, rows):
    stream = StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow([label, *next(iter(rows.values()))])
    for key, row in rows.items():
        writer.writerow([key, *row.values()])
    return stream.getvalue().encode()


def _bundle(source):
    data = read_report(source)
    files = _figures(data)
    files["reported.json"] = _json(data)
    files["wandb_summary.json"] = _json(wandb_summary(data))
    for key in ("development", "training", "effects", "controls", "snapshot"):
        label = {"effects": "contrast", "controls": "seed"}.get(key, "seed_arm")
        files[key + ".csv"] = _csv(label, data[key])
    within, across = _differences(data["development"])
    files["within-arm.csv"] = _csv("seed_arm", within)
    files["seed43-minus-42.csv"] = _csv("arm", across)
    files["README.md"] = f"""# RefCOCO UNC K72 • PR 68 CUDA snapshot

These pages reproduce the [published tables]({data["provenance"]["source_url"]}).
Only update 128 has paired development outcomes. At the December 24 cutoff,
six of ten fits had finished training. Official validation and tests were
reported sealed. No model, original checkpoint, private prediction, W&B run
or XProf trace was accessed to build these figures.

## Reading the tables

- A and B select from the image alone. C and D use the recipient expression.
  A, C and X use an MLP. B and D use gated cross-attention. X used the donor
  expression for training and the recipient for matched evaluation.
- Development means weight images equally after averaging recipients within
  each image. The 506,800 records span ten checkpoints and five conditions.
  There are 1,538 images, 5,068 pairs and 10,136 recipient expressions.
- effects.csv preserves the published deltas and two-sided intervals in
  percentage points. Each connector has four tests. Planning counts are
  estimates for a five-point effect per contrast. No bootstrap was repeated.
  controls.csv preserves the reported donor and raster contrasts.
- The two difference CSVs use displayed means. Percentages become percentage
  points when subtracted. Fraction differences retain fraction units unless
  marked pp. Five comparisons differ by 0.01 pp after rounding. The signed
  discrepancies in reported.json subtract reconstructed from reported values.
- The first training table covers 128 updates. The snapshot uses last-50
  training means at each recorded step. Blank fields mean unavailable or
  inapplicable. The first and second phases used different precision recipes.
  The documentation reports source revisions, without verifying local changes.

## Interpretation and transcription checks

One primary estimate was positive (43/C-swap, +0.13 pp). Zero of four
adjusted lower bounds were positive. Both gated D-minus-B estimates favored D.
Neither gated swap interval excluded zero. Text-only performance suggests a
possible shortcut, but the text-only prompt also removes the image marker.
The adapter's causal contribution remains unresolved. The table gives
text-only accuracy, which alone cannot verify the separate claim about
invalid text-only boxes. A decode reaching its token limit may include
a natural stop on the last token.

A high one-site box hit rate does not demonstrate usable spatial evidence.
For individual equal-size layouts the replaced fraction is (1−J)/(1+J).
The published mean Jaccard J cannot recover the average replaced fraction.

Seed 42 CE changed ordering only for C versus A. D was already below B at 128
(1.3381 versus 1.3467). Later gate values cannot isolate a precision effect
without a matched continuation. No update-2,000 localization metric is inferred.

## Reproduction

Use the same rendering environment and the Markdown at revision {REPORT_COMMIT}.
Run `python -m tools.report_refcoco_pilot --output NEW` from the checkout
containing the renderer. If the document has changed, provide the original via
`--source SNAPSHOT`. Use `--verify NEW` to rebuild in memory and compare every
byte. File hashes cover all exports except SHA256SUMS itself. The digest
inventory authenticates the Markdown and identifies the reported inputs.
The original input files have not been independently rehashed.

wandb_summary.json contains offline scalar values for an aggregate report.
No upload or original-run verification is implied. Each PNG is also one PDF
page, in manifest order.
""".encode()
    files["manifest.json"] = _json(dict(
        source_sha256=REPORT_SHA256, report_commit=REPORT_COMMIT,
        renderer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        matplotlib=mpl.__version__, pages=[dict(file=name+".png", alt=alt) for name, _, alt in PAGES],
        pdf="refcoco-pilot.pdf", evidence="reported CUDA aggregates", evaluation_update=128,
        snapshot=SNAPSHOT, decision="hold", checks=data["checks"]))
    files["SHA256SUMS"] = "".join(f"{hashlib.sha256(files[name]).hexdigest()}  {name}\n"
                                  for name in sorted(files)).encode()
    return files


def _folder(path):
    _check(path is not None and str(path).strip(), "Expected a nonempty directory")
    path = Path(path)
    _check(path.name and ".." not in path.parts and not any(p.is_symlink() for p in (path, *path.parents)),
           "Expected a real directory without symlinks")
    return path


def render(output, *, source=SOURCE):
    """Create the complete publication in a new directory, refusing existing targets."""
    output = _folder(output)
    if output.exists():
        raise FileExistsError("Use a fresh report directory")
    files = _bundle(source)
    output.mkdir(parents=True, exist_ok=False)
    for name, blob in files.items():
        with (output / name).open("xb") as stream:
            stream.write(blob)
    return hashlib.sha256(files["SHA256SUMS"]).hexdigest()


def verify(output, *, source=SOURCE):
    """Reconstruct from the pinned source. Never trust a regenerated checksum list."""
    output = _folder(output)
    files = _bundle(source)
    _check(output.is_dir() and {p.name for p in output.iterdir()} == files.keys(), "Wrong export inventory")
    for name, blob in files.items():
        path = output / name
        _check(not path.is_symlink() and path.is_file() and path.stat().st_size == len(blob)
               and path.read_bytes() == blob, f"Changed output {name}")
    return hashlib.sha256(files["SHA256SUMS"]).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", type=Path, default=SOURCE)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path)
    action.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    digest = (verify(args.verify, source=args.source) if args.verify is not None
              else render(args.output, source=args.source))
    print(json.dumps(dict(status="verified" if args.verify is not None else "created", pages=len(PAGES),
                          sha256sums_sha256=digest, source_sha256=REPORT_SHA256)))


if __name__ == "__main__":
    main()
