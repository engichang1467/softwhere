"""Make the exploratory TextAware localized replay gallery from aggregates.

Pass --stats (color.json and relation.json), --output (a fresh directory) and
either --fits (six localized run folders) or --public-fits (one JSON file
containing export_public_fits(fits)). Only the former checks individual steps.
The plots use only fixed labels and numeric aggregates, never JSON strings.
Optional color metadata label_priors contains distinct and most_common_count
over the 128 normalized reference answers. No label identities are needed.
"""

import argparse
from io import BytesIO
import json
import math
from pathlib import Path
from statistics import fmean, median
from sys import float_info

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

SEEDS = (42, 43)
ARMS = ("A", "C", "LA", "LC", "LX")
AWARE = ("C", "LC", "LX")
LOCAL = ("LA", "LC", "LX")
METRICS = ("target_recall", "answer_accuracy")
PROBES = (1, 32, 64, 96, 128)
INK, GRAY, LIGHT, FAINT = "#162c41", "#486074", "#dce5eb", "#f3f7f9"
BLUE, TEAL, AMBER, PLUM = "#2857a4", "#00766d", "#ae4a19", "#78529e"
ARM_COLOR = {"A": GRAY, "C": PLUM, "LA": BLUE, "LC": TEAL, "LX": AMBER}
MODE = {"image_only": "Image", "matched": "Own", "swapped": "Swap",
        "dense": "Dense", "question_only": "Text only"}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _finite(x):
    try:
        return type(x) in (int, float) and math.isfinite(x)
    except OverflowError:
        return False


def _read(obj):
    def unique(items):
        result = dict(items)
        _require(len(items) == len(result), "Duplicate field")
        return result
    return json.loads(obj, object_pairs_hook=unique)


def _condition(r, seed, arm, mode=None):
    if mode is None:
        mode = "matched" if arm in AWARE else "image_only"
    k = {"dense": 1369, "question_only": 0}.get(mode, 72)
    return r["conditions"][f"{seed}/{arm}/{k}/{mode}"]


def _rows():
    for arm in ARMS:
        modes = ("matched", "swapped") if arm in AWARE else ("image_only",)
        for mode in (*modes, "dense", "question_only"):
            yield arm, mode


def _effect(r, seed, pair, metric, *, adjusted=False):
    key = f"{seed}/72/{pair}"
    if metric in METRICS:
        entry = r["contrasts"][key+"/"+metric]
    else:
        entry = r["comparisons"][key][metric]
    lo, hi = entry["bonferroni_95" if adjusted else "nominal_95"]
    mid = entry["difference"]
    _require(all(_finite(x) for x in (mid, lo, hi)) and lo <= hi, "Invalid interval")
    scale = 100 if metric in METRICS else 1
    return tuple(scale*x for x in (mid, lo, hi))


def _check_panel(r, n):
    _require("panel" not in r or r["panel"] == ("color" if n == 64 else "relation"), "Wrong panel tag")
    _require(r["status"] == "exploratory" and r["split"] == "development"
             and r["dense"] is True and r["full_schedule"] is False and r["primary"] == "mlp"
             and r["seeds"] == [42, 43] and r["image_count"] == n and r["budgets"] == [72],
             "Unexpected study scope")
    primary = {f"{s}/72/{p}/{m}" for s in SEEDS for p in ("LC-LA", "LC-swap") for m in METRICS}
    _require(r["draws"] == 20_000 and r["bootstrap_seed"] == 42 and r["family_size"] == 8
             and {k for k, v in r["contrasts"].items() if v["primary"]} == primary, "Wrong paired design")
    q = 2*n
    for seed in SEEDS:
        for arm, mode in _rows():
            cell = _condition(r, seed, arm, mode)
            _require(cell["questions"] == q and ("target_recall" in cell) == (mode != "question_only"),
                     "Wrong question count or text-only target")
            for field in (*METRICS, "blank_rate", "normalized_blank_rate"):
                if field == "target_recall" and mode == "question_only":
                    continue
                v = cell[field]
                _require(_finite(v) and 0 <= v <= 1 and math.isclose(v*q, round(v*q)), "Invalid rate")
            _require(cell["blank_rate"] <= cell["normalized_blank_rate"]
                     and (mode != "dense" or cell["target_recall"] == 1), "Inconsistent control")
            for m in ("reference_logp", "reference_logp_per_token"):
                _require(_finite(cell[m]) and cell[m] <= 0, "Invalid reference log probability")
        for arm in AWARE:
            sel = r["selection"][f"{seed}/{arm}/72"]
            swap = r["comparisons"][f"{seed}/72/{arm}-swap"]
            identical, same = sel["unchanged_order"], sel["unchanged_set"]
            changed, raw = swap["prediction_changes"], swap["raw_prediction_changes"]
            _require(sel["images"] == n and sel["questions"] == swap["questions"] == q
                     and all(type(v) is int for v in (identical, same, changed, raw, sel["order_only"]))
                     and 0 <= identical <= same <= n and sel["order_only"] == same - identical
                     and 0 <= changed <= raw <= 2*(n-identical)
                     and _finite(sel["mean_jaccard"]) and same/n <= sel["mean_jaccard"] <= 1,
                     "Invalid layout or answer counts")
        for pair in ("LC-LA", "LC-C", "LA-A", "LC-LX", "C-A", "C-swap", "LC-swap", "LX-swap",
                     *(a+"-question_only" for a in ARMS), "LC-dense"):
            a, b = pair.split("-")
            left = _condition(r, seed, a)
            right = (_condition(r, seed, b) if b in ARMS else
                     _condition(r, seed, a, "swapped" if b == "swap" else b))
            comp = r["comparisons"][f"{seed}/72/{pair}"]
            for m in (*METRICS, "reference_logp", "reference_logp_per_token"):
                if m == "target_recall" and b == "question_only":
                    continue
                diff = left[m] - right[m]
                mid, lo, hi = _effect(r, seed, pair, m)
                if m in METRICS:
                    mid /= 100
                    wins, losses = comp[m]["wins"], comp[m]["losses"]
                    _require(type(wins) is type(losses) is int and min(wins, losses) >= 0
                             and wins+losses <= q and math.isclose((wins-losses)/q, diff, abs_tol=1e-10),
                             "Inconsistent question discordances")
                    if pair in ("LC-LA", "LC-swap"):
                        _, low, high = _effect(r, seed, pair, m, adjusted=True)
                        _require(-100 <= low <= lo <= hi <= high <= 100, "Invalid adjusted bounds")
                _require(math.isclose(mid, diff, abs_tol=1e-7, rel_tol=1e-6), "Contrast direction mismatch")


def _summarize_fit(rows, arm):
    """Check the six histories independently of the private checkpoint audit."""
    _require(len(rows) == 128, "Expected 128 complete optimizer updates")
    for step, row in enumerate(rows, 1):
        _require(type(row["train/step"]) is int and row["train/step"] == step, "Missing or reordered update")
        expected = set()
        if step in PROBES:
            expected.add("probe/answer_head_grad")
            if arm != "LA":
                expected.add("probe/answer_question_grad")
        _require({k for k in row if k.startswith("probe/")} == expected
                 and all(_finite(row[k]) and row[k] > 0 for k in expected), "Invalid answer probe cadence or norm")
        for field in ("train/grad_norm", "perf/imgs_per_sec"):
            _require(_finite(row[field]) and row[field] > 0, "Invalid training norm or exposure rate")
        for part in ("caption", "region"):
            ce, kl = (row[f"train/{part}_{key}"] for key in ("ce", "kl"))
            _require(_finite(ce) and ce >= 0 and _finite(kl) and kl >= -1e-5, "Invalid split loss")
    grad = [row["train/grad_norm"] for row in rows]
    series = {}
    for key in ("region_ce", "caption_ce", "region_kl", "caption_kl"):
        values = [row["train/"+key] for row in rows]
        series[key] = [fmean(values[i:i+8]) for i in range(0, 128, 8)]
    return dict(series=series, clipped=sum(x > 1. for x in grad), norm=median(grad), peak=max(grad),
                rate=median(r["perf/imgs_per_sec"] for r in rows),
                head=min(rows[i-1]["probe/answer_head_grad"] for i in PROBES),
                question=None if arm == "LA" else min(rows[i-1]["probe/answer_question_grad"] for i in PROBES))


def _fits(root):
    runs = {}
    for seed in SEEDS:
        for arm in LOCAL:
            path = root / f"{arm}{seed}" / "metrics.jsonl"
            _require(path.is_file() and not path.is_symlink() and not path.parent.is_symlink(),
                     "Missing or linked fit history")
            runs[seed, arm] = _summarize_fit([_read(s) for s in path.read_text().splitlines()], arm)
    return runs


def _fields(obj, expected):
    _require(type(obj) is dict and all(type(k) is str for k in obj) and obj.keys() == set(expected),
             "Unexpected public fit fields")


def _checked_fit(fit, arm):
    """Validate the complete numeric chart schema, including the LA null."""
    _fields(fit, ("series", "clipped", "norm", "peak", "rate", "head", "question"))
    series = fit["series"]
    _fields(series, ("region_ce", "caption_ce", "region_kl", "caption_kl"))
    for key, values in series.items():
        floor = -1e-5 if key.endswith("_kl") else 0
        # The plot takes a decade scale and multiplies ranges by 78.
        _require(type(values) is list and len(values) == 16
                 and all(_finite(x) and x >= floor and
                         (x == 0 or float_info.min <= abs(x) <= float_info.max / 128) for x in values),
                 "Invalid public eight-update series")
    for field in ("norm", "peak", "rate", "head", "question"):
        value = fit[field]
        if field == "question" and arm == "LA":
            _require(value is None, "Unexpected LA question gradient")
        else:
            _require(_finite(value) and value > 0, "Invalid public training statistic")
    count, norm, peak = fit["clipped"], fit["norm"], fit["peak"]
    _require(type(count) is int and 0 <= count <= 128 and norm <= peak
             and (count > 0) == (peak > 1), "Invalid clipping counts or norm bounds")
    # Median of 128 values uses ranks 64 and 65. Exactly 64 clipped
    # places one on each side of the strict threshold.
    if count == 64:
        _require(0.5 < norm <= (1 + peak) / 2, "Invalid split clipping median")
    else:
        _require((count > 64) == (norm > 1), "Invalid clipping median")
    return fit


def export_public_fits(fits):
    """Return six numeric chart summaries after checking all private updates."""
    runs = _fits(_path(fits))
    return {f"{arm}{seed}": _checked_fit(runs[seed, arm], arm) for seed in SEEDS for arm in LOCAL}


def _public_runs(histories):
    _fields(histories, (f"{arm}{seed}" for seed in SEEDS for arm in LOCAL))
    return {(seed, arm): _checked_fit(histories[f"{arm}{seed}"], arm)
            for seed in SEEDS for arm in LOCAL}


def _text(ax, x, y, label, size=11, color=INK, bold=False, align="left"):
    ax.text(x, y, label, fontsize=size, color=color, weight="bold" if bold else "normal",
            ha=align, va="center", zorder=6)


def _line(ax, x, y, end, bottom, color=LIGHT, width=1, **kwargs):
    ax.plot([x, end], [y, bottom], lw=width, color=color, solid_capstyle="butt", **kwargs)


def _rect(ax, x, y, width, height, color):
    ax.add_patch(Rectangle((x, y), width, height, fc=color, ec="none"))


def _bar(ax, left, y, width, fraction, color):
    _rect(ax, left, y-4, width, 8, LIGHT)
    _rect(ax, left, y-4, width*fraction, 8, color)


def _page(num, title, description, notes, *, secondary=False, fit=False):
    fig = Figure(figsize=(13.5, 8.55), dpi=100, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(760, 0))
    ax.set_axis_off()
    accent = PLUM if secondary else TEAL
    section = "SECONDARY RELATIONS" if secondary else "LOCALIZED FITS" if fit else "COLOR"
    n = "128 updates per fit" if fit else f"n = {16 if secondary else 64} images   ·   2 questions each"
    _rect(ax, 34, 22, 6, 15, accent)
    _text(ax, 51, 30, f"TEXTAWARE   /   {section}   /   EXPLORATORY DEVELOPMENT   /   K72", 10, accent, True)
    _text(ax, 1166, 30, n+"   ·   Seeds 42 and 43", 10.5, GRAY, True, "right")
    _text(ax, 34, 68, title, 21, INK, True)
    _text(ax, 35, 101, description, 11.5, GRAY)
    _line(ax, 34, 123, 1166, 123)
    _line(ax, 34, 683, 1166, 683)
    for i, line in enumerate(notes):
        _text(ax, 35, 706+23*i, line, 10.5, GRAY)
    _text(ax, 1166, 719, f"{num:02} / 07", 10.5, accent, True, "right")
    return fig, ax


def _headers(ax, y, labels, size=10.5):
    for x, label in labels:
        _text(ax, x, y, label, size, GRAY, True, "center")


def _fmt(value, digits=2, *, signed=True):
    if value == 0:
        return "0."+"0"*digits
    sign = "+" if signed else ""
    style = f".{digits}f" if 10**-digits <= abs(value) < 1000 else ".1e"
    return format(value, sign+style).replace("-", "−")


def _scale(values):
    top = max(map(abs, values))
    if not top:
        return 1
    decade = 10**math.floor(math.log10(top))
    return next(m*decade for m in (1, 2, 2.5, 4, 5, 6, 8, 10) if m*decade >= top)


def _axis(ax, center, radius, top, bottom, limit, ticks=1):
    for i in range(-ticks, ticks+1):
        x = center + radius*i/ticks
        _line(ax, x, top, x, bottom, GRAY if i == 0 else LIGHT, .95)
        _text(ax, x, bottom+19, f"{limit*i/ticks:.3g}".replace("-", "−"), 9.7, GRAY, align="center")


def _interval(ax, center, radius, y, effect, limit, color, marker="o"):
    point, lo, hi = (center + radius*v/limit for v in effect)
    _line(ax, lo, y, hi, y, color, 2)
    for x in (lo, hi):
        _line(ax, x, y-5, x, y+5, color, 1.4)
    ax.plot(point, y, marker=marker, ms=7.7, mec="white", mfc=color, zorder=5)


def _primary(r):
    fig, ax = _page(1, "Localized selection at 72 visual sites",
        "LC selects sites using the question. LA selects from the image alone. Swap gives LC the other question’s sites while keeping its answer prompt fixed.",
        ("Paired bootstrap with 20,000 image resamples. Bonferroni adjustment for eight contrasts uses 99.375% intervals (95% family level).",
         "Positive differences favor LC. Wins and losses count individual questions. Both questions stay together in each resampled image."))
    rows = [(m, pair, seed, _effect(r, seed, pair, m, adjusted=True)) for m in METRICS
            for pair in ("LC-LA", "LC-swap") for seed in SEEDS]
    limit = _scale(x for *_, effect in rows for x in effect)
    _headers(ax, 154, ((92, "Outcome"), (233, "Contrast"), (335, "Seed"),
                       (584, "Difference (percentage points)"), (927, "Estimate   [adjusted limits]"),
                       (1116, "Win / loss")))
    for i in (0, 4):
        _rect(ax, 171, 181+i*55, 995, 109, FAINT)
    _axis(ax, 584, 200, 181, 621, limit, ticks=2)
    _line(ax, 34, 401, 1166, 401)
    for i, (metric, pair, seed, effect) in enumerate(rows):
        y = 208+i*55
        color = BLUE if i < 4 else TEAL
        if i % 4 == 0:
            _text(ax, 37, y+82.5, "Target hit" if i == 0 else "Exact answer", 13, color, True)
        if i % 2 == 0:
            _text(ax, 233, y+27.5, pair.replace("-", " − "), 11.5, INK, True, "center")
        _text(ax, 335, y, str(seed), align="center")
        _interval(ax, 584, 200, y, effect, limit, color, "o" if seed == 42 else "D")
        point, lo, hi = map(_fmt, effect)
        _text(ax, 927, y, f"{point}   [{lo}, {hi}]", 10.5, INK, True, "center")
        discord = r["comparisons"][f"{seed}/72/{pair}"][metric]
        _text(ax, 1116, y, f"{discord['wins']} / {discord['losses']}", 11, GRAY, align="center")
    return fig


def _rate_table(ax, r, *, compact=False):
    """A and C are historical controls. Keep each checkpoint's dense and text rows."""
    cols = [("target_recall", "Hit"), ("answer_accuracy", "Exact"), ("blank_rate", "Blank")]
    if not compact:
        cols.append(("normalized_blank_rate", "Norm. blank"))
    step = 89 if compact else 116
    width = len(cols)*step
    left = 182 if compact else 200
    for s, seed in enumerate(SEEDS):
        x = left + (width+21)*s
        _text(ax, x+width/2, 145, f"Seed {seed}", 11.5, INK, True, "center")
        _headers(ax, 173, [(x+(i+.5)*step, f"{name} (%)") for i, (_, name) in enumerate(cols)], 10)
    _text(ax, 36, 173, "Fit", 10, GRAY, True)
    _text(ax, 97, 173, "Layout", 10, GRAY, True)
    for j, (arm, mode) in enumerate(_rows()):
        y = 202+26.8*j
        if mode in ("image_only", "matched"):
            _line(ax, 34, y-13.4, left+2*width+21, y-13.4, GRAY if arm == "LA" else LIGHT, .9)
            _text(ax, 36, y, arm, 11, ARM_COLOR[arm], True)
        _text(ax, 97, y, MODE[mode], 10.3, INK, mode in ("matched", "image_only"))
        for s, seed in enumerate(SEEDS):
            cell = _condition(r, seed, arm, mode)
            for i, (field, _) in enumerate(cols):
                x = left + (width+21)*s + i*step
                if field not in cell:
                    _text(ax, x+step/2, y, "N/A", 10, GRAY, align="center")
                    continue
                val = cell[field]
                col = (BLUE, TEAL, GRAY, PLUM)[i]
                if compact:
                    _rect(ax, x+3, y-11, step-6, 22, mpl.colors.to_rgba(col, .04+.29*val))
                    _text(ax, x+step/2, y, f"{val*100:.2f}", 10, INK, mode=="matched", "center")
                else:
                    _bar(ax, x+6, y, 58, val, col)
                    _text(ax, x+109, y, f"{val*100:.1f}", 10.3, INK, mode=="matched", "right")


def _rates(r):
    fig, ax = _page(2, "Target hits, exact answers and empty predictions",
        "Caption controls use image (A) or question (C) selection. Region training uses the image (LA), own question (LC) or partner question (LX).",
        ("Hit means any target site was selected. Dense includes all 1,369 sites. Text only has no target. Exact answers use normalized text.",
         "Blank counts empty or whitespace-only strings. Norm. blank also counts strings emptied by normalization. All bars span 0 to 100%."))
    _rate_table(ax, r)
    return fig


def _swaps(r):
    fig, ax = _page(3, "What changes when the two questions exchange layouts?",
        "C is the caption control. LC trained on matched selector prompts and LX on paired prompts for region examples. All swaps keep the answer prompt fixed.",
        ("Layout bars partition 64 images. Jaccard averages site intersection / union. Answer changes compare the same 128 prompts before and after swap.",
         "Effects use own minus swapped sites for every fit, including LX. Lines show nominal 95% paired bootstrap intervals. Adjusted LC intervals are on page 1."))
    colors = (BLUE, "#d39530", TEAL)
    for x, col, label in zip((35, 221, 417), colors, ("Same order", "Order only", "Different set")):
        _rect(ax, x, 144, 15, 12, col)
        _text(ax, x+22, 150, label, 10.5, INK, True)
    _text(ax, 1166, 150, "Answer changes by question", 11, GRAY, True, "right")
    _headers(ax, 185, ((58, "Fit"), (127, "Seed"), (314, "Layout mix (%)"), (574, "Counts in legend order"),
                       (765, "Jaccard (%)"), (943, "Raw (n)"), (1084, "Normalized (n)")))
    order = [(arm, s) for arm in AWARE for s in SEEDS]
    for j, (arm, seed) in enumerate(order):
        y = 213+27*j
        if j % 2 == 0:
            _line(ax, 34, y-14, 1166, y-14)
        _text(ax, 58, y, arm, 10.5, ARM_COLOR[arm], True, "center")
        _text(ax, 127, y, str(seed), 10.5, align="center")
        sel = r["selection"][f"{seed}/{arm}/72"]
        counts = (sel["unchanged_order"], sel["order_only"], sel["images"]-sel["unchanged_set"])
        x = 177
        for i, (color, count) in enumerate(zip(colors, counts)):
            width = 274*count/sel["images"]
            _rect(ax, x, y-6, width, 12, color)
            x += width
            _text(ax, 514+i*60, y, str(count), 10.5, align="center")
        comp = r["comparisons"][f"{seed}/72/{arm}-swap"]
        for pos, value in ((765, f"{100*sel['mean_jaccard']:.2f}"), (943, comp["raw_prediction_changes"]),
                           (1084, comp["prediction_changes"])):
            _text(ax, pos, y, str(value), 10.5, align="center")
    _line(ax, 34, 374, 1166, 374)
    for m, metric in enumerate(METRICS):
        left = 34+585*m
        _text(ax, left, 404, ("Target hit", "Exact answer")[m]+"   ·   Own − swap (pp)", 12, INK, True)
        _text(ax, left+538, 404, "Win / loss", 10, GRAY, True, "right")
        rows = [_effect(r, s, a+"-swap", metric) for a, s in order]
        limit = _scale(v for row in rows for v in row)
        _axis(ax, left+236, 132, 428, 632, limit)
        for j, ((arm, seed), effect) in enumerate(zip(order, rows)):
            y = 445+j*34
            color = ARM_COLOR[arm]
            _text(ax, left, y, f"{arm}   {seed}", 10.5, color, True)
            _interval(ax, left+236, 132, y, effect, limit, color, "o" if seed==42 else "D")
            _text(ax, left+453, y, _fmt(effect[0]), 10, INK, True, "right")
            counts = r["comparisons"][f"{seed}/72/{arm}-swap"][metric]
            _text(ax, left+538, y, f"{counts['wins']} / {counts['losses']}", 10, GRAY, align="right")
    return fig


def _reference(r):
    fig, ax = _page(5, "Changes in reference log probability",
        "Positive values favor the first condition. Both sides score the same reference tokens for each question, excluding the stop sequence.",
        ("Whole-answer scores sum log probabilities across reference tokens. Per-token scores divide by each answer length before averaging.",
         "Lines are nominal 95% image-paired intervals. Own − swap uses the same checkpoint. The two columns have separate scales."))
    pairs = (("LC-LA", "LC − LA"), ("LC-C", "LC − C"), ("LA-A", "LA − A"), ("LC-LX", "LC − LX"),
             ("C-swap", "C   Own − swap"), ("LC-swap", "LC   Own − swap"), ("LX-swap", "LX   Own − swap"),
             ("LC-question_only", "LC − LC text only"), ("LC-dense", "LC − LC dense"))
    for i in (0, 2, 4, 6, 8):
        _rect(ax, 34, 174+50*i, 1132, 50, FAINT)
    _headers(ax, 150, ((88, "Contrast"), (227, "Seed"), (491, "Whole answer (nats)"),
                      (941, "Per token (nats/token)")))
    for i, (_, label) in enumerate(pairs):
        _text(ax, 38, 199+i*50, label, 10.5, INK, True)
        for j, seed in enumerate(SEEDS):
            _text(ax, 227, 186+i*50+j*25, str(seed), 10, GRAY, align="center")
    for m, metric in enumerate(("reference_logp", "reference_logp_per_token")):
        effects = [_effect(r, s, pair, metric) for pair, _ in pairs for s in SEEDS]
        limit = _scale(v for row in effects for v in row)
        center = 439+451*m
        _axis(ax, center, 147, 174, 624, limit)
        for j, effect in enumerate(effects):
            y = 186+j*25
            color = (BLUE, TEAL)[j % 2]
            _interval(ax, center, 147, y, effect, limit, color, ("o", "D")[j % 2])
            _text(ax, center+256, y, _fmt(effect[0], 3), 10.2, color, True, "right")
    return fig


def _relation(r):
    fig, ax = _page(6, "Object relations on the smaller development panel",
        "Each question is 3.125 percentage points of a rate. The right panel compares each question’s own sites with the partner’s sites at K72.",
        ("Hits check only the target object. Dense covers all sites. Text only has no target. Exact uses normalized answers. Blank includes whitespace only.",
         "Effects are own minus swap for C, LC and LX. Lines show nominal 95% paired intervals on this secondary panel of 16 images."), secondary=True)
    _rate_table(ax, r, compact=True)
    _rect(ax, 762, 134, 404, 536, FAINT)
    order = [(a, s) for a in AWARE for s in SEEDS]
    for i, metric in enumerate(METRICS):
        y = 158+i*267
        _text(ax, 781, y, ("Target hit", "Exact answer")[i]+"   ·   Own − swap (pp)", 11.5, INK, True)
        effects = [_effect(r, s, a+"-swap", metric) for a, s in order]
        limit = _scale(v for row in effects for v in row)
        _axis(ax, 973, 98, y+18, y+202, limit)
        for j, ((arm, seed), effect) in enumerate(zip(order, effects)):
            pos = y+34+j*30
            _text(ax, 781, pos, f"{arm}   {seed}", 10.5, ARM_COLOR[arm], True)
            _interval(ax, 973, 98, pos, effect, limit, ARM_COLOR[arm], "o" if seed==42 else "D")
            _text(ax, 1156, pos, _fmt(effect[0]), 10.2, INK, True, "right")
    return fig


def _questions(r):
    fig, ax = _page(4, "Question-only answers and label priors",
        "Compare each checkpoint’s usual K72 answer with its text-only answer. The text baseline keeps the question, so object names can still supply clues.",
        ("Differences are K72 minus text only, with nominal 95% paired intervals. Changes count unequal normalized answers across 128 questions.",
         "A text-only model can vary its answer by prompt. The constant-answer bound applies only to a rule giving one answer for every question."))
    _rect(ax, 34, 140, 1132, 80, FAINT)
    label, rate = "Constant-answer ceiling", "≤ 50%"
    note = "This is a design bound. The aggregate rates alone do not reveal the most frequent reference."
    if "label_priors" in r:
        prior = r["label_priors"]
        distinct, count = prior["distinct"], prior["most_common_count"]
        _require(type(distinct) is type(count) is int and 2 <= distinct <= 128 and 1 <= count <= 64
                 and count + distinct - 1 <= 128 <= count * distinct, "Invalid reference counts")
        label, rate = "Best constant answer", f"{100*count/128:.2f}%"
        note = f"The most common of {distinct} normalized references accounts for {count} of 128 answers."
    _text(ax, 53, 162, label, 10.5, GRAY, True)
    _text(ax, 53, 194, rate, 18, BLUE, True)
    _text(ax, 310, 165, "Each image has two distinct normalized references. A fixed answer can match at most one.", 11.5, INK, True)
    _text(ax, 310, 194, note, 11, GRAY)
    _headers(ax, 250, ((56, "Fit"), (127, "Seed"), (247, "Text exact (%)"), (390, "K72 exact (%)"),
                       (670, "Exact answer Δ (pp)"), (907, "Win / loss"), (1070, "Changes (n)")))
    rows = [(a, s, _effect(r, s, a+"-question_only", "answer_accuracy")) for a in ARMS for s in SEEDS]
    limit = _scale(v for _, _, row in rows for v in row)
    _axis(ax, 635, 137, 269, 634, limit)
    for i, (arm, seed, effect) in enumerate(rows):
        y = 287+36.5*i
        color = ARM_COLOR[arm]
        if i % 2 == 0:
            _line(ax, 34, y-18, 1166, y-18)
        _text(ax, 56, y, arm, 11, color, True, "center")
        _text(ax, 127, y, str(seed), 11, align="center")
        for x, mode in ((187, "question_only"), (330, None)):
            val = _condition(r, seed, arm, mode)["answer_accuracy"]
            _bar(ax, x, y, 67, val, GRAY if mode else color)
            _text(ax, x+121, y, f"{100*val:.1f}", 10.5, align="right")
        _interval(ax, 635, 137, y, effect, limit, color, "o" if seed==42 else "D")
        _text(ax, 848, y, _fmt(effect[0]), 10, color, True, "right")
        comp = r["comparisons"][f"{seed}/72/{arm}-question_only"]
        win = comp["answer_accuracy"]
        _text(ax, 912, y, f"{win['wins']} / {win['losses']}", 10.5, align="center")
        changes = comp["prediction_changes"]
        _require(type(changes) is int and win["wins"] + win["losses"] <= changes <= 128, "Invalid text changes")
        _bar(ax, 993, y, 112, changes/128, color)
        _text(ax, 1153, y, str(changes), 10.5, align="right")
    return fig


def _training(fits):
    fig, ax = _page(7, "Training trajectories and clipping diagnostics",
        "Each update mixes 192 caption examples and 64 localized questions. Curves average nonoverlapping blocks of eight updates, ending at the ticks shown.",
        ("Norm is the median before clipping. Above 1 counts updates exceeding the threshold. Probe minima use rank zero after updates 1, 32, 64, 96 and 128.",
         "Probes use answer loss on the final microbatch. LA has no question projection. Rates are median logged training examples per second."), fit=True)
    for i, label in enumerate(("LA   Image", "LC   Matched", "LX   Paired text")):
        x = 645+176*i
        _line(ax, x, 149, x+32, 149, ARM_COLOR[LOCAL[i]], 2, ls=("-", "--", ":")[i])
        _text(ax, x+40, 149, label, 10, ARM_COLOR[LOCAL[i]], True)
    _text(ax, 36, 149, "Cross-entropy and spatial KL in nats   ·   Update number", 10.5, GRAY, True)
    keys = ("region_ce", "caption_ce", "region_kl", "caption_kl")
    titles = ("Region CE", "Caption CE", "Region KL", "Caption KL")
    # A separate vertical range for each objective, shared between seeds.
    for k, key in enumerate(keys):
        x = 150+258*k
        values = [v for fit in fits.values() for v in fit["series"][key]]
        low = min(0., min(values))
        high = _scale(values)
        _text(ax, x+96, 180, titles[k], 11, INK, True, "center")
        for j, seed in enumerate(SEEDS):
            y = 277+127*j
            if not k:
                _text(ax, 35, y-38, f"Seed {seed}", 10.8, INK, True)
            for value, pos in ((low, y), (high, y-78)):
                _line(ax, x, pos, x+192, pos)
                _text(ax, x-8, pos, f"{value:.2g}", 9, GRAY, align="right")
            for tick in (8, 64, 128):
                _text(ax, x+(tick-8)*192/120, y+18, str(tick), 9, GRAY, align="center")
            for a, arm in enumerate(LOCAL):
                points = fits[seed, arm]["series"][key]
                ax.plot([x+i*192/15 for i in range(16)], [y-78*(p-low)/(high-low) for p in points],
                        lw=1.7, ls=("-", "--", ":")[a], color=ARM_COLOR[arm],
                        marker=("o", "s", "D")[a], ms=(4.4, 3.1, 2.3)[a], mfc="white", mew=1)
    _line(ax, 34, 444, 1166, 444)
    _headers(ax, 464, ((57, "Fit"), (128, "Seed"), (224, "Region CE"), (349, "Caption CE"),
                        (459, "Norm"), (542, "Max"), (684, "Above 1 (n / 128)"), (856, "Head min"),
                        (981, "Question min"), (1114, "Ex/s")))
    _headers(ax, 482, ((224, "Last 32"), (349, "Last 32"), (856, "Probe L2"), (981, "Probe L2")), 9)
    for i, (seed, arm) in enumerate((s, a) for s in SEEDS for a in LOCAL):
        fit = fits[seed, arm]
        y = 507+29*i
        if i % 3 == 0:
            _line(ax, 34, y-14, 1166, y-14)
        _text(ax, 57, y, arm, 10.5, ARM_COLOR[arm], True, "center")
        _text(ax, 128, y, str(seed), 10.5, align="center")
        for x, key in ((224, "region_ce"), (349, "caption_ce")):
            _text(ax, x, y, _fmt(fmean(fit["series"][key][-4:]), 3, signed=False), 10.2, align="center")
        for x, key in ((459, "norm"), (542, "peak"), (856, "head"), (981, "question"), (1114, "rate")):
            value = fit[key]
            label = "N/A" if value is None else (_fmt(value, 2, signed=False) if key in ("norm", "peak", "rate")
                                                else f"{value:.2g}")
            _text(ax, x, y, label, 10.2, align="center")
        _bar(ax, 610, y, 100, fit["clipped"]/128, ARM_COLOR[arm])
        _text(ax, 764, y, str(fit["clipped"]), 10.5, INK, True, "right")
    return fig


PAGES = (("01-localized-k72", _primary), ("02-rates", _rates), ("03-swaps", _swaps),
         ("04-questions", _questions), ("05-reference", _reference),
         ("06-relations", _relation), ("07-training", _training))


def _check_labels(fig):
    fig.canvas.draw()
    renderer, boxes = fig.canvas.get_renderer(), []
    for text in fig.axes[0].texts:
        box = text.get_window_extent(renderer)
        _require(fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max), "Clipped figure label")
        for other, label in boxes:
            if box.overlaps(other):
                raise ValueError(f"Overlapping labels {label!r} and {text.get_text()!r}")
        boxes.append((box, text.get_text()))


def _path(value):
    if not str(value).strip():
        raise argparse.ArgumentTypeError("Supply a nonempty directory")
    return Path(value)


def render(stats, fits, output):
    """Read only the specified aggregates and fit metrics. Create a new gallery."""
    fits = _path(fits)
    _render(stats, output, lambda: _fits(fits))


def render_public(stats, histories, output):
    """Render from the six exported summaries without opening private fit logs."""
    _render(stats, output, lambda: _public_runs(histories))


def _render(stats, output, load_histories):
    stats, output = map(_path, (stats, output))
    if output.exists() or output.is_symlink():
        raise FileExistsError("Choose a fresh figure directory")
    color, relation = (_read((stats/(panel+".json")).read_text()) for panel in ("color", "relation"))
    _check_panel(color, 64)
    _check_panel(relation, 16)
    histories = load_histories()
    pages, pdf = {}, BytesIO()
    meta = {"Creator": "TextAware", "Title": "Localized TextAware development replay",
            "CreationDate": None, "ModDate": None}
    with mpl.rc_context({"font.family": "DejaVu Sans", "text.usetex": False, "pdf.fonttype": 42,
                         "savefig.bbox": None, "figure.autolayout": False,
                         "figure.constrained_layout.use": False}), PdfPages(pdf, metadata=meta) as book:
        for name, plot in PAGES:
            data = histories if plot is _training else relation if plot is _relation else color
            fig = plot(data)
            _check_labels(fig)
            png = BytesIO()
            fig.savefig(png, format="png", dpi=160, metadata={"Software": "TextAware"})
            pages[name+".png"] = png.getvalue()
            book.savefig(fig)
            fig.clear()
    pages["textaware-regions.pdf"] = pdf.getvalue()
    output.mkdir(parents=True, exist_ok=False)
    for name, blob in pages.items():
        with (output/name).open("xb") as f:
            f.write(blob)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stats", required=True, type=_path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--fits", type=_path)
    source.add_argument("--public-fits", type=_path)
    parser.add_argument("--output", required=True, type=_path)
    args = parser.parse_args(argv)
    if args.public_fits is None:
        render(args.stats, args.fits, args.output)
    else:
        _require(args.public_fits.is_file() and not args.public_fits.is_symlink(),
                 "Missing or linked public fit summary")
        render_public(args.stats, _read(args.public_fits.read_text(encoding="utf-8")), args.output)


if __name__ == "__main__":
    main()
