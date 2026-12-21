"""Public TextAware replay figures from two aggregate reports only.

Run python -m tools.plot_textaware_replay --stats STATS --output NEW_DIRECTORY.
No checkpoint, image, question, timing log or per-example record is required.
The figures preserve the two training seeds and use the supplied image-paired
intervals without resampling, pooling seeds or inferring a decision.
"""

import argparse
from io import BytesIO
import json
import math
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

SEEDS = (42, 43)
BUDGETS = (16, 72, 128, 136)
METRICS = ("target_recall", "answer_accuracy")
CONNECTORS = (("MLP", "A", "C"), ("Gated", "B", "D"))
INK, GRAY, LIGHT, FAINT = "#162c41", "#486074", "#dce5eb", "#f3f7f9"
BLUE, TEAL, AMBER, PLUM = "#2857a4", "#00766d", "#ae4a19", "#78529e"
STYLE = {"image_only": BLUE, "matched": TEAL, "swapped": AMBER,
         "dense": PLUM, "question_only": GRAY}
LABEL = {"image_only": "Image", "matched": "Matched", "swapped": "Swapped",
         "dense": "Dense", "question_only": "Text only"}
W, H = 1200, 760


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _num(x):
    return type(x) in (int, float) and math.isfinite(x)


def _get(report, seed, arm, condition, k=72):
    budget = {"dense": 1369, "question_only": 0}.get(condition, k)
    return report["conditions"][f"{seed}/{arm}/{budget}/{condition}"]


def _variants():
    for connector, base, aware in CONNECTORS:
        for arm, modes in ((base, ("image_only",)), (aware, ("matched", "swapped"))):
            for mode in (*modes, "dense", "question_only"):
                yield connector, arm, mode


def _primary():
    for metric in METRICS:
        for contrast in ("C-A", "C-swap"):
            for seed in SEEDS:
                yield metric, contrast, seed


def _validate(report, *, relation):
    """Check denominators, displayed effects and scope before labelling a page."""
    n = 16 if relation else 64
    q = 2 * n
    budgets = (72,) if relation else BUDGETS
    _require(report["status"] == "exploratory" and report["split"] == "development"
             and report["full_schedule"] is False and report["dense"] is True
             and report["image_count"] == n and report["seeds"] == list(SEEDS)
             and sorted(report["budgets"]) == list(budgets), "Unexpected replay panel")
    _require(report["primary"] == "mlp" and report["family_size"] == 8
             and report["draws"] == 20_000 and report["bootstrap_seed"] == 42,
             "Unexpected paired design")
    primary = {f"{s}/72/{c}/{m}" for m, c, s in _primary()}
    _require({k for k, v in report["contrasts"].items() if v["primary"]} == primary,
             "Wrong primary interval family")
    for seed in SEEDS:
        for _, arm, mode in _variants():
            for k in ((72,) if mode in ("dense", "question_only") else budgets):
                cell = _get(report, seed, arm, mode, k)
                _require(cell["questions"] == q and ("target_recall" in cell) == (mode != "question_only"),
                         "Wrong denominator or text-only target")
                for key in ("answer_accuracy", "blank_rate", "normalized_blank_rate", "target_recall"):
                    if key in cell:
                        r = cell[key]
                        _require(_num(r) and 0 <= r <= 1 and abs(q*r - round(q*r)) < 1e-8, "Invalid rate")
                _require(cell["blank_rate"] <= cell["normalized_blank_rate"]
                         and (mode != "dense" or cell["target_recall"] == 1), "Invalid control rates")
                for key in ("reference_logp", "reference_logp_per_token"):
                    _require(_num(cell[key]) and cell[key] <= 0, "Invalid log probability")
        for _, base, arm in CONNECTORS:
            for k in budgets:
                layout = report["selection"][f"{seed}/{arm}/{k}"]
                swap = report["comparisons"][f"{seed}/{k}/{arm}-swap"]
                unchanged, same = layout["unchanged_order"], layout["unchanged_set"]
                changes, raw = swap["prediction_changes"], swap["raw_prediction_changes"]
                _require(layout["images"] == n and layout["questions"] == swap["questions"] == q
                         and all(type(v) is int for v in (unchanged, same, changes, raw))
                         and 0 <= unchanged <= same <= n and layout["order_only"] == same - unchanged
                         and 0 <= changes <= raw <= 2 * (n - unchanged)
                         and _num(layout["mean_jaccard"]) and 0 <= layout["mean_jaccard"] <= 1,
                         "Inconsistent layout or answer counts")
                for name, right in ((f"{arm}-{base}", _get(report, seed, base, "image_only", k)),
                                    (f"{arm}-swap", _get(report, seed, arm, "swapped", k))):
                    for metric in METRICS:
                        key = f"{seed}/{k}/{name}"
                        delta = _get(report, seed, arm, "matched", k)[metric] - right[metric]
                        entry = report["contrasts"][f"{key}/{metric}"]
                        counts = report["comparisons"][key][metric]
                        wins, losses = counts["wins"], counts["losses"]
                        _require(type(wins) is type(losses) is int and min(wins, losses) >= 0
                                 and wins + losses <= q and abs((wins-losses)/q - delta) < 1e-9
                                 and _num(entry["difference"]) and abs(entry["difference"]-delta) < 1e-9,
                                 "Inconsistent paired effect")
                        if entry["primary"]:
                            lo, hi = entry["bonferroni_95"]
                            _require(_num(lo) and _num(hi) and -1 <= lo <= hi <= 1,
                                     "Invalid adjusted interval")


def _text(ax, x, y, value, size=11, color=INK, bold=False, align="left"):
    return ax.text(x, y, value, fontsize=size, color=color, ha=align, va="center",
                   fontweight="bold" if bold else "normal", zorder=6)


def _line(ax, x, y, x2, y2, color=LIGHT, width=1, **kwargs):
    ax.plot([x, x2], [y, y2], color=color, lw=width, solid_capstyle="butt", **kwargs)


def _rect(ax, x, y, width, height, color):
    ax.add_patch(Rectangle((x, y), width, height, facecolor=color, edgecolor="none"))


def _page(number, title, subtitle, foot, *, relation=False):
    fig = Figure(figsize=(13.5, 8.55), dpi=100, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    ax.set_axis_off()
    accent = PLUM if relation else TEAL
    name = "RELATION   /   SECONDARY" if relation else "COLOR"
    panel = f"n = {16 if relation else 64} images   ·   2 questions each"
    _rect(ax, 34, 22, 6, 15, accent)
    _text(ax, 51, 30, f"TEXTAWARE   /   {name}   /   EXPLORATORY DEVELOPMENT   /   128 UPDATES", 10, accent, True)
    _text(ax, 1166, 30, f"{panel}    ·    Seeds 42 and 43", 10.5, GRAY, True, "right")
    _text(ax, 34, 68, title, 21, INK, True)
    _text(ax, 35, 101, subtitle, 11.5, GRAY)
    _line(ax, 34, 123, 1166, 123)
    _line(ax, 34, 683, 1166, 683)
    for i, line in enumerate(foot):
        _text(ax, 35, 706 + 23*i, line, 10.5, GRAY)
    _text(ax, 1166, 719, f"{number:02} / 06", 10.5, accent, True, "right")
    return fig, ax


def _signed(x):
    return "0.00" if abs(x) < .005 else f"{x:+.2f}".replace("-", "−")


def _bar(ax, left, y, length, fraction, color, height=9):
    _rect(ax, left, y-height/2, length, height, LIGHT)
    _rect(ax, left, y-height/2, length*fraction, height, color)


def _forest(r):
    fig, ax = _page(1, "Paired differences at 72 visual sites",
        "MLP connector   ·   C uses the question to select sites. A selects from the image alone. Swap uses the other question’s sites.",
        ("Paired bootstrap with 20,000 image resamples. Bonferroni adjustment for eight tests uses 99.375% intervals (95% family level).",
         "Positive values favor C. Wins and losses count questions with opposite binary outcomes. Both questions stay together in each draw."))
    rows = []
    for metric, contrast, seed in _primary():
        key = f"{seed}/72/{contrast}"
        entry = r["contrasts"][f"{key}/{metric}"]
        count = r["comparisons"][key][metric]
        rows.append((100*entry["difference"], *(100*v for v in entry["bonferroni_95"]),
                     count["wins"], count["losses"]))
    extent = max(abs(x) for row in rows for x in row[:3])
    limit = next(v for v in (1, 2, 5, 10, 20, 30, 40, 50, 60, 80, 100) if v >= extent)
    for x, label, align in ((36, "Outcome", "left"), (208, "Contrast", "left"),
                            (339, "Seed", "center"), (592, "Difference in percentage points", "center"),
                            (939, "Estimate   [adjusted limits]", "center"), (1117, "Win / loss", "center")):
        _text(ax, x, 154, label, 10.5, GRAY, True, align)
    for i in (0, 4):
        _rect(ax, 181, 181 + i*55, 985, 109, FAINT)
    for i in (-2, -1, 0, 1, 2):
        x = 592 + 101*i
        _line(ax, x, 181, x, 620, GRAY if i == 0 else LIGHT, 1.25 if i == 0 else .75)
        _text(ax, x, 642, f"{limit*i/2:g}".replace("-", "−"), 10, GRAY, align="center")
    _line(ax, 34, 401, 1166, 401)
    for i, (mid, lo, hi, wins, losses) in enumerate(rows):
        y = 208 + i*55
        color = BLUE if i < 4 else TEAL
        if i % 4 == 0:
            _text(ax, 39, y+82.5, "Target hit" if i == 0 else "Exact answer", 13, color, True)
        if i % 2 == 0:
            _text(ax, 208, y+27.5, "C − A" if i % 4 == 0 else "C − swap", 11.5, INK, True)
        _text(ax, 339, y, str(SEEDS[i % 2]), align="center")
        a, b, center = [592 + 202*x/limit for x in (lo, hi, mid)]
        _line(ax, a, y, b, y, color, 2.1)
        for x in (a, b):
            _line(ax, x, y-6, x, y+6, color, 1.4)
        ax.plot(center, y, marker="o" if i % 2 == 0 else "D", ms=8, mec="white", mfc=color, zorder=5)
        _text(ax, 938, y, f"{_signed(mid)}   [{_signed(lo)}, {_signed(hi)}]", 10.5, INK, True, "center")
        _text(ax, 1117, y, f"{wins} / {losses}", 11, GRAY, align="center")
    return fig


def _labels(ax, y0, pitch, right=1166):
    """Fourteen condition rows, grouped by connector and arm."""
    for i, (connector, arm, mode) in enumerate(_variants()):
        y = y0 + pitch*i
        if i in (0, 3, 7, 10):
            _line(ax, 34, y-pitch/2, right, y-pitch/2, GRAY if i == 7 else LIGHT, .8)
            _text(ax, 36, y, f"{connector}   {arm}", 11, INK, True)
        _text(ax, 130, y, LABEL[mode], 10.5, STYLE[mode], mode in ("matched", "swapped"))
        yield y, arm, mode


def _rates(r):
    fig, ax = _page(2, "Target hits and exact answers across visual controls",
        "Image, matched and swapped layouts use 72 sites. Dense includes all 1,369 sites. Text only receives the question without visual sites.",
        ("A and B select by image. C and D use the current question (matched) or its partner (swapped). Bars run from 0 to 100%.",
         "A hit needs at least one site in the target. Dense hits by construction. Text only has no spatial target. Answers use normalized exact match."))
    _text(ax, 36, 178, "Model", 10, GRAY, True)
    _text(ax, 130, 178, "Layout", 10, GRAY, True)
    for j, seed in enumerate(SEEDS):
        left = 260 + 462*j
        _text(ax, left+210, 146, f"Seed {seed}", 12, INK, True, "center")
        for m, label in enumerate(("Target hit (%)", "Exact answer (%)")):
            _text(ax, left+226*m+97, 178, label, 10.5, GRAY, True, "center")
    for y, arm, mode in _labels(ax, 212, 34):
        for j, seed in enumerate(SEEDS):
            cell = _get(r, seed, arm, mode)
            for m, key in enumerate(METRICS):
                x = 260 + j*462 + m*226
                if key in cell:
                    _bar(ax, x, y, 141, cell[key], STYLE[mode], 11)
                    _text(ax, x+197, y, f"{100*cell[key]:.1f}", 11, INK, True, "right")
                else:
                    _text(ax, x+97, y, "N/A", 10, GRAY, align="center")
    return fig


def _decode(r):
    fig, ax = _page(3, "Empty predictions and reference likelihood",
        "Image, matched and swapped layouts use 72 sites. Reference scores use natural logs and are computed separately from generation.",
        ("Blank counts whitespace-only predictions. Normalized blank also counts text emptied by answer normalization. Bars span 0 to 100%.",
         "Log P sums reference token log probabilities. Per token divides each sum by its reference length before averaging. Higher is better."))
    _text(ax, 36, 180, "Model", 10, GRAY, True)
    _text(ax, 130, 180, "Layout", 10, GRAY, True)
    for j, seed in enumerate(SEEDS):
        x = 244 + 473*j
        _text(ax, x+216, 146, f"Seed {seed}", 12, INK, True, "center")
        for offset, label in ((54, "Blank (%)"), (176, "Norm. (%)"), (303, "Log P (nats)"), (401, "Nats/token")):
            _text(ax, x+offset, 180, label, 10, GRAY, True, "center")
    for y, arm, mode in _labels(ax, 212, 34):
        for j, seed in enumerate(SEEDS):
            cell = _get(r, seed, arm, mode)
            x = 244 + 473*j
            for i, name in enumerate(("blank_rate", "normalized_blank_rate")):
                left = x + i*122
                _bar(ax, left, y, 62, cell[name], (BLUE, PLUM)[i])
                _text(ax, left+113, y, f"{100*cell[name]:.1f}", 10.5, align="right")
            for i, name in enumerate(("reference_logp", "reference_logp_per_token")):
                value = cell[name]
                s = f"{value:.3f}" if abs(value) < 1000 else f"{value:.2e}"
                _text(ax, x+337+i*98, y, s.replace("-", "−"), 10.5, align="right")
    return fig


def _layouts(r):
    fig, ax = _page(4, "How often do layouts and decoded answers change?",
        "Compare the two question-conditioned layouts per image, then keep the prompt fixed and swap the layout for each question.",
        ("Jaccard averages intersection / union over images. Counts follow the legend order. Answer changes are out of 128 questions.",
         "Raw compares decoded strings. Normalized compares cleaned answers. A change alone says nothing about which answer is correct."))
    colors = (BLUE, "#daa347", TEAL)
    for x, color, label in zip((36, 235, 410), colors, ("Identical", "Order only", "Different set")):
        _rect(ax, x, 144, 15, 12, color)
        _text(ax, x+23, 150, label, 10.5, INK, True)
    _text(ax, 1165, 150, "C   MLP      /      D   Gated", 11, GRAY, True, "right")
    for x, label in ((60, "Arm"), (131, "Seed"), (201, "Sites"), (393, "Layout mix (%)"),
                     (655, "Image counts"), (818, "Jaccard (%)"),
                     (953, "Raw changes"), (1090, "Norm. changes")):
        _text(ax, x, 188, label, 10.3, GRAY, True, "center")
    for i, color in enumerate(colors):
        _rect(ax, 580+56*i, 200, 38, 3, color)
    for j, (_, _, arm) in enumerate(CONNECTORS):
        for s, seed in enumerate(SEEDS):
            y = 223 + (2*j+s)*115
            _line(ax, 34, y-16, 1166, y-16, GRAY if j == 1 and s == 0 else LIGHT, .8)
            _text(ax, 60, y+40, arm, 13, INK, True, "center")
            _text(ax, 131, y+40, str(seed), 12, INK, True, "center")
            for i, k in enumerate(BUDGETS):
                pos = y+27*i
                _text(ax, 201, pos, str(k), 10.5, INK, k == 72, "center")
                layout = r["selection"][f"{seed}/{arm}/{k}"]
                comp = r["comparisons"][f"{seed}/{k}/{arm}-swap"]
                counts = (layout["unchanged_order"], layout["order_only"], layout["images"]-layout["unchanged_set"])
                left = 252
                for m, (count, color) in enumerate(zip(counts, colors)):
                    width = 282*count/layout["images"]
                    _rect(ax, left, pos-6, width, 12, color)
                    left += width
                    _text(ax, 599+m*56, pos, str(count), 10.5, INK, k == 72, "center")
                _text(ax, 818, pos, f"{layout['mean_jaccard']*100:.2f}", 10.5, align="center")
                for x, key in ((953, "raw_prediction_changes"), (1090, "prediction_changes")):
                    _text(ax, x, pos, str(comp[key]), 11, INK, k == 72, "center")
    return fig


def _curves(r):
    fig, ax = _page(5, "Color outcomes across four visual budgets",
        "Each column compares a single connector and training seed. The four site counts are discrete settings with equal horizontal spacing.",
        ("Values below each curve are percentages in legend order. Coincident lines can hide each other. K72 is shaded.",
         "Only the K72 MLP contrasts on page 1 use adjusted intervals. The remaining budget comparisons are descriptive."))
    modes = ("image_only", "matched", "swapped")
    for j, label in enumerate(("A or B   Image", "C or D   Matched", "C or D   Swapped")):
        x = 275 + 257*j
        _line(ax, x, 148, x+34, 148, STYLE[modes[j]], 2, ls=("-", "--", ":")[j])
        _text(ax, x+44, 148, label, 10.5, STYLE[modes[j]], True)
    for j, (connector, base, aware) in enumerate(CONNECTORS):
        for s, seed in enumerate(SEEDS):
            start = 194 + (2*j+s)*249
            xs = [start+61*i for i in range(4)]
            _text(ax, start+92, 183, f"{connector}  {base}/{aware}   ·   Seed {seed}", 11, INK, True, "center")
            for m, metric in enumerate(METRICS):
                y = 327 + m*233
                if not j and not s:
                    _text(ax, 34, y-88, ("Target hit", "Exact answer")[m], 11, INK, True)
                    _text(ax, 34, y-65, "Rate (%)", 10.5, GRAY)
                    _text(ax, 34, y+21, "Sites (K)", 10, GRAY, True)
                    for i, mode in enumerate(modes):
                        _text(ax, 34, y+43+i*18, LABEL[mode], 9.8, STYLE[mode], True)
                _rect(ax, start+36, y-125, 50, 214, FAINT)
                for tick in (0, 50, 100):
                    level = y - 1.17*tick
                    _line(ax, start-10, level, start+193, level, LIGHT, .9)
                    _text(ax, start-18, level, str(tick), 9, GRAY, align="right")
                for x, k in zip(xs, BUDGETS):
                    _text(ax, x, y+21, str(k), 10, INK, k == 72, "center")
                for i, mode in enumerate(modes):
                    arm = base if i == 0 else aware
                    rates = [100*_get(r, seed, arm, mode, k)[metric] for k in BUDGETS]
                    ax.plot(xs, [y-1.17*v for v in rates], color=STYLE[mode], lw=1.8,
                            marker=("o", "s", "D")[i], ms=(11, 6, 3)[i], ls=("-", "--", ":")[i],
                            mfc="white" if i < 2 else STYLE[mode], mew=1.5, zorder=3+i)
                    for x, value in zip(xs, rates):
                        _text(ax, x, y+43+i*18, f"{value:.1f}", 9.5, STYLE[mode], align="center")
    _line(ax, 34, 424, 1166, 424)
    return fig


def _relation(r):
    fig, ax = _page(6, "Object relations on a separate development panel",
        "Secondary analysis of 16 images. Rates count questions. The right panel keeps the prompt fixed while swapping the sites between questions.",
        ("Hit requires a selected target site. Exact answers use normalized text. Dense covers all 1,369 sites. Text only has no target.",
         "The right panel shows matched minus swapped in percentage points (pp). Each discordant question contributes 3.125 pp in either direction."),
        relation=True)
    _text(ax, 36, 148, "K72 and controls", 12, INK, True)
    for s, seed in enumerate(SEEDS):
        x = 331+229*s
        _text(ax, x, 148, f"Seed {seed}", 12, INK, True, "center")
        for i, label in enumerate(("Hit (%)", "Exact (%)")):
            _text(ax, x-55+110*i, 179, label, 10.5, GRAY, True, "center")
    _text(ax, 36, 179, "Model", 10, GRAY, True)
    _text(ax, 130, 179, "Layout", 10, GRAY, True)
    for y, arm, mode in _labels(ax, 212, 34, right=668):
        for s, seed in enumerate(SEEDS):
            cell = _get(r, seed, arm, mode)
            for i, metric in enumerate(METRICS):
                x = 276 + 229*s + 110*i
                if metric in cell:
                    _rect(ax, x-47, y-13, 94, 26, mpl.colors.to_rgba(STYLE[mode], .06+.28*cell[metric]))
                    _text(ax, x, y, f"{100*cell[metric]:.2f}", 10.5, INK, mode == "matched", "center")
                else:
                    _text(ax, x, y, "N/A", 10, GRAY, align="center")
    _rect(ax, 691, 128, 479, 548, FAINT)
    _text(ax, 709, 151, "Matched − swapped at K72", 12, INK, True)
    _text(ax, 1147, 151, "Δ pp", 11, GRAY, True, "right")
    keys = [f"{s}/72/{arm}-swap" for arm in "CD" for s in SEEDS]
    values = [[100*r["contrasts"][f"{key}/{m}"]["difference"] for m in METRICS] for key in keys]
    extent = max(abs(v) for pair in values for v in pair)
    limit = next(t for t in (5, 10, 20, 40, 60, 80, 100) if t >= extent)
    for sign in (-1, 0, 1):
        x = 944 + 119*sign
        _text(ax, x, 183, str(limit*sign).replace("-", "−"), 10, GRAY, align="center")
        _line(ax, x, 198, x, 655, GRAY if not sign else LIGHT, .8)
    for i, pair in enumerate(values):
        y = 217 + i*115
        _text(ax, 709, y, f"{'CD'[i//2]}   ·   Seed {SEEDS[i%2]}", 10.5, INK, True)
        for m, value in enumerate(pair):
            pos, end = y+32+32*m, 944+119*value/limit
            color = (BLUE, TEAL)[m]
            _text(ax, 709, pos, ("Target hit", "Exact answer")[m], 10.5, color)
            _line(ax, 944, pos, end, pos, color, 3)
            ax.plot(end, pos, marker="o", ms=6.5, color=color)
            _text(ax, 1147, pos, _signed(value), 11, color, True, "right")
    return fig


PAGES = (("01-paired-k72", _forest), ("02-absolute-rates", _rates),
         ("03-decoding", _decode), ("04-layouts", _layouts),
         ("05-budgets", _curves), ("06-relations", _relation))


def _check_labels(fig):
    """Catch clipped or overlapping text before saving either output format."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for t in fig.axes[0].texts:
        box = t.get_window_extent(renderer)
        _require(fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max), "Clipped figure label")
        for other, label in boxes:
            if box.overlaps(other):
                raise ValueError(f"Overlapping figure labels {label!r} and {t.get_text()!r}")
        boxes.append((box, t.get_text()))


def render(color: dict, relation: dict, output: Path) -> None:
    """Render an aggregate report in a fresh directory. Never interpolate input strings."""
    output = Path(output)
    if output.exists():
        raise FileExistsError("Output must be a fresh directory")
    _validate(color, relation=False)
    _validate(relation, relation=True)
    pdf = BytesIO()
    pages = {}
    meta = {"Creator": "TextAware", "CreationDate": None, "ModDate": None,
            "Title": "TextAware exploratory development replay"}
    with mpl.rc_context({"font.family": "DejaVu Sans", "text.usetex": False, "pdf.fonttype": 42,
                         "savefig.bbox": None, "figure.autolayout": False,
                         "figure.constrained_layout.use": False}), PdfPages(pdf, metadata=meta) as book:
        for name, draw in PAGES:
            fig = draw(relation if draw is _relation else color)
            _check_labels(fig)
            stream = BytesIO()
            fig.savefig(stream, format="png", dpi=160, metadata={"Software": "TextAware"})
            pages[name+".png"] = stream.getvalue()
            book.savefig(fig)
            fig.clear()
    pages["textaware-replay.pdf"] = pdf.getvalue()
    output.mkdir(parents=True, exist_ok=False)
    for name, payload in pages.items():
        with (output / name).open("xb") as out:
            out.write(payload)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    color, relation = (json.loads((args.stats / f"{name}.json").read_bytes()) for name in ("color", "relation"))
    render(color, relation, args.output)


if __name__ == "__main__":
    main()
