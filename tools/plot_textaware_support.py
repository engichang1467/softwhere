"""Draw the frozen K72 support and order diagnostic from one public summary.

python -m tools.plot_textaware_support summary.json --output NEW
Only the standard library and Matplotlib are required. No model imports.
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
TAGS = tuple(f"{arm}{seed}" for arm in ("LA", "LC", "LX") for seed in SEEDS)
PRIMARY = ("LC42/S", "LC43/S", "LC-LX42/S", "LC-LX43/S")
MODES = ("MN", "SN", "MR", "SR", "T")
INK, GRAY, RULE, PALE = "#162c41", "#486074", "#dce5eb", "#f3f7f9"
BLUE, TEAL, AMBER, PLUM = "#2857a4", "#00766d", "#ae4a19", "#78529e"
ARM = {"LA": BLUE, "LC": TEAL, "LX": AMBER}


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _fields(obj, keys):
    _check(type(obj) is dict and obj.keys() == set(keys), "Unexpected aggregate fields")


def _number(x):
    return type(x) in (int, float) and -1e42 <= x <= 1e42


def _validate(data):
    _fields(data, ("images", "seeds", "draws", "bootstrap_seed", "family_size", "passed", "arms", "effects"))
    for k, v in (("images", 64), ("draws", 20000), ("bootstrap_seed", 42), ("family_size", 4)):
        _check(type(data[k]) is int and data[k] == v, "Wrong panel or bootstrap design")
    _check(data["seeds"] == [42, 43] and all(type(v) is int for v in data["seeds"]), "Wrong seed order")
    _fields(data["arms"], TAGS)
    expected = {}
    for tag in TAGS:
        row = data["arms"][tag]
        _fields(row, ("margins", "wins", "ties", "order_changed", "set_changed", "jaccard"))
        for field in ("margins", "wins", "ties"):
            _fields(row[field], MODES)
        m = row["margins"]
        for mode in MODES:
            w, t = row["wins"][mode], row["ties"][mode]
            _check(_number(m[mode]) and type(w) is type(t) is int and min(w, t) >= 0 and w+t <= 128,
                   "Invalid margin or question counts")
            if t == 128:
                _check(m[mode] == 0, "All ties require zero margin")
            elif w == 0 or w+t == 128:
                _check(m[mode] > 0 if w else m[mode] < 0, "Inconsistent margin sign")
        ordered, sets, overlap = row["order_changed"], row["set_changed"], row["jaccard"]
        # Unequal K72 sets share at most 71 of 73 sites in the union.
        _check(type(ordered) is type(sets) is int and 0 <= sets <= ordered <= 64
               and _number(overlap) and 0 <= overlap <= 1
               and 1-sets/64-1e-12 <= overlap <= 1-2*sets/(73*64)+1e-12, "Invalid layout counts")
        # The producer verifies the same text-only controls across every checkpoint.
        _check(all(row[k]["T"] == data["arms"]["LA42"][k]["T"] for k in ("margins", "wins", "ties")),
               "Text-only control changed")
        if tag.startswith("LA"):
            _check(ordered == 0, "Image-only selection changed")
        if ordered == 0:
            _check(all(row[k][a] == row[k][b] for k in ("margins", "wins", "ties")
                       for a, b in (("MN", "SN"), ("MR", "SR"))), "Identical layout swap changed")
        support, native = m["MR"]-m["SR"], m["MN"]-m["SN"]
        expected.update({tag+"/S": support, tag+"/N": native, tag+"/O": native-support, tag+"/V": m["MR"]-m["T"]})
    for seed in SEEDS:
        expected[f"LC-LX{seed}/S"] = expected[f"LC{seed}/S"] - expected[f"LX{seed}/S"]
    effects = data["effects"]
    _fields(effects, expected)
    for name, value in expected.items():
        e = effects[name]
        _fields(e, ("mean", "lo", "hi", "adj_lo", "adj_hi"))
        _check(all(_number(e[k]) for k in ("mean", "lo", "hi")) and e["lo"] <= e["hi"]
               and math.isclose(e["mean"], value, rel_tol=1e-9, abs_tol=1e-9), "Inconsistent paired effect")
        if name in PRIMARY:
            _check(_number(e["adj_lo"]) and _number(e["adj_hi"])
                   and e["adj_lo"] <= e["lo"] <= e["hi"] <= e["adj_hi"], "Invalid adjusted interval")
        else:
            _check(e["adj_lo"] is e["adj_hi"] is None, "Unexpected adjustment")
        tag, effect = name.split("/")
        if tag in TAGS and data["arms"][tag]["order_changed"] == 0 and effect != "V":
            _check(all(v == 0 for v in e.values() if v is not None), "Identical layout contrast must vanish")
    _check(data["passed"] is all(effects[k]["adj_lo"] > 0 for k in PRIMARY), "Wrong support decision")


def _text(ax, x, y, value, size=10.5, color=INK, bold=False, align="left"):
    ax.text(x, y, value, va="center", ha=align, fontsize=size, color=color,
            weight="bold" if bold else "normal", zorder=6)


def _mid(ax, x, y, value, size=10.5, color=INK, bold=False):
    _text(ax, x, y, value, size, color, bold, "center")


def _rect(ax, x, y, w, h, color):
    ax.add_patch(Rectangle((x, y), w, h, fc=color, ec="none"))


def _line(ax, x, y, end, bottom, color=RULE, width=1):
    ax.plot([x, end], [y, bottom], lw=width, color=color, solid_capstyle="butt")


def _page(index, title, description, notes):
    fig = Figure(figsize=(12, 7.6), dpi=125, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(760, 0))
    ax.set_axis_off()
    _rect(ax, 34, 22, 6, 15, TEAL)
    _text(ax, 51, 30, "TEXTAWARE   /   FROZEN K72   /   EXPLORATORY COLOR REPLAY", 10, TEAL, True)
    _text(ax, 1166, 30, "64 development images   ·   2 questions each   ·   Seeds 42 and 43", 10, GRAY, True, "right")
    _text(ax, 34, 65, title, 21, INK, True)
    _text(ax, 35, 99, description, 11, GRAY)
    _line(ax, 34, 120, 1166, 120)
    _line(ax, 34, 683, 1166, 683)
    for i, line in enumerate(notes):
        _text(ax, 35, 706+23*i, line, 9.9, GRAY)
    _text(ax, 1166, 718, f"{index:02} / 04", 10.5, TEAL, True, "right")
    return fig, ax


def _fmt(x):
    if x == 0:
        return "0.000"
    spec = "+.3f" if .001 <= abs(x) < 100 else "+.1e"
    return format(x, spec).replace("-", "−")


def _limits(e, adjusted=False):
    lo, hi = ("adj_lo", "adj_hi") if adjusted else ("lo", "hi")
    return f"[{_fmt(e[lo])}, {_fmt(e[hi])}]"


def _scale(effects):
    extent = max(abs(v) for e in effects for v in e.values() if v is not None)
    if not extent:
        return 1.
    order = 10**math.floor(math.log10(max(1e-300, extent)))
    return math.ceil(2.1*extent/order)*order/2 or order


def _axis(ax, center, radius, top, bottom, limit):
    for i in (-1, 0, 1):
        x = center+i*radius
        _line(ax, x, top, x, bottom, GRAY if i == 0 else RULE, .8)
        _mid(ax, x, bottom+15, f"{limit*i:.3g}".replace("-", "−"), 9, GRAY)


def _forest(ax, e, y, center, radius, limit, color, seed, adjusted=False):
    def pos(key):
        return center + radius*(e[key]/limit)
    if adjusted:
        _line(ax, pos("adj_lo"), y, pos("adj_hi"), y, color, 1.5)
        for bound in ("adj_lo", "adj_hi"):
            _line(ax, pos(bound), y-6, pos(bound), y+6, color, 1.5)
    _line(ax, pos("lo"), y, pos("hi"), y, color, 5 if adjusted else 2)
    ax.plot(pos("mean"), y, marker="o" if seed == 42 else "D", ms=9 if adjusted else 6.6,
            mec="white", mfc=color, zorder=5)


def _primary(data):
    fig, ax = _page(1, "Question-matched sites in raster order",
        "Support S compares own and swapped sites after raster sorting. The outcome is the true color’s log probability minus the foil’s, in nats.",
        ("Each bootstrap draw resamples images with both questions together across all fits. The 20,000 draws use seed 42. Fit seeds stay separate.",
         "All four 98.75% intervals are two-sided. Every lower limit must exceed zero. A larger margin need not improve answer accuracy."))
    rows = [data["effects"][k] for k in PRIMARY]
    count = sum(e["adj_lo"] > 0 for e in rows)
    _rect(ax, 34, 137, 1132, 74, PALE)
    _text(ax, 50, 174, f"{count} / 4", 20, TEAL if data["passed"] else INK, True)
    _text(ax, 152, 160, "Adjusted lower limits above zero", 11, INK, True)
    _text(ax, 152, 187, "Exploratory criterion met" if data["passed"] else "Exploratory criterion missed", 10.5, GRAY)
    _line(ax, 524, 148, 524, 200)
    _text(ax, 546, 160, "LC used the recipient question during localized selector training.", 11, TEAL, True)
    _text(ax, 546, 187, "LX used the partner question. S(LC) − S(LX) compares their effects.", 10.5, GRAY)
    for x, text in ((100, "Contrast"), (199, "Seed"), (447, "Margin change (nats)"),
                    (704, "Mean"), (855, "Nominal 95%"), (1056, "Adjusted 98.75%")):
        _mid(ax, x, 245, text, 10, GRAY, True)
    _rect(ax, 34, 267, 1132, 144, PALE)
    _line(ax, 34, 421, 1166, 421)
    limit = _scale(rows)
    _axis(ax, 447, 184, 267, 575, limit)
    for i, e in enumerate(rows):
        seed = SEEDS[i%2]
        y = 303 + 72*i + 20*(i//2)
        color = TEAL if i < 2 else PLUM
        if i%2 == 0:
            _mid(ax, 100, y+36, "S(LC)" if i == 0 else "S(LC) − S(LX)", 11, color, True)
        _mid(ax, 199, y, str(seed), 11)
        _forest(ax, e, y, 447, 184, limit, color, seed, True)
        _mid(ax, 704, y, _fmt(e["mean"]), 10.5, color, True)
        _mid(ax, 855, y, _limits(e), 9.5)
        _mid(ax, 1056, y, _limits(e, True), 9.5, INK, True)
    _line(ax, 52, 638, 140, 638, BLUE, 1.5)
    for x in (52, 140):
        _line(ax, x, 632, x, 644, BLUE, 1.5)
    _line(ax, 75, 638, 117, 638, BLUE, 5)
    _text(ax, 162, 638, "Thick line   95% paired interval", 10.5, INK, True)
    _text(ax, 475, 638, "Capped line   98.75% Bonferroni interval", 10.5, INK, True)
    _text(ax, 1160, 638, "Family level   95%", 10.5, GRAY, True, "right")
    return fig


def _effects(data):
    fig, ax = _page(2, "Support, ordering and the native margin gap",
        "Each contrast subtracts whole true-minus-foil margins. N = S + O for each fit and seed. Lines show nominal 95% paired intervals.",
        ("M and S in condition codes denote own and swapped layouts. N and R denote native and raster order. T uses the question alone.",
         "The decoder may be more familiar with native order. Extracted tokens may retain global context. The V panel uses its own scale."))
    effects = data["effects"]
    common = _scale([{k: effects[f"{t}/{m}"][k] for k in ("mean", "lo", "hi")} for t in TAGS for m in "SON"])
    panels = (("S", "Support", "MR − SR"), ("O", "Ordering interaction", "N − S"),
              ("N", "Native gap", "MN − SN"), ("V", "Image conditioning", "MR − T"))
    for j, (key, title, formula) in enumerate(panels):
        x, y = 34 + 576*(j%2), 134 + 271*(j//2)
        rows = [effects[f"{tag}/{key}"] for tag in TAGS]
        limit = _scale(rows) if key == "V" else common
        _rect(ax, x, y, 556, 36, PALE)
        _text(ax, x+10, y+18, title, 11.7, INK, True)
        _text(ax, x+543, y+18, f"{key} = {formula}", 11.5, BLUE, True, "right")
        for dx, label in ((42, "Fit"), (185, "Change (nats)"), (328, "Mean"), (467, "95% interval")):
            _mid(ax, x+dx, y+55, label, 9.6, GRAY, True)
        _axis(ax, x+185, 99, y+70, y+232, limit)
        for i, (tag, e) in enumerate(zip(TAGS, rows)):
            pos, color = y+83.5+i*27, ARM[tag[:2]]
            if i in (2, 4):
                _line(ax, x, pos-13.5, x+555, pos-13.5)
            _text(ax, x+10, pos, tag[:2]+"   "+tag[2:], 9.5, color, True)
            _forest(ax, e, pos, x+185, 99, limit, color, SEEDS[i%2])
            _mid(ax, x+328, pos, _fmt(e["mean"]), 9.1, color, True)
            _mid(ax, x+467, pos, _limits(e), 9.1)
    return fig


def _stack(ax, x, y, w, counts, colors, h):
    total = sum(counts)
    for n, c in zip(counts, colors, strict=True):
        width = w*n/total
        _rect(ax, x, y-h/2, width, h, c)
        x += width


def _margins(data):
    fig, ax = _page(3, "How often does the true color outrank the foil?",
        "Every prompt is scored against two fixed answers. Each cell shows the mean margin in nats, then strict wins and ties among 128 questions.",
        ("The foil is the other question’s color on the same image. Each score sums reference token log probabilities and excludes the end token.",
         "Longer answers can have different total scores. A positive margin means the reference outranked this foil. No answers were generated."))
    colors = (TEAL, "#ecaa4f", "#c7d4df")
    for x, key, color in zip((35, 211, 364), ("Strict win", "Tie", "Loss"), colors):
        _rect(ax, x, 142, 19, 11, color)
        _text(ax, x+27, 147, key, 10.2, INK, True)
    _text(ax, 1166, 147, "Each bar spans all 128 questions", 10.3, GRAY, True, "right")
    labels = ("Own · native", "Swap · native", "Own · raster", "Swap · raster", "Text only")
    for j, (mode, title) in enumerate(zip(MODES, labels)):
        cx = 234+207*j
        _mid(ax, cx, 185, f"{mode}    {title}", 10.8, INK, True)
        _mid(ax, cx-49, 212, "Mean", 9.5, GRAY, True)
        _mid(ax, cx+49, 212, "Win / tie", 9.5, GRAY, True)
    _mid(ax, 81, 212, "Fit", 10, GRAY, True)
    for i, tag in enumerate(TAGS):
        row, y = data["arms"][tag], 268+73*i
        if i%2 == 0:
            _rect(ax, 34, y-36, 1132, 72, PALE)
            _line(ax, 34, y-36, 1166, y-36)
        _text(ax, 41, y, tag[:2]+"   "+tag[2:], 11.3, ARM[tag[:2]], True)
        for j, mode in enumerate(MODES):
            cx = 234+207*j
            wins, ties = row["wins"][mode], row["ties"][mode]
            _line(ax, cx-103, y-29, cx-103, y+29)
            _mid(ax, cx-49, y-11, _fmt(row["margins"][mode]), 10.1, INK, True)
            _mid(ax, cx+49, y-11, f"{wins} / {ties}", 10.2, GRAY)
            _stack(ax, cx-88, y+14, 176, (wins, ties, 128-wins-ties), colors, 10)
    return fig


def _layouts(data):
    fig, ax = _page(4, "How often do the two questions select different sites?",
        "Each image contributes two ordered selections of 72 sites. The bars split 64 images into three mutually exclusive outcomes per fit.",
        ("Raster order sorts the projected media by flat site ID after extraction. The recipient prompt and the image stay fixed for every visual swap.",
         "The extractor can retain global context. Reordering can change decoder familiarity, so the contrasts cannot establish why a margin changed."))
    colors = ("#cad7e1", PLUM, BLUE)
    for x, key, color in zip((35, 222, 438), ("Same sequence", "Reordered only", "Different set"), colors):
        _rect(ax, x, 144, 18, 12, color)
        _text(ax, x+27, 150, key, 10.5, INK, True)
    _text(ax, 1166, 150, "Sequence changes include set changes", 10, GRAY, True, "right")
    for x, value in ((75, "Fit"), (330, "Layout mix"), (620, "Counts in legend order"),
                     (817, "Sequence Δ"), (948, "Set Δ"), (1088, "Jaccard")):
        _mid(ax, x, 187, value, 10.2, INK, True)
    for x, value in ((330, "64 images"), (620, "Same  /  Reordered  /  Different"),
                     (817, "Images / 64"), (948, "Images / 64"), (1088, "Mean overlap (%)")):
        _mid(ax, x, 208, value, 9, GRAY)
    for i, tag in enumerate(TAGS):
        row, y = data["arms"][tag], 247+44*i
        if i%2 == 0:
            _line(ax, 34, y-22, 1166, y-22)
        _text(ax, 41, y, tag[:2]+"   "+tag[2:], 11, ARM[tag[:2]], True)
        ordered, sets = row["order_changed"], row["set_changed"]
        counts = (64-ordered, ordered-sets, sets)
        _stack(ax, 143, y, 374, counts, colors, 15)
        _mid(ax, 620, y, "   /   ".join(map(str, counts)), 10.5)
        _mid(ax, 817, y, f"{ordered} / 64", 11, PLUM, True)
        _mid(ax, 948, y, f"{sets} / 64", 11, BLUE, True)
        _mid(ax, 1088, y, f"{100*row['jaccard']:.2f}", 11)
    _rect(ax, 34, 503, 1132, 161, PALE)
    _text(ax, 52, 530, "Selector inputs during localized training", 11.5, INK, True)
    for i, (arm, label) in enumerate((("LA", "Image only"), ("LC", "Recipient question"), ("LX", "Partner question"))):
        _text(ax, 52, 568+i*33, arm, 10.8, ARM[arm], True)
        _text(ax, 107, 568+i*33, label, 10.8)
    _line(ax, 458, 522, 458, 645)
    _text(ax, 482, 530, "How to read the layout counts", 11.5, INK, True)
    for i, line in enumerate(("Reordered only means the same 72 sites in a different sequence.",
                              "Jaccard is intersection size divided by union size, averaged over images.",
                              "LA selects from the image alone, so both questions receive the same sites.")):
        _text(ax, 482, 568+i*33, line, 10.3)
    return fig


PAGES = (("01-support.png", _primary), ("02-effects.png", _effects),
         ("03-margins.png", _margins), ("04-layouts.png", _layouts))


def _check_labels(fig):
    fig.canvas.draw()
    renderer, boxes = fig.canvas.get_renderer(), []
    for label in fig.axes[0].texts:
        box = label.get_window_extent(renderer)
        _check(fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max), "Clipped plot label")
        for other, name in boxes:
            if box.overlaps(other):
                raise ValueError(f"Overlapping labels {name!r} and {label.get_text()!r}")
        boxes.append((box, label.get_text()))


def render(data: dict, output: Path):
    """Validate the public aggregate and draw four pages into a fresh directory."""
    _validate(data)
    _check(str(output).strip(), "Empty output directory")
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError("Use a fresh output directory")
    meta = {"Creator": "TextAware", "Title": "Frozen K72 support and order",
            "CreationDate": None, "ModDate": None}
    defaults = {k: v for k, v in mpl.rcParamsDefault.items() if k != "backend"}
    defaults.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "text.usetex": False})
    files, pdf = {}, BytesIO()
    with mpl.rc_context(defaults), PdfPages(pdf, metadata=meta) as book:
        for name, draw in PAGES:
            fig = draw(data)
            _check_labels(fig)
            buf = BytesIO()
            fig.savefig(buf, format="png", dpi=125, metadata={"Software": "TextAware"})
            files[name] = buf.getvalue()
            book.savefig(fig)
            fig.clear()
    files["support.pdf"] = pdf.getvalue()
    output.mkdir(parents=True, exist_ok=False)
    for name, blob in files.items():
        with (output/name).open("xb") as stream:
            stream.write(blob)


def _unique(items):
    obj = dict(items)
    _check(len(obj) == len(items), "Duplicate summary field")
    return obj


def _path(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("Expected a nonempty path")
    return Path(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("summary", type=_path)
    parser.add_argument("--output", type=_path, required=True)
    args = parser.parse_args(argv)
    with args.summary.open("rb") as stream:
        blob = stream.read(131073)
    _check(len(blob) <= 131072, "Unexpected aggregate size")
    render(json.loads(blob, object_pairs_hook=_unique), args.output)


if __name__ == "__main__":
    main()
