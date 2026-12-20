"""Small, deterministic publishing helpers for the paired K72 audit."""

from contextlib import contextmanager
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np


INK, MUTED = "#182D44", "#526579"
PINE, NAVY = "#007766", "#2859A1"
RUST, OCHRE = "#BC4531", "#9C6406"
LIGHT, PAPER, LINE = "#EDF2F6", "#FFFFFF", "#D8E0E8"
VIOLET = "#654999"
COLORS = (NAVY, PINE)
WIDTH, HEIGHT, DPI = 14.4, 9, 130


def style():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11.5, "font.weight": "regular",
        "text.color": INK, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
        "axes.titleweight": "bold", "axes.titlepad": 13, "axes.titlesize": 14.5,
        "axes.edgecolor": LINE, "figure.facecolor": PAPER, "axes.facecolor": PAPER,
        "axes.spines.top": False, "axes.spines.left": False, "axes.spines.right": False,
        "axes.axisbelow": True, "axes.grid": False, "grid.color": LINE, "grid.linewidth": .8,
        "xtick.color": MUTED, "ytick.color": INK, "ytick.major.size": 0,
        "xtick.major.size": 0, "xtick.major.pad": 7, "ytick.major.pad": 7,
        "legend.frameon": False, "legend.fontsize": 11, "lines.solid_capstyle": "round",
        "pdf.fonttype": 42, "axes.unicode_minus": True, "mathtext.default": "regular",
        "savefig.dpi": DPI, "figure.dpi": 100, "pdf.compression": 8,
    })


def signed(num, places=2):
    return f"{num:+,.{places}f}".replace("-", "−")


def note(f, x, y, name, size=12, color=INK, bold=False, align="left", **kw):
    return f.text(x, y, name, size=size, weight="bold" if bold else "regular",
                  color=color, va="center", ha=align, **kw)


def rule(f, x, end, y, color=LINE, lw=1):
    f.add_artist(Line2D([x, end], [y, y], color=color, linewidth=lw,
                        transform=f.transFigure, solid_capstyle="butt"))


def panel(f, x, y, w, h, text=None):
    ax = f.add_axes((x, y, w, h))
    if text:
        ax.set_title(text, loc="left")
    return ax


def seed_title(ax, seed):
    ax.set_title(f"Seed {seed}", loc="left", color=COLORS[int(seed)-42])


def legend(f, entries, x=.052, y=.733, spacing=.2):
    for i, (label, color) in enumerate(entries):
        xx = x + i * spacing
        f.add_artist(Rectangle((xx, y-.007), .009, .014, color=color,
                               transform=f.transFigure, linewidth=0))
        note(f, xx+.016, y, label, 11.5, color, True)


def page(label, headline, deck, section, serial, total, footer, series="K72   /   LIVE REPLAY"):
    f = plt.figure(figsize=(WIDTH, HEIGHT), layout=None)
    rule(f, .05, .088, .939, PINE, 4)
    note(f, .098, .939, "SOFTWHERE    /    55     ·     " + series, 11.5, PINE, True)
    note(f, .948, .939, f"{section.upper()}     •     {serial:02d} / {total:02d}",
         11.5, MUTED, True, "right")
    note(f, .05, .864, headline, 23.6, INK, True)
    note(f, .051, .806, deck, 12.8, MUTED)
    rule(f, .05, .948, .162)
    note(f, .051, .125, label, 12.3, INK, True)
    for i, line in enumerate(footer):
        note(f, .051, .084-.032*i, line, 10.7, MUTED)
    return f


def check(f):
    """Catch canvas clipping and text collisions before emitting any files."""
    f.canvas.draw()
    renderer = f.canvas.get_renderer()
    w, h = f.get_size_inches() * f.dpi
    boxes = []
    for obj in f.findobj(mpl.text.Text):
        if (not obj.get_visible() or not obj.get_text().strip()):
            continue
        box = obj.get_window_extent(renderer)
        if box.width < .1 or box.height < .1:
            continue
        if box.x0 < 3 or box.y0 < 3 or box.x1 > w-3 or box.y1 > h-3:
            raise ValueError(f"Outside canvas {obj.get_text()!r}")
        # The same string may be a hidden tick label in Matplotlib.
        trimmed = box.expanded(.94, .87)
        for other, name in boxes:
            if other.overlaps(trimmed) and name != obj.get_text():
                raise ValueError(f"Text collision {name!r} / {obj.get_text()!r}")
        boxes.append((trimmed, obj.get_text()))


@contextmanager
def document(out, name, title):
    style()
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=False)
    metadata = dict(Title=title, Author="SoftWhere", CreationDate=None, ModDate=None)
    with PdfPages(folder / (name + ".pdf"), metadata=metadata) as pdf:
        def save(figure, filename):
            check(figure)
            figure.savefig(folder / (filename + ".png"), metadata={"Software": "SoftWhere"})
            pdf.savefig(figure)
            plt.close(figure)
            print("Checked", filename, flush=True)
        yield save
