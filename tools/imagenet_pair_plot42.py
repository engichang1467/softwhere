"""Paired ImageNet-1K validation figures from public PR42 checkpoint aggregates."""

from math import isclose

from matplotlib.ticker import MaxNLocator

from tools.imagenet_report41 import BLUE, INK, LINE, MUTED, Page, TEAL


def _signed(x):
    # Interpolated bootstrap bounds can be much smaller than one image in pp.
    if x == 0:
        return "0.000"
    label = f"{x:+.3g}" if abs(x) < .001 else f"{x:+.3f}"
    return label.replace("-", "−")


def _counts(label, row, n):
    both, gained, lost, neither = (row[k] for k in ("both", "gained", "lost", "neither"))
    if (row["n"] != n or any(type(v) is not int or v < 0 for v in (both, gained, lost, neither))
            or both + gained + lost + neither != n
            or not isclose(row["delta_pp"], 100 * (gained - lost) / n, rel_tol=0, abs_tol=1e-10)):
        raise ValueError(f"Inconsistent paired counts for {label}")
    return [label, f"{n:,}", f"{100 * (both + lost) / n:.3f}", f"{100 * (both + gained) / n:.3f}",
            f"{gained:,}", f"{lost:,}", f"{both:,}", f"{neither:,}"]


def pair_page(comparisons):
    """Return an unnumbered Page from tools.imagenet_pair_stats42.paired()."""
    page = Page("Paired validation accuracy at two checkpoints",
                "Final native accuracy at epoch 35 minus dense accuracy at epoch 15 on the same images. "
                "Positive differences favor the final checkpoint.", pr=42)
    page.section(142, "Accuracy change in percentage points",
                 "Dots show paired differences. Thick bars show nominal intervals. Capped lines show simultaneous intervals.")
    page.text(43, 181, "Metric and split", 10.5, MUTED, True)
    for x, name, color in [(747, "Change", INK), (919, "Nominal 95% CI", TEAL), (1108, "Simultaneous 95% CI", BLUE)]:
        page.text(x, 181, name, 10.5, color, True, right=True)

    ax = page.axes(179, 193, 466, 168)
    ax.set_ylim(3.5, -.5)
    ax.set_yticks([])
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.grid(axis="x", color=LINE, lw=.75)
    ax.axvline(0, color=MUTED, lw=1.2, ls="--")
    rows = []
    xmin = xmax = 0.
    for metric, name in (("top1", "Top-1"), ("top5", "Top-5")):
        for split, n in (("official", 50_000), ("disjoint", 49_201)):
            label = f"{name}   /   {split.title()}"
            row = comparisons[split][metric]
            i = len(rows)
            rows.append(_counts(label, row, n))
            delta = row["delta_pp"]
            lo, hi = row["low_pp"], row["high_pp"]
            outer_lo, outer_hi = row["adj_low_pp"], row["adj_high_pp"]
            if not -100 <= outer_lo <= lo <= hi <= outer_hi <= 100:
                raise ValueError(f"Invalid paired intervals for {label}")
            xmin, xmax = min(xmin, outer_lo, delta), max(xmax, outer_hi, delta)
            ax.plot([outer_lo, outer_hi], [i, i], color=BLUE, lw=1.8, marker="|", ms=10, mew=1.8)
            ax.plot([lo, hi], [i, i], color=TEAL, lw=6, solid_capstyle="butt")
            ax.plot(delta, i, "o", color=INK, ms=8, mec="white", mew=1.2)
            y = 214 + 42 * i
            page.text(43, y, label, 11.5, INK, True)
            page.text(747, y, _signed(delta), 12, INK, True, right=True)
            page.text(919, y, f"[{_signed(lo)}, {_signed(hi)}]", 11.5, TEAL, right=True)
            page.text(1108, y, f"[{_signed(outer_lo)}, {_signed(outer_hi)}]", 11.5, BLUE, right=True)

    pad = .06 * (xmax - xmin) or .01
    ax.set_xlim(xmin - pad, xmax + pad)
    page.text(36, 398, "The dashed line marks zero. An interval that touches or crosses it is compatible "
              "with no change in accuracy.", 11, MUTED)
    page.section(437, "Image counts by outcome",
                 "Gained means only the final checkpoint was correct. Lost means only the dense checkpoint was correct.")
    page.table(472, [43, 303, 437, 555, 674, 777, 927, 1108],
               ["Metric and split", "Images", "Dense %", "Final %", "Gained", "Lost", "Both correct", "Neither correct"],
               rows, 31)
    page.text(36, 640, "The disjoint subset excludes 799 validation images with byte-identical training matches. "
              "The two splits share the remaining 49,201 images.", 12, MUTED)
    page.text(36, 668, "Each split uses 20,000 paired image bootstrap resamples at seed 42. "
              "Nominal bounds use percentiles 2.5 and 97.5.", 12, MUTED)
    page.text(36, 696, "Bonferroni bounds use percentiles 0.625 and 99.375 across four comparisons. "
              "Interval overlap does not test for a difference between splits.", 12, MUTED)
    page.text(36, 724, "Intervals reflect image sampling for one run. Training and inference both changed, "
              "so the comparison cannot isolate the effect of GRPO alone.", 12, MUTED)
    return page
