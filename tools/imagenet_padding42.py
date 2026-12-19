"""Compare realized and padded patch counts with H5 training time, by GRPO stage."""

from itertools import pairwise
from statistics import correlation, median

from matplotlib.ticker import LogLocator, MaxNLocator, StrMethodFormatter

from tools.imagenet_report41 import BLUE, H, INK, MUTED, Page, RUST, TEAL, W, fmt
from tools.imagenet_summary42 import _PATCHES, _STAGES, _exposure, _number


_STYLE = {
    "grpo6": ("GRPO 6", BLUE, "o"),
    "grpo18": ("GRPO 6 + 18", RUST, "^"),
    "grpo37": ("GRPO 6 + 18 + 37", TEAL, "s"),
}


def _windows(journal):
    groups = {phase: [] for phase in _STYLE}
    # A short or masked window still sets the starting point of the next one.
    for start, step in pairwise(sorted(journal)):
        row = journal[step]
        phase = row.get("train/phase")
        if phase not in groups or step - start != 100 or row.get("train/window_images") != 12_800:
            continue
        begin, end, grid = _STAGES[phase]
        if not (begin <= start < step <= end and row.get("train/grid") == grid):
            continue
        if _exposure(step) - _exposure(start) != 12_800:
            continue
        k = _number(row.get("train/keep"), 1, _PATCHES)
        capacity = _number(row.get("train/capacity"), k, _PATCHES)
        seconds = _number(row.get("timing/window_seconds"))
        if not seconds:
            raise ValueError("Expected a positive GRPO window duration")
        groups[phase].append((k, capacity, seconds * 1000 / 100))
    return {phase: list(zip(*rows)) for phase, rows in groups.items() if rows}


def _rho(x, y):
    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return correlation(x, y, method="ranked")


def padding_page(journal):
    """Return an unnumbered report page and JSON-safe statistics by retained phase."""
    groups = _windows(journal)
    if not any(len(ms) >= 2 for _, _, ms in groups.values()):
        return None, {}

    page = Page("Patch selection, padding and training time",
                "Each point covers 100 optimizer updates and 12,800 valid images at one grid stage. "
                "Timing uses the slowest of four synchronized ranks.", pr=42)
    page.text(36, 143, "GRPO training windows", 15, INK, True)
    axes = [page.axes(left, 177, 448, 239) for left in (96, 652)]
    axes[1].sharey(axes[0])
    summary, rows = {}, []
    for phase, (k, capacity, ms) in groups.items():
        label, color, marker = _STYLE[phase]
        for ax, x in zip(axes, (k, capacity), strict=True):
            ax.scatter(x, ms, s=17, color=color, marker=marker, alpha=.52, linewidths=0, label=label)
        selected, padded = _rho(k, ms), _rho(capacity, ms)
        med_k, med_cap, med_ms = median(k), median(capacity), median(ms)
        summary[phase] = dict(windows=len(ms), median_k=med_k, median_capacity=med_cap,
                              median_ms=med_ms, rho_selected=selected, rho_padded=padded)
        rows.append([label, f"{len(ms):,}", fmt(med_k, 1), fmt(med_cap, 1),
                     fmt(med_ms, 1), fmt(selected, 3), fmt(padded, 3)])

    page.fig.legend(*axes[0].get_legend_handles_labels(), loc="center right",
                    bbox_to_anchor=(1116/W, 1-143/H), ncols=len(groups), frameon=False,
                    handletextpad=.3, labelcolor=INK, fontsize=11, markerscale=2)
    for ax, label in zip(axes, ("Mean selected K", "Mean padded capacity"), strict=True):
        ax.set_ylabel("Time (ms/update)", color=MUTED)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.margins(x=.05, y=.07)
        ax.set_xlabel(label + " (patches per draw)", color=MUTED, labelpad=6)
    # Early high-K windows otherwise compress most of the later points into a thin strip.
    low, high = axes[0].dataLim.intervalx
    if high >= 3 * low:
        axes[0].set_xscale("log")
        subs = (1, 1.5, 2.5, 4, 6) if high < 40 * low else (1, 2, 5)
        axes[0].xaxis.set_major_locator(LogLocator(subs=subs))
        axes[0].xaxis.set_major_formatter(StrMethodFormatter("{x:,g}"))
        axes[0].minorticks_off()
        axes[0].set_xlabel("Mean selected K (patches per draw, log scale)", color=MUTED, labelpad=6)

    page.section(496, "Within-stage Spearman correlations",
                 "Each ρ compares the indicated count with time per update. A dash indicates a constant series.")
    page.table(534, [43, 341, 486, 644, 803, 960, 1108],
               ["Active grids", "Windows", "Median selected K", "Median padded K",
                "Median ms/update", "ρ selected", "ρ padded"],
               rows, 32)
    page.text(36, 673, "Selected K counts retained patches. Padded K rounds the batch maximum for each of eight draws "
              "up to 256, 512 or 1,369 slots per image.", 12, MUTED)
    page.text(36, 704, "Time includes input and optimizer work. Training progress can affect both K and time, "
              "so these associations cannot establish causality.", 12, MUTED)
    return page, summary
