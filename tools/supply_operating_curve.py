"""Exact supply planning for a retired pilot of whole donor blocks.

The caller supplies population sizes only. No roster, sampling or empirical
outcomes enter this calculation. Each scenario fixes the number K of eligible
blocks *before* sampling and assumes complete adjudication of the pilot.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from math import comb
from pathlib import Path

PILOT = 200
DEMAND = 1600 + 128
ALPHA_DENOM = 20  # Separate inclusive one-sided tests at 1/20 each.
RATES = (60, 70, 80, 90, 95, 100)


@dataclass(frozen=True)
class Design:
    total: int
    maximum_for_stop: int | None
    minimum_successes: int | None


def minimum_population() -> int:
    """Smallest N where a perfect sample can reject 1,727 remaining successes."""
    limit = ALPHA_DENOM * comb(DEMAND + PILOT - 1, PILOT)
    n = DEMAND + PILOT
    while comb(n, PILOT) < limit:
        n += 1
    return n


def cutoff(total: int) -> Design:
    """Invert both tails exactly, independently of tools.flickr_supply.

    Mark the 200 sampled positions in a uniformly shuffled population. Let T
    count marks before the D-th unmarked position (D = residual demand).
    T=x puts that position at D+x, with x marks before it. Thus P(T>=x)
    equals the hypergeometric upper tail at K=D+x-1, and P(T<=x) equals
    the lower tail at K=D+x. All 201 boundary tests use one integer CDF.
    """
    if type(total) is not int or total < 0:
        raise ValueError("expected a nonnegative integer block count")
    if total < PILOT:
        return Design(total, None, None)  # No sample of the specified size.
    if total - PILOT < DEMAND:
        return Design(total, PILOT, None)  # Structural shortfall regardless of outcomes.

    ways = comb(total, PILOT)
    cumulative = 0
    stop, passed = -1, None
    for x in range(PILOT + 1):
        if passed is None and ALPHA_DENOM * (ways - cumulative) <= ways:
            passed = x
        cumulative += comb(DEMAND + x - 1, x) * comb(total - DEMAND - x, PILOT - x)
        if ALPHA_DENOM * cumulative <= ways:
            stop = x
    if cumulative != ways or (passed is not None and stop >= passed):
        raise ArithmeticError("inconsistent boundary distribution")
    return Design(total, stop, passed)


def probabilities(design: Design, eligible: int) -> dict:
    """Enumerate X given N,K. A useful pass must leave K-X >= DEMAND.

    False pass is joint mass, distinct from the risk conditional on passing.
    Retain integer counts until the final division, including for rare tails.
    """
    n = design.total
    if n < PILOT or type(eligible) is not int or not 0 <= eligible <= n:
        raise ValueError("invalid population or eligible count")
    ways = comb(n, PILOT)
    mass = [comb(eligible, x) * comb(n - eligible, PILOT - x) for x in range(PILOT + 1)]
    if sum(mass) != ways:
        raise ArithmeticError("hypergeometric mass mismatch")

    # Slice boundaries are exclusive. For a fixed K, drawing too many
    # successes can exhaust the remaining supply even when the test passes.
    first_pass = design.minimum_successes if design.minimum_successes is not None else PILOT + 1
    after_stop = design.maximum_for_stop + 1
    after_enough = max(0, eligible - DEMAND + 1)
    useful = sum(mass[first_pass:after_enough])
    false = sum(mass[max(first_pass, after_enough):])
    false_stop = sum(mass[:min(after_stop, after_enough)])
    if ALPHA_DENOM * max(false, false_stop) > ways:
        raise ArithmeticError("directional error exceeds its bound")
    return {
        "eligible": eligible,
        "pass": (useful + false) / ways,
        "useful_pass": useful / ways,
        "false_pass": false / ways,
        "false_given_pass": false / (useful + false) if useful + false else None,
        "stop": sum(mass[:after_stop]) / ways,
        "false_stop": false_stop / ways,
        "inconclusive": sum(mass[after_stop:first_pass]) / ways,
        "enough_remaining": sum(mass[:after_enough]) / ways,
    }


def report(designs: list[Design]) -> dict:
    rows = []
    for design in designs:
        n = design.total
        scenarios = []
        if n >= PILOT:
            for rate in RATES:
                scenarios.append(dict(assumed_pct=rate, **probabilities(design, n * rate // 100)))
        rows.append(dict(
            **asdict(design),
            remaining=n - PILOT if n >= PILOT else None,
            structurally_possible=n >= PILOT + DEMAND,
            pass_attainable=design.minimum_successes is not None,
            scenarios=scenarios,
        ))
    return dict(
        scope="Hypothetical supply only. Uniform whole-block sampling without replacement.",
        pilot_retired=PILOT,
        required_after_retirement=DEMAND,
        minimum_structural_population=PILOT + DEMAND,
        minimum_pass_population=minimum_population(),
        alpha_per_tail=1 / ALPHA_DENOM,
        eligibility="K = floor(total * assumed_pct / 100). Complete pilot adjudication.",
        probabilities=f"Given K, sum over pilot counts X. useful_pass requires pass and K-X >= {DEMAND}, "
                      f"false_pass requires pass and K-X < {DEMAND}. Only false_given_pass "
                      "conditions on passing and is null if passing is impossible.",
        populations=rows,
    )


def figure(designs: list[Design]):
    """Draw exact scenario probabilities on a grid. Only PNG output needs matplotlib."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import PercentFormatter

    ink, muted, grid = "#122d43", "#466075", "#dce5ec"
    colors = ("#006b65", "#ac4900", "#5343ae", "#0069ae", "#a32860", "#617012")
    height = max(6.6, 4.95 + .48 * len(designs))
    fig = Figure(figsize=(12.8, height), facecolor="white")
    FigureCanvasAgg(fig)

    # Anchor the header and footer in inches so extra populations can extend the table.
    def label(x, y, text, size=10, color=muted, bold=False, align="left"):
        fig.text(x, 1 - y / height, text, fontsize=size, ha=align, va="center",
                 color=color, weight="bold" if bold else "normal")

    label(.056, .35, "SUPPLY PLANNING   /   HYPOTHETICAL SCENARIOS", 10, colors[0], True)
    label(.056, .80, "Chance of passing with enough blocks left", 22, ink, True)
    label(.056, 1.23, f"A useful pass clears the one-sided 95% test and leaves at least "
          f"{DEMAND:,} eligible blocks after retiring all {PILOT} pilot blocks.", 11)
    ax = fig.add_axes([.082, 1.35 / height, .53, 1 - 3.16 / height])
    ax.set(xlim=(60, 100), ylim=(-2, 102), xticks=range(60, 101, 5), yticks=range(0, 101, 20))
    ax.set_xlabel("Assumed eligibility before sampling", color=ink, labelpad=10, fontsize=11)
    ax.set_ylabel("Probability of a useful pass", color=ink, labelpad=9, fontsize=11)
    ax.tick_params(colors=muted, length=0, pad=6)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color=grid, lw=.9)
    ax.axvline(80, color="#99acbc", lw=1.2, ls="--")
    fig.add_artist(Rectangle((.65, 1.35 / height), .31, 1 - 3.16 / height,
                             transform=fig.transFigure, facecolor="#f2f6f9", zorder=-1))
    label(.672, 2.10, "Pilot decisions by population", 12, ink, True)
    columns = (.746, .804, .863, .941)
    for x, heading in zip(columns, ("Blocks", "Stop ≤", "Pass ≥", "At 80%"), strict=True):
        label(x, 2.54, heading, 9, bold=True, align="right")

    for i, d in enumerate(designs):
        color = colors[i % len(colors)]
        style = ("-", "--", "-.", ":")[i % 4]
        y = 2.98 + .48 * i
        fig.add_artist(Line2D([.666, .687], [1 - y / height] * 2,
                              transform=fig.transFigure, color=color, lw=2.5, ls=style))
        chance = "—"
        if d.total >= PILOT:
            steps = range(240, 401)  # 60% to 100% in quarter percentage points.
            values = ([100 * probabilities(d, d.total * j // 400)["useful_pass"] for j in steps]
                      if d.minimum_successes is not None else [0.] * len(steps))
            ax.plot([j / 4 for j in steps], values, color=color, lw=2.6, ls=style,
                    marker="o", markevery=[80], markersize=7, markeredgecolor="white")
            p = values[80]
            chance = f"{p:.1f}%"
            if 0 < p < .1:
                chance = "<0.1%"
            elif p > 99.9:
                chance = ">99.9%"
        stop = d.maximum_for_stop
        entries = (f"{d.total:,}", stop if stop is not None and stop >= 0 else "—",
                   d.minimum_successes if d.minimum_successes is not None else "—", chance)
        for x, value in zip(columns, entries, strict=True):
            label(x, y, str(value), 10, color, True, "right")

    label(.672, height - 1.97, "Cutoffs count eligible pilot blocks.", 9)
    label(.672, height - 1.68, "At 80% shows useful pass probability.", 9)
    label(.056, height - .35, "Exact at 0.25 percentage point intervals, rounding eligible counts down. "
          "A dash indicates an unavailable decision or sample. No observed outcomes.", 9)
    return fig


def populations(value: str) -> list[int]:
    parts = [part.strip() for part in value.split(",")]
    if not all(part.isascii() and part.isdecimal() for part in parts):
        raise argparse.ArgumentTypeError("give comma-separated nonnegative integer block counts")
    counts = [int(part) for part in parts]
    if len(set(counts)) != len(counts):
        raise argparse.ArgumentTypeError("duplicate population size")
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--populations", required=True, type=populations, metavar="N[,N...]",
                        help="whole blocks before the pilot, in display order")
    parser.add_argument("--json", type=Path, help="compact report (default stdout)")
    parser.add_argument("--png", type=Path, help="optional conditional useful-pass curves")
    args = parser.parse_args(argv)
    if args.json and args.png and args.json.resolve() == args.png.resolve():
        parser.error("use distinct output files")
    designs = [cutoff(n) for n in args.populations]
    output = json.dumps(report(designs), allow_nan=False, separators=(",", ":"))
    if args.png:
        figure(designs).savefig(args.png, format="png", dpi=160)
    if args.json:
        args.json.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()
