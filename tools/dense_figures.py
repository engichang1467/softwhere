"""Render the public PR 44 evidence from the published aggregate measurements."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

INK, GRAY, RULE = "#172842", "#4b6176", "#dce4eb"
BLUE, GREEN, GOLD, RED = "#3068a9", "#008271", "#a36812", "#c44731"
mpl.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "axes.edgecolor": RULE,
                     "text.color": INK, "axes.labelcolor": GRAY, "xtick.color": GRAY, "ytick.color": GRAY,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})


def page(no, title, sub, note, widths=(1, 1)):
    fig, ax = plt.subplots(1, len(widths), figsize=(13, 7.4), width_ratios=widths, squeeze=False)
    fig.subplots_adjust(left=.085, right=.956, top=.70, bottom=.21, wspace=.28)
    fig.text(.054,.937, "SOFTWHERE     /     PR 44      •      FOUR TPU v6e CHIPS", weight="bold", color=GREEN, size=10)
    fig.text(.945,.937, f"{no:02d}     /     05", ha="right", color=GRAY, size=10)
    fig.text(.054,.854,title, weight="bold", size=22)
    fig.text(.054,.797,sub, color=GRAY, size=12)
    fig.add_artist(mpl.lines.Line2D([.054,.945],[.145,.145], color=RULE,linewidth=1.2))
    fig.text(.054,.092,note, color=GRAY, size=10.6,va="center",linespacing=1.6)
    for a in ax[0]:
        a.grid(axis="y", color=RULE, linewidth=.85)
        a.set_axisbelow(True)
        a.tick_params(length=0,pad=7)
    return fig, ax[0]

def paired(runs):
    keys = ("transport", "index", "memory", "combined", "depth3")
    rows = [runs["pr44-burst-" + k]["result"] for k in keys]
    if any(not row["exact"] or len(row["pairs"]) != 6 for row in rows):
        raise ValueError("All six windows must match in each comparison")
    fig, (a, b) = page(
        1, "Caching the Ray index removed most of the input wait",
        "Each dot compares the same 256 images in alternating execution order. Diamonds mark the paired median.",
        "Each window resets the readout and optimizer. All 30 pairs matched exactly. The first batch is included.\n"
        "The row at depth three compares both loaders at that depth. These windows time readout fitting only.",
        (1.52, 1))
    a.set_position([.199, .225, .40, .45])
    a.grid(axis="y", visible=False)
    a.grid(axis="x", color=RULE)
    a.axvline(5, linestyle="--", color=GOLD, lw=1.3)
    a.text(5, 4.53, "+5% gate", ha="center", color=GOLD, fontsize=10,
           bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    a.set(yticks=range(5), yticklabels=["Combined, depth 3", "Combined, depth 2",
          "Retain activations", "Cache index", "NumPy transport"], xlim=(-12, 145), ylim=(-.5, 4.85))
    for i, row in enumerate(rows[::-1]):
        gains = [p["gain_pct"] for p in row["pairs"]]
        color = GREEN if min(gains) > 5 else BLUE
        a.scatter(gains, i + np.linspace(-.18, .18, 6), color=color, alpha=.58, s=31)
        a.scatter(np.median(gains), i, marker="D", color=color, edgecolor="white", s=84)
        a.text(143, i, f"{np.median(gains):+.1f}%", ha="right", va="center", weight="bold", color=color)
    a.set_xlabel("Paired throughput change (%)", labelpad=10)
    a.set_title("Six windows per comparison", weight="bold", pad=14)
    b.set_position([.653, .225, .30, .45])
    b.set_title("Combined, depth 2", weight="bold", pad=14)
    b.set(xlim=(0, 1), ylim=(0, 1))
    b.axis("off")
    for i, (field, name, units) in enumerate([("images_s", "Throughput", "images/s"),
                                             ("wait_ms", "Input wait", "ms/step")]):
        y = .92 - i * .5
        b.text(.03, y, name, weight="bold", size=12)
        b.text(.99, y, units, ha="right", color=GRAY)
        vals = [np.median([pair[arm][field] for pair in rows[3]["pairs"]]) for arm in ("core", "retained")]
        for j, (color, label) in enumerate([(BLUE, "Ray Core"), (GREEN, "Optimized")]):
            t = y - .15 - j * .13
            b.text(.03, t, label, color=color, va="center", size=10)
            b.barh(t, .48 * vals[j] / max(vals), left=.30, height=.085, color=color)
            b.text(.99, t, f"{vals[j]:.2f}", ha="right", va="center", color=color, weight="bold")
    return fig


def profiles(runs):
    arms = [runs["pr44-burst-trace-" + k] for k in ("core", "retained")]
    if len({row["result"]["trace_sha256"] for row in arms}) != 1:
        raise ValueError("Scalar trace mismatch")
    ref, opt = (row["result"]["images_s"] for row in arms)
    fig, axes = page(
        2, "A separate 32-step check also ran faster",
        f"Ray Core {ref:.1f} versus optimized {opt:.1f} images/s. XProf ran after timing for five steps per chip.",
        "Logged scalars matched on the same image stream. The short captures suggest a modest increase in active time.\n"
        "Peak allocation, HBM bandwidth and compute occupancy measure different quantities. The device has 31.24 GiB per chip.",
        (1, 1, 1))
    specs = [("duty_cycle_pct", "Duty cycle (%)", 32), ("peak_hbm_gib", "Peak HBM (GiB)", 6),
             ("hbm_bw_gibs", "HBM bandwidth (GiB/s)", 170)]
    for axis, (key, name, limit) in zip(axes, specs, strict=True):
        axis.set_title(name, size=13, weight="bold", pad=10)
        for j, (label, color, run) in enumerate(zip(("Ray Core", "Optimized"), (BLUE, GREEN), arms, strict=True)):
            rows = sorted(run["profile"]["rank_metrics"], key=lambda row: row["rank"])
            if [r["rank"] for r in rows] != list(range(4)) or run["profile"]["truncated"]:
                raise ValueError("Incomplete profile")
            values = [r["summary"]["xprof/" + key] for r in rows]
            axis.bar(np.arange(4) + (j - .5) * .36, values, .33, color=color, label=label)
            axis.text(.04, .95 - .065 * j, f"{label} mean   {np.mean(values):.2f}",
                      transform=axis.transAxes, fontsize=10, color=color, weight="bold")
        axis.set(xticks=range(4), xticklabels=[f"TPU {i}" for i in range(4)], ylim=(0, limit))
        axis.tick_params(labelsize=9)
    return fig


def monitoring(timeline):
    fig, (a, b) = page(
        3, "Sampling windows matter for short TPU jobs",
        "The training-only calibration stopped during K = 219. Dots at right show the separate 32-step fitting windows.",
        "The controller sampled four chips every half second. The short fit windows yield different sample counts and lag can dominate.\n"
        "Use the profiler to inspect individual kernels and allocation peaks. These duty samples alone cannot establish sustained utilization.",
        (1.65, 1))
    row = timeline["pr44-cal-42"]
    seconds = np.asarray(row["seconds"])
    t = seconds / 60
    for j, (key, phase) in enumerate(sorted(row["phases"].items(), key=lambda item: item[1])):
        left, right = np.array(phase) / 60
        a.axvspan(left, right, color=RULE, alpha=.36 if j % 2 == 0 else .1)
        a.text((left + right) / 2, 31.7, key.upper(), ha="center", size=9)
    for i, (v, color) in enumerate(zip(np.asarray(row["hbm_pct"]).T, (BLUE, GREEN, GOLD, RED), strict=True)):
        a.plot(t, v, color=color, lw=1, alpha=.9, label=f"TPU {i}")
    a.set_title("Sampled HBM per chip (%)", weight="bold", pad=12)
    a.set(xlim=(0, t[-1]), ylim=(0, 35), xlabel="Minutes from first sample")
    a.legend(loc="lower left", bbox_to_anchor=(0, .807), ncol=4, fontsize=9, frameon=False)
    for key, color, label in (("core", BLUE, "Ray Core"), ("retained", GREEN, "Optimized")):
        tr = timeline["pr44-burst-trace-" + key]
        start, stop = tr["phases"]["fit"]
        t = np.asarray(tr["seconds"])
        valid = (start <= t) & (t <= stop)
        duty = np.mean(tr["duty_pct"], axis=1)[valid]
        b.scatter(t[valid] - start, duty, color=color, s=32, label=f"{label}   n = {len(duty)}")
    b.set_title("Four-chip mean duty (%)", weight="bold", pad=12)
    b.set(xlabel="Seconds from fit start", ylim=(-3, 55))
    b.legend(loc="upper right", frameon=False, fontsize=10)
    return fig


def interval_label(report):
    """The main contrasts resample images. Linked groups apply only to diagnostics."""
    protocol = report["bootstrap"]
    if protocol["unit"] != "image" or protocol["nominal_ci"] != .95:
        raise ValueError("Expected paired image intervals at 95%")
    return (f'Nominal 95% intervals use {protocol["draws"]:,} paired draws over '
            f'{report["analysis"]["images"]:,} images. K = 219 is incomplete.')


def calibration(runs):
    scoring = runs["pr44-cal-42"]["scoring"]
    ks = sorted(map(int, scoring))
    if ks != [16, 72, 128, 136] or not runs["pr44-cal-42"]["intentional_stop"]:
        raise ValueError("Unexpected interrupted calibration coverage")
    fig, (a, b) = page(
        4, "No clear gain over matched spacing at 72 patches",
        "One seed on 2,019 held-out ADE20K training images. The official validation set remains sealed.",
        "Dense pixel mIoU using a shared linear readout. Each contrast is SoftWhere minus the named control.\n"
        + interval_label(scoring["72"]))
    methods = [("t242_d2", "SoftWhere", GREEN), ("lookwhere", "LookWhere", BLUE),
               ("lookwhere_nms", "LookWhere + NMS", GOLD),
               ("lookthere_fixed", "LookThere fixed", "#7954a3"), ("grid", "Grid", GRAY)]
    a.set_position([.185, .245, .302, .41])
    grid = [[scoring[str(k)]["analysis"]["methods"][key]["miou_pct"] for k in ks]
            for key, _, _ in methods]
    a.grid(False)
    a.imshow(grid, cmap="Blues", aspect="auto", vmin=10, vmax=43)
    a.set(xticks=range(len(ks)), xticklabels=ks, xlabel="Selected patches",
          yticks=range(len(methods)), yticklabels=[m[1] for m in methods])
    a.set_title("Calibration mIoU (%)", weight="bold", pad=12)
    for i, row in enumerate(grid):
        for j, value in enumerate(row):
            a.text(j, i, f"{value:.2f}", ha="center", va="center",
                   weight="bold" if value == max(v[j] for v in grid) else "normal",
                   color="white" if value > 28 else INK)
    comparisons = scoring["72"]["analysis"]["comparisons"]
    b.axvline(0, ls="--", lw=1.4, color=GRAY)
    for i, (key, label, color) in enumerate(methods[1:4][::-1]):
        row = comparisons[key]
        x = row["gain_pp"]
        b.plot([row["ci_low_pp"], row["ci_high_pp"]], [i, i], lw=3, color=color)
        b.scatter(x, i, color=color, s=66, ec="white", zorder=4)
        b.text(-1.15, i + .22, label, color=color, weight="bold", size=10,
               bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        b.text(4.45, i + .22, f"{x:+.3f} pp", color=color, ha="right", size=10)
    b.set(yticks=[], xlim=(-1.25, 4.6), ylim=(-.4, 2.65), xlabel="Percentage points")
    b.set_title("Paired differences at K = 72", weight="bold", pad=12)
    return fig

def trajectory(fit):
    steps = np.asarray(fit["step"])
    if not np.array_equal(steps, np.arange(1, 569)):
        raise ValueError("Missing probe fitting steps")
    fig, axes = page(
        5, "The original readout fit finished before scoring stopped",
        "Seed 42   •   18,176 ADE20K training images   •   568 updates   •   Global batch 32   •   Original Ray Core path",
        "Light lines show all W&B updates. Dark lines show trailing 16-step means. Input wait is rank zero only.\n"
        "The loss is dense training cross-entropy. Its decline cannot establish generalization or a selection advantage.",
        (1, 1, 1))
    for ax, field, label, color in zip(axes, ("ce", "grad_norm", "loader_wait_ms"),
                                     ("Cross-entropy", "Gradient norm", "Input wait (ms)"),
                                     (GREEN, BLUE, GOLD), strict=True):
        y = np.asarray(fit[field])
        ax.plot(steps, y, lw=.8, alpha=.34, color=color)
        ax.plot(steps[15:], np.convolve(y, np.ones(16) / 16, mode="valid"), lw=2, color=color)
        ax.set_title(label, weight="bold", pad=12, fontsize=13)
        ax.set(xlabel="Update", xticks=[1, 192, 384, 568], xlim=(1, 568))
        ax.set_ylim(bottom=0)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path, help="Alongside timeline.json and fit.json")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    runs = json.loads(args.measurements.read_bytes())
    timelines = json.loads(args.measurements.with_name("timeline.json").read_bytes())
    fit = json.loads(args.measurements.with_name("fit.json").read_bytes())
    for row in timelines.values():
        if np.any(np.diff(row["seconds"]) < 0):
            raise ValueError("Unsorted monitoring samples")
    args.output.mkdir(exist_ok=True, parents=True)
    with PdfPages(args.output / "pr44-report.pdf", metadata={"CreationDate": None}) as report:
        for plot in (paired, profiles, monitoring, calibration, trajectory):
            source = {monitoring: timelines, trajectory: fit}.get(plot, runs)
            fig = plot(source)
            fig.savefig(args.output / f"{plot.__name__}.png", dpi=145)
            report.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
