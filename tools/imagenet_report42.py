"""Offline H5 reporting from the production journal, four XProf receipts and tpu-top."""
import argparse
import json
from pathlib import Path
import re
import shutil

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
import numpy as np

from tools.imagenet_padding42 import padding_page
from tools.imagenet_pair_plot42 import pair_page
from tools.imagenet_report41 import Page, BLUE, INK, MUTED, RUST, TEAL, _sha
from tools.imagenet_summary42 import _journal, summarize
from tools.imagenet_trace41 import parser_warnings

PHASES = {"dense": "Dense", "grpo6": "GRPO 6", "grpo18": "GRPO 6 + 18", "grpo37": "GRPO 6 + 18 + 37"}
CHARTS = ("xprof_dashboard.png", "xprof_roofline.png", "perf_step_latency.png")
COLORS = (BLUE, TEAL, RUST, "#854F92")


def profile_rows(root):
    logs = list(root.glob("profile-*.log"))
    if len(logs) != 1 or logs[0].is_symlink():
        raise ValueError("Supply one successful profile log")
    blocks = logs[0].read_text(errors="replace").split("Disposable XProf ")[1:]
    if [b.splitlines()[0].strip() for b in blocks] != list(PHASES):
        raise ValueError("Unexpected profile phase order")
    for phase, block in zip(PHASES, blocks, strict=True):
        folder, = (root/"profile/profiles").glob(phase+"-*")
        receipt = json.loads((folder/"receipt.json").read_bytes())
        if not (folder.name == phase + "-" + receipt["run_id"] and receipt["phase"] == phase
                and receipt["disposable"] and receipt["xprof"] and receipt["rank"] == 0
                and receipt["warmup_steps"] == 3 and receipt["active_steps"] == 5
                and set(receipt["pngs"]) == set(CHARTS) and receipt.get("artifact_id")):
            raise ValueError("Invalid profile receipt")
        truncations = sum("Hit maximum event limit" in l and "truncating trace" in l
                          for l in block.splitlines())
        if parser_warnings(root, folder) not in (None, truncations):
            raise ValueError("Profile warning inventory differs from source")
        metrics = receipt["metrics"]
        yield folder, dict(phase=phase, warnings=truncations, run_id=receipt["run_id"],
                           duty=metrics["xprof/duty_cycle_pct"], peak=metrics["xprof/peak_hbm_gib"],
                           bandwidth=metrics["xprof/hbm_bw_gibs"], efficiency=metrics["xprof/roofline_efficiency_pct"],
                           latency=metrics["perf/mean_step_ms"])


def samples(paths):
    # Never sort independent columns or connect lines over an observer outage.
    rows = {}
    for path in paths:
        with path.open("rb") as f:
            for line in f:
                if not line.endswith(b"\n"):
                    continue
                s = json.loads(line)
                values = np.asarray([s[k] for k in ("hbm_pct", "tensorcore_pct", "duty_pct")], dtype=float)
                t = float(s["unix"])
                if values.shape != (3, 4) or not np.isfinite(t) or not ((0 <= values) & (values <= 100)).all():
                    raise ValueError("Invalid monitor sample")
                if t in rows and not np.array_equal(rows[t], values):
                    raise ValueError("Conflicting monitor timestamps")
                rows[t] = values
    if len(rows) < 2:
        raise ValueError("Missing monitor series")
    times = np.array(sorted(rows))
    values = np.stack([rows[t] for t in times])
    # Bound the size of the vector PDF for multi-day runs.
    width = max(1., (times[-1] - times[0]) / 800)
    buckets = np.floor((times - times[0])/width).astype(int)
    indices = np.r_[0, np.where(np.diff(buckets))[0] + 1, len(times)]
    series, x = [], []
    for start, end in zip(indices[:-1], indices[1:], strict=True):
        if start and times[start]-times[start-1] > max(5., 1.5*width):
            x.append((times[start-1]+times[start])/2)
            series.append(np.full((3, 4), np.nan))
        x.append(times[start:end].mean())
        series.append(np.median(values[start:end], axis=0))
    data = dict(samples=len(times), seconds=times[-1]-times[0], bucket_seconds=width,
                gap_count=int((np.diff(times)>5).sum()), median_hbm=np.median(values[:, 0], axis=0).tolist(),
                median_tensor=np.median(values[:, 1], axis=0).tolist(), median_duty=np.median(values[:, 2], axis=0).tolist())
    return (np.array(x) - times[0])/3600, np.array(series), data


def _plot(page, x, y, left, top, title, xlabel, color=TEAL):
    page.text(left-25, top-28, title, 13, INK, True)
    ax = page.axes(left, top, 454, 146)
    ax.plot(x, y, lw=1.8, color=color, marker="o" if len(x)<50 else None, ms=3.4)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    return ax


def performance(summary, journal):
    total, progress = summary["training"], summary["progress"]
    title = "H5 training on ImageNet-1K" if summary["status"] == "complete" else "H5 training in progress"
    p = Page(title, "DINOv2 with registers, batch 128, BF16 input transport and eight rollouts per GRPO image. Rates exclude validation and saves.", pr=42)
    values = (("VALID TRAINING IMAGES", f'{total["images"]:,}'),
              ("UPDATES", f'{progress["updates"]:,} / 350,350'),
              ("COMMITTED", f'{progress["committed_updates"]:,}'),
              ("MINIMUM HBM FREE", f'{total["min_headroom_pct"]:.2f}%'))
    for i, (label, value) in enumerate(values):
        p.text(36+275*i, 145, label, 10, MUTED, True)
        p.text(36+275*i, 177, value, 20, TEAL, True)
    w = [(s,r) for s,r in journal.items() if "train/window_images" in r]
    for left, key, title, color in [(74, "train/loss", "Training cross-entropy", BLUE),
                                    (635, "train/images_per_second", "Valid images per second", TEAL)]:
        _plot(p, [s for s,_ in w], [r[key] for _,r in w], left, 252, title, "Completed optimizer updates", color)
    p.section(478, "Training by stage", "Synchronized windows include masks. GRPO classifier loss uses the first draw.")
    p.table(518, [43, 322, 470, 608, 743, 860, 983, 1108],
            ["Phase", "Images", "Images/s", "Hours", "Mean K", "Padded K", "Sparse %", "Fallback %"],
            [[PHASES[k], f'{v["images"]:,}', f'{v["images_per_second"]:.2f}', f'{v["seconds"]/3600:.2f}',
              f'{v["mean_k"]:.1f}', f'{v["mean_capacity"]:.1f}', f'{v["sparsity_pct"]:.2f}', f'{v["fallback_pct"]:.3f}']
             for k,v in summary["phases"].items() if v["images"]], 34)
    if missing := progress.get("untimed_checkpoint_steps"):
        p.text(36, 682, f"{len(missing)} restored saves have no timing. Logged time and cost are lower bounds.", 12, MUTED)
    p.text(36, 704, "The 10% keep target is a reward incentive. Realized K counts selected sites. Padded K measures allocated sites per draw.", 12, MUTED)
    return p


def validation(summary):
    rows, probe = summary["validation"], summary["probe"]
    p = Page("Validation and input precision", "FP32 validation inputs with BF16 autocast. Official and byte-disjoint metrics use the same predictions at each epoch boundary.", pr=42)
    epochs = [r["epoch"] for r in rows]
    for left, key, title in [(74, "top1_pct", "Top-1 accuracy (%)"), (635, "top5_pct", "Top-5 accuracy (%)")]:
        if len(rows) == 1:
            p.text(left-25, 157, title+" at initialization", 13, INK, True)
            ax = p.axes(left, 185, 454, 146)
            bars = ax.bar(["Official · 50,000", "Disjoint · 49,201"],
                          [rows[0][key], rows[0]["disjoint_"+key]], width=.57, color=[TEAL, RUST])
            ax.margins(y=.28)
            ax.bar_label(bars, fmt="%.4f%%", padding=4, color=INK)
            continue
        # Show initialization in the table so the curves resolve smaller changes during training.
        trained = rows[1:]
        ax = _plot(p, epochs[1:], [r[key] for r in trained], left, 185, title, "Training epoch")
        ax.plot(epochs[1:], [r["disjoint_"+key] for r in trained], color=RUST, ls="--", lw=1.4, marker=".", ms=4)
        if len(trained) == 1:
            ax.set_xticks(epochs[1:])
        # Keep both labels in the heading row, clear of even the lowest accuracy points.
        ax.legend(["Official · 50,000", "Disjoint · 49,201"], frameon=False, ncol=2, fontsize=9,
                  loc="center right", bbox_to_anchor=(1, 1.19), borderaxespad=0)
    p.section(408, "Fixed checkpoints", "Epoch zero precedes training. The sparse evaluator always uses all three grids.")
    p.table(447, [43, 302, 458, 631, 785, 935, 1107],
            ["Checkpoint", "Top-1 %", "Top-5 %", "Disjoint top-1 %", "CE", "Mean K", "Sparsity %"],
            [[f'Epoch {r["epoch"]}  /  {r["policy"]}', f'{r["top1_pct"]:.3f}', f'{r["top5_pct"]:.3f}',
              f'{r["disjoint_top1_pct"]:.3f}', f'{r["ce"]:.3f}', f'{r["mean_k"]:.1f}', f'{r["sparsity_pct"]:.2f}']
             for r in rows if r["epoch"] in (0,15,epochs[-1])])
    p.section(596, "Training-only transport check", "Update 1,920   /   5,000 future training images   /   20,000 paired draws")
    if probe:
        delta = probe["bf16_top1_pct"]-probe["fp32_top1_pct"]
        p.text(36, 636, f'FP32 top-1 {probe["fp32_top1_pct"]:.2f}%    ·    BF16 top-1 {probe["bf16_top1_pct"]:.2f}%    ·    Difference {delta:+.2f} pp    ·    95% CI [{probe["top1_low_pp"]:+.2f}, {probe["top1_high_pp"]:+.2f}] pp', 14, TEAL, True)
        verdict = "Passed" if probe["passed"] else "Failed"
        p.text(36, 670, f'{verdict}   /   FP32 CE {probe["fp32_ce"]:.4f}   ·   BF16 CE {probe["bf16_ce"]:.4f}   ·   The same dense checkpoint received both input formats.', 12, INK)
    else:
        p.text(36, 636, "The probe has no result yet.", 13, RUST)
    p.text(36, 707, "This comparison evaluates input rounding. Training precision and downstream segmentation still require separate controls.", 12, MUTED)
    return p


def utilization(summary, series):
    hours, values, data = series
    p = Page("Four-chip utilization", "The monitor samples the whole fit, including initialization, logging, validation and checkpoint writes.", pr=42)
    p.section(145, "Live monitor medians by chip", f'{data["samples"]:,} samples   ·   {data["bucket_seconds"]:.1f} s bins   ·   {data["gap_count"]} gaps longer than 5 s')
    for col, title, left in [(0,"HBM occupied (%)",75), (1,"TensorCore utilization (%)",443), (2,"Duty cycle (%)",811)]:
        p.text(left-30, 193, title, 13, INK, True)
        ax = p.axes(left, 224, 298, 185)
        for i, color in enumerate(COLORS):
            ax.plot(hours, values[:,col,i], color=color, lw=.8, alpha=.8)
        ax.set_xlabel("Elapsed hours", color=MUTED)
        ax.set_ylim(0,100)
        ax.xaxis.set_major_locator(MaxNLocator(4))
    p.section(483, "Device measurements", "Sample medians and runtime allocator high-water marks have different scopes.")
    p.table(519, [43, 300, 562, 822, 1106],
            ["Chip", "Typical HBM %", "Typical TensorCore %", "Typical duty %", "Peak allocation (GiB)"],
            [[f"   TPU {i}",f'{data["median_hbm"][i]:.1f}', f'{data["median_tensor"][i]:.1f}',
              f'{data["median_duty"][i]:.1f}', f'{summary["training"]["peak_gib"][i]:.3f}'] for i in range(4)])
    for i,c in enumerate(COLORS):
        p.rect(42,544+i*30,7,10,c)
    p.text(36, 700, "Short-lived allocations can occur between monitor samples. The 10% free-memory check uses the allocator peak on every rank.", 12, MUTED)
    return p


def profiling(rows):
    p = Page("Separate XProf measurements", "Each disposable phase records rank zero after three warmup and five active updates. These profiles include instrumentation overhead.", pr=42)
    labels = ["Dense", "6", "6 + 18", "6 + 18 + 37"]
    for pos, name, label, color in [(75, "latency", "Mean synchronized step (ms)", BLUE),
                                     (638, "duty", "Device duty cycle (%)", TEAL)]:
        p.text(pos-28, 156, label, 14, INK, True)
        ax = p.axes(pos, 192, 449, 177)
        bars = ax.bar(labels, [r[name] for r in rows], color=color, width=.6)
        ax.margins(y=.24)
        ax.bar_label(bars,fmt="%.1f",padding=5,color=INK)
    p.section(427, "Device activity and memory", "GRPO labels identify active grids. Check trace coverage before comparing phases.")
    p.table(463, [43, 325, 491, 674, 850, 1107],
            ["Phase","Step (ms)","Peak GiB","HBM GiB/s","Roofline %","Parser limit"],
            [[PHASES[r["phase"]], f'{r["latency"]:.1f}', f'{r["peak"]:.3f}', f'{r["bandwidth"]:.1f}',
              f'{r["efficiency"]:.2f}', "Hit · partial" if r["warnings"] else "No warning"] for r in rows], 34)
    p.text(36, 663, "Partial traces hit the one-million-event parser limit. The saved raw profiles and per-step timings remain available in W&B.", 12, MUTED)
    p.text(36, 699, "Use the unprofiled four-rank rates for time estimates. These short captures use disposable model and optimizer state.", 12, MUTED)
    return p


def write(root, observations, out, *, strict=False, seconds=None, rate=None, pairs=None):
    root, out = Path(root), Path(out)
    commit = (root/"commit").read_text().strip()
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("Expected a tested Git commit")
    summary = summarize(root, strict=strict, elapsed_seconds=seconds, usd_per_chip_hour=rate)
    if not summary["progress"]["committed_updates"] or not summary["validation"]:
        raise ValueError("Require at least one committed checkpoint and initial validation")
    profiles = list(profile_rows(root))
    records = [r for _,r in profiles]
    series = samples(observations)
    windows = _journal(root/"train/history.ndjson")[0]
    pages = {"training": performance(summary, windows), "validation": validation(summary),
             "utilization": utilization(summary, series), "profiles": profiling(records)}
    padding, stats = padding_page(windows)
    if padding is not None:
        pages["padding"] = padding
        summary["padding"] = stats
    if pairs is not None:
        from tools.imagenet_replay42 import verified_pairs

        summary["paired"] = verified_pairs(pairs, root, summary)
        pages["paired"] = pair_page(summary["paired"]["comparisons"])
    out.mkdir(mode=0o700, exist_ok=False)
    with PdfPages(out/"report42.pdf", metadata={"Title":"SoftWhere · ImageNet-1K H5", "CreationDate":None}) as pdf:
        for i,(name,page) in enumerate(pages.items(),1):
            page.footer(i, len(pages), f'ImageNet-1K   /   {summary["status"].upper()}   /   {commit[:12]}   /   Experiment 2')
            page.fig.savefig(out/(name+".png"), dpi=144)
            pdf.savefig(page.fig)
    for folder,rec in profiles:
        for name in CHARTS:
            file = folder / name
            if file.is_symlink() or not file.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("Invalid profile chart")
            shutil.copyfile(file, out/(rec["phase"]+"-"+name))
    progress = root/"train/progress.png"
    if progress.is_file() and not progress.is_symlink():
        shutil.copyfile(progress, out/"progress.png")
    report = dict(commit=commit, **summary, observer=series[2], profiles=records,
                  files={p.name:_sha(p) for p in sorted(out.iterdir())})
    (out/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--observations", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--elapsed-seconds", type=float)
    parser.add_argument("--usd-per-chip-hour", type=float)
    parser.add_argument("--pairs", type=Path, help="Verified, completed paired replay directory")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    report = write(args.root, args.observations, args.output, strict=args.strict,
                   seconds=args.elapsed_seconds, rate=args.usd_per_chip_hour, pairs=args.pairs)
    print(report["status"], report["progress"])


if __name__ == "__main__":
    main()
