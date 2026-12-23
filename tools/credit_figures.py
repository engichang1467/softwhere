"""Render PR #54 charts and shareable tables from the audited aggregate JSON.

Does not load weights, scene IDs or labels. No cloud access is needed.
"""

import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np


INK, SUB, RULE, PAPER = "#102b3b", "#465d70", "#d9e2e7", "#f8fbfc"
BLUE, GREEN, GOLD, RED = "#195bb3", "#007562", "#99580b", "#ad304b"
FIT = ("control", "exchange", "replay", "exchange1", "replay1")
ALL = ("frozen", "lookwhere", "grid", *FIT)
SEEDS = ("42", "43")
NAMES = dict(zip(ALL, ("Frozen head", "LookWhere D2", "Grid", "Task only",
                       "Exchange /8", "Replay /8", "Exchange /1", "Replay /1"), strict=True))
COLORS = dict(zip(FIT, (SUB, BLUE, GREEN, "#8250a5", "#c35d15"), strict=True))
METRICS = ("miou", "pixel_accuracy", "small_recall", "crowded_recall")
MNAME = ("mIoU", "Pixel", "Small", "Crowded")
FAMILY = ("replay-exchange", "replay-control", "exchange-control",
          "replay1-exchange1", "replay1-replay", "exchange1-exchange",
          "replay-frozen", "replay-lookwhere", "replay-grid")
LINK = "https://github.com/engichang1467/softwhere/pull/54"


def page(n, section, title, subtitle, note):
    fig = plt.figure(figsize=(13.8, 8.0), facecolor="white")
    fig.add_artist(Rectangle((.043, .920), .023, .041, color=GREEN))
    fig.text(.075, .936, "SOFTWHERE     /     K72     /     " + section.upper(),
             fontsize=11, weight="bold", color=GREEN, va="center")
    fig.text(.955, .936, f"PR 54     /     {n:02d}", fontsize=11, va="center",
             weight="bold", color=SUB, ha="right", url=LINK)
    fig.text(.043, .858, title, fontsize=23, weight="bold")
    fig.text(.044, .811, subtitle, fontsize=12.4, color=SUB)
    fig.add_artist(Line2D([.043, .957], [.105, .105], color=RULE, lw=1))
    fig.text(.044, .076, note, fontsize=10.1, color=SUB, va="center", linespacing=1.5)
    fig.text(.044, .020, "ADE20K   /   TRAIN-SPLIT DEVELOPMENT STUDY        •        PHYSICAL K72"
             "        •        4 × TPU v6e        •        43f6bad", fontsize=8.8, weight="bold", color=SUB)
    return fig


def table(fig, rect, headings, rows, widths, *, highlights=(), size=11.3):
    ax = fig.add_axes(rect)
    ax.set_axis_off()
    n = len(rows) + 1
    centers = (np.cumsum(widths) - np.array(widths) / 2) / sum(widths)
    for i, row in enumerate((headings, *rows)):
        y = 1 - (i + 1) / n
        fill = INK if not i else "#e3f3ef" if i-1 in highlights else PAPER if i % 2 else "white"
        ax.add_patch(Rectangle((0, y), 1, 1/n, facecolor=fill, edgecolor="none"))
        for j, (x, label) in enumerate(zip(centers, row, strict=True)):
            ax.text(x if j else .013, y+.5/n, str(label), ha="center" if j else "left",
                    va="center", color="white" if not i else GREEN if i-1 in highlights else INK,
                    fontsize=size if i else size-.5, weight="bold" if not i or not j else "normal")
    return ax


def outcome(data):
    fig = page(1, "Calibration", "Ordinary greedy inference after one training epoch",
               "2,019 images  /  2,010 linked scenes  /  batch one  /  all metrics in percent  /  higher is better",
               "Small and crowded count 3–25-cell components in images with ≥3 and ≥6 eligible components respectively.\n"
               "The first three rows are K72 references from PR #53. Green marks the primary replay arm. /8 and /1 denote auxiliary cadence.")
    for i, seed in enumerate(SEEDS):
        x = .043 + i*.468
        fig.text(x, .735, f"Seed {seed}", weight="bold", fontsize=15)
        scores = data[seed]["score"]
        rows = [[NAMES[a], *(f"{scores[a][k]:.2f}" for k in METRICS)] for a in ALL]
        table(fig, [x, .155, .446, .545], ["Policy", *MNAME], rows, [32, 16, 15, 16, 21],
              highlights=(5,), size=11.7)
    return fig


def gates(data):
    fig = page(2, "Decision", "Does replay improve on direct exchange?",
               "Replay minus exchange, every eighth update  /  paired whole-scene bootstrap  /  percentage points",
               "20,000 draws per seed. The mIoU intervals are two-sided 97.5% after correction for two seeds. Recall uses nominal 95% intervals.\n"
               "The dashed lines mark the required observed mIoU gain and the minimum allowed lower bound for crowded recall.")
    for i, (key, title, target) in enumerate((("miou", "Dense mIoU", .50),
                                              ("crowded_recall", "Crowded recall", -.50))):
        x = .070 + i*.47
        ax = fig.add_axes([x+.032, .235, .372, .42])
        fig.text(x-.022, .720, title, fontsize=15, weight="bold")
        adj = "adj_" if not i else ""
        rows = [data[s]["contrasts"]["replay-exchange"][key] for s in SEEDS]
        ends = [v for r in rows for v in (r[adj+"low"], r[adj+"high"])] + [0, target]
        pad = (max(ends) - min(ends))*.13
        ax.set_xlim(min(ends)-pad, max(ends)+pad)
        ax.axvline(0, color=SUB, lw=1)
        ax.axvline(target, color=GOLD, ls="--", lw=1.7)
        ax.text(target, 1.57, f"{target:+.2f}", ha="center", color=GOLD, weight="bold")
        for j, r in enumerate(rows):
            low, high, delta = r[adj+"low"], r[adj+"high"], r["delta"]
            y = 1-j
            ax.hlines(y, low, high, color=GREEN, lw=3)
            ax.scatter(delta, y, s=105, edgecolors="white", color=GREEN, zorder=3)
            ax.text(.50, y-.30, f"{delta:+.3f}  [{low:+.3f}, {high:+.3f}]",
                    transform=ax.get_yaxis_transform(), ha="center", fontsize=12.4, weight="bold")
        ax.set_yticks([1, 0], ["Seed 42", "Seed 43"])
        ax.set_ylim(-.58, 1.79)
        ax.set_xlabel("Difference (pp)", labelpad=9)
        ax.grid(axis="x", color=RULE)
    return fig


def comparisons(data):
    fig = page(3, "Controls", "What changes with the training signal?",
               "Each row subtracts the second policy from the first. Intervals show nominal 95% paired differences in percentage points.",
               "An interval crossing zero permits either direction. The first contrast has a separate multiplicity correction on page 2.\n"
               "Every-step comparisons, frozen references and external controls are secondary. The download includes all 14 contrasts and four metrics.")
    rows = []
    for key in FAMILY:
        a, b = key.split("-")
        row = [NAMES[a] + " − " + NAMES[b]]
        for s in SEEDS:
            for metric in ("miou", "crowded_recall"):
                d = data[s]["contrasts"][key][metric]
                row.append(f"{d['delta']:+.2f}  [{d['low']:+.2f}, {d['high']:+.2f}]")
        rows.append(row)
    table(fig, [.043, .155, .914, .578],
          ["Contrast", "42   /   mIoU", "42   /   Crowded", "43   /   mIoU", "43   /   Crowded"],
          rows, [23, 18.5, 20, 18.5, 20], highlights=(0,), size=10.15)
    return fig


def labels(data):
    fig = page(4, "Paired decisions", "How often does the suffix reverse a decision?",
               "One neighboring alternative per image at initialization  /  shared exclusions  /  signs from valid-pixel cross-entropy",
               "A reversal requires opposite preferences. Robust reversals also change the patch set and exceed 0.0001 CE in both branches.\n"
               "The every-step pool contains the primary subset. Direction counts name the only branch that favors the alternative.")
    cells = [(s, k, f"{s}   /   {label}") for k, label in (("primary", "Every 8"), ("full", "Every 1"))
             for s in SEEDS]
    rows = []
    for s, scope, label in cells:
        r = data[s]["labels"][scope]
        rows.append([label, *(f"{r[k]:,}" for k in ("attempts", "excluded", "accepted", "changed",
                                                   "reversed", "robust")),
                     f"{100*r['reversed']/r['accepted']:.2f}%"])
    table(fig, [.043, .476, .914, .265],
          ["Seed   /   Cadence", "Draws", "Excluded", "Kept", "Set changed", "Reversed",
           "Robust", "Reversed / kept"], rows, [17, 10, 11, 10, 15, 11, 10, 16], size=11.4)
    for i, scope in enumerate(("primary", "full")):
        ax = fig.add_axes([.11+.476*i, .215, .35, .192])
        ax.set_title("Every eighth update" if not i else "Every update", loc="left", fontsize=12, pad=6)
        for j, s in enumerate(SEEDS):
            r = data[s]["labels"][scope]
            ex, rp = r["exchange_only"], r["replay_only"]
            for val, color in ((-ex, BLUE), (rp, GREEN)):
                ax.barh(1-j, val, color=color, height=.6)
                ax.text(val/2, 1-j, f"{abs(val):,}", ha="center", va="center", color="white", weight="bold")
        mx = max(data[s]["labels"][scope][k] for s in SEEDS for k in ("exchange_only", "replay_only"))
        ax.set_xlim(-mx*1.10, mx*1.10)
        ax.set_yticks([1, 0], ["Seed 42", "Seed 43"])
        ax.set_xticks([])
        ax.set_xlabel("Exchange only         |         Replay only", labelpad=4)
    return fig


def tracking(data):
    fig = page(5, "Credit drift", "Does the original site survive at the sampled slot?",
               "Share of images where the live selector picked the cached original site at the same step  /  32-update blocks",
               "All training images contribute, including exclusions and steps without auxiliary loss. The last block contains 24 updates.\n"
               "A different slot occupant can reflect reordering. This measure alone cannot establish whether the cached alternative remained legal.")
    for i, s in enumerate(SEEDS):
        ax = fig.add_axes([.08+.47*i, .27, .395, .408])
        ax.set_title(f"Seed {s}", loc="left", pad=16)
        for a in FIT:
            rows = data[s]["history"][a]
            ends, pct = [], []
            for j in range(0, len(rows), 32):
                chunk = rows[j:j+32]
                ends.append(j+len(chunk))
                pct.append(100*np.mean([r["step_matches"] for r in chunk])/32)
            ax.plot(ends, pct, lw=2.1, marker="o", ms=3.6, color=COLORS[a], label=NAMES[a])
        ax.set_xlim(0, 576)
        ax.set_ylim(bottom=0)
        ax.set_xticks([32, 128, 256, 384, 480, 568])
        ax.set_xlabel("Last update in block")
        ax.set_ylabel("Matched slot (%)", labelpad=5)
        ax.grid(axis="y", color=RULE)
    legend(fig, ax)
    return fig


def legend(fig, ax):
    handles, labels_ = ax.get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", bbox_to_anchor=(.5, .121), frameon=False,
               ncol=len(handles), columnspacing=2.8, fontsize=11)


def learning(data):
    fig = page(6, "Optimization", "Task and auxiliary gradients share the same updates",
               "Per-update block means across one epoch  /  each line starts from the same seed-specific head",
               "CE uses valid-pixel weighting. Pair loss averages only active labels and uses the owning map. Task only has no pair loss.\n"
               "Gradient norms describe the combined update before clipping. The final block contains 24 updates.")
    for i, s in enumerate(SEEDS):
        for j, (key, title) in enumerate((("task_ce", "Dense CE"), ("pair_loss", "Pair loss"),
                                          ("grad_norm", "Gradient norm"))):
            ax = fig.add_axes([.087+.304*j, .49-.301*i, .254, .200])
            ax.set_title(f"Seed {s}   /   {title}", loc="left", fontsize=12, pad=8)
            for a in FIT:
                if key == "pair_loss" and a == "control":
                    continue
                rows = data[s]["history"][a]
                x, y = [], []
                for pos in range(0, len(rows), 32):
                    chunk = rows[pos:pos+32]
                    weight = {"task_ce": "pixels", "pair_loss": "active"}.get(key)
                    weights = [v[weight] if weight else 1 for v in chunk]
                    x.append(pos+len(chunk))
                    y.append(np.average([v[key] for v in chunk], weights=weights) if sum(weights) else np.nan)
                ax.plot(x, y, color=COLORS[a], lw=1.75, label=NAMES[a])
            ax.set_xticks([32, 160, 288, 416, 568])
            ax.tick_params(labelsize=9)
            ax.grid(axis="y", color=RULE)
            ax.set_xlim(0, 576)
    legend(fig, ax)
    return fig


def mechanism(data):
    fig = page(7, "Mechanism", "Do final scores favor the replay-preferred decision?",
               "Fixed PR #53 reversal cases  /  147 for seed 42 and 157 for seed 43  /  held out of optimization",
               "Agreement requires a positive signed score margin on the original owning map. A pair can become ineligible during live inference.\n"
               "Site differences count replay additions relative to exchange across all 2,019 images. Intervals use 20,000 paired scene draws.")
    rows = []
    for a in FIT:
        row = [NAMES[a]]
        for s in SEEDS:
            p = data[s]["diagnostics"]["arms"][a]
            row.extend((p["agreed"], f"{p['agreement_pct']:.2f}%", f"{p['signed_margin']:+.4f}"))
        rows.append(row)
    table(fig, [.043, .468, .914, .287],
          ["Policy", "42  /  Hits", "42  /  Agree", "42  /  Margin", "43  /  Hits", "43  /  Agree",
           "43  /  Margin"], rows, [20, 12, 14, 14, 12, 14, 14], highlights=(2,), size=11.6)
    rows = []
    for name, key in (("Every 8", "replay_vs_exchange"), ("Every 1", "replay1_vs_exchange1")):
        for s in SEEDS:
            p = data[s]["diagnostics"]["contrasts"][key]
            d, q = p["agreement_pp"], p["sites"]
            rows.append([f"{s}   /   {name}", f"{d['delta']:+.2f}  [{d['low']:+.2f}, {d['high']:+.2f}]",
                         f"{q['changed_sets_pct']:.2f}%", f"{q['mean_changed_sites']:.2f}",
                         f"{q['mean_changed_slots']:.2f}"])
    table(fig, [.043, .149, .914, .248],
          ["Replay − exchange", "Agreement, pp  [95% CI]", "Set changed", "Sites added", "Slots changed"],
          rows, [22, 29, 17, 16, 16], size=11.2)
    return fig


def speed(data):
    fig = page(8, "Cost", "What did each fit cost on four chips?",
               "Seconds and valid images per second  /  paired labels prepared once per seed  /  profiling excluded",
               "Wall includes input, optimizer, logging and checkpoint work. Warm rate uses 17,920 images over timed steps 9–568, excluding pauses.\n"
               "Fit rates exclude preparation and scoring. Ray wait is measured on rank zero and is already included in wall time.")
    rows = []
    for s in SEEDS:
        for a in ("targets", *FIT):
            m = data[s]["jobs"][a]["done"]["metrics"]
            k = "prep/" if a == "targets" else "train/"
            val = [f"{m[k+v]:.2f}" for v in ("wall_s", "ray_wait_s", "images_s", "warm_images_s")]
            rows.append([s+"   /   "+NAMES.get(a, "Paired labels"), *val,
                         "—" if a == "targets" else f"{m['eval/wall_s']:.2f}"])
    table(fig, [.043, .145, .914, .625], ["Stage", "Wall (s)", "Ray wait (s)", "Wall (img/s)",
                                         "Warm (img/s)", "B1 eval (s)"],
          rows, [25, 13, 16, 16, 16, 14], highlights=(3, 9), size=11.2)
    return fig


def device(data):
    fig = page(9, "Utilization", "Host monitoring during warm training steps",
               "tpu-top  /  median for each of four slots, then median across slots  /  only samples inside measured steps",
               "Duty range is the largest minus smallest slot median. Slots have no verified mapping to ranks. No interpolation of missing counters.\n"
               "Elapsed time includes gaps between steps. Polls can lag the work. HBM occupancy and HBM bandwidth are different measurements.")
    rows = []
    for s in SEEDS:
        for a in FIT:
            p = data[s]["jobs"][a]["monitor"]["train"]["warm"]
            values = [p[k]["median"] for k in ("duty_pct", "tensorcore_pct", "hbm_pct")]
            values.append(p["duty_pct"]["spread_pp"])
            rows.append([s+"   /   "+NAMES[a], p["samples"], f"{p['step_s']:.1f}", f"{p['elapsed_s']:.1f}",
                         *("—" if v is None else f"{v:.1f}" for v in values)])
    table(fig, [.043, .153, .914, .60], ["Fit", "Polls", "Step s", "Elapsed s", "Duty %",
                                         "TensorCore %", "HBM %", "Duty range (pp)"],
          rows, [22, 8, 9, 11, 10, 14, 9, 17], highlights=(2, 7), size=11.1)
    return fig


def profile(data):
    fig = page(10, "XProf", "Allocator peak and execution efficiency",
               "Independent disposable profile  /  three warmups then five active steps per rank  /  infeed and outfeed included",
               "Peak is the largest per-chip high-water mark. Remaining values are four-rank medians. The /8 profiles include one auxiliary update in five.\n"
               "Profiles use a reset model after measurement. Short captures cannot establish steady-state throughput or deployment latency.")
    rows = []
    for s in SEEDS:
        for a in ("targets", *FIT):
            ranks = data[s]["jobs"][a]["xprof"]["ranks"]
            med = [np.median([r[key] for r in ranks]) for key in
                   ("profiled_p50_ms", "duty_cycle_pct", "compute_efficiency_pct",
                    "hbm_bandwidth_pct", "roofline_efficiency_pct")]
            rows.append([s+"   /   "+NAMES.get(a, "Paired labels"), f"{max(r['peak_hbm_gib'] for r in ranks):.3f}",
                         *(f"{x:.2f}" for x in med)])
    table(fig, [.043, .145, .914, .625], ["Stage", "Peak GiB", "Step ms", "Duty %",
                                         "Compute %", "HBM BW %", "Roofline %"],
          rows, [23, 12, 12, 12, 13, 14, 14], highlights=(3, 9), size=11.2)
    return fig


def frontier(data):
    fig = page(11, "Trade-off", "Dense segmentation and crowded coverage",
               "All policies use 72 distinct patches  /  higher and farther right is better  /  axes shared across seeds",
               "Gray dashed lines locate the frozen starting point. Markers show results on the same development scenes using the fixed readout.\n"
               "The full uncertainty table is in paired.csv. Distances in this plane do not establish either statistical superiority or inference speed.")
    palette = dict(frozen=INK, lookwhere="#a72648", grid="#ad7300", **COLORS)
    shapes = dict(zip(ALL, ("X", "*", "s", "o", "D", "^", "d", "v"), strict=True))
    scores = [p["score"][arm] for p in data.values() for arm in ALL]
    x = [q["miou"] for q in scores]
    y = [q["crowded_recall"] for q in scores]
    for i, s in enumerate(SEEDS):
        ax = fig.add_axes([.088+.468*i, .299, .389, .393])
        ax.set_title(f"Seed {s}", loc="left", pad=14)
        p = data[s]["score"]
        ax.axvline(p["frozen"]["miou"], ls="--", lw=1., color=SUB)
        ax.axhline(p["frozen"]["crowded_recall"], ls="--", lw=1., color=SUB)
        for a in ALL:
            ax.scatter(p[a]["miou"], p[a]["crowded_recall"], label=NAMES[a],
                       marker=shapes[a], s=172, color=palette[a], edgecolor="white", lw=1.3, zorder=3)
        ax.set_xlim(min(x)-.32, max(x)+.32)
        ax.set_ylim(min(y)-3, max(y)+3)
        ax.set_xlabel("Dense mIoU (%)")
        ax.set_ylabel("Crowded recall (%)", labelpad=6)
        ax.grid(color=RULE)
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(.50, .11), frameon=False,
               ncol=4, columnspacing=3.8, fontsize=11)
    return fig


def csv_table(path, records):
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def export_tables(data, target):
    csv_table(target/"scores.csv", [
        dict(seed=s, policy=a, **data[s]["score"][a]) for s in SEEDS for a in ALL])
    csv_table(target/"paired.csv", [
        dict(seed=s, contrast=name, metric=k, **contrast[k]) for s in SEEDS
        for name, contrast in data[s]["contrasts"].items() for k in METRICS])
    csv_table(target/"probes.csv", [
        dict(seed=s, cadence=k, **data[s]["labels"][k]) for s in SEEDS for k in ("primary", "full")])
    jobs, ranks = [], []
    for s in SEEDS:
        for a in ("smoke", "targets", *data[s]["order"]):
            rec = data[s]["jobs"][a]
            done, audit = rec["done"], rec["wandb"]
            cfg, ar = done["config"], audit["artifacts"]
            jobs.append(dict(seed=s, arm=a, run=done["url"], evidence=ar["pr54-evidence"]["url"],
                             xprof=ar["xprof-profile"]["url"], measured=cfg["commit"],
                             step_zero=cfg["initial_sha256"], readout=cfg["readout_sha256"],
                             data_order=cfg["train_order"], label_cache=done["labels_sha256"],
                             checkpoint=done.get("selector_sha256") or "", head=done.get("final_sha256") or "",
                             evaluation=done.get("evaluation_sha256") or "", metrics=done["metrics_sha256"],
                             history=done["history_sha256"], profiles=done["profiles_sha256"],
                             packages=rec["packages_sha256"], uv_lock=cfg["lock_sha256"]))
            for rank in rec["xprof"]["ranks"]:
                ranks.append(dict(seed=s, arm=a, **rank))
    csv_table(target/"runs.csv", jobs)
    csv_table(target/"profiles.csv", ranks)


PAGES = (outcome, gates, comparisons, labels, tracking, learning, mechanism, speed, device, profile, frontier)


def render(record, out):
    data = record["study"]
    if set(data) != set(SEEDS) or record["draws"] != 20_000 or not record["commit"].startswith("43f6bad"):
        raise ValueError("Expected the complete two-seed PR #54 aggregate")
    out.mkdir(exist_ok=False, parents=True)
    export_tables(data, out)
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                         "axes.labelcolor": SUB, "axes.titlecolor": INK, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "xtick.color": SUB, "ytick.color": SUB, "xtick.major.size": 0, "ytick.major.size": 0,
                         "pdf.fonttype": 42}), PdfPages(out/"replay-credit.pdf", metadata={
                             "Title": "SoftWhere K72 | NMS replay vs direct exchange",
                             "CreationDate": None, "ModDate": None}) as book:
        for i, draw in enumerate(PAGES, 1):
            fig = draw(data)
            fig.savefig(out/f"{i:02d}-{draw.__name__}.png", dpi=150)
            book.savefig(fig)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = args.study.read_bytes()
    if args.study.suffix == ".gz":
        payload = gzip.decompress(payload)
    render(json.loads(payload), args.output)


if __name__ == "__main__":
    main()
