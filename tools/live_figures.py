"""Render the PR55 public aggregate, without training data, credentials or hardware.

python tools/live_figures.py study.json[.gz] OUTPUT
Use the same directory as credit_figures.py for its table and CSV helpers.
"""

import argparse
import gzip
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

if __package__:
    from . import credit_figures as base
else:
    import credit_figures as base

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

plt, mpl, table = base.plt, base.mpl, base.table
SEEDS, METRICS, MNAME = base.SEEDS, base.METRICS, base.MNAME
INK, SUB, RULE, PAPER = base.INK, base.SUB, base.RULE, base.PAPER
GREEN, BLUE, GOLD, RED = base.GREEN, base.BLUE, base.GOLD, base.RED
PR55_MEASURED = "c583ad3669ad604064f18c21d9131d4600e02cee"
LIVE = ("live_exchange", "live_replay")
FIT = ("control", "exchange", "replay", *LIVE)
ALL = ("frozen", "lookwhere", "grid", *FIT)
JOBS = ("smoke", "targets", *FIT)
NAMES = dict(zip(ALL, ("Initial head", "LookWhere D2", "Grid", "Task only", "Frozen exchange",
                       "Frozen replay", "Live exchange", "Live replay"), strict=True))
COLORS = dict(zip(FIT, (SUB, "#6870ac", "#b06523", BLUE, GREEN), strict=True))
GAP, OLD, TASK = "live_replay-live_exchange", "replay-exchange", "live_replay-control"
STEPS = (0, 136, 280, 424, 560)
PAIRS = (GAP, OLD, TASK, "live_exchange-control", "replay-control", "exchange-control",
         "live_replay-replay", "live_exchange-exchange", "live_replay-frozen", "replay-frozen",
         "control-frozen", "live_replay-lookwhere", "live_replay-grid", "replay-lookwhere", "replay-grid")
RULES = (
    ("interaction_adj_low", "Interaction, adjusted lower", "interaction", "miou", "adj_low", ">", 0),
    ("miou_gain", "Live gain, estimate", GAP, "miou", "delta", "≥", .5),
    ("miou_adj_low", "Live gain, adjusted lower", GAP, "miou", "adj_low", ">", 0),
    ("miou_vs_control", "Gain over task only", TASK, "miou", "delta", ">", 0),
    ("crowded_vs_exchange", "Crowded vs live exchange", GAP, "crowded_recall", "low", "≥", -.5),
    ("crowded_vs_control", "Crowded vs task only", TASK, "crowded_recall", "low", "≥", -.5),
)


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _numeric(row: dict, keys: str, *, nullable=False) -> dict:
    selected = {k: row[k] for k in keys.split()}
    _require(all((nullable and v is None) or (type(v) in (float, int) and math.isfinite(v))
                 for v in selected.values()), "Expected finite aggregate metrics")
    return selected


def _flags(panel: dict) -> dict:
    checks = {}
    for name, _, contrast, metric, stat, op, threshold in RULES:
        x = panel["contrasts"][contrast][metric][stat]
        checks[name] = x > threshold if op == ">" else x >= threshold
    return {**checks, "pass": all(checks.values())}


def _validate(record: dict) -> dict:
    data = {str(k): v for k, v in record["study"].items()}
    _require(record["commit"] == PR55_MEASURED and record["draws"] == 20_000
             and record["bootstrap_seed"] == 42 and len(record["study"]) == 2
             and set(data) == set(SEEDS), "Wrong PR55 study")
    for seed, panel in data.items():
        scores, contrasts = panel["score"], panel["contrasts"]
        _require(set(scores) == set(ALL) and set(panel["history"]) == set(FIT)
                 and set(contrasts) == {*PAIRS, "interaction"}
                 and set(panel["jobs"]) == set(JOBS) and set(panel["live"]) == set(LIVE)
                 and tuple(panel["order"]) == (FIT if seed == "42" else FIT[::-1]), "Incomplete study cells")
        _require(all(0 <= v <= 100 for row in scores.values()
                     for v in _numeric(row, " ".join(METRICS)).values()), "Invalid score")
        _require(tuple(_index(r) for r in panel["shadow"]) == STEPS, "Wrong shadow schedule")
        for arm in FIT:
            _require([r["index"] for r in panel["history"][arm]] == list(range(568)), "Incomplete fit")
        for name, metrics in contrasts.items():
            _require(set(metrics) == set(METRICS), "Incomplete paired contrast")
            if name != "interaction":
                left, right = name.split("-")
            for k, row in metrics.items():
                _numeric(row, "a b delta low high adj_low adj_high")
                a, b = ((contrasts[GAP][k]["delta"], contrasts[OLD][k]["delta"]) if name == "interaction"
                        else (scores[left][k], scores[right][k]))
                _require(all(math.isclose(row[field], x, abs_tol=1e-9)
                             for field, x in (("a", a), ("b", b), ("delta", a-b)))
                         and row["adj_low"] <= row["low"] <= row["high"] <= row["adj_high"],
                         "Inconsistent paired contrast")
        flags = record["gate"]["by_seed"]
        _require(flags.get(seed, flags.get(int(seed))) == _flags(panel), "Decision disagrees with bounds")
    _require(record["gate"]["pass"] is all(_flags(p)["pass"] for p in data.values()), "Wrong joint decision")
    return data


def _page(number, section, title, subtitle, note):
    fig = plt.figure(figsize=(14, 8.4), facecolor="white")
    fig.add_artist(Rectangle((0, .923), 1, .077, color=INK, linewidth=0))
    fig.text(.044, .960, "SOFTWHERE    /    K72     +     LIVE REPLAY", color="white", fontsize=11,
             weight="bold", va="center", url="https://github.com/engichang1467/softwhere/pull/55")
    fig.text(.956, .960, f"{section.upper()}      /      {number:02d}", color="#abe6d9",
             fontsize=11, weight="bold", va="center", ha="right")
    fig.text(.044, .851, title, fontsize=23, weight="bold", color=INK)
    fig.text(.044, .804, subtitle, fontsize=12, color=SUB)
    fig.add_artist(Line2D([.044, .956], [.112]*2, color=RULE))
    fig.text(.044, .075, note, fontsize=10.2, color=SUB, va="center", linespacing=1.45)
    fig.text(.044, .017, "ADE20K TRAIN SPLIT    /    DEVELOPMENT    •    K72    •    FOUR TPU v6e CHIPS",
             color=SUB, fontsize=8.6, weight="bold")
    fig.text(.956, .017, f"PR 55    /    {PR55_MEASURED[:10]}", ha="right", color=SUB, fontsize=8.6)
    return fig


def _interval(row, adjusted=False):
    prefix = "adj_" if adjusted else ""
    return f"{row['delta']:+.3f}  [{row[prefix+'low']:+.3f}, {row[prefix+'high']:+.3f}]"


def _fmt(x, precision=2):
    return "—" if x is None else f"{x:.{precision}f}"


def _pct(n, d):
    return f"{100*n/d:.1f}%" if d else "—"


def decision(data):
    passed = all(_flags(p)["pass"] for p in data.values())
    title = ("Live replay meets the joint rule in both seeds" if passed else
             "Live replay falls short of the joint development rule")
    fig = _page(1, "Decision", title,
                "Replay minus exchange in mIoU points   /   20,000 paired scene draws per seed   /   98.75% intervals",
                "Interaction = live replay advantage − frozen-pair replay advantage. Each seed must pass all six checks on page 2.\n"
                "Intervals condition on the fitted heads. This calibration split has informed earlier studies.")
    for j, (key, label) in enumerate((("interaction", "Change in replay advantage"), (GAP, "Live replay advantage"))):
        x = .045 + j*.47
        fig.text(x, .718, label, fontsize=15, weight="bold")
        ax = fig.add_axes([x+.053, .225, .365, .428])
        rows = [data[s]["contrasts"][key]["miou"] for s in SEEDS]
        limits = [0, .5 if j else 0] + [r[k] for r in rows for k in ("adj_low", "delta", "adj_high")]
        pad = max(.005, .12*(max(limits)-min(limits)))
        ax.set_xlim(min(limits)-pad, max(limits)+pad)
        ax.axvline(0, color=SUB, lw=1)
        if j:
            ax.axvline(.5, color=GOLD, ls="--", lw=1.4)
            ax.text(.5, 1.36, "+0.50 required gain", color=GOLD, ha="right", fontsize=10,
                    bbox=dict(fc="white", ec="none", pad=1))
        for y, r in zip((1, 0), rows):
            ax.hlines(y, r["adj_low"], r["adj_high"], color=GREEN, lw=3)
            ax.scatter(r["delta"], y, s=115, color=GREEN, edgecolor="white", zorder=4)
            ax.text(.5, y-.31, _interval(r, True), transform=ax.get_yaxis_transform(),
                    ha="center", fontsize=11.6, weight="bold", bbox=dict(fc="white", ec="none", pad=2))
        ax.set(yticks=[1, 0], yticklabels=["Seed 42", "Seed 43"], ylim=(-.55, 1.63))
        ax.set_xlabel("Difference (percentage points)", labelpad=8)
        ax.grid(axis="x", color=RULE)
    return fig


def gates(data):
    fig = _page(2, "Decision", "Which criteria held in each seed?",
                "Unrounded comparisons determine each result   /   mIoU and crowded recall in percentage points",
                "Adjusted lower bounds are from two-sided 98.75% intervals. Crowded recall uses nominal 95% lower bounds.\n"
                "The last two rows compare live replay against the indicated control. All gains use ordinary greedy inference.")
    rows = []
    for key, label, pair, metric, field, op, threshold in RULES:
        row = [label, f"{op} {threshold:+.2f}" if threshold else f"{op} 0"]
        for s in SEEDS:
            x = data[s]["contrasts"][pair][metric][field]
            row += [f"{x:+.4f}", "Pass" if _flags(data[s])[key] else "Miss"]
        rows.append(row)
    ax = table(fig, [.044, .199, .912, .525], ["Requirement", "Rule", "Seed 42", "Result", "Seed 43", "Result"],
               rows, [31, 11, 16, 13, 16, 13], size=12)
    for txt in ax.texts:
        if txt.get_text() in ("Pass", "Miss"):
            txt.set_color(GREEN if txt.get_text() == "Pass" else RED)
            txt.set_weight("bold")
    return fig


def interaction(data):
    fig = _page(3, "Interaction", "Does refreshing the pair change the replay advantage?",
                "Each segment connects the two fitted heads that use the same source of decisions   /   endpoint scores in percent",
                "The interaction subtracts the frozen-pair slope from the live-pair slope. A larger gap can arise if exchange deteriorates.\n"
                "Task only is the horizontal reference. Each panel uses its own mIoU scale.")
    for j, s in enumerate(SEEDS):
        x = .083 + j*.47
        ax = fig.add_axes([x, .265, .38, .423])
        p = data[s]
        ax.set_title(f"Seed {s}", loc="left", pad=14)
        task = p["score"]["control"]["miou"]
        ax.axhline(task, color=SUB, lw=1.4, ls="--")
        ax.grid(axis="y", color=RULE)
        for arms, color, marker, name in ((FIT[1:3], GOLD, "s", "Frozen pairs"), (LIVE, GREEN, "o", "Live pairs")):
            y = [p["score"][arm]["miou"] for arm in arms]
            ax.plot([0, 1], y, lw=2.5, marker=marker, ms=9, label=name, color=color)
        ax.set(xlim=(-.42, 1.42), xticks=[0, 1], xticklabels=["Exchange", "Replay"], ylabel="Dense mIoU (%)")
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.margins(y=.15)
        for k, title, color, pair in ((0, "Frozen", GOLD, OLD), (1, "Live", GREEN, GAP)):
            d = p["contrasts"][pair]["miou"]["delta"]
            fig.text(x+.09+.205*k, .166, f"{title}    {d:+.4f} pp", ha="center", color=color,
                     fontsize=12, weight="bold")
    return fig


def quality(data):
    fig = _page(4, "Calibration", "Ordinary greedy inference across the eight K72 policies",
                "2,019 calibration images from 2,010 linked scenes   /   batch one   /   all four metrics in percent",
                "Small and crowded measure recall of 3–25 cell components on images with at least three and six eligible components, respectively.\n"
                "The three references come from PR #53. Frozen exchange and replay train on cached decisions. Initial head has no new updates.")
    for i, seed in enumerate(SEEDS):
        x = .044 + i*.468
        fig.text(x, .727, f"Seed {seed}", weight="bold", fontsize=15)
        rows = [[NAMES[a], *(_fmt(data[seed]["score"][a][k]) for k in METRICS)] for a in ALL]
        table(fig, [x, .152, .444, .54], ["Policy", *MNAME], rows, [34, 15, 15, 16, 20],
              highlights=(7,), size=11.15)
    return fig


def contrasts(data):
    fig = _page(5, "Controls", "How large are the paired gaps to each control?",
                "First minus second policy   /   nominal 95% paired scene intervals   /   percentage points",
                "The primary mIoU comparisons use adjusted intervals on page 1. All paired metrics and bounds are in paired.csv.\n"
                "Resampling repeats all policies on the same whole scenes within a seed. The two training seeds remain separate.")
    pairs = (GAP, OLD, TASK, "live_exchange-control", "live_replay-replay", "live_exchange-exchange",
             "live_replay-frozen", "live_replay-lookwhere", "live_replay-grid")
    rows = []
    for pair in pairs:
        a, b = pair.split("-")
        rows.append([NAMES[a] + " − " + NAMES[b],
                     *(_interval(data[s]["contrasts"][pair][k]) for s in SEEDS for k in ("miou", "crowded_recall"))])
    table(fig, [.044, .153, .912, .59], ["Comparison", "42  •  mIoU", "42  •  Crowded", "43  •  mIoU", "43  •  Crowded"],
          rows, [25, 18.7, 18.8, 18.7, 18.8], highlights=(0,), size=9.55)
    return fig


def _cohorts(data):
    for s in SEEDS:
        p = data[s]
        yield s, "cached", p["labels"]["primary"]
        for a in LIVE:
            yield s, a, p["live"][a]


def proposals(data):
    fig = _page(6, "Training decisions", "Where do exchange and replay prefer different patches?",
                "71 scheduled batches × 32 images per fit   /   one proposal per image   /   same slot draw across arms",
                "The frozen cohort is shared. Live cohorts can differ. Set Δ counts legal pairs with different sets, including ties and voids.\n"
                "Each bar counts decisions where just one branch prefers the alternative. Robust reversals need a changed set and both margins above 0.0001.")
    rows = []
    for s, arm, r in _cohorts(data):
        opposite = r["exchange_only"] + r["replay_only"]
        rows.append([s + "  /  " + NAMES.get(arm, "Frozen pairs"), f"{r['attempts']:,}", f"{r['excluded']:,}",
                     f"{r['accepted']:,}", f"{r['changed']:,}", opposite, _pct(opposite, r["accepted"]), r["robust"]])
    table(fig, [.044, .419, .912, .331],
          ["Cohort", "Attempts", "Excluded", "Kept", "Set Δ", "Opposite", "% of kept", "Robust"],
          rows, [24, 11, 11, 10, 10, 11, 12, 11], highlights=(2, 5), size=10.8)
    limit = max(1, *(r[k] for _, _, r in _cohorts(data) for k in ("exchange_only", "replay_only")))
    for j, s in enumerate(SEEDS):
        ax = fig.add_axes([.147+j*.456, .194, .312, .158])
        for y, r in enumerate([data[s]["live"]["live_replay"], data[s]["live"]["live_exchange"],
                               data[s]["labels"]["primary"]]):
            for v, sign, c in ((r["exchange_only"], -1, BLUE), (r["replay_only"], 1, GREEN)):
                ax.barh(y, sign*v, color=c, height=.56)
                ax.text(sign*(v+limit*.045), y, f"{v}", color=c,
                        ha="right" if sign == -1 else "left", va="center", fontsize=10, weight="bold")
        ax.axvline(0, color=INK, lw=.9)
        ax.set(yticks=range(3), yticklabels=["Live replay", "Live exchange", "Frozen pairs"],
               xticks=[], xlim=(-1.27*limit, 1.27*limit))
        ax.set_xlabel(f"Exchange only      /      Seed {s}      /      Replay only", fontsize=10)
    return fig


SURVIVAL = (
    ("original_eligible", "Original eligible"), ("alternative_eligible", "Alternative eligible"),
    ("both_eligible", "Both eligible"), ("original_same_slot", "Original at same slot"),
    ("original_same_map", "Original in same map"), ("original_anywhere", "Original anywhere"),
    ("alternative_same_slot", "Alternative at same slot"), ("alternative_same_map", "Alternative in same map"),
    ("alternative_anywhere", "Alternative anywhere"), ("same_pair", "Same proposal"),
    ("same_pair_accepted", "Same proposal accepted"), ("repriced_accepted", "Forced pair accepted"),
)


def _live_rows(data):
    return [(s, arm, data[s]["live"][arm]) for s in SEEDS for arm in LIVE]


def survival(data):
    fig = _page(7, "Pair survival", "Which frozen decisions remain available on the live path?",
                "All cells condition on accepted frozen pairs   /   bar length and percentage use the denominator above each column",
                "Eligibility is checked before the sampled slot. Map and final membership use the ordinary live layout.\n"
                "A matching proposal precedes suffix rejection. A forced pair can be legal even when the live proposal changes.")
    ax = fig.add_axes([.044, .149, .912, .61])
    ax.set_axis_off()
    for i, (_, name) in enumerate(SURVIVAL):
        y = 11-i
        if not i % 2:
            ax.add_patch(Rectangle((0, y), 100, 1, fc=PAPER, ec="none"))
        ax.text(.5, y+.5, name, fontsize=10.7, va="center", color=INK)
    for j, (s, arm, r) in enumerate(_live_rows(data)):
        x, color, d = 25 + j*18.75, COLORS[arm], r["frozen_accepted"]
        ax.text(x+8.8, 13.05, s+"  /  "+NAMES[arm], ha="center", fontsize=11.5, color=color, weight="bold")
        ax.text(x+8.8, 12.32, f"n = {d:,}", ha="center", fontsize=10, color=SUB)
        for i, (metric, _) in enumerate(SURVIVAL):
            n, y = r[metric], 11-i
            _require(0 <= n <= d, "Survival count exceeds its denominator")
            if d:
                ax.add_patch(Rectangle((x, y+.17), 17.55*n/d, .66, fc=color, alpha=.18, ec="none"))
            ax.text(x+.55, y+.5, f"{n:,}", va="center", fontsize=10.4)
            ax.text(x+17.15, y+.5, _pct(n, d), va="center", ha="right", fontsize=10.4, weight="bold")
    ax.set(xlim=(0, 100), ylim=(0, 13.65))
    return fig


def flips(data):
    fig = _page(8, "Repricing", "How often does an accepted frozen sign change?",
                "Each branch compares its own frozen and current labels on the same ordered pair",
                "Natural comparisons require the same proposed pair and joint acceptance. Forced comparisons rebuild the old original’s suffix first.\n"
                "The two groups can overlap. Ineligible pairs, ties and void labels never enter a sign-change denominator.")
    for i, (title, prefix, denom) in enumerate((("Same live proposal", "", "same_pair_accepted"),
                                              ("Forced old proposal", "repriced_", "repriced_accepted"))):
        y = .72 - i*.316
        fig.text(.044, y, title, size=14, weight="bold")
        rows = []
        for s, a, r in _live_rows(data):
            n = r[denom]
            ex, rp = (r[prefix+k+"_flips"] for k in ("exchange", "replay"))
            _require(0 <= max(ex, rp) <= n and min(ex, rp) >= 0, "Sign change outside accepted group")
            rows.append([s+"  /  "+NAMES[a], n, ex, _pct(ex, n), rp, _pct(rp, n)])
        table(fig, [.044, y-.252, .912, .228],
              ["Live fit", "Comparable", "Exchange flips", "Exchange %", "Replay flips", "Replay %"],
              rows, [25, 15, 16, 14, 16, 14], size=11)
    return fig


def tracking(data):
    fig = _page(9, "Slot retention", "How often does the original patch retain its slot?",
                "Original site at the same selection step   /   32-update blocks   /   all 18,176 training images per fit",
                "Each block uses every image, including exclusions and steps without pair loss. The final block contains 24 updates.\n"
                "Reordering can lower slot matches even when a site remains selected. The conditional survival table on page 7 uses frozen acceptances.")
    series = {}
    for s in SEEDS:
        for a in FIT:
            ends, hits = zip(*_blocks(data[s]["history"][a], "step_matches"))
            series[s, a] = np.array(hits)*100/32
    top = min(102, max(5, max(max(y) for y in series.values())*1.18))
    for i, s in enumerate(SEEDS):
        ax = fig.add_axes([.092+.467*i, .27, .38, .416])
        ax.set_title(f"Seed {s}", loc="left", pad=12)
        for a in FIT:
            ax.plot(ends, series[s, a], label=NAMES[a], color=COLORS[a], lw=1.9,
                    ls="-" if a in LIVE else "--", marker="o", ms=3)
        ax.set(xlim=(20, 580), ylim=(0, top), xticks=[32, 128, 256, 384, 480, 568],
               xlabel="Updates completed", ylabel="Matching slot (%)")
        ax.grid(axis="y", color=RULE)
    base.legend(fig, ax)
    return fig


def _index(row):
    value = row["index"]
    _require(type(value) is int and value == row["update"], "Invalid shadow index")
    return value


def _cosine(row, prefix):
    value, valid = row[prefix + "_cosine"], row[prefix + "_cosine_valid"]
    _require(valid in (0, 1) and -1.000001 <= value <= 1.000001, "Invalid shadow cosine")
    return value if valid else None


def gradients(data):
    fig = _page(10, "Common state", "How much does the gradient change with the label?",
                "Task-only head before each update   /   replay gradient minus exchange gradient   /   unclipped auxiliary terms",
                "At the same weights and decisions, only sign reversals change the auxiliary gradient. Cosine compares that difference to the task gradient.\n"
                "Missing cosine indicates a zero norm. The CSV includes branch norms, inner products and acceptance counts for both sources.")
    for i, s in enumerate(SEEDS):
        rows = data[s]["shadow"]
        for j, label in enumerate(("Gradient difference norm", "Cosine with task")):
            ax = fig.add_axes([.088+i*.478, .534-j*.32, .374, .188])
            ax.set_title(f"Seed {s}   /   {label}", loc="left", fontsize=12, pad=8)
            for source, color, mark in (("frozen", GOLD, "s"), ("live", GREEN, "o")):
                k = source + "_difference"
                series = [_cosine(r, k) if j else r[k+"_norm"] for r in rows]
                ax.plot(STEPS, series, marker=mark, lw=2, ms=6, color=color, label=source.capitalize()+" pairs")
            ax.set_xticks(STEPS)
            ax.grid(axis="y", color=RULE)
            if j:
                ax.axhline(0, color=SUB, lw=.85, ls="--")
            else:
                ax.set_ylim(bottom=0)
            ax.tick_params(labelsize=9)
    fig.text(.044, .141, "Horizontal axis     /     pre-update index", color=SUB, fontsize=10)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower right", bbox_to_anchor=(.958, .121),
               ncol=2, frameon=False, fontsize=11)
    return fig


def shadow(data):
    fig = _page(11, "Shadow updates", "One hypothetical AdamW step on a shared optimizer state",
                "Diagnostic cross-entropy in nats per valid pixel   /   lower is better   /   training batch 567 reused at all five checkpoints",
                "R − E is live replay minus live exchange after the hypothetical step. Negative values favor replay. Each row uses the same starting state.\n"
                "The five probes share a diagnostic batch. They are descriptive. All hypothetical updates are discarded.")
    rows = []
    for s in SEEDS:
        for r in data[s]["shadow"]:
            losses = [r[f"diagnostic_{a}_ce"] for a in ("before", "control", *LIVE)]
            counts = [f"{r[k+'_reversals']} / {r[k+'_accepted']}" for k in ("frozen", "live")]
            rows.append([f"{s}  /  {_index(r)}", *counts, *(_fmt(v, 6) for v in losses),
                         f"{losses[3]-losses[2]:+.7f}"])
    fig.text(.044, .718, "Frozen and live columns give reversals / accepted pairs out of 32 attempts.", color=SUB, size=11)
    table(fig, [.044, .161, .912, .523], ["Seed / index", "Frozen", "Live", "Before", "Task only",
                                         "Live exchange", "Live replay", "R − E"],
          rows, [13, 10, 9, 12, 12, 15, 14, 15], size=10.7)
    return fig


def _blocks(rows, metric):
    weight = {"task_ce": "pixels", "pair_loss": "active"}.get(metric)
    for start in range(0, len(rows), 32):
        group = rows[start:start+32]
        w = [r[weight] if weight else 1 for r in group]
        yield start+len(group), np.average([r[metric] for r in group], weights=w) if sum(w) else np.nan


def learning(data):
    fig = _page(12, "Training", "Optimization across the five fits",
                "One epoch   /   blocks of 32 updates ending at the indicated update count   /   24 updates in the final block",
                "Task CE weights valid pixels. Pair loss weights accepted labels and leaves empty blocks blank. The total gradient norm precedes clipping.\n"
                "Every auxiliary arm uses the same 71 scheduled batches. The live arms can accept different pairs after their heads diverge.")
    for i, s in enumerate(SEEDS):
        for j, (metric, label) in enumerate((("task_ce", "Task CE"), ("pair_loss", "Pair loss"),
                                              ("grad_norm", "Gradient norm"))):
            ax = fig.add_axes([.086+j*.304, .516-i*.30, .25, .194])
            ax.set_title(f"Seed {s}   /   {label}", loc="left", fontsize=12, pad=9)
            for arm in FIT:
                if metric == "pair_loss" and arm == "control":
                    continue
                x, y = zip(*_blocks(data[s]["history"][arm], metric))
                ax.plot(x, y, color=COLORS[arm], lw=1.8, label=NAMES[arm], ls="-" if arm in LIVE else "--")
            ax.set(xlim=(0, 578), xticks=[32, 160, 288, 416, 568])
            ax.tick_params(labelsize=9)
            ax.grid(axis="y", color=RULE)
    base.legend(fig, ax)
    return fig


def _mechanisms(data):
    for s in SEEDS:
        for name, key in (("Frozen", "replay_vs_exchange"), ("Live", "live_replay_vs_live_exchange")):
            yield s, name, data[s]["diagnostics"]["contrasts"][key]


def mechanism(data):
    fig = _page(13, "After fitting", "Do the fitted scores agree with replay preferences?",
                "Fixed PR #53 panel   /   147 confirmed cases for seed 42 and 157 for seed 43   /   separate from optimization",
                "Agreement needs positive signed margin on the original owning map. Agreement gaps are replay minus exchange in points with nominal 95% bounds.\n"
                "Layout changes below use all 2,019 images. The confirmed subset and signed-margin intervals are in layouts.csv.")
    rows = []
    for a in FIT:
        row = [NAMES[a]]
        for s in SEEDS:
            d = data[s]["diagnostics"]["arms"][a]
            row.extend((d["agreed"], f"{d['agreement_pct']:.2f}%", f"{d['signed_margin']:+.5f}"))
        rows.append(row)
    table(fig, [.044, .474, .912, .276],
          ["Fit", "42  /  Hits", "42  /  Agree", "42  /  Margin", "43  /  Hits", "43  /  Agree", "43  /  Margin"],
          rows, [20, 11, 14, 15, 11, 14, 15], highlights=(4,), size=11.1)
    rows = []
    for s, label, p in _mechanisms(data):
        q = p["sites"]
        rows.append([s+"  /  "+label, _interval(p["agreement_pp"]), f"{q['changed_sets_pct']:.2f}%",
                     _fmt(q["mean_changed_sites"]), _fmt(q["mean_changed_slots"])])
    table(fig, [.044, .152, .912, .249], ["Pair source", "Agreement gap [95%]", "Set changed", "Sites added", "Slots changed"],
          rows, [18, 29, 17, 18, 18], highlights=(1, 3), size=11.1)
    return fig


def _measurements(data):
    for s in SEEDS:
        for arm in ("targets", *FIT):
            job = data[s]["jobs"][arm]
            stage = "targets" if arm == "targets" else "train"
            prefix = "prep/" if stage == "targets" else "train/"
            metrics = job["done"]["metrics"]
            yield s, arm, job, job["monitor"][stage]["warm"], prefix, metrics


def _timings(data):
    for s, a, _, warm, prefix, metrics in _measurements(data):
        row = {key: metrics[prefix+key] for key in ("wall_s", "images_s", "warm_images_s", "ray_wait_s")}
        _require(warm["steps"] == 560 and math.isclose(row["warm_images_s"]*warm["step_s"], 17920)
                 and math.isclose(row["images_s"]*row["wall_s"], 18176), "Inconsistent throughput")
        row["eval_s"] = metrics.get("eval/wall_s")
        history = data[s]["history"].get(a, [])
        for key in ("price_s", "audit_s"):
            row[key] = data[s]["live"][a][key] if a in LIVE else None
        row["shadow_s"] = sum(r["wall_s"] for r in data[s]["shadow"]) if a == "control" else None
        for kind, scheduled in (("scheduled_ms", True), ("ordinary_ms", False)):
            times = [r["seconds"] for r in history[8:] if (r["index"] % 8 == 0) == scheduled]
            row[kind] = float(1000 * np.median(times)) if times else None
        yield dict(seed=s, arm=a, **_numeric(row, " ".join(row), nullable=True))


def cost(data):
    fig = _page(14, "Cost", "Time spent fitting each head and preparing frozen pairs",
                "Measured on four chips   /   wall time includes logging and checkpoint recovery   /   evaluation and profiling separate",
                "Warm rate = 17,920 images divided by summed step durations over updates 9–568. Between-step pauses are excluded from this rate.\n"
                "Rank-zero timings for Ray wait, teacher pricing, survival audits and shadow checks are included in wall time.")
    rows = []
    for r in _timings(data):
        label = r["seed"]+"  /  "+NAMES.get(r["arm"], "Frozen cache")
        rows.append([label, *(_fmt(r[k]) for k in ("wall_s", "images_s", "warm_images_s", "ray_wait_s",
                                                   "price_s", "audit_s", "shadow_s", "eval_s"))])
    table(fig, [.044, .152, .912, .598],
          ["Stage", "Wall s", "img/s", "Warm img/s", "Ray s", "Price s", "Audit s", "Shadow s", "B1 eval s"],
          rows, [23, 9, 9, 12, 8, 9, 9, 11, 10], highlights=(4, 5, 10, 11), size=10.3)
    return fig


def scheduled(data):
    fig = _page(15, "Step timing", "How much longer are the scheduled training steps?",
                "Median synchronized step duration in milliseconds   /   first eight updates removed   /   rank zero",
                "After warmup, 70 positions are scheduled and 490 are ordinary. Task only includes four shadow checks at scheduled positions.\n"
                "Live steps include fresh labels and survival audits. The observed difference cannot isolate teacher cost or prediction latency.")
    rows = [r for r in _timings(data) if r["arm"] in FIT]
    maximum = max(max(r["ordinary_ms"], r["scheduled_ms"]) for r in rows)
    for j, s in enumerate(SEEDS):
        ax = fig.add_axes([.169+.477*j, .252, .305, .43])
        ax.set_title("Seed "+s, loc="left", fontsize=14, pad=14)
        for i, r in enumerate(r for r in rows if r["seed"] == s):
            a, b = r["ordinary_ms"], r["scheduled_ms"]
            ax.barh(4-i+.14, a, height=.26, color="#9aaebc")
            ax.barh(4-i-.14, b, height=.26, color=COLORS[r["arm"]])
            for y, v in ((4-i+.14, a), (4-i-.14, b)):
                ax.text(v+.018*maximum, y, f"{v:.1f}", va="center", fontsize=9)
        ax.set(yticks=range(5), yticklabels=[NAMES[a] for a in FIT[::-1]],
               xlim=(0, max(1, maximum*1.25)), xlabel="Median step duration (ms)")
        ax.grid(axis="x", color=RULE)
    fig.text(.5, .14, "Upper gray bar     /     ordinary                 Lower colored bar     /     scheduled",
             ha="center", color=SUB, fontsize=10)
    return fig


def device(data):
    fig = _page(16, "Host monitor", "Activity during measured warm steps",
                "tpu-top   /   median per display slot, then median across four slots   /   duty range in percentage points",
                "Polls can lag steps. Coverage counts distinct steps with a poll out of 560. Display slots have no authenticated rank mapping.\n"
                "Elapsed includes pauses. Only in-step polls enter the medians. HBM here is occupancy. Missing data remain blank or dashed.")
    rows = []
    for s, a, _, w, _, _ in _measurements(data):
        row = [s+"  /  "+NAMES.get(a, "Frozen cache"), w["samples"], w["steps_with_samples"], w["gaps_over_5s"]]
        row += [_fmt(w[k], 1) for k in ("step_s", "elapsed_s")]
        row += [_fmt(w[k]["median"]) for k in ("duty_pct", "tensorcore_pct", "hbm_pct")]
        rows.append([*row, _fmt(w["duty_pct"]["spread_pp"], 1)])
    table(fig, [.044, .152, .912, .595], ["Stage", "Polls", "Steps", "Gaps >5s", "Step s", "Elapsed s",
                                         "Duty %", "TensorCore %", "HBM %", "Duty range"],
          rows, [21, 6, 6, 9, 8, 9, 9, 12, 9, 11], highlights=(4, 5, 10, 11), size=10.1)
    return fig


def profile(data):
    fig = _page(17, "XProf", "Four-rank profiles on disposable copies",
                "One primer, three warmups and five active steps   /   infeed and outfeed included   /   live audit work excluded",
                "Peak is the largest per-chip allocator high-water mark. Other columns are medians across ranks. Duty here comes from XProf.\n"
                "Auxiliary fits include one scheduled step in five here, versus one in eight during training. These captures omit shadow steps.")
    rows = []
    for s, a, job, *_ in _measurements(data):
        ranks = job["xprof"]["ranks"]
        peak = max(r["peak_hbm_gib"] for r in ranks)
        summary = [np.median([r[k] for r in ranks]) for k in ("profiled_p50_ms", "duty_cycle_pct",
                   "compute_efficiency_pct", "hbm_bandwidth_pct", "roofline_efficiency_pct")]
        rows.append([s+"  /  "+NAMES.get(a, "Frozen cache"), f"{peak:.3f}", *(_fmt(x) for x in summary)])
    table(fig, [.044, .152, .912, .595], ["Stage", "Peak GiB", "Step ms", "Duty %", "Compute %", "HBM BW %", "Roofline %"],
          rows, [23, 12, 12, 12, 13, 14, 14], highlights=(4, 5, 10, 11), size=11)
    return fig


def frontier(data):
    fig = _page(18, "Calibration", "Segmentation quality and crowded coverage",
                "K72   /   higher and farther right is better   /   common axes across seeds   /   dashed lines mark the initial head",
                "Overlapping points can conceal small differences. Page 4 gives absolute scores and paired.csv gives uncertainty for paired comparisons.\n"
                "Development results cannot establish held-out performance or prediction speed. A pass still requires independent confirmation.")
    palette = dict(frozen=INK, lookwhere="#a72648", grid=GOLD, **COLORS)
    shapes = ("X", "*", "s", "o", "D", "^", "d", "v")
    values = [p["score"][arm] for p in data.values() for arm in ALL]

    def limits(key):
        x = [r[key] for r in values]
        pad = max(.05, (max(x)-min(x))*.13)
        return min(x)-pad, max(x)+pad

    for i, s in enumerate(SEEDS):
        ax = fig.add_axes([.09+.467*i, .303, .387, .39])
        ax.set_title(f"Seed {s}", loc="left", pad=10)
        p = data[s]["score"]
        ax.axvline(p["frozen"]["miou"], ls="--", lw=1., color=SUB)
        ax.axhline(p["frozen"]["crowded_recall"], ls="--", lw=1., color=SUB)
        for a, mark in zip(ALL, shapes, strict=True):
            ax.scatter(p[a]["miou"], p[a]["crowded_recall"], label=NAMES[a], marker=mark,
                       s=115 if a in LIVE else 150, color=palette[a], edgecolor="white", lw=1., zorder=3)
        ax.set(xlim=limits("miou"), ylim=limits("crowded_recall"),
               xlabel="Dense mIoU (%)", ylabel="Crowded recall (%)")
        ax.grid(color=RULE)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .115),
               frameon=False, ncol=4, columnspacing=3.8, fontsize=11)
    return fig


PAGES = (decision, gates, interaction, quality, contrasts, proposals, survival, flips,
         tracking, gradients, shadow, learning, mechanism, cost, scheduled, device, profile, frontier)


COUNTS = ("attempts accepted excluded no_neighbor conflict fallback void tie legal scored changed "
          "changed_order exchange_only replay_only robust")
AUDIT = ("frozen_accepted fresh_accepted both neither " + " ".join(k for k, _ in SURVIVAL) +
         " exchange_flips replay_flips repriced_conflict repriced_legal repriced_void repriced_tie "
         "repriced_exchange_flips repriced_replay_flips changed_sites changed_slots")
CURVE = "index active step_matches pixels seconds wait task_ce pair_loss grad_norm"
ESTIMATE = "a b delta low high adj_low adj_high"
RANK = ("rank active events min_step_events tpu_events timeline_samples peak_hbm_gib hbm_capacity_gib "
        "peak_hbm_pct duty_cycle_pct profiled_p50_ms peak_gflops peak_hbm_gib_s hbm_ridge_flop_byte "
        "hbm_intensity_flop_byte measured_gflops hbm_gib_s hbm_bandwidth_pct roofline_efficiency_pct "
        "compute_efficiency_pct mxu_utilization_pct largest_snapshot_allocation_bytes")


def _decisions(data):
    for s, arm, r in _cohorts(data):
        counts = _numeric(r, COUNTS)
        opposite = counts["exchange_only"] + counts["replay_only"]
        _require(counts["attempts"] == 2272 == counts["accepted"] + counts["excluded"]
                 and all(type(n) is int and n >= 0 for n in counts.values())
                 and r["excluded"] == sum(r[k] for k in ("no_neighbor", "conflict", "fallback", "void", "tie"))
                 and r["legal"] == r["scored"] + r["void"] == r["accepted"] + r["tie"] + r["void"]
                 and opposite == r["reversed" if arm == "cached" else "flips"]
                 and 0 <= counts["robust"] <= opposite <= counts["accepted"], "Invalid proposal counts")
        yield dict(seed=s, source=arm, **counts, reversed=opposite)


def _survival(data):
    for s, a, r in _live_rows(data):
        counts = _numeric(r, AUDIT)
        _require(counts["frozen_accepted"] == data[s]["labels"]["primary"]["accepted"],
                 "Wrong frozen comparison population")
        _require(all(type(n) is int and n >= 0 for n in counts.values())
                 and r["accepted"] == r["both"] + r["neither"] + r["flips"]
                 and r["fresh_accepted"] <= min(r["frozen_accepted"], r["accepted"])
                 and r["same_pair_accepted"] <= min(r["fresh_accepted"], r["same_pair"], r["repriced_accepted"])
                 and r["both_eligible"] == r["repriced_conflict"] + r["repriced_legal"]
                 and r["repriced_legal"] == r["repriced_tie"] + r["repriced_void"] + r["repriced_accepted"],
                 "Inconsistent survival denominators")
        yield dict(seed=s, arm=a, **counts)


def _shadows(data):
    for s in SEEDS:
        for r in data[s]["shadow"]:
            fields = ("task_pixels task_ce task_norm diagnostic_pixels diagnostic_before_ce diagnostic_control_ce "
                      "diagnostic_live_exchange_ce diagnostic_live_replay_ce seconds wall_s update state_unchanged")
            row = dict(seed=s, index=_index(r), **_numeric(r, fields))
            _require(row["state_unchanged"] == 1, "Shadow update persisted")
            for source in ("frozen", "live"):
                row.update(_numeric(r, f"{source}_accepted {source}_reversals"))
                for branch in ("exchange", "replay", "difference"):
                    k = source + "_" + branch
                    row.update(_numeric(r, f"{k}_norm {k}_dot {k}_cosine_valid {k}_cosine"))
                    row[k+"_cosine"] = _cosine(r, k)
                    if branch != "difference":
                        row.update(_numeric(r, k+"_loss"))
            yield row


def _windows(data):
    for s, a, job, *_ in _measurements(data):
        stage = "targets" if a == "targets" else "train"
        for phase in ("full", "warm"):
            w = job["monitor"][stage][phase]
            fields = ("steps elapsed_s step_s between_step_s max_between_step_s samples "
                      "steps_with_samples between_step_samples max_gap_s gaps_over_5s")
            for name in ("hbm_pct", "tensorcore_pct", "duty_pct"):
                stat = w[name]
                _require(len(stat["slots"]) == 4, "Expected four monitor slots")
                slots = {f"slot_{i}": v for i, v in enumerate(stat["slots"])}
                yield dict(seed=s, arm=a, phase=phase, counter=name, **_numeric(w, fields),
                           **_numeric(stat, "median spread_pp pooled_median", nullable=True),
                           **_numeric(slots, " ".join(slots), nullable=True))


def _sha(value):
    _require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "Expected a digest")
    return value


def _jobs(data):
    runs, ranks = [], []
    for s in SEEDS:
        for a in ("smoke", "targets", *data[s]["order"]):
            job = data[s]["jobs"][a]
            done, artifacts = job["done"], job["wandb"]["artifacts"]
            cfg, audit = done["config"], job["wandb"]
            role = a if a in ("smoke", "targets") else "train"
            _require(cfg["study"] == "pr55" and cfg["commit"] == audit["commit"] == PR55_MEASURED,
                     "Wrong measured study or readback revision")
            _require(all((r["seed"], r["arm"], r["role"]) == (int(s), a, role)
                         for r in (cfg, audit, job["xprof"])), "Mislabeled job")
            _require(all(done[k] == audit[k] for k in ("run_id", "url", "metrics_sha256",
                                                       "history_sha256", "profiles_sha256")), "Stale readback")
            url = done["url"]
            match = re.fullmatch(r"(https://(?:wandb\.ai|forge\.coreweave\.com/wandb)/cataluna84/softwhere)"
                                 r"/runs/([a-z0-9]{8})", url)
            _require(match and match[2] == done["run_id"], "Unexpected run URL")
            row = dict(seed=s, arm=a, run=url, measured=cfg["commit"])
            for key, kind in (("evidence", "pr55-evidence"), ("xprof", "xprof-profile")):
                link = artifacts[kind]["url"]
                prefix = f"{match[1]}/artifacts/{kind}/"
                name = f"credit-{s}-{a}" if key == "evidence" else "xprof"
                version = link.rsplit("/", 1)[-1]
                collection = name + "-" + match[2]
                _require(re.fullmatch(r"v(?:0|[1-9][0-9]*)", version)
                         and link == f"{prefix}{collection}/{version}"
                         and artifacts[kind]["name"] == f"{collection}:{version}",
                         "Unexpected evidence URL")
                row[key] = link
            for key in ("initial_sha256", "readout_sha256", "train_order", "lock_sha256", "registration_sha256"):
                row[key] = _sha(cfg[key])
            for key in ("labels", "selector", "final", "evaluation", "metrics", "history", "profiles"):
                field = key+"_sha256"
                row[field] = "" if a == "targets" and key in ("selector", "final", "evaluation") else _sha(done[field])
            row["packages_sha256"] = _sha(job["packages_sha256"])
            row["complete_sha256"] = _sha(audit["complete_sha256"])
            runs.append(row)
            capture = job["xprof"]["ranks"]
            _require([r["rank"] for r in capture] == list(range(4)), "Wrong rank coverage")
            for r in capture:
                _require(r["active"] == 5 and r["include_infeed_outfeed"] is True
                         and r["bound_by"] in (None, "HBM", "Compute", "VMEM", "VMEM Read", "VMEM Write",
                                               "CMEM", "CMEM Read", "CMEM Write"), "Unexpected profile")
                ranks.append(dict(seed=s, arm=a, **_numeric(r, RANK, nullable=True), bound_by=r["bound_by"],
                                  include_infeed_outfeed=True, trace_sha256=_sha(r["trace_sha256"]),
                                  xplane_sha256=_sha(r["xplane_sha256"])))
    _require(len({r["run"] for r in runs}) == 14 and len({r["xplane_sha256"] for r in ranks}) == 56,
             "Duplicate jobs or captures")
    return runs, ranks


def _layouts(data):
    for s, label, d in _mechanisms(data):
        diag = data[s]["diagnostics"]
        n = diag["confirmed"]
        _require(n == (147 if s == "42" else 157) == d["sites_confirmed"]["denominator"]
                 and diag["images"] == 2019, "Wrong signed-margin population")
        row = dict(seed=s, source=label, images=2019, confirmed=n)
        for field, prefix in (("sites", "all"), ("sites_confirmed", "confirmed")):
            sites = _numeric(d[field], "changed_sets changed_sets_pct changed_orders order_only "
                             "mean_changed_sites mean_changed_slots")
            row.update({f"{prefix}_{k}": v for k, v in sites.items()})
        for field in ("agreement_pp", "signed_margin"):
            estimate = _numeric(d[field], "delta low high")
            row.update({f"{field}_{k}": v for k, v in estimate.items()})
        yield row


def export_tables(data: dict, target: Path) -> None:
    def save(name, rows):
        base.csv_table(target / (name+".csv"), list(rows))

    save("scores", (dict(seed=s, policy=a, **_numeric(data[s]["score"][a], " ".join(METRICS)))
                    for s in SEEDS for a in ALL))
    save("paired", (dict(seed=s, contrast=name, metric=k, **_numeric(data[s]["contrasts"][name][k], ESTIMATE))
                    for s in SEEDS for name in sorted(data[s]["contrasts"]) for k in METRICS))
    save("gates", (dict(seed=s, **_flags(data[s])) for s in SEEDS))
    save("probes", _decisions(data))
    save("survival", _survival(data))
    save("shadow", _shadows(data))
    save("learning", (dict(seed=s, arm=a, **_numeric(r, CURVE)) for s in SEEDS for a in FIT
                      for r in data[s]["history"][a]))
    save("margins", (dict(seed=s, arm=a, **_numeric(data[s]["diagnostics"]["arms"][a],
                         "agreed agreement_pct signed_margin margin_ties")) for s in SEEDS for a in FIT))
    save("layouts", _layouts(data))
    save("performance", _timings(data))
    save("monitor", _windows(data))
    runs, ranks = _jobs(data)
    save("runs", runs)
    save("profiles", ranks)


def render(record: dict, out: Path) -> None:
    """Write one PDF, every page as PNG, and aggregate tables in a new directory."""
    out = Path(out)
    _require(not out.exists() and not out.is_symlink(), "Choose a fresh gallery directory")
    data = _validate(record)
    style = {"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": SUB,
             "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.axisbelow": True, "pdf.fonttype": 42,
             "xtick.color": SUB, "ytick.color": SUB, "xtick.major.size": 0, "ytick.major.size": 0}
    style.update({f"axes.spines.{side}": False for side in ("top", "bottom", "left", "right")})
    meta = dict(Title="SoftWhere K72 | Live replay and direct exchange", CreationDate=None, ModDate=None)
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp)/"gallery"
        folder.mkdir(mode=0o700)
        export_tables(data, folder)
        with mpl.rc_context(style), PdfPages(folder/"live-replay.pdf", metadata=meta) as book:
            for i, draw in enumerate(PAGES, 1):
                fig = draw(data)
                try:
                    fig.savefig(folder/f"{i:02d}-{draw.__name__}.png", dpi=150)
                    book.savefig(fig)
                finally:
                    plt.close(fig)
        folder.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.study.read_bytes()
    if args.study.suffix == ".gz":
        raw = gzip.decompress(raw)
    render(json.loads(raw), args.output)


if __name__ == "__main__":
    main()
