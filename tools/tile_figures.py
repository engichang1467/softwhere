"""Rebuild PR58 figures and CSVs from the verified public aggregate only.

    python tools/tile_figures.py study.json.gz OUT

The input may be plain JSON. Keep credit_figures.py and live_figures.py alongside
this script. No inputs other than the aggregate are opened by the study code.
"""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

if __package__:
    from . import credit_figures as base
    from .live_figures import RANK, _fmt, _interval, _numeric, _require, _sha
else:
    import credit_figures as base
    from live_figures import RANK, _fmt, _interval, _numeric, _require, _sha

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


plt, table = base.plt, base.table
SEEDS, METRICS = base.SEEDS, base.METRICS
INK, SUB, RULE = base.INK, base.SUB, base.RULE
BLUE, GREEN, RED, GOLD = base.BLUE, base.GREEN, base.RED, base.GOLD
CANDIDATES = ("soft", "teacher")
METHODS = ("grid", "native", "matched", "soft", "soft_shift", "teacher", "teacher_shift")
NAMES = dict(zip(METHODS, ("Fixed grid", "SoftWhere D2", "LookWhere D2", "SoftWhere local",
                           "SoftWhere shifted", "LookWhere local", "LookWhere shifted"), strict=True))
COLORS = {"soft": GREEN, "teacher": BLUE}
IMAGES, CROWDED, TARGETS = 2019, 810, 8489
HITS = {"42": 5136, "43": 5123}
GRID, MATCHED = 3304, 5559


def _seeds(by_seed):
    data = {str(s): row for s, row in by_seed.items()}
    _require(len(by_seed) == 2 and set(data) == set(SEEDS), "Expected both seed orders")
    return data


def _close(a, b):
    return math.isclose(a, b, abs_tol=1e-9, rel_tol=1e-9)


def _rows(t, name, seed):
    return [r for r in t[name] if r["seed"] == seed]


def _digest(obj):
    raw = json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n"
    return hashlib.sha256(raw.encode()).hexdigest()


def _page(t, n, section, title, subtitle, note):
    fig = plt.figure(figsize=(14, 8.4), facecolor="white")
    fig.add_artist(Rectangle((0, .917), 1, .083, fc=INK, ec="none"))
    for i in range(9):
        color = "#fae29e" if i == 4 else "#99e0cf"
        fig.add_artist(Rectangle((.044+.009*(i % 3), .939+.015*(i // 3)), .006, .010, fc=color, ec="none"))
    fig.text(.083, .958, "SOFTWHERE    /    K72    /    LOCAL PLACEMENT", va="center", color="white",
             weight="bold", url="https://github.com/engichang1467/softwhere/pull/58")
    fig.text(.956, .958, f"{section.upper()}     /     {n:02d}", ha="right", va="center", color="#99e0cf",
             weight="bold")
    fig.text(.044, .848, title, fontsize=22, weight="bold")
    fig.text(.044, .799, subtitle, fontsize=12, color=SUB)
    fig.add_artist(Line2D([.044, .956], [.108, .108], color=RULE))
    fig.text(.044, .072, note, fontsize=10, va="center", color=SUB, linespacing=1.45)
    fig.text(.044, .017, "ADE20K TRAIN SPLIT     /     DEVELOPMENT     •     2,019 IMAGES     •     2,010 SCENES",
             weight="bold", color=SUB, fontsize=8.8)
    commit = t["geometry"][0]["commit"]
    fig.text(.956, .017, "PR 58    /    "+commit[:10], ha="right", weight="bold", color=SUB, fontsize=8.8,
             url="https://github.com/engichang1467/softwhere/commit/"+commit)
    return fig


def _bar(fig, x, y, w, h, color):
    fig.add_artist(Rectangle((x, y), w, h, fc=color, ec="none"))


def _pp(value):
    return f"{value:+.3f}"


def capacity(t):
    g = t["geometry"]
    verdict = g[0]["verdict"]
    title, action, color = {
        "shortfall": ("Even the best legal placement falls short of LookWhere D2",
                      "Stop before scoring. Reconsider which sites each cell can reach.", RED),
        "insufficient": ("The geometry misses the prespecified headroom rule",
                         "Stop before scoring. The rule requires both thresholds in each order.", GOLD),
        "pass": ("The layout has enough capacity to test live placement",
                 "The geometry permits a scoring study. Labels were used to find the maximum.", GREEN),
    }[verdict]
    fig = _page(t, 1, "Geometry decision", title,
                "Crowded recall    /    8,489 eligible components across 810 crowded images    /    one label-informed capacity test",
                "Both orders use the same images and scenes. Intervals use 20,000 paired whole-scene bootstrap draws. Decisions use unrounded values.\n"
                "Reach counts every accessible component. The maximum also enforces one choice per cell. Neither quantity is a model prediction.")
    rows = (("reachable", "Within reach", "#75a5be"), ("maximum", "Exact maximum", GREEN),
            ("matched", "LookWhere D2", BLUE), ("native", "SoftWhere D2", GOLD), ("grid", "Fixed grid", SUB))
    fig.text(.044, .709, "Share of eligible components", weight="bold", fontsize=14)
    for j, (key, name, shade) in enumerate(rows):
        y = .635-j*.071
        fig.text(.044, y, name, size=11, va="center", color=INK)
        _bar(fig, .171, y-.012, .29, .024, "#e6eef2")
        _bar(fig, .171, y-.012, .29*g[0][key]/TARGETS, .024, shade)
        fig.text(.475, y, f"{100*g[0][key]/TARGETS:.2f}%", size=11, weight="bold", color=shade, va="center")
    fig.text(.044, .289, "Bars use order 42 on a 0–100% scale. Counts show both orders.", size=10, color=SUB)
    cells = [[name, *(f"{r[k]:,}" for r in g)] for k, name, _ in rows]
    if g[0]["native_source"] == "registered":
        cells[3][0] = "SoftWhere D2 (registered)"
    table(fig, [.573, .293, .383, .419], ["Components", "Order 42", "Order 43"], cells,
          [48, 26, 26], highlights=(1,), size=11.2)
    fig.text(.044, .233, "Maximum minus LookWhere D2", fontsize=12, weight="bold")
    fig.text(.044, .199, "Thresholds in percentage points", size=10, color=SUB)
    vals = [[r["seed"], _pp(r["delta"]), f"[{_pp(r['low'])}, {_pp(r['high'])}]",
             "Pass" if r["passed"] else "Stop"] for r in g]
    table(fig, [.348, .149, .608, .103], ["Order", "Gain ≥ +0.50", "95% interval, lower > 0", "Decision"],
          vals, [15, 22, 43, 20], size=10.6)
    fig.text(.044, .151, "Capacity screen", weight="bold", color=color)
    fig.text(.164, .151, "Pass" if verdict == "pass" else "Stop", color=color, weight="bold")
    fig.text(.044, .758, action, fontsize=11, color=color, weight="bold")
    return fig


def support(t):
    r = t["geometry"][0]
    fig = _page(t, 2, "Spatial support", "Why reach can exceed the number of distinct hits",
                "One selection per cell    /    72 centers    /    nine choices per center    /    648 distinct candidate sites",
                "A cell connects to a component when any of its nine sites hits it. A maximum matching assigns distinct components to distinct cells.\n"
                "The protocol certifies optimality with a matching witness and an equal-size vertex cover. This schematic contains no image or labels.")
    fig.text(.044, .71, "37 × 37 patch lattice", fontsize=14, weight="bold")
    ax = fig.add_axes([.044, .19, .318, .489])
    ax.set_aspect("equal")
    ax.set(xlim=(-.6, 36.6), ylim=(36.6, -.6))
    ax.set_axis_off()
    row, col = np.indices((37, 37))
    center = np.isin(row, (2, 6, 11, 16, 20, 25, 30, 34)) & np.isin(col, np.arange(2, 35, 4))
    legal = np.zeros_like(center)
    for y, x in zip(*np.where(center)):
        legal[y-1:y+2, x-1:x+2] = True
    for mask, color, label, size in ((center, INK, "Center", 19), (legal & ~center, "#49aa96", "Offset", 15),
                                     (~legal, "#c5d2dc", "Outside", 6)):
        ax.scatter(col[mask], row[mask], marker="s", s=size, c=color, lw=0, label=label)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.015), frameon=False, ncol=3,
              handletextpad=.1, columnspacing=.85, fontsize=10)
    fig.text(.42, .71, "What limits coverage?", fontsize=14, weight="bold")
    fig.text(.42, .658, "The three counts partition all 8,489 eligible crowded components.", color=SUB, fontsize=11)
    left, cells = .42, []
    for field, label, color in (("maximum", "Distinct hits at capacity", GREEN),
                                ("competition", "Reachable but competing", GOLD),
                                ("inaccessible", "Outside all cells", BLUE)):
        n = r[field]
        width = .536*n/TARGETS
        _bar(fig, left, .568, width, .048, color)
        left += width
        cells.append([label, f"{n:,}", f"{100*n/TARGETS:.2f}%"])
    ax = table(fig, [.42, .302, .536, .223], ["Components", "Count", "Share"], cells, [56, 21, 23], size=11.3)
    for i, color in enumerate((GREEN, GOLD, BLUE)):
        ax.texts[3*(i+1)].set_color(color)
    fig.text(.42, .231, "Why assignment matters", weight="bold")
    fig.text(.42, .166, "Several components can share their only available cell. Even with labels,\n"
             "one selection cannot cover all of them. Which components lose can vary.", color=SUB, linespacing=1.35)
    return fig


def _geometry(record):
    """Check both orders against the same certified crowded population."""
    rows = []
    geom = record["geometry"]
    data = _seeds(geom["by_seed"])
    for seed in SEEDS:
        r = data[seed]
        counts = _numeric(r, "images scenes crowded_images targets center_hits matched_hits "
                          "reachable maximum inaccessible competition")
        known = dict(images=IMAGES, scenes=2010, crowded_images=CROWDED, targets=TARGETS,
                     center_hits=GRID, matched_hits=MATCHED)
        best, reach = r["maximum"], r["reachable"]
        _require(all(type(v) is int for v in counts.values()) and all(counts[k] == v for k, v in known.items())
                 and GRID <= best <= reach <= TARGETS and r["inaccessible"] == TARGETS-reach
                 and r["competition"] == reach-best, "Invalid certificate counts")
        values = _numeric(r, "ceiling_pct center_pct matched_pct delta low high")
        for k, n in (("ceiling_pct", best), ("center_pct", GRID), ("matched_pct", MATCHED), ("delta", best-MATCHED)):
            _require(_close(values[k], 100*n/TARGETS), "Geometry denominator or comparison changed")
        _require(-100 <= r["low"] <= r["high"] <= 100, "Invalid paired geometry interval")
        passed = 200*(best-MATCHED) >= TARGETS and r["low"] > 0
        _require(r["pass"] is passed, "Incorrect geometry decision")
        native = r.get("native_hits", HITS[seed])
        _require(type(native) is int and native == HITS[seed], "Wrong native control")
        rows.append(dict(seed=seed, commit=record["commit"], draws=record["draws"], bootstrap_seed=42,
                         images=IMAGES, scenes=2010, crowded_images=CROWDED, targets=TARGETS,
                         native=native, native_source="verified" if "native_hits" in r else "registered",
                         grid=GRID, matched=MATCHED, reachable=reach, maximum=best, competition=r["competition"],
                         inaccessible=r["inaccessible"], native_pct=100*native/TARGETS, reach_pct=100*reach/TARGETS,
                         **values, passed=passed))
    a, b = rows
    _require(all(a[k] == b[k] for k in ("reachable", "maximum", "native_source", "low", "high", "passed")),
             "Inconsistent reordering of the same scene pairs")
    _require(geom["pass"] is a["passed"], "Incorrect geometry gate")
    for row in rows:
        row["verdict"] = "pass" if row["passed"] else ("shortfall" if row["high"] < 0 else "insufficient")
    return rows


# Directions match dense_tile_stats.compare, including both unshifted minus shifted pairs.
_ORDER = ("grid", "native", "matched", "soft_shift", "soft", "teacher_shift", "teacher")
PAIRS = tuple(a+"-"+b for i, a in enumerate(_ORDER) for b in _ORDER[:i])
RULES = (
    ("primary", "shift", "crowded_recall", "adj_low", ">", 0.),
    ("miou_grid_gain", "grid", "miou", "delta", "≥", .50),
    ("miou_grid_low", "grid", "miou", "low", ">", 0.),
    ("miou_matched_gain", "matched", "miou", "delta", "≥", .50),
    ("miou_matched_low", "matched", "miou", "low", ">", 0.),
    ("crowded_matched", "matched", "crowded_recall", "low", "≥", -.50),
)


def _scores(p, seed, t):
    scores = p["score"]
    _require(set(scores) == set(METHODS) and set(p["contrasts"]) == set(PAIRS), "Incomplete comparisons")
    cap = _rows(t, "geometry", seed)[0]
    for a in METHODS:
        values = _numeric(scores[a], " ".join(METRICS))
        _require(all(0 <= v <= 100 for v in values.values()), "Invalid percentage")
        hits = {}
        for k, n in (("small", 10615), ("crowded", TARGETS)):
            observed = values[k+"_recall"]*n/100
            _require(_close(observed, round(observed)), "Wrong recall denominator")
            hits[k+"_hits"] = round(observed)
        _require(0 <= hits["small_hits"] - hits["crowded_hits"] <= 10615 - TARGETS,
                 "Crowded components must be a subset of small components")
        expected = {"grid": GRID, "native": HITS[seed], "matched": MATCHED}
        if a in expected:
            _require(hits["crowded_hits"] == expected[a], "Wrong calibration reference")
        else:
            _require(hits["crowded_hits"] <= cap["maximum"], "Exceeded geometric capacity")
        t["scores"].append(dict(seed=seed, arm=a, **values, **hits))
    for name in PAIRS:
        a, b = name.split("-")
        _require(set(p["contrasts"][name]) == set(METRICS), "Missing comparison metric")
        for k in METRICS:
            r = _numeric(p["contrasts"][name][k], "a b delta low high adj_low adj_high")
            x, y = scores[a][k], scores[b][k]
            _require(_close(x, r["a"]) and _close(y, r["b"]) and _close(x-y, r["delta"])
                     and -100 <= r["adj_low"] <= r["low"] <= r["high"] <= r["adj_high"] <= 100,
                     "Changed paired estimate")
            primary = a in CANDIDATES and b == a+"_shift" and k == "crowded_recall"
            t["paired"].append(dict(seed=seed, contrast=name, metric=k, primary=primary, **r))


def _checks(p, seed, t):
    _require(set(p["offsets"]) == set(CANDIDATES), "Missing offset counts")
    results = {}
    for a in CANDIDATES:
        offsets = _numeric(p["offsets"][a], "cells moved shift_same")
        total, moved, same = (offsets[k] for k in ("cells", "moved", "shift_same"))
        # A half turn pairs the 72 cells. Every difference occurs twice and
        # at least one member of a differing pair chose a noncenter site.
        _require(all(type(v) is int for v in offsets.values()) and 0 <= moved <= total == 72*IMAGES
                 and 0 <= same <= total and same % 2 == 0 and total-same <= 2*moved,
                 "Impossible half-turn counts")
        t["offsets"].append(dict(seed=seed, arm=a, **offsets, center=total-moved, shift_changed=total-same,
                                 moved_pct=100*moved/total, shift_same_pct=100*same/total))
        flags = {}
        for key, ref, metric, field, op, threshold in RULES:
            pair = a+"-"+(a+"_shift" if ref == "shift" else ref)
            value = p["contrasts"][pair][metric][field]
            flags[key] = value > threshold if op == ">" else value >= threshold
            t["gates"].append(dict(seed=seed, arm=a, check=key, contrast=pair, metric=metric, statistic=field,
                                   value=value, comparison=op, threshold=threshold, passed=flags[key]))
        secondary = all(v for k, v in flags.items() if k != "primary")
        results[a] = dict(**flags, secondary=secondary, **{"pass": secondary and flags["primary"]})
    return results


def _estimate(t, seed, a, b, metric):
    return next(r for r in _rows(t, "paired", seed) if r["contrast"] == a+"-"+b and r["metric"] == metric)


def decision(t):
    rows = [r for r in t["paired"] if r["primary"]]
    qualified = sum(r["pass"] for r in t["decision"])
    title = ("Neither policy qualifies for a timing study", "One policy qualifies for a timing study",
             "Both policies qualify for a timing study")[qualified]
    fig = _page(t, 3, "Location test", title,
                "Crowded recall in percentage points    /    local minus shifted    /    paired 98.75% intervals for the four primary tests",
                "Location sensitivity requires a positive adjusted lower bound in both seeds. Quality adds both mIoU comparisons and the crowded floor.\n"
                "A single policy must meet all conditions in both seeds to merit timing. The calibration data informed prior work. Defaults stay unchanged.")
    ax = fig.add_axes([.217, .48, .395, .244])
    ax.set_ylim(-.5, 3.5)
    ax.axvline(0, color=SUB, ls="--", lw=1)
    ax.grid(axis="x", color=RULE, lw=.7)
    ax.set_yticks(range(4), labels=[])
    ax.tick_params(labelsize=9.5)
    ax.locator_params(axis="x", nbins=6)
    ax.margins(x=.1)
    for i, (a, s) in enumerate((a, s) for a in CANDIDATES for s in SEEDS):
        r = next(r for r in rows if r["contrast"] == f"{a}-{a}_shift" and r["seed"] == s)
        y, color = 3-i, COLORS[a]
        ax.hlines(y, r["adj_low"], r["adj_high"], color=color, lw=3)
        ax.scatter(r["delta"], y, s=89, c=color, ec="white", zorder=3)
        fig.text(.044, .48+.061*(y+.5), NAMES[a]+"   /   "+s, color=color, weight="bold", fontsize=11, va="center")
        ax.text(1.07, y, _interval(r, True), transform=ax.get_yaxis_transform(), va="center", fontsize=11)
        ok = r["adj_low"] > 0
        ax.text(1.66, y, "Pass" if ok else "Miss", color=GREEN if ok else RED, weight="bold",
                transform=ax.get_yaxis_transform(), va="center")
    cells = []
    for r in t["decision"]:
        cells.append([NAMES[r["arm"]], *("Yes" if r[k] else "No" for k in ("primary", "secondary", "pass"))])
    table(fig, [.044, .19, .912, .17], ["Both seeds", "Location sensitive", "Quality screen", "Proceed to timing"],
          cells, [28, 24, 23, 25], size=11.6)
    fig.text(.044, .143, "The LookWhere placements are seed invariant. Agreement checks the implementation. The two frozen readouts differ.",
             fontsize=10.5, color=SUB)
    return fig


def quality(t):
    fig = _page(t, 4, "Calibration", "Quality across seven placement policies",
                "Hard mask and component metrics in percent    /    crowded hits count distinct components out of 8,489",
                "The grid uses fixed centers. D2 denotes sequential suppression. Local policies pick one site per cell. Shifted policies reassign the offsets.\n"
                "Small and crowded recall pool 3–25 cell components on images with at least three and six eligible components, respectively.")
    for i, s in enumerate(SEEDS):
        x = .044 + .468*i
        fig.text(x, .704, f"Seed {s}", weight="bold", size=14)
        cells = [[NAMES[r["arm"]], *(_fmt(r[k]) for k in METRICS), f"{r['crowded_hits']:,}"]
                 for r in _rows(t, "scores", s)]
        table(fig, [x, .238, .444, .42], ["Policy", "mIoU", "Pixel", "Small", "Crowded", "Hits"],
              cells, [30, 13, 13, 13, 17, 14], highlights=(3, 5), size=10.1)
    fig.text(.044, .16, "Shading identifies the two local policies. Every placement uses 72 patch tokens, five prefixes and a frozen affine readout.",
             size=10.6, color=SUB)
    return fig


def comparisons(t):
    fig = _page(t, 5, "Control comparisons", "How local placement compares with grid and D2 selection",
                "Local policy minus reference in percentage points    /    nominal 95% paired whole-scene intervals    /    negatives favor the reference",
                "Within each seed, mIoU must gain at least 0.50 pp with a positive lower bound against both grid and LookWhere D2.\n"
                "Crowded recall versus LookWhere D2 needs a lower bound of at least −0.50 pp. SoftWhere D2 is descriptive. Gates use unrounded values.")
    rows = []
    for a in CANDIDATES:
        for s in SEEDS:
            for b in ("grid", "matched", "native"):
                m, c = [_estimate(t, s, a, b, k) for k in ("miou", "crowded_recall")]
                ok = m["delta"] >= .50 and m["low"] > 0 and (b != "matched" or c["low"] >= -.50)
                rows.append([NAMES[a]+"   /   "+s, NAMES[b], _interval(m), _interval(c),
                             "—" if b == "native" else ("Pass" if ok else "Miss")])
    ax = table(fig, [.044, .147, .912, .599], ["Local policy", "Reference", "Hard mIoU", "Crowded recall", "Screen"],
               rows, [20, 17, 27, 27, 9], size=10.3)
    for tx in ax.texts:
        if tx.get_text() in ("Pass", "Miss"):
            tx.set_color(GREEN if tx.get_text() == "Pass" else RED)
            tx.set_weight("bold")
    return fig


def offsets(t):
    fig = _page(t, 6, "Offset control", "A four-row shift exchanges offsets between image halves",
                "8 rows × 9 columns    /    145,368 decisions per policy and seed    /    all 2,019 images",
                "The shift preserves each image’s exact offset histogram. Equal sites include center choices and repeated noncenter offsets.\n"
                "The shift exchanges upper and lower context as well as location. It cannot isolate absolute position preferences.")
    fig.text(.044, .709, "Source row for each destination", weight="bold", fontsize=13)
    for i, (name, start) in enumerate((("Local", 0), ("Shifted", 4))):
        x = .044+i*.164
        fig.text(x+.063, .657, name, ha="center", color=SUB)
        for j in range(8):
            src = (j+start) % 8
            y = .597-j*.048
            color = GREEN if src < 4 else BLUE
            for h in range(9):
                _bar(fig, x+.014*h, y, .011, .038, color)
            fig.text(x+.129, y+.019, str(src+1), fontsize=10.5, va="center", weight="bold", color=color)
    fig.text(.044, .169, "Each row carries nine offsets. Columns stay fixed.", fontsize=10, color=SUB)
    for j, (k, label) in enumerate((("moved", "Away from the original center"), ("shift_same", "Identical site after the shift"))):
        y = .707-.306*j
        fig.text(.406, y, label, fontsize=13, weight="bold")
        for i, r in enumerate(t["offsets"]):
            color = COLORS[r["arm"]]
            yy = y-.057-.05*i
            fig.text(.406, yy, NAMES[r["arm"]]+"   /   "+r["seed"], va="center", fontsize=10, color=INK)
            _bar(fig, .554, yy-.011, .225, .022, "#e6eef2")
            _bar(fig, .554, yy-.011, .225*r[k]/r["cells"], .022, color)
            fig.text(.859, yy, f"{r[k]:,}", fontsize=10.6, ha="right", va="center")
            fig.text(.956, yy, f"{r[k+'_pct']:.2f}%", fontsize=10.6, ha="right", va="center",
                     color=color, weight="bold")
    return fig


def _performance(t):
    return [r for r in t["performance"] if r["role"] == "score"]


def throughput(t):
    fig = _page(t, 7, "Scoring cost", "Throughput of the audited four-chip scoring jobs",
                "2,019 requests per job    /    one image per forward pass    /    disjoint shards running concurrently    /    smoke excluded",
                "Score time includes prediction, per-image checks and shard writes. Job time also includes aggregation, startup and profiling.\n"
                "These rates cannot establish a deployment speedup. That needs a serialized comparison in all four rotations with equally optimized controls.")
    peak = max(r["images_s"] for r in _performance(t))
    for j, s in enumerate(SEEDS):
        x = .044+j*.467
        fig.text(x, .703, "Seed "+s+"    /    execution order", weight="bold", fontsize=13)
        perf = [r for r in _performance(t) if r["seed"] == s]
        cells = [[NAMES[r["arm"]], _fmt(r["eval_s"]), str(r["trial_s"]), _fmt(r["images_s"]), ""] for r in perf]
        ax = table(fig, [x, .203, .445, .445], ["Policy", "Score s", "Job s", "Images/s", ""], cells,
                   [31, 16, 13, 17, 23], size=10.1)
        for i, r in enumerate(perf):
            ax.add_patch(Rectangle((.78, (6.34-i)/8), .204*r["images_s"]/peak, .04,
                                   ec="none", fc=COLORS.get(r["arm"], "#7493a8")))
    fig.text(.044, .144, f"Bars share a zero baseline and span 0–{peak:.2f} images per second across four chips. Job seconds use the launcher clock.",
             color=SUB, fontsize=10.7)
    return fig


def device(t):
    fig = _page(t, 8, "Device profiles", "Five active requests per chip after scoring",
                "Separate XProf capture    /    one primer and three warmups    /    four ranks per policy    /    infeed and outfeed included",
                "The table uses rank medians, except for the final column showing the highest allocator peak. HBM bandwidth and allocation measure different things.\n"
                "The 56 scoring traces describe short instrumented windows. Eight additional smoke traces appear only in the CSVs.")
    keys = ("duty_cycle_pct", "compute_efficiency_pct", "hbm_bandwidth_pct", "roofline_efficiency_pct",
            "peak_hbm_gib", "max_peak_hbm_gib")
    rows = [[r["seed"]+"   /   "+NAMES[r["arm"]], *(_fmt(r[k], 3 if k.endswith("gib") else 2) for k in keys)]
            for r in _performance(t)]
    table(fig, [.044, .144, .912, .61],
          ["Policy", "Duty %", "Compute %", "HBM BW %", "Roofline %", "Peak GiB", "Max peak GiB"],
          rows, [24, 10, 13, 13, 13, 13, 14],
          highlights=tuple(i for i, r in enumerate(_performance(t)) if r["arm"] in CANDIDATES), size=10.3)
    return fig


def _joint(t, checks, gate):
    summary = {}
    for a in CANDIDATES:
        flags = {key: all(checks[s][a][key] for s in SEEDS) for key in ("primary", "secondary", "pass")}
        summary[a] = flags
        t["decision"].append(dict(arm=a, **flags))
    _require(_seeds(gate["by_seed"]) == checks and gate["by_policy"] == summary
             and gate["pass"] is any(r["pass"] for r in summary.values()), "Wrong joint decision")
    # Only placement metrics are seed-invariant. The readouts can disagree.
    for a in ("grid", "matched", "teacher", "teacher_shift"):
        rows = [r for r in t["scores"] if r["arm"] == a]
        _require(len({(r["small_hits"], r["crowded_hits"]) for r in rows}) == 1, "Seed-invariant coverage changed")
    _require(len({(r["moved"], r["shift_same"]) for r in t["offsets"] if r["arm"] == "teacher"}) == 1,
             "Seed-invariant placement changed")


def tables(record):
    """Make only explicitly public fields available to the renderer and CSV writer."""
    _require(isinstance(record["commit"], str) and re.fullmatch(r"[a-f0-9]{40}", record["commit"])
             and record["draws"] == 20_000 and record["bootstrap_seed"] == 42,
             "Wrong revision or paired bootstrap")
    t = {"geometry": _geometry(record)}
    if "predecessor_sha256" in record:
        for row in t["geometry"]:
            row["predecessor_sha256"] = _sha(record["predecessor_sha256"])
    if "study" not in record and "gate" not in record:
        return t
    _require(record["geometry"]["pass"] and "study" in record and "gate" in record,
             "Full scoring requires a passing geometry screen, study and gate")
    data = _seeds(record["study"])
    t.update({name: [] for name in ("scores", "paired", "gates", "decision", "offsets",
                                    "runs", "performance", "profiles")})
    checks = {}
    for s in SEEDS:
        p = data[s]
        order = METHODS if s == "42" else METHODS[::-1]
        _require(tuple(p["order"]) == order and set(p["jobs"]) == {"smoke", *METHODS},
                 "Incorrect job coverage or order")
        _scores(p, s, t)
        checks[s] = _checks(p, s, t)
        for a in ("smoke", *order):
            _job(t, p, s, a, record["commit"])
    _joint(t, checks, record["gate"])
    _cohort(t, record)
    return t


GEOMETRY_PAGES = (capacity, support)
PAGES = (*GEOMETRY_PAGES, decision, quality, comparisons, offsets, throughput, device)


def render(record: dict, out: Path) -> None:
    """Validate the release before staging a new directory. Leave existing outputs untouched."""
    out = Path(out)
    _require(not out.exists() and not out.is_symlink(), "Choose a fresh output directory")
    t = tables(record)
    style = {"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": SUB,
             "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.axisbelow": True, "pdf.fonttype": 42,
             "xtick.color": SUB, "ytick.color": SUB, "xtick.major.size": 0, "ytick.major.size": 0}
    style.update({f"axes.spines.{side}": False for side in ("top", "right", "bottom", "left")})
    meta = dict(Title="SoftWhere K72 | Local placement", CreationDate=None, ModDate=None)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        gallery = Path(tmp)/"gallery"
        gallery.mkdir(mode=0o700)
        for name, rows in t.items():
            base.csv_table(gallery/f"{name}.csv", rows)
        with base.mpl.rc_context(style), PdfPages(gallery/"tile-placement.pdf", metadata=meta) as book:
            pages = PAGES if "scores" in t else GEOMETRY_PAGES
            for i, draw in enumerate(pages, 1):
                fig = draw(t)
                try:
                    fig.savefig(gallery/f"{i:02d}-{draw.__name__}.png", dpi=150)
                    book.savefig(fig)
                finally:
                    plt.close(fig)
        gallery.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    opener = gzip.open if args.study.suffix == ".gz" else open
    with opener(args.study, "rt", encoding="utf-8") as f:
        render(json.load(f), args.output)


def _profiles(t, identity, capture):
    """Derive scoring and smoke profiles separately, even when both execute soft."""
    ranks = capture["ranks"]
    _require([r["rank"] for r in ranks] == [0, 1, 2, 3], "Incomplete rank coverage")
    traces, files = [], {}
    for i, r in enumerate(ranks):
        fields = _numeric(r, RANK, nullable=True)
        _require(r["active"] == 5 and r["include_infeed_outfeed"] is True
                 and r["bound_by"] in (None, "HBM", "Compute", "VMEM", "VMEM Read", "VMEM Write",
                                       "CMEM", "CMEM Read", "CMEM Write")
                 and all(type(r[k]) is int and r[k] > 0 for k in ("events", "min_step_events", "tpu_events"))
                 and all(v >= 0 if v is not None else k in ("mxu_utilization_pct", "largest_snapshot_allocation_bytes")
                         for k, v in fields.items())
                 and 0 < r["peak_hbm_gib"] <= r["hbm_capacity_gib"] and r["duty_cycle_pct"] <= 100,
                 "Wrong XProf evidence")
        label = f"{identity['arm']}_r{i}"
        hashes = dict(xplane_sha256=_sha(r["xplane_sha256"]), trace_sha256=_sha(r["trace_sha256"]))
        traces.append(dict(rank=i, method=label, active=5, **hashes))
        files[f"{label}/plugins/profile/capture/rank-{i}.xplane.pb"] = hashes["xplane_sha256"]
        t["profiles"].append(dict(**identity, **fields, bound_by=r["bound_by"],
                                  include_infeed_outfeed=True, **hashes))
    medians = {k: float(np.median([r[k] for r in ranks])) for k in
               ("duty_cycle_pct", "compute_efficiency_pct", "hbm_bandwidth_pct", "roofline_efficiency_pct",
                "peak_hbm_gib")}
    peak = max(r["peak_hbm_gib"] for r in ranks)
    _require(peak == capture["max_peak_hbm_gib"] and all(
        _close(medians[k], capture["median_"+k]) for k in ("duty_cycle_pct", "roofline_efficiency_pct")),
        "Stale XProf summary")
    return dict(**medians, max_peak_hbm_gib=peak), _digest(traces), files


def _links(done, audit, identity, hashes, planes):
    run = done["run_id"]
    host = done["url"].rsplit("/runs/", 1)[0]
    _require(host in ("https://wandb.ai/cataluna84/softwhere", "https://forge.coreweave.com/wandb/cataluna84/softwhere")
             and re.fullmatch("[a-z0-9]{8}", run) and done["url"] == f"{host}/runs/{run}"
             and all(done[k] == audit[k] for k in ("run_id", "url", "metrics_sha256", "history_sha256",
                                                    "profiles_sha256"))
             and audit["complete_sha256"] == _digest(done), "Changed W&B run or completion")
    row = dict(run=done["url"], complete_sha256=audit["complete_sha256"])
    evidence, xprof = done["artifacts"]
    _require(evidence == f"credit-{identity['seed']}-{identity['arm']}-{run}"
             and xprof == f"xprof-{run}", "Wrong artifact names")
    for key, kind, name, files in (("evidence", "pr58-evidence", evidence, hashes),
                                   ("xprof", "xprof-profile", xprof, planes)):
        artifact = audit["artifacts"][kind]
        version = artifact["name"].split(":")[-1]
        _require(re.fullmatch(r"v(?:0|[1-9][0-9]*)", version) and artifact["name"] == f"{name}:{version}"
                 and artifact["url"] == f"{host}/artifacts/{kind}/{name}/{version}"
                 and artifact["sha256"] == files, "Unexpected artifact link or file hashes")
        row[key] = artifact["url"]
    return row


def _job(t, p, s, a, commit):
    job = p["jobs"][a]
    done, audit, capture = job["done"], job["wandb"], job["xprof"]
    cfg, metrics = done["config"], done["metrics"]
    smoke = a == "smoke"
    role, method = ("smoke", "soft") if smoke else ("score", a)
    identity = dict(seed=s, arm=a, role=role, profile_method=method)
    scope = dict(study="pr58", world_size=4, grid=37, patch_budget=72, distance=2, inference_batch=1,
                 resolution=518, selector_resolution=154, updates=0, backend="tpu", input_dtype="float32",
                 extractor_amp="bfloat16", projection="dense", mask="eager_bounded", offset_radius=1,
                 rotation_cells=36, profile_method=method, steps=7 if smoke else 1)
    _require(all(type(cfg.get(k)) is type(v) and cfg[k] == v for k, v in scope.items())
             and cfg["commit"] == audit["commit"] == commit
             and all((r["seed"], r["arm"], r["role"]) == (int(s), a, role) for r in (cfg, audit, capture)),
             "Unexpected job, profile or revision")
    pins = {k: _sha(cfg[k]) for k in ("initial_sha256", "inputs_sha256", "readout_sha256", "probe_sha256",
                                     "calibration_order", "registration_sha256", "lock_sha256",
                                     "capacity_sha256", "reference_sha256")}
    n = 8*len(METHODS) if smoke else IMAGES
    rate, elapsed = metrics["eval/images_s"], metrics["eval/wall_s"]
    _require(all(type(metrics[k]) is int and metrics[k] == n for k in ("eval/images", "audit/requests"))
             and metrics["audit/exact"] == 1 and elapsed > 0 and _close(rate*elapsed, n)
             and type(job["trial_s"]) is int and job["trial_s"] > 0, "Wrong scoring exposure or duration")
    if not smoke:
        _require(all(_close(metrics[f"eval/{k}_pct"], p["score"][a][k]) for k in METRICS),
                 "Changed job quality")
        row = dict(index=0, policy=METHODS.index(a), images=IMAGES, seconds=elapsed,
                   miou_pct=metrics["eval/miou_pct"], pixel_accuracy_pct=metrics["eval/pixel_accuracy_pct"])
        _require(_digest(dict(score=[row])) == done["history_sha256"], "Stale scoring history")
    stats, profile_sha, planes = _profiles(t, identity, capture)
    hashes = {"config.json": _digest(cfg), "metrics.json": _digest(dict(config=cfg, metrics=metrics)),
              "profiles.json": profile_sha, "history.json": _sha(done["history_sha256"])}
    _require(hashes["metrics.json"] == done["metrics_sha256"] and profile_sha == done["profiles_sha256"],
             "Incomplete or mismatched scoring evidence")
    links = _links(done, audit, identity, hashes, planes)
    t["runs"].append(dict(**identity, commit=commit, **links, **pins,
                          evaluation_sha256=_sha(done["evaluation_sha256"]), packages_sha256=_sha(job["packages_sha256"]),
                          **{k.removesuffix(".json")+"_sha256": v for k, v in hashes.items()}))
    t["performance"].append(dict(**identity, trial_s=job["trial_s"], requests=n, eval_s=elapsed,
                                 images_s=rate, **stats))


def _cohort(t, record):
    _require(len({r["run"].split("/")[-1] for r in t["runs"]}) == 16 and all(
        len({r[k] for r in t["profiles"]}) == 64 for k in ("xplane_sha256", "trace_sha256")),
        "Repeated run or rank evidence")
    for field in ("lock_sha256", "registration_sha256", "packages_sha256", "capacity_sha256"):
        _require(len({r[field] for r in t["runs"]}) == 1, "Software or registration changed")
    if "predecessor_sha256" in record:
        # Never bind evidence to a different capacity screen with the same binary verdict.
        screen = {k: record[k] for k in ("commit", "draws", "bootstrap_seed", "predecessor_sha256", "geometry")}
        _require(t["runs"][0]["capacity_sha256"] == _digest(screen), "Substituted geometry screen")
    for s in SEEDS:
        scored = _rows(t, "runs", s)
        for k in ("initial_sha256", "inputs_sha256", "readout_sha256", "probe_sha256",
                  "calibration_order", "reference_sha256", "capacity_sha256"):
            _require(len({r[k] for r in scored}) == 1, "Changed inputs within seed")


if __name__ == "__main__":
    main()
