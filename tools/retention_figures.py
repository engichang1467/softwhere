"""Render PR57 from a verified aggregate only, without any training assets.

    python tools/retention_figures.py study.json.gz OUT

Keep credit_figures.py, live_figures.py and weight_figures.py beside this file.
The gallery is built in a fresh directory after checking all public inputs.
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
    from .live_figures import CURVE, ESTIMATE, RANK, _fmt, _interval, _numeric, _require, _sha
    from .weight_figures import _close, _cost, _rows
else:
    import credit_figures as base
    from live_figures import CURVE, ESTIMATE, RANK, _fmt, _interval, _numeric, _require, _sha
    from weight_figures import _close, _cost, _rows

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


plt, table = base.plt, base.table
SEEDS, METRICS = base.SEEDS, base.METRICS
INK, SUB, RULE = base.INK, base.SUB, base.RULE
GREEN, BLUE, GOLD, RED = base.GREEN, base.BLUE, base.GOLD, base.RED
FIT = ("control", "metric", "protect", "combined", "shuffled")
REFS = ("frozen", "lookwhere", "grid")
ALL = (*REFS, *FIT)
JOBS = ("smoke", "targets", *FIT)
NAMES = dict(zip(ALL, ("Initial head", "LookWhere D2", "Grid", "CE only", "Soft mIoU", "Protection",
                       "Combined", "Shuffled"), strict=True))
NAMES["targets"] = "Preparation"
COLORS = dict(zip(ALL, (INK, RED, "#93721b", SUB, BLUE, GOLD, GREEN, "#80559b"), strict=True))
BATCH, STEPS = 32, 568
TRAIN = CURVE + " soft_loss protected anchor_cost task_total"


def _history(p, s, t):
    """Keep global update means distinct from component- and pixel-weighted summaries."""
    h = p["history"]
    _require(set(h) == set(FIT) and all(len(h[a]) == STEPS for a in FIT), "Incomplete training curves")
    for a in FIT:
        metric, protect = a in ("metric", "combined", "shuffled"), a in ("protect", "combined", "shuffled")
        for i, r in enumerate(h[a]):
            row = _numeric(r, TRAIN)
            n = row["protected"]
            _require(type(n) is type(row["index"]) is type(row["active"]) is int and n <= BATCH*72
                     and all(x >= 0 for x in row.values()) and row["index"] == i and row["seconds"] > 0
                     and type(row["step_matches"]) is int and row["step_matches"] <= BATCH
                     and row["pixels"] == h["control"][i]["pixels"] > 0
                     and row["active"] == (n if protect else 0), "Wrong exposure or component denominator")
            _require(n == h["combined"][i]["protected"], "Unmatched protected cohort")
            soft, cost = row["soft_loss"], row["anchor_cost"]
            _require(soft <= 1 and (metric or soft == 0) and ((protect and n) or cost == 0)
                     and row["pair_loss"] == cost and math.isclose(row["task_total"], row["task_ce"] + soft + .1*cost,
                                                                  rel_tol=1e-6, abs_tol=1e-8),
                     "Inconsistent objective")
            t["learning"].append(dict(seed=s, arm=a, **row))

        def col(key):
            return np.asarray([r[key] for r in h[a]], dtype=np.float64)

        active, ce, cost = col("active"), col("task_ce"), col("anchor_cost")
        job = p["jobs"][a]
        metrics, monitor = job["done"]["metrics"], job["monitor"]["train"]
        _require(all(_close(metrics[f"eval/{k}_pct"], p["score"][a][k]) for k in METRICS)
                 and metrics["train/active"] == active.sum(), "Inconsistent reported outcome")
        _require(_close(col("seconds").sum(), monitor["full"]["step_s"])
                 and _close(col("seconds")[8:].sum(), monitor["warm"]["step_s"])
                 and _close(col("wait").sum(), metrics["train/ray_wait_s"]), "Changed timing series")
        t["training"].append(dict(
            seed=s, arm=a, updates=STEPS, active_components=int(active.sum()),
            active_steps=int(np.count_nonzero(active)), pixel_ce=float(np.average(ce, weights=col("pixels"))),
            mean_ce=float(ce.mean()), mean_soft_loss=float(col("soft_loss").mean()),
            mean_anchor_cost=float(cost.mean()), mean_weighted_anchor=float(.1*cost.mean()),
            cost_per_component=float(np.average(cost, weights=active)) if active.sum() else None,
            mean_task_total=float(col("task_total").mean()), mean_gradient_norm=float(col("grad_norm").mean())))


def _digest(payload):
    # Same canonical JSON bytes as dense_audit.write_json, including the final newline.
    raw = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    return hashlib.sha256(raw.encode()).hexdigest()


def _run(job, s, arm, commit, t):
    """Bind public links to the same job, exact version, evidence files and rank digests."""
    done, audit, capture = job["done"], job["wandb"], job["xprof"]
    cfg, run = done["config"], done["run_id"]
    role = arm if arm in ("smoke", "targets") else "train"
    scope = dict(study="pr57", steps=10 if role == "smoke" else STEPS, batch=BATCH, cadence=int(arm in FIT[1:]),
                 world_size=4, backend="tpu", loader="ray-cached", patch_budget=72, maps=4, distance=2,
                 grid=37, resolution=518, inference_batch=1, iou_coefficient=1., retention_coefficient=.1,
                 retention_temperature=.25, retention_band=6, retention_threshold=6)
    _require(all(type(cfg.get(k)) is type(v) and cfg[k] == v for k, v in scope.items())
             and cfg["commit"] == audit["commit"] == commit
             and all((v["seed"], v["arm"], v["role"]) == (int(s), arm, role) for v in (cfg, audit, capture)),
             "Wrong study, revision or job")
    _require(all(done[k] == audit[k] for k in ("run_id", "url", "metrics_sha256", "history_sha256",
                                                "profiles_sha256")), "Stale run readback")
    host = done["url"].rsplit("/runs/", 1)[0]
    _require(host in ("https://wandb.ai/cataluna84/softwhere", "https://forge.coreweave.com/wandb/cataluna84/softwhere")
             and re.fullmatch("[a-z0-9]{8}", run) and done["url"] == f"{host}/runs/{run}", "Unexpected run URL")
    row = dict(seed=s, arm=arm, measured=commit, run=done["url"], complete_sha256=_sha(audit["complete_sha256"]),
               packages_sha256=_sha(job["packages_sha256"]))
    for key, kind, name in (("evidence", "pr57-evidence", f"credit-{s}-{arm}-{run}"),
                            ("xprof", "xprof-profile", f"xprof-{run}")):
        artifact = audit["artifacts"][kind]
        version = artifact["name"].split(":")[-1]
        _require(re.fullmatch(r"v(?:0|[1-9][0-9]*)", version) and artifact["name"] == f"{name}:{version}"
                 and artifact["url"] == f"{host}/artifacts/{kind}/{name}/{version}", "Unexpected artifact link")
        row[key] = artifact["url"]
    _require(type(job["trial_s"]) is int and job["trial_s"] > 0, "Invalid job duration")
    row.update(trial_s=job["trial_s"], config_sha256=_digest(cfg))
    for k in ("initial_sha256", "readout_sha256", "train_order", "calibration_order", "inputs_sha256",
              "registration_sha256", "lock_sha256"):
        row[k] = _sha(cfg[k])
    for k in ("labels", "selector", "final", "evaluation", "metrics", "history", "profiles"):
        field = k+"_sha256"
        row[field] = "" if arm == "targets" and k in ("selector", "final", "evaluation") else _sha(done[field])
    t["runs"].append(row)
    ranks = capture["ranks"]
    _require([r["rank"] for r in ranks] == [0, 1, 2, 3], "Expected all four ranks")
    planes = {f"{arm}_r{i}/plugins/profile/capture/rank-{i}.xplane.pb": r["xplane_sha256"]
              for i, r in enumerate(ranks)}
    _require(planes == audit["artifacts"]["xprof-profile"]["sha256"], "Stale rank artifact")
    hashes = audit["artifacts"]["pr57-evidence"]["sha256"]
    receipts = [dict(rank=i, method=f"{arm}_r{i}", active=5, trace_sha256=r["trace_sha256"],
                     xplane_sha256=r["xplane_sha256"]) for i, r in enumerate(ranks)]
    _require(row["complete_sha256"] == _digest(done) and row["profiles_sha256"] == _digest(receipts)
             and row["metrics_sha256"] == _digest(dict(config=cfg, metrics=done["metrics"]))
             and hashes == {k+".json": row[k+"_sha256"] for k in ("config", "metrics", "history", "profiles")},
             "Stale evidence artifact")
    for r in ranks:
        _require(all(type(r[k]) is int and r[k] > 0 for k in ("events", "min_step_events", "tpu_events"))
                 and 0 < r["peak_hbm_gib"] <= r["hbm_capacity_gib"]
                 and r["active"] == 5 and r["include_infeed_outfeed"] is True
                 and r["bound_by"] in (None, "HBM", "Compute", "VMEM", "VMEM Read", "VMEM Write",
                                       "CMEM", "CMEM Read", "CMEM Write"), "Wrong XProf capture")
        t["profiles"].append(dict(seed=s, arm=arm, **_numeric(r, RANK, nullable=True), bound_by=r["bound_by"],
                                  include_infeed_outfeed=True, xplane_sha256=_sha(r["xplane_sha256"]),
                                  trace_sha256=_sha(r["trace_sha256"])))
    if role != "smoke":
        start = len(t["monitor"])
        _cost(job, s, arm, role, t)
        for w in t["monitor"][start:]:
            slots = [w["slot"+str(i)] for i in range(4)]
            _require(0 <= w["steps_with_samples"] <= min(w["steps"], w["samples"])
                     and (w["steps_with_samples"] > 0) == (w["samples"] > 0), "Invalid poll coverage")
            if not w["samples"]:
                _require(all(x is None for x in (*slots, w["median"], w["spread_pp"], w["pooled_median"])),
                         "Counter without polls")
            else:
                _require(all(x is not None and 0 <= x <= 100 for x in slots)
                         and all(w[k] is not None for k in ("median", "spread_pp", "pooled_median"))
                         and _close(w["median"], np.median(slots))
                         and _close(w["spread_pp"], max(slots)-min(slots)), "Changed slot statistics")


def _page(t, n, label, title, sub, note):
    fig = plt.figure(figsize=(14, 8.4), facecolor="white")
    commit = t["runs"][0]["measured"]
    fig.add_artist(Rectangle((0, .923), 1, .077, color=INK, linewidth=0))
    for i, c in enumerate(("#8ee8ce", "#82beee", "#fff3b5")):
        fig.add_artist(Rectangle((.044+i*.007, .946), .005, .027, color=c, linewidth=0))
    fig.text(.077, .96, "SOFTWHERE    /    K72    /    COMPONENT RETENTION", weight="bold", color="white",
             va="center", url="https://github.com/engichang1467/softwhere/pull/57")
    fig.text(.956, .96, f"{label.upper()}     /     {n:02d}", color="#abe6d9", weight="bold", ha="right", va="center")
    fig.text(.044, .85, title, fontsize=22.5, weight="bold")
    fig.text(.044, .802, sub, fontsize=12, color=SUB)
    fig.add_artist(Line2D([.044, .956], [.111, .111], color=RULE))
    fig.text(.044, .073, note, color=SUB, fontsize=10, va="center", linespacing=1.4)
    fig.text(.044, .017, "ADE20K TRAIN SPLIT     /     DEVELOPMENT     •     4 × TPU v6e     •     GREEDY K72",
             color=SUB, weight="bold", fontsize=8.6)
    fig.text(.956, .017, f"PR 57    /    {commit[:10]}", color=SUB, ha="right", weight="bold", fontsize=8.6,
             url="https://github.com/engichang1467/softwhere/commit/"+commit)
    return fig


CROWDED = 8489  # Eligible components on 810 calibration images, fixed by the K72 panel.
ENDPOINTS = (*METRICS, "retention")
FROZEN, SHUFFLED, PROTECT = "combined-frozen", "combined-shuffled", "combined-protect"
PAIR_NAMES = tuple(SHUFFLED if (a, b) == ("shuffled", "combined") else a+"-"+b
                   for i, a in enumerate(FIT) for b in (*FIT[:i], *REFS))
PRIMARY = ((FROZEN, "miou"), (SHUFFLED, "retention"))
RULES = (
    ("miou_gain", "mIoU gain vs initial", FROZEN, "miou", "delta", "≥", .50),
    ("miou_adj_low", "mIoU vs initial, adjusted lower", FROZEN, "miou", "adj_low", ">", 0),
    ("retention_adj_low", "Retention vs shuffled, adjusted lower", SHUFFLED, "retention", "adj_low", ">", 0),
    ("miou_vs_protect", "mIoU gain vs protection", PROTECT, "miou", "delta", ">", 0),
    ("crowded_vs_frozen", "Crowded recall vs initial, 95% lower", FROZEN, "crowded_recall", "low", "≥", -.50),
)


def _quality(p, s, t):
    transitions, pairs = p["transitions"], p["contrasts"]
    _require(set(transitions) == set(p["score"]) == set(ALL) and set(pairs) == set(PAIR_NAMES),
             "Incomplete endpoint coverage")
    initial = transitions["frozen"]["initially_covered"]
    _require(type(initial) is int and 0 < initial <= CROWDED, "Invalid frozen denominator")
    values = {}
    for a in ALL:
        r = transitions[a]
        counts = _numeric(r, "initially_covered retained lost newly_acquired covered")
        _require(all(type(v) is int and 0 <= v <= CROWDED for v in counts.values())
                 and r["initially_covered"] == r["retained"] + r["lost"] == initial
                 and r["covered"] == r["retained"] + r["newly_acquired"]
                 and initial + r["newly_acquired"] <= CROWDED
                 and (a != "frozen" or r["retained"] == initial == r["covered"]), "Invalid component transitions")
        score = _numeric(p["score"][a], " ".join(METRICS))
        score.update(_numeric(r, "retention"))
        _require(all(0 <= v <= 100 for v in score.values())
                 and _close(score["retention"], 100*r["retained"]/initial)
                 and _close(score["crowded_recall"], 100*r["covered"]/CROWDED), "Wrong pooled rate")
        values[a] = score
        t["scores"].append(dict(seed=s, method=a, **score))
        t["transitions"].append(dict(seed=s, method=a, eligible=CROWDED, **counts,
                                     net=r["newly_acquired"]-r["lost"], retention=r["retention"],
                                     crowded_recall=score["crowded_recall"]))
    for name in PAIR_NAMES:
        a, b = name.split("-")
        _require(set(pairs[name]) == set(ENDPOINTS), "Incomplete paired endpoints")
        for k in ENDPOINTS:
            x, y = values[a][k], values[b][k]
            r = _numeric(pairs[name][k], ESTIMATE)
            _require(_close(x, r["a"]) and _close(y, r["b"]) and _close(x-y, r["delta"])
                     and r["adj_low"] <= r["low"] <= r["high"] <= r["adj_high"], "Inconsistent paired estimate")
            t["paired"].append(dict(seed=s, contrast=name, metric=k, primary=(name, k) in PRIMARY, **r))

    flags = {}
    for key, _, pair, metric, field, op, limit in RULES:
        x = pairs[pair][metric][field]
        flags[key] = x > limit if op == ">" else x >= limit
        t["gates"].append(dict(seed=s, check=key, contrast=pair, metric=metric, statistic=field,
                               value=x, comparison=op, threshold=limit, passed=flags[key]))
    return {**flags, "pass": all(flags.values())}


ANCHORS = ("images positive_images components hits overlap_hits unchanged_hits unchanged_positive_images "
           "bands positive_bands unchanged_bands unchanged_positive_bands")


def _anchors(p, s, t):
    r = p["anchors"]
    counts = _numeric(r, ANCHORS)
    weights = _numeric(r, "mass shuffled_mass moved_mass overlap_mass unchanged_mass")
    _require(all(type(v) is int and v >= 0 for v in counts.values())
             and r["images"] == STEPS*BATCH and r["bands"] == 12*r["images"]
             and r["unchanged_positive_images"] <= r["positive_images"] <= r["images"]
             and r["positive_images"] <= r["components"] <= r["hits"] <= 72*r["positive_images"]
             and r["unchanged_hits"] <= r["overlap_hits"] <= r["hits"]
             and r["unchanged_positive_bands"] <= r["positive_bands"] <= r["hits"]
             and r["unchanged_bands"] == r["bands"] - r["positive_bands"] + r["unchanged_positive_bands"],
             "Inconsistent anchor counts")
    _require(0 <= r["unchanged_mass"] <= r["overlap_mass"] <= r["mass"] and r["moved_mass"] >= 0
             and _close(r["mass"], r["shuffled_mass"]) and _close(r["overlap_mass"] + r["moved_mass"], r["mass"])
             and math.isclose(r["components"], r["mass"], rel_tol=1e-6), "Inconsistent anchor weights")
    _require(all(sum(v["active"] for v in p["history"][a]) == r["components"]
                 for a in ("protect", "combined", "shuffled")), "Unmatched fit support")
    t["anchors"].append(dict(seed=s, **counts, **weights))


def tables(record: dict) -> dict:
    """Check the registered cohorts, estimates and receipts before drawing any pages."""
    t = {key: [] for key in ("scores", "transitions", "paired", "gates", "anchors", "training",
                             "learning", "performance", "monitor", "runs", "profiles")}
    data = {str(k): v for k, v in record["study"].items()}
    commit, gate = record["commit"], record["gate"]
    _require(re.fullmatch("[a-f0-9]{40}", commit) and record["draws"] == 20_000 and record["bootstrap_seed"] == 42
             and len(record["study"]) == 2 and set(data) == set(SEEDS), "Wrong study or bootstrap")
    flags = {}
    for s in SEEDS:
        p = data[s]
        order = FIT if s == "42" else FIT[::-1]
        _require(tuple(p["order"]) == order and set(p["jobs"]) == set(JOBS), "Wrong arm order or job coverage")
        flags[s] = _quality(p, s, t)
        _history(p, s, t)
        _anchors(p, s, t)
        for a in ("smoke", "targets", *order):
            _run(p["jobs"][a], s, a, commit, t)
        cohort = [r for r in _rows(t, "runs", s) if r["arm"] != "smoke"]
        for k in ("initial_sha256", "readout_sha256", "train_order", "labels_sha256", "calibration_order", "inputs_sha256"):
            _require(len({r[k] for r in cohort}) == 1, "Unmatched starting weights, inputs or cache")
        scores = _rows(t, "scores", s)
        for r in scores:
            for k in ("crowded_recall", "retention"):
                r["frontier_"+k] = not any(
                    v["miou"] >= r["miou"] and v[k] >= r[k] and (v["miou"] > r["miou"] or v[k] > r[k])
                    for v in scores)
    _require(len(gate["by_seed"]) == 2 and {str(k): v for k, v in gate["by_seed"].items()} == flags
             and gate["pass"] is all(f["pass"] for f in flags.values()), "Wrong joint decision")
    _require(all(len({r[k] for r in t["runs"]}) == 1 for k in ("lock_sha256", "registration_sha256", "packages_sha256")),
             "Changed software or registration")
    _require(len({r["run"].split("/")[-1] for r in t["runs"]}) == 14 and len({r["xplane_sha256"] for r in t["profiles"]}) == 56,
             "Reused job or profile")
    return t


def decision(t):
    passed = all(g["passed"] for g in t["gates"])
    title = ("The combined objective meets all five criteria in both seeds" if passed else
             "The combined objective falls short of the joint rule")
    fig = _page(t, 1, "Decision", title,
                "Combined minus the indicated baseline    /    percentage points    /    two-sided 98.75% paired intervals",
                "Four primary intervals use Bonferroni adjustment. Crowded recall uses a nominal 95% interval. Tests use unrounded values in each seed.\n"
                "The development split informed prior experiments. Even a pass requires independent checks of quality and timing. Defaults stay unchanged.")
    for j, (label, pair) in enumerate(zip(("Hard mIoU vs initial head", "Retention vs shuffled"), PRIMARY)):
        x = .044 + j*.47
        fig.text(x, .717, label, fontsize=14, weight="bold")
        rows = [r for r in t["paired"] if (r["contrast"], r["metric"]) == pair]
        ax = fig.add_axes([x+.057, .553, .185, .13])
        values = [0] + [r[k] for r in rows for k in ("adj_low", "delta", "adj_high")]
        pad = max(.005, .13*(max(values)-min(values)))
        ax.set(xlim=(min(values)-pad, max(values)+pad), ylim=(-.45, 1.45),
               yticks=[1, 0], yticklabels=["Seed 42", "Seed 43"])
        ax.axvline(0, color=SUB, ls="--", lw=1)
        ax.tick_params(labelsize=9)
        ax.locator_params(axis="x", nbins=4)
        for y, r in zip((1, 0), rows, strict=True):
            ax.hlines(y, r["adj_low"], r["adj_high"], color=GREEN, lw=3)
            ax.scatter(r["delta"], y, s=90, color=GREEN, edgecolor="white", zorder=4)
            ax.text(1.06, y, _interval(r, True), transform=ax.get_yaxis_transform(), va="center", fontsize=10.3)
    rows = []
    for i, (_, label, _, _, _, op, limit) in enumerate(RULES):
        line = [label, f"{op} {limit:+.2f}" if limit else f"{op} 0"]
        for s in SEEDS:
            r = _rows(t, "gates", s)[i]
            line.extend((f"{r['value']:+.4f}", "Pass" if r["passed"] else "Miss"))
        rows.append(line)
    ax = table(fig, [.044, .155, .912, .315], ["Requirement", "Rule", "Seed 42", "Result", "Seed 43", "Result"],
               rows, [36, 12, 14, 12, 14, 12], size=11.3)
    for label in ax.texts:
        if label.get_text() in ("Pass", "Miss"):
            label.set_color(GREEN if label.get_text() == "Pass" else RED)
            label.set_weight("bold")
    return fig


def quality(t):
    fig = _page(t, 2, "Calibration", "Dense masks and component coverage at physical K72",
                "2,019 calibration images in 2,010 scenes    /    ordinary greedy selection at batch one    /    all metrics in percent",
                "Small and crowded recall count 3–25 cell components on images with at least three and six eligible components, respectively.\n"
                "Retention uses only components already covered by the initial head on crowded images. Its 100% reference is true by definition.")
    for j, s in enumerate(SEEDS):
        x = .044 + j*.468
        fig.text(x, .707, "Seed "+s, weight="bold", size=14)
        rows = [[NAMES[r["method"]], *(_fmt(r[k]) for k in ENDPOINTS)] for r in _rows(t, "scores", s)]
        table(fig, [x, .22, .444, .447], ["Policy", "mIoU", "Pixel", "Small", "Crowded", "Retention"],
              rows, [24, 13, 13, 14, 18, 18], highlights=(6,), size=10.6)
    fig.text(.044, .151, "All fits use pixel cross-entropy (CE). Combined adds soft IoU loss and targeted protection. Shuffled permutes protection weights.",
             color=SUB, fontsize=11)
    return fig




def changes(t):
    fig = _page(t, 3, "Transitions", "Which crowded components survive selection?",
                "Changes from the initial head    /    8,489 eligible components across 810 crowded calibration images",
                "A component survives if any selected site covers it, even when the specific site changes. A gain covers a previous miss.\n"
                "Each table gives retained and total covered counts. Net coverage equals gains minus losses. Both panels use the same count scale.")
    extent = max(1, *(max(r["lost"], r["newly_acquired"]) for r in t["transitions"]))
    for j, s in enumerate(SEEDS):
        x = .044 + j*.468
        initial, *rows = _rows(t, "transitions", s)
        fig.text(x, .706, f"Seed {s}     /     {initial['retained']:,} initially covered", weight="bold", fontsize=13)
        ax = fig.add_axes([x+.086, .223, .211, .397])
        ax.set(xlim=(-extent*1.48, extent*1.48), ylim=(len(rows)-.5, -.5), xticks=[], yticks=range(len(rows)),
               yticklabels=[NAMES[r["method"]] for r in rows])
        ax.tick_params(labelsize=10)
        ax.axvline(0, color=INK, lw=.8)
        for z, (field, label, color) in enumerate((("lost", "Lost", RED), ("newly_acquired", "Gained", GREEN))):
            ax.text(.25+.5*z, 1.04, label, transform=ax.transAxes, ha="center", color=color, weight="bold")
            for i, r in enumerate(rows):
                n = r[field]
                d = 1 if z else -1
                ax.barh(i, d*n, height=.44, color=color)
                ax.text(d*(n+extent*.04), i, f"{n:,}", va="center", ha="left" if z else "right",
                        color=color, fontsize=9.3)
        cells = [[f"{r['retained']:,}", f"{r['covered']:,}", f"{r['net']:+,}"] for r in rows]
        table(fig, [x+.302, .223, .142, .397*8/7], ["Kept", "Total", "Net"], cells, [34, 34, 32],
              highlights=(5,), size=9.4)
        fig.text(x, .151, "Kept ÷ initially covered = retention     •     Total ÷ 8,489 = crowded recall", size=9.6, color=SUB)
    return fig


def _key(fig, methods, *, y, cols):
    handles = [Line2D([], [], marker="osD^vPXp"[ALL.index(a)], color=COLORS[a], ms=8, ls="",
                      label=NAMES[a]) for a in methods]
    fig.legend(handles=handles, ncol=cols, loc="center", bbox_to_anchor=(.50, y), frameon=False,
               handletextpad=.28, columnspacing=1.25, fontsize=10.5)


def frontier(t):
    fig = _page(t, 4, "Trade-offs", "Hard mIoU and coverage across the eight policies",
                "Hard mIoU on the horizontal axis    /    crowded recall above    /    retention of initially covered components below",
                "A ring marks an observed frontier point. Within that seed, no other policy matches or exceeds both values and improves at least one.\n"
                "The frontier uses point estimates and includes references. The decision uses paired scene estimates and intervals.")

    def limits(k):
        lo, hi = np.quantile([r[k] for r in t["scores"]], [0, 1])
        margin = max((hi-lo)*.14, .05)
        return lo-margin, hi+margin

    _key(fig, ALL, y=.738, cols=8)
    for i, (k, label) in enumerate((("crowded_recall", "Crowded recall"), ("retention", "Retention"))):
        for j, s in enumerate(SEEDS):
            x = .116 + j*.46
            if i == 0:
                fig.text(x+.176, .663, "Seed "+s, size=12, weight="bold", ha="center")
            ax = fig.add_axes([x, .458-i*.226, .353, .184])
            ax.set(xlim=limits("miou"), ylim=limits(k))
            ax.grid(color=RULE, lw=.8)
            ax.locator_params(nbins=5, axis="x")
            ax.locator_params(nbins=4, axis="y")
            ax.tick_params(labelsize=9, labelbottom=i == 1)
            ax.set_ylabel(label+" (%)", fontsize=10.5)
            if i:
                ax.set_xlabel("Hard mIoU (%)", fontsize=10.5)
            for r in _rows(t, "scores", s):
                a = r["method"]
                point = (r["miou"], r[k])
                if r["frontier_"+k]:
                    ax.scatter(*point, s=242, facecolors="none", edgecolors=INK, linewidths=1.2)
                ax.scatter(*point, marker="osD^vPXp"[ALL.index(a)], color=COLORS[a], edgecolor="white", s=85)
    return fig


def contrasts(t):
    fig = _page(t, 5, "Paired estimates", "How the combined objective compares with each alternative",
                "Combined minus the row policy    /    percentage points    /    nominal 95% paired intervals",
                "Each of 20,000 draws resamples whole scenes. The same draws pair both policies. Intervals describe calibration variability within a fit.\n"
                "See page 1 for the two adjusted comparisons per seed. The paired CSV includes every registered contrast and endpoint.")
    for j, s in enumerate(SEEDS):
        values = {(r["contrast"], r["metric"]): r for r in _rows(t, "paired", s)}
        cells = []
        for a in ("frozen", "shuffled", "protect", "metric", "control", "lookwhere", "grid"):
            cells.append([NAMES[a], *(_interval(values["combined-"+a, k])
                                       for k in ("miou", "retention", "crowded_recall"))])
        y = .463-j*.322
        table(fig, [.044, y, .912, .286], ["Seed "+s, "Hard mIoU", "Retention", "Crowded recall"],
              cells, [16, 28, 28, 28], size=10.2)
    return fig


def anchors(t):
    fig = _page(t, 6, "Fit support", "How much weight moves in the shuffled control?",
                "18,176 fit images per seed    /    shuffle within each image, owner map and band of six ranks",
                "Each covered eligible component on a crowded fit image contributes one unit split over its frozen hits. Only weights move.\n"
                "Overlap sums the smaller weight at each site. Moved weight is half the absolute difference summed over sites. Counts exclude empty bands.")
    labels = ("Same weight", "Shared at changed sites", "Moved")
    colors = (BLUE, "#9ecce7", "#80559b")
    for i, r in enumerate(t["anchors"]):
        y = .626-.121*i
        fig.text(.044, y+.023, "Seed "+r["seed"], fontsize=11.5, weight="bold", va="center")
        left = .132
        pieces = (r["unchanged_mass"], r["overlap_mass"]-r["unchanged_mass"], r["moved_mass"])
        for j, (label, mass, color) in enumerate(zip(labels, pieces, colors, strict=True)):
            frac = mass/r["mass"] if r["mass"] else 0
            fig.add_artist(Rectangle((left, y), .824*frac, .046, fc=color, ec="none"))
            left += .824*frac
            value = f"{100*frac:.2f}%" if r["mass"] else "—"
            x = .132 + .304*j
            fig.add_artist(Rectangle((x, y-.037), .009, .015, fc=color, ec="none"))
            fig.text(x+.015, y-.03, f"{label}   {value}", va="center", color=SUB, size=10.5)
    fields = (("Images with weight", "positive_images"), ("Covered components", "components"),
              ("Sites with weight", "hits"), ("Sites positive in both", "overlap_hits"),
              ("Same positive weight", "unchanged_hits"), ("Images unchanged", "unchanged_positive_images"),
              ("Bands with weight", "positive_bands"), ("Bands unchanged", "unchanged_positive_bands"))
    for j, group in enumerate((fields[:4], fields[4:])):
        rows = [[name, *(f"{r[k]:,}" for r in t["anchors"])] for name, k in group]
        table(fig, [.044+j*.468, .158, .444, .242], ["Positive support", "Seed 42", "Seed 43"], rows,
              [54, 23, 23], size=11)
    return fig


def training(t):
    fig = _page(t, 7, "Optimization", "Loss terms and selector gradients over 568 updates",
                "Global batch of 32 images    /    blocks of 32 updates, ending with 24    /    disabled terms omitted",
                "CE pools valid pixels. Other curves average updates, including zero cost when no component qualifies. Gradient norms precede clipping.\n"
                "Soft loss averages over ground-truth classes present in each batch. A smaller penalty on score drops need not preserve hard selections.")
    _key(fig, FIT, y=.734, cols=5)
    for j, (k, label, arms) in enumerate((
        ("task_ce", "Pixel CE", FIT),
        ("soft_loss", "Soft mIoU loss", ("metric", "combined", "shuffled")),
        ("anchor_cost", "0.1 × protection cost", ("protect", "combined", "shuffled")),
        ("grad_norm", "Gradient L2 norm", FIT),
    )):
        above = None
        for i, s in enumerate(SEEDS):
            x, y = .094+j*.224, .461-i*.233
            ax = fig.add_axes([x, y, .186, .177], sharey=above)
            if not i:
                above = ax
                ax.set_title(label, size=11.5, pad=10)
            if not j:
                ax.set_ylabel("Seed "+s, fontsize=10.5, weight="bold")
            ax.grid(axis="y", color=RULE, lw=.8)
            ax.set(xlim=(16, 586), xticks=[32, 160, 288, 416, 568])
            ax.tick_params(labelsize=9, labelbottom=bool(i))
            ax.locator_params(axis="y", nbins=4)
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)
            if i:
                ax.set_xlabel("Update", fontsize=10)
            for a in arms:
                rows = [r for r in _rows(t, "learning", s) if r["arm"] == a]
                ends, means = [], []
                for b in range(0, STEPS, 32):
                    block = rows[b:b+32]
                    ends.append(b+len(block))
                    weights = [r["pixels"] for r in block] if k == "task_ce" else None
                    v = np.average([r[k] for r in block], weights=weights)
                    means.append(.1*v if k == "anchor_cost" else v)
                ax.plot(ends, means, color=COLORS[a], lw=1.6, marker="osD^vPXp"[ALL.index(a)], ms=4,
                        markevery=(FIT.index(a), 5))
    return fig


def cost(t):
    fig = _page(t, 8, "Cost", "Time to prepare the cache and fit each selector",
                "Four chips    /    18,176 images per stage    /    each seed prepares the cache once    /    evaluation timed separately",
                "Warm rate divides 17,920 images by total step seconds after eight updates. Warm elapsed includes pauses. Ray wait is part of wall time.\n"
                "Preparation also computes frozen pair diagnostics. Evaluation covers four calibration shards with scoring and writes, before aggregation.")
    rows = []
    for s in SEEDS:
        perf = {r["arm"]: r for r in _rows(t, "performance", s)}
        warm = {r["arm"]: r for r in _rows(t, "monitor", s) if r["phase"] == "warm" and r["counter"] == "duty_pct"}
        for a in ("targets", *FIT):
            r, w = perf[a], warm[a]
            rows.append([s+"  /  "+NAMES[a], *(_fmt(r[k]) for k in ("wall_s", "images_s", "ray_wait_s")),
                         _fmt(w["step_s"]), _fmt(w["elapsed_s"]), _fmt(r["warm_images_s"]), _fmt(r["eval_s"])])
    table(fig, [.044, .145, .912, .603], ["Stage", "Wall s", "All img/s", "Ray s", "Warm steps s", "Warm span s",
          "Warm img/s", "Eval wall s"], rows, [21, 10, 11, 9, 13, 12, 13, 11], highlights=(4, 10), size=10.1)
    return fig


def device(t):
    fig = _page(t, 9, "Device", "Warm step activity and separate XProf captures",
                "Left group    /    tpu-top samples during 560 warm steps              Right group    /    five active steps after a separate restart",
                "Host counters use medians within display slot, then across slots. HBM is occupancy. Coverage counts steps with a poll. Slots have no rank mapping.\n"
                "XProf uses medians across four ranks except peak GiB, the largest allocator peak. Brief captures cannot establish sustained throughput.")

    def median(ranks, key):
        values = [r[key] for r in ranks]
        return None if None in values else np.median(values)

    rows = []
    for s in SEEDS:
        mon = {(r["arm"], r["counter"]): r for r in _rows(t, "monitor", s) if r["phase"] == "warm"}
        for a in ("targets", *FIT):
            ranks = [r for r in _rows(t, "profiles", s) if r["arm"] == a]
            duty = mon[a, "duty_pct"]
            host = [_fmt(mon[a, k]["median"]) for k in ("duty_pct", "tensorcore_pct", "hbm_pct")]
            prof = [_fmt(median(ranks, k)) for k in (
                "duty_cycle_pct", "compute_efficiency_pct", "hbm_bandwidth_pct", "roofline_efficiency_pct")]
            rows.append([s+"  /  "+NAMES[a], duty["steps_with_samples"], *host,
                         _fmt(max(r["peak_hbm_gib"] for r in ranks), 3), *prof])
    fig.text(.237, .71, "HOST MONITOR", color=BLUE, weight="bold", size=10)
    fig.text(.573, .71, "XPROF    /    INFEED AND OUTFEED INCLUDED", color=GREEN, weight="bold", size=10)
    table(fig, [.044, .142, .912, .55], ["Stage", "Steps", "Duty %", "Tensor %", "HBM %", "Peak GiB", "Duty %",
          "Compute %", "HBM BW %", "Roofline %"], rows, [20, 7, 8, 9, 8, 10, 8, 10, 10, 10],
          highlights=(4, 10), size=9.6)
    fig.add_artist(Line2D([.518, .518], [.142, .692], color=RULE, lw=1.5))
    return fig


PAGES = (decision, quality, changes, frontier, contrasts, anchors, training, cost, device)


def render(record: dict, out: Path) -> None:
    """Validate the release before staging a new directory. Leave existing outputs untouched."""
    out = Path(out)
    _require(not out.exists() and not out.is_symlink(), "Choose a fresh output directory")
    t = tables(record)
    style = {"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": SUB,
             "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.axisbelow": True, "pdf.fonttype": 42,
             "xtick.color": SUB, "ytick.color": SUB, "xtick.major.size": 0, "ytick.major.size": 0}
    style.update({f"axes.spines.{side}": False for side in ("top", "right", "bottom", "left")})
    meta = dict(Title="SoftWhere K72 | Component retention", CreationDate=None, ModDate=None)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        gallery = Path(tmp)/"gallery"
        gallery.mkdir(mode=0o700)
        for name, rows in t.items():
            base.csv_table(gallery/f"{name}.csv", rows)
        with base.mpl.rc_context(style), PdfPages(gallery/"component-retention.pdf", metadata=meta) as book:
            for i, draw in enumerate(PAGES, 1):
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


if __name__ == "__main__":
    main()
