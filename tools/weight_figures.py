"""Offline PR56 gallery from the audited aggregate, with a PDF, PNGs and CSVs.

    python tools/weight_figures.py study.json.gz OUT

Use a new directory. Keep credit_figures.py and live_figures.py alongside this
script for the shared rendering helpers and public field lists.
"""

import argparse
import gzip
from itertools import combinations, product
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

if __package__:
    from . import credit_figures as base
    from .live_figures import COUNTS, CURVE, ESTIMATE, RANK, _fmt, _interval, _numeric, _require, _sha
else:
    import credit_figures as base
    from live_figures import COUNTS, CURVE, ESTIMATE, RANK, _fmt, _interval, _numeric, _require, _sha

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


plt, table = base.plt, base.table
SEEDS, METRICS = base.SEEDS, base.METRICS
INK, SUB, RULE = base.INK, base.SUB, base.RULE
GREEN, BLUE, GOLD, RED = base.GREEN, base.BLUE, base.GOLD, base.RED
FIT = ("control", "exchange1", "replay1", "uniform_exchange", "uniform_replay", "flip_exchange", "flip_replay")
REFS = ("frozen", "lookwhere", "grid")
JOBS = ("smoke", "targets", *FIT)
NAMES = dict(zip((*REFS, *FIT), ("Initial head", "LookWhere D2", "Grid", "Task only", "Full exchange",
                 "Full replay", "Uniform exchange", "Uniform replay", "Flip exchange", "Flip replay"), strict=True))
NAMES["targets"] = "Pair cache"
SCHEMES = (("Full", *FIT[1:3], GOLD), ("Uniform", *FIT[3:5], BLUE), ("Flip", *FIT[5:], GREEN))
PAIRS = [f"{a}-{b}" for b, a in combinations(FIT, 2)] + [f"{a}-{b}" for a, b in product(FIT, REFS)]
FULL, UNIFORM, FLIP = (r + "-" + e for _, e, r, _ in SCHEMES)
TASK, ATTEN = "flip_replay-control", "flip_replay-uniform_replay"
RULES = (
    ("interaction_adj_low", "Interaction, adjusted lower", "interaction", "miou", "adj_low", ">", 0),
    ("miou_gain", "Flip advantage", FLIP, "miou", "delta", "≥", .50),
    ("miou_adj_low", "Flip advantage, adjusted lower", FLIP, "miou", "adj_low", ">", 0),
    ("miou_vs_control", "Gain over task only", TASK, "miou", "delta", ">", 0),
    ("miou_vs_uniform", "Gain over uniform replay", ATTEN, "miou", "delta", ">", 0),
    ("crowded_vs_exchange", "Crowded vs flip exchange, lower", FLIP, "crowded_recall", "low", "≥", -.50),
    ("crowded_vs_control", "Crowded vs task only, lower", TASK, "crowded_recall", "low", "≥", -.50),
)
WEIGHTS = "weight_accepted weight_flips weight_mass weight_raw weight_displacement"
BATCH, STEPS = 32, 568


def _close(a, b):
    return math.isclose(a, b, abs_tol=1e-9, rel_tol=1e-9)


def _quality(p, s, t):
    scores, pairs = p["score"], p["contrasts"]
    _require(set(scores) == {*REFS, *FIT} and set(pairs) == {*PAIRS, "interaction"}, "Incomplete comparison panel")
    for a in (*REFS, *FIT):
        row = _numeric(scores[a], " ".join(METRICS))
        _require(all(0 <= v <= 100 for v in row.values()), "Invalid percentage")
        t["scores"].append(dict(seed=s, method=a, **row))
    for name in (*PAIRS, "interaction"):
        if name == "interaction":
            x, y, field = pairs[FLIP], pairs[UNIFORM], "delta"
        else:
            a, b = name.split("-")
            x, y, field = scores[a], scores[b], None
        for k in METRICS:
            u, v = (x[k][field], y[k][field]) if field else (x[k], y[k])
            r = _numeric(pairs[name][k], ESTIMATE)
            _require(_close(r["a"], u) and _close(r["b"], v) and _close(r["delta"], u-v)
                     and r["adj_low"] <= r["low"] <= r["high"] <= r["adj_high"], "Inconsistent paired estimate")
            primary = k == "miou" and name in ("interaction", FLIP)
            t["paired"].append(dict(seed=s, contrast=name, metric=k, primary_miou=primary, **r))
    flags = {}
    for key, _, pair, metric, field, op, limit in RULES:
        x = pairs[pair][metric][field]
        flags[key] = x > limit if op == ">" else x >= limit
        t["gates"].append(dict(seed=s, check=key, contrast=pair, metric=metric, statistic=field,
                               value=x, comparison=op, threshold=limit, passed=flags[key]))
    return {**flags, "pass": all(flags.values())}


def _history(p, s, t):
    n, d = p["active"]["full"], p["flips"]["full"]
    _require(len(n) == len(d) == STEPS and all(type(i) is type(j) is int and 0 <= j <= i <= BATCH
                                              for i, j in zip(n, d)), "Invalid full-step counts")
    cache = _numeric(p["labels"]["full"], COUNTS + " reversed")
    _require(cache["attempts"] == STEPS*BATCH == cache["accepted"] + cache["excluded"]
             and cache["accepted"] == sum(n) and cache["reversed"] == sum(d)
             and sum(d) == cache["exchange_only"] + cache["replay_only"], "Wrong frozen cohort")
    t["support"].append(dict(seed=s, **cache))
    for a in FIT:
        rows = p["history"][a]
        _require(len(rows) == STEPS, "Incomplete fit")
        control, full = a == "control", a in ("exchange1", "replay1")
        totals = []
        for i, (r, accepted, flips) in enumerate(zip(rows, n, d, strict=True)):
            row = _numeric(r, CURVE + " " + WEIGHTS)
            active, mass = (0, 0) if control else (accepted, accepted if full else flips)
            _require(all(type(row[k]) is int and row[k] == expected for k, expected in (
                ("index", i), ("active", active), ("weight_accepted", accepted), ("weight_flips", flips)))
                and row["weight_mass"] == mass and all(x >= 0 for x in row.values())
                and row["pixels"] == p["history"]["control"][i]["pixels"] > 0
                and row["step_matches"] <= BATCH, "Wrong step, order, denominator or mass")
            raw, loss = row["weight_raw"], row["pair_loss"]
            denom = max(accepted, 1)
            if not mass:
                ok = loss == 0 and (active > 0 or raw == 0)
            elif a.startswith("flip_") and flips != accepted:
                ok = loss <= raw*(1 + 2e-6)
            else:
                ok = math.isclose(loss, raw*mass/denom, rel_tol=2e-6)
            _require(ok, "Unexpected auxiliary scaling")
            dose = mass / denom
            # The two reduced arms spend the same dose, on different subsets.
            flip_dose = dose if a.startswith("flip_") else dose*flips/denom
            positive = flips if a.startswith("flip_") else accepted if mass else 0
            # Reconstruct the registered FP32 clipping multiplier from the logged pre-clip norm.
            scale = min(1., float(np.float32(1.) / (np.float32(row["grad_norm"]) + np.float32(1e-6))))
            t["learning"].append(dict(seed=s, arm=a, **row, dose=dose, flip_dose=flip_dose, clip_scale=scale,
                                      positive_weight_pairs=positive))
            totals.append((dose, flip_dose, positive, scale))
        doses, flip_doses, support, scales = zip(*totals, strict=True)
        clipped = sum(x < 1 for x in scales)

        def column(k):
            return np.array([r[k] for r in rows], dtype=float)

        gradients, moves = column("grad_norm"), column("weight_displacement")
        active = column("active")
        summary = dict(accepted=sum(n), flips=sum(d), active=int(active.sum()), steps=STEPS,
                       zero_flip_steps=d.count(0), zero_accepted_steps=n.count(0),
                       mass=int(sum(r["weight_mass"] for r in rows)), positive_weight_pairs=sum(support),
                       positive_weight_steps=sum(x > 0 for x in doses), dose_sum=math.fsum(doses),
                       flip_dose_sum=math.fsum(flip_doses), dose_mean=math.fsum(doses)/STEPS,
                       pair_loss_mean=float(column("pair_loss").mean()), raw_mean=float(column("weight_raw").mean()),
                       pair_loss_per_accepted=float((active*column("pair_loss")).sum()/max(1, active.sum())),
                       clipped_steps=clipped, clipped_pct=100*clipped/STEPS, clip_scale_mean=math.fsum(scales)/STEPS,
                       grad_mean=float(gradients.mean()), displacement_sum=float(moves.sum()),
                       displacement_mean=float(moves.mean()))
        for name, values in (("grad", gradients), ("displacement", moves)):
            summary[name+"_median"] = float(np.median(values))
            summary[name+"_p95"] = float(np.percentile(values, 95))
            summary[name+"_max"] = float(values.max())
        t["dose"].append(dict(seed=s, arm=a, **summary,
                              task_ce=float(np.average(column("task_ce"), weights=column("pixels"))),
                              matched_slot_pct=float(100*column("step_matches").mean()/BATCH)))


def _mechanism(p, s, t):
    diag = p["diagnostics"]
    n = diag["confirmed"]
    _require(n == (147 if s == "42" else 157) and diag["images"] == 2019
             and set(diag["arms"]) == set(FIT), "Wrong signed-margin population")
    for a in FIT:
        row = _numeric(diag["arms"][a], "agreed agreement_pct signed_margin margin_ties")
        _require(_close(row["agreement_pct"], 100*row["agreed"]/n), "Invalid agreement")
        t["margins"].append(dict(seed=s, arm=a, confirmed=n, **row))
    for scheme, ex, rp, _ in SCHEMES:
        pair = diag["contrasts"][f"{rp}_vs_{ex}"]
        _require(pair["sites_confirmed"]["denominator"] == n, "Wrong confirmed set")
        row = dict(seed=s, scheme=scheme, images=2019, confirmed=n)
        for k, prefix in (("sites", "all"), ("sites_confirmed", "confirmed")):
            sites = _numeric(pair[k], "changed_sets changed_sets_pct changed_orders order_only "
                            "mean_changed_sites mean_changed_slots")
            row.update({prefix+"_"+field: x for field, x in sites.items()})
        for key in ("agreement_pp", "signed_margin"):
            row.update({key+"_"+field: x for field, x in _numeric(pair[key], "delta low high").items()})
        t["layouts"].append(row)


def _run(job, s, arm, commit, t):
    done, audit, capture = job["done"], job["wandb"], job["xprof"]
    cfg, run = done["config"], done["run_id"]
    role = arm if arm in ("smoke", "targets") else "train"
    _require(cfg["cadence"] == int(arm in FIT[1:]) and cfg["batch"] == BATCH
             and cfg["steps"] == (10 if role == "smoke" else STEPS), "Not the every-step protocol")
    _require(cfg["study"] == "pr56" and cfg["commit"] == audit["commit"] == commit
             and all((v["seed"], v["arm"], v["role"]) == (int(s), arm, role) for v in (cfg, audit, capture)),
             "Wrong job or revision")
    _require(all(done[k] == audit[k] for k in ("run_id", "url", "metrics_sha256", "history_sha256",
                                                "profiles_sha256")), "Stale run readback")
    host = done["url"].rsplit("/runs/", 1)[0]
    _require(host in ("https://wandb.ai/cataluna84/softwhere", "https://forge.coreweave.com/wandb/cataluna84/softwhere")
             and re.fullmatch("[a-z0-9]{8}", run) and done["url"] == f"{host}/runs/{run}", "Unexpected run URL")
    row = dict(seed=s, arm=arm, measured=commit, run=done["url"], complete_sha256=_sha(audit["complete_sha256"]),
               packages_sha256=_sha(job["packages_sha256"]))
    for key, kind, name in (("evidence", "pr56-evidence", f"credit-{s}-{arm}-{run}"),
                            ("xprof", "xprof-profile", f"xprof-{run}")):
        artifact = audit["artifacts"][kind]
        version = artifact["name"].split(":")[-1]
        _require(re.fullmatch(r"v(?:0|[1-9][0-9]*)", version) and artifact["name"] == f"{name}:{version}"
                 and artifact["url"] == f"{host}/artifacts/{kind}/{name}/{version}", "Unexpected artifact link")
        row[key] = artifact["url"]
    for k in ("initial_sha256", "readout_sha256", "train_order", "registration_sha256", "lock_sha256"):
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
    evidence = audit["artifacts"]["pr56-evidence"]["sha256"]
    _require(all(evidence[key+".json"] == done[key+"_sha256"] for key in ("metrics", "history", "profiles")),
             "Stale evidence artifact")
    for r in ranks:
        _require(r["active"] == 5 and r["include_infeed_outfeed"] is True
                 and r["bound_by"] in (None, "HBM", "Compute", "VMEM", "VMEM Read", "VMEM Write",
                                       "CMEM", "CMEM Read", "CMEM Write"), "Wrong XProf capture")
        t["profiles"].append(dict(seed=s, arm=arm, **_numeric(r, RANK, nullable=True), bound_by=r["bound_by"],
                                  include_infeed_outfeed=True, xplane_sha256=_sha(r["xplane_sha256"]),
                                  trace_sha256=_sha(r["trace_sha256"])))
    if role != "smoke":
        _cost(job, s, arm, role, t)


def _cost(job, s, arm, role, t):
    metrics, phases = job["done"]["metrics"], job["monitor"][role]
    prefix = "prep/" if role == "targets" else "train/"
    times = {k: metrics[prefix+k] for k in ("wall_s", "images_s", "warm_images_s", "ray_wait_s")}
    warm = phases["warm"]
    _require(_close(times["images_s"]*times["wall_s"], STEPS*BATCH)
             and _close(times["warm_images_s"]*warm["step_s"], (STEPS-8)*BATCH), "Incorrect throughput")
    times["eval_s"] = metrics["eval/wall_s"] if role == "train" else None
    t["performance"].append(dict(seed=s, arm=arm, **_numeric(times, " ".join(times), nullable=True)))
    for phase in ("full", "warm"):
        w = phases[phase]
        _require(w["steps"] == (STEPS if phase == "full" else STEPS-8), "Incorrect timing window")
        clock = _numeric(w, "steps elapsed_s step_s between_step_s samples steps_with_samples "
                         "between_step_samples max_gap_s gaps_over_5s")
        for k in ("duty_pct", "hbm_pct", "tensorcore_pct"):
            stat = w[k]
            slots = dict(zip(("slot0", "slot1", "slot2", "slot3"), stat["slots"], strict=True))
            t["monitor"].append(dict(seed=s, arm=arm, phase=phase, counter=k, **clock,
                                     **_numeric(stat, "median spread_pp pooled_median", nullable=True),
                                     **_numeric(slots, " ".join(slots), nullable=True)))


def tables(record: dict) -> dict:
    """Rebuild plot inputs from public fields. Never forward arbitrary strings."""
    names = ("scores", "paired", "gates", "support", "dose", "learning", "margins", "layouts",
             "performance", "monitor", "runs", "profiles")
    t = {key: [] for key in names}
    commit, gate = record["commit"], record["gate"]
    data = {str(k): v for k, v in record["study"].items()}
    _require(re.fullmatch(r"[0-9a-f]{40}", commit) and record["draws"] == 20_000 and record["bootstrap_seed"] == 42
             and len(record["study"]) == 2 and set(data) == set(SEEDS), "Expected both PR56 seeds")
    flags = {}
    for s in SEEDS:
        p = data[s]
        order = FIT if s == "42" else FIT[::-1]
        _require(tuple(p["order"]) == order and set(p["jobs"]) == set(JOBS) and set(p["history"]) == set(FIT),
                 "Unexpected job order or coverage")
        flags[s] = _quality(p, s, t)
        _history(p, s, t)
        _mechanism(p, s, t)
        for arm in ("smoke", "targets", *order):
            _run(p["jobs"][arm], s, arm, commit, t)
        runs = t["runs"][-(len(FIT)+1):]  # Targets followed by seven fits, excluding smoke.
        for key in ("labels_sha256", "initial_sha256", "readout_sha256", "train_order"):
            _require(len({r[key] for r in runs}) == 1, "Frozen cache or input drift")
    _require(len(gate["by_seed"]) == 2 and {str(k): v for k, v in gate["by_seed"].items()} == flags
             and gate["pass"] is all(r["pass"] for r in flags.values()), "Decision disagrees with estimates")
    _require(all(len({r[k] for r in t["runs"]}) == 1 for k in (
        "lock_sha256", "registration_sha256", "packages_sha256")), "Mixed software or registration")
    _require(len({r["run"] for r in t["runs"]}) == 18 and len({r["xplane_sha256"] for r in t["profiles"]}) == 72,
             "Duplicate run or trace")
    return t


def _page(t, n, section, title, subtitle, note):
    fig = plt.figure(figsize=(14, 8.4), facecolor="white")
    commit = t["runs"][0]["measured"]
    fig.add_artist(Rectangle((0, .923), 1, .077, color=INK, linewidth=0))
    fig.add_artist(Rectangle((.042, .946), .012, .027, color="#6cdec2", linewidth=0))
    fig.text(.065, .96, "SOFTWHERE    /    K72    /    REVERSAL WEIGHTING", weight="bold", color="white",
             va="center", url="https://github.com/engichang1467/softwhere/pull/56")
    fig.text(.956, .96, f"{section.upper()}     /     {n:02d}", color="#abe6d9", weight="bold", ha="right", va="center")
    fig.text(.044, .85, title, fontsize=22.5, weight="bold")
    fig.text(.044, .802, subtitle, fontsize=12, color=SUB)
    fig.add_artist(Line2D([.044, .956], [.111, .111], color=RULE))
    fig.text(.044, .073, note, color=SUB, fontsize=10, va="center", linespacing=1.4)
    fig.text(.044, .017, "ADE20K TRAIN SPLIT     /     DEVELOPMENT     •     FIXED TEACHER     •     4 × TPU v6e",
             color=SUB, weight="bold", fontsize=8.6)
    fig.text(.956, .017, f"PR 56    /    {commit[:10]}", color=SUB, ha="right", fontsize=8.6,
             url="https://github.com/engichang1467/softwhere/commit/"+commit)
    return fig


def _rows(t, name, s):
    return [r for r in t[name] if r["seed"] == s]


def decision(t):
    passed = all(r["passed"] for r in t["gates"])
    title = ("Flip replay meets all criteria in both seeds" if passed else
             "Flip replay falls short of the joint development rule")
    fig = _page(t, 1, "Decision", title,
                "Advantage = replay minus exchange    /    interaction = flip advantage minus uniform advantage    /    percentage points",
                "Two-sided 98.75% mIoU intervals adjust for four primary comparisons. Crowded recall uses nominal 95% bounds. Each seed must pass all seven checks.\n"
                "Tests use unrounded values. A development pass still requires independent confirmation and inference timing. Defaults stay unchanged.")
    for j, (pair, label) in enumerate((("interaction", "Interaction"), (FLIP, "Flip advantage"))):
        x = .044 + .47*j
        fig.text(x, .717, label + "   /   mIoU", weight="bold", fontsize=14)
        rows = [r for r in t["paired"] if r["primary_miou"] and r["contrast"] == pair]
        ax = fig.add_axes([x+.061, .576, .187, .115])
        limits = [0] + [r[k] for r in rows for k in ("adj_low", "delta", "adj_high")]
        pad = max(.002, .1*(max(limits)-min(limits)))
        ax.set(xlim=(min(limits)-pad, max(limits)+pad), ylim=(-.45, 1.45), yticks=[1, 0],
               yticklabels=["Seed 42", "Seed 43"])
        ax.axvline(0, color=SUB, ls="--", lw=1)
        ax.tick_params(labelsize=9.3)
        ax.locator_params(axis="x", nbins=4)
        for y, r in zip((1, 0), rows, strict=True):
            ax.hlines(y, r["adj_low"], r["adj_high"], color=GREEN, lw=3)
            ax.scatter(r["delta"], y, s=78, color=GREEN, edgecolor="white", zorder=4)
            ax.text(1.06, y, _interval(r, True), transform=ax.get_yaxis_transform(), va="center", fontsize=10.3)
    rows = []
    for i, (_, label, _, _, _, op, threshold) in enumerate(RULES):
        line = [label, f"{op} {threshold:+.2f}" if threshold else f"{op} 0"]
        for s in SEEDS:
            r = _rows(t, "gates", s)[i]
            line.extend((f"{r['value']:+.4f}", "Pass" if r["passed"] else "Miss"))
        rows.append(line)
    ax = table(fig, [.044, .145, .912, .352], ["Criterion", "Rule", "Seed 42", "Result", "Seed 43", "Result"],
               rows, [34, 12, 14, 13, 14, 13], size=10.7)
    for word in ax.texts:
        if word.get_text() in ("Pass", "Miss"):
            word.set_color(GREEN if word.get_text() == "Pass" else RED)
            word.set_weight("bold")
    return fig


def quality(t):
    fig = _page(t, 2, "Greedy inference", "Quality across all ten K72 policies",
                "2,019 calibration images from 2,010 linked scenes    /    batch one    /    all four metrics in percent",
                "Small and crowded measure recall of 3–25 cell components on images with at least three and six eligible components, respectively.\n"
                "The first three rows are PR #53 references. This development split informed earlier studies. Evaluation uses ordinary greedy selection.")
    for j, s in enumerate(SEEDS):
        x = .044 + .468*j
        fig.text(x, .719, f"Seed {s}", weight="bold", size=14)
        rows = [[NAMES[r["method"]], *(_fmt(r[k]) for k in METRICS)] for r in _rows(t, "scores", s)]
        table(fig, [x, .16, .444, .525], ["Policy", *base.MNAME], rows, [34, 15, 15, 16, 20], highlights=(9,), size=10.6)
    return fig


def contrasts(t):
    fig = _page(t, 3, "Paired comparisons", "Which side of the pair moved?",
                "First minus second policy    /    nominal 95% paired scene intervals    /    percentage points",
                "A positive interaction can also occur if flip exchange deteriorates. The joint rule requires observed gains over uniform replay and task only.\n"
                "20,000 whole-scene resamples per seed (PCG64, seed 42) condition on fitted heads. Page 1 gives adjusted primary intervals.")
    pairs = (FULL, UNIFORM, FLIP, ATTEN, "flip_exchange-uniform_exchange", TASK, "uniform_replay-control",
             "replay1-control", "flip_replay-frozen", "flip_replay-lookwhere", "flip_replay-grid")
    lookup = {(r["seed"], r["contrast"], r["metric"]): r for r in t["paired"]}
    rows = []
    for pair in pairs:
        a, b = pair.split("-")
        rows.append([NAMES[a]+" − "+NAMES[b], *(_interval(lookup[s, pair, k])
                    for s in SEEDS for k in ("miou", "crowded_recall"))])
    table(fig, [.044, .15, .912, .6], ["Comparison", "42  •  mIoU", "42  •  Crowded", "43  •  mIoU", "43  •  Crowded"],
          rows, [24, 19, 19, 19, 19], highlights=(2, 3), size=9.35)
    return fig


def dose(t):
    fig = _page(t, 4, "Training weights", "Where does the auxiliary weight go?",
                "N accepted pairs and D reversals per step    /    568 batches of 32    /    exchange and replay share the same weights",
                "Dose sums mass / max(N, 1) over steps. Full weights each acceptance by 1, uniform by D / max(N, 1), and flip weights only reversals by 1.\n"
                "Both reduced schemes give zero when D = 0. The weights multiply softplus losses. Equal dose can yield different gradients and AdamW updates.")
    rows = []
    for j, s in enumerate(SEEDS):
        by_arm = {r["arm"]: r for r in _rows(t, "dose", s)}
        r = by_arm["control"]
        x = .044 + j*.47
        fig.text(x, .71, f"Seed {s}     /     {r['flips']:,} reversals • {r['accepted']:,} accepted", weight="bold", size=13)
        fig.text(x, .667, f"{r['zero_flip_steps']} steps without a reversal   •   {r['zero_accepted_steps']} without an accepted pair",
                 size=10.5, color=SUB)
        ax = fig.add_axes([x+.073, .478, .35, .143])
        maximum = max(by_arm["uniform_exchange"]["dose_sum"], 1)
        for scheme, ex, _, _ in SCHEMES:
            r = by_arm[ex]
            total, flips = r["dose_sum"], r["flip_dose_sum"]
            rows.append([s+"   /   "+scheme, f"{r['positive_weight_steps']:,}", f"{r['positive_weight_pairs']:,}",
                         f"{r['mass']:,}", f"{total:.3f}", f"{flips:.3f}", f"{total-flips:.3f}"])
            if scheme != "Full":
                y = int(scheme == "Uniform")
                ax.barh(y, flips, color=GREEN, height=.55)
                ax.barh(y, total-flips, left=flips, color="#a8bdd9", height=.55)
                ax.text(total+maximum*.025, y, f"{total:.2f}", va="center", size=10.6)
        ax.set(xlim=(0, maximum*1.22), xticks=[], yticks=[0, 1], yticklabels=["Flip", "Uniform"])
    fig.text(.5, .43, "Cumulative dose in reduced arms     /     dark green on reversals     •     light blue on agreements",
             ha="center", fontsize=10.5, color=SUB)
    table(fig, [.044, .148, .912, .247], ["Weighting", "Steps > 0", "Pairs > 0", "Mass", "Total dose",
          "On reversals", "On agreements"], rows, [19, 12, 13, 12, 13, 15, 16], highlights=(2, 5), size=10.6)
    return fig


def training(t):
    fig = _page(t, 5, "Optimization", "How far did each fitted head move?",
                "Mean AdamW step length in 32-update blocks    /    horizontal axis gives updates completed    /    final block has 24 steps",
                "Path sums the L2 lengths of AdamW steps. Grad is the mean pre-clip norm. Clip % counts steps with a reconstructed multiplier below one.\n"
                "CE weights valid pixels. Raw and weighted losses average updates equally. Slot % tracks the initial pick at its sampled slot.")
    for j, s in enumerate(SEEDS):
        ax = fig.add_axes([.095+.465*j, .54, .37, .176])
        ax.set_title("Seed "+s, loc="left", fontsize=12, pad=6)
        steps = _rows(t, "learning", s)
        for i, a in enumerate(FIT):
            series = [r["weight_displacement"] for r in steps if r["arm"] == a]
            blocks = [np.mean(series[k:k+32]) for k in range(0, STEPS, 32)]
            ends = [min(k+32, STEPS) for k in range(0, STEPS, 32)]
            color = SUB if not i else SCHEMES[(i-1)//2][3]
            ax.plot(ends, blocks, color=color, ls=":" if not i else "--" if i % 2 else "-", lw=1.7)
        ax.set(xticks=[32, 160, 288, 416, 568], xlim=(24, 576))
        ax.grid(axis="y", color=RULE)
        ax.tick_params(labelsize=9)
        ax.ticklabel_format(axis="y", useOffset=False)
    handles = [Line2D([], [], color=c, label=l, lw=2) for l, _, _, c in SCHEMES]
    handles += [Line2D([], [], color=SUB, ls=style, label=label) for style, label in (
        (":", "Task only"), ("--", "Exchange"), ("-", "Replay"))]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5, .456), ncol=6, frameon=False, fontsize=10)
    for j, s in enumerate(SEEDS):
        rows = []
        for r in _rows(t, "dose", s):
            losses = [_fmt(r[k], 4) if r["active"] else "—" for k in ("raw_mean", "pair_loss_mean")]
            rows.append([NAMES[r["arm"]], _fmt(r["task_ce"], 4), *losses, _fmt(r["grad_mean"], 3),
                         _fmt(r["clipped_pct"], 1), _fmt(r["displacement_sum"], 3), _fmt(r["matched_slot_pct"], 1)])
        headings = [s+"  /  Fit", "CE", "Raw", "Weighted", "Grad", "Clip %", "Path", "Slot %"]
        table(fig, [.044+j*.467, .142, .445, .268], headings, rows, [24, 11, 11, 13, 10, 10, 11, 10],
              highlights=(6,), size=8.75)
    return fig


def mechanism(t):
    fig = _page(t, 6, "Post-fit diagnostics", "Does the fitted selector favor the replay preference?",
                "PR #53 confirmed reversals    /    147 images for seed 42 and 157 for seed 43    /    ties remain in the denominator",
                "Agreement requires a positive signed score margin on the original owning map. Gaps subtract exchange from replay with nominal 95% intervals.\n"
                "Layout changes use all 2,019 calibration images or the confirmed subset as indicated. Reordering alone can change slots.")
    arms = {(r["seed"], r["arm"]): r for r in t["margins"]}
    rows = [[NAMES[a], *(v for s in SEEDS for v in (_fmt(arms[s, a]["agreement_pct"]),
            f"{arms[s, a]['signed_margin']:+.5f}", arms[s, a]["margin_ties"]))] for a in FIT]
    table(fig, [.044, .466, .912, .286], ["Fit", "42  •  Agree %", "42  •  Margin", "42  •  Ties", "43  •  Agree %",
          "43  •  Margin", "43  •  Ties"], rows, [20, 14, 14, 12, 14, 14, 12], highlights=(6,), size=10.4)
    rows = []
    for r in t["layouts"]:
        gap = {k: r["agreement_pp_"+k] for k in ("delta", "low", "high")}
        rows.append([r["seed"]+"   /   "+r["scheme"], _interval(gap),
                     *(_fmt(r[k]) for k in ("all_changed_sets_pct", "confirmed_changed_sets_pct",
                                             "all_mean_changed_sites", "all_mean_changed_slots"))])
    table(fig, [.044, .15, .912, .265], ["Weighting", "Agreement gap (pp)", "All set Δ %", "Subset set Δ %",
          "Sites Δ, all", "Slots Δ, all"], rows, [17, 26, 14, 17, 13, 13], highlights=(2, 5), size=10.4)
    return fig


def cost(t):
    fig = _page(t, 7, "Cost", "Time to prepare frozen pairs and fit each head",
                "Four chips    /    18,176 images per stage    /    each seed prepares the cache once    /    evaluation timed separately",
                "Wall includes logging and recovery. Warm rate divides 17,920 images by summed synchronized step durations after the first eight updates.\n"
                "Warm elapsed also includes between-step pauses. Ray wait is included in wall time. Evaluation seconds cover the complete calibration pass.")
    rows = []
    for s in SEEDS:
        perf = {r["arm"]: r for r in _rows(t, "performance", s)}
        warm = {r["arm"]: r for r in _rows(t, "monitor", s) if r["phase"] == "warm" and r["counter"] == "duty_pct"}
        for a in ("targets", *FIT):
            r, w = perf[a], warm[a]
            rows.append([s+"  /  "+NAMES[a], *(_fmt(r[k]) for k in ("wall_s", "images_s", "ray_wait_s")),
                         _fmt(w["step_s"]), _fmt(w["elapsed_s"]), _fmt(r["warm_images_s"]), _fmt(r["eval_s"])])
    table(fig, [.044, .145, .912, .603], ["Stage", "Wall s", "All img/s", "Ray s", "Warm steps s", "Elapsed s",
          "Warm img/s", "B1 eval s"], rows, [21, 10, 11, 9, 13, 12, 13, 11], highlights=(7, 15), size=10.1)
    return fig


def device(t):
    fig = _page(t, 8, "Device", "Warm training activity and separate XProf captures",
                "Left group    /    tpu-top samples during 560 warm steps              Right group    /    five active steps from restored initial state",
                "Host counters use medians within display slot, then across slots. HBM is occupancy. Coverage counts steps with a poll. Slots have no rank mapping.\n"
                "XProf uses medians across four ranks except peak GiB, the largest allocator peak. Brief captures cannot establish sustained throughput.")
    rows = []
    for s in SEEDS:
        mon = {(r["arm"], r["counter"]): r for r in _rows(t, "monitor", s) if r["phase"] == "warm"}
        for a in ("targets", *FIT):
            ranks = [r for r in _rows(t, "profiles", s) if r["arm"] == a]
            duty = mon[a, "duty_pct"]
            host = [_fmt(mon[a, k]["median"]) for k in ("duty_pct", "tensorcore_pct", "hbm_pct")]
            prof = [_fmt(np.median([r[k] for r in ranks])) for k in (
                "duty_cycle_pct", "compute_efficiency_pct", "hbm_bandwidth_pct", "roofline_efficiency_pct")]
            rows.append([s+"  /  "+NAMES[a], duty["steps_with_samples"], *host,
                         _fmt(max(r["peak_hbm_gib"] for r in ranks), 3), *prof])
    fig.text(.237, .71, "HOST MONITOR", color=BLUE, weight="bold", size=10)
    fig.text(.573, .71, "XPROF    /    INFEED AND OUTFEED INCLUDED", color=GREEN, weight="bold", size=10)
    table(fig, [.044, .142, .912, .55], ["Stage", "Steps", "Duty %", "Tensor %", "HBM %", "Peak GiB", "Duty %",
          "Compute %", "HBM BW %", "Roofline %"], rows, [20, 7, 8, 9, 8, 10, 8, 10, 10, 10],
          highlights=(7, 15), size=9.6)
    fig.add_artist(Line2D([.518, .518], [.142, .692], color=RULE, lw=1.5))
    return fig


PAGES = (decision, quality, contrasts, dose, training, mechanism, cost, device)


def render(record: dict, out: Path) -> None:
    """Validate the release before staging a new directory. Leave existing outputs untouched."""
    out = Path(out)
    _require(not out.exists() and not out.is_symlink(), "Choose a fresh output directory")
    t = tables(record)
    style = {"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": SUB,
             "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.axisbelow": True, "pdf.fonttype": 42,
             "xtick.color": SUB, "ytick.color": SUB, "xtick.major.size": 0, "ytick.major.size": 0}
    style.update({f"axes.spines.{side}": False for side in ("top", "right", "bottom", "left")})
    meta = dict(Title="SoftWhere K72 | Reversal weighting", CreationDate=None, ModDate=None)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        gallery = Path(tmp)/"gallery"
        gallery.mkdir(mode=0o700)
        for name, rows in t.items():
            base.csv_table(gallery/f"{name}.csv", rows)
        with base.mpl.rc_context(style), PdfPages(gallery/"weight-study.pdf", metadata=meta) as book:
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
