"""Aggregate-only evidence for frozen RefCOCO B/D pathway controls.

Use tools.refcoco_pathway_layout to bind the private numeric layout to the
driver's verified panel and score roots. Batch files alone omit image boundaries and donor
links. Never infer them from row order. CLI inputs are --runs run1 [run2 ...],
--layout numeric_layout.json and --output fresh_report_directory. Only the
files created by publish() are suitable for aggregate publication.

The estimand is the equal-weight mean over recipient photos after averaging both
recipients of every eligible pair on each photo. Free Acc@0.5 is primary. IoU
includes zero on invalid boxes. Validity and target minus foil log likelihood
are secondary. A switch probes dependence of the fitted decoder, not mediation.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import tempfile

import numpy as np

from textaware import distributed_refcoco as driver
from textaware import evaluate_pathways as paths
from tools import refcoco_pathway_layout as layout_check

DRAWS, SEED = 20_000, 42
TAGS = ("42-B", "42-D", "43-B", "43-D")
NAMES = tuple(paths.CONDITIONS)
METRICS = ("accuracy", "iou", "valid", "margin")
SCALE = np.array([100., 1., 100., 1.])
COLUMNS = [paths.METRICS.index(k) for k in ("correct", "iou", "valid", "margin_nats")]
SOURCES = {
    "own": ("matched", "attention_only", "feedforward_only", "identity"),
    "swapped": ("swapped", "swapped_attention_only", "swapped_feedforward_only", "swapped_identity"),
    "wrong": ("wrong_image", "wrong_image_attention_only", "wrong_image_feedforward_only", "wrong_image_identity"),
}


def _require(test, message):
    if not test:
        raise ValueError(message)


def layout_from_panel(data):
    """Private in-memory adapter for distributed_refcoco.panel. No text or pixel access.

    Indices refer to *positions* in the paired manifest. Keep this numeric
    layout with the private receipts. Its group order must match the driver.
    """
    rows, indices, _, groups = data
    return dict(indices=list(indices), pairs=[len(rows[i]["pairs"]) for i in indices],
                groups=np.asarray(groups).tolist())


def _schedule(layout):
    _require(set(layout) == {"indices", "pairs", "groups"}, "Expected only numeric panel layout")
    idx, pairs, groups = (layout[k] for k in ("indices", "pairs", "groups"))
    _require(len(idx) == len(pairs) == len(groups) >= 4 and all(
        type(x) is int and x >= 0 for values in (idx, pairs, groups) for x in values
    ), "Malformed numeric panel layout")
    _require(idx == sorted(set(idx)) and min(pairs) > 0 and sorted(set(groups)) == list(range(len(set(groups)))),
             "Duplicate photo, missing pairs or noncanonical donor groups")
    counts = np.bincount(groups)
    _require(max(counts) <= 3 and sum(counts == 3) <= 1, "Invalid donor group sizes")
    # _parts uses pair-count lengths and positions only, never the expressions.
    return {i: {"pairs": range(n)} for i, n in zip(idx, pairs, strict=True)}, idx, None, np.asarray(groups)


def _validate(values, tag):
    _require(np.isfinite(values).all(), "Nonfinite paired result")
    binary = values[..., [0, 1, 3, 4, 5, 6]]
    _require(np.isin(binary, (0, .5, 1)).all() and (values[..., 0] <= values[..., 1]).all()
             and ((values[..., 1] + values[..., 4:7].sum(-1)) == 1).all(), "Invalid binary pair means")
    correct, valid, iou = (values[..., j] for j in range(3))
    _require(((iou >= .5*correct) & (iou <= .5*(correct+valid)+1e-12)).all(), "Impossible IoU or accuracy")
    for a, b in paths.invariants(NAMES, tag.endswith("-B")):
        _require(np.array_equal(values[:, NAMES.index(a)], values[:, NAMES.index(b)]),
                 "Pathway invariant failed")


def _shadow_rows(path, binding):
    """Independent check of the driver's private first-pair sidecar."""
    record = driver._read(path)
    _require(isinstance(record, dict) and set(record) == {"sha256", "pairs"}, "Unexpected shadow fields")
    pairs = record["pairs"]
    _require(isinstance(pairs, dict) and set(pairs) == {"matched", "swapped"}
             and record["sha256"] == driver.fingerprint([binding, pairs]), "Invalid shadow binding")
    for rows in pairs.values():
        _require(isinstance(rows, list) and len(rows) == 2, "Missing shadow recipient")
        for r in rows:
            _require(isinstance(r, dict) and set(r) == {"tokens", "box", "correct", "abs_iou"}
                     and all(type(r[k]) is bool for k in ("tokens", "box", "correct"))
                     and type(r["abs_iou"]) in (int, float) and 0 <= r["abs_iou"] <= 1
                     and (not r["box"] or r["tokens"])
                     and (r["box"] or not r["abs_iou"]) and (not r["correct"] or r["abs_iou"] > 0),
                     "Invalid scalar disagreement")
    return pairs


def _shadow_totals(shards):
    _require(len(shards) == 4, "Expected four independent shadow pairs")
    return {name: dict(recipients=8, **{
        field: sum(row[field] for shard in shards for row in shard[name])
        for field in ("tokens", "box", "correct", "abs_iou")})
        for name in ("matched", "swapped")}


def _read_tag(root, reg, tag, schedule):
    rows, indices, _, _ = schedule
    _require({p.name for p in (root/tag).glob("rank-*")} == {f"rank-{r}" for r in range(4)},
             "Incomplete or unexpected rank set")
    aggregated = {i: [] for i in indices}
    copies, shadows = 0, []
    for rank in range(4):
        parts = driver._parts(root, reg, tag, rank, schedule)
        first, anchor, _ = parts[0]
        expected = {first.with_suffix(".shadow")} if reg.get("scalar_shadow") else set()
        _require(set(first.parent.glob("*.shadow")) == expected and not any(first.parent.glob("*.details")),
                 "Missing or unexpected pathway sidecar")
        if expected:
            shadows.append(_shadow_rows(first.with_suffix(".shadow"), anchor))
        for j, (path, binding, tasks) in enumerate(parts):
            v, reuse = driver._part(path, binding, (len(tasks), len(NAMES), len(paths.METRICS)))
            if reuse:
                _require(j > 0 and reg["decoder"] == "batched", "No initial control check")
                copies += 2 * len(tasks) * len(driver.REPEAT)
            _validate(v, tag)
            for (i, k), pair in zip(tasks, v, strict=True):
                _require(len(aggregated[i]) == k, "Duplicate or reordered pair")
                aggregated[i].append(pair)
    _require(all(len(aggregated[i]) == len(rows[i]["pairs"]) for i in indices), "Incomplete pairs")
    means = np.stack([np.mean(aggregated[i], axis=0) for i in indices])
    return means, copies, _shadow_totals(shadows) if shadows else None


def read_runs(roots, layout):
    """Pool only complete, disjoint checkpoint tags from identical designs."""
    numeric = {k: v for k, v in layout.items() if k != "commitment"}
    schedule = _schedule(numeric)
    scores, originals, design, copies = {}, [], None, 0
    roots = list(map(Path, roots))
    registrations = [driver._read(root/"registration.json") for root in roots]
    shadows, checkpoints = {}, set()
    if "commitment" in layout or any(k in r for r in registrations for k in layout_check.FLAGS):
        _require(layout.get("commitment") == layout_check.binding(numeric, registrations),
                 "Rebuild the private layout against these registrations")
    for root, reg in zip(roots, registrations, strict=True):
        report = driver._read(root/"report.json")
        tags = reg["tags"]
        _require(report["status"] == "diagnostic", "Expected diagnostic score report")
        this = layout_check.design(reg)
        _require(design is None or design == this, "Incompatible registrations")
        design = this
        _require(tags and len(set(tags)) == len(tags) and set(tags) <= set(TAGS)
                 and set(tags) == set(reg["checkpoints"]) == set(report["means"])
                 and ("parallel_score" not in this or set(tags) == set(reg.get("specs", {})))
                 and not set(tags).intersection(scores), "Missing, unknown or duplicate checkpoint")
        checkpoints.update(reg["checkpoints"].values())
        _require(len(checkpoints) == len(scores) + len(tags), "Checkpoint reused across tags")
        _require(reg["images"] == len(layout["indices"]) and reg["pairs"] == sum(layout["pairs"])
                 and reg["limit"] in (None, reg["images"]) and type(reg["batch_size"]) is int
                 and reg["batch_size"] > 0, "Wrong panel denominators")
        _require(reg["limit"] is not None or min(np.bincount(schedule[-1])) >= 2, "Incomplete donor groups")
        _require(report["registration_sha256"] == driver.fingerprint(reg)
                 and report["checkpoints"] == reg["checkpoints"]
                 and all(report[k] == reg[k] for k in ("study", "split", "limit", "update", "budget", "images",
                                                       "pairs", "audit"))
                 and report["bootstrap"] == dict(unit="donor_group", clusters=len(set(layout["groups"])),
                                                 draws=DRAWS, seed=SEED), "Wrong score receipt")
        reused = 0
        _require(("scalar_shadow" in report) == reg.get("scalar_shadow", False), "Wrong shadow protocol")
        if reg.get("scalar_shadow"):
            _require(isinstance(report["scalar_shadow"], dict) and set(report["scalar_shadow"]) == set(tags),
                     "Wrong shadow tags")
        for tag in tags:
            values, n, totals = _read_tag(root, reg, tag, schedule)
            if totals is not None:
                _require(driver.fingerprint(totals) == driver.fingerprint(report["scalar_shadow"][tag]),
                         "Scalar shadow totals disagree")
                shadows[tag] = totals
            reused += n
            means = report["means"][tag]
            _require(set(means) == set(NAMES), "Missing conditions")
            baseline = [[means[name][k] for k in paths.METRICS] for name in NAMES]
            _require(np.allclose(values.mean(0), baseline, rtol=0, atol=1e-12), "Score mean disagreement")
            scores[tag] = values[:, :, COLUMNS]
        total = 2*reg["pairs"]*len(NAMES)*len(tags)
        _require((report["recipients"], report["outcomes"], report["invariant_copies"], report["decodes"])
                 == (2*reg["pairs"], total, reused, total-reused), "Wrong coverage or reuse counts")
        _require(all(f"{tag}/matched-{name}" in report["contrasts"] for tag in tags
                     for name in NAMES if name != "matched"), "Missing original accuracy contrasts")
        originals.append(report["contrasts"])
        copies += reused
    _require(design is not None, "Need at least one completed run")
    return scores, dict(design, shadows=shadows), originals, copies


def _bootstrap(values, groups, draws=DRAWS):
    """PCG64(42) shared draws across every seed, arm, condition and endpoint.

    The resampling unit is an entire linked wrong-image group. If restricted,
    keep all selected recipients of each group. Recompute the denominator for
    each draw to preserve photo weighting even with a triple or singletons.
    """
    groups = np.asarray(groups)
    _require(groups.shape == (len(values),) and groups.dtype.kind in "iu"
             and np.array_equal(np.unique(groups), np.arange(len(set(groups)))), "Invalid clusters")
    sizes = np.bincount(groups)
    n = len(sizes)
    totals = np.zeros((n, values.shape[1]))
    np.add.at(totals, groups, values)
    rng = np.random.Generator(np.random.PCG64(SEED))
    out = np.empty((draws, values.shape[1]))
    for start in range(0, draws, 200):
        r = min(200, draws-start)
        slots = rng.integers(n, size=(r, n)) + n*np.arange(r)[:, None]
        weights = np.bincount(slots.ravel(), minlength=r*n).reshape(r, n)
        out[start:start+r] = (weights @ totals) / (weights @ sizes)[:, None]
    return out


def comparisons():
    """Coefficients apply to both within-model effects and D minus B interactions."""
    effects = {}
    for source, (both, attention, ff, identity) in SOURCES.items():
        for a, b in ((both, ff), (both, attention), (attention, ff), (attention, identity), (ff, identity)):
            effects[f"{a}-{b}"] = {a: 1, b: -1}
        effects[source+"_residual_interaction"] = {both: 1, attention: -1, ff: -1, identity: 1}
        if source != "own":
            for a, b in zip(SOURCES["own"], SOURCES[source], strict=True):
                effects[f"{a}-{b}"] = {a: 1, b: -1}
            effects[source+"_ff_interaction"] = {"matched": 1, both: -1, "attention_only": -1, attention: 1}
    for a, b in (("matched", "no_media"), ("matched", "text_only"), ("no_media", "text_only"),
                 ("feedforward_only", "no_media"), ("matched", "sham")):
        effects[f"{a}-{b}"] = {a: 1, b: -1}
    return effects


def _estimands(tags):
    terms = {k: {k: 1} for k in NAMES}
    terms.update(comparisons())
    for seed in (42, 43):
        for arm, model in (("B", {"B": 1}), ("D", {"D": 1}), ("D-B", {"D": 1, "B": -1})):
            if not all(f"{seed}-{a}" in tags for a in model):
                continue
            for label, expr in terms.items():
                indices = [(tags.index(f"{seed}-{a}")*len(NAMES)+NAMES.index(k), outer*inner)
                           for a, outer in model.items() for k, inner in expr.items()]
                yield seed, arm, label, indices


def analyze(scores, groups, *, pairs, split, limit, update):
    """Compute a single joint band, including all endpoints and both seeds.

    The common 95th percentile of maximum absolute centered deviations divided
    by each estimate's bootstrap SD is used for simultaneous intervals. This
    is a descriptive bootstrap approximation, not an exact familywise test.
    Do not shrink the advertised family when checkpoints are unavailable.
    """
    tags = [tag for tag in TAGS if tag in scores]
    n = len(groups)
    _require(tags and len(tags) == len(scores) and n > 0 and type(pairs) is int and pairs >= n
             and split in ("development", "engineering") and limit in (None, n)
             and type(update) is int and update > 0, "Invalid pathway design")
    for tag in tags:
        v = np.asarray(scores[tag])
        _require(v.shape == (n, len(NAMES), 4) and np.isfinite(v).all()
                 and ((0 <= v[:, :, :3]) & (v[:, :, :3] <= 1)).all(), "Invalid per-photo scores")
    values = np.concatenate([scores[k] for k in tags], axis=1)*SCALE
    samples = _bootstrap(values.reshape(n, -1), groups).reshape(DRAWS, -1, 4)
    clusters = len(set(groups))
    complete = len(tags) == len(TAGS)
    rows = []
    maxima = np.zeros(DRAWS)
    supported = 0
    for seed, arm, label, indices in _estimands(tags):
        observed = sum(sign*values[:, i, :] for i, sign in indices)
        replicate = sum(sign*samples[:, i, :] for i, sign in indices)
        estimate = observed.mean(0)
        limits = np.quantile(replicate, [.025, .975], axis=0, method="linear")
        sd = replicate.std(axis=0, ddof=1)
        for j, metric in enumerate(METRICS):
            level = arm != "D-B" and label in NAMES
            unit = ("percent" if level else "pp") if metric in ("accuracy", "valid") else (
                "nats" if metric == "margin" else "IoU")
            x = observed[:, j]
            active = int(np.count_nonzero(np.abs(np.bincount(groups, weights=x)) > 1e-12))
            status = ("single_group" if clusters < 2 else "constant" if np.ptp(replicate[:, j]) <= 1e-12
                      else "one_nonzero_group" if active < 2 else "supported")
            available = status == "supported"
            if available:
                maxima = np.maximum(maxima, np.abs(replicate[:, j]-estimate[j])/sd[j])
                supported += 1
            rows.append(dict(seed=seed, arm=arm, term=label, metric=metric, unit=unit, support=status,
                             photos=n, active_groups=active, positive_photos=int((x > 1e-12).sum()),
                             negative_photos=int((x < -1e-12).sum()), estimate=float(estimate[j]),
                             bootstrap_sd=float(sd[j]) if available else None,
                             low=float(limits[0, j]) if available else None,
                             high=float(limits[1, j]) if available else None, sim_low=None, sim_high=None))
    critical = float(np.quantile(maxima, .95, method="higher")) if complete and supported else None
    if critical is not None:
        for row in rows:
            if row["bootstrap_sd"] is not None:
                half = critical*row["bootstrap_sd"]
                row["sim_low"] = row["estimate"] - half
                row["sim_high"] = row["estimate"] + half
    return dict(study="pathways", split=split, restricted=limit is not None, limit=limit, partial=not complete,
                available=tags, missing=[k for k in TAGS if k not in tags], update=update, budget=72,
                images=n, pairs=pairs, recipients=2*pairs, groups=clusters,
                method=dict(primary="free_accuracy_iou_0.5", draws=DRAWS, seed=SEED, sampler="PCG64",
                            unit="whole_donor_group", weighting="equal_photo_after_pair_and_recipient_means",
                            nominal="percentile_95_linear", simultaneous="max_abs_standardized_deviation_95",
                            family="all supported levels, contrasts, metrics and seeds at this update",
                            columns=len(rows), supported=supported, critical=critical,
                            inference="diagnostic", intervals_for_constant_or_single_support=False,
                            definitions=dict(
                                residual_interaction="both - attention_only - feedforward_only + identity",
                                ff_interaction="(matched - perturbed) - (attention_only - perturbed_attention_only)",
                                between="D minus B within seed, including differences of paired contrasts",
                                margin="true minus paired foil box log probability, summed nats",
                                active_groups="donor groups with nonzero signed total",
                                status="single_group, constant or one_nonzero_group suppresses both intervals",
                                point="effect over all selected photos, including unchanged photos")),
                rows=rows)


def collect(roots, layout, *, require_complete=False):
    """Read complete score receipts. A missing checkpoint is distinct from a broken shard."""
    scores, reg, originals, copies = read_runs(roots, layout)
    _require(not require_complete or set(scores) == set(TAGS), "Require B and D at both seeds")
    report = analyze(scores, layout["groups"], pairs=reg["pairs"], update=reg["update"],
                     split=reg["split"], limit=reg["limit"])
    by_key = {(r["seed"], r["arm"], r["term"]): r for r in report["rows"] if r["metric"] == "accuracy"}
    for previous in originals:
        for (seed, arm, term), row in by_key.items():
            key = f"{seed}/D-B/{term}" if arm == "D-B" else f"{seed}-{arm}/{term}"
            if key not in previous:
                continue
            prior = previous[key]
            _require(abs(prior["delta_pp"]-row["estimate"]) < 1e-10, "Driver point estimate mismatch")
            if row["low"] is not None:
                _require(np.allclose(prior["ci95_pp"], [row["low"], row["high"]], rtol=0, atol=1e-10),
                         "Inconsistent donor-cluster intervals")
    outcomes = report["recipients"]*len(scores)*len(NAMES)
    report.update(outcomes=outcomes, decodes=outcomes-copies, invariant_copies=copies)
    if "parallel_score" in reg:
        report["execution"] = {name: reg[name] for name in layout_check.FLAGS}
    if reg["shadows"]:
        # Publish aggregate counts only. Scalar checks are diagnostic and
        # never replace the batched endpoint or enter its bootstrap.
        report["shadow_disagreements"] = {
            tag: {name: dict(recipients=v["recipients"], token_mismatches=v["tokens"],
                             box_mismatches=v["box"], correctness_mismatches=v["correct"],
                             mean_abs_iou=v["abs_iou"]/v["recipients"]) for name, v in totals.items()}
            for tag, totals in reg["shadows"].items()}
    return report


def _header(fig, report, title):
    fig.set_facecolor("#f7f8f5")
    status = ["RESTRICTED" if report["restricted"] else "FULL PANEL"]
    if report["partial"]:
        status.append("PARTIAL CHECKPOINTS")
    status.append(report["split"].upper())
    fig.text(.035, .95, "   /   ".join(status), color="#a34522", weight="bold", fontsize=10)
    fig.text(.035, .889, title, fontsize=21, color="#142e43", weight="bold")
    fig.text(.035, .85, f'Frozen K72   /   update {report["update"]:,}   /   {report["images"]:,} photos   /   '
             f'{report["pairs"]:,} expression pairs   /   {report["groups"]:,} donor groups   /   '
             'B image-only selector   /   D question-aware selector', fontsize=11, color="#3c5462")


def _matrix(report, lookup):
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.figure import Figure

    fig = Figure(figsize=(15, 9))
    _header(fig, report, "Free localization and reference margins across all 15 conditions")
    conditions = [name for source in SOURCES.values() for name in source] + ["no_media", "text_only", "sham"]
    labels = [f"{s}  /  {block}" for s in ("Own", "Swapped", "Wrong image")
              for block in ("both", "attention only", "FF only", "identity")]
    labels += ["No media, marker kept", "Text only, no marker", "Same-image sham"]
    titles = ("Accuracy at IoU ≥ 0.5 (%)", "Mean IoU", "Valid boxes (%)", "True − foil (nats)")
    for j, (metric, title) in enumerate(zip(METRICS, titles, strict=True)):
        ax = fig.add_axes([.21+.19*j, .144, .174, .637])
        grid = np.full((len(conditions), 4), np.nan)
        for k, tag in enumerate(TAGS):
            for i, condition in enumerate(conditions):
                entry = lookup.get((int(tag[:2]), tag[-1], condition, metric))
                if entry:
                    grid[i, k] = entry["estimate"]
        limit = max(1e-9, float(np.nanmax(abs(grid))))
        signed = metric == "margin"
        cmap = LinearSegmentedColormap.from_list("scale", (["#a34c23"] if signed else [])+["#edf4f3", "#106868"])
        cmap = cmap.with_extremes(bad="#e1e5e5")
        norm = Normalize(-limit if signed else 0, limit)
        ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto")
        for (i, k), value in np.ndenumerate(grid):
            label = "—" if np.isnan(value) else f"{value:.{3 if metric == 'iou' else 2}f}"
            ax.text(k, i, label, ha="center", va="center", fontsize=9,
                    color="white" if abs(value) > .68*limit else "#172f40")
        for boundary in (3.5, 7.5, 11.5):
            ax.axhline(boundary, color="white", lw=2.5)
        ax.set_title(title, fontsize=11, weight="bold", pad=26)
        ax.set_xticks(range(4), ["B 42", "D 42", "B 43", "D 43"], fontsize=10)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(labels)), labels if j == 0 else [], fontsize=10)
        ax.tick_params(length=0, pad=6)
        ax.spines[:].set_visible(False)
    fig.text(.035, .076, "Each photo has equal weight. Invalid boxes score zero IoU. FF = feed-forward residual. "
             "Identity bypasses both residuals and keeps the marker.", fontsize=10)
    fig.text(.035, .044, "Color scales are separate for each metric. Dashes indicate missing checkpoints. "
             "The margin is teacher-forced and does not measure free decoding.", fontsize=10)
    return fig


WITHIN = (
    ("matched-feedforward_only", "Both − FF only"),
    ("matched-attention_only", "Both − attention only"),
    ("attention_only-feedforward_only", "Attention only − FF only"),
    ("attention_only-identity", "Attention only − identity"),
    ("feedforward_only-identity", "FF only − identity"),
    ("own_residual_interaction", "Attention × FF"),
    ("matched-swapped", "Own − swapped sites"),
    ("matched-wrong_image", "Own − wrong image"),
    ("matched-no_media", "Own − no media"),
    ("no_media-text_only", "Marker kept − removed"),
    ("matched-sham", "Own − sham"),
)
BETWEEN = (
    ("matched", "Both residuals"),
    ("attention_only", "Attention only"),
    ("feedforward_only", "FF only"),
    ("identity", "Identity"),
    ("wrong_image", "Wrong image"),
    ("swapped", "Swapped sites"),
    ("no_media", "No media"),
    ("text_only", "Marker removed"),
    ("matched-feedforward_only", "Δ  Both − FF only"),
    ("attention_only-feedforward_only", "Δ  Attention only − FF only"),
    ("matched-swapped", "Δ  Own − swapped sites"),
    ("matched-wrong_image", "Δ  Own − wrong image"),
    ("own_residual_interaction", "Δ  Attention × FF"),
)


def _forest(report, lookup, between):
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    fig = Figure(figsize=(16, 9))
    title = "D − B across conditions and paired effects" if between else "Which pathway changes free accuracy?"
    _header(fig, report, title)
    terms = BETWEEN if between else WITHIN
    titles = ("Accuracy (pp)", "Mean IoU", "Validity (pp)", "Margin (nats)") if between else (
        "Seed 42", "Seed 43")
    legend = ("Seed 42", "Seed 43") if between else ("B image-only", "D question-aware")
    colors = ("#126d72", "#b04422")
    axes = []
    for j, title in enumerate(titles):
        ax = fig.add_axes([.227 + .746*j/len(titles), .185, .746/len(titles)-.021, .578])
        axes.append(ax)
        ax.set_title(title, fontsize=12, weight="bold", pad=11)
        ax.axvline(0, lw=1, color="#83949f")
        ax.set_facecolor("#ffffff")
        for i, (term, _) in enumerate(terms):
            if i % 2 == 0:
                ax.axhspan(i-.5, i+.5, color="#e6ecee", alpha=.55, zorder=-1)
            for k, color in enumerate(colors):
                key = (42+k, "D-B", term, METRICS[j]) if between else (42+j, ("B", "D")[k], term, "accuracy")
                r = lookup.get(key)
                if not r:
                    continue
                y = i + (k-.5)*.34
                if r["sim_low"] is not None:
                    ax.hlines(y, r["sim_low"], r["sim_high"], color=color, lw=1.3, alpha=.7)
                if r["low"] is not None:
                    ax.hlines(y, r["low"], r["high"], color=color, lw=3.5)
                ax.plot(r["estimate"], y, marker="o", ms=5, mec=color,
                        mfc=color if r["low"] is not None else "white")
        ax.set_ylim(len(terms)-.5, -.5)
        ax.set_yticks(range(len(terms)), [t[1] for t in terms] if j == 0 else [], fontsize=10)
        ax.tick_params(axis="y", length=0, pad=8)
        ax.tick_params(axis="x", labelsize=9, color="#a3b6c2")
        ax.locator_params(axis="x", nbins=5)
        ax.spines[:].set_visible(False)
    if not between:
        low, high = min(a.get_xlim()[0] for a in axes), max(a.get_xlim()[1] for a in axes)
        for ax in axes:
            ax.set_xlim(low, high)
            ax.set_xlabel("Change in accuracy at IoU ≥ 0.5 (pp)")
    handles = [Line2D([], [], color=color, marker="o", lw=0, label=label)
               for color, label in zip(colors, legend, strict=True)]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.02, .809), frameon=False, ncol=2)
    intervals = ("Thin lines show simultaneous 95% bands." if report["method"]["critical"] is not None
                 else "Simultaneous bands unavailable for partial or unsupported evidence.")
    fig.text(.035, .073, "Thick lines show nominal 95% intervals. "+intervals+
             " Open circles lack support for an interval. Missing arms are blank.", fontsize=10)
    note = "Δ rows compare the indicated within-model change in D versus B. " if between else ""
    fig.text(.035, .039, note+"Attention × FF = both − attention only − FF only + identity. "
             "Shared resampling uses 20,000 donor-group draws.", fontsize=10)
    return fig


def publish(report, output):
    """Produce only aggregate tables, numeric summary and a PDF with matching PNGs."""
    from matplotlib.backends.backend_pdf import PdfPages

    output = Path(output)
    _require(not output.exists() and not output.is_symlink(), "Require a new aggregate directory")
    lookup = {(r["seed"], r["arm"], r["term"], r["metric"]): r for r in report["rows"]}
    keys = ("images", "pairs", "groups", "update", "budget", "restricted", "partial", "split")
    base = {k: report[k] for k in keys}
    summary = {f"pathways/{k}": int(v) for k, v in base.items() if k != "split"}
    for r in report["rows"]:
        if r["metric"] == "accuracy" and r["term"] in ("matched", "matched-feedforward_only",
                                                       "attention_only-feedforward_only", "matched-wrong_image"):
            key = f'pathways/{r["seed"]}/{r["arm"]}/{r["term"]}'
            summary[key+"_"+r["unit"]] = r["estimate"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp)
        for name, obj in (("report", report), ("wandb_summary", summary)):
            (folder/f"{name}.json").write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")
        with (folder/"estimates.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[*base, *report["rows"][0]], lineterminator="\n")
            writer.writeheader()
            writer.writerows({**base, **r} for r in report["rows"])
        panels = ["conditions", "within"]
        if any(k[1] == "D-B" for k in lookup):
            panels.append("between")
        with PdfPages(folder/"pathways.pdf", metadata={"Title": "Frozen RefCOCO visual pathway diagnostics",
                                                       "CreationDate": None, "ModDate": None}) as pdf:
            for panel in panels:
                fig = _matrix(report, lookup) if panel == "conditions" else _forest(report, lookup, panel == "between")
                fig.savefig(folder/f"{panel}.png", dpi=150)
                pdf.savefig(fig)
                fig.clear()
        folder.rename(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--layout", type=Path, required=True, help="Private layout from tools.refcoco_pathway_layout")
    parser.add_argument("--require-complete", action="store_true", help="Require B and D at both seeds")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if any(args.output.resolve().is_relative_to(root.resolve()) for root in args.runs):
        parser.error("Keep aggregates outside private score roots")
    report = collect(args.runs, driver._read(args.layout), require_complete=args.require_complete)
    publish(report, args.output)
    print(json.dumps({k: report[k] for k in ("images", "pairs", "groups", "partial", "restricted")}))


if __name__ == "__main__":
    main()
