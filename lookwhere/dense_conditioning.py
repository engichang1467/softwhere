"""Fixed-D2 image/layout pairing on four archived K=72 calibration runs.

Consumes only training-split aggregates and private rank shards. Never construct
a model, deserialize checkpoints, request images or fall back to inference.
"""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .dense_analysis import _donor_groups, _fallback_counts, _validate, joined_groups
from .dense_audit import digest
from .dense_batches import pair_donors, train_order
from .dense_overlap import load_overlap
from .dense_parity import _read
from .dense_pilot import _membership, pilot_splits
from .dense_protocol import ADE_GROUPS_SHA256
from .dense_sensitivity import _match
from .dense_stats import _bootstrap_scores, _group_totals, _score, miou
from .dense_verify import _check_cell, _distinct_runs, _fit_cursor, _receipt


# PR #44 readout/quality.json on the immutable figure commit b5f448f.
MANIFEST_SHA256 = "d483ecb4587cb73755d6e8422acf77f8a1b5785210ad0929e5c47d99eea7ea42"
READOUTS = ("shared", "dense")
ARMS = ("soft_own", "soft_donor", "matched_own", "matched_donor")
CONTRASTS = ("soft_gain", "matched_gain", "interaction", "own_gap", "donor_gap")


def _policies(seed):
    soft = f"t2{seed}_d2"
    return {"native": (soft, "lookwhere_nms"),
            "common": ("common_" + soft, "common_lookwhere_d2"),
            "raw": ("raw_" + soft, "raw_lookwhere_d2")}


def _inventory(groups, seed, pinned):
    """Rebuild both parts of the original donor digest before any ID sorting."""
    train = [SimpleNamespace(id=r["id"]) for r in groups["train"]]
    fit, evaluation, strata = pilot_splits(train, groups, seed)
    fit = train_order(fit, seed)
    donors = {row.id: rows[j].id for rows in (fit, evaluation)
              for row, j in zip(rows, pair_donors(rows, strata, seed), strict=True)}
    ids = [row.id for row in evaluation]
    if (digest(donors) != pinned["donor_sha256"] or digest(ids) != pinned["evaluation_order_sha256"]
            or digest([r.id for r in fit]) != pinned["training_order_sha256"]):
        raise ValueError("Donor map or original record order changed")
    return ids, {k: donors[k] for k in ids}, {k: strata[k][1] for k in ids}


def _clusters(ids, donors, scenes):
    cycles = _donor_groups(ids, donors, set(), set())
    if (set(scenes) != set(ids) or any(not scenes[k] or scenes[k] == scenes[donors[k]] for k in ids)):
        raise ValueError("Missing or same-scene donor")
    groups = joined_groups([scenes[k] for k in ids], cycles)
    sizes = np.unique(groups, return_counts=True)[1]
    counts = np.unique(cycles, return_counts=True)[1]
    return groups, dict(units=len(sizes), largest=int(sizes.max()), scenes=len(set(scenes.values())),
                        pairs=int((counts == 2).sum()), triples=int((counts == 3).sum()),
                        component_sizes={str(n): int((sizes == n).sum()) for n in np.unique(sizes)})


def _read_arm(root, pin, config, coverage_sha):
    """Authenticate files against external pins before consuming the counts."""
    _receipt(root)
    _fit_cursor(root, 0)
    receipt = _read(root / "complete.json")
    reports = _read(root / "scoring.json")
    report = reports["72"]
    with (root / "readout.pt").open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if (receipt != pin["receipt"] or receipt["identity"] != digest(config)
            or _read(root / "metrics.json")["wandb_id"] != pin["run"]
            or config["commit"] != pin["commit"] or sha != receipt["readout_sha256"]
            or digest(reports) != receipt["scoring_sha256"]
            or report != _read(root / "k72-report.json") or digest(report["coverage"]) != coverage_sha
            or report["shard_sha256"] != pin["shard_sha256"]
            or report["predictions_sha256"] != pin["predictions_sha256"]):
        raise ValueError("Archived calibration differs from the pinned run")
    return _check_cell(root, config, digest([config, sha]), 72, report), report


def _layouts(names, sites, permutation, seed):
    """Verify the directed assignment, including the orientation of the odd cycle."""
    grid = sites[:, names.index("grid")]
    if not np.all(grid == grid[:1]):
        raise ValueError("Grid layout changed between images")
    checks = {}
    for name in names:
        if not name.endswith("_reassigned"):
            continue
        own = name.removesuffix("_reassigned")
        if not np.array_equal(sites[:, names.index(own)][permutation], sites[:, names.index(name)]):
            raise ValueError(f"Incorrect ordered donor sites for {name}")
    for sources in _policies(seed).values():
        for source in sources:
            a = sites[:, names.index(source)]
            b = sites[:, names.index(source + "_reassigned")]
            if _fallback_counts(a).any():
                raise ValueError(f"Unexpected D2 fallback at 72 sites for {source}")
            present = np.zeros((len(a), 37**2), dtype=bool)
            rows = np.arange(len(a))[:, None]
            present[rows, a] = True
            hits = present[rows, b].sum(axis=1)
            checks[source] = dict(mean_shared_sites=float(hits.mean()),
                                  shared_sites_p10_p50_p90=np.quantile(hits, [.1, .5, .9]).tolist(),
                                  identical_sets=int((hits == 72).sum()),
                                  identical_orders=int((a == b).all(axis=1).sum()))
    return checks


def _differences(scores):
    """All columns in percentage points, preserving pairing in the interaction."""
    s, sd, l, ld = np.moveaxis(scores, -1, 0)
    return np.stack([s - sd, l - ld, (s - sd) - (l - ld), s - l, sd - ld], axis=-1)


def _paired(panel, groups, draws):
    """[image, quartet, arm, 2, class] counts already validated across readouts."""
    n, quartets, width, _, classes = panel.shape
    if width != 4 or groups is None:
        raise ValueError("Expected complete grouped quartets")
    totals = _group_totals(panel.reshape(n, -1, 2, classes), groups)
    scores = 100 * _score(totals.sum(axis=0)).reshape(quartets, 4)
    samples = _bootstrap_scores(totals, draws, seed=42, chunk_size=128)
    estimates = _differences(scores)
    low, high = np.quantile(_differences(100 * samples.reshape(draws, quartets, 4)),
                            [.025, .975], axis=0)
    if not np.isfinite([estimates, low, high]).all():
        raise ValueError("Nonfinite paired estimates")
    results = []
    for i in range(quartets):
        ci = {key: dict(gain_pp=float(estimates[i, j]), ci_low_pp=float(low[i, j]),
                        ci_high_pp=float(high[i, j])) for j, key in enumerate(CONTRASTS)}
        results.append(dict(miou_pct=dict(zip(ARMS, scores[i].tolist(), strict=True)), contrasts_pp=ci))
    return results


def _combine(first, second, pinned):
    ids, names, a, sites, pixels = _validate(first, pinned["candidate"])
    other, policies, b, selected, valid = _validate(second, pinned["candidate"])
    if (not np.array_equal(ids, other) or names != policies or not np.array_equal(pixels, valid)
            or not np.array_equal(sites, selected) or int(pixels.sum()) != pinned["valid_pixels"]
            or first["selection_sha256"] != pinned["selection_sha256"]
            or set(names) != set(pinned["miou_pct"])):
        raise ValueError("Mismatched readout inputs or sites")
    for j, name in enumerate(names):
        for arm, data in zip(READOUTS, (a, b), strict=True):
            if not np.isclose(100 * miou(data[:, j]), pinned["miou_pct"][name][arm], rtol=0, atol=1e-9):
                raise ValueError("Archived mIoU differs from counts")
            if name.endswith("_reassigned"):
                own = names.index(name.removesuffix("_reassigned"))
                same = (sites[:, own] == sites[:, j]).all(axis=1)
                if not np.array_equal(data[same, j], data[same, own]):
                    raise ValueError("Identical ordered layouts gave different pixel counts")
    return ids, names, (a, b), sites, pixels


def _analyze(shared, dense, groups, seed, pin):
    _distinct_runs(shared, dense)
    configs = [_read(path / "run.json") for path in (shared, dense)]
    provenance = pin["provenance"]
    _match(*configs, provenance["dense"]["commit"], _membership(groups))
    if configs[0]["seed"] != seed or pin["seed"] != seed or pin["candidate"] != f"t2{seed}_d2":
        raise ValueError("Wrong seed or head")
    expected, donors, scenes = _inventory(groups, seed, pin)
    merged, reports = zip(*[_read_arm(root, provenance[arm], cfg, pin["coverage_sha256"])
                            for arm, root, cfg in zip(READOUTS, (shared, dense), configs, strict=True)],
                          strict=True)
    ids, names, counts, sites, pixels = _combine(*merged, pin)
    if ids.tolist() != expected:
        raise ValueError("Recipient order differs from reconstructed order")
    index = {k: i for i, k in enumerate(ids)}
    layout = _layouts(names, sites, [index[donors[k]] for k in ids], seed)
    order = np.argsort(ids)
    units, clusters = _clusters(ids[order], donors, scenes)
    methods = _policies(seed)
    panel, keys = [], []
    for arm, data in zip(READOUTS, counts, strict=True):
        for family, sources in methods.items():
            columns = [names.index(m + suffix) for m in sources for suffix in ("", "_reassigned")]
            panel.append(data[order[:, None], columns])
            keys.append((arm, family))
    results = {a: {} for a in READOUTS}
    estimates = _paired(np.stack(panel, axis=1), units, draws=20_000)
    for (arm, family), row in zip(keys, estimates, strict=True):
        results[arm][family] = row
    # Cross-check the common-allocation intervals against the
    # prior distance analysis using the same linked resampling units.
    for arm, report in zip(READOUTS, reports, strict=True):
        prior = report["analysis"]["splits"]["calibration"]["diagnostics"]
        if prior["bootstrap"]["units"] != clusters["units"]:
            raise ValueError("Component count disagrees with calibration")
        for family in ("common", "raw"):
            for key, source in (("soft_gain", f"t2{seed}"), ("matched_gain", "lookwhere")):
                now = results[arm][family]["contrasts_pp"][key]
                old = prior[family][source]["d2"]
                if any(not np.isclose(value, old[k], rtol=0, atol=1e-9) for k, value in now.items()):
                    raise ValueError("Inconsistent D2 resampling or signs")
    coverage = reports[0]["coverage"]
    scope = {k: coverage[k] for k in ("eligible_images", "components", "crowded_images", "crowded_components")}
    scope["methods"] = {m + suffix: coverage["methods"][m + suffix]
                        for m in methods["native"] for suffix in ("", "_reassigned")}
    return dict(seed=seed, images=len(ids), valid_pixels=int(pixels.sum()), clusters=clusters,
                donor_sha256=pin["donor_sha256"], selection_sha256=pin["selection_sha256"],
                evaluation_order_sha256=pin["evaluation_order_sha256"], policies=methods,
                provenance=provenance, layout=layout, grid_invariant=True, results=results,
                descriptive_coverage=scope)


def decision(seeds):
    if (set(seeds) != {42, 43} or any(v["seed"] != k for k, v in seeds.items())
            or any(set(v["results"]) != set(READOUTS) for v in seeds.values())):
        raise ValueError("Require both seeds and both readouts")
    bounds = [v["results"][a]["native"]["contrasts_pp"][key]["ci_low_pp"]
              for v in seeds.values() for a in READOUTS for key in ("soft_gain", "interaction")]
    if not np.isfinite(bounds).all():
        raise ValueError("Nonfinite lower bound")
    positive = int(np.count_nonzero(np.asarray(bounds) > 0))
    return dict(positive=positive, required=len(bounds), advance=positive == len(bounds))


def analyze(shared, dense, groups, manifest):
    payload = manifest.read_bytes()
    if hashlib.sha256(payload).hexdigest() != MANIFEST_SHA256 or digest(groups) != ADE_GROUPS_SHA256:
        raise ValueError("Unexpected release manifest or ADE group audit")
    pins = json.loads(payload)["seeds"]
    seeds = {s: _analyze(left, right, groups, s, pins[str(s)])
             for s, left, right in zip((42, 43), shared, dense, strict=True)}
    return dict(manifest_sha256=MANIFEST_SHA256, groups_sha256=ADE_GROUPS_SHA256,
                bootstrap=dict(draws=20_000, seed=42, nominal_ci=0.95, unit="linked_scenes_and_donors"),
                seeds=seeds, decision=decision(seeds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for readout in READOUTS:
        parser.add_argument("--" + readout, type=Path, required=True, nargs=2, metavar=("SEED42", "SEED43"))
    parser.add_argument("--groups", type=Path, default=Path("personal/ade-neighbors"))
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.shared, args.dense, load_overlap(args.groups), args.manifest)
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))
