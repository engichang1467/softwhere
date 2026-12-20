"""Authenticated, paired whole-scene analysis of the frozen K=72 pilot."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from .dense_audit import digest, write_json
from .dense_batches import train_order
from .dense_conditioning import MANIFEST_SHA256, READOUTS
from .dense_coverage import _patch_modes, connected_components
from .dense_disruption import GRID, K, NAMES, SOURCES, audit_moves, require_d2
from .dense_engine import _checksum
from .dense_overlap import load_overlap
from .dense_parity import _read
from .dense_pilot import pilot_splits
from .dense_protocol import load_splits, verify_local_files
from .dense_shift_inputs import archived, fit_counts
from .dense_shift_run import merge_outputs
from .dense_stats import _bootstrap_scores, _group_totals, _score
from .dense_verify import _receipt

# The two repetitions are interventions within each image. They never
# supply additional sampling units. Include the original random D2 control.
ARMS = {"native": ("native",), "r4": ("r4a", "r4b"), "r8": ("r8a", "r8b"),
        "mild": ("mild_a", "mild_b"), "corrected": ("corrected",),
        "sham": ("sham",), "rolled": ("rolled",)}
COLUMNS = {f"{s}_{tag}": [NAMES.index(f"{s}_{rep}") for rep in reps]
           for s in SOURCES for tag, reps in ARMS.items()}
COLUMNS["random_d2"] = [len(NAMES)]
PRIMARY_B = ("soft_gain", "soft_vs_sham", "soft_vs_matched")


def comparisons(x):
    pairs = {}
    for s in SOURCES:
        own = x[s + "_native"]
        adj = x[s + "_corrected"]
        for arm in ("mild", "r4", "r8"):
            pairs[f"{s}_{arm}_loss"] = own - x[f"{s}_{arm}"]
        pairs[s + "_gain"] = adj - own
        for control in ("rolled", "sham"):
            pairs[f"{s}_vs_{control}"] = adj - x[f"{s}_{control}"]
            pairs[f"{s}_{control}_gain"] = x[f"{s}_{control}"] - own
    for arm in ("mild", "r4", "r8"):
        pairs[f"{arm}_interaction"] = pairs[f"soft_{arm}_loss"] - pairs[f"matched_{arm}_loss"]
    pairs["soft_vs_matched"] = x["soft_corrected"] - x["matched_native"]
    pairs["both_corrected"] = x["soft_corrected"] - x["matched_corrected"]
    pairs["both_native"] = x["soft_native"] - x["matched_native"]
    pairs["correction_interaction"] = pairs["soft_gain"] - pairs["matched_gain"]
    return pairs


def paired(rows, groups, *, draws=20_000):
    """Pooled percentages and paired differences in points, never mean image IoU."""
    if (rows.ndim != 4 or rows.shape[1:3] != (len(NAMES)+1, 2) or len(rows) != len(groups)
            or not np.isfinite(rows).all() or (rows < 0).any() or (rows[:, :, 0] > rows[:, :, 1]).any()
            or not rows[:, :, 1].sum(axis=(0, 2)).all() or type(draws) is not int or draws < 1):
        raise ValueError("Invalid class counts or resampling specification")
    counts = np.stack([rows[:, cols].mean(axis=1, dtype=np.float64) for cols in COLUMNS.values()], axis=1)
    grouped = _group_totals(counts, groups)
    obs = 100 * _score(grouped.sum(axis=0))
    replicates = 100 * _bootstrap_scores(grouped, draws, 42, 128)
    if not np.isfinite(replicates).all():
        raise ValueError("Unexpected empty bootstrap draw")
    x = dict(zip(COLUMNS, np.vstack([obs, replicates]).T, strict=True))

    def summarize(samples):
        return [float(samples[0]), *np.quantile(samples[1:], [0.025, 0.975]).tolist()]

    return dict(percent={k: summarize(v) for k, v in x.items()},
                delta_pp={k: summarize(v) for k, v in comparisons(x).items()})


def decisions(seeds):
    if set(seeds) != {"42", "43"}:
        raise ValueError("Require both seeds")
    a, b = {}, {}
    for seed, study in seeds.items():
        full = study["moves"]["r4"]["counts"].get("24", 0)
        a[seed + "/full_strength"] = 100 * full >= 99 * 2019
        eff = study["position"]
        # Same N and K. Compare integer second moments, including exact ties.
        def concentration(key):
            return sum(int(c)**2 for c in eff[key]["counts"])
        b[seed + "/deconcentrated"] = concentration("soft_corrected") < concentration("soft_native")
        for head in READOUTS:
            pairs = study[head]["delta_pp"]
            for out, keys in ((a, ("soft_r4_loss", "r4_interaction")), (b, PRIMARY_B)):
                for key in keys:
                    out[f"{seed}/{head}/{key}"] = bool(pairs[key][1] > 0)
    return dict(A_checks=a, B_checks=b, A_supported=all(a.values()), B_followup=all(b.values()))


def moves(sites):
    pos = sites.reshape(len(sites), 2, 10, K)
    stats = {}
    for name, col, radius in (("r4", 1, 4), ("r8", 3, 8), ("mild", 5, 4)):
        sizes = Counter()
        histogram = np.zeros((2, 2, GRID), dtype=np.int64)
        for pair in pos:
            n, distances = audit_moves(pair[:, 0], pair[:, col:col+2], radius)
            if name == "mild" and n != 8:
                raise ValueError("Variable dose in mild sensitivity")
            sizes[str(n)] += 1
            for i in range(2):
                for j in range(2):
                    histogram[i, j] += np.bincount(distances[i, :, :, j].ravel(), minlength=GRID)
        # Each histogram pools both replicates. Drop zero distances, which
        # correspond exactly to unchanged sites, for the moved-only means.
        h = histogram[:, :, 1:]
        if (h.sum(axis=-1) != 2*sum(int(k)*v for k, v in sizes.items())).any():
            raise ValueError("Nearest-neighbor accounting changed")
        denom = h.sum(axis=-1)
        mean = np.divide(h @ np.arange(1, GRID), denom, out=np.zeros_like(denom, float), where=denom > 0)
        stats[name] = dict(counts=dict(sizes), radius=radius, new_to_old=mean[:, 0].tolist(),
                           old_to_new=mean[:, 1].tolist(), histogram=histogram.tolist())
    return stats


def position(sites):
    """Marginal concentration and retained native slots. Weight each image equally."""
    require_d2(sites)
    out = {}
    for k, cols in COLUMNS.items():
        selected = sites[:, cols].astype(np.int64)
        ref = 10 if k.startswith("matched_") else 0
        kept = (selected[..., None] == sites[:, None, ref, None, :]).any(axis=-1).sum(axis=-1).mean(axis=1)
        counts = np.bincount(selected.ravel(), minlength=GRID**2) / len(cols)
        mass = counts / counts.sum()
        out[k] = dict(effective=float(1/(mass @ mass)), retained_mean=float(kept.mean()),
                      retained_median=float(np.median(kept)), peak_fraction=float(counts.max()/len(sites)),
                      counts=counts.tolist())
    return out


def component_rates(sites, records, groups, *, summarize=paired, track_cap=False, tracker=None):
    """Any-hit and at-least-two-hit coverage on the original patch-mode masks."""
    hits = np.zeros((len(records), sites.shape[1], 2), dtype=np.int64)
    totals = np.zeros(len(records), dtype=np.int64)
    changes = np.zeros((len(records), 2, 2, 2), dtype=np.int64) if track_cap else None
    for i, record in enumerate(records):
        with Image.open(record.mask) as mask:
            comps = connected_components(_patch_modes(mask), 3, 25)
        if len(comps) >= 3:
            totals[i] = len(comps)
            labels = np.zeros(GRID**2, dtype=np.int32)
            for tag, comp in enumerate(comps, 1):
                labels[list(comp)] = tag
            coverage = []
            for j, chosen in enumerate(labels[sites[i]]):
                n = np.bincount(chosen, minlength=len(comps)+1)[1:]
                hits[i, j] = np.count_nonzero(n), np.count_nonzero(n >= 2)
                if track_cap or tracker is not None:
                    coverage.append(n)
            if tracker is not None:
                tracker.record(i, np.stack(coverage))
            if track_cap:
                # Columns 1/2 and 4/5 compare unrestricted to capped for the two selectors.
                if len(coverage) != 8:
                    raise ValueError("Expected the eight border policies")
                for method, j in enumerate((1, 4)):
                    for level in (1, 2):
                        before, after = coverage[j] >= level, coverage[j+1] >= level
                        changes[i, method, level-1] = (np.sum(~before & after), np.sum(before & ~after))
    result = {}
    for threshold, key, size in ((3, "eligible", (1356, 10615)), (6, "crowded", (810, 8489))):
        keep = totals >= threshold
        if (int(keep.sum()), int(totals[keep].sum())) != size:
            raise ValueError("Component history changed")
        output = dict(images=size[0], components=size[1])
        for level, field in enumerate(("any_hit", "two_hits")):
            den = np.broadcast_to(totals[:, None], hits.shape[:2])
            counts = np.stack((hits[:, :, level], den), axis=-1)
            counts[~keep] = 0
            output[field] = summarize(counts[..., None], groups)
            if track_cap:
                output[field]["turnover"] = {
                    name: dict(gained=int(gain), lost=int(loss))
                    for name, (gain, loss) in zip(("soft", "matched"), changes[keep, :, level].sum(0), strict=True)
                }
        if tracker is not None:
            output['recovery'] = tracker.summarize(keep, groups)
        result[key] = output
    return result


def _read_commit(root):
    return (root.parent / "commit").read_text().strip()


def validate_run(root, source, seed, fit_ids, expected_commit):
    """Re-open the launcher's final receipt and recheck every real row and hash."""
    _receipt(root)
    info = _read(root / "run.json")
    result = _read(root / "complete.json")
    report = _read(root / "scoring.json")
    identity = digest(info)
    ids = source["ids"]
    expected = dict(mode="disruption", preflight=False, seed=seed, world_size=4,
                    batch=32, k=K, distance=2, loader="ray-cached", score_chunk=8,
                    fit_count=18176, eval_count=2019, updates=0, profile="soft_corrected",
                    readouts=list(READOUTS), methods=list(NAMES), manifest_sha256=MANIFEST_SHA256,
                    fit_order=digest(fit_ids), calibration_order=digest(ids),
                    checkpoints=source["config"]["checkpoints"], sources=source["provenance"])
    metrics = _read(root / "metrics.json")
    if (info != dict(expected, commit=expected_commit) or _read_commit(root) != expected_commit
            or metrics["config"] != info or metrics["result"] != result or not metrics["wandb_id"]
            or not metrics["wandb_url"].rstrip("/").endswith("/runs/" + metrics["wandb_id"])
            or len(ids) != 2019
            or len(set(fit_ids)) != 18176 or set(fit_ids).intersection(ids)
            or expected["fit_order"] != source["config"]["training_order_sha256"]
            or result != dict(identity=identity, scoring_sha256=digest(report), updates=0,
                              parity=True, profile=True)):
        raise ValueError("Unrecognized settings, preflight, or incomplete scoring evidence")
    parts = []
    for rank in range(4):
        f = root / f"fit-{rank}.npz"
        if _checksum(f) != report["fit_shards"][rank]:
            raise ValueError("Fit shard changed")
        with np.load(f, allow_pickle=False) as a:
            parts.append(dict(a))
    prior = fit_counts(parts, fit_ids)
    if (_checksum(root / "occupancy.json") != report["prior_sha256"]
            or not np.array_equal(prior, _read(root / "occupancy.json"))):
        raise ValueError("Bad prior")
    merged = merge_outputs(root, identity, ids, source)
    for name, panel in merged.items():
        masks = [_read(root / f"predictions-{r}.json")[name] for r in range(4)]
        if report["panels"][name] != dict(shard_sha256=panel["shard_sha256"],
                                          selection_sha256=panel["selection_sha256"],
                                          predictions_sha256=digest(masks)):
            raise ValueError("Panel changed")
    return merged, info, result, report, prior


def analyze(root, seed, args):
    groups = load_overlap(args.groups, audit=args.audit)
    base = args.archives
    roots = tuple(base / f"pr44-r{s}{seed}" / f"pilot-{seed}" for s in ("fast", "dense"))
    source = archived(roots, args.manifest, groups, seed)
    train, _, _ = load_splits(args.root, args.audit, smoke=False, train_only=True)
    train, evaluation, _ = pilot_splits(train, groups, seed)
    fit = [r.id for r in train_order(train, seed)]
    if [r.id for r in evaluation] != source["ids"]:
        raise ValueError("Mismatch between records and saved sites")
    verify_local_files(evaluation, _read(args.audit / "manifest.json"), 0, 1)
    merged, info, result, report, prior = validate_run(root, source, seed, fit, args.commit)
    scenes = [source["scenes"][i] for i in source["ids"]]
    if len(set(scenes)) != 2010:
        raise ValueError("Unrecognized calibration scenes")
    sites = merged["shared"]["sites"]
    all_sites = np.concatenate([sites, source["random"][:, None]], axis=1)
    study = dict(commit=info["commit"], seed=seed, images=len(sites), scenes=len(set(scenes)),
                 wandb_url=_read(root / "metrics.json")["wandb_url"],
                 fit_images=len(fit), fit_order=digest(fit), calibration_order=digest(source["ids"]),
                 checkpoints=info["checkpoints"], sources=info["sources"], receipt=result,
                 panels=report["panels"], fit_shards=report["fit_shards"], prior=prior.tolist(),
                 prior_sha256=report["prior_sha256"], moves=moves(sites), position=position(all_sites))
    for j, head in enumerate(READOUTS):
        rows = np.concatenate([merged[head]["counts"], source["random_counts"][:, j, None]], axis=1)
        if (rows.sum(axis=(0, 2, 3)) != 2*488668796).any():
            raise ValueError("Unexpected number of valid pixels")
        study[head] = paired(rows, scenes)
    study["components"] = component_rates(all_sites, evaluation, scenes)
    return study


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--commit", required=True, help="Expected tested full Git SHA")
    for name in ("seed42", "seed43", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--archives", type=Path, default=Path("personal"))
    p.add_argument("--root", type=Path, default=Path("personal/dense-data"))
    p.add_argument("--audit", type=Path, default=Path("personal/ade-audit"))
    p.add_argument("--groups", type=Path, default=Path("personal/ade-neighbors"))
    p.add_argument("--manifest", type=Path, default=Path("personal/readout44/release/quality.json"))
    args = p.parse_args()
    if len(args.commit) != 40 or any(c not in "0123456789abcdef" for c in args.commit):
        p.error("Expected a full lowercase commit SHA")
    if args.output.exists() or args.seed42.resolve() == args.seed43.resolve():
        p.error("Supply two different runs and a new output path")
    seeds = {}
    for seed, root in ((42, args.seed42), (43, args.seed43)):
        seeds[str(seed)] = analyze(root, seed, args)
        print("Verified seed", seed, flush=True)
    if seeds["42"]["wandb_url"] == seeds["43"]["wandb_url"]:
        raise ValueError("Repeated W&B run")
    write_json(args.output, dict(seeds=seeds, decision=decisions(seeds),
                                 bootstrap=dict(draws=20_000, seed=42, nominal=0.95, unit="scene",
                                                order=["estimate", "low", "high"])))


if __name__ == "__main__":
    main()
