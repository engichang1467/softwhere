"""Localize shape-dependent numerical changes after the registered hybrid replay.

Use real masks on-device and private per-image sufficient statistics on disk.
Never modify either endpoint or the prespecified speed and quality gates.
"""

from hashlib import sha256

import numpy as np
import torch

from .dense_audit import digest, write_json
from .dense_data import IGNORE_INDEX
from .dense_engine import _checksum, _features, _fp32_matmuls, _inputs
from .dense_hybrid import METHODS
from .dense_hybrid_latency import read_blocks
from .dense_hybrid_run import PROFILE, confirmed, merge, panel
from .dense_parity import _read
from .dense_readout import dense_argmax
from .dense_replay import _barrier
from .dense_shift_run import _maps, coordinated
from .dense_stats import image_counts, miou


REFERENCE = "e4300714b20c410dcac0c39457024fefe69d9385"
EDGES = ("readout", "extractor", "prefix", "selection")
FOCAL = ("soft_gap8", "matched_gap8", "matched_native", "grid")


def disagreements(left, right, labels):
    """Keep the exact full mask and the nonvoid, evaluation-only differences separate."""
    if left.shape != right.shape or left.shape != labels.shape or left.ndim != 3:
        raise ValueError("Expected aligned masks [images, height, width]")
    if left.dtype != np.uint8 or right.dtype != np.uint8 or max(left.max(), right.max()) >= 150:
        raise ValueError("Invalid mask")
    different = left != right
    valid = labels != IGNORE_INDEX
    return np.stack([a.sum((1, 2)) for a in (valid, different, different & valid)], axis=1)

def ratio(changed, total):
    if not (0 <= changed <= total and total > 0):
        raise ValueError("Invalid pixel denominator")
    return float(100 * changed / total)


def stats(counts, changes, reference_counts, endpoint, stages):
    """One policy at a time. Include empty masks in exactness, exclude from image rates."""
    n = len(counts)
    if (counts.shape != (n, 2, 150) or counts.shape != reference_counts.shape
            or not np.array_equal(counts.sum((1, 2)), reference_counts.sum((1, 2)))
            or not np.array_equal(counts.sum((1, 2)), 2 * changes[:, 0])
            or changes.shape != (n, 3) or (changes < 0).any()
            or (changes[:, 2] > changes[:, :2].min(1)).any()):
        raise ValueError("Mismatched population")
    valid, total_diff, valid_diff = changes.sum(axis=0)
    rates = 100 * changes[changes[:, 0] > 0, 2] / changes[changes[:, 0] > 0, 0]
    result = dict(pixel_delta_pct=ratio(total_diff, n*518*518),
                  valid_delta_pct=ratio(valid_diff, valid), changed=int(valid_diff),
                  median_changed_pct=float(np.median(rates)), p95_changed_pct=float(np.percentile(rates, 95)),
                  mask_changes=int(np.count_nonzero(changes[:, 1])), valid_pixels=int(valid),
                  b1_miou_pct=float(100*miou(counts)), b8_miou_pct=float(100*miou(reference_counts)))
    result.update({k: int(np.count_nonzero(a)) for k, a in endpoint.items()})
    if stages.size:
        result["focal_n"] = len(stages)
        result["focal_valid"] = int(stages[:, 0].sum())
        for i, edge in enumerate(EDGES, 1):
            result[edge + "_pct"] = ratio(stages[:, i].sum(), result["focal_valid"])
        result["prefix_max_abs"] = float(stages[:, -3].max())
        result["features_max_abs"] = float(stages[:, -2].max())
        result["prefix_effect_features_max_abs"] = float(stages[:, -1].max())
    return result


def host(features, sites, probe):
    return dense_argmax(features, sites, probe, chunk_size=len(features)).to(torch.uint8).cpu().numpy()


def maxabs(a, b):
    diff = float((a - b).abs().max().item())
    if not np.isfinite(diff):
        raise ValueError("Nonfinite stage difference")
    return diff


def compare_stages(model, probe, x, target, p8, p1, z8, sites8, y8, y1, z1, same_sites):
    """Vary one stage at a time with the original order and sites fixed until the last edge."""
    z01 = _features(model, x, p8, sites8)
    z11 = z1 if same_sites else _features(model, x, p1, sites8)
    a = host(z8, sites8, probe)
    b = host(z01, sites8, probe)
    c = y1 if same_sites else host(z11, sites8, probe)
    path = (y8, a, b, c, y1)
    changed = [disagreements(l, r, target)[0, 2] for l, r in zip(path, path[1:])]
    return [np.count_nonzero(target != IGNORE_INDEX), *changed, maxabs(p8, p1),
            maxabs(z8, z01), maxabs(z01, z11)]


def fingerprint(masks):
    return np.array([sha256(row.tobytes()).hexdigest() for row in masks], dtype="U64")


def compare_batch(model, probe, batch, ctx, seed):
    x, labels, keys, _, real, _ = _inputs(batch, ctx.device, probe)
    n = int(real.sum())
    if len(x) != 8 or not real[:n].all() or real[n:].any():
        raise ValueError("Expected a real prefix and padded tail")
    if not n:
        return None
    target = labels[:n].numpy()
    prefix, maps = _maps(model, x, seed)
    picks = panel(maps, keys, seed)
    # Independently rerun the full panel one image at a time, without the timed fast path.
    one = [_maps(model, x[i:i+1], seed) for i in range(n)]
    single = np.stack([panel(maps1, [key], seed)[0] for key, (_, maps1) in zip(keys[:n], one, strict=True)])
    if prefix.shape[0] != len(x) or len(single) != n:
        raise ValueError("Missing prefix tokens")
    results = dict(ids=np.asarray(keys[:n]), sites8=picks[:n], sites1=single)
    planes, focal = [], []
    for j, method in enumerate(METHODS):
        sites8 = torch.from_numpy(picks[:, j].copy()).to(ctx.device)
        z8 = _features(model, x, prefix, sites8)
        y8 = host(z8, sites8, probe)[:n]
        single_rows = []
        for i, (p1, _) in enumerate(one):
            xi = x[i:i+1]
            sites1 = torch.from_numpy(single[i:i+1, j].copy()).to(ctx.device)
            z1 = _features(model, xi, p1, sites1)
            y1 = host(z1, sites1, probe)
            single_rows.append(y1)
            if i == 0 and method in FOCAL:
                focal.append(compare_stages(model, probe, xi, target[:1], prefix[:1], p1, z8[:1],
                                            sites8[:1], y8[:1], y1, z1, np.array_equal(
                                                picks[0, j], single[0, j])))
        y1 = np.concatenate(single_rows)
        planes.append((fingerprint(y8), fingerprint(y1), image_counts(y1, target, 150),
                       image_counts(y8, target, 150), disagreements(y8, y1, target)))
    # Preserve the order of METHODS, including the focal subset.
    for kind, values in zip(("stamp8", "stamp1", "counts", "counts8", "changes"), zip(*planes), strict=True):
        results[kind] = np.stack(values, axis=1)
    results["focal"] = np.array(focal)[None]
    return results

def timed_indices(path, plan, keys):
    """Collect original receipts by identity, independent of rank assignment."""
    indices = []
    lookup = {k: i for i, k in enumerate(keys)}
    blocks = []
    for i, b in enumerate(plan["blocks"]):
        with np.load(path / f"block-{i}.npz", allow_pickle=False) as z:
            if z["ids"].tolist() != b["keys"] or tuple(z["methods"]) != METHODS:
                raise ValueError("Timing identity changed")
            indices.extend(lookup[k] for k in b["keys"])
            blocks.append({k: z[k] for k in ("sites", "stamps", "counts")})
    if len(set(indices)) != len(indices):
        raise ValueError("Repeated timed row")
    return indices, {k: np.vstack([b[k] for b in blocks]) for k in blocks[0]}


def summarize(root, keys, out, plan, reference, masks):
    ordered = {}
    batches, sha = [], []
    for rank in range(4):
        path = root / f"shape-{rank}.npz"
        sha.append(_checksum(path))
        with np.load(path, allow_pickle=False) as z:
            batches.append(z["focal"])
            data = {k: z[k] for k in z.files if k not in ("focal", "ids")}
            for i, key in enumerate(z["ids"]):
                if key in ordered:
                    raise ValueError("Duplicate row")
                ordered[key] = {k: v[i] for k, v in data.items()}
    if set(ordered) != set(keys):
        raise ValueError("Missing real recipient")
    state = {k: np.stack([ordered[key][k] for key in keys]) for k in ordered[keys[0]]}
    indices, actual = timed_indices(out, plan, keys)
    stamps = np.vstack(batches)
    if stamps.shape != ((len(keys)+7)//8, len(FOCAL), 8) or not np.isfinite(stamps).all():
        raise ValueError("Unexpected localization panel")
    metrics = {}
    focus = [m for m in METHODS if m in FOCAL]
    for j, m in enumerate(METHODS):
        s, a = state["sites1"][:, j], state["stamp1"][:, j]
        endpoint = dict(b8_sites=(state["sites8"][:, j] != reference["sites"][:, j]).any(1),
                        b8_counts=(state["counts8"][:, j] != reference["counts"][:, j]).any((1, 2)),
                        b8_masks=state["stamp8"][:, j] != masks[:, j],
                        b1_sites=(s[indices] != actual["sites"][:, j]).any(1),
                        b1_masks=a[indices] != actual["stamps"][:, j],
                        b1_counts=(state["counts"][indices, j] != actual["counts"][:, j]).any((1, 2)),
                        changed_layout=(s != state["sites8"][:, j]).any(1))
        values = stats(state["counts"][:, j], state["changes"][:, j], state["counts8"][:, j],
                       endpoint, stamps[:, focus.index(m)] if m in focus else np.array([]))
        metrics.update({m + "/" + k: v for k, v in values.items()})
    endpoints = ("b1_sites", "b8_sites", "b1_counts", "b8_counts", "b1_masks", "b8_masks")
    metrics["audit/endpoints_exact"] = int(not any(metrics[m + "/" + k] for m in METHODS for k in endpoints))
    return dict(metrics=metrics, sha256=sha, timed=len(indices), recipients=len(keys))


TRACES = ("grid_b8_chunk8", "grid_b8_chunk1", "grid_b1_chunk1", "soft_gap8_b1_chunk1")


def shape_request(model, probe, ctx, seed):
    from .dense_hybrid_latency import Request

    request = Request(model, probe, seed, ctx.device)

    def invoke(rgb, key, method):
        # Replicate the focal image only for profiling. These are post-measurement traces.
        policy, b, chunk = method.rsplit("_", 2)
        n = int(b.removeprefix("b"))
        x = request.prepare(rgb).expand(n, -1, -1, -1).contiguous().to(ctx.device)
        prefix, maps = _maps(model, x, seed)
        if policy == "grid":
            sites = request.sites.expand(n, -1).contiguous()
        else:
            ids = panel(maps, [key]*n, seed)[:, METHODS.index(policy)]
            sites = torch.from_numpy(ids.copy()).to(ctx.device)
        z = _features(model, x, prefix, sites)
        step = int(chunk.removeprefix("chunk"))
        # Slice before projection. The dense_argmax chunk argument alone would
        # only change the pixel resize and argmax batch, not the projection.
        return [host(z[i:i+step], sites[i:i+step], probe) for i in range(0, n, step)]
    return invoke

def settings(expected, score_root, time_root):
    if score_root is None:
        raise ValueError("Provide both the scoring and latency reference")
    original, score = confirmed(score_root)
    timed, report = confirmed(time_root)
    valid = {REFERENCE, expected["commit"]}
    if original["commit"] not in valid or original != dict(expected, commit=original["commit"]):
        raise ValueError("Wrong replay source for shape check")
    reference = dict(original, role="timing", batch=1, loader="decoded-rgb", workers=0, score_chunk=1,
                     readouts=["shared"], scoring_id=digest(original), profile_by_rank=list(PROFILE),
                     source_receipt=_checksum(score_root / "complete.json"))
    if timed != reference or report["replay_sha256"] != digest(score):
        raise ValueError("Wrong latency source for shape check")
    return dict(expected, role="shapes", readouts=["shared"], profile_by_rank=list(TRACES),
                source_commit=original["commit"], source_receipt=reference["source_receipt"],
                timing_receipt=_checksum(time_root / "complete.json"))


@torch.no_grad()
@_fp32_matmuls()
def measure(args, ctx, model, probe, loader, source, plan, expected, info):
    root = args.output
    with coordinated(ctx, "paired shape assay"):
        rows = []
        for i, batch in enumerate(loader):
            result = compare_batch(model, probe, batch, ctx, args.seed)
            if result is not None:
                rows.append(result)
            if ctx.is_main and (i == 0 or (i+1) % 8 == 0):
                print(f"Shapes {i+1}/{len(loader)}", flush=True)
        with (root / f"shape-{ctx.rank}.npz").open("xb") as f:
            np.savez(f, **{k: np.concatenate([r[k] for r in rows]) for k in rows[0]})
    _barrier(ctx)
    with coordinated(ctx, "shape endpoints"):
        if ctx.is_main:
            score_root, time_root = args.timing_from, args.shape_from
            if settings(expected, score_root, time_root) != info:
                raise ValueError("Shape inputs changed during replay")
            cfg, score = confirmed(score_root)
            panels, masks, pins = merge(score_root, cfg, source)
            if pins != score["panels"] or any(_read(p / "schedule.json") != plan for p in (score_root, time_root)):
                raise ValueError("Mismatched replay or schedule")
            shared = panels["shared"]
            keys = shared["ids"].tolist()
            blocks = read_blocks(time_root, plan, shared["sites"], masks, shared["counts"], keys)
            if blocks["hashes"] != confirmed(time_root)[1]["blocks"]:
                raise ValueError("Mismatched timed data")
            write_json(root / "scoring.json", summarize(root, keys, time_root, plan, shared, masks))
