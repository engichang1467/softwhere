"""Authenticated PR49 B8 inputs for the frozen K72 coverage diagnostic."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from .dense_audit import PINS, digest
from .dense_engine import _checksum
from .dense_hybrid import K, N, native, replace
from .dense_hybrid_run import confirmed, read_panel
from .dense_overlap import load_overlap
from .dense_pilot import pilot_splits
from .dense_policies import _grid, _random_scores
from .dense_protocol import ADE_GROUPS_SHA256, ADE_SHA256, load_splits
from .dense_rank_fill import RULE, fill
from .dense_ranked import METHODS, audit_panel
from .dense_coverage import connected_components, _patch_modes


COMMIT = "22ff7bdeef985d8cdf9d87382c9f1cab04872666"
RECEIPTS = {
    42: "25acfad061f9832fc2894f1c41676d0e93ce648f7803ebc969c144267b5e9e1f",
    43: "8680efc5aac3868869dc45bab7ed4aa965bba2f34c167d8d956e26e1c520013b",
}
SOURCES = ("soft", "matched")
POLICIES = ("native", "cap8", "rank8")

# PR49 layouts.csv, physical B8. Each tuple is eligible and crowded hits.
HITS = {
    42: {
        "soft": ((6555, 5136), (6310, 4943), (6425, 5029)),
        "matched": ((7171, 5559), (6985, 5400), (7213, 5585)),
    },
    43: {
        "soft": ((6542, 5123), (6292, 4913), (6418, 5011)),
        "matched": ((7171, 5559), (6985, 5400), (7213, 5585)),
    },
}


def _labels(modes):
    """Keep all qualifying components, including images with fewer than three."""
    if modes.shape != (37, 37):
        raise ValueError("Unexpected patch-mode grid")
    field = np.full(N, -1, dtype=np.int16)
    for i, component in enumerate(connected_components(modes, 3, 25)):
        indices = list(component)
        if (field[indices] >= 0).any():
            raise ValueError("Overlapping components")
        field[indices] = i
    return field


def _mask_labels(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Calibration mask differs from the ADE audit")
    with Image.open(io.BytesIO(raw)) as mask:
        return _labels(_patch_modes(mask))


def _scenes(units):
    ordered = {key: i for i, key in enumerate(sorted(set(units)))}
    return np.asarray([ordered[key] for key in units], dtype=np.int64)


def _replay(maps, key, seed):
    """Rebuild all twelve columns from the stored physical forward."""
    if (maps.shape != (5, N) or maps.dtype != np.float32
            or not np.isfinite(maps).all()):
        raise ValueError("Expected five finite FP32 score planes")
    row = {}
    for name, scores in (("soft", maps[:4]), ("matched", maps[4:])):
        original = native(scores)
        row[name + "_native"] = original
        for arm in ("gap8", "cap8"):
            row[f"{name}_{arm}"] = replace(
                original, len(scores), arm, key, seed)
        for arm in ("rank8", "sham8"):
            row[f"{name}_{arm}"] = fill(original, scores, arm, key, seed)
    row["grid"] = _grid(K).numpy()
    row["random_d2"] = native(_random_scores(seed, key)[None].numpy())
    return np.stack([row[name] for name in METHODS])


def _score_shard(raw, expected_sha, identity, rank, ids):
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError("Changed PR49 score shard")
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        maps = archive["maps"]
        if (str(archive["identity"]) != identity
                or int(archive["rank"]) != rank
                or archive["ids"].tolist() != ids
                or maps.shape != (len(ids), 5, N)
                or maps.dtype != np.float32
                or not np.isfinite(maps).all()):
            raise ValueError("Incorrect physical score rows or precision")
    return maps


def _layouts(run, cfg, report, ids):
    panels, _, hashes = read_panel(run, cfg, ids, METHODS)
    if hashes != report["panels"]:
        raise ValueError("PR49 geometry or output receipts changed")
    stored = panels["shared"]["sites"]
    seed = cfg["seed"]
    audit_panel(stored, ids, seed)
    pins = report["selection"]["map_shards"]
    if len(pins) != 4:
        raise ValueError("Expected four score shards")
    identity = digest(cfg)
    for rank, pin in enumerate(pins):
        indices = [i for i in range(len(ids)) if (i // 8) % 4 == rank]
        if len(indices) != (507 if rank == 0 else 504):
            raise ValueError("Unexpected full B8 tail")
        maps = _score_shard(
            (run / f"maps-{rank}.npz").read_bytes(), pin, identity,
            rank, [ids[i] for i in indices])
        for i, planes in zip(indices, maps, strict=True):
            actual = _replay(planes, ids[i], seed)
            if not np.array_equal(actual, stored[i]):
                raise ValueError("Reconstructed ordered layout differs from PR49")
    return {
        name: {
            arm: stored[:, METHODS.index(f"{name}_{arm}")].astype(np.int64)
            for arm in POLICIES
        }
        for name in SOURCES
    }


def _hit_totals(labels, sites):
    """Distinct covered components per image, followed by pooled hit totals."""
    chosen = np.take_along_axis(labels, sites, axis=1)
    ordered = np.sort(chosen, axis=1)
    first = np.ones(ordered.shape, dtype=bool)
    first[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
    hits = (first & (ordered >= 0)).sum(axis=1)
    sizes = labels.max(axis=1) + 1
    return tuple(int(hits[sizes >= threshold].sum()) for threshold in (3, 6))


def _endpoints(labels, layouts, seed):
    sizes = labels.max(axis=1) + 1
    for threshold, expected in ((3, (1356, 10615)), (6, (810, 8489))):
        keep = sizes >= threshold
        if (int(keep.sum()), int(sizes[keep].sum())) != expected:
            raise ValueError("Component population differs from PR49")
    hits = {}
    for name in SOURCES:
        for arm, expected in zip(POLICIES, HITS[seed][name], strict=True):
            actual = _hit_totals(labels, layouts[name][arm])
            if actual != expected:
                raise ValueError(f"PR49 endpoint mismatch for {name}_{arm}")
            hits[f"{name}_{arm}"] = list(actual)
    return hits


def load_inputs(root: Path, seed: int):
    """Return labels, canonical scene numbers, ordered layouts and public metadata."""
    return load_archive_inputs(Path(root) / "personal", seed)


def load_archive_inputs(personal: Path, seed: int):
    """Read a supplied archive directly, including one outside the original repository."""
    if type(seed) is not int or seed not in RECEIPTS:
        raise ValueError("Expected frozen seed 42 or 43")
    personal = Path(personal)
    run = personal / f"pr49-k72-s{seed}" / f"ranked-{seed}"
    if _checksum(run / "complete.json") != RECEIPTS[seed]:
        raise ValueError("Wrong PR49 B8 completion receipt")
    cfg, report = confirmed(run)
    expected = dict(
        mode="ranked", role="score", seed=seed, commit=COMMIT,
        preflight=False, world_size=4, batch=32, inference_batch=8,
        eval_count=2019, k=K, distance=2, updates=0,
        selection_rule=RULE, methods=list(METHODS),
        checkpoints=json.loads(PINS.read_bytes()),
    )
    if any(cfg.get(k) != v for k, v in expected.items()):
        raise ValueError("Not the registered full PR49 B8 configuration")

    audit = personal / "ade-audit"
    groups = load_overlap(personal / "ade-neighbors", audit=audit)
    manifest = json.loads((audit / "manifest.json").read_bytes())
    if digest(groups) != ADE_GROUPS_SHA256 or digest(manifest) != ADE_SHA256:
        raise ValueError("Unrecognized ADE audit or overlap inventory")
    train, _, _ = load_splits(
        personal / "dense-data", audit, smoke=False, train_only=True)
    fit, records, membership = pilot_splits(train, groups, seed)
    ids = [r.id for r in records]
    units = [membership[key][1] for key in ids]
    if (len(fit) != 18176 or len(ids) != 2019
            or len(set(ids)) != 2019 or len(set(units)) != 2010
            or digest(ids) != cfg["calibration_order"]
            or digest(sorted(units)) != cfg["scene_order_sha256"]):
        raise ValueError("Changed calibration membership or scene order")

    # Selection is reconstructed before downstream labels are consulted.
    layouts = _layouts(run, cfg, report, ids)
    mask_sha = {r["id"]: r["mask_sha256"] for r in manifest["train"]}
    labels = np.stack([_mask_labels(r.mask, mask_sha[r.id]) for r in records])
    scene = _scenes(units)
    hits = _endpoints(labels, layouts, seed)
    order = np.argsort(ids)
    canonical = hashlib.sha256()
    for i in order:
        canonical.update(digest([ids[i], units[i]]).encode())
        canonical.update(labels[i].astype("<i2").tobytes())
    provenance = dict(
        seed=seed, images=2019, scenes=2010,
        eligible_images=1356, eligible_components=10615,
        crowded_images=810, crowded_components=8489,
        receipt_sha256=RECEIPTS[seed],
        config_sha256=digest(cfg),
        manifest_sha256=ADE_SHA256,
        groups_sha256=ADE_GROUPS_SHA256,
        calibration_order_sha256=cfg["calibration_order"],
        scene_order_sha256=cfg["scene_order_sha256"],
        head_sha256=cfg["checkpoints"][f"t2{seed}.weights.pt"]["sha256"],
        backbone_sha256=cfg["checkpoints"]["lookwhere_dinov2.pt"]["sha256"],
        selection_sha256=report["panels"]["shared"]["selection_sha256"],
        layout_shards=report["panels"]["shared"]["shard_sha256"],
        map_shards=report["selection"]["map_shards"],
        labels_sha256=hashlib.sha256(labels.astype("<i2").tobytes()).hexdigest(),
        canonical_labels_sha256=canonical.hexdigest(),
        matched_layouts_sha256=hashlib.sha256(
            np.stack([layouts["matched"][arm][order] for arm in POLICIES]).astype("<i8").tobytes()
        ).hexdigest(),
        scene_sha256=hashlib.sha256(scene.astype("<i8").tobytes()).hexdigest(),
        hits_eligible_crowded=hits,
    )
    return labels, scene, layouts, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--seed", type=int, required=True, choices=(42, 43))
    args = parser.parse_args()
    labels, scene, layouts, provenance = load_inputs(args.root, args.seed)
    target = args.root / "personal" / "pr50" / f"input-{args.seed}.npz"
    target.parent.mkdir(mode=0o700, exist_ok=True)
    arrays = {f"{name}_{arm}": sites for name, arms in layouts.items()
              for arm, sites in arms.items()}
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        np.savez(stream, labels=labels, scene=scene,
                 provenance=json.dumps(provenance, sort_keys=True), **arrays)
    print(json.dumps(provenance, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
