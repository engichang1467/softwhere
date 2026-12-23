"""Private, receipt-bound B1 controls for the K72 credit pilot. No image access."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from .dense_audit import PINS as CHECKPOINTS, digest
from .dense_budget import BUDGETS, METHODS, grid, require_layout
from .dense_budget_proof import hardware
from .dense_budget_report import PUBLISHED
from .dense_credit_stats import _validate
from .dense_engine import _checksum
from .dense_mask_parity import PINS as PHYSICAL
from .dense_mask_run import confirmed
from .dense_physical_reference import check_counts, read_shards
from .dense_physical_stats import component_hits
from .dense_stats import miou


_COMMIT = "5f6bf664b1cb793fb2bb2636f4570144301bf2ee"
_SCORE = {seed: PUBLISHED[f"pr53-score{seed}"] for seed in (42, 43)}
_READOUT = {
    42: "da818b53f96f8ab65002416604349bb5dc6457fac9325271834b264f3806cbe3",
    43: "f33af8606d5c37b89cad628789cdb16785e5684c8688c147692d8f4654d15815",
}
# The cached PR #50 component grids reproduce the canonical PR #53 calibration
# digest. Never substitute the B8 layouts stored alongside those grids.
_CACHE = {
    42: "7392201f065662b2aba93b784985e713ef75cd110d702d0203bd51e434351354",
    43: "27897b02240a0b3903eff4a4e89ff2f26e5223c2f6e17e43334038684b2f3022",
}
_CANONICAL = "2fb8bfd49c4f737fb2d1e0da0bae1b79d9da8976af91bbadb3fab87aedec9a00"
_METHODS = {"frozen": "soft72", "lookwhere": "matched72", "grid": "grid72"}
# Published one-hit counts in the >=3 and >=6 populations, in _METHODS order.
_HITS = {42: ((6555, 7171, 4122), (5136, 5559, 3304)),
         43: ((6542, 7171, 4122), (5123, 5559, 3304))}


def _score(root, keys, seed, *, return_panel=False):
    if _checksum(root / "complete.json") != _SCORE[seed]:
        raise ValueError("Unrecognized PR #53 score receipt")
    info, report = confirmed(root, device_check=hardware)
    expected = dict(mode="budget-replay", role="score", commit=_COMMIT, seed=seed, world_size=4,
                    updates=0, inference_batch=1, distance=2, projection="dense", mask="eager_bounded",
                    methods=list(METHODS), budgets=BUDGETS, profile_by_rank=[], calibrated=2019,
                    calibration_order=digest(keys), reference_sha256=PHYSICAL[seed],
                    probe_sha256=_READOUT[seed], checkpoints=json.loads(CHECKPOINTS.read_bytes()))
    metrics = report["metrics"]
    if (any(info.get(k) != v for k, v in expected.items()) or metrics["audit/exact"] != 1
            or metrics["audit/verified"] != len(keys) * len(METHODS)):
        raise ValueError("Wrong PR #53 score configuration, calibration order or population")
    panel, hashes = read_shards(root, info, keys, METHODS)
    if hashes != report["panels"]:
        raise ValueError("Changed PR #53 score shards")
    check_counts(panel, keys, METHODS)
    sites = panel["sites"]
    if sites.shape != (len(keys), len(METHODS), 72) or sites.dtype.kind != "i":
        raise ValueError("Invalid PR #53 site panel")
    columns = [METHODS.index(m) for m in _METHODS.values()]
    for j in columns:
        for row in sites[:, j]:
            require_layout(row, 72)
        counts = panel["counts"][:, j]
        if (metrics[f"{METHODS[j]}/miou_pct"] != 100 * miou(counts)
                or metrics[f"{METHODS[j]}/pixel_accuracy_pct"] != 200 * counts[:, 0].sum() / counts.sum()):
            raise ValueError("PR #53 full-mask scores changed")
    if (sites[:, METHODS.index("grid72")] != grid(72)).any():
        raise ValueError("Changed PR #53 grid geometry")
    if return_panel:
        return {name: {field: value[:, j] for field, value in panel.items()
                       if field in ("sites", "counts", "masks", "features")}
                for name, j in zip(_METHODS, columns, strict=True)}
    return sites[:, columns], panel["counts"][:, columns]


def _components(path, keys, scene_ids, seed):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != _CACHE[seed]:
        raise ValueError("Unrecognized component cache")
    with np.load(BytesIO(raw), allow_pickle=False) as cache:
        labels, scene = cache["labels"], cache["scene"]
    if (labels.shape != (len(keys), 37**2) or labels.dtype != np.int16
            or scene.dtype.kind != "i" or not np.array_equal(scene, np.unique(scene_ids, return_inverse=True)[1])):
        raise ValueError("Invalid component grid or scene alignment")
    # Match dense_gap_inputs.load_archive_inputs, including the original string
    # scene IDs. Renaming groups while retaining their multiplicities must fail.
    canonical = sha256()
    for i in np.argsort(keys):
        canonical.update(digest([keys[i], scene_ids[i]]).encode())
        canonical.update(labels[i].astype("<i2", copy=False).tobytes())
    if canonical.hexdigest() != _CANONICAL:
        raise ValueError("PR #53 image, scene or component identity changed")
    return labels


def component_grid(archives: Path, keys, scene_ids, seed):
    """Authenticate the complete component grid in the seed-specific order."""
    group = Path(archives) / f"pr53-score{seed}"
    cache = Path(archives) / "pr50"
    if not cache.exists() and group.is_symlink():
        # The pilot worktree links individual score groups into personal/.
        cache = group.resolve(strict=True).parent / "pr50"
    return _components(cache / f"input-{seed}.npz", keys, scene_ids, seed)


def references(archives: Path, keys: list[str], scene_ids: list[str], seed: int) -> dict:
    """Return aligned K72 controls in the seed's original calibration order.

    Supply the private archive parent. Hits count distinct covered components
    on every image, including rows below either reporting threshold.
    """
    if (type(seed) is not int or seed not in _SCORE or len(keys) != 2019 or len(scene_ids) != 2019
            or any(not isinstance(s, str) or not s.strip() for seq in (keys, scene_ids) for s in seq)
            or len(set(keys)) != 2019 or len(set(scene_ids)) != 2010):
        raise ValueError("Expected seed 42/43, 2019 calibration images and 2010 linked scenes")
    group = Path(archives) / f"pr53-score{seed}"
    sites, counts = _score(group / f"budget-{seed}", list(keys), seed)
    labels = component_grid(archives, keys, scene_ids, seed)
    targets, visits = component_hits(labels, sites, budgets=dict.fromkeys(_METHODS, 72))
    hits = np.count_nonzero(visits, axis=2)
    populations = ((3, 1356, 10615), (6, 810, 8489))
    for (threshold, images, components), expected in zip(populations, _HITS[seed], strict=True):
        keep = targets >= threshold
        if (keep.sum() != images or targets[keep].sum() != components
                or tuple(hits[keep].sum(0)) != expected):
            raise ValueError("PR #53 component population or covered counts changed")
    result = {}
    for j, name in enumerate(_METHODS):
        intersection, union = counts[:, j].astype(np.int64).transpose(1, 0, 2)
        correct = intersection.sum(1)
        pixels = (correct + union.sum(1)) // 2
        arm = dict(intersection=intersection, union=union, correct=correct, pixels=pixels,
                   hits=hits[:, j].copy(), targets=targets.copy(), sites=sites[:, j].astype(np.int64))
        _validate(arm)
        if pixels.sum() != 488_668_796:
            raise ValueError("Incorrect number of valid calibration pixels")
        result[name] = arm
    return result
