"""Private, unpadded K72 predictions. Authenticate components only after live inference."""

from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import re

import numpy as np
import torch

from .dense_budget import grid, require_layout
from .dense_credit import fingerprint
from .dense_credit_eval import _keys, _score
from .dense_credit_reference import component_grid
from .dense_data import DenseDataset
from .dense_engine import _fp32_matmuls
from .dense_hybrid_latency import _rgb
from .dense_physical import feature_hash
from .dense_physical_stats import component_hits
from .dense_stats import miou
from .dense_tile_policy import ARMS


_FIELDS = {
    "intersection": (np.int64, (150,)), "union": (np.int64, (150,)),
    "correct": (np.int64, ()), "pixels": (np.int64, ()),
    "hits": (np.int64, ()), "targets": (np.int64, ()),
    "sites": (np.int64, (72,)), "masks": ("U64", ()), "features": ("U64", ()),
}
_CENTERS = grid(72)


def _check_sites(ids, arm):
    if not isinstance(ids, np.ndarray) or ids.dtype != np.int64:
        raise ValueError("Expected int64 tile IDs")
    require_layout(ids, 72)
    if arm == "grid":
        if not np.array_equal(ids, _CENTERS):
            raise ValueError("Grid placement changed")
    elif arm not in ("native", "matched"):
        if (np.abs(ids // 37 - _CENTERS // 37).max() > 1
                or np.abs(ids % 37 - _CENTERS % 37).max() > 1):
            raise ValueError("Site outside its ordered tile")


def _identity(keys, rank, seed, arm, smoke):
    return dict(rank=np.asarray(rank), seed=np.asarray(seed), arm=np.asarray(arm),
                smoke=np.asarray(smoke), ids=np.asarray(keys[rank::4]))


def _checksum(fields):
    """Bind the verified prediction rows and their order before serialization."""
    h = sha256()
    for name, array in sorted(fields.items()):
        h.update(f"{name} {array.dtype.str} {array.shape}\n".encode())
        h.update(array.tobytes())
    return h.hexdigest()


@torch.no_grad()
@_fp32_matmuls()
def evaluation_rank(request, evaluation, seed, arm, root, rank, *, smoke=False):
    """Independently verify each B1 request before opening its target mask."""
    if type(rank) is not int or rank not in range(4) or arm not in ARMS:
        raise ValueError("Invalid tile evaluation rank or arm")
    if request.seed != seed:
        raise ValueError("Tile request uses a different selector seed")
    full = _keys([r.id for r in evaluation], seed, False)
    keys = _keys(full, seed, smoke)
    path = Path(root) / f"evaluation-{rank}.npz"
    if path.exists():
        raise FileExistsError(path)
    dataset = DenseDataset(evaluation[:len(keys)], "ade")
    fields = _identity(keys, rank, seed, arm, smoke)
    fields.update(head=np.asarray(fingerprint(request.model.transfer.heads[seed - 42])),
                  readout=np.asarray(fingerprint(request.probe)))
    rows = []
    for i in range(rank, len(keys), 4):
        rgb = _rgb(evaluation[i])
        ids, mask, features = request.predict(rgb, keys[i], arm)
        _check_sites(ids, arm)
        if (not isinstance(mask, torch.Tensor) or mask.device.type != "cpu" or mask.dtype != torch.uint8
                or mask.shape != (1, 518, 518) or mask.max().item() >= 150
                or not isinstance(features, torch.Tensor) or features.shape != (1, 72, 768)
                or features.dtype != torch.float32):
            raise ValueError("Invalid tile B1 mask or features")
        if request.verify(rgb, keys[i], arm, ids, mask, features) is False:
            raise ValueError("Independent tile prediction check failed")
        image, target, key = dataset[i]
        if key != keys[i] or target.shape != (518, 518) or not torch.equal(request.prepare(rgb)[0], image):
            raise ValueError("Tile image, mask or preprocessing changed")
        rows.append(dict(sites=ids.copy(), features=feature_hash(features),
                         **_score(evaluation[i], target, mask.contiguous(), ids)))
    for field, (dtype, _) in _FIELDS.items():
        fields[field] = np.asarray([row[field] for row in rows], dtype=dtype)
    with open(path, "xb", opener=lambda p, f: os.open(p, f, 0o600)) as stream:
        np.savez(stream, checksum=_checksum(fields), **fields)


def _read_shards(root, keys, seed, arm, smoke):
    arrays = {k: np.empty((len(keys), *shape), dtype=dtype) for k, (dtype, shape) in _FIELDS.items()}
    hashes, states = [], set()
    for rank in range(4):
        path = Path(root) / f"evaluation-{rank}.npz"
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing or substituted tile shard")
        raw = path.read_bytes()
        hashes.append(sha256(raw).hexdigest())
        identity = _identity(keys, rank, seed, arm, smoke)
        names = set(identity) | set(arrays) | {"head", "readout", "checksum"}
        with np.load(BytesIO(raw), allow_pickle=False) as z:
            if set(z.files) != names or len(z.files) != len(names):
                raise ValueError("Unexpected tile shard fields")
            values = dict(z)
        checksum = values.pop("checksum")
        if checksum.shape or checksum.dtype != "U64" or checksum.item() != _checksum(values):
            raise ValueError("Tile shard checksum changed")
        for name, expected in identity.items():
            if values[name].dtype != expected.dtype or not np.array_equal(values[name], expected):
                raise ValueError("Tile rank, seed, arm, smoke flag or recipient order changed")
        for name, out in arrays.items():
            data = values[name]
            if data.shape != out[rank::4].shape or data.dtype != out.dtype:
                raise ValueError(f"Invalid tile field {name}")
            out[rank::4] = data
        if any(values[k].shape or values[k].dtype != "U64" for k in ("head", "readout")):
            raise ValueError("Invalid tile model fingerprint")
        stamps = (values["head"].item(), values["readout"].item())
        for stamp in (*stamps, *values["masks"], *values["features"]):
            if not isinstance(stamp, str) or not re.fullmatch("[0-9a-f]{64}", stamp):
                raise ValueError("Invalid tile fingerprint")
        states.add(stamps)
    if len(states) != 1:
        raise ValueError("Mixed tile head or readout states")
    return arrays, hashes, states.pop()


def _metrics(rows, scenes, smoke):
    inter, union = rows["intersection"], rows["union"]
    pixels, correct = rows["pixels"], rows["correct"]
    if (pixels.min() < 0 or pixels.max() > 518**2 or inter.min() < 0 or (inter > union).any()
            or (union > pixels[:, None]).any() or not np.array_equal(inter.sum(1), correct)
            or not np.array_equal(correct + union.sum(1), 2 * pixels)):
        raise ValueError("Inconsistent tile pixel counts")
    total = int(pixels.sum())
    if not total or (not smoke and total != 488_668_796):
        raise ValueError("Invalid tile pixel population")
    metrics = {
        "eval/images": len(scenes), "eval/scenes": len(set(scenes)), "eval/verified": len(scenes),
        "eval/miou_pct": 100 * miou(np.stack((inter, union), axis=1)),
        "eval/pixel_accuracy_pct": 100 * int(correct.sum()) / total,
    }
    for name, threshold, expected in (("small", 3, (1356, 10615)), ("crowded", 6, (810, 8489))):
        keep = rows["targets"] >= threshold
        images = int(keep.sum())
        targets = int(rows["targets"][keep].sum())
        hits = int(rows["hits"][keep].sum())
        if not smoke and (images, targets) != expected:
            raise ValueError("Changed tile component population")
        metrics[f"eval/{name}_images"] = images
        metrics[f"eval/{name}_targets"] = targets
        metrics[f"eval/{name}_hits"] = hits
        if targets:
            metrics[f"eval/{name}_recall_pct"] = 100 * hits / targets
    return metrics


def collect(root, keys, scenes, seed, arm, *, smoke=False):
    """Return private aligned rows and a separate, aggregate-only execution proof."""
    full = _keys(keys, seed, False)
    scenes = list(scenes)
    if (arm not in ARMS or type(smoke) is not bool or len(scenes) != len(full)
            or any(not isinstance(s, str) or not s.strip() for s in scenes) or len(set(scenes)) != 2010):
        raise ValueError("Expected registered arm and full aligned calibration scenes")
    labels = component_grid(Path("personal"), full, scenes, seed)
    keys = _keys(full, seed, smoke)
    rows, hashes, (head, readout) = _read_shards(root, keys, seed, arm, smoke)
    for ids in rows["sites"]:
        _check_sites(ids, arm)
    targets, visits = component_hits(labels[:len(keys)], rows["sites"][:, None], budgets={arm: 72})
    if (not np.array_equal(targets, rows["targets"])
            or not np.array_equal(np.count_nonzero(visits[:, 0], axis=1), rows["hits"])):
        raise ValueError("Tile component counts disagree with authenticated labels")
    metrics = _metrics(rows, scenes[:len(keys)], smoke)
    return rows, dict(metrics=metrics, shards=hashes, head_sha256=head, probe_sha256=readout,
                      pixels=int(rows["pixels"].sum()),
                      correct=int(rows["correct"].sum()))
