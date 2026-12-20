"""Frozen fit-only component hits and owner/rank-matched location controls."""

from hashlib import sha256
import json

import numpy as np
import torch

from .dense_disruption import GRID, K, require_d2
from .dense_hybrid import native
from .softwhere_experiment_utils import PATCH_SIZE, connected_components


_MAPS, _BAND = 4, 6
_QUOTA = K // _MAPS
_SIZE = GRID * PATCH_SIZE
_BINS = 151 * np.arange(GRID**2, dtype=np.int32).reshape(GRID, 1, GRID, 1)
_SPLITS = (1 / np.arange(1, 26)).astype(np.float32)
_DTYPES = dict(anchor_sites=np.int64, anchor_logp=np.float32, anchor_mass=np.float32,
               shuffled_mass=np.float32, anchor_count=np.int64)


def _component_labels(target: np.ndarray) -> np.ndarray:
    """Reproduce _labels(_patch_modes(raw)) on an already aligned CPU crop."""
    # Restore ADE raw IDs before histogramming. Void votes and wins ties,
    # while training class zero is a real class with raw ID one.
    raw = target.astype(np.int32) + 1
    raw[target == 255] = 0
    bins = raw.reshape(GRID, PATCH_SIZE, GRID, PATCH_SIZE)
    bins += _BINS
    counts = np.bincount(bins.ravel(), minlength=GRID**2 * 151)
    modes = counts.reshape(GRID, GRID, 151).argmax(axis=-1)
    labels = np.full(GRID**2, -1, dtype=np.int16)
    for index, component in enumerate(connected_components(modes, 3, 25)):
        labels[list(component)] = index
    return labels


def _weights(targets, sites):
    mass = np.zeros(sites.shape, dtype=np.float32)
    count = np.zeros(len(sites), dtype=np.int64)
    for i, (target, picks) in enumerate(zip(targets, sites, strict=True)):
        labels = _component_labels(target)
        if int(labels.max()) + 1 < 6:
            continue
        chosen = labels[picks]
        hits = chosen >= 0
        # Group hits across the entire layout, including other owner maps.
        ids, inverse, sizes = np.unique(chosen[hits], return_inverse=True, return_counts=True)
        mass[i, hits] = _SPLITS[sizes[inverse] - 1]
        count[i] = len(ids)
    return mass, count


def _bands(mass):
    return mass.reshape(len(mass), _MAPS, _QUOTA // _BAND, _BAND)


def _shuffle(mass, keys, seed):
    """Gather by PCG64 permutation. Image, zero-based owner and band fix each draw."""
    source = _bands(mass)
    result = source.copy()
    # Constant bands are unchanged under every permutation. Independent
    # streams make skipping those draws immaterial to every other band.
    for i, owner, band in np.argwhere((source != source[..., :1]).any(-1)).tolist():
        payload = json.dumps([keys[i], seed, owner, band], separators=(",", ":"), ensure_ascii=False)
        state = int.from_bytes(sha256(payload.encode("utf-8")).digest(), "big")
        rng = np.random.Generator(np.random.PCG64(state))
        result[i, owner, band] = rng.permutation(source[i, owner, band])
    return result.reshape(mass.shape)


def _check_keys(keys, seed):
    if (type(seed) is not int or seed not in (42, 43)
            or not isinstance(keys, (list, tuple, np.ndarray))
            or (isinstance(keys, np.ndarray) and keys.ndim != 1) or not len(keys)
            or not all(isinstance(k, str) and k for k in keys) or len(set(keys)) != len(keys)):
        raise ValueError("Expected a registered seed and distinct nonempty fit keys")


@torch.no_grad()
def anchors(maps: torch.Tensor, sites: np.ndarray, target: torch.Tensor,
            keys, seed: int) -> dict[str, np.ndarray]:
    """Price all 72 frozen sites on the selector device, including zero-mass slots."""
    _check_keys(keys, seed)
    n = len(keys)
    if (n != 8 or not isinstance(maps, torch.Tensor) or maps.dtype != torch.float32
            or maps.shape != (n, _MAPS, GRID**2) or not isinstance(sites, np.ndarray)
            or sites.dtype != np.int64 or sites.shape != (n, K)):
        raise ValueError("Expected eight aligned FP32 maps and int64 K72 layouts")
    if (not isinstance(target, torch.Tensor) or target.device.type != "cpu"
            or target.shape != (n, _SIZE, _SIZE)
            or target.dtype not in (torch.uint8, torch.int16, torch.int32, torch.int64)):
        raise ValueError("Expected aligned integer CPU masks")
    crops = target.numpy()
    if ((crops != 255) & ((crops < 0) | (crops >= 150))).any():
        raise ValueError("Invalid zero-based ADE labels")
    # Check ties on the original FP32 scores. Log-softmax rounding can
    # collapse two distinct scores and cannot reconstruct those ties later.
    scores = maps.detach().cpu().numpy()
    if any(not np.array_equal(native(row), ids) for row, ids in zip(scores, sites, strict=True)):
        raise ValueError("Wrong ordered frozen D2 picks")
    picks = sites.copy()
    indices = torch.from_numpy(picks).to(maps.device).reshape(n, _MAPS, _QUOTA)
    with torch.autocast(maps.device.type, enabled=False):
        logp = torch.log_softmax(maps / 0.25, dim=-1).gather(2, indices).flatten(1).cpu().numpy()
    if not np.isfinite(logp).all():
        raise ValueError("Nonfinite frozen log probabilities")
    mass, count = _weights(crops, picks)
    return dict(anchor_sites=picks, anchor_logp=logp, anchor_mass=mass,
                shuffled_mass=_shuffle(mass, keys, seed), anchor_count=count)


def _check_arrays(data):
    if not isinstance(data, dict) or data.keys() != _DTYPES.keys():
        raise ValueError("Expected exactly five retention arrays")
    count = data["anchor_count"]
    if not isinstance(count, np.ndarray) or count.ndim != 1 or not count.size:
        raise ValueError("Expected per-image component counts")
    for name, dtype in _DTYPES.items():
        a = data[name]
        shape = (len(count),) if name == "anchor_count" else (len(count), K)
        if not isinstance(a, np.ndarray) or a.shape != shape or a.dtype != dtype:
            raise ValueError(f"Invalid retention column {name}")
    require_d2(data["anchor_sites"])
    logp = data["anchor_logp"].reshape(-1, _QUOTA)
    if (not np.isfinite(logp).all() or (logp > 0).any() or (np.diff(logp, axis=1) > 0).any()
            or (np.exp(logp.astype(np.float64)).sum(1) > 1 + 1e-5).any()):
        raise ValueError("Invalid frozen owner log probabilities or rank order")
    mass, shuffled = data["anchor_mass"], data["shuffled_mass"]
    if not np.isin(mass, np.append(_SPLITS, np.float32(0))).all():
        raise ValueError("Invalid component weight")
    components = np.zeros_like(count)
    for h, value in enumerate(_SPLITS, 1):
        hits = np.count_nonzero(mass == value, axis=1)
        if (hits % h).any():
            raise ValueError("Incomplete equal-mass component split")
        components += hits // h
    if not np.array_equal(components, count):
        raise ValueError("Mass does not match covered component count")
    if not np.array_equal(np.sort(_bands(mass)), np.sort(_bands(shuffled))):
        raise ValueError("Shuffle changed an owner or rank band")


def validate_anchors(data, keys, seed: int) -> None:
    """Check batch or shard invariants and exact keyed placement before cache use."""
    _check_keys(keys, seed)
    _check_arrays(data)
    if len(data["anchor_count"]) != len(keys):
        raise ValueError("Mismatched anchor keys")
    if not np.array_equal(_shuffle(data["anchor_mass"], keys, seed), data["shuffled_mass"]):
        raise ValueError("Wrong keyed placement of shuffled weights")


def summarize_anchors(data) -> dict[str, int | float]:
    """Aggregate component-equivalent mass, support overlap and unchanged strata."""
    _check_arrays(data)
    a, b = (data[name].astype(np.float64) for name in ("anchor_mass", "shuffled_mass"))
    count = data["anchor_count"]
    positive, hit = count > 0, a > 0
    same = a == b
    occupied = _bands(hit).any(-1)
    unchanged = _bands(same).all(-1)
    return dict(
        images=len(count), positive_images=int(positive.sum()), components=int(count.sum()),
        hits=int(hit.sum()), mass=float(a.sum()), shuffled_mass=float(b.sum()),
        moved_mass=float(np.abs(a - b).sum() / 2), overlap_mass=float(np.minimum(a, b).sum()),
        overlap_hits=int((hit & (b > 0)).sum()), unchanged_hits=int((hit & same).sum()),
        unchanged_mass=float(a[same].sum()),
        unchanged_positive_images=int((positive & same.all(1)).sum()),
        bands=occupied.size, positive_bands=int(occupied.sum()), unchanged_bands=int(unchanged.sum()),
        unchanged_positive_bands=int((occupied & unchanged).sum()),
    )
