"""Live, mixed-length batch-one paths. Only fixed grids cache geometry."""

import hashlib
import numpy as np
import torch

from .dense_disruption import _BLOCK
from .dense_engine import _features
from .dense_hybrid import native
from .dense_hybrid_latency import Request, static_grid
from .dense_policies import _centers, _grid, _host_scores, _selector_precision
from .dense_rank_fill import fill
from .dense_readout import _neighbor_plan, dense_argmax


BUDGETS = dict(soft_rank72=72, soft_full64=64, soft_skip64=64, soft_native72=72,
               matched64=64, matched72=72, grid64=64, grid72=72)
METHODS = tuple(BUDGETS)
# These are slots, not the first 64 entries of a flattened four-map layout.
ANCHORS = np.arange(72).reshape(4, 18)[:, :16].flatten()
ANCHORS.flags.writeable = False
ARCHIVE = dict(soft_rank72="soft_rank8", soft_native72="soft_native",
               matched72="matched_native", grid72="grid")


def layout(scores, key, seed, method):
    if method in ("matched64", "matched72") and len(scores) == 1:
        return native(scores, k=BUDGETS[method])
    if method not in METHODS[:4] or len(scores) != 4:
        raise ValueError("Unexpected method or score shape")
    picked = native(scores)
    if method in ("soft_rank72", "soft_full64"):
        picked = fill(picked, scores, "rank8", key, seed)
    return picked[ANCHORS] if BUDGETS[method] == 64 else picked


def grid64():
    centers = _centers(8)
    return (centers[:, None] * 37 + centers).flatten().numpy()


def encode_sites(rows, *, budgets=BUDGETS):
    """Only on the host, after inference. Preserve the existing 72-wide receipt format."""
    packed = np.full((len(rows), len(budgets), 72), -1, dtype=np.int64)
    for i, row in enumerate(rows):
        for j, (pick, width) in enumerate(zip(row, budgets.values(), strict=True)):
            if pick.shape != (width,) or pick.dtype.kind not in "iu":
                raise ValueError("Wrong number or type of actual patch IDs")
            packed[i, j, :width] = pick
    return packed


def audit_layouts(sites, keys, seed):
    if (sites.shape != (len(keys), len(METHODS), 72) or sites.dtype.kind != "i"
            or not len(keys) or seed not in (42, 43)):
        raise ValueError("Bad physical site panel")
    for j, width in enumerate(BUDGETS.values()):
        values = sites[:, j, :width]
        if values.min() < 0 or values.max() >= 37**2 or (sites[:, j, width:] != -1).any():
            raise ValueError("Unexpected ID or invalid host-only suffix")
        for row in values.tolist():
            blocked = set()
            for idx in row:
                if idx in blocked:
                    raise ValueError("Duplicate site or D2 violation")
                blocked.update(_BLOCK[idx])
    rank, full, skip, original, mate, matched, square, grid = sites.transpose(1, 0, 2)
    # Independent derivation of the anchor positions from the two K72 paths.
    for source in (rank, original):
        if not np.array_equal(source.reshape(-1, 4, 18)[:, :, :16], full[:, :64].reshape(-1, 4, 16)):
            raise ValueError("Changed protected anchors")
    if (not np.array_equal(full, skip) or not np.array_equal(mate[:, :64], matched[:, :64])
            or np.any(square[:, :64] != grid64()) or np.any(grid != _grid(72).numpy())):
        raise ValueError("Unexpected K64 equivalence or grid layout")


class PhysicalRequest(Request):
    """The physical gather is before sparse transformer blocks and interpolation."""

    def __init__(self, model, probe, seed, device):
        super().__init__(model, probe, seed, device)
        square = grid64()
        ids = torch.from_numpy(square[None]).to(device)
        plan = _neighbor_plan(ids.int(), torch.ones_like(ids, dtype=torch.bool), 37, torch.float32)
        self.grids = {"grid64": (square, ids, plan), "grid72": (self.grid, self.sites, self.plan)}

    def select(self, images, key, method):
        with _selector_precision(self.device):
            if method in self.grids:
                return self._prefix(images), *self.grids[method]
            head = f"t2{self.seed}_d2" if method.startswith("soft_") else "lookwhere_nms"
            prefix, maps = self.model._scores(images, head)
            pick = layout(_host_scores(maps)[0].numpy(), key, self.seed, method)
            return prefix, pick, torch.from_numpy(pick[None]).to(self.device), None

    @torch.no_grad()
    def predict(self, rgb, key, method):
        images = self.prepare(rgb).to(self.device)
        prefix, picked, sites, plan = self.select(images, key, method)
        features = _features(self.model, images, prefix, sites)
        if sites.shape != (1, BUDGETS[method]) or features.shape[:2] != sites.shape:
            raise ValueError("Unexpected physical extraction width")
        mask = (dense_argmax(features, sites, self.probe) if plan is None
                else static_grid(features, self.probe, plan))
        return picked, mask.to(torch.uint8).cpu(), features

    def __call__(self, rgb, key, method):
        picked, mask, _ = self.predict(rgb, key, method)
        return picked, mask


def feature_hash(features):
    host = features.detach().float().contiguous().cpu().numpy()
    if not np.isfinite(host).all():
        raise ValueError("Nonfinite B1 features")
    return hashlib.sha256(host).hexdigest()


@torch.no_grad()
def inspect_widths(request, rgb, key, *, budgets=BUDGETS):
    """Observe the real tensors at the ViT boundary once per chip, outside timing."""
    extractor = request.model.transfer.model.extractor
    before, inside, result = [], [], {}

    def capture_inputs(module, args):
        _, prefix, indices = args[:3]
        before.append((prefix.shape[1], indices.detach().cpu().numpy().copy()))

    def capture_sequence(module, args):
        inside.append(list(args[0].shape))

    handle = extractor.register_forward_pre_hook(capture_inputs)
    blocks = extractor.model.blocks.register_forward_pre_hook(capture_sequence)
    try:
        for method, width in budgets.items():
            before.clear()
            inside.clear()
            chosen, mask, features = request.predict(rgb, key, method)
            (prefix, actual), = before
            expected = [1, prefix + width, features.shape[2]]
            if (prefix <= 0 or not np.array_equal(actual, chosen[None]) or inside != [expected]
                    or features.shape[:2] != (1, width) or mask.shape != (1, 518, 518)):
                raise ValueError("Transformer received an unexpected physical sequence")
            if method in request.grids:
                dynamic = dense_argmax(features, request.grids[method][1], request.probe)
                if not torch.equal(mask, dynamic.to(torch.uint8).cpu()):
                    raise ValueError("Static interpolation disagrees with live projection")
            result[method] = dict(prefix=prefix, sequence=inside[0], sparse=list(features.shape))
    finally:
        handle.remove()
        blocks.remove()
    return result
