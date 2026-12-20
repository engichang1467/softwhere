"""Fresh equal-quota inference and the historical anchor shortcut at physical B1."""

import numpy as np
import torch

from .dense_disruption import _BLOCK
from .dense_engine import _features
from .dense_hybrid import _ordered_d2
from .dense_hybrid_latency import static_scores
from .dense_mask_ops import MaskEndpoint
from .dense_physical import ANCHORS, PhysicalRequest, grid64
from .dense_policies import _centers, _grid, _host_scores, _selector_precision
from .dense_readout import _grid_logits, _neighbor_plan


WIDTHS = (16, 32, 48, 64, 72)
BUDGETS = {f"{family}{k}": k for family in ("soft", "matched", "grid") for k in WIDTHS}
BUDGETS["skip64"] = 64
METHODS = tuple(BUDGETS)
HISTORICAL = dict(soft72="soft_native72", skip64="soft_skip64", matched64="matched64",
                  matched72="matched72", grid64="grid64", grid72="grid72")


def grid(k):
    if k in (16, 72):
        return _grid(k).numpy()
    if k == 64:
        return grid64()
    if k not in (32, 48):
        raise ValueError("Unregistered grid")
    rows = {32: 6, 48: 7}[k]
    n, extra = divmod(k, rows)
    wider = {(2 * j + 1) * rows // (2 * extra) for j in range(extra)}
    return torch.cat([y * 37 + _centers(n + (i in wider))
                      for i, y in enumerate(_centers(rows))]).numpy()


def layout(scores, method):
    """Prefixes of K72 are valid only for one-map selection and the explicit bridge."""
    maps = 1 if method.startswith("matched") else 4
    if (method not in BUDGETS or method.startswith("grid") or scores.shape != (maps, 37**2)
            or scores.dtype != np.float32 or not np.isfinite(scores).all()):
        raise ValueError("Expected a registered method and its finite FP32 maps")
    if method == "skip64":
        return _ordered_d2(scores, 72)[ANCHORS]
    return _ordered_d2(scores, BUDGETS[method])


def require_layout(sites, k):
    if (sites.shape != (k,) or sites.dtype.kind not in "iu"
            or sites.min() < 0 or sites.max() >= 37**2):
        raise ValueError("Invalid site width, type or range")
    blocked = set()
    for site in sites.tolist():
        if site in blocked:
            raise ValueError("Duplicate or D2 conflict")
        blocked.update(_BLOCK[site])


def expected_shapes():
    return {m: dict(prefix=5, sequence=[1, k+5, 768], sparse=[1, k, 768]) for m, k in BUDGETS.items()}


class BudgetRequest(PhysicalRequest):
    """Only fixed grids cache indices and their interpolation plans."""

    def __init__(self, model, probe, seed, device):
        super().__init__(model, probe, seed, device)
        self.endpoint = MaskEndpoint(device, "bounded")
        for k in (16, 32, 48):
            fixed = grid(k)
            ids = torch.from_numpy(fixed[None]).to(device)
            plan = _neighbor_plan(ids.int(), torch.ones_like(ids, dtype=torch.bool), 37, torch.float32)
            self.grids[f"grid{k}"] = fixed, ids, plan

    def scores(self, images, family):
        name = "lookwhere_nms" if family == "matched" else f"t2{self.seed}_d2"
        with _selector_precision(self.device):
            prefix, maps = self.model._scores(images, name)
            return prefix, _host_scores(maps).numpy()

    def select(self, images, key, method):
        if method in self.grids:
            with _selector_precision(self.device):
                return self._prefix(images), *self.grids[method]
        prefix, scores = self.scores(images, method[:-2])
        pick = layout(scores[0], method)
        return prefix, pick, torch.from_numpy(pick[None]).to(self.device), None

    def extract(self, images, prefix, sites, plan=None):
        features = _features(self.model, images, prefix, sites)
        if features.shape != (*sites.shape, 768):
            raise ValueError("Physical extraction width changed")
        with torch.autocast(self.device.type, enabled=False):
            logits = (_grid_logits(features, sites, self.probe, 37, None, True)
                      if plan is None else static_scores(features, self.probe, plan))
        return features, logits

    @torch.no_grad()
    def predict(self, rgb, key, method):
        images = self.prepare(rgb).to(self.device)
        prefix, picked, sites, plan = self.select(images, key, method)
        if sites.shape != (1, BUDGETS[method]):
            raise ValueError("Unexpected B1 layout")
        features, logits = self.extract(images, prefix, sites, plan)
        return picked, self.endpoint(logits), features


def encode_panel(rows):
    """Use -1 only for unconsumed columns of host-side receipts."""
    return np.stack([[np.pad(ids, (0, 72-k), constant_values=-1)
                      for ids, k in zip(row, BUDGETS.values(), strict=True)] for row in rows])


@torch.no_grad()
def observe(request, rgb, key):
    """Record actual sparse transformer inputs without changing the #52 pinned operators."""
    extractor = request.model.transfer.model.extractor
    sites, sequence, shapes = [], [], {}

    def capture(module, args):
        sites.append((args[1].shape[1], args[2].detach().cpu().numpy()))

    def tokens(module, args):
        sequence.append(list(args[0].shape))

    with (extractor.register_forward_pre_hook(capture),
          extractor.model.blocks.register_forward_pre_hook(tokens)):
        for m in METHODS:
            chosen, mask, features = request.predict(rgb, key, m)
            (n, ids), = sites
            width, = sequence
            if not np.array_equal(ids, chosen[None]) or mask.shape != (1, 518, 518):
                raise ValueError("Extractor received unexpected sites")
            shapes[m] = dict(prefix=n, sequence=width, sparse=list(features.shape))
            sites.clear()
            sequence.clear()
    if shapes != expected_shapes():
        raise ValueError("Incorrect transformer boundary")
    return shapes
