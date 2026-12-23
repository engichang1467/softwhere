"""Batch-one K72 placement with fresh recipient scores and fixed tile geometry."""

import numpy as np
import torch

from .dense_budget import BudgetRequest, grid, require_layout
from .dense_budget_score import audit_prediction
from .dense_policies import _selector_precision
from .dense_readout import dense_argmax


ARMS = ("grid", "native", "matched", "soft", "soft_shift", "teacher", "teacher_shift")
_REFERENCE = {"grid": "grid72", "native": "soft72", "matched": "matched72"}


def candidates() -> np.ndarray:
    """Row-major cells, then increasing flat site ID within each cell."""
    return grid(72)[:, None] + np.array([-38, -37, -36, -1, 0, 1, 36, 37, 38], dtype=np.int64)


def _choose(maps: torch.Tensor, cells: torch.Tensor, shift: bool) -> torch.Tensor:
    """Parallel local decisions. The first maximum wins even across tied maps."""
    field = maps.amax(dim=1)[0] if maps.size(1) == 4 else maps[0, 0]
    local = field.index_select(0, cells.flatten()).reshape(72, 9)
    offsets = local.argmax(dim=1, keepdim=True)
    if shift:
        offsets = torch.cat((offsets[36:], offsets[:36]))
    return cells.gather(1, offsets).reshape(1, 72)


class TileRequest(BudgetRequest):
    """Keep the three historical controls intact and cache only fixed geometry."""

    def __init__(self, model, probe, seed, device):
        if seed not in (42, 43):
            raise ValueError("Expected a registered tile seed")
        super().__init__(model, probe, seed, torch.device(device))
        cells = candidates()
        # Derive the audit neighborhoods independently from the registered centers.
        lattice = np.arange(37**2, dtype=np.int64).reshape(37, 37)
        self._oracle = np.stack([lattice[r-1:r+2, c-1:c+2].ravel()
                                 for r in (2, 6, 11, 16, 20, 25, 30, 34)
                                 for c in range(2, 35, 4)])
        if not np.array_equal(cells, self._oracle) or np.unique(cells).size != 648:
            raise ValueError("Unexpected tile geometry")
        self._cells = torch.from_numpy(cells).to(self.device)

    def _check(self, picked, mask, features):
        require_layout(picked, 72)
        if (picked.dtype != np.int64 or features.shape != (1, 72, 768)
                or features.dtype != torch.float32):
            raise ValueError("Unexpected K72 sites or features")
        if (self.endpoint.replays or mask.shape != (1, 518, 518) or mask.device.type != "cpu"
                or mask.dtype != torch.uint8):
            raise ValueError("Unexpected mask or bounded endpoint replay")

    @torch.no_grad()
    def predict(self, rgb, key, method):
        if method not in ARMS:
            raise ValueError("Unknown tile method")
        if method in _REFERENCE:
            picked, mask, features = super().predict(rgb, key, _REFERENCE[method])
        else:
            images = self.prepare(rgb).to(self.device)
            soft = method in ("soft", "soft_shift")
            with _selector_precision(self.device):
                prefix, maps = self.model._scores(images, f"t2{self.seed}_d2" if soft else "lookwhere_nms")
                if (prefix.ndim != 3 or prefix.shape[:2] != (1, 5) or prefix.dtype != torch.float32
                        or maps.shape != (1, 4 if soft else 1, 37**2) or maps.dtype != torch.float32
                        or maps.device != images.device or prefix.device != images.device):
                    raise ValueError("Unexpected recipient prefix or FP32 score maps")
                finite = torch.isfinite(maps).all()
                sites = _choose(maps, self._cells, method.endswith("_shift"))
            features, logits = self.extract(images, prefix, sites)
            mask = self.endpoint(logits)
            # Check all scores, including off-tile sites, in the same transfer as the IDs.
            picked = sites[0].masked_fill(~finite, -1).cpu().numpy()
            if picked[0] < 0:
                raise ValueError("Nonfinite selector scores")
        self._check(picked, mask, features)
        return picked, mask, features

    @torch.no_grad()
    def verify(self, rgb, key, method, picked, mask, features) -> None:
        """Outside profiling, re-score the recipient and check every full-logit mask pixel."""
        if method not in ARMS:
            raise ValueError("Unknown tile method")
        self._check(picked, mask, features)
        if method in _REFERENCE:
            return audit_prediction(self, rgb, _REFERENCE[method], picked, mask, features)

        family = "matched" if method.startswith("teacher") else "soft"
        _, scores = self.scores(self.prepare(rgb).to(self.device), family)
        values = scores[0][:, self._oracle].max(axis=0)
        ranks = np.argsort(-values, axis=1, kind="stable")[:, 0]
        if method in ("soft_shift", "teacher_shift"):
            ranks = np.roll(ranks.reshape(8, 9), 4, axis=0).ravel()
        expected = self._oracle[np.arange(72), ranks]
        if not np.array_equal(picked, expected):
            raise ValueError("Tile ordering disagrees with independent ranking")
        live = dense_argmax(features, torch.from_numpy(expected[None]).to(self.device), self.probe)
        if not torch.equal(mask, live.to(torch.uint8).cpu()):
            raise ValueError("Bounded mask differs from the live full-logit check")
