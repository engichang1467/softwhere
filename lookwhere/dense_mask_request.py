"""Fresh physical requests and untimed observations at the ViT boundary."""

import numpy as np
import torch

from .dense_engine import _features
from .dense_hybrid_latency import static_grid, static_scores
from .dense_mask_ops import ColumnProjection, MaskEndpoint
from .dense_physical import BUDGETS, METHODS, PhysicalRequest
from .dense_readout import _grid_logits, dense_argmax
from .device_utils import amp_autocast


VARIANTS = ("base", "mask", "project", "both")
CHANGES = VARIANTS[1:]
LABELS = tuple(f"{v}__{m}" for v in VARIANTS for m in METHODS)


class Replay(PhysicalRequest):
    """The base arm runs the unchanged physical predict method."""

    def __init__(self, model, probe, seed, device):
        super().__init__(model, probe, seed, device)
        self.project = ColumnProjection(model.transfer.model.extractor.model, dtype=torch.bfloat16)
        # All three fullgraph implementations changed real warmup labels.
        self.endpoint = MaskEndpoint(device, "bounded")

    @torch.no_grad()
    def predict(self, rgb, key, label):
        variant, method = label.split("__")
        if variant not in VARIANTS or method not in BUDGETS:
            raise ValueError("Unknown physical request")
        if variant == "base":
            return super().predict(rgb, key, method)
        images = self.prepare(rgb).to(self.device)
        prefix, picked, sites, plan = self.select(images, key, method)
        if variant in ("project", "both"):
            with amp_autocast(images.device):
                features = self.model.extract(images, prefix, sites, projection=self.project)
            if features.device != images.device or not features.is_floating_point():
                raise ValueError("Incorrect projected features")
            features = features.float()
        else:
            features = _features(self.model, images, prefix, sites)
        if sites.shape != (1, BUDGETS[method]) or features.shape[:2] != sites.shape:
            raise ValueError("Unexpected physical extraction width")
        if variant in ("mask", "both"):
            with torch.autocast(features.device.type, enabled=False):
                scores = (_grid_logits(features, sites, self.probe, 37, None, True)
                          if plan is None else static_scores(features, self.probe, plan))
            return picked, self.endpoint(scores), features
        mask = (dense_argmax(features, sites, self.probe) if plan is None
                else static_grid(features, self.probe, plan))
        return picked, mask.to(torch.uint8).cpu(), features


def expected_shapes():
    shapes = {}
    for label in LABELS:
        variant, method = label.split("__")
        width = BUDGETS[method]
        compact = variant in ("project", "both")
        shapes[label] = dict(prefix=5, sequence=[1, width + 5, 768], sparse=[1, width, 768],
                             projected=width if compact else 1369)
    return shapes


@torch.no_grad()
def observe(request, rgb, key):
    """Check every implementation on each chip with no hooks left in the benchmark."""
    extractor = request.model.transfer.model.extractor
    inputs, projected, tokens, shapes, base = [], [], [], {}, {}

    def capture_inputs(module, args):
        inputs.append((args[1].shape[1], args[2].cpu().numpy().copy()))

    def capture_projection(module, args, result):
        if result.dtype != torch.bfloat16:
            raise ValueError("Projection left BF16")
        tokens = result if module is request.project else result.flatten(2).transpose(1, 2)
        projected.append(tokens.detach().cpu())

    def capture_blocks(module, args):
        tokens.append(args[0].detach().cpu())

    hooks = []
    try:
        hooks.append(extractor.register_forward_pre_hook(capture_inputs))
        hooks.append(extractor.model.patch_embed.proj.register_forward_hook(capture_projection))
        hooks.append(request.project.register_forward_hook(capture_projection))
        hooks.append(extractor.model.blocks.register_forward_pre_hook(capture_blocks))
        for label in LABELS:
            variant, method = label.split("__")
            ids, mask, features = request.predict(rgb, key, label)
            (prefix, actual), = inputs
            sequence, = tokens
            raw, = projected
            width = raw.shape[1]
            raw = raw if width == len(ids) else raw[:, ids]
            if not np.array_equal(actual, ids[None]) or not torch.isfinite(sequence).all():
                raise ValueError("Invalid IDs or transformer input")
            if variant == "base":
                base[method] = (ids, mask, features.cpu(), sequence, raw)
            else:
                original, expected, sparse, before, projected_ref = base[method]
                if not torch.equal(projected_ref, raw):
                    raise ValueError(f"Unmatched raw projections on {label}")
                if (not np.array_equal(ids, original) or not torch.equal(mask, expected)
                        or not torch.equal(features.cpu(), sparse) or not torch.equal(sequence, before)):
                    raise ValueError(f"Unmatched {label}: sites={not np.array_equal(ids, original)}, "
                                     f"pixels={int((mask != expected).sum())}, "
                                     f"features={int((features.cpu() != sparse).sum())}, "
                                     f"input={int((sequence != before).sum())}")
            shapes[label] = dict(prefix=prefix, sequence=list(sequence.shape),
                                 sparse=list(features.shape), projected=width)
            inputs.clear()
            projected.clear()
            tokens.clear()
    finally:
        for h in hooks:
            h.remove()
    if shapes != expected_shapes() or request.endpoint.replays:
        raise ValueError("Physical observation failed")
    return shapes
