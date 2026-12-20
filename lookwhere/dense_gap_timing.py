"""Controlled B1 timing paths. The cached paths are deliberately non-deployable."""

import hashlib
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import dense_ranked
from .dense_audit import digest, write_json
from .dense_data import DenseDataset
from .dense_disruption import require_d2
from .dense_engine import _features, _fp32_matmuls
from .dense_hybrid import native
from .dense_hybrid_latency import Request, _rgb, owner_turn, static_grid, validate_schedule
from .dense_ownership import session
from .dense_policies import _host_scores, _selector_precision
from .dense_rank_fill import fill
from .dense_readout import _argmax_from_grid, _grid_logits, _neighbor_plan, dense_argmax
from .dense_replay import _barrier
from .dense_shift_run import coordinated
from .dense_stats import image_counts
from .device_utils import synchronize


METHODS = ("soft_rank8", "grid", "cached_sites", "cached_plan")
STAGES = ("prepare", "upload", "prefix_and_scores", "download_scores",
          "nms", "rank_fill", "upload_sites", "extract", "project_interpolate",
          "resize_argmax", "return_mask")


def plan_for(keys, scenes, seed, rotate, preflight=False):
    """Use exactly PR49's block assignments with balanced four-path orders."""
    plan = session(keys, scenes, seed, preflight, False, policies=dense_ranked.METHODS)
    for slot, block in enumerate(plan["blocks"]):
        rows = []
        for pair in range(len(block["keys"]) // 2):
            shift = (slot + pair) % 2
            order = [METHODS[(i + shift) % 4] for i in (0, 1, 3, 2)]
            if int(digest(["cost-order", slot, pair])[0], 16) % 2:
                order.reverse()
            rows.extend([order, order[::-1]])
        block["orders"] = rows
    if rotate:
        a = plan["blocks"]
        plan["blocks"] = [dict(b, rank=(b["rank"]+1) % 4) for b in a[-1:] + a[:-1]]
    validate_schedule(plan, scenes, preflight, METHODS)
    return plan


def audit_layouts(sites, keys, seed):
    if sites.shape != (len(keys), 4, 72) or seed not in (42, 43):
        raise ValueError("Invalid cost panel")
    require_d2(sites)
    if not np.all(sites[:, 2:] == sites[:, :1]):
        raise ValueError("The two cached paths must match live SoftWhere site by site")


class CostRequest(Request):
    """Preload input-dependent geometry once. No RGB, tokens, labels or masks."""

    @torch.no_grad()
    def prime(self, plan, rank, keys, ordered):
        active = list(plan["warm"])
        for b in plan["blocks"]:
            if b["rank"] == rank:
                active.extend(b["keys"])
        lookup = {key: i for i, key in enumerate(keys)}
        synchronize(self.device)
        begin = time.perf_counter_ns()
        self.geometry = {}
        for k in active:
            layout = ordered[lookup[k]].astype(np.int64, copy=True)
            require_d2(layout)
            ids = torch.from_numpy(layout[None]).to(self.device)
            neighbors = _neighbor_plan(ids.int(), torch.ones_like(ids, dtype=torch.bool),
                                       37, torch.float32)
            self.geometry[k] = (layout, ids, neighbors)
        synchronize(self.device)
        stop = time.perf_counter_ns()
        sites = sum(ids.numel()*ids.element_size() for _, ids, _ in self.geometry.values())
        plans = sum(t.numel()*t.element_size() for _, _, parts in self.geometry.values() for t in parts)
        return dict(entries=len(active), sites_bytes=sites, plans_bytes=plans, setup_ns=stop-begin)

    @torch.no_grad()
    def __call__(self, rgb, key, method):
        if method in METHODS[:2]:
            return super().__call__(rgb, key, method)
        if method not in METHODS[2:]:
            raise ValueError("Unregistered timing policy")
        images = self.prepare(rgb).to(self.device)
        with _selector_precision(self.device):
            prefix = self._prefix(images)
            picked, sites, plan = self.geometry[key]
        features = _features(self.model, images, prefix, sites)
        # Use the very same fixed-geometry projection path as grid. This also
        # skips masking padded positions since all 72 positions are real.
        mask = (static_grid(features, self.probe, plan) if method == "cached_plan"
                else dense_argmax(features, sites, self.probe))
        return picked, mask.to(torch.uint8).cpu()


@torch.no_grad()
def fenced(request, rgb, key, method):
    """Trace the original two live paths with extra barriers, never mix with timing."""
    if method not in METHODS[:2]:
        raise ValueError("Stage diagnostic requires a live method")
    device = request.device
    spans = {k: 0 for k in STAGES}
    synchronize(device)
    stamp = time.perf_counter_ns()

    def mark(stage, wait=True):
        nonlocal stamp
        if wait:
            synchronize(device)
        stop = time.perf_counter_ns()
        spans[stage] = stop - stamp
        stamp = stop

    host = request.prepare(rgb)
    mark("prepare", False)
    images = host.to(device)
    mark("upload")
    with _selector_precision(device):
        if method == "grid":
            prefix, picked, sites = request._prefix(images), request.grid, request.sites
            mark("prefix_and_scores")
        else:
            prefix, maps = request.model._scores(images, f"t2{request.seed}_d2")
            mark("prefix_and_scores")
            scores = _host_scores(maps)[0].numpy()
            mark("download_scores", False)
            original = native(scores)
            mark("nms", False)
            picked = fill(original, scores, "rank8", key, request.seed)
            mark("rank_fill", False)
            sites = torch.from_numpy(picked[None]).to(device)
            mark("upload_sites")
    features = _features(request.model, images, prefix, sites)
    mark("extract")
    if method == "grid":
        with torch.autocast(device.type, enabled=False):
            b, order, weights = request.plan
            values = F.linear(features.float(), request.probe.weight)
            x = (values[b, order] * weights.unsqueeze(-1)).sum(2)
            if request.probe.bias is not None:
                x = x + request.probe.bias
            logits = x.transpose(1, 2).reshape(len(features), -1, 37, 37)
    else:
        logits = _grid_logits(features, sites, request.probe, 37, None, True)
    mark("project_interpolate")
    prediction = _argmax_from_grid(logits, (518, 518), 1)
    mark("resize_argmax")
    mask = prediction.to(torch.uint8).cpu()
    mark("return_mask")
    return [spans[k] for k in STAGES], picked, mask


@torch.no_grad()
@_fp32_matmuls()
def stage_diagnostic(request, evaluation, plan, ctx, root, truth):
    """Run four paired scenes per block, after all unfenced requests finish."""
    folder = root / "stages"
    dataset = DenseDataset(evaluation, "ade")
    lookup = {r.id: i for i, r in enumerate(evaluation)}
    sig = digest(plan)
    with coordinated(ctx, "stage directory"):
        if ctx.is_main:
            folder.mkdir()
    _barrier(ctx)
    for i, block in enumerate(plan["blocks"]):
        with owner_turn(folder, i, ctx.rank, sig) as owner:
            if not owner:
                continue
            rows = []
            for j, key in enumerate(block["keys"][:4]):
                n = lookup[key]
                rgb = _rgb(evaluation[n])
                result = {}
                for m in ([0, 1] if (i+j) % 2 == 0 else [1, 0]):
                    result[m] = fenced(request, rgb, key, METHODS[m])
                _, target, _ = dataset[n]
                for m in range(2):
                    spans, sites, mask = result[m]
                    if (not np.array_equal(sites, truth["sites"][n, m])
                            or hashlib.sha256(mask.numpy()).hexdigest() != truth["masks"][n, m]
                            or not np.array_equal(image_counts(mask, target[None], 150)[0],
                                                  truth["counts"][n, m])):
                        raise ValueError("Stage diagnostic diverged from B1")
                rows.append([result[m][0] for m in range(2)])
            write_json(folder / f"block-{i}.json",
                       dict(block=i, rank=ctx.rank, plan=sig, components=list(STAGES),
                            keys_sha256=digest(block["keys"][:4]), ns=rows))
    _barrier(ctx)
