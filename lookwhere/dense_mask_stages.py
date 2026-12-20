"""Fenced development diagnostics. No measurements here enter ordinary timing."""

from time import perf_counter_ns

import numpy as np
import torch
from torch.nn import functional as F

from .dense_audit import digest, write_json
from .dense_data import DenseDataset
from .dense_engine import _fp32_matmuls
from .dense_gap_report import require
from .dense_hybrid import native
from .dense_hybrid_latency import _rgb, owner_turn
from .dense_mask_ops import columns, gather_rows
from .dense_mask_parity import actual, expected, pixels
from .dense_mask_request import LABELS
from .dense_parity import _read
from .dense_physical import ANCHORS, BUDGETS, feature_hash
from .dense_policies import _host_scores, _selector_precision
from .dense_rank_fill import fill
from .dense_readout import _neighbor_plan, _resize
from .dense_replay import _barrier
from .dense_shift_run import coordinated
from .device_utils import amp_autocast, synchronize


STAGES = ("prepare", "upload", "selector", "scores", "nms", "layout", "site_upload", "gather",
          "pack", "embed", "vit", "readout", "neighbors", "interpolate", "guard", "resize", "argmax", "return")


def applicable(label):
    variant, method = label.split("__")
    skip = set()
    if method.startswith("grid"):
        skip.update(("scores", "nms", "layout", "site_upload", "neighbors"))
    if method not in ("soft_rank72", "soft_full64", "soft_skip64"):
        skip.add("layout")
    if variant not in ("both", "project"):
        skip.update(("gather", "pack"))
    return set(STAGES) - skip


def split_selection(req, image, key, method, mark):
    """Expose host copy, D2 and replacement work without changing the placement rule."""
    with _selector_precision(req.device):
        if method in req.grids:
            prefix = req._prefix(image)
            mark("selector")
            return prefix, *req.grids[method]
        soft = method.startswith("soft_")
        head = f"t2{req.seed}_d2" if soft else "lookwhere_nms"
        prefix, maps = req.model._scores(image, head)
        mark("selector")
        scores = _host_scores(maps)[0].numpy()
        mark("scores", host=True)
        pick = native(scores, k=72 if soft else BUDGETS[method])
        mark("nms", host=True)
        if soft and method != "soft_native72":
            if method in ("soft_rank72", "soft_full64"):
                pick = fill(pick, scores, "rank8", key, req.seed)
            if BUDGETS[method] == 64:
                pick = pick[ANCHORS]
            mark("layout", host=True)
        sites = torch.from_numpy(pick[None]).to(req.device)
        mark("site_upload")
        return prefix, pick, sites, None


def split_readout(features, sites, probe, plan, mark):
    """Expose the project-first rule. Cached grids skip neighbor planning."""
    if plan is None:
        valid = torch.ones_like(sites, dtype=torch.bool)
        features = features.masked_fill(~valid.unsqueeze(-1), 0).float()
        cells = sites.masked_fill(~valid, 0).int()
    values = F.linear(features, probe.weight)
    mark("readout")
    if plan is None:
        plan = _neighbor_plan(cells, valid, 37, values.dtype)
        mark("neighbors")
    batch, order, weights = plan
    x = (values[batch, order] * weights.unsqueeze(-1)).sum(2)
    if probe.bias is not None:
        x = x + probe.bias
    x = x.transpose(1, 2).reshape(1, 150, 37, 37)
    mark("interpolate")
    return x


def split_mask(scores, bounded, mark):
    """Normal paths only. A sentinel or failed check invalidates the diagnostic."""
    require(scores.shape == (1, 150, 37, 37) and scores.dtype == torch.float32, "Wrong score tensor")
    if bounded:
        ok = (scores.abs() <= torch.finfo(torch.float32).max / 4).all()
        scores = scores.masked_fill(~ok, 0)
        mark("guard")
    else:
        scores, = scores.split(1)
    logits = _resize(scores, (518, 518))
    mark("resize")
    if not bounded:
        ok = torch.isfinite(logits).all()
        logits.masked_fill_(~ok, 0)
        mark("guard")
    ids = logits.argmax(1)
    del logits
    mark("argmax")
    if bounded:
        result = ids.masked_fill(~ok, 255).to(torch.uint8).cpu()
        require(int(result.numpy().max()) < 150, "Invalid mask or sentinel")
    else:
        require(bool(torch.stack([ok]).all()), "Nonfinite pixel logits")
        result = torch.cat([ids]).to(torch.uint8).cpu()
    mark("return")
    return result


@torch.no_grad()
def instrument(req, rgb, key, label):
    variant, method = label.split("__")
    extractor = req.model.transfer.model.extractor.model
    edges = {}

    def mark(stage, host=False):
        if not host:
            synchronize(req.device)
        t = perf_counter_ns()
        require(stage not in edges, "Repeated stage boundary")
        edges[stage] = t

    def projection(image, sites):
        runs = gather_rows(image, sites, req.project.offset).transpose(0, 1)
        mark("gather")
        x = columns(runs)
        mark("pack")
        y = F.linear(x, req.project.weight, req.project.bias).unsqueeze(0)
        require(x.dtype == torch.float32 and y.dtype == torch.bfloat16, "Wrong projection dtype")
        return y

    live = projection if variant in ("project", "both") else None
    handle = extractor.blocks.register_forward_pre_hook(lambda *_: mark("embed"))
    try:
        synchronize(req.device)
        start = perf_counter_ns()
        host = req.prepare(rgb)
        mark("prepare", host=True)
        image = host.to(req.device)
        mark("upload")
        prefix, ids, sites, plan = split_selection(req, image, key, method, mark)
        with amp_autocast(req.device):
            features = req.model.extract(image, prefix, sites, projection=live)
        require(features.device == image.device and features.is_floating_point(), "Invalid feature device")
        features = features.float()
        require(features.shape == (1, BUDGETS[method], 768), "Invalid width")
        mark("vit")
        with torch.autocast(req.device.type, enabled=False):
            scores = split_readout(features, sites, req.probe, plan, mark)
            mask = split_mask(scores, variant in ("mask", "both"), mark)
    finally:
        handle.remove()
    return (ids, mask, feature_hash(features)), [start, list(edges.items())]


def schedule(index):
    """Rotate variant order. Each policy sees each variant in each position seven times."""
    turn, rank = divmod(index, 4)
    # Distinct (policy, variant) offsets. Each label occupies 28 different slots.
    return [LABELS[8*((j + turn + rank) % 4) + (i + turn + 2*rank) % 8]
            for i in (0, 1, 7, 2, 6, 3, 5, 4) for j in (0, 1, 3, 2)]


def analyze(row, label, prior):
    start, edges = row
    names = [k for k, _ in edges]
    checked = [name for name in STAGES if name in applicable(label)]
    if label.split("__")[0] in ("base", "project"):
        i = checked.index("guard")
        checked[i:i+2] = ["resize", "guard"]
    require(names == checked and type(start) is int and start > prior, "Missing or overlapping stage")
    out = {}
    for name, t in edges:
        require(type(t) is int and t > start, "Nonpositive stage")
        out[name], start = t - start, t
    out["projection_total"] = out["embed"] + out.get("gather", 0) + out.get("pack", 0)
    out["mask_total"] = sum(out[k] for k in ("guard", "resize", "argmax", "return"))
    return out, start


def collect_stages(root, info, plan, truth, keys):
    durations, last, proofs = {label: [] for label in LABELS}, 0, []
    warm = plan["warm"]
    require(len(warm) == len(set(warm)) == 28, "Incomplete diagnostic population")
    turns = root / "stage-turns"
    require({f.name for f in turns.glob("*.done")} == {f"block-{r}.done" for r in range(4)}, "Stage turns")
    for rank in range(4):
        require(_read(turns / f"block-{rank}.done") ==
                dict(plan=digest(info), rank=rank, block=rank, ok=True), "Invalid stage owner")
        data = _read(root / f"stages-{rank}.json")
        require(data["identity"] == digest(info) and data["rank"] == rank, "Incorrect trial")
        proofs.append(digest(data))
        for j, (i, record) in enumerate(zip(inputs(rank), data["rows"], strict=True)):
            key, observed, calls = record
            require(key == warm[i] and observed == digest(expected(truth, keys.index(key), features=True)*4)
                    and [v[0] for v in calls] == schedule(i), "Invalid stage output or order")
            for label, timing in calls:
                ns, last = analyze(timing, label, last)
                if j:
                    durations[label].append(ns)
    quartiles = {}
    metrics = {"audit/staged": 896, "audit/exact": 1}
    for label, samples in durations.items():
        require(len(samples) == 28, "Missing stage observations")
        quartiles[label] = {}
        for stage in sorted(samples[0]):
            lo, med, hi = np.quantile([s[stage] for s in samples], [.25, .5, .75]) / 1000
            metrics[f"{label}/{stage}_us"] = float(med)
            quartiles[label][stage] = [float(lo), float(hi)]
    return dict(metrics=metrics, quartiles=quartiles, receipts=proofs)


def inputs(rank):
    """One extra row for warming fences, followed by seven measured rows."""
    return [(rank + 5) % 28, *range(rank, 28, 4)]


def measure_stages(ctx, request, evaluation, plan, info, root, truth):
    with coordinated(ctx, "staging diagnostics"):
        dataset = DenseDataset(evaluation, "ade")
        keys = [r.id for r in evaluation]
        if ctx.is_main:
            (root / "stage-turns").mkdir()
    _barrier(ctx)
    with coordinated(ctx, "fenced diagnostics"), _fp32_matmuls():
        for rank in range(4):
            with owner_turn(root / "stage-turns", rank, ctx.rank, digest(info)) as active:
                if not active:
                    continue
                rows = []
                for i in inputs(rank):
                    key = plan["warm"][i]
                    n = keys.index(key)
                    rgb = _rgb(evaluation[n])
                    live = {name: instrument(request, rgb, key, name) for name in schedule(i)}
                    stamps = actual([live[k][0] for k in LABELS], pixels(request, dataset, n, rgb), features=True)
                    rows.append([key, digest(stamps), [[k, v[1]] for k, v in live.items()]])
                write_json(root / f"stages-{rank}.json", dict(rank=rank, identity=digest(info), rows=rows))
    _barrier(ctx)
    with coordinated(ctx, "checking diagnostic parity"):
        return collect_stages(root, info, plan, truth, keys) if ctx.is_main else {}
