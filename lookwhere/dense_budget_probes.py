"""Training-only, paired inference on a single frozen, legal NMS decision."""

import hashlib
import json

import numpy as np
import torch

from .dense_audit import digest
from .dense_budget import METHODS, WIDTHS, require_layout
from .dense_data import DenseDataset
from .dense_engine import _checksum, _fp32_matmuls
from .dense_intervention import label_probe, make_probe, trace_d2
from .dense_physical import feature_hash
from .dense_readout import _resize, dense_logits, valid_pixel_ce


PROBES = {f"soft{k}": k for k in (*WIDTHS, 219)}
PROBES["matched72"] = 72
SKIPS = ("no eligible neighbor", "exchange: illegal", "original: fallback", "replay: fallback")
TIE = 1e-6
ROBUST = 1e-4


def decision(scores, name, seed, key):
    """One prefix-legal choice. Reject a suffix conflict without drawing again."""
    k = PROBES[name]
    maps = 1 if name == "matched72" else 4
    if scores.shape != (maps, 37**2) or seed not in (42, 43):
        raise ValueError("Wrong probe source")
    p = make_probe(scores, k, seed=seed, sparse_update=0, image_id=key)
    forced = trace_d2(scores, k, force=(p.step, p.original[p.step]))
    if (tuple(row.site for row in forced) != p.original or p.owner != p.step // ((k+maps-1)//maps)
            or (p.skip and p.skip not in SKIPS) or (k <= 72 and p.skip and "fallback" in p.skip)):
        raise ValueError("Invalid allocation, fallback or forced-original mismatch")
    t = p.step
    picked = p.original[t]
    row = dict(step=t, owner=p.owner, mismatch=int(scores[:, picked].argmax()) != p.owner,
               eligible=len(forced[t].eligible), skip=p.skip, original=p.original,
               original_score=float(scores[p.owner, picked]))
    if p.exchange:
        alt = p.exchange[t]
        if (p.exchange != (*p.original[:t], alt, *p.original[t+1:])
                or p.replay[:t+1] != p.exchange[:t+1] or alt not in forced[t].eligible
                or (not p.skip and picked in p.replay) or (t == k-1 and p.exchange != p.replay)):
            raise ValueError("Unmatched exchange and replay")
        row.update(exchange=p.exchange, replay=p.replay, alternative_score=float(scores[p.owner, alt]))
    if not p.skip:
        for sites in (p.original, p.exchange, p.replay):
            require_layout(np.asarray(sites), k)
        row.update(slots=sum(a != b for a, b in zip(p.exchange, p.replay, strict=True)),
                   changed=len(set(p.replay) - set(p.exchange)),
                   later_map=p.exchange[(p.owner+1)*((k+maps-1)//maps):] !=
                             p.replay[(p.owner+1)*((k+maps-1)//maps):])
    return p, row


def reverse(losses, tol=TIE):
    a, b, c = losses
    if not np.isfinite(losses).all():
        raise ValueError("Nonfinite cross-entropy")
    return (a-b > tol and a-c < -tol) or (a-b < -tol and a-c > tol)


def classify(row):
    if row["skip"]:
        return row["skip"]
    if not row["valid"]:
        return "void"
    original, exchange, replay = row["loss"]
    if not np.isfinite(row["loss"]).all():
        raise ValueError("Nonfinite probe loss")
    if min(abs(original-exchange), abs(original-replay)) <= TIE:
        return "tie"
    if reverse(row["loss"]):
        return "exchange_only" if original > exchange else "replay_only"
    return "both_prefer_alternative" if original > exchange else "both_prefer_original"


def confirmed(row, tol=ROBUST):
    """A robust change must survive the FP64 check with the same orientation."""
    if row["skip"] or not row.get("changed") or not row["valid"] or not reverse(row["loss"], tol):
        return False
    a, b, _ = row["loss"]
    x, y, _ = row["fp64"]
    return reverse(row["fp64"], tol) and ((a > b) == (x > y))


def _branch(request, images, prefix, sites, target):
    indices = torch.tensor([sites], dtype=torch.int64, device=request.device)
    features, grid = request.extract(images, prefix, indices)
    logits = _resize(grid, (518, 518))
    if logits.dtype != torch.float32 or logits.shape != (1, 150, 518, 518):
        raise ValueError("Unexpected probe logits")
    loss = valid_pixel_ce(logits, target, ignore_index=255)
    mask = logits.argmax(1).to(torch.uint8).cpu()
    return features.cpu(), hashlib.sha256(mask.numpy()).hexdigest(), loss.cpu()


@torch.no_grad()
def _high_precision(features, sites, head, target):
    # Also reverse the linear projection and interpolation in the host check.
    logits = dense_logits(features.double(), torch.tensor([sites]), head, project_first=False)
    return float(valid_pixel_ce(logits, target, ignore_index=255))


def paired_loss(request, images, prefix, target, head, probe, row):
    layouts = (probe.original, probe.exchange, probe.replay)
    features, masks, losses = zip(*(_branch(request, images, prefix, s, target) for s in layouts), strict=True)
    if not all(torch.isfinite(f).all() for f in features):
        raise ValueError("Nonfinite sparse features")
    row.update(loss=list(map(float, losses)), features=list(map(feature_hash, features)), masks=masks)
    label = label_probe(probe, *losses, valid_pixels=row["valid"])
    outcome = classify(row)
    if (label is None) != (outcome == "tie") or (label and label.reversed != reverse(row["loss"])):
        raise ValueError("Paired label convention drift")
    if not row["slots"] and (masks[1] != masks[2] or not torch.equal(features[1], features[2])
                             or losses[1].item() != losses[2].item()):
        raise ValueError("Unchanged suffix did not yield identical outputs")
    if label and label.reversed:
        for j in (2, 1, 0):
            f, mask, loss = _branch(request, images, prefix, layouts[j], target)
            if not torch.equal(f, features[j]) or mask != masks[j] or not torch.equal(loss, losses[j]):
                raise ValueError("Branch order changed the frozen prediction")
        host = target.cpu()
        row["fp64"] = [_high_precision(f, s, head, host) for f, s in zip(features, layouts, strict=True)]
        if not np.isfinite(row["fp64"]).all():
            raise ValueError("Nonfinite host reference")


@torch.no_grad()
@_fp32_matmuls()
def probe_rank(request, evaluation, keys, info, rank, root):
    dataset = DenseDataset(evaluation, "ade")
    lookup = {r.id: i for i, r in enumerate(evaluation)}
    head = torch.nn.Linear(768, 150, bias=request.probe.bias is not None, dtype=torch.float64)
    head.load_state_dict({k: v.cpu() for k, v in request.probe.state_dict().items()})
    head.eval()
    me = keys[rank::4]
    with (root / f"probes-{rank}.jsonl").open("x") as stream:
        for j, key in enumerate(me):
            x, y, name = dataset[lookup[key]]
            if name != key:
                raise ValueError("Probe input mismatch")
            images = x[None].contiguous().to(request.device)
            valid = int((y != 255).sum())
            target = y[None].to(request.device)
            probes = {}
            for family in ("soft", "matched"):
                prefix, maps = request.scores(images, family)
                scores = torch.from_numpy(maps[0])
                for method, k in PROBES.items():
                    if not method.startswith(family):
                        continue
                    p, row = decision(scores, method, info["seed"], key)
                    row.update(valid=valid, score_sha256=hashlib.sha256(maps[0].copy()).hexdigest())
                    if not p.skip and valid:
                        paired_loss(request, images, prefix, target, head, p, row)
                    row["outcome"] = classify(row)
                    probes[method] = row
            stream.write(json.dumps(dict(key=key, identity=digest(info), rank=rank, probes=probes),
                                    separators=(",", ":"), allow_nan=False) + "\n")
            if not j % 50 or j + 1 == len(me):
                print(f"Probe rank {rank} row {j+1}/{len(me)} complete", flush=True)


def verify_pair(row, name, valid):
    """Rebuild the contrast from its layouts, including the K219 sensitivity."""
    k = PROBES[name]
    t = row["step"]
    fields = {"loss", "masks", "features", "fp64"}
    if row["valid"] != valid or len(row["original"]) != k:
        raise ValueError("Changed pixel count or width")
    if (not valid or row["skip"]) and fields.intersection(row):
        raise ValueError("Evidence on an excluded probe")
    if row["skip"]:
        if ({"slots", "changed", "later_map"}.intersection(row)
                or (k <= 72 and "fallback" in row["skip"])):
            raise ValueError("Unexpected evidence on a rejected layout")
        return
    x, y, z = (row[f] for f in ("original", "exchange", "replay"))
    for sites in (x, y, z):
        require_layout(np.asarray(sites), k)
    cut = (row["owner"]+1) * (k if name == "matched72" else (k+3)//4)
    a, b = divmod(x[t], 37), divmod(y[t], 37)
    if (max(abs(a[0]-b[0]), abs(a[1]-b[1])) != 1 or x[:t]+x[t+1:] != y[:t]+y[t+1:]
            or y[:t+1] != z[:t+1] or row["slots"] != sum(i != j for i, j in zip(y, z, strict=True))
            or row["changed"] != len(set(z)-set(y)) or row["later_map"] != (y[cut:] != z[cut:])):
        raise ValueError("Invalid forced site, prefix or downstream change count")


def check_rows(rows, truth, i):
    if set(rows) != set(PROBES) or len({rows[f"soft{k}"]["score_sha256"] for k in (*WIDTHS, 219)}) != 1:
        raise ValueError("Unmatched probe maps")
    for name, k in PROBES.items():
        row = rows[name]
        if (row["outcome"] != classify(row) or not 0 <= row["step"] < k
                or row["owner"] != row["step"] // (k if name == "matched72" else (k+3)//4)
                or row["skip"] and row["skip"] not in SKIPS):
            raise ValueError("Bad probe receipt")
        verify_pair(row, name, int(truth["counts"][i, 0].sum() // 2))
        if name in METHODS:
            j = METHODS.index(name)
            if (not np.array_equal(truth["sites"][i, j, :k], row["original"])
                    or truth["counts"][i, j].sum() != 2 * row["valid"]):
                raise ValueError("Probe native sites or valid pixels changed")
            if row.get("loss") and (row["masks"][0] != truth["masks"][i, j]
                                    or row["features"][0] != truth["features"][i, j]):
                raise ValueError("Probe prediction does not match the full B1 reference")
        if row.get("loss"):
            if reverse(row["loss"]) != ("fp64" in row):
                raise ValueError("Missing reversal proof")
            if not row["slots"] and any(row[f][1] != row[f][2] for f in ("loss", "masks", "features")):
                raise ValueError("Inconsistent identical-layout control")
            if row["step"] == k-1 and row["slots"]:
                raise ValueError("The last slot cannot change later sites")


def read_probes(root, info, keys, truth):
    pins, data = [], [None] * len(keys)
    for rank in range(4):
        path = root / f"probes-{rank}.jsonl"
        pins.append(_checksum(path))
        with path.open() as stream:
            for i, line in zip(range(rank, len(keys), 4), stream, strict=True):
                row = json.loads(line)
                if row["identity"] != digest(info) or row["rank"] != rank or row["key"] != keys[i]:
                    raise ValueError("Probe rank, identity or recipient mismatch")
                data[i] = row["probes"]
                check_rows(data[i], truth, i)
    metrics = {"probe/attempted": len(data)*len(PROBES), "audit/exact": 1}
    for m in PROBES:
        records = [r[m] for r in data]
        metrics[f"{m}/legal"] = sum(not r["skip"] for r in records)
        metrics[f"{m}/changed"] = sum(bool(r.get("changed")) for r in records)
        metrics[f"{m}/reversed"] = sum(r["outcome"] in ("exchange_only", "replay_only") for r in records)
        metrics[f"{m}/robust"] = sum(confirmed(r) for r in records)
    return data, dict(metrics=metrics, probes=pins)
