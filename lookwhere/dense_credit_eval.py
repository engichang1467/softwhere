"""Private batch-one credit evaluation. Join fixed PR #53 probes only after inference."""

from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .dense_audit import digest
from .dense_budget import BudgetRequest, layout, require_layout
from .dense_budget_probes import confirmed, verify_pair
from .dense_budget_score import audit_prediction
from .dense_credit import fingerprint
from .dense_data import DenseDataset
from .dense_engine import _fp32_matmuls
from .dense_gap_inputs import _labels
from .dense_hybrid_latency import _rgb
from .dense_physical import feature_hash
from .dense_stats import image_counts, miou
from .transfer_data import _patch_modes


# Seed-specific PR #53 ordered calibration IDs, full panel and first eight.
_ORDER = {
    42: ("5522db19454b35f0185e12b35cb2167498cc7497f04760e713d911445ece7655",
         "959e8bbac95343b9c3d28e43030bb0301e0864f5f10ffcaa00d7e6c2bfaa6c72"),
    43: ("f5fa9357e226af17bee67c300011492bd6a9057f59941c3c8d043d250f7210e8",
         "c59b765ed3b024ff323c3b4484fbbbf0a18dfee8947a39be26161effafd6b948"),
}
_PROBE = {
    42: "3c24dcc8f4b3e3aca6691dab05897efc2a7d2142441190779035ef89396a572e",
    43: "efe7705c5440d19f48509af2b3f2c417c2b9256b033e5cce4b0cf670cb1f6aaa",
}
_CONFIRMED = {42: 147, 43: 157}
_FIELDS = {
    "intersection": (np.int64, (150,)), "union": (np.int64, (150,)),
    "correct": (np.int64, ()), "pixels": (np.int64, ()),
    "hits": (np.int64, ()), "targets": (np.int64, ()),
    "sites": (np.int64, (72,)), "scores": (np.float32, (4, 1369)),
    "masks": ("U64", ()), "features": ("U64", ()),
}


def _keys(keys, seed, smoke):
    if type(seed) is not int or seed not in _ORDER or type(smoke) is not bool:
        raise ValueError("Invalid evaluation seed or smoke flag")
    keys = list(keys[:8] if smoke else keys)
    if (len(keys) != (8 if smoke else 2019) or any(not isinstance(k, str) or not k for k in keys)
            or len(set(keys)) != len(keys) or digest(keys) != _ORDER[seed][int(smoke)]):
        raise ValueError("Expected the ordered training calibration panel for this seed")
    return keys


class _Request(BudgetRequest):
    def scores(self, images, family):
        prefix, scores = super().scores(images, family)
        if family != "soft" or scores.shape != (1, 4, 1369) or scores.dtype != np.float32:
            raise ValueError("Expected one live four-map FP32 decision")
        self.maps = scores[0].copy()
        return prefix, scores


def _prediction(request, rgb, key, audit):
    request.maps = None
    sites, mask, tokens = request.predict(rgb, key, "soft72")
    maps = request.maps
    require_layout(sites, 72)
    if (maps is None or not np.isfinite(maps).all() or tokens.shape != (1, 72, 768)
            or mask.device.type != "cpu" or mask.dtype != torch.uint8 or mask.shape != (1, 518, 518)
            or mask.numpy().max() >= 150 or request.endpoint.replays):
        raise ValueError("Invalid live K72 output or mask fallback")
    if audit:
        audit_prediction(request, rgb, "soft72", sites, mask, tokens)
        if not np.array_equal(request.maps, maps):
            raise ValueError("Independent ranking reproduced different scores")
    return sites, mask, maps, feature_hash(tokens)


def _score(record, target, mask, sites):
    counts = image_counts(mask, target[None], 150)[0]
    with Image.open(record.mask) as raw:
        labels = _labels(_patch_modes(raw))
    chosen = labels[sites]
    return dict(intersection=counts[0], union=counts[1], pixels=int((target != 255).sum()),
                correct=int((target == mask[0]).sum()), hits=len(np.unique(chosen[chosen >= 0])),
                targets=int(labels.max()) + 1, masks=sha256(mask.numpy()).hexdigest())


@torch.no_grad()
@_fp32_matmuls()
def evaluation_rank(model, probe, evaluation, seed, root, rank, device, *, smoke=False):
    """Predict disjoint real rows without communication, padding or archived labels."""
    if type(rank) is not int or rank not in range(4):
        raise ValueError("Invalid evaluation rank")
    keys = _keys([r.id for r in evaluation], seed, smoke)
    records = evaluation[:len(keys)]
    dataset = DenseDataset(records, "ade")
    request = _Request(model.eval(), probe.eval(), seed, device)
    head = fingerprint(model.transfer.heads[seed - 42])
    readout = fingerprint(probe)
    rows = []
    for i in range(rank, len(keys), 4):
        rgb = _rgb(records[i])
        sites, mask, scores, features = _prediction(request, rgb, keys[i], audit=i < 8)
        image, target, key = dataset[i]
        if key != keys[i] or target.shape != (518, 518) or not torch.equal(request.prepare(rgb)[0], image):
            raise ValueError("Calibration image, label shape or preprocessing changed")
        rows.append(dict(sites=sites, scores=scores, features=features, **_score(records[i], target, mask, sites)))
    path = Path(root) / f"evaluation-{rank}.npz"
    arrays = {k: np.asarray([r[k] for r in rows], dtype=dtype) for k, (dtype, _) in _FIELDS.items()}
    with open(path, "xb", opener=lambda p, f: os.open(p, f, 0o600)) as stream:
        np.savez(stream, rank=rank, seed=seed, smoke=smoke, ids=keys[rank::4],
                 head=head, readout=readout, **arrays)


def _read_shards(root, keys, seed, smoke):
    n = len(keys)
    arrays = {k: np.empty((n, *shape), dtype=dtype) for k, (dtype, shape) in _FIELDS.items()}
    states, hashes = set(), []
    for rank in range(4):
        raw = (Path(root) / f"evaluation-{rank}.npz").read_bytes()
        hashes.append(sha256(raw).hexdigest())
        with np.load(BytesIO(raw), allow_pickle=False) as z:
            if (z["rank"].tolist() != rank or z["seed"].tolist() != seed or z["smoke"].tolist() is not smoke
                    or z["ids"].tolist() != keys[rank::4]):
                raise ValueError("Evaluation rank, seed, smoke flag or row order changed")
            states.add((z["head"].item(), z["readout"].item()))
            for name, out in arrays.items():
                values = z[name]
                rows = out[rank::4]
                if values.shape != rows.shape or values.dtype != out.dtype:
                    raise ValueError(f"Malformed evaluation field {name}")
                rows[:] = values
    if len(states) != 1:
        raise ValueError("Mixed evaluation head or readout states")
    head, readout = states.pop()
    for stamp in (head, readout, *arrays.pop("features"), *arrays.pop("masks")):
        if not isinstance(stamp, str) or len(stamp) != 64 or len(bytes.fromhex(stamp)) != 32:
            raise ValueError("Invalid evaluation fingerprint")
    for ids, scores in zip(arrays["sites"], arrays["scores"], strict=True):
        require_layout(ids, 72)
        if not np.array_equal(ids, layout(scores, "soft72")):
            raise ValueError("Saved sites disagree with the live score maps")
    inter, union = arrays["intersection"], arrays["union"]
    correct, pixels, hits, targets = (arrays[k] for k in ("correct", "pixels", "hits", "targets"))
    if (inter.min() < 0 or (inter > union).any() or pixels.max() > 518**2 or (union > pixels[:, None]).any()
            or not np.array_equal(inter.sum(1), correct) or not np.array_equal(correct + union.sum(1), 2 * pixels)
            or hits.min() < 0 or hits.max() > 72 or (hits > targets).any() or targets.max() > 1369 // 3):
        raise ValueError("Invalid evaluation pixel or component counts")
    return arrays, dict(shards=hashes, head_sha256=head, readout_sha256=readout)


def _archive(seed, role, pin):
    root = Path(f"personal/pr53-{role}{seed}/budget-{seed}")
    raw = (root / "complete.json").read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("Changed PR #53 completion receipt")
    complete = json.loads(raw)
    info = json.loads((root / "run.json").read_bytes())
    report = json.loads((root / "scoring.json").read_bytes())
    if (digest(info) != complete["identity"] or digest(report) != complete["scoring_sha256"]
            or info["seed"] != seed or info["role"] != role or info["mode"] != "budget-replay"
            or info["calibration_order"] != _ORDER[seed][0] or info["inference_batch"] != 1):
        raise ValueError("Invalid PR #53 configuration or scoring proof")
    return root, info, report


def _fixed(rows, keys, seed, smoke):
    """Read only after all four fresh shards pass. Never resample decisions."""
    root, info, report = _archive(seed, "probe", _PROBE[seed])
    identity = digest(info)
    if (info["sparse_update"] != 0 or report["metrics"]["soft72/robust"] != _CONFIRMED[seed]
            or len(report["probes"]) != 4):
        raise ValueError("Wrong PR #53 decision cohort")
    scores = rows.pop("scores")
    original = np.empty_like(rows["sites"])
    margins = np.zeros(len(keys), dtype=np.float64)
    signs = np.zeros(len(keys), dtype=np.int8)
    for rank, pin in enumerate(report["probes"]):
        raw = (root / f"probes-{rank}.jsonl").read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError("PR #53 probe shard checksum mismatch")
        stream = BytesIO(raw)
        for i in range(rank, len(keys), 4):
            rec = json.loads(stream.readline())
            if rec["rank"] != rank or rec["identity"] != identity or rec["key"] != keys[i]:
                raise ValueError("Incorrect PR #53 rank, receipt or recipient")
            row = rec["probes"]["soft72"]
            if row["valid"] != rows["pixels"][i]:
                raise ValueError("Different valid pixels from PR #53")
            original[i] = row["original"]
            if confirmed(row):
                verify_pair(row, "soft72", int(rows["pixels"][i]))
                t, owner = row["step"], row["owner"]
                if not 0 <= t < 72 or owner != t // 18:
                    raise ValueError("Wrong frozen decision owner")
                before, alt = row["original"][t], row["exchange"][t]
                live = scores[i, owner]
                margins[i] = float(live[alt]) - float(live[before])
                signs[i] = 1 if row["loss"][0] > row["loss"][2] else -1
        if not smoke and stream.read(1):
            raise ValueError("Extra PR #53 rows")
    if not smoke and np.count_nonzero(signs) != _CONFIRMED[seed]:
        raise ValueError("Incorrect confirmed reversal count")
    rows.update(signs=signs, margins=margins)
    return original


def load_evaluation(root, keys, seed, *, smoke=False):
    """Return aligned paired() inputs and sites, margins and signs.

    Margins are alternative minus original on the original quota owner.
    Sign +1 means lower CE under the replayed alternative. Both quantities
    are zero outside the fixed PR #53 FP64-confirmed reversal panel.
    """
    keys = _keys(keys, seed, smoke)
    rows, _ = _read_shards(root, keys, seed, smoke)
    _fixed(rows, keys, seed, smoke)
    return rows


def collect_evaluation(root, keys, scene_ids, seed, *, smoke=False):
    """Rank-zero aggregate. Omit undefined smoke rates instead of logging NaN."""
    keys = _keys(keys, seed, smoke)
    scenes = list(scene_ids[:8] if smoke else scene_ids)
    if (len(scenes) != len(keys) or any(not isinstance(s, str) or not s.strip() for s in scenes)
            or (not smoke and len(set(scenes)) != 2010)):
        raise ValueError("Expected aligned calibration scenes")
    rows, proof = _read_shards(root, keys, seed, smoke)
    original = _fixed(rows, keys, seed, smoke)
    sites = rows["sites"]
    changes = [len(set(new) - set(old)) for new, old in zip(sites, original, strict=True)]
    signed = rows["margins"] * rows["signs"]
    chosen = signed[rows["signs"] != 0]
    pixels, correct = int(rows["pixels"].sum()), int(rows["correct"].sum())
    counts = np.stack((rows["intersection"], rows["union"]), axis=1)
    metrics = {
        "eval/images": len(keys), "eval/scenes": len(set(scenes)), "eval/oracle_checks": 8,
        "eval/miou_pct": 100 * miou(counts), "eval/pixel_accuracy_pct": 100 * correct / pixels,
        "eval/changed_orders": int((sites != original).any(axis=1).sum()),
        "eval/changed_sets": int(np.count_nonzero(changes)), "eval/mean_changed_sites": float(np.mean(changes)),
        "eval/confirmed": len(chosen), "eval/agreed": int((chosen > 0).sum()),
        "eval/margin_ties": int((chosen == 0).sum()),
    }
    if len(chosen):
        metrics["eval/signed_margin"] = float(chosen.mean())
        metrics["eval/replay_agreement_pct"] = 100 * metrics["eval/agreed"] / len(chosen)
    for name, k, expected in (("small", 3, (1356, 10615)), ("crowded", 6, (810, 8489))):
        keep = rows["targets"] >= k
        total, hits = int(rows["targets"][keep].sum()), int(rows["hits"][keep].sum())
        if not smoke and (int(keep.sum()), total) != expected:
            raise ValueError("PR #53 component population changed")
        metrics[f"eval/{name}_images"] = int(keep.sum())
        metrics[f"eval/{name}_targets"] = total
        metrics[f"eval/{name}_hits"] = hits
        if total:
            metrics[f"eval/{name}_recall_pct"] = 100 * hits / total

    if not smoke:
        from .dense_budget_report import PUBLISHED

        pin = PUBLISHED[f"pr53-score{seed}"]
        _, _, report = _archive(seed, "score", pin)
        proof["pr53_score_sha256"] = pin
        proof["frozen"] = {f"{m}/{k}": report["metrics"][f"{m}/{k}"]
                           for m in ("soft72", "matched72", "grid72")
                           for k in ("miou_pct", "pixel_accuracy_pct")}
    return dict(metrics=metrics, pixels=pixels, correct=correct, calibration_order=digest(keys),
                scene_order=digest(scenes), pr53_probe_sha256=_PROBE[seed], **proof)
