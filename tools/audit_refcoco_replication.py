"""Audit the independent TPU RefCOCO K72 development replication, offline.

Use --study refcoco --decoder batched --record-geometry when scoring. Provide
one score directory or several disjoint registrations covering all ten tags.
Decoder flags and batch widths must agree within each connector family, across
both seeds. Parallel scoring has no serialized turns. Scalar shadow measures
disagreements on one pair per tag and rank, never a token-equivalence claim.
--pins is independent training evidence with update, audit and checkpoints
(seed-arm -> SHA256). Never derive it from the output being checked. Optional
--row-pins independently seals each tag's .details bytes concatenated in
rank, batch order. --code-root is the exact checkout used to score.

The default requires the full paired development census. --limit N explicitly
selects the driver's restricted photo panel and never qualifies a full result.
No model or image access. Checkpoint files are hashed, never deserialized.
Recipient identity is positional in the batch contract. We recheck geometry,
not the discarded predicted boxes, logits or strings. Exit 2 means missing
evidence, 1 rejects inconsistent evidence, 0 verifies the specified scope.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

from tools import audit_refcoco_eval as original
from tools.audit_refcoco_eval import CONDITIONS, KEYS, SEEDS, Invalid, _parse, _require, _same, _sha


TEACHER = "14c6bc607aca099e54ae717c4707f76b89b5552259e2bb586c87c53f0442aea1"
QWEN = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
METRICS = ("correct", "valid", "iou", "at_limit", "bad_syntax", "bad_extent", "outside_image", "margin_nats")
SOURCES = (
    "distributed_refcoco", "distributed_refcoco",  # main and its inner batched adapter
    "evaluate_pathways", "evaluate_refcoco", "evaluate", "refcoco", "flamingo", "batched_refcoco",
    "model", "config", "vision", "train", "pilot", "data", "offline", "paired_stats",
)
ROOT = Path(__file__).resolve().parents[1]
CENTERS = tuple(range(7, 518, 14))
FULL_OUTCOMES = 506800
FLAGS = ("parallel_score", "scalar_shadow", "reuse_vision")


def _digest(value):
    blob = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(blob).hexdigest()


def _read(path, hasher=None):
    _require(not path.is_symlink(), "linked receipt")
    blob = path.read_bytes()
    if hasher is not None:
        hasher.update(blob)
    return _parse(blob)


def _source(root, reuse_vision):
    paths = [root / "textaware" / (name + ".py") for name in SOURCES]
    paths.extend(root / "lookwhere" / (name + ".py") for name in
                 ("patch_selection", "modeling", "stage2_model", "device_utils"))
    paths.extend(root / "textaware" / (name + ".py") for name in ("precision", "refcoco_details", "refcoco_budget"))
    if reuse_vision:
        paths.append(root / "textaware" / "refcoco_reuse.py")
    return _digest([_sha(p) for p in paths])


def _pins(path, update):
    # The CUDA auditor intentionally accepts ONLY the published CUDA pins at 128.
    # Never override or substitute those pins to certify an independent model.
    record = _read(path)
    hashes = record["checkpoints"]
    _require(type(update) is int and update == 128 and type(record["update"]) is int
             and set(record) == {"update", "audit", "checkpoints"} and record["update"] == update
             and record["audit"] == original.AUDIT and type(hashes) is dict and set(hashes) == set(KEYS)
             and all(type(v) is str and re.fullmatch("[0-9a-f]{64}", v) for v in hashes.values())
             and len(set(hashes.values())) == len(KEYS)
             and set(hashes.values()).isdisjoint(original.CHECKPOINTS_128.values()), "wrong TPU pins")
    return hashes


def _pilot(pilot, hashes, update):
    studies, selectors, specs = set(), set(), {}
    common = None
    for seed in SEEDS:
        folder = pilot / f"seed-{seed}"
        p = _read(folder / "protocol.json")
        study, selector = p["study_id"], _sha(folder / "selector.pt")
        _require(re.fullmatch("[a-f0-9]{32}", study) and study not in original.STUDIES.values()
                 and selector not in original.SELECTORS.values() and study not in studies and selector not in selectors,
                 "wrong or repeated TPU study or selector")
        studies.add(study)
        selectors.add(selector)
        batch, acc = p["batch_size"], p["grad_acc_steps"]
        _require(type(batch) is type(acc) is int and batch > 0 and batch % 4 == 0 and batch * acc == 256,
                 "TPU accumulation mismatch")
        expected = dict(manifest=original.AUDIT, teacher=TEACHER, examples=15262, device_type="tpu",
                        world_size=4, dataset="refcoco", engineering=False, llm_revision=QWEN,
                        sites=72, maps=4, distance=2, variant="v10", aggregation="max", seed=seed,
                        study_id=study, batch_size=batch, grad_acc_steps=acc, effective_batch=256,
                        max_steps=2000, distill_steps=600, max_seq_len=128, cross_attn_every_n_layers=4,
                        xattn_heads=8, xattn_head_dim=64, lr=1e-4, warmup_ratio=.03, max_grad_norm=1., weight_decay=0.)
        _require(_digest(p) == _digest(expected), "wrong TPU training protocol")
        _require(common is None or common == batch, "mixed training batches")
        common = batch
        for arm in "ABCDX":
            tag = f"{seed}-{arm}"
            run = folder / f"seed-{tag}"
            args = _read(run / "config.json")["args"]
            identity = dict(arm=arm, seed=seed, selector_sha256=selector)
            fields = dict(arm=arm, seed=seed, head_digest=selector, llm="qwen3", trainable_precision="fp32",
                          fixed_padding=True, dataset="refcoco", engineering=False, batch_size=batch,
                          grad_acc_steps=acc, max_steps=2000, max_seq_len=128, diversity_loss_weight=0.,
                          connector_type="gated" if arm in "BD" else "mlp",
                          selection_mode="image_only" if arm in "AB" else "question_aware")
            _require(_digest({k: args[k] for k in fields}) == _digest(fields), "wrong training config")
            micro = update * acc
            _require(_sha(run / f"checkpoint_{micro}.pt") == hashes[tag], "wrong TPU checkpoint bytes")
            specs[tag] = _digest([hashes[tag], identity, micro, p])
    return specs


def _panel(data_dir, limit):
    # Reuse only the authenticated development census. The wrong-image donor
    # permutation enters registration even when no wrong-image arm is scored.
    rows = original._panel(data_dir)
    n = len(rows)
    _require(limit is None or type(limit) is int and 4 <= limit < n, "invalid diagnostic limit")
    _require(len({r["sha256"] for r in rows}) == n, "duplicate photo")
    order = sorted(range(n), key=lambda i: (rows[i]["size"][0] / rows[i]["size"][1], rows[i]["sha256"]))
    donors = [None] * n
    for j in range(n // 2):
        group = order[2*j:None if j == n//2-1 else 2*j+2]
        for src, dst in zip(group, group[1:] + group[:1], strict=True):
            donors[src] = dst
    indices = list(range(n))
    if limit is not None:
        indices.sort(key=lambda i: _digest(["refcoco-diagnostic-v1", rows[i]["sha256"]]))
        indices = sorted(indices[:limit])
    panel = _digest([[i, rows[i]["sha256"], donors[i], rows[i]["pairs"]] for i in indices])
    sources = len(set(indices).union(donors[i] for i in indices))
    return rows, indices, panel, sources


def _count(box, width, height, selected):
    # Independent half-open center counts on the rounded and padded lattice.
    scale = 518 / max(width, height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    dx, dy = (518 - w)//2, (518 - h)//2
    x, y, r, b = box
    _require(0 <= x < r <= width and 0 <= y < b <= height, "bad reference box")
    l, t, u, v = (bisect_left(CENTERS, a) for a in
                  (dx + x*w/width, dy + y*h/height, dx + r*w/width, dy + b*h/height))
    return sum(l <= i % 37 < u and t <= i // 37 < v for i in selected), (u-l)*(v-t)


def _geometry(size, target, donor, selected, shared, different):
    w, h = size
    valid, grid = _count((0, 0, w, h), w, h, selected)
    center, _ = _count((w/4, h/4, 3*w/4, 3*h/4), w, h, selected)
    g = dict(valid_count=valid, padding_count=72-valid, padding_fraction=1-valid/72, valid_grid_count=grid,
             no_valid_sites=valid == 0, center_fraction=center/72, jaccard=shared/(144-shared),
             turnover_fraction=(72-shared)/72, order_changed=different, set_changed=shared != 72)
    for prefix, box in (("target_", target), ("donor_", donor)):
        count, possible = _count(box, w, h, selected)
        x, y, r, b = box
        area = (r-x)*(b-y)/(w*h)
        values = dict(count=count, fraction=count/72, area_fraction=area, grid_count=possible, reachable=possible > 0,
                      valid_fraction=count/valid if valid else None, area_excess=count/valid-area if valid else None,
                      grid_excess=count/valid-possible/grid if valid else None)
        g.update({prefix+k: v for k, v in values.items()})
    return dict(g, hit=g["target_count"] > 0, target_minus_donor=(g["target_count"]-g["donor_count"])/72)


def _sites(ids):
    _require(type(ids) is list and len(ids) == 72 and all(type(i) is int and 0 <= i < 1369 for i in ids),
             "wrong site inventory")
    chosen = set(ids)
    # Only need forward neighbours in the 3x3 exclusion stencil.
    _require(len(chosen) == 72 and not any(
        i+37 in chosen or (i%37 < 36 and (i+1 in chosen or i+38 in chosen)) or (i%37 and i+36 in chosen)
        for i in ids), "D2 or uniqueness violation")
    return chosen


def _metric(m):
    _require(type(m) is dict and set(m) == set(METRICS)
             and all(type(m[k]) is bool for k in original._FLAGS)
             and all(type(m[k]) is float and math.isfinite(m[k]) for k in ("iou", "margin_nats"))
             and 0 <= m["iou"] <= 1 and m["correct"] == (m["iou"] >= .5) and (m["valid"] or m["iou"] == 0)
             and sum(m[k] for k in ("valid", "bad_syntax", "bad_extent", "outside_image")) == 1,
             "invalid recipient score")
    return [m[k] for k in METRICS]


def _pair(pair, row, indices, arm, sites_by_image):
    _require(type(pair) is list and len(pair) == 2, "missing recipient direction")
    sites = [entry["sites"] for entry in pair]
    left, right = map(_sites, sites)
    shared = len(left & right)
    if arm in "AB":
        _require(sites[0] == sites[1] == sites_by_image.setdefault(row["image_id"], sites[0]),
                 "image-only layout drift")
    scores = []
    for side, item in enumerate(pair):
        own, other = [row["expressions"][indices[j]]["box"] for j in (side, 1-side)]
        x, y, r, b = own
        metrics = item["metrics"]
        _require(set(item) == {"sites", "area_px", "geometry", "metrics"} and set(metrics) == set(CONDITIONS)
                 and type(item["area_px"]) in (int, float) and item["area_px"] == (r-x)*(b-y),
                 "wrong recipient or condition inventory")
        expected = {name: _geometry(row["size"], own, other, sites[j], shared, sites[0] != sites[1])
                    for name, j in (("matched", side), ("swapped", 1-side))}
        _same(item["geometry"], expected, "geometry or recipient mismatch")
        if sites[0] == sites[1]:
            for suffix in ("", "_raster"):
                _require(metrics["matched"+suffix] == metrics["swapped"+suffix], "failed identical-site control")
        scores.append([_metric(metrics[name]) for name in CONDITIONS])
    return np.asarray(scores, dtype=np.float64).mean(axis=0)


def _turns(root, reg):
    # A resumed job gets a fresh directory even when every score batch was reused.
    attempts = sorted(root.glob("turn-*"))
    _require(attempts and [p.name for p in attempts] == [f"turn-{i:06d}" for i in range(len(attempts))]
             and all(not p.is_symlink() and p.is_dir() for p in attempts), "invalid run attempts")
    last, plan = attempts[-1], _digest(reg)
    if reg["parallel_score"]:
        _require(all(not any(p.iterdir()) for p in attempts), "unexpected parallel owner receipts")
        return
    files = [last/f"block-{i}.done" for i in range(4*len(reg["tags"]))]
    _require(set(last.glob("*.done")) == set(files), "incomplete terminal turns")
    for i, path in enumerate(files):
        _same(_read(path), dict(block=i, rank=i%4, ok=True, plan=plan), "wrong owner turn")


def _shadow(path, binding, recipients):
    """Only first-pair, rank-local discrepancies are retained by the driver."""
    record = _read(path)
    values = record["pairs"]
    _require(set(record) == {"pairs", "sha256"} and record["sha256"] == _digest([binding, values])
             and set(values) == {"matched", "swapped"}, "shadow binding")
    for name, comparisons in values.items():
        _require(type(comparisons) is list and len(comparisons) == 2, "shadow coverage")
        for row, item in zip(comparisons, recipients, strict=True):
            delta = row["abs_iou"]
            overlap = item["metrics"][name]["iou"]
            _require(set(row) == {"tokens", "box", "correct", "abs_iou"}
                     and all(type(row[k]) is bool for k in ("tokens", "box", "correct"))
                     and type(delta) is float and 0 <= delta <= max(overlap, 1-overlap)
                     and (row["tokens"] or not row["box"]) and (row["box"] or delta == 0)
                     and (not row["correct"] or delta > 0), "invalid scalar shadow")
            # The receipt stores |IoU_scalar - IoU_batched| without its sign.
            # At least one sign must allow the reported threshold outcome.
            expected = item["metrics"][name]["correct"] ^ row["correct"]
            _require(any(-1e-15 <= value <= 1+1e-15
                         and ((value >= .5) == expected or abs(value-.5) <= 1e-15)
                         for value in (overlap-delta, overlap+delta)), "impossible scalar shadow")
    return values


def _shadow_totals(shadows):
    _require(len(shadows) == 4, "missing first pair shadow")
    return {
        name: dict(recipients=8, **{field: sum(row[field] for s in shadows for row in s[name])
                                   for field in ("tokens", "box", "correct", "abs_iou")})
        for name in ("matched", "swapped")
    }


def _tag(root, reg, tag, rows, indices):
    """Reconstruct the exact rank stripe, task sequence, binding and unpadded tail."""
    directory = root / tag
    size = reg["batch_size"]
    _require(not directory.is_symlink() and {p.name for p in directory.iterdir()} == {f"rank-{i}" for i in range(4)},
             "wrong rank inventory")
    photos, controls, shadows = {}, {}, []
    digest = hashlib.sha256()
    for rank in range(4):
        folder = directory / f"rank-{rank}"
        _require(folder.is_dir() and not folder.is_symlink(), "unsafe rank directory")
        tasks = []
        for idx in indices[rank::4]:
            photos[idx] = []
            tasks.extend((idx, j) for j in range(len(rows[idx]["pairs"])))
        count = (len(tasks) + size - 1)//size
        expected = {f"batch-{i:06d}.{ext}" for i in range(count) for ext in ("json", "details")}
        if reg["scalar_shadow"]:
            expected.add("batch-000000.shadow")
        actual = {p.name for p in folder.iterdir()
                  if p.name.startswith("batch-") or p.suffix in (".details", ".json", ".shadow")}
        _require(actual == expected, "incomplete or additional batch")
        for number in range(count):
            work = tasks[number*size:(number+1)*size]
            binding = _digest([reg, tag, rank, number, work])
            path = folder / f"batch-{number:06d}.json"
            part = _read(path)
            detail = _read(path.with_suffix(".details"), digest)
            payload = detail["payload"]
            _require(set(detail) == {"binding", "payload", "sha256"} and detail["binding"] == binding
                     and type(payload) is list and len(payload) == len(work)
                     and detail["sha256"] == _digest([binding, payload]), "wrong geometry binding")
            values = []
            for (idx, j), pair in zip(work, payload, strict=True):
                row = rows[idx]
                reduced = _pair(pair, row, row["pairs"][j], tag[-1], controls)
                photos[idx].append(reduced)
                values.append(reduced.tolist())
            if reg["scalar_shadow"] and number == 0:
                shadows.append(_shadow(path.with_suffix(".shadow"), binding, payload[0]))
            _require(set(part) == {"sha256", "values", "reuse"} and part["reuse"] is False
                     and part["sha256"] == _digest([binding, values, False])
                     and _digest(values) == _digest(part["values"]), "changed pair means or reused scores")
    summary = _shadow_totals(shadows) if reg["scalar_shadow"] else None
    return np.stack([np.mean(photos[i], axis=0) for i in indices]), digest.hexdigest(), summary


def _registration(root, hashes, specs, code_root, indices, pairs, panel, limit, update, seen):
    reg = _read(root / "registration.json")
    tags, size = reg["tags"], reg["batch_size"]
    _require(type(tags) is list and tags and len(set(tags)) == len(tags) and set(tags) <= set(KEYS)
             and seen.isdisjoint(tags) and type(size) is int and size > 0, "duplicate or invalid tag or batch")
    _require(all(type(reg.get(k)) is bool for k in FLAGS), "invalid protocol flags")
    flags = {k: reg[k] for k in FLAGS}
    code = _source(code_root, flags["reuse_vision"])
    expected = dict(**flags, record_geometry=True, study="refcoco", mode="score", phase=None, world_size=4,
                    split="development", limit=limit, images=len(indices), budget=72, audit=original.AUDIT,
                    teacher=TEACHER, update=update, batch_size=size, decoder="batched", prompt_width=128,
                    tags=tags, code=code, checkpoints={k: hashes[k] for k in tags},
                    specs={k: specs[k] for k in tags}, panel=panel, pairs=pairs)
    _require(reg.get("code") == code, "unbound or changed scoring sources")
    _same(reg, expected, "wrong registration or training identity")
    _require({p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("turn-")} == set(tags),
             "unexpected score directory")
    _turns(root, reg)
    return reg


def _report(reg, sources, means, stats, shadows):
    tags = reg["tags"]
    outcomes = 2*reg["pairs"]*len(CONDITIONS)*len(tags)
    # Each distributed job computes just the contrasts available within it.
    contrasts = {}
    for name, base, aware, family in (("mlp", "A", "C", "contrasts"), ("gated", "B", "D", "gated_contrasts")):
        if {base, aware} <= {tag[-1] for tag in tags}:
            seeds = {tag[:2] for tag in tags}
            _require(all(f"{s}-{a}" in tags for s in seeds for a in (base, aware)), "unpaired registration")
            contrasts[name] = {k: v for k, v in stats[family].items() if k[:2] in seeds}
    report = dict(status="diagnostic", study="refcoco", split="development", limit=reg["limit"],
                source_images=sources, update=reg["update"], budget=72, checkpoints=reg["checkpoints"],
                audit=reg["audit"], registration_sha256=_digest(reg), images=reg["images"], pairs=reg["pairs"],
                recipients=2*reg["pairs"], outcomes=outcomes, decodes=outcomes, invariant_copies=0,
                bootstrap=dict(unit="image", clusters=reg["images"], draws=20000, seed=42),
                means={tag: means[tag] for tag in tags}, contrasts=contrasts)
    if reg["scalar_shadow"]:
        report["scalar_shadow"] = {tag: shadows[tag] for tag in tags}
    return report


def audit(input_dir, data_dir, pilot, pins, *, update=128, limit=None, row_pins=None, code_root=ROOT):
    """Recompute whole-photo estimates. All means are fractions, differences in pp."""
    roots = [Path(input_dir)] if isinstance(input_dir, (str, Path)) else [Path(p) for p in input_dir]
    _require(roots and all(p.is_dir() and not p.is_symlink() for p in roots), "invalid score roots")
    _require(all(not Path(pins).resolve().is_relative_to(p.resolve()) for p in roots), "use independent pins")
    hashes = _pins(Path(pins), update)
    specs = _pilot(Path(pilot), hashes, update)
    rows, indices, panel, sources = _panel(Path(data_dir), limit)
    pairs = sum(len(rows[i]["pairs"]) for i in indices)
    scores, means, seals, jobs = {}, {}, {}, []
    protocols, shadows = {}, {}
    for root in roots:
        reg = _registration(root, hashes, specs, Path(code_root), indices, pairs, panel, limit, update, set(scores))
        settings = {k: reg[k] for k in (*FLAGS, "batch_size", "prompt_width", "code")}
        jobs.append((root, reg))
        for tag in reg["tags"]:
            family = "gated" if tag[-1] in "BD" else "mlp"
            _require(protocols.setdefault(family, settings) == settings, "mixed protocols within connector")
            photos, seals[tag], shadow = _tag(root, reg, tag, rows, indices)
            if shadow is not None:
                shadows[tag] = shadow
            means[tag] = {k: dict(zip(METRICS, v, strict=True)) for k, v in
                          zip(CONDITIONS, photos.mean(axis=0).tolist(), strict=True)}
            scores[tag] = {k: photos[:, j, 0] for j, k in enumerate(CONDITIONS)}
    _require(set(scores) == set(KEYS) and len(set(seals.values())) == len(KEYS), "incomplete ten-arm census")
    if row_pins is not None:
        _require(all(not Path(row_pins).resolve().is_relative_to(p.resolve()) for p in roots),
                 "use independent score seals")
        _same(_read(Path(row_pins)), seals, "wrong raw score digest")
    # Same seeds, original MLP and secondary gated families. Resample aligned
    # photos once across all eight columns, independently of the driver merger.
    stats = original._statistics(scores)
    for root, reg in jobs:
        _same(_read(root / "report.json"), _report(reg, sources, means, stats, shadows),
              "distributed report differs")
    total = pairs * 2 * len(KEYS) * len(CONDITIONS)
    _require(limit is not None or total == FULL_OUTCOMES, "incomplete full paired development census")
    positive = all(r["adjusted_pp"][0] > 0 for r in stats["contrasts"].values())
    codes = {reg["code"] for _, reg in jobs}
    return dict(study="independent_tpu_replication", split="development", update=update, budget=72,
                status="verified_full" if limit is None else "restricted_diagnostic", limit=limit,
                official_cuda_rows=False, checkpoint_bytes_verified=True, audit=original.AUDIT, checkpoints=hashes,
                code=next(iter(codes)) if len(codes) == 1 else None, protocols=protocols, scalar_shadow=shadows,
                registration_sha256=[_digest(reg) for _, reg in jobs], panel=panel,
                row_sha256=seals, independent_row_pins=row_pins is not None, images=len(indices), pairs=pairs,
                recipients=2*pairs, rows=total, tags=len(scores), conditions=len(CONDITIONS),
                paired_only=True, means=means, primary_positive=positive if limit is None else None,
                **{key: stats[key] for key in ("contrasts", "gated_contrasts", "controls", "bootstrap")})


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise Invalid("invalid arguments")


def main(argv=None):
    parser = _Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input-dir", type=Path, nargs="+", required=True)
    for name in ("data-dir", "pilot", "pins"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--update", type=int, choices=[128], default=128)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--row-pins", type=Path)
    parser.add_argument("--code-root", type=Path, default=ROOT)
    try:
        print(json.dumps(audit(**vars(parser.parse_args(argv))), sort_keys=True, allow_nan=False))
    except FileNotFoundError:
        print(json.dumps(dict(status="unavailable", reason="missing evidence")))
        return 2
    except (OSError, ValueError, KeyError, TypeError, IndexError, RecursionError, ArithmeticError) as exc:
        print(json.dumps(dict(status="rejected", reason=str(exc) if isinstance(exc, Invalid) else "invalid evidence")))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
