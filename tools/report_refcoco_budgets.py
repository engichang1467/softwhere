"""Offline frozen-budget diagnostics from distributed_refcoco --study refcoco score runs.

Read only registration, report, score batches, optional bound geometry, and
the matching development/engineering manifest. Never restore a model or open
photos. Inputs stay private. Only aggregate tables and figures are exported.

Each recipient keeps its own expression and target while the paired expression
supplies the swapped sites. Average both directions, then all pairs per photo,
then weight photos equally. A size stratum includes all applicable recipients
within each photo. No replication of pair means into artificial recipient rows.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import re

import numpy as np

K = (16, 32, 72)
SEEDS = (42, 43)
CONDITIONS = ("matched", "swapped", "matched_raster", "swapped_raster", "text_only")
METRICS = ("correct", "valid", "iou", "at_limit", "bad_syntax", "bad_extent", "outside_image", "margin_nats")
SIZES = ("small", "medium", "large")
DRAWS = 20_000
GEO = ("hit", "target_fraction", "donor_fraction", "target_minus_donor", "padding_fraction",
       "center_fraction", "jaccard", "turnover_fraction", "order_changed", "set_changed",
       "target_reachable", "no_valid_sites", "target_area_fraction", "donor_area_fraction",
       "target_valid_fraction", "donor_valid_fraction", "target_area_excess", "donor_area_excess",
       "target_grid_excess", "donor_grid_excess")
NATIVE_AUDIT = "363db62b2077d500db8fd3f08950192fd0b721093b03ddeff7c42e40fdd5b08d"


def _check(ok, why="Invalid distributed RefCOCO receipt"):
    if not ok:
        raise ValueError(why)


def _sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _digest(path):
    _check(path.is_file() and not path.is_symlink(), "Missing or linked input")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _hash(x):
    return isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) is not None


def _unique(items):
    obj = dict(items)
    _check(len(items) == len(obj), "Duplicate JSON key")
    return obj


def _read(path):
    _check(path.is_file() and not path.is_symlink(), "Missing or linked score receipt")
    obj = json.loads(path.read_text(), object_pairs_hook=_unique)
    _check(isinstance(obj, dict))
    return obj


def _number(x):
    return type(x) in (float, int) and math.isfinite(x)


def _area(box):
    x, y, r, b = box
    return (r-x) * (b-y)


def _validate_pairs(row):
    w, h = row["size"]
    _check(all(type(x) is int and x > 0 for x in (w, h)))
    refs = row["expressions"]
    for ref in refs:
        x, y, r, b = ref["box"]
        _check(all(_number(t) for t in ref["box"]) and 0 <= x < r <= w and 0 <= y < b <= h)
    used, expected = set(), []
    for i, j in combinations(range(len(refs)), 2):
        if i in used or j in used:
            continue
        a, b = refs[i], refs[j]
        if a["ann_id"] == b["ann_id"] or a["text"].casefold() == b["text"].casefold():
            continue
        left, right = a["box"], b["box"]
        inter = math.prod(max(0, min(left[t+2], right[t+2])-max(left[t], right[t])) for t in (0, 1))
        if inter / (_area(left)+_area(right)-inter) < .5:
            expected.append([i, j])
            used.update((i, j))
    _check(expected == row["pairs"] and all(type(x) is int for pair in row["pairs"] for x in pair),
           "Invalid or repeated expression pair")


@dataclass
class _Panel:
    tasks: list
    pairs: list
    photos: np.ndarray
    bins: np.ndarray
    digest: str
    sources: int


def _panel(root, reg):
    split = reg["split"]
    _check(split in ("development", "engineering"), "Use development or engineering only")
    _check(_digest(root/"audit.json") == reg["audit"], "Source audit mismatch")
    audit = _read(root/"audit.json")["splits"][split]
    path = root/(split+".jsonl")
    _check(_digest(path) == audit["sha256"], "Manifest digest mismatch")
    with path.open() as stream:
        rows = [json.loads(line, object_pairs_hook=_unique) for line in stream]
    _check(len(rows) == audit["images"] and sum(len(r["pairs"]) for r in rows) == audit["pairs"])
    _check(all(r["split"] == split and _hash(r["sha256"]) for r in rows))
    _check(all(len({r[k] for r in rows}) == len(rows) for k in ("sha256", "image_id")), "Duplicate photo")
    sentences = [ref["sent_id"] for r in rows for ref in r["expressions"]]
    _check(len(set(sentences)) == len(sentences), "Duplicate recipient")
    for row in rows:
        _validate_pairs(row)
    rows = [r for r in rows if r["pairs"]]
    n = len(rows)
    # Reconstruct donor_plan on the FULL eligible split, before limits or rank sharding.
    order = sorted(range(n), key=lambda i: (rows[i]["size"][0]/rows[i]["size"][1], rows[i]["sha256"]))
    donors = {}
    for first in range(0, n-1, 2):
        group = order[first:] if n-first <= 3 else order[first:first+2]
        donors.update(zip(group, group[1:]+group[:1], strict=True))
    ids = list(range(n))
    limit = reg["limit"]
    if limit is not None:
        _check(type(limit) is int and 4 <= limit <= n)
        ids = sorted(sorted(ids, key=lambda i: _sha(["refcoco-diagnostic-v1", rows[i]["sha256"]]))[:limit])
    _check(len(ids) >= 4, "Four distinct rank shards required")
    digest = _sha([[i, rows[i]["sha256"], donors[i], rows[i]["pairs"]] for i in ids])
    tasks, pairs, photos, bins = [], [], [], []
    for pos, i in enumerate(ids):
        row = rows[i]
        for j, pair in enumerate(row["pairs"]):
            boxes = [row["expressions"][idx]["box"] for idx in pair]
            tasks.append((i, j))
            pairs.append((row["size"], boxes))
            photos.append(pos)
            bins.append([int(_area(b) >= 1024) + int(_area(b) >= 9216) for b in boxes])
    return _Panel(tasks, pairs, np.array(photos), np.array(bins), digest, len(set(ids).union(donors[i] for i in ids)))


def _geometry(size, target, donor, chosen, shared, ordered):
    """Independent half-open letterbox counts on selected and possible centers."""
    w, h = size
    scale = 518/max(w, h)
    rw, rh = max(1, round(w*scale)), max(1, round(h*scale))
    dx, dy = (518-rw)//2, (518-rh)//2
    k = len(chosen)

    def counts(box):
        x, y, r, b = box
        left, right = dx+x*rw/w, dx+r*rw/w
        top, bottom = dy+y*rh/h, dy+b*rh/h
        xs = {j for j in range(37) if left <= 14*j+7 < right}
        ys = {j for j in range(37) if top <= 14*j+7 < bottom}
        return sum(i % 37 in xs and i // 37 in ys for i in chosen), len(xs)*len(ys)

    valid, lattice = counts((0, 0, w, h))
    g = dict(valid_count=valid, padding_count=k-valid, padding_fraction=1-valid/k,
             valid_grid_count=lattice, no_valid_sites=not valid,
             center_fraction=counts((w/4, h/4, 3*w/4, 3*h/4))[0]/k,
             jaccard=shared/(2*k-shared), turnover_fraction=(k-shared)/k,
             order_changed=ordered, set_changed=shared != k)
    for name, box in (("target", target), ("donor", donor)):
        count, possible = counts(box)
        area = _area(box)/(w*h)
        g.update({name+"_count": count, name+"_fraction": count/k,
                  name+"_grid_count": possible, name+"_reachable": possible > 0,
                  name+"_area_fraction": area, name+"_valid_fraction": count/valid if valid else None,
                  name+"_grid_excess": count/valid-possible/lattice if valid else None,
                  name+"_area_excess": count/valid-area if valid else None})
    g["hit"] = g["target_count"] > 0
    g["target_minus_donor"] = (g["target_count"]-g["donor_count"])/k
    return g


def _sites(sites, k):
    _check(isinstance(sites, list) and len(sites) == k, "Wrong physical K")
    seen = set()
    for i in sites:
        _check(type(i) is int and 0 <= i < 1369)
        y, x = divmod(i, 37)
        _check(not any((y+a, x+b) in seen for a in (-1, 0, 1) for b in (-1, 0, 1)), "D2 violation")
        seen.add((y, x))


def _values(values, shape, *, means):
    arr = np.asarray(values)
    _check(arr.dtype.kind in "iuf" and arr.shape == shape and np.isfinite(arr).all(), "Wrong score schema")
    valid, correct, iou = arr[..., 1], arr[..., 0], arr[..., 2]
    binary = arr[..., [0, 1, 3, 4, 5, 6]]
    _check(np.isin(binary, [0, .5, 1] if means else [0, 1]).all()
           and (valid + arr[..., 4:7].sum(-1) == 1).all(), "Invalid decode or error counts")
    # Two rounded mixed hit/miss IoUs may average to exactly 0.75.
    _check(((correct <= valid) & (iou >= correct/2) & (iou <= (valid+correct)/2)
            & ((valid == correct) | (correct > 0) | (iou < valid/2))).all(),
           "Impossible decoded IoU")
    return arr.astype(float, copy=False)


def _details(path, binding, indices, panel, k, arm, means):
    raw = _read(path)
    parts = raw["payload"]
    _check(raw["binding"] == binding and raw["sha256"] == _sha([binding, parts])
           and len(parts) == len(indices), "Unbound detail sidecar")
    scores, geo = [], []
    for pair, ix in zip(parts, indices, strict=True):
        size, boxes = panel.pairs[ix]
        _check(len(pair) == 2)
        a, b = [r["sites"] for r in pair]
        _sites(a, k)
        _sites(b, k)
        shared = len(set(a).intersection(b))
        _check(arm not in "AB" or a == b, "Image-only selection drift")
        rows, geometry = [], []
        for side, r in enumerate(pair):
            _check(_number(r["area_px"]) and r["area_px"] == _area(boxes[side]), "Wrong native box area")
            m = r["metrics"]
            _check(set(m) == set(CONDITIONS) and set(r["geometry"]) == {"matched", "swapped"})
            _check(all(set(m[c]) == set(METRICS) and all(type(x) is bool or _number(x) for x in m[c].values())
                       for c in CONDITIONS))
            rows.append([[m[c][name] for name in METRICS] for c in CONDITIONS])
            measures = []
            for cond, selected in (("matched", pair[side]["sites"]), ("swapped", pair[1-side]["sites"])):
                expected = _geometry(size, boxes[side], boxes[1-side], selected, shared, a != b)
                _check(expected == r["geometry"][cond], "Mismatched selection geometry")
                measures.append([expected[key] for key in GEO])
            geometry.append(measures)
        values = _values(rows, (2, len(CONDITIONS), len(METRICS)), means=False)
        if a == b:
            _check(np.array_equal(values[:, [0, 2]], values[:, [1, 3]]), "Equal ordered sites changed outcome")
        scores.append(values)
        geo.append(geometry)
    scores = np.asarray(scores)
    _check(np.array_equal(scores.mean(axis=1), means), "Sidecar does not reproduce the pair means")
    return scores, np.asarray(geo, dtype=float)


@dataclass
class _Cell:
    means: np.ndarray
    recipients: np.ndarray | None
    geometry: np.ndarray | None


def _registration(root, reg, panel):
    _check(root.is_dir() and not root.is_symlink())
    _check(reg["study"] == "refcoco" and reg["mode"] == "score" and reg["phase"] is None
           and reg["world_size"] == 4 and reg["budget"] in K and type(reg["budget"]) is int,
           "Expected four-rank native score receipts")
    _check(all(type(reg[name]) is int and reg[name] > 0 for name in ("batch_size", "update", "prompt_width")))
    _check(all(_hash(reg[name]) for name in ("code", "audit", "panel", "teacher")))
    _check(type(reg.get("record_geometry", False)) is bool)
    _check(not reg.get("record_geometry") or reg["decoder"] == "batched", "Unexpected geometry decoder")
    _check(reg["panel"] == panel.digest and reg["images"] == int(panel.photos[-1])+1
           and reg["pairs"] == len(panel.tasks), "Wrong recipient panel")
    tags = reg["tags"]
    _check(tags and all(re.fullmatch(r"4[23]-[ABCDX]", tag) for tag in tags) and len(set(tags)) == len(tags))
    for field in ("checkpoints", "specs"):
        _check(set(reg[field]) == set(tags) and all(_hash(x) for x in reg[field].values()))
    _check({p.name for p in root.iterdir() if re.fullmatch(r"[0-9]+-[A-Z]+", p.name)} == set(tags),
           "Missing or extra arms")
    report = _read(root/"report.json")
    outcomes = reg["pairs"]*2*len(tags)*len(CONDITIONS)
    _check(report["registration_sha256"] == _sha(reg)
           and report["bootstrap"] == dict(unit="image", clusters=reg["images"], draws=20000, seed=42)
           and all(report[name] == reg[name] for name in (
               "study", "split", "limit", "update", "budget", "audit", "images", "pairs", "checkpoints"))
           and report["status"] == "diagnostic" and report["source_images"] == panel.sources
           and report["recipients"] == 2*reg["pairs"] and report["invariant_copies"] == 0
           and report["outcomes"] == report["decodes"] == outcomes and set(report["means"]) == set(tags),
           "Mismatched driver report")
    return report


def _load_cell(folder, reg, tag, panel, summary):
    n = len(panel.tasks)
    width = reg["batch_size"]
    details = reg.get("record_geometry", False)
    _check(folder.is_dir() and not folder.is_symlink()
           and {p.name for p in folder.glob("rank-*")} == {f"rank-{i}" for i in range(4)}, "Rank coverage")
    shape = (len(CONDITIONS), len(METRICS))
    means = np.empty((n, *shape))
    sides = np.empty((n, 2, *shape)) if details else None
    geo = np.empty((n, 2, 2, len(GEO))) if details else None
    for rank in range(4):
        directory = folder/f"rank-{rank}"
        _check(directory.is_dir() and not directory.is_symlink())
        indices = np.flatnonzero(panel.photos % 4 == rank)
        batches = [indices[i:i+width] for i in range(0, len(indices), width)]
        files = [directory/f"batch-{j:06d}.json" for j in range(len(batches))]
        _check(set(directory.glob("*.json")) == set(files)
               and set(directory.glob("*.details")) == ({p.with_suffix(".details") for p in files} if details else set()),
               "Missing or extra private batches")
        for j, (path, ix) in enumerate(zip(files, batches, strict=True)):
            tasks = [panel.tasks[t] for t in ix]
            binding = _sha([reg, tag, rank, j, tasks])
            batch = _read(path)
            _check(batch["reuse"] is False and batch["sha256"] == _sha([binding, batch["values"], False]),
                   "Score batch binding mismatch")
            means[ix] = _values(batch["values"], (len(ix), *shape), means=True)
            if details:
                sides[ix], geo[ix] = _details(path.with_suffix(".details"), binding, ix,
                                              panel, reg["budget"], tag[-1], means[ix])
    if tag[-1] in "AB":
        _check(np.array_equal(means[:, [0, 2]], means[:, [1, 3]]), "Image-only swap drift")
    # Reproduce the driver's exact order of averaging, including all pairs of a photo.
    ends = np.flatnonzero(np.diff(panel.photos))+1
    observed = np.stack([v.mean(0) for v in np.split(means, ends)]).mean(0)
    _check(set(summary) == set(CONDITIONS))
    for name, row in zip(CONDITIONS, observed, strict=True):
        _check(set(summary[name]) >= set(METRICS) and
               all(_number(summary[name][m]) and summary[name][m] == x for m, x in zip(METRICS, row, strict=True)),
               "Driver mean does not reproduce")
    return _Cell(means, sides, geo)


def _load(data_dir, runs):
    _check(len(runs) > 0, "Supply at least one score directory")
    first = _read(runs[0]/"registration.json")
    panel = _panel(data_dir, first)
    common = ("split", "limit", "audit", "teacher", "update", "batch_size", "decoder", "prompt_width", "code", "panel")
    cells, anchors, registrations, texts = {}, {}, [], {}
    for root in runs:
        reg = _read(root/"registration.json")
        _check(all(first[field] == reg[field] for field in common)
               and first.get("record_geometry", False) == reg.get("record_geometry", False),
               "Cannot pool incompatible runs")
        report = _registration(root, reg, panel)
        registrations.append(_sha(reg))
        for tag in reg["tags"]:
            key = int(tag[:2]), tag[-1], reg["budget"]
            _check(key not in cells, "Duplicate seed, arm and budget")
            anchor = (reg["checkpoints"][tag], reg["specs"][tag])
            _check(anchors.setdefault(tag, anchor) == anchor, "Checkpoint or training protocol changed across K")
            cell = _load_cell(root/tag, reg, tag, panel, report["means"][tag])
            # Text-only decoding receives the same prompts and weights at every K.
            for scope, values in (("pair", cell.means), ("recipient", cell.recipients)):
                if values is not None:
                    current = values[..., 4, :]
                    _check(np.array_equal(current, texts.setdefault((tag, scope), current)),
                           "Text-only drift across budgets")
            cells[key] = cell
    _check(len({x[0] for x in anchors.values()}) == len(anchors), "Checkpoint reused across arms or seeds")
    return first, panel, cells, sorted(registrations)


def _photos(values, groups):
    """Average defined observations within photos without filling undefined geometry."""
    chunks = np.split(values, np.flatnonzero(np.diff(groups))+1)
    result = []
    for v in chunks:
        den = np.isfinite(v).sum(0)
        result.append(np.divide(np.nansum(v, axis=0), den, where=den > 0, out=np.full(v.shape[1:], np.nan)))
    return np.stack(result)


def _stratum(panel, cells, label):
    mask = np.ones_like(panel.bins, bool) if label == "all" else panel.bins == SIZES.index(label)
    included = mask.any(1)
    n = len(np.unique(panel.photos[included]))
    ambiguous = int((mask.sum(1) == 1).sum())
    stats = dict(stratum=label, photos=n, recipients=int(mask.sum()), pairs=int(included.sum()),
                 split_pairs=ambiguous, scored_cells=0, geometry_cells=0)
    by_photo, table = {}, []
    if n < 2:
        return stats, by_photo, table
    for key, cell in sorted(cells.items()):
        seed, arm, k = key
        if cell.recipients is None:
            if ambiguous:
                continue  # A mixed-size pair mean cannot identify either recipient.
            v = cell.means[included]
            groups = panel.photos[included]
        else:
            v = cell.recipients[mask]
            groups = np.repeat(panel.photos, mask.sum(1))
        photo = _photos(v, groups)
        stats["scored_cells"] += 1
        geometry = None
        if cell.geometry is not None:
            geometry = _photos(cell.geometry[mask], groups)
            stats["geometry_cells"] += 1
        by_photo[key] = (photo, geometry)
        for c, condition in enumerate(CONDITIONS):
            row = dict(stratum=label, seed=seed, arm=arm, k=k, condition=condition,
                       photos=n, recipients=stats["recipients"])
            row.update(zip(METRICS, photo[:, c].mean(0).tolist(), strict=True))
            for metric in ("correct", "valid", "at_limit", "bad_syntax", "bad_extent", "outside_image"):
                row[metric+"_count"] = int(v[:, c, METRICS.index(metric)].sum() * (2 if cell.recipients is None else 1))
            row.update(dict.fromkeys((*GEO, "valid_support_photos")))
            if c < 2 and geometry is not None:
                for j, name in enumerate(GEO):
                    column = geometry[:, c, j]
                    keep = np.isfinite(column)
                    if name == "target_valid_fraction":
                        row["valid_support_photos"] = int(keep.sum())
                    if keep.sum() >= 2:
                        row[name] = float(column[keep].mean())
            table.append(row)
    return stats, by_photo, table


def _design():
    """Fixed families. Generate even absent cells so partial data cannot shrink multiplicity."""
    for seed in SEEDS:
        for k in K:
            for aware, control in (("C", "A"), ("D", "B")):
                yield seed, (k,), aware+"-"+control, "native_"+aware, ((aware, 0, 1), (control, 0, -1))
                yield seed, (k,), aware+"-swap", "native_"+aware, ((aware, 0, 1), (aware, 1, -1))
            for arm in "ABCDX":
                yield seed, (k,), arm+"-text", "visual", ((arm, 0, 1), (arm, 4, -1))
                yield seed, (k,), arm+"-order", "order", ((arm, 0, 1), (arm, 2, -1))
            for arm in "CDX":
                yield seed, (k,), arm+"-raster-swap", "raster", ((arm, 2, 1), (arm, 3, -1))
                yield seed, (k,), arm+"-swap-order", "order_interaction", (
                    (arm, 0, 1), (arm, 1, -1), (arm, 2, -1), (arm, 3, 1))
            yield seed, (k,), "X-swap", "shuffled", (("X", 0, 1), ("X", 1, -1))
            yield seed, (k,), "C-X-swap", "shuffled", (("C", 0, 1), ("C", 1, -1), ("X", 0, -1), ("X", 1, 1))
        for ks in combinations(K, 2):
            for arm in "ABCDX":
                yield seed, ks, arm+"-matched", "width_matched", ((arm, 0, 1),)
            for aware, control in (("C", "A"), ("D", "B")):
                family = "swap_16_72" if ks == (16, 72) else "other_swap"
                yield seed, ks, aware+"-swap", family, ((aware, 0, 1), (aware, 1, -1))
                yield seed, ks, aware+"-"+control, "width_gain", ((aware, 0, 1), (control, 0, -1))


def _intervals(matrix, families, draws):
    """Reinitialize only by stratum. Share the same PCG64 photo draws across every column."""
    n, p = matrix.shape
    _check(n >= 2 and np.isfinite(matrix).all())
    rng = np.random.Generator(np.random.PCG64(42))
    sample = np.empty((draws, p), dtype=np.float64)
    for i in range(0, draws, 250):
        size = min(250, draws-i)
        ids = rng.integers(n, size=(size, n))
        counts = np.bincount((ids + n*np.arange(size)[:, None]).ravel(), minlength=size*n)
        sample[i:i+size] = counts.reshape(size, n) @ matrix / n
    # Reuse the draws for both the original four-test, per-K reading and the
    # cross-budget family. Bounded column blocks avoid copying a full draw matrix.
    out = np.empty((p, 6))
    for m in set(families):
        cols = np.flatnonzero(np.asarray(families) == m)
        for j in range(0, len(cols), 64):
            block = cols[j:j+64]
            out[block] = np.quantile(sample[:, block], [.025, .975, .025/m, 1-.025/m, .025/4, 1-.025/4], axis=0).T
    return out


def _contrasts(cells, stratum, draws):
    from collections import Counter

    design = list(_design())
    counts = Counter(row[3] for row in design)
    entries, columns = [], []
    for seed, widths, label, family, terms in design:
        if not all((seed, arm, k) in cells for arm, _, _ in terms for k in widths):
            continue
        # Order controls and text-only comparisons are accuracy sensitivities.
        outcomes = ["correct"]
        if family in ("native_C", "native_D", "swap_16_72", "width_matched", "other_swap", "width_gain"):
            outcomes.extend(("valid", "iou", "margin_nats"))
            if all(cells[seed, arm, k][1] is not None for arm, _, _ in terms for k in widths):
                outcomes.extend(("hit", "target_fraction", "donor_fraction", "target_minus_donor", "padding_fraction"))
        for metric in outcomes:
            def effect(k):
                x = []
                for arm, condition, sign in terms:
                    scores, geom = cells[seed, arm, k]
                    value = (scores[:, condition, METRICS.index(metric)] if metric in METRICS
                             else geom[:, condition, GEO.index(metric)])
                    x.append(sign*value)
                return sum(x)
            delta = effect(widths[0])
            if len(widths) == 2:
                delta = delta - effect(widths[1])
            unit = "nats" if metric == "margin_nats" else "pp"
            columns.append(delta)
            entries.append(dict(stratum=stratum, seed=seed, scope="-".join(f"K{k}" for k in widths),
                                contrast=label, metric=metric, unit=unit, photos=len(delta),
                                family=family, family_size=counts[family], estimate=float(delta.mean())))
    if not entries:
        return []
    matrix = np.column_stack(columns)
    bounds = _intervals(matrix, [e["family_size"] for e in entries], draws)
    for e, ci in zip(entries, bounds, strict=True):
        scale = 100 if e["unit"] == "pp" else 1
        e["estimate"] *= scale
        e.update(zip(("lo95", "hi95", "adj_lo", "adj_hi"), (scale*ci[:4]).tolist(), strict=True))
        local = e["family"] in ("native_C", "native_D")
        e.update(within_k_lo=scale*float(ci[4]) if local else None, within_k_hi=scale*float(ci[5]) if local else None)
    return entries


def analyze(data_dir, runs):
    """Validate complete cells. Return only approved aggregates, including explicit coverage gaps."""
    reg, panel, cells, registrations = _load(Path(data_dir), [Path(p) for p in runs])
    required = {(s, a, k) for s in SEEDS for a in "ABCD" for k in K}
    gaps = [f"{s}-{a}-K{k}" for s, a, k in sorted(required.difference(cells))]
    complete = (not gaps and reg["split"] == "development" and reg["limit"] is None
                and (reg["images"], reg["pairs"]) == (1538, 5068))
    strata, table, effects = [], [], []
    for label in ("all", *SIZES):
        stats, scores, rows = _stratum(panel, cells, label)
        strata.append(stats)
        table.extend(rows)
        effects.extend(_contrasts(scores, label, DRAWS))
    return dict(status="complete diagnostic" if complete else "partial diagnostic",
                split=reg["split"], limit=reg["limit"], update=reg["update"], photos=reg["images"],
                pairs=reg["pairs"], recipients=2*reg["pairs"], scored_cells=len(cells),
                geometry_cells=strata[0]["geometry_cells"], missing_cells=gaps,
                registrations=registrations, audit_sha256=reg["audit"], code_sha256=reg["code"],
                original_audit=reg["audit"] == NATIVE_AUDIT, unit="photo", draws=DRAWS, bootstrap_seed=42,
                batch_pairs=reg["batch_size"], prompt_width=reg["prompt_width"],
                geometry_available=bool(reg.get("record_geometry")),
                frozen_training_k=72, missing_size_cells={r["stratum"]: len(cells)-r["scored_cells"]
                                                          for r in strata[1:]},
                controls=dict(image_only_swap_checked=sum(key[1] in "AB" for key in cells),
                              cross_k_text_checked=len(cells)-len({key[:2] for key in cells})),
                strata=strata, cells=table, contrasts=effects,
                methods=[
                    "Frozen K72 fits. Diagnostic inference only. No independent confirmation or latency claim.",
                    "Average recipient directions and pairs within each photo, then weight photos equally. Never pool seeds.",
                    "Correct means valid IoU >= 0.5. Include invalid boxes as misses with zero IoU. Counts are unweighted.",
                    "Matched minus swapped uses the recipient decoder prompt. Raster sorts the same support after extraction.",
                    "Order = matched minus matched raster. Swap-order = native swap gap minus raster swap gap.",
                    "Kx-Ky subtracts the same paired contrast at Ky from Kx before resampling.",
                    "Original box area in px^2. Small <1024, medium [1024,9216), large >=9216. Photos can span sizes.",
                    "Skip unresolved mixed-size cells and strata below two photos. Null geometry means unavailable.",
                    "Patch fractions include all K centers. Valid-only quantities exclude empty selections within each photo.",
                    "PCG64(42) paired whole-photo percentile intervals. Nominal 95% and Bonferroni within each named family, metric and stratum.",
                    "Two native effects x two seeds x three K = 12 per connector. within_k uses four tests as in #68.",
                    "K16-K72 swap interaction family = two arms x two seeds. No adjustment across families, metrics or size strata.",
                    "Counts of missing cells refer to A/B/C/D only. X is optional. A driver report does not attest process teardown.",
                    "Completeness refers to native outcomes. Check geometry_available and each size denominator separately.",
                    "A swap effect may reflect presentation order or decoder familiarity. Raster still retains global context.",
                ])


def wandb_metrics(report):
    """Scalar-only, offline payload. This module never imports or contacts W&B."""
    out = {f"panel/{key}": report[key] for key in ("photos", "pairs", "recipients", "scored_cells", "geometry_cells")}
    for r in report["cells"]:
        if r["stratum"] == "all":
            # Keep high-cardinality breakdowns in the aggregate CSV artifact.
            keys = ("correct", "valid", "iou", "at_limit", "hit", "target_minus_donor",
                    "padding_fraction", "jaccard") if r["condition"] == "matched" else ("correct",)
            for name in keys:
                if r[name] is not None:
                    out[f'K{r["k"]}/{r["seed"]}{r["arm"]}/{r["condition"]}/{name}'] = r[name]
    for e in report["contrasts"]:
        if (e["metric"] == "correct" and e["stratum"] == "all"
                and e["family"] in ("native_C", "native_D", "swap_16_72", "order_interaction")):
            for field in ("estimate", "lo95", "hi95", "adj_lo", "adj_hi"):
                out[f'{e["scope"]}/{e["seed"]}/{e["contrast"]}/{field}_pp'] = e[field]
    return out


_INK = "#132D43"
_MUTED = "#486578"
_COLORS = {42: "#056A73", 43: "#994421"}


def _plots(report, output):
    from matplotlib import rc_context
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    def page(title, sub, note):
        fig = Figure(figsize=(14, 8.5), facecolor="white")
        fig.text(.04, .94, "SOFTWHERE    /    REFCOCO     •     FROZEN K72 CHECKPOINTS", color=_MUTED,
                 weight="bold", fontsize=10)
        fig.text(.96, .94, f'{report["status"].upper()}     /     {report["split"].upper()}     /     UPDATE {report["update"]}',
                 ha="right", fontsize=10, color=_MUTED, weight="bold")
        fig.text(.04, .871, title, weight="bold", color=_INK, fontsize=23)
        fig.text(.04, .824, sub, color=_MUTED, fontsize=12)
        fig.text(.04, .062, note, fontsize=10, color=_INK)
        fig.text(.04, .029, f'{report["photos"]:,} photos   /   {report["pairs"]:,} pairs   /   '
                 f'{report["recipients"]:,} recipients   /   Equal photo weights   /   Shared photos across seeds',
                 fontsize=10, color=_MUTED)
        return fig

    def save(fig, name):
        fig.savefig(output/(name+".png"), dpi=160)
        pdf.savefig(fig)
        fig.clear()

    def forest(name, title, subtitle, rows, metric="correct"):
        lookup = {(r["seed"], r["scope"], r["contrast"], r["stratum"]): r
                  for r in report["contrasts"] if r["metric"] == metric}
        note = (f'Bars show paired {report["draws"]:,}-draw whole-photo intervals. Thick = nominal 95%. '
                'Thin = family-adjusted. A dash indicates unavailable evidence.')
        fig = page(title, subtitle, note)
        bounds = [r[t] for s in SEEDS for _, k, a, g in rows
                  if (r := lookup.get((s, k, a, g))) for t in ("adj_lo", "adj_hi")]
        limit = max([1.] + [abs(v)*1.13 for v in bounds])
        for i, seed in enumerate(SEEDS):
            ax = fig.add_axes([.216+i*.426, .17, .267, .565])
            ax.set_xlim(-limit, limit)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.set_ylim(len(rows)-.5, -.5)
            ax.set_yticks(range(len(rows)), [x[0] for x in rows] if i == 0 else [""]*len(rows))
            ax.set_title(f"Seed {seed}    /    percentage points", fontsize=12, weight="bold", color=_COLORS[seed], pad=11)
            ax.tick_params(length=0, pad=7, colors=_INK)
            ax.spines[:].set_visible(False)
            ax.grid(axis="x", color="#DFE9EE", linewidth=.8)
            ax.axvline(0, color=_MUTED, linewidth=1.1)
            for j, (_, k, a, g) in enumerate(rows):
                if j % 2 == 0:
                    ax.axhspan(j-.5, j+.5, color="#F1F6F8", zorder=-1)
                r = lookup.get((seed, k, a, g))
                if r:
                    ax.plot([r["adj_lo"], r["adj_hi"]], [j, j], lw=1.25, color=_INK)
                    ax.plot([r["lo95"], r["hi95"]], [j, j], lw=4, color=_COLORS[seed])
                    ax.scatter(r["estimate"], j, s=58, color=_COLORS[seed], edgecolor="white", zorder=4)
                ax.text(1.04, j, f'{r["estimate"]:+.2f}' if r else "—", transform=ax.get_yaxis_transform(),
                        color=_INK, weight="bold", va="center")
        save(fig, name)

    with rc_context({"font.family": "DejaVu Sans", "font.size": 10.5, "pdf.fonttype": 42}), PdfPages(
            output/"budgets.pdf", metadata={"CreationDate": None, "ModDate": None}) as pdf:
        primary = [(f"K{k}    {arm}", f"K{k}", arm, "all") for k in K
                   for arm in ("C-A", "C-swap", "D-B", "D-swap")]
        interaction = [(f"K16 − K72    {arm}-swap", "K16-K72", arm+"-swap", "all") for arm in "CD"]
        forest("01-native", "Does expression conditioning improve box accuracy?",
               "Swap = matched minus swapped sites. Positive values favor matched. Adjustment covers 12 tests per connector or 4 interactions.",
               primary+interaction)
        fig = page("How much of the swap gap survives raster ordering?",
                   "Box accuracy at IoU ≥ 0.5. Sorting projected tokens preserves the selected set and can change decoder familiarity.",
                   "Each line compares matched and swapped at the same K. Missing points were not estimated. Only shared conditions can identify an interaction.")
        subset = {(r["seed"], r["scope"], r["contrast"]): r["estimate"] for r in report["contrasts"]
                  if r["metric"] == "correct" and r["stratum"] == "all"}
        axes = fig.subplots(2, 2, sharey=True)
        fig.subplots_adjust(top=.732, bottom=.15, left=.095, right=.955, hspace=.54, wspace=.14)
        for i, arm in enumerate("CD"):
            for j, seed in enumerate(SEEDS):
                ax = axes[i, j]
                ax.set_title(f"{arm}   /   {'MLP' if arm == 'C' else 'Gated'}     •     seed {seed}",
                             loc="left", fontsize=11, color=_INK, weight="bold")
                ax.set_xticks([0, 1, 2], ["K16", "K32", "K72"])
                ax.set_xlim(-.25, 2.25)
                ax.axhline(0, color=_MUTED, lw=.9)
                ax.grid(axis="y", color="#DFE9EE")
                ax.spines[:].set_visible(False)
                ax.tick_params(length=0, colors=_INK)
                if j == 0:
                    ax.set_ylabel("Swap gap (pp)")
                for label, color, marker in (("swap", "#056A73", "o"), ("raster-swap", "#994421", "s")):
                    y = [subset.get((seed, f"K{k}", f"{arm}-{label}"), np.nan) for k in K]
                    ax.plot(range(3), y, color=color, marker=marker, markersize=7, linewidth=2,
                            linestyle="-" if label == "swap" else "--")
                if not any(
                        (seed, f"K{k}", arm+"-swap") in subset for k in K):
                    ax.text(.5, .65, "Unavailable", transform=ax.transAxes, color=_MUTED, ha="center")
        fig.legend([Line2D([], [], marker="o", color="#056A73"), Line2D([], [], marker="s", ls="--", color="#994421")],
                   ["Native order", "Raster order"], frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(.97, .804))
        save(fig, "02-order")
        fig = page("Can the selected sites reach the intended object?",
                   "Matched prompts. Accuracy, valid boxes, mean IoU, decode limit, target hits and padding are percentages. Jaccard compares the two site sets.",
                   "Site fractions use all K centers. Target − donor is in percentage points. A dash denotes missing geometry or an absent cell.")
        cells = {(r["seed"], r["k"], r["arm"]): r for r in report["cells"]
                 if r["condition"] == "matched" and r["stratum"] == "all"}
        labels = [(k, a) for k in K for a in "ACBDX" if a != "X" or any((s, k, a) in cells for s in SEEDS)]
        for j, seed in enumerate(SEEDS):
            left = .038+j*.476
            fig.text(left, .764, f"Seed {seed}", color=_COLORS[seed], fontsize=13, weight="bold")
            ax = fig.add_axes([left, .123, .45, .62])
            ax.axis("off")
            data = []
            for k, a in labels:
                d = cells.get((seed, k, a), {})
                row = [f"K{k} {a}"]
                for m in ("correct", "valid", "iou", "at_limit", "hit", "target_minus_donor", "padding_fraction", "jaccard"):
                    v = d.get(m)
                    row.append("—" if v is None else f"{v:.3f}" if m == "jaccard" else f"{100*v:.1f}")
                data.append(row)
            t = ax.table(cellText=data, colLabels=["Arm", "Acc", "Valid", "IoU", "Limit", "Hit", "T−D", "Pad", "Jacc."],
                         cellLoc="center", bbox=(0, 0, 1, 1))
            t.auto_set_font_size(False)
            t.set_fontsize(9.3)
            for (r, c), cell in t.get_celld().items():
                cell.set_edgecolor("white")
                cell.set_facecolor(_COLORS[seed] if not r else "#E9F2F5" if r % 2 else "#F7FAFB")
                cell.set_text_props(color="white" if not r else _INK, weight="bold" if not r or not c else "normal")
        save(fig, "03-controls")
        if report["geometry_cells"]:
            forest("04-coverage", "Does conditioning improve target coverage?",
                   "At least one selected patch center inside the original target after letterboxing. Coverage alone cannot establish a localization gain.",
                   primary+interaction, "hit")
        if any(e["stratum"] != "all" for e in report["contrasts"]):
            rows = [(f"{g.title()}    K{k}    {a}-swap", f"K{k}", a+"-swap", g)
                    for g in SIZES for k in K for a in "CD"]
            forest("05-size" if report["geometry_cells"] else "04-size", "Do swap gaps vary with target size?",
                   "Box accuracy by original area (px²). Small < 1,024. Medium 1,024 to < 9,216. Large ≥ 9,216. No adjustment across strata.", rows)


def write(report, output):
    output = Path(output)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, obj in (("report", report), ("wandb", wandb_metrics(report))):
        (output/(name+".json")).write_text(json.dumps(obj, sort_keys=True, allow_nan=False, indent=2)+"\n")
    for name in ("strata", "cells", "contrasts"):
        with (output/(name+".csv")).open("w", newline="") as f:
            if report[name]:
                writer = csv.DictWriter(f, fieldnames=report[name][0])
                writer.writeheader()
                writer.writerows(report[name])
    _plots(report, output)
    files = sorted(output.iterdir())
    (output/"SHA256SUMS").write_text("".join(f"{_digest(p)}  {p.name}\n" for p in files))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--require-geometry", action="store_true")
    args = parser.parse_args(argv)
    _check(not args.output.exists() and not args.output.is_symlink()
           and all(not args.output.resolve().is_relative_to(p.resolve()) for p in (args.data_dir, *args.runs)),
           "Use a fresh output directory outside all inputs")
    report = analyze(args.data_dir, args.runs)
    if args.require_complete:
        _check(report["status"] == "complete diagnostic", "Missing full panel or core cells")
    if args.require_geometry:
        _check(report["scored_cells"] == report["geometry_cells"], "Missing geometry")
    write(report, args.output)
    print(report["status"], report["photos"], "photos,", report["scored_cells"], "cells")


if __name__ == "__main__":
    main()
