"""Independent CPU readback of private UNC donor x site receipts. Export aggregates only.

Run with --root, --registration-sha256, --scores (#71), --replay and --donor-replay
(#72), --data-dir and a new --output JSON file. Source arguments must match scoring.
No image, model, tokenizer or accelerator is needed for this pass.

Optional --categories must be a private JSON file with schema
"unc-development-categories-v1", audit_sha256 and categories. The last field
maps decimal annotation IDs to positive integer COCO category IDs for exactly
the expressions on the eligible historical UNC development photographs.
Pin its byte SHA256 before scoring. Full runs additionally require at least one
original same-category pair. Category summaries are descriptive only.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re

import numpy as np

from tools import verify_refcoco_decoder as old
from tools.verify_refcoco_decoder import _check, _fp, _parse
from tools.refcoco_decoder_dependence import check_groups

TAGS = ("42-B", "42-D", "43-D", "43-B")
NATIVE = ("matched", "swapped", "wrong_image", "wrong_swapped", "blank", "blank_swapped")
CELLS = (*NATIVE, *(k + "_raster" for k in NATIVE), "sham")
REUSED = ("matched", "swapped", "wrong_image")
METRICS = ("accuracy_pct", "invalid_pct", "iou", "margin_nats")
SCHEMA = "unc-k72-donor-sites-v1"
DRAWS = 20_000
SEED = 42
# Canonical hashes from the public PR #72 primary and donor aggregates.
REPLAY = "49ce3fc4d67f50e5d3276bfb93df25ea97d286d374641fbecdd6ad11fd04bcc2"
SEAL = "81f0421045786e36031b1b21709ca0394195e298ec09d5e8679a3f1311f915b7"
DONOR = "294a3f52b33258eb0dd21782eac8ed64e7764c727625f0cb5f8407879cd914b1"
DONOR_CELLS = {
    "42-D": "bc21ca50a960f95197f83d1222324872cdf237d9b2cb1cd3fd1689997804606d",
    "43-D": "3cef70fa2b093e44ca5aebc1757de16c9bd0ae8a3fddf6b3363aa26c69640e9e",
}


def private(path, directory=False):
    _check(not path.is_symlink() and (path.is_dir() if directory else path.is_file())
           and path.stat().st_uid == os.geteuid() and not path.stat().st_mode & 0o077,
           "Require owner-only, unlinked inputs and receipts")


def read(path, digests=None):
    private(path)
    return _parse(old._bytes(path, digests=digests))


def source_args(parser):
    for key in ("data-dir", "scores", "replay", "donor-replay"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--categories", type=Path, help="Training-development category sidecar")
    parser.add_argument("--categories-sha256", help="Required byte digest when supplying --categories")


def category_map(args, rows, audit):
    if args.categories is None:
        _check(args.categories_sha256 is None, "Missing --categories")
        return None
    _check(bool(args.categories_sha256), "Pin --categories with --categories-sha256")
    private(args.categories)
    payload = _parse(old._bytes(args.categories, args.categories_sha256))
    classes = payload["categories"]
    expected = {str(r["ann_id"]) for row in rows for r in row["expressions"]}
    _check(set(payload) == {"schema", "audit_sha256", "categories"}
           and payload["schema"] == "unc-development-categories-v1" and payload["audit_sha256"] == audit
           and type(classes) is dict and set(classes) == expected
           and all(type(c) is int and c > 0 for c in classes.values()),
           "Category sidecar must cover exactly the eligible development photographs")
    return {int(k): v for k, v in classes.items()}


def category_support(panel):
    """Count the original same-category pairs without using any scores."""
    if panel.classes is None:
        return 0
    return sum(panel.classes[row["expressions"][a]["ann_id"]] == panel.classes[row["expressions"][b]["ann_id"]]
               for row in panel.rows for a, b in row["pairs"])


def category_foil(row, pair, side, classes):
    """Prefer the original paired foil, then the lowest eligible annotation ID."""
    if classes is None:
        return None
    refs = row["expressions"]
    target, partner = (refs[pair[k]] for k in (side, 1-side))
    candidates = [r for r in refs if r["ann_id"] != target["ann_id"]
                  and classes[r["ann_id"]] == classes[target["ann_id"]]
                  and r["text"].casefold() != target["text"].casefold()
                  and old._iou(r["box"], target["box"]) < .5]
    return min(candidates, default=None,
               key=lambda r: (r["ann_id"] != partner["ann_id"], r["ann_id"], r["sent_id"]))


@dataclass
class Panel:
    source: dict
    rows: list
    donors: list
    groups: np.ndarray
    history: dict  # (fit, photo, pair, direction) -> (ordered sites, previous generations)
    classes: dict | None
    pins: dict


def _past(args, tag, rank, n, tasks, job, donor, replay_files, donor_files):
    suffix = Path(tag)/f"rank-{rank}"/f"batch-{n:06d}.json"
    batch = read(args.replay/suffix, replay_files)
    key = _fp([job, tag, rank, n, tasks])
    prev = batch["rows"]
    _check(batch["binding"] == key and batch["sha256"] == _fp([key, prev])
           and len(prev) == 2*len(tasks), "Invalid #72 recipient receipt")
    batch = read(args.donor_replay/suffix, donor_files)
    key = _fp([donor, tag, rank, n, tasks])
    rec = batch["record"]
    predictions = rec["predictions"]
    anchors = [r["matched"] for r in prev if r["photo"]//4 < 8 and r["pair"] == 0]
    _check(batch["binding"] == key and batch["sha256"] == _fp([key, rec])
           and len(predictions) == len(prev) and rec["verified_anchors"] == len(anchors)
           and rec["anchor_sha256"] == _fp(anchors), "Invalid #72 donor receipt")
    results = []
    for j, (row, wrong) in enumerate(zip(prev, predictions, strict=True)):
        _check((row["photo"], row["pair"], row["side"]) == (*tasks[j//2], j%2),
               "Mismatched #72 recipient")
        results.append(dict(matched=row["matched"]["scalar"], swapped=row["swapped"]["scalar"],
                            wrong_image=wrong["scalar"]))
    return results


def inputs(args):
    """Rebind only the required four fits. Neither official manifest nor images are opened."""
    for root in (args.scores, args.replay, args.donor_replay):
        private(root, True)
        old._directory(root)
    reg, means = old._registration(args.scores)
    rows = old._panel(args.data_dir, reg)
    work = old._work(rows)
    classes = category_map(args, rows, reg["audit"])
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["size"][0]/rows[i]["size"][1], rows[i]["sha256"]))
    groups = np.empty(len(rows), dtype=np.int64)
    groups[order] = np.arange(len(rows))//2
    donors = [0]*len(rows)
    for a, b in zip(order[::2], order[1::2], strict=True):
        donors[a], donors[b] = b, a
    check_groups(groups, donors)
    job = old._job(args.replay, reg, work, REPLAY)
    seal = read(args.replay/"complete.json")
    donor = read(args.donor_replay/"registration.json")
    completed = read(args.donor_replay/"complete.json")
    _check(_fp(seal) == SEAL and seal["registration"] == REPLAY and _fp(donor) == DONOR
           and donor["replay"] == SEAL and donor["group_sha256"] == _fp(groups.tolist())
           and completed["registration_sha256"] == DONOR and completed["replay_sha256"] == SEAL
           and completed["donor_sha256"] == DONOR_CELLS and completed["positive_both"] is False,
           "Wrong #72 reference or decision")
    history, evidence = {}, {}
    for tag in TAGS:
        scores, details, replay_files, donor_files = [], [], [], []
        rates = np.zeros((len(rows), len(old.NATIVE), len(old.METRICS)), dtype=np.float64)
        for rank, shard in enumerate(work):
            for root in (args.scores, args.replay, args.donor_replay) if tag.endswith("D") else (args.scores,):
                old._directory(root/tag/f"rank-{rank}")
            for n, tasks in enumerate(shard):
                path = args.scores/tag/f"rank-{rank}"/f"batch-{n:06d}.json"
                pairs = old._original(path, _fp([reg, tag, rank, n, tasks]), tasks, rows, scores, details)
                prev = (_past(args, tag, rank, n, tasks, job, donor, replay_files, donor_files)
                        if tag.endswith("D") else [None]*(2*len(tasks)))
                for j, (i, pair) in enumerate(tasks):
                    for side, item in enumerate(pairs[j]):
                        ids = item["sites"]
                        _check(all(type(s) is int and 0 <= s < 1369 for s in ids), "Invalid site")
                        history[tag, i, pair, side] = (ids, prev[2*j+side])
                        rates[i] += [[item["metrics"][c][m] for m in old.METRICS] for c in old.NATIVE]
                    _check(not tag.endswith("B") or pairs[j][0]["sites"] == pairs[j][1]["sites"],
                           "Historical image-only sites changed")
        if tag.endswith("D"):
            _check(_fp(replay_files) == seal["cells"][tag]["sha256"]
                   and _fp(donor_files) == DONOR_CELLS[tag], "Changed #72 files")
        rates /= np.array([2*len(row["pairs"]) for row in rows])[:, None, None]
        expected = [[means[tag][c][m] for m in old.METRICS] for c in old.NATIVE]
        _check(np.allclose(rates.mean(0), expected, rtol=0, atol=1e-11), "Changed #71 means")
        evidence[tag] = _fp([scores, details])
    pins = dict(original=old.REGISTRATION, manifest=reg["audit"], panel=reg["panel"], teacher=reg["teacher"],
                checkpoints={t: reg["checkpoints"][t] for t in TAGS}, source_code=reg["code"],
                details=evidence, replay=SEAL, donor=DONOR, categories=args.categories_sha256)
    return Panel(reg, rows, donors, groups, history, classes, pins)


def plan(panel, smoke, width):
    """Smoke checks the first pair on each original rank. It has no interval estimates."""
    _check(type(smoke) is bool and type(width) is int and 1 <= width <= 64, "Invalid shard settings")
    work = []
    for rank in range(4):
        pairs = [(i, j) for i in range(rank, len(panel.rows), 4) for j in range(len(panel.rows[i]["pairs"]))]
        if smoke:
            pairs = pairs[:1]
        work.append([pairs[i:i+width] for i in range(0, len(pairs), width)])
    return work


def code_hash():
    here = Path(__file__).resolve()
    files = (here, here.with_name("run_refcoco_donor_sites.py"),
             here.parent.parent/"textaware"/"refcoco_donor_sites.py",
             here.with_name("verify_refcoco_decoder.py"), here.with_name("refcoco_shadow_panel.py"),
             here.with_name("refcoco_decoder_dependence.py"), here.with_name("run_refcoco_shadow.py"))
    return _fp([sha256(p.read_bytes()).hexdigest() for p in files])


def registration(panel, smoke, width, versions, witness=None, overlap=None):
    work = plan(panel, smoke, width)
    if smoke:
        _check(witness is None and overlap is None, "Unexpected smoke references")
    else:
        _check(category_support(panel) > 0, "Full scoring requires a category map with same-category pairs")
        _check(isinstance(witness, str) and re.fullmatch("[0-9a-f]{64}", witness)
               and type(overlap) is dict and set(overlap) == set(TAGS)
               and all(type(d) is list and len(d) == 4 and all(
                   type(x) is str and re.fullmatch("[0-9a-f]{64}", x) for x in d)
                       for d in overlap.values()), "Full scoring requires a verified smoke seal and all ranks")
    return dict(schema=SCHEMA, code=code_hash(), sources=panel.pins, fits=list(TAGS),
                cells=list(CELLS), smoke=smoke, smoke_sha256=witness, smoke_overlap=overlap,
                pairs_per_batch=width,
                work=_fp(work), batches=list(map(len, work)), versions=versions, world_size=4,
                decoder="scalar", budget=72, update=128, draws=DRAWS, bootstrap_seed=SEED,
                blank="letterbox_fill_recipient_prefix", raster="after_projection",
                same_category="paired_then_lowest_ann_id", anchors_per_rank=1 if smoke else 8)


def paths(root, reg, tag, rank, n, tasks):
    return (root/tag/f"rank-{rank}"/f"batch-{n:06d}.json", _fp([reg, tag, rank, n, tasks]))


def target_info(panel, photo, pair, side):
    row = panel.rows[photo]
    indices = row["pairs"][pair]
    target, foil = (row["expressions"][indices[k]] for k in (side, 1-side))
    extra = category_foil(row, indices, side, panel.classes)
    return row, target, foil, extra


def validate_rows(panel, tag, tasks, rows, stops, ordinary):
    """Reconstruct recipient identity, ordered sites, box outcomes, anchors and invariants."""
    _check(type(rows) is list and len(rows) == len(tasks)*2, "Unexpected recipient count")
    for k, item in enumerate(rows):
        i, j = tasks[k//2]
        s = k % 2
        ids, previous = panel.history[tag, i, j, s]
        other = panel.history[tag, i, j, 1-s][0]
        row, target, foil, extra = target_info(panel, i, j, s)
        anchored = previous is not None and i//4 < 8 and j == 0
        _check(set(item) == {"key", "donor", "layouts", "anchor", "cells"}
               and _fp(item["key"]) == _fp([i, j, s])
               and type(item["donor"]) is int and item["donor"] == panel.donors[i]
               and item["layouts"] == _fp([ids, other]) and item["anchor"] is anchored
               and set(item["cells"]) == set(CELLS), "Wrong recipient binding")
        _check(not tag.endswith("B") or ids == other, "Image-only layout changed")
        cells = item["cells"]
        for name, rec in cells.items():
            _check(set(rec) == {"prediction", "true", "foil", "same_foil"}, "Unexpected fields")
            pred = rec["prediction"]
            old._prediction(pred, target["box"], row["size"], stops, ordinary)
            sums = [rec["true"], rec["foil"]]
            if extra is None:
                _check(rec["same_foil"] is None, "Spurious category result")
            else:
                sums.append(rec["same_foil"])
                if extra["ann_id"] == foil["ann_id"]:
                    _check(rec["same_foil"] == rec["foil"], "Paired foil mismatch")
            _check(all(type(v) in (int, float) and math.isfinite(v) and v <= 0 for v in sums),
                   "Invalid teacher-forced score")
            if previous is not None and name in REUSED:
                _check(_fp(pred) == _fp(previous[name]), "Historical scalar result changed")
        _check(_fp(cells["sham"]) == _fp(cells["matched"]), "Independent sham mismatch")
        if ids == other:
            for suffix in ("", "_raster"):
                for a, b in (("matched", "swapped"), ("wrong_image", "wrong_swapped"),
                             ("blank", "blank_swapped")):
                    _check(_fp(cells[a+suffix]) == _fp(cells[b+suffix]), "Identical layout mismatch")


def load_batch(path, key, panel, tag, tasks, stops, ordinary, digests=None):
    receipt = read(path, digests)
    rows = receipt["rows"]
    _check(set(receipt) == {"binding", "sha256", "rows"} and receipt["binding"] == key
           and receipt["sha256"] == _fp([key, rows]), "Batch checksum mismatch")
    validate_rows(panel, tag, tasks, rows, stops, ordinary)
    return rows


def check_overlap(reg, tag, rank, rows):
    """Each rank starts with both directions of its first pair, independent of chunk width."""
    _check([r["key"] for r in rows[:2]] == [[rank, 0, 0], [rank, 0, 1]], "Wrong smoke overlap")
    digest = _fp(rows[:2])
    if not reg["smoke"]:
        _check(digest == reg["smoke_overlap"][tag][rank], "Smoke/full mismatch across donor-site cells")
    return digest


def summarize_archive(root, panel, reg, *, reduce=False):
    """Revalidate every private shard even on resume. Never seal a partial run."""
    private(root, True)
    old._directory(root)
    _check(_fp(read(root/"registration.json")) == _fp(reg) and not any(root.glob("*/rank-*/conflict-*")),
           "Wrong registration or unresolved conflict")
    work = plan(panel, reg["smoke"], reg["pairs_per_batch"])
    _check(_fp(work) == reg["work"] and {x.name for x in root.iterdir() if x.is_dir() and
           not x.name.startswith("turn-")} == set(TAGS), "Unexpected fits or task order")
    seal, fits, overlap = {}, {}, {tag: [] for tag in TAGS}
    stops, ordinary = set(), set()
    for tag in TAGS:
        private(root/tag, True)
        _check({x.name for x in (root/tag).iterdir()} == {f"rank-{i}" for i in range(4)}, "Rank coverage")
        files = []
        totals = Accumulator(len(panel.rows)) if reduce else None
        anchors = 0
        for rank, shard in enumerate(work):
            folder = root/tag/f"rank-{rank}"
            private(folder, True)
            _check(sorted(p.name for p in folder.glob("*.json")) ==
                   [f"batch-{n:06d}.json" for n in range(len(shard))], "Unplanned or missing batch")
            for n, tasks in enumerate(shard):
                path, key = paths(root, reg, tag, rank, n, tasks)
                rows = load_batch(path, key, panel, tag, tasks, stops, ordinary, files)
                if n == 0:
                    overlap[tag].append(check_overlap(reg, tag, rank, rows))
                anchors += sum(r["anchor"] for r in rows)
                if reduce:
                    totals.add(panel, rows)
        count = sum(len(batch) for shard in work for batch in shard)*2
        _check(anchors == (reg["anchors_per_rank"]*8 if tag.endswith("D") else 0), "Anchor coverage")
        seal[tag] = dict(recipients=count, anchors=anchors, sha256=_fp(files))
        if reduce:
            fits[tag] = totals.finish(panel, tag, reg["smoke"])
    return dict(registration=_fp(reg), cells=seal, smoke=reg["smoke"], overlap=overlap), fits


def _intervals(values, *, draws=DRAWS):
    """Joint paired draws over rows. Reinitialize identically for each fit and unit."""
    n, width = values.shape
    out = np.empty((draws, width), dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(SEED))
    for start in range(0, draws, 128):
        part = out[start:start+128]
        indices = rng.integers(n, size=(len(part), n))
        indices += n*np.arange(len(part))[:, None]
        counts = np.bincount(indices.ravel(), minlength=indices.size).reshape(indices.shape)
        part[:] = (counts @ values)/n
    tail = .025 / len(TAGS)
    return np.quantile(out, [.025, .975, tail, 1-tail], axis=0, method="linear")


def contrasts(cells, order, tag, *, draws=DRAWS):
    """Photo means in, pp for rates. Four primary accuracy CIs at 98.75%.

    A positive interaction means a larger own-minus-paired gap with the real
    photo and prefix. Neither a positive interaction nor a positive image
    effect establishes that the reader uses hidden detail at four additions.
    """
    _check(tag in TAGS and set(cells) == set(CELLS), "Wrong reader or cell coverage")
    n = len(order)*2
    _check(n > 0 and order.shape == (n//2, 2) and order.dtype.kind in "iu"
           and np.array_equal(np.sort(order.ravel()), np.arange(n)), "Invalid donor partition")
    _check(all(x.shape == (n, len(METRICS)) and x.dtype.kind == "f" and np.isfinite(x).all()
               and not np.ma.isMaskedArray(x) for x in cells.values()), "Invalid paired metric matrix")
    photo, donor = {}, {}
    for suffix in ("", "_raster"):
        m, s, w, x, b, y = (cells[k+suffix] for k in NATIVE)
        photo["recipient_site"+suffix] = m-s
        photo["blank_site"+suffix] = b-y
        photo["recipient_minus_blank"+suffix] = m-b
        donor["donor_site"+suffix] = w-x
        donor["interaction"+suffix] = (m-s)-(w-x)
        donor["image_own"+suffix] = m-w
        donor["image_paired"+suffix] = s-x
    photo["recipient_order"] = photo["recipient_site"]-photo["recipient_site_raster"]
    donor["interaction_order"] = donor["interaction"]-donor["interaction_raster"]
    family = "image_own" if tag.endswith("B") else "interaction"
    result = {}
    for unit, effects in (("photo", photo), ("reciprocal_donor_pair", donor)):
        matrix = np.column_stack(list(effects.values()))
        if effects is donor:
            matrix = matrix[order].mean(axis=1)
        bounds = _intervals(matrix, draws=draws)
        for j, name in enumerate(effects):
            result[name] = {"unit": unit, "clusters": len(matrix)}
            for offset, metric in enumerate(METRICS):
                col = j*len(METRICS) + offset
                x = matrix[:, col]
                nz = int(np.count_nonzero(np.abs(x) > 1e-12))
                supported = nz > 1 and np.ptp(x) > 1e-12
                record = dict(estimate=float(x.mean()), nonzero_clusters=nz,
                              lo95=float(bounds[0, col]) if supported else None,
                              hi95=float(bounds[1, col]) if supported else None)
                if name == family and metric == "accuracy_pct":
                    record.update(adj_lo=float(bounds[2, col]) if supported else None,
                                  adj_hi=float(bounds[3, col]) if supported else None)
                result[name][metric] = record
    return result


class Accumulator:
    """Average both recipients, then pairs, then photos. No filtering on success."""

    def __init__(self, n):
        self.count = np.zeros(n, dtype=np.int64)
        self.sums = np.zeros((n, len(CELLS), len(METRICS)), dtype=np.float64)
        self.hits = np.zeros((len(CELLS), 2), dtype=np.int64)
        self.same_count = np.zeros(n, dtype=np.int64)
        self.same_margin = np.zeros((n, len(CELLS)), dtype=np.float64)
        self.same_pair_count = np.zeros(n, dtype=np.int64)
        self.same_pair_sums = np.zeros_like(self.sums)
        self.moves = {name: {"repairs": 0, "harms": 0} for name in
                      ("recipient_site", "donor_site", "image_own", "blank_site")}

    def add(self, panel, rows):
        for item in rows:
            i, j, s = item["key"]
            _, _, foil, extra = target_info(panel, i, j, s)
            self.count[i] += 1
            same_pair = extra is not None and foil["ann_id"] == extra["ann_id"]
            self.same_count[i] += int(extra is not None)
            self.same_pair_count[i] += int(same_pair)
            for k, name in enumerate(CELLS):
                cell = item["cells"][name]
                pred = cell["prediction"]
                self.hits[k] += (pred["correct"], pred["invalid"])
                values = (100.*pred["correct"], 100.*pred["invalid"], pred["iou"],
                          cell["true"]-cell["foil"])
                self.sums[i, k] += values
                if extra is not None:
                    self.same_margin[i, k] += cell["true"]-cell["same_foil"]
                if same_pair:
                    self.same_pair_sums[i, k] += values
            for key, a, b in (("recipient_site", "matched", "swapped"),
                              ("donor_site", "wrong_image", "wrong_swapped"),
                              ("image_own", "matched", "wrong_image"),
                              ("blank_site", "blank", "blank_swapped")):
                x, y = (item["cells"][c]["prediction"]["correct"] for c in (a, b))
                self.moves[key]["repairs"] += int(x and not y)
                self.moves[key]["harms"] += int(y and not x)

    def finish(self, panel, tag, smoke):
        mask = self.count > 0
        _check(self.count.tolist() == [2*len(r["pairs"]) if not smoke else 2*int(i < 4)
                                        for i, r in enumerate(panel.rows)], "Incomplete photo coverage")
        avg = self.sums[mask]/self.count[mask, None, None]
        cells = dict(zip(CELLS, avg.transpose(1, 0, 2), strict=True))
        rates = {}
        for k, (key, x) in enumerate(cells.items()):
            rates[key] = dict(zip(METRICS, x.mean(axis=0).tolist(), strict=True),
                              correct=int(self.hits[k, 0]), invalid=int(self.hits[k, 1]))
        categories = dict(status="missing" if panel.classes is None else "available",
                          eligible_recipients=int(self.same_count.sum()),
                          eligible_photos=int((self.same_count > 0).sum()),
                          original_same_category_pairs=int(self.same_pair_count.sum()//2))
        if self.same_count.any():
            # Additional foils are a separate descriptive per-eligible-recipient
            # mean within each photo, with one vote per supported photo.
            ok = self.same_count > 0
            mean = (self.same_margin[ok]/self.same_count[ok, None]).mean(axis=0)
            categories["margin_nats"] = dict(zip(CELLS, mean.tolist(), strict=True))
        if self.same_pair_count.any():
            ok = self.same_pair_count > 0
            mean = (self.same_pair_sums[ok]/self.same_pair_count[ok, None, None]).mean(axis=0)
            categories["original_same_category_photos"] = int(ok.sum())
            categories["original_same_category_means"] = {
                k: dict(zip(METRICS, x.tolist(), strict=True)) for k, x in zip(CELLS, mean, strict=True)}
        result = dict(photos=int(mask.sum()), recipients=int(self.count.sum()), cells=rates,
                      recipient_changes=self.moves, same_category=categories)
        if not smoke:
            result["contrasts"] = contrasts(cells, check_groups(panel.groups, panel.donors), tag)
        return result


def analyze(root, panel, registration_sha256):
    reg = read(root/"registration.json")
    expected = registration(panel, reg["smoke"], reg["pairs_per_batch"], reg["versions"],
                            reg["smoke_sha256"], reg["smoke_overlap"])
    _check(registration_sha256 == _fp(reg) == _fp(expected), "Registration changed")
    seal, fits = summarize_archive(root, panel, reg, reduce=True)
    _check(_fp(read(root/"complete.json")) == _fp(seal), "Unsealed result or changed archive")
    complete = all(v["same_category"]["eligible_recipients"] > 0
                   and v["same_category"]["original_same_category_pairs"] > 0 for v in fits.values())
    _check(reg["smoke"] or complete, "Incomplete full category control")
    return dict(schema=SCHEMA, registration_sha256=_fp(reg), seal_sha256=_fp(seal),
                status="smoke" if reg["smoke"] else "diagnostic",
                smoke_overlap_verified=not reg["smoke"],
                fingerprints=panel.pins, category_control_complete=complete,
                decoder="unpadded_scalar_no_cache", fits=fits, draws=0 if reg["smoke"] else DRAWS,
                bootstrap_seed=SEED, adjusted_level=.9875, historical_D_two_seed_gate_passed=False,
                family="B42/B43 image_own and D42/D43 interaction accuracy, two-sided Bonferroni",
                sign="Interaction is recipient_site minus donor_site. Image_own is matched minus wrong_image.",
                units="Photo means. Accuracy and invalid contrasts in pp, IoU in [0,1] before differencing.",
                support="Active if absolute effect exceeds 1e-12. Constant or single-active effects have no CI.",
                scope="Historical UNC development only. No training decision or separate patch-content claim.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source_args(p)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--registration-sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    os.umask(0o077)
    _check(not any(args.output.resolve().is_relative_to(path.resolve()) for path in
                   (args.root, args.scores, args.replay, args.donor_replay, args.data_dir)),
           "Keep aggregate outside source trees")
    result = analyze(args.root, inputs(args), args.registration_sha256)
    payload = json.dumps(result, allow_nan=False, indent=2, sort_keys=True)
    with args.output.open("x") as f:
        f.write(payload+"\n")
    print("Verified", result["status"], result["seal_sha256"])


if __name__ == "__main__":
    main()
