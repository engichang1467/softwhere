"""Independent CPU-only receipt check for the four frozen K72 decoder comparisons.

Run with --original K72 --data-dir MANIFEST_DIR --root DECODER --output NEW.json.
No model, images or tokenizer are loaded. Verify reported boxes against manifest
targets. The original details retain IoU, validity, success and length-cap status,
but no token IDs or coordinates. A mismatch there blocks an exact replication
claim even when the two directions cancel in the pair average.
"""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import re


TAGS = ("42-C", "43-C", "42-D", "43-D")
PHOTOS, PAIRS, WIDTH = 1538, 5068, 64
CONDITIONS = ("matched", "swapped")
NATIVE = CONDITIONS + ("matched_raster", "swapped_raster", "text_only")
METRICS = ("correct", "valid", "iou", "at_limit", "bad_syntax", "bad_extent", "outside_image", "margin_nats")
COLUMNS = ("scalar_matched", "scalar_swapped", "fixed_matched", "fixed_swapped")

# Original #71 full development scorer. Registration binds all specs, checkpoint
# byte hashes, preprocessing audit, panel order, source fingerprint and flags.
REGISTRATION = "2a9aef40c5bfed9cbaf4593f216366d26333a3a6155c35bf955ee42b73e0208c"
SOURCE = "a78ae6e8fa8206cc8ceb5a5e1ccef1a38a9d885b7b304d652b92ba288cd796c3"
REPORT = "4d49e00b3bd4b481f4f87031fe0fc8d2274425030b35c28fa67955bfd196c269"
# SHA256 of lower-case byte digests with LF, in TAGS order, rank 0..3,
# all batch JSONs then all .details per rank, each in numeric batch order.
ARCHIVE = "cd5cfd4ec72693207ebcb2928893797c3de1e8bea13e89de1d3a7e2ac90be82c"


class Invalid(ValueError):
    """Only include fixed, non-sensitive reasons in this exception."""


def _check(ok, reason="Invalid decoder receipt"):
    if not ok:
        raise Invalid(reason)


def _fp(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _unique(items):
    obj = dict(items)
    _check(len(items) == len(obj), "Duplicate JSON field")
    return obj


def _finite(value):
    x = float(value)
    _check(math.isfinite(x), "Nonfinite JSON number")
    return x


def _parse(raw):
    return json.loads(raw, object_pairs_hook=_unique, parse_float=_finite, parse_constant=_finite)


def _directory(path):
    _check(path.is_dir() and not any(p.is_symlink() for p in (path, *path.parents)), "Unsafe directory")


def _bytes(path, pin=None, digests=None):
    _check(path.is_file() and not path.is_symlink(), "Missing or linked input")
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    _check(pin is None or digest == pin, "File digest changed")
    if digests is not None:
        digests.append(digest)
    return raw


def _box(box, size):
    _check(type(box) is list and len(box) == 4 and all(type(x) in (float, int) for x in box)
           and 0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1], "Invalid box")


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def _iou(a, b):
    if a is None:
        return 0.
    w, h = (max(0, min(a[k+2], b[k+2]) - max(a[k], b[k])) for k in (0, 1))
    inter = w*h
    return inter / (_area(a) + _area(b) - inter)


def _panel(data_dir, reg):
    audit = _parse(_bytes(data_dir / "audit.json", reg["audit"]))["splits"]["development"]
    manifest = _bytes(data_dir / "development.jsonl", audit["sha256"])
    rows = [_parse(line) for line in manifest.splitlines()]
    _check(len(rows) == audit["images"] and audit["pairs"] == PAIRS
           and all(len({r[k] for r in rows}) == len(rows) for k in ("image_id", "sha256")),
           "Manifest support changed")
    seen = set()
    for row in rows:
        _check(row["split"] == "development" and len(row["size"]) == 2
               and all(type(x) is int and x > 0 for x in row["size"]), "Unexpected split or frame")
        refs = row["expressions"]
        for ref in refs:
            _box(ref["box"], row["size"])
            _check(ref["sent_id"] not in seen, "Repeated recipient")
            seen.add(ref["sent_id"])
        pairs, used = [], set()
        for i, j in combinations(range(len(refs)), 2):
            a, b = refs[i], refs[j]
            if (i not in used and j not in used and a["ann_id"] != b["ann_id"]
                    and a["text"].casefold() != b["text"].casefold() and _iou(a["box"], b["box"]) < .5):
                pairs.append([i, j])
                used.update((i, j))
        _check(_fp(pairs) == _fp(row["pairs"]), "Development pair selection changed")
    rows = [r for r in rows if r["pairs"]]
    _check(len(rows) == PHOTOS and sum(len(r["pairs"]) for r in rows) == PAIRS, "Wrong panel size")
    order = sorted(range(PHOTOS), key=lambda i: (rows[i]["size"][0]/rows[i]["size"][1], rows[i]["sha256"]))
    donors = {}
    for k in range(0, PHOTOS-1, 2):
        group = order[k:] if PHOTOS-k <= 3 else order[k:k+2]
        donors.update(zip(group, group[1:]+group[:1], strict=True))
    _check(reg["panel"] == _fp([[i, r["sha256"], donors[i], r["pairs"]] for i, r in enumerate(rows)]),
           "Original panel order changed")
    return rows


def _registration(original):
    reg = _parse(_bytes(original / "registration.json", SOURCE))
    _check(_fp(reg) == REGISTRATION, "Wrong original registration")
    expected = dict(study="refcoco", split="development", budget=72, update=128, limit=None,
                    images=PHOTOS, pairs=PAIRS)
    _check(all(reg[k] == v for k, v in dict(expected, mode="score", batch_size=WIDTH,
                                            world_size=4, prompt_width=128, record_geometry=True,
                                            decoder="batched").items()), "Wrong score protocol")
    report = _parse(_bytes(original / "report.json", REPORT))
    _check(all(report[k] == v for k, v in expected.items()) and report["status"] == "diagnostic"
           and report["registration_sha256"] == REGISTRATION and report["recipients"] == 2*PAIRS
           and report["checkpoints"] == reg["checkpoints"] and report["invariant_copies"] == 0
           and report["outcomes"] == report["decodes"] == 2*PAIRS*len(NATIVE)*len(reg["tags"]),
           "Original report mismatch")
    return reg, report["means"]


def _original(path, binding, tasks, rows, scores, details):
    batch = _parse(_bytes(path, digests=scores))
    side = _parse(_bytes(path.with_suffix(".details"), digests=details))
    values, pairs = batch["values"], side["payload"]
    _check(batch["reuse"] is False and batch["sha256"] == _fp([binding, values, False])
           and side["binding"] == binding and side["sha256"] == _fp([binding, pairs])
           and len(tasks) == len(pairs) == len(values), "Original batch integrity")
    for (i, j), pair, means in zip(tasks, pairs, values, strict=True):
        _check(len(pair) == 2 and len(means) == len(NATIVE), "Original pair shape")
        for rec, ref in zip(pair, rows[i]["pairs"][j], strict=True):
            _check(rec["area_px"] == _area(rows[i]["expressions"][ref]["box"])
                   and len(rec["sites"]) == len(set(rec["sites"])) == 72
                   and set(rec["metrics"]) == set(NATIVE), "Original recipient support")
        for condition, avg in zip(NATIVE, means, strict=True):
            a, b = (r["metrics"][condition] for r in pair)
            _check(set(a) == set(b) == set(METRICS) and avg == [(a[k]+b[k])/2 for k in METRICS],
                   "Original pair mean mismatch")
    return pairs


def _work(rows):
    work = []
    for rank in range(4):
        tasks = [(i, j) for i in range(rank, len(rows), 4) for j in range(len(rows[i]["pairs"]))]
        work.append([tasks[k:k+WIDTH] for k in range(0, len(tasks), WIDTH)])
    return work


def _job(root, reg, work, pin):
    job = _parse(_bytes(root / "registration.json"))
    expected = dict(schema="k72-decoders-v1", source_registration=SOURCE,
                    source_report=REPORT, smoke=False, conditions=list(CONDITIONS),
                    checkpoints={t: reg["checkpoints"][t] for t in TAGS}, tasks=_fp(work),
                    batch_counts=list(map(len, work)), pairs=PAIRS, budget=72, prompt_width=128,
                    pairs_per_batch=WIDTH)
    _check(set(job) == set(expected) | {"versions", "code", "source"}
           and _fp({k: job[k] for k in expected}) == _fp(expected), "Wrong replay registration")
    _check(set(job["versions"]) == {"transformers", "torch", "torch-tpu", "libtpu"}
           and all(isinstance(v, str) and v for v in job["versions"].values())
           and re.fullmatch("[0-9a-f]{64}", job["source"]), "Missing source or versions")
    if pin is None:
        _check(job["code"] == sha256(_bytes(Path(__file__).with_name("run_refcoco_decoder.py"))).hexdigest(),
               "Use the measured runner checkout or supply the sealed replay registration hash")
    else:
        _check(_fp(job) == pin, "Replay registration hash mismatch")
    return job


def _prediction(p, target, size, stops, ordinary):
    _check(set(p) == {"tokens", "box", "iou", "correct", "invalid", "eos", "at_limit"}, "Prediction schema")
    tokens, box, eos = p["tokens"], p["box"], p["eos"]
    _check(type(tokens) is list and 1 <= len(tokens) <= 24
           and all(type(t) is int and t >= 0 for t in tokens)
           and p["at_limit"] is (len(tokens) == 24), "Invalid generation length or tokens")
    if eos is None:
        _check(len(tokens) == 24, "Early termination without EOS")
        ordinary.update(tokens)
    else:
        _check(type(eos) is list and all(type(t) is int for t in eos)
               and eos == [len(tokens), tokens[-1]], "Bad EOS marker")
        ordinary.update(tokens[:-1])
        stops.add(tokens[-1])
    _check(stops.isdisjoint(ordinary), "Inconsistent EOS across generations")
    if box is not None:
        _box(box, size)
    overlap = _iou(box, target)
    _check(type(p["iou"]) in (float, int) and 0 <= overlap <= 1 and p["iou"] == overlap
           and p["correct"] is (overlap >= .5) and p["invalid"] is (box is None),
           "Incorrect box outcome")


def _paired(row, old, target, size, totals, historical, comparisons, stops, ordinary):
    for condition in CONDITIONS:
        pred = row[condition]
        _check(set(pred) == {"scalar", "fixed"}, "Missing decoder")
        a, b = pred["scalar"], pred["fixed"]
        for decoder, p in pred.items():
            _prediction(p, target, size, stops, ordinary)
            totals[f"{decoder}_{condition}"] += p["correct"]
        _check(a["tokens"] != b["tokens"] or a["box"] == b["box"], "Same tokens with different boxes")
        historical[condition] += old[condition]["correct"]
        delta = {k: a[k] != b[k] for k in ("tokens", "box", "correct", "invalid", "iou", "eos", "at_limit")}
        drift = {k: old[condition][k] != value for k, value in (
            ("correct", b["correct"]), ("valid", not b["invalid"]), ("iou", b["iou"]), ("at_limit", b["at_limit"]))}
        comparisons[condition].update(
            recipients=1, gained=int(b["correct"] and not a["correct"]), lost=int(a["correct"] and not b["correct"]),
            **{k+"_changed": int(v) for k, v in delta.items()},
            **{"original_"+k+"_changed": int(v) for k, v in drift.items()},
            original_any_changed=int(any(drift.values())))


def _effects(rows, counts, historical, original, comparisons):
    """One vote per photo after averaging every pair's two directions."""
    den = [2*len(row["pairs"]) for row in rows]

    def rate(items, key):
        return 100 * sum(Fraction(c[key], n) for c, n in zip(items, den, strict=True)) / PHOTOS

    for k in CONDITIONS:
        baseline = float(rate(historical, k)/100)
        _check(math.isclose(baseline, original[k]["correct"], rel_tol=0, abs_tol=1e-13),
               "Original photo-weighted mean mismatch")
        c = comparisons[k]
        _check(c["recipients"] == 2*PAIRS and c["correct_changed"] == c["gained"] + c["lost"]
               and c["gained"] - c["lost"] == sum(r["fixed_"+k] - r["scalar_"+k] for r in counts),
               "Inconsistent recipient counts")
    rates = {k: rate(counts, k) for k in COLUMNS}
    sm, ss, fm, fs = rates.values()
    effects = dict(scalar_ms=sm-ss, fixed_ms=fm-fs, interaction=(fm-fs)-(sm-ss),
                   matched_drift=fm-sm, swapped_drift=fs-ss)
    for k in CONDITIONS:
        effects[k+"_abs_photo_drift"] = 100 * sum(
            Fraction(abs(r["fixed_"+k] - r["scalar_"+k]), n) for r, n in zip(counts, den, strict=True)
        ) / PHOTOS
    return dict(accuracy_pct={k: float(v) for k, v in rates.items()},
                effects_pp={k: float(v) for k, v in effects.items()}, recipient_counts=comparisons)


def _cell(root, original, reg, job, tag, rows, work, means, archive, stops, ordinary):
    counts, historical = [Counter() for _ in rows], [Counter() for _ in rows]
    comparisons = {k: Counter() for k in CONDITIONS}
    digests = []
    for base in (root/tag, original/tag):
        _directory(base)
        _check({p.name for p in base.glob("rank-*")} == {f"rank-{r}" for r in range(4)}, "Rank coverage")
    for rank, batches in enumerate(work):
        new, old = (base/tag/f"rank-{rank}" for base in (root, original))
        names = [f"batch-{j:06d}.json" for j in range(len(batches))]
        for folder in (new, old):
            _directory(folder)
            _check(sorted(p.name for p in folder.glob("*.json")) == names, "Batch coverage")
        _check({p.with_suffix(".json").name for p in old.glob("*.details")} == set(names),
               "Original detail coverage")
        scores, details = [], []
        for number, (name, tasks) in enumerate(zip(names, batches, strict=True)):
            old_key = _fp([reg, tag, rank, number, tasks])
            pairs = _original(old/name, old_key, tasks, rows, scores, details)
            key = _fp([job, tag, rank, number, tasks])
            batch = _parse(_bytes(new/name, digests=digests))
            _check(set(batch) == {"binding", "rows", "sha256"} and batch["binding"] == key
                   and batch["sha256"] == _fp([key, batch["rows"]]), "Replay batch integrity")
            _check(type(batch["rows"]) is list and len(batch["rows"]) == 2*len(tasks), "Padded or missing rows")
            for n, row in enumerate(batch["rows"]):
                i, j = tasks[n//2]
                side = n % 2
                ids = (row["photo"], row["pair"], row["side"])
                _check(set(row) == {"photo", "pair", "side", *CONDITIONS}
                       and all(type(x) is int for x in ids) and ids == (i, j, side), "Recipient order")
                photo = rows[i]
                target = photo["expressions"][photo["pairs"][j][side]]["box"]
                _paired(row, pairs[n//2][side]["metrics"], target, photo["size"], counts[i], historical[i],
                        comparisons, stops, ordinary)
        archive.extend(scores + details)
    return (_effects(rows, counts, historical, means, comparisons),
            dict(recipients=2*PAIRS, sha256=_fp(digests)))


def verify(root, original, data_dir, *, registration_sha256=None):
    """Return only aggregate fields. The parent shadow digest is opaque without the private pilot."""
    root, original, data_dir = map(Path, (root, original, data_dir))
    for folder in (root, original, data_dir):
        _directory(folder)
    reg, means = _registration(original)
    rows = _panel(data_dir, reg)
    work = _work(rows)
    job = _job(root, reg, work, registration_sha256)
    _check({p.name for p in root.iterdir() if re.fullmatch(r"\d+-[A-Z]+", p.name)} == set(TAGS), "Fit coverage")
    cells, seals, archive = {}, {}, []
    stops, ordinary = set(), set()
    for tag in TAGS:
        cells[tag], seals[tag] = _cell(root, original, reg, job, tag, rows, work, means[tag], archive, stops, ordinary)
    _check(sha256("".join(d+"\n" for d in archive).encode()).hexdigest() == ARCHIVE, "Original archive changed")
    seal = dict(registration=_fp(job), cells=seals, smoke=False, paired_judgments=4*PAIRS*len(TAGS))
    _check(_fp(_parse(_bytes(root/"complete.json"))) == _fp(seal), "Completion seal mismatch")
    drift = sum(item["original_any_changed"] for c in cells.values() for item in c["recipient_counts"].values())
    return dict(original_registration_sha256=REGISTRATION, original_archive_sha256=ARCHIVE,
                registration_sha256=_fp(job), seal_sha256=_fp(seal), photos=PHOTOS, pairs=PAIRS,
                batches_per_fit=sum(map(len, work)), recipients_per_fit=2*PAIRS,
                paired_judgments=seal["paired_judgments"], predictions=2*seal["paired_judgments"],
                fixed_mismatches=drift, fixed_metrics_reproduced=drift == 0, cells=cells)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("root", "original", "data-dir", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--registration-sha256", help="Expected canonical #72 job fingerprint, e.g. for a later checkout")
    args = parser.parse_args(argv)
    try:
        result = verify(args.root, args.original, args.data_dir, registration_sha256=args.registration_sha256)
        _directory(args.output.parent)
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(result, out, sort_keys=True, indent=2, allow_nan=False)
            out.write("\n")
    except (ValueError, TypeError, KeyError, IndexError, OSError, ArithmeticError) as exc:
        reason = str(exc) if isinstance(exc, Invalid) else "invalid or inaccessible input/output"
        parser.exit(2, f"Verification failed ({reason}).\n")
    if not result["fixed_metrics_reproduced"]:
        parser.exit(1, "Fixed outcomes differ from the original. Review aggregate counts.\n")


if __name__ == "__main__":
    main()
