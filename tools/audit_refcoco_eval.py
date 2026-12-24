"""Offline audit of the ten paired development shards from PR #68.

Run with --data-dir (audit.json and development.jsonl only), --input-dir
(the ten seed-arm directories), --update 128 or 2000 and --merged (report
to check). Update 128 uses the public checkpoint pins. For 2000, supply an
independent --pins JSON with keys update, audit and checkpoints (ten SHA256s
keyed by seed-arm). Never derive pins from the merger under test. Optional
--pilot verifies checkpoint and selector bytes plus both training protocols.

Exit 0 verifies the recorded scores and statistics, 2 means private evidence
is unavailable, 1 rejects inconsistent evidence. No model, image, network or
accelerator access. Stored rows omit decoded boxes and site IDs, so this
cannot authenticate predictions or recover missing raw evidence.
"""

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from textaware.paired_stats import plan_size

SEEDS = (42, 43)
KEYS = tuple(f"{seed}-{arm}" for seed in SEEDS for arm in "ABCDX")
CONDITIONS = ("matched", "swapped", "matched_raster", "swapped_raster", "text_only")
# docs/textaware-refcoco-pilot.md at 129622197be88a2508ed7be2cde5906f4a9ce914
AUDIT = "363db62b2077d500db8fd3f08950192fd0b721093b03ddeff7c42e40fdd5b08d"
PANEL = (1538, 5068)
CHECKPOINTS_128 = {
    "42-A": "fac7f51c0c0130fd038f487d14a1115063cf67f9c6cc4dbde5b83c660e96510f",
    "43-A": "18c96338b18f8267d9b198efe5d8e33ca873fd6fc50d0cb2d0bcbd7c0c0db7b7",
    "42-B": "3b0f0d329a89c3199ccc738e8cbc1aeb680a72d20e87d5067b8fb23c512b8836",
    "43-B": "2e5c3a2986bc9c6b2463aff797e8720de54f5c7c8b4834e203af957759d46dbe",
    "42-C": "94ddaf5daa20fe45aa0b82f0144ddc89e33a023f9ede1e83c6a0d73d36858975",
    "43-C": "b8fec666dbdf6a4a3d84f289dbb48d65cb4766eb9ba17967411cacf8483c1a75",
    "42-D": "e865414843bb9fb11638a62c2ba3c0bf5ae9c056fa760871c061cd68ddd896f5",
    "43-D": "1196d67e7bf362f8f0006f18d32d09edfcf66500f1464757bb4161c8cc32e3b2",
    "42-X": "9ecfc0da5567f3b5abfac037b101dd06ea6422845e54dd6a2ffd0041dc47b3e5",
    "43-X": "1c639aea0a90995ac8ba12bca19776c017db90ec0e969fa5a3775e3bfa84904c",
}
# Each row is delta, nominal bounds, adjusted bounds (pp), and the planning estimate.
PUBLISHED_128 = {
    "42/C-A": (-3.64, -4.67, -2.63, -4.97, -2.36, 613),
    "42/C-swap": (-.61, -1.22, .01, -1.37, .20, 327),
    "43/C-A": (-1.35, -2.12, -.59, -2.33, -.38, 365),
    "43/C-swap": (.13, -.34, .60, -.46, .73, 200),
    "42/D-B": (5.48, 4.63, 6.35, 4.41, 6.57, 486),
    "42/D-swap": (-.18, -.59, .23, -.71, .34, 182),
    "43/D-B": (3.70, 3.04, 4.39, 2.86, 4.59, 367),
    "43/D-swap": (-.20, -.65, .26, -.78, .38, 219),
}
STUDIES = {42: "b37bce59da734392995ea40e002b9ccc", 43: "42cd332e8786420592490b05f4da7454"}
SELECTORS = {
    42: "412bbd0faf27674773126cf094141febe37dbc9c43cdc301c27e8b7d4adf0d97",
    43: "945ac75a7d7c50742565d826738438c690b92426283a425ce60df8eef355ef58",
}


class RowsUnavailable(FileNotFoundError):
    """None of the ten required private row files was supplied."""


class Invalid(ValueError):
    """Only fixed, non-sensitive diagnostics may reach the command line."""


def _require(ok, message):
    if not ok:
        raise Invalid(message)


def _object(pairs):
    obj = dict(pairs)
    _require(len(obj) == len(pairs), "duplicate JSON field")
    return obj


def _finite(token):
    value = float(token)
    _require(math.isfinite(value), "nonfinite JSON number")
    return value


def _parse(raw):
    return json.loads(raw, object_pairs_hook=_object, parse_float=_finite, parse_constant=_finite)


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _same(actual, expected, message):
    """Exact schema, types and categorical values. Allow only summation roundoff."""
    _require(type(actual) is type(expected), message)
    if isinstance(expected, dict):
        _require(actual.keys() == expected.keys(), message)
        for key, value in expected.items():
            _same(actual[key], value, message)
    elif isinstance(expected, list):
        _require(len(actual) == len(expected), message)
        for x, y in zip(actual, expected):
            _same(x, y, message)
    elif isinstance(expected, float):
        _require(abs(actual - expected) <= 1e-10, message)
    else:
        _require(actual == expected, message)


def _panel(root):
    raw = (root / "audit.json").read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == AUDIT, "wrong RefCOCO audit")
    expected = _parse(raw)["splits"]["development"]
    raw = (root / "development.jsonl").read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == expected["sha256"], "manifest digest changed")
    images, sentences, panel = set(), set(), []
    for line in raw.splitlines():
        row = _parse(line)
        iid = row["image_id"]
        _require(row["split"] == "development" and type(iid) is int and iid not in images,
                 "invalid development image")
        images.add(iid)
        refs = row["expressions"]
        for ref in refs:
            sid = ref["sent_id"]
            _require(type(sid) is int and sid not in sentences, "invalid development recipient")
            sentences.add(sid)
        used = set()
        for pair in row["pairs"]:
            _require(len(pair) == 2 and all(type(i) is int for i in pair)
                     and 0 <= pair[0] < pair[1] < len(refs) and used.isdisjoint(pair),
                     "invalid development pair")
            used.update(pair)
        if used:
            panel.append(row)
    pairs = sum(len(row["pairs"]) for row in panel)
    _require((len(panel), pairs) == PANEL and pairs == expected["pairs"]
             and len(images) == expected["images"] and len(sentences) == expected["expressions"]
             and len(images) - len(panel) == expected["unpaired_images"], "wrong development counts")
    return panel


def _pins(update, pins):
    _require(type(update) is int and update in (128, 2000), "unsupported update")
    if pins is None:
        if update != 128:
            raise FileNotFoundError("independent checkpoint pins required")
        return CHECKPOINTS_128
    data = _parse(pins.read_bytes())
    hashes = data["checkpoints"]
    _require(set(data) == {"update", "audit", "checkpoints"} and data["audit"] == AUDIT
             and type(data["update"]) is int and data["update"] == update
             and type(hashes) is dict and set(hashes) == set(KEYS)
             and all(isinstance(x, str) and re.fullmatch("[a-f0-9]{64}", x) for x in hashes.values())
             and len(set(hashes.values())) == len(KEYS), "invalid checkpoint pins")
    if update == 128:
        _require(hashes == CHECKPOINTS_128, "pins conflict with published checkpoints")
    else:
        _require(set(hashes.values()).isdisjoint(CHECKPOINTS_128.values()), "stale checkpoint")
    return hashes


def _pilot(root, update, pins):
    common = None
    for seed in SEEDS:
        folder = root / f"seed-{seed}"
        record = _parse((folder / "protocol.json").read_bytes())
        _require(record.pop("seed") == seed and record.pop("study_id") == STUDIES[seed], "wrong training seed")
        expected = dict(manifest=AUDIT, dataset="refcoco", engineering=False, sites=72, maps=4,
                        grad_acc_steps=32, batch_size=8, world_size=2, effective_batch=256,
                        max_steps=2000, distill_steps=600, distance=2, max_seq_len=128,
                        llm_revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
                        teacher="14c6bc607aca099e54ae717c4707f76b89b5552259e2bb586c87c53f0442aea1")
        _same({k: record[k] for k in expected}, expected, "wrong training protocol")
        if common is not None:
            _same(record, common, "incompatible training protocols")
        common = record
        _require(_sha(folder / "selector.pt") == SELECTORS[seed], "wrong shared selector")
        for arm in "ABCDX":
            path = folder / f"seed-{seed}-{arm}" / f"checkpoint_{update * 32}.pt"
            _require(_sha(path) == pins[f"{seed}-{arm}"], "wrong checkpoint bytes")


_FLAGS = {"valid", "correct", "at_limit", "bad_syntax", "bad_extent", "outside_image"}
_GEOMETRY = {"hit", "target_fraction", "donor_fraction", "padding_fraction", "jaccard"}
_ID = {"image_id", "indices", "sent_id", "condition"}


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _validate(row, image, pair, ref, name):
    flags = _FLAGS | ({"center_correct"} if name == "matched" else set())
    fields = _ID | flags | {"iou", "margin_nats"}
    if name != "text_only":
        fields |= _GEOMETRY
    _require(type(row) is dict and row.keys() == fields, "wrong row fields")
    _require(type(row["image_id"]) is int and row["image_id"] == image["image_id"]
             and type(row["sent_id"]) is int and row["sent_id"] == ref["sent_id"]
             and row["indices"] == pair and all(type(i) is int for i in row["indices"])
             and row["condition"] == name, "recipient, pair or condition mismatch")
    _require(all(type(row[k]) is bool for k in flags) and _number(row["iou"])
             and 0 <= row["iou"] <= 1 and row["correct"] == (row["iou"] >= 0.5)
             and (row["valid"] or row["iou"] == 0)
             and sum(row[k] for k in ("valid", "bad_syntax", "bad_extent", "outside_image")) == 1
             and _number(row["margin_nats"]), "invalid decoded score")
    if name == "text_only":
        return
    for k in ("target_fraction", "donor_fraction", "padding_fraction"):
        x = row[k]
        _require(_number(x) and 0 <= x <= 1 and abs(72*x - round(72*x)) < 1e-10,
                 "invalid patch fraction")
    j = row["jaccard"]
    _require(_number(j) and 0 <= j <= 1 and abs(144*j/(1+j) - round(144*j/(1+j))) < 1e-10
             and type(row["hit"]) is bool and row["hit"] == (row["target_fraction"] > 0),
             "invalid K72 geometry")
    if name == "matched":
        w, h = image["size"]
        l, t, r, b = ref["box"]
        overlap = max(0, min(r, 3*w/4) - max(l, w/4)) * max(0, min(b, 3*h/4) - max(t, h/4))
        ratio = overlap / (w*h/4 + (r-l)*(b-t) - overlap)
        _require(row["center_correct"] == (ratio >= 0.5), "wrong center control")


def _geometry(rows, image_only):
    for own, other in (rows, rows[::-1]):
        for name in ("matched", "swapped"):
            x, y = own[name], other["swapped" if name == "matched" else "matched"]
            _require(all(x[k] == own[name + "_raster"][k] for k in _GEOMETRY)
                     and x["target_fraction"] == y["donor_fraction"]
                     and x["donor_fraction"] == y["target_fraction"]
                     and x["padding_fraction"] == y["padding_fraction"]
                     and x["jaccard"] == y["jaccard"] == rows[0]["matched"]["jaccard"],
                     "raster or donor geometry drift")
        if image_only:
            for suffix in ("", "_raster"):
                a, b = own["matched" + suffix], own["swapped" + suffix]
                _require(a["jaccard"] == 1 and all(a[k] == b[k] for k in _GEOMETRY | {"correct", "iou"}),
                         "image-only negative control failed")


def _shard(path, panel, image_only):
    totals, sizes = defaultdict(list), defaultdict(list)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for image in panel:
            per_image = defaultdict(list)
            for pair in image["pairs"]:
                records = []
                for idx in pair:
                    ref = image["expressions"][idx]
                    recipient = {}
                    for name in CONDITIONS:
                        line = stream.readline()
                        _require(line, "truncated recipient rows")
                        digest.update(line)
                        row = _parse(line)
                        _validate(row, image, pair, ref, name)
                        recipient[name] = row
                        for field, value in row.items():
                            if field not in _ID:
                                per_image[f"{name}/{field}"].append(value)
                    left, top, right, bottom = ref["box"]
                    area = (right-left) * (bottom-top)
                    size = "small" if area < 1024 else "medium" if area < 9216 else "large"
                    sizes[size].append(recipient["matched"]["correct"])
                    records.append(recipient)
                _geometry(records, image_only)
            for field, values in per_image.items():
                totals[field].append(math.fsum(values) / len(values))
        _require(not stream.read(1), "extra recipient rows")
    means = {k: math.fsum(v)/len(v) for k, v in totals.items()}
    by_size = {k: dict(expressions=len(v), accuracy=sum(v)/len(v)) for k, v in sizes.items()}
    scores = {name: np.asarray(totals[f"{name}/correct"]) for name in CONDITIONS}
    return means, by_size, scores, digest.hexdigest()


def _statistics(scores):
    """Rebuild both four-test families with the same direct image resamples.

    Sample image means by index, independently of the merger's count matrix.
    Preserve the evaluator's separate, descriptive per-test planning estimates.
    """
    effects, controls = {}, {}
    for seed in SEEDS:
        for base, aware in (("A", "C"), ("B", "D")):
            own = scores[f"{seed}-{aware}"]
            effects[f"{seed}/{aware}-{base}"] = own["matched"] - scores[f"{seed}-{base}"]["matched"]
            effects[f"{seed}/{aware}-swap"] = own["matched"] - own["swapped"]
        donor, c = scores[f"{seed}-X"], scores[f"{seed}-C"]
        x = donor["matched"] - donor["swapped"]
        controls[str(seed)] = dict(
            donor_swap_pp=100 * float(x.mean()),
            C_minus_X_swap_pp=100 * float((effects[f"{seed}/C-swap"] - x).mean()),
            C_raster_swap_pp=100 * float((c["matched_raster"] - c["swapped_raster"]).mean()),
        )
    data = np.column_stack(list(effects.values()))
    rng = np.random.Generator(np.random.PCG64(42))
    draws = np.empty((20_000, data.shape[1]))
    for offset in range(0, len(draws), 100):
        index = rng.integers(len(data), size=(100, len(data)))
        draws[offset:offset+100] = data[index].mean(axis=1)
    bounds = np.quantile(draws, [.025, .975, .00625, .99375], axis=0).T * 100
    mlp, gated = {}, {}
    for (key, values), ci in zip(effects.items(), bounds, strict=True):
        family = mlp if "/C-" in key else gated
        family[key] = dict(delta_pp=100 * float(values.mean()), ci95_pp=ci[:2].tolist(),
                           adjusted_pp=ci[2:].tolist(), planned_images_5pp=plan_size(abs(values), .05, family=4))
    passed = all(x["adjusted_pp"][0] > 0 for x in mlp.values())
    return dict(contrasts=mlp, gated_contrasts=gated, controls=controls,
                bootstrap=dict(draws=20000, seed=42, family=4, unit="image", adjustment="per connector"),
                status="review controls before validation" if passed else "hold")


def audit(input_dir: Path, data_dir: Path, update: int, *, merged: Path,
          pins: Path | None = None, pilot: Path | None = None, row_pins: Path | None = None) -> dict:
    """Check one complete five-arm paired development report, with no writes.

    Optional row_pins is an independently archived JSON map of seed-arm to
    JSONL SHA256. Without it, swapped or fabricated internally consistent
    score files cannot be ruled out by the evaluator's self-reported metadata.
    """
    paths = {key: input_dir / key / f"{key}.jsonl" for key in KEYS}
    available = sum(path.is_file() for path in paths.values())
    if not available:
        raise RowsUnavailable("raw rows unavailable")
    _require(available == len(KEYS), "partial five-arm row archive")
    checkpoints = _pins(update, pins)
    panel = _panel(data_dir)
    if pilot is not None:
        _pilot(pilot, update, checkpoints)
    header = dict(split="development", images=len(panel), audit=AUDIT, update=update, full=False)
    means, sizes, scores, hashes = {}, {}, {}, {}
    for key, path in paths.items():
        means[key], sizes[key], scores[key], hashes[key] = _shard(path, panel, key[-1] in "AB")
        expected = dict(**header, checkpoints={key: checkpoints[key]}, means={key: means[key]},
                        matched_by_size={key: sizes[key]}, status="diagnostic")
        _same(_parse((path.parent / "report.json").read_bytes()), expected, f"{key} shard report mismatch")
    _require(len(set(hashes.values())) == len(KEYS), "identical raw files in different shards")
    if row_pins is not None:
        _same(_parse(row_pins.read_bytes()), hashes, "raw score digest mismatch")
    stats = _statistics(scores)
    expected = dict(**header, checkpoints=checkpoints, means=means, matched_by_size=sizes, **stats)
    _same(_parse(merged.read_bytes()), expected, "merged report mismatch")
    if update == 128:
        # The public table is rounded. Compare it only after the unrounded receipts.
        for k, result in (stats["contrasts"] | stats["gated_contrasts"]).items():
            actual = [result["delta_pp"], *result["ci95_pp"], *result["adjusted_pp"]]
            *published, planned = PUBLISHED_128[k]
            _require(all(abs(x-y) <= .005 + 1e-10 for x, y in zip(actual, published, strict=True))
                     and result["planned_images_5pp"] == planned, "published update-128 contrast differs")
    return dict(**header, pairs=PANEL[1], recipients=2 * PANEL[1], shards=len(KEYS),
                published_contrasts_verified=update == 128,
                rows=2 * PANEL[1] * len(CONDITIONS) * len(KEYS), raw_rows="verified",
                row_sha256=hashes, independent_row_pins=row_pins is not None,
                checkpoint_bytes_verified=pilot is not None, **stats)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--update", type=int, choices=(128, 2000), required=True)
    parser.add_argument("--merged", type=Path, required=True)
    parser.add_argument("--pins", type=Path, help="Independent audit/update/checkpoints JSON for update 2000")
    parser.add_argument("--pilot", type=Path, help="Also verify original protocols, selector and checkpoint bytes")
    parser.add_argument("--row-pins", type=Path, help="Independent JSON map of ten seed-arm keys to JSONL hashes")
    args = parser.parse_args(argv)
    try:
        result = audit(**vars(args))
    except RowsUnavailable:
        print(json.dumps(dict(status="unavailable", raw_rows="unavailable",
                              reason="no private paired development row files")))
        return 2
    except FileNotFoundError:
        print(json.dumps(dict(status="unavailable", raw_rows="unverified",
                              reason="missing manifest, reports, pins or requested checkpoint files")))
        return 2
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError) as error:
        reason = str(error) if isinstance(error, Invalid) else "malformed or unreadable audit input"
        print(json.dumps(dict(status="rejected", raw_rows="unverified", reason=reason)))
        return 1
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
