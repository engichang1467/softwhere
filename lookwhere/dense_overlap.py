"""Image-only leakage candidates and grouped pilot splits. No independence claim.

Run with python -m lookwhere.dense_overlap. Keep the manifest private. Its
links form a spanning forest explaining group membership, not an enumeration
of all similar pairs. These heuristics can miss crops or different viewpoints.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from io import BytesIO
from itertools import accumulate
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.cluster.hierarchy import DisjointSet
from scipy.fft import dctn

from .dense_audit import digest, write_json
from .dense_data import discover_pairs

# Fixed exploratory thresholds. The RGB guard rejects similar layouts with
# very different colors, including otherwise indistinguishable flat images.
_HAMMING = 6
_RGB_MAE = 16
_METHOD = dict(version=1, phash="RGB32 Lanczos, L, orthonormal DCT-II 8x8 > median",
               hamming_max=_HAMMING, rgb="RGB32 to 4x4 BOX", rgb_mae_max=_RGB_MAE)


def _fingerprint(image):
    thumb = image.convert("RGB").resize((32, 32), Image.Resampling.LANCZOS)
    low = dctn(np.asarray(thumb.convert("L"), dtype=np.float64), norm="ortho", workers=1)[:8, :8]
    # Suppress floating-point noise in ties, especially for low-texture images.
    low = np.round(low, 6)
    phash = np.packbits(low > np.median(low)).tobytes().hex()
    colors = thumb.resize((4, 4), Image.Resampling.BOX).tobytes().hex()
    return phash, colors


def _images(records, audited):
    """Bind each descriptor to the audited bytes without opening any mask."""
    pairs = sorted(records, key=lambda pair: pair.id)
    rows = sorted(audited, key=lambda row: row["id"])
    if not pairs or len(rows) != len(pairs) or len({p.id for p in pairs}) != len(pairs):
        raise ValueError("Missing or duplicate image IDs in split")
    for pair, source in zip(pairs, rows, strict=True):
        if pair.id != source["id"]:
            raise ValueError("Image IDs differ from the source audit")
        data = pair.image.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha != source["image_sha256"]:
            raise ValueError("Image SHA-256 differs from the source audit")
        with Image.open(BytesIO(data)) as image:
            if image.size != (source["width"], source["height"]):
                raise ValueError("Image dimensions differ from the source audit")
            phash, colors = _fingerprint(image)
        row = dict(id=pair.id, image_sha256=sha, phash=phash, rgb4=colors)
        if "exclusion" in source:
            row["audit_exclusion"] = source["exclusion"]
        yield row


def _neighbors(samples):
    """Stream exact and radius matches with linear storage, including witness links.

    With <=6 flips, at least one of four 16-bit bands differs by at most
    one bit. Probe those bins, then verify the full hash and color distance.
    Only one representative per byte digest needs to enter the index.
    """
    groups, links = DisjointSet(), []
    exact, descriptors = {}, {}
    bands = [defaultdict(list) for _ in range(4)]
    for key, row in samples:
        groups.add(key)
        sha = row["image_sha256"]
        if sha in exact:
            other = exact[sha]
            groups.merge(key, other)
            links.append(dict(left=list(other), right=list(key), reason="sha256"))
            continue
        exact[sha] = key
        code, rgb = int(row["phash"], 16), bytes.fromhex(row["rgb4"])
        candidates = set()
        for i, buckets in enumerate(bands):
            chunk = (code >> (16 * i)) & 0xffff
            candidates.update(buckets.get(chunk, ()))
            for bit in range(16):
                candidates.update(buckets.get(chunk ^ (1 << bit), ()))
            buckets[chunk].append(key)
        descriptors[key] = code, rgb
        for other in sorted(candidates):
            other_code, other_rgb = descriptors[other]
            distance = (code ^ other_code).bit_count()
            if distance > _HAMMING:
                continue
            error = sum(abs(a - b) for a, b in zip(rgb, other_rgb, strict=True))
            if error <= _RGB_MAE * 48 and groups.merge(key, other):
                links.append(dict(left=list(other), right=list(key), reason="phash_rgb",
                                  hamming=distance, rgb_abs_sum=error))
    return groups, links


def _calibration(eligible, seed, fraction):
    """Choose the seeded whole-group prefix nearest the requested image count."""
    ranked = sorted(eligible, key=lambda group: digest([seed, group]))
    counts = list(accumulate((eligible[g] for g in ranked), initial=0))
    target = fraction * counts[-1]
    # Reserve at least one group per side when feasible. Never split a group.
    end = min(range(1, len(ranked)), key=lambda i: abs(counts[i] - target), default=0)
    return set(ranked[:end])


def build_overlap(train, val, manifest, *, seed=42, calibration_fraction=0.1, reference=None):
    """Return (private manifest, aggregate summary) from a verified source audit.

    A previous overlap manifest from another dataset can be passed as reference.
    All of its train and validation images are treated as prior exposure.
    """
    if type(seed) is not int or not 0 < calibration_fraction < 1:
        raise ValueError("Expected integer seed and calibration fraction strictly between 0 and 1")
    dataset = manifest["dataset"]
    if reference is not None and (reference["dataset"] == dataset or reference["method"] != _METHOD):
        raise ValueError("Expected another dataset with the same fingerprint method")
    local = {}
    splits = ("train", "val")

    def stream():
        if reference is not None:
            for split in splits:
                for row in sorted(reference[split], key=lambda row: row["id"]):
                    yield (reference["dataset"], split, row["id"]), row
        for split, records in zip(splits, (train, val), strict=True):
            for row in _images(records, manifest[split]):
                key = dataset, split, row["id"]
                local[key] = row
                yield key, row

    groups, links = _neighbors(stream())
    eligible = {}
    cross_groups = 0
    for component in groups.subsets():
        keys = [key for key in component if key[0] == dataset]
        if not keys:
            continue
        group = digest(sorted(component))
        seen = len(keys) != len(component)
        blocked = any("audit_exclusion" in local[k] for k in keys)
        train_sha, val_sha = ({local[k]["image_sha256"] for k in keys if k[1] == split} for split in splits)
        cross = bool(train_sha and val_sha)
        cross_groups += int(cross)
        exact = train_sha & val_sha
        if train_sha and not (seen or blocked or cross):
            eligible[group] = len(keys)
        for key in keys:
            row = local[key]
            flags = []
            if cross:
                flags.append("train_val_sha256" if row["image_sha256"] in exact else "train_val_near_group")
            if seen:
                flags.append("reference_group")
            if blocked:
                flags.append("audit_exclusion_group")
            row.update(group_id=group, flags=flags)

    calibration = _calibration(eligible, seed, calibration_fraction)
    result = dict(dataset=dataset, source_manifest_sha256=digest(manifest), method=dict(_METHOD),
                  reference_manifest_sha256=digest(reference) if reference is not None else None,
                  seed=seed, calibration_fraction=calibration_fraction, links=links, train=[], val=[],
                  scope="exploratory leakage sensitivity only, no independence claim")
    for (_, split, _), row in local.items():
        if split == "val":
            row["partition"] = "val"
        elif row["flags"]:
            row["partition"] = "excluded"
        else:
            row["partition"] = "calibration" if row["group_id"] in calibration else "fit"
        result[split].append(row)
    train_rows, val_rows = result["train"], result["val"]
    summary = dict(
        dataset=dataset, manifest_sha256=digest(result), scope=result["scope"],
        train_count=len(train_rows), val_count=len(val_rows),
        group_count=len({r["group_id"] for r in local.values()}), train_val_groups=cross_groups,
        fit_groups=len(eligible) - len(calibration), calibration_groups=len(calibration),
        fit_count=sum(r["partition"] == "fit" for r in train_rows),
        calibration_count=sum(r["partition"] == "calibration" for r in train_rows),
        excluded_train_count=sum(r["partition"] == "excluded" for r in train_rows),
        clean_val_count=sum(not r["flags"] for r in val_rows),
    )
    for split in splits:
        for name, flag in (("exact", "train_val_sha256"), ("near", "train_val_near_group"),
                           ("reference", "reference_group"), ("blocked", "audit_exclusion_group")):
            summary[f"{name}_{split}_count"] = sum(flag in r["flags"] for r in result[split])
        summary[f"flagged_{split}_count"] = summary[f"exact_{split}_count"] + summary[f"near_{split}_count"]
    return result, summary


def _load(directory):
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (summary["manifest_sha256"] != digest(manifest) or summary["dataset"] != manifest["dataset"]
            or any(summary[f"{s}_count"] != len(manifest[s]) for s in ("train", "val"))):
        raise ValueError("Manifest and audit summary disagree")
    return manifest


def load_overlap(directory, *, audit=None):
    """Read private groups, optionally checking the current source audit binding."""
    result = _load(directory)
    if result.get("method") != _METHOD:
        raise ValueError("Incompatible overlap fingerprint method")
    if audit is not None and result["source_manifest_sha256"] != digest(_load(audit)):
        raise ValueError("Overlap groups belong to a different source audit")
    return result


def run_overlap(root, dataset, audit, output, *, seed=42, calibration_fraction=0.1, reference=None):
    """Verify the audit, compute groups, and write a new private directory."""
    output = Path(output)
    if output.exists():
        raise FileExistsError("Overlap output already exists")
    source = _load(audit)
    if source["dataset"] != dataset or "method" in source:
        raise ValueError("Expected the source audit for the requested dataset")
    train, val = (discover_pairs(root, dataset, split) for split in ("train", "val"))
    manifest, summary = build_overlap(train, val, source, seed=seed, calibration_fraction=calibration_fraction,
                                      reference=load_overlap(reference) if reference is not None else None)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_json(output / "manifest.json", manifest)
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", choices=("ade", "coco"), default="ade")
    parser.add_argument("--audit", type=Path, required=True, help="Completed dense_audit directory")
    parser.add_argument("--output", type=Path, required=True, help="New private directory")
    parser.add_argument("--reference", type=Path, help="Prior dense_overlap directory from another dataset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibration-fraction", type=float, default=0.1)
    args = parser.parse_args()
    try:
        summary = run_overlap(**vars(args))
    except OSError as exc:
        parser.error(f"Local overlap I/O failed ({type(exc).__name__})")
    print(json.dumps({k: v for k, v in summary.items() if type(v) is int}, sort_keys=True))


if __name__ == "__main__":
    main()
