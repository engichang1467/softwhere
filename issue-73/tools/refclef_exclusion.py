"""Training-only RefCLEF image exclusion for #73. No task labels or models.

Example (run from the repository root):
  python -m tools.refclef_exclusion --train "$TRAIN_JSON" \
      --ids "$ASSIGNMENT" --ids-sha256 "$ASSIGNMENT_SHA" \
      --images "$STAGED" --unc-root "$UNC" --output "$NEW"

Pin the SHA-256 of summary.json independently. To reproduce and compare all
files read-only, repeat with --verify-sha256 "$SUMMARY_SHA". Use one assignment
covering the whole candidate pool BEFORE splitting. Separate screens cannot
detect bridges between assignments. The assignment is an externally approved
training allowlist. Supply one positive decimal ID per line, a JSON list of
integers, or preferably a JSON list of {image_id, sha256} byte pins.

Opens only <id>.jpg for assigned training IDs and the exact files named by
the three pinned UNC manifests. Never enumerates an image directory. The
screen conservatively treats all UNC fit, engineering and development photos
as prior exposure. Exact copies and two families of heuristic edges form a
single undirected graph. Store a witness forest, not every similar pair.
Exclude the entire component on any prior contact. Otherwise designate one
deterministic representative for further blind review. This is not a split
release, an independence proof or permission to score. Raw records stay private.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import stat
import sys

import numpy as np
import PIL
from PIL import Image
import scipy
from scipy.cluster.hierarchy import DisjointSet

from lookwhere import dense_overlap as overlap


# SHA-256 of the training-only export and the three permitted manifests.
TRAIN = ("0e58b79cdc2a557b713e934fb8d16c9671774c55f56764ac229129ce23d73756", 87860, 17978)
UNC = {
    "fit": ("718088973d7d4c05ea8032dc2a55c334d43d953c5388488c911546193d575cce", 15262),
    "engineering": ("c0014117d7937cd0f5be013cafa3afa669ff3147bc04513ce30f7adcd9cd8a12", 32),
    "development": ("2198f1dc0500c47840e3f2b45a2f296022b848281c90013dc69bdc1d062befa5", 1699),
}
CANDIDATE = "refclef"
SHA = re.compile(r"[0-9a-f]{64}")
METHODS = ("bytes", "decoded_rgb", "phash_rgb", "dhash_gray")
DH_MAX, GRAY_MAE = 3, 3
MAX_PIXELS = 48_000_000


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _json(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _object(items):
    row = dict(items)
    _require(len(row) == len(items), "Duplicate JSON key")
    return row


def _bad_number(_):
    raise ValueError("Nonfinite JSON field")


def _parse(raw):
    return json.loads(raw, object_pairs_hook=_object, parse_constant=_bad_number)


def _digest(value):
    return isinstance(value, str) and SHA.fullmatch(value) is not None


def _id(value):
    return type(value) is int and 0 < value < 2**63


def _size(width, height):
    _require(_id(width) and _id(height) and width*height <= MAX_PIXELS, "Invalid image dimensions")
    return width, height


@contextmanager
def _folder(path, parent=None):
    # No symlinks, including the directory containing an otherwise valid leaf.
    if parent is None:
        path = Path(path)
        _require(".." not in path.parts and not any(p.is_symlink() for p in (path, *path.parents)),
                 "Unsafe directory")
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def _read(fd, name, *, pin=None, limit=64 << 20):
    _require(name not in ("", ".", "..") and "/" not in name, "Invalid file name")
    handle = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    with os.fdopen(handle, "rb") as stream:
        info = os.fstat(handle)
        _require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= limit, "Not a bounded regular file")
        raw = stream.read(info.st_size+1)
        _require(len(raw) == info.st_size and os.fstat(handle).st_ctime_ns == info.st_ctime_ns,
                 "Input changed during read")
    if pin is not None:
        _require(_digest(pin) and _sha(raw) == pin, "Byte digest mismatch")
    return raw


def _pinned(path, pin, limit):
    _require(_digest(pin), "Expected SHA-256")
    with _folder(path.parent) as fd:
        return _read(fd, path.name, pin=pin, limit=limit)


def _training(path):
    sha, nrows, nphotos = TRAIN
    rows = _parse(_pinned(path, sha, 512 << 20))
    _require(type(rows) is list and len(rows) == nrows, "Wrong training export")
    sizes = {}
    for row in rows:
        key = row["image_id"]
        _require(_id(key) and row.get("split", "train") == "train"
                 and PurePosixPath(row["image_path"]).name == f"{key}.jpg", "Invalid training identity")
        size = _size(row["width"], row["height"])
        _require(sizes.setdefault(key, size) == size, "Inconsistent training dimensions")
    _require(len(sizes) == nphotos, "Wrong training photo count")
    return sizes


def _assignment(path, pin, sizes):
    raw = _pinned(path, pin, 8 << 20)
    if raw.lstrip().startswith(b"["):
        items = _parse(raw)
    else:
        lines = raw.decode("ascii").splitlines()
        _require(all(re.fullmatch("[1-9][0-9]{0,18}", s) for s in lines), "Expected decimal IDs")
        items = list(map(int, lines))
    _require(type(items) is list and 0 < len(items) <= len(sizes), "Empty or oversized assignment")
    pinned = isinstance(items[0], dict)
    selected = {}
    for item in items:
        if pinned:
            _require(type(item) is dict and set(item) == {"image_id", "sha256"}
                     and _digest(item["sha256"]), "Expected assigned byte pins")
            key, sha = item["image_id"], item["sha256"]
        else:
            key, sha = item, None
        _require(_id(key) and key in sizes and key not in selected,
                 "Unassigned, repeated or nontraining image ID")
        selected[key] = sha
    return selected, pinned


def _prior(fd):
    """Prove membership and expected names before opening any image."""
    seen = set()
    photos = []
    for split, (sha, count) in UNC.items():
        rows = _read(fd, split+".jsonl", pin=sha, limit=512 << 20).splitlines()
        _require(len(rows) == count, "Wrong UNC manifest count")
        for line in rows:
            row = _parse(line)
            key = row["image_id"]
            _require(_id(key) and key not in seen and row["split"] == split and _digest(row["sha256"]),
                     "Unexpected UNC membership")
            name = f"COCO_train2014_{key:012d}.jpg"
            _require(row["image"] == "images/"+name and len(row["size"]) == 2, "Wrong UNC path")
            seen.add(key)
            photos.append((split, key, name, _size(*row["size"]), row["sha256"]))
    return photos


def _descriptor(raw, size):
    # Decode exactly once. Use unrotated RGB, like Frame.pixels, before letterboxing.
    with Image.open(BytesIO(raw), formats=["JPEG"]) as original:
        _require(original.size == size and getattr(original, "n_frames", 1) == 1, "Unexpected JPEG geometry")
        image = original.convert("RGB")
    h = hashlib.sha256(_json(["RGB", *size]))
    h.update(image.tobytes())
    phash, rgb = overlap._fingerprint(image)
    # Match tools.prepare_refcoco.check_thumbnail, including the bit order.
    gray = image.convert("L")
    small = gray.resize((9, 8)).tobytes()
    dhash = sum((small[i] > small[i+1]) << (i-i//9) for i in range(72) if i % 9 != 8)
    return dict(sha256=_sha(raw), size=list(size), decoded_sha256=h.hexdigest(),
                phash=phash, rgb4=rgb, dhash=f"{dhash:016x}", gray16=gray.resize((16, 16)).tobytes().hex())


def _photo(fd, source, key, name, size, sha):
    raw = _read(fd, name, pin=sha)
    return dict(source=source, image_id=key, **_descriptor(raw, size))


def _similarity(x, y):
    for name, code, thumb, radius, bound in (
        ("phash_rgb", "phash", "rgb4", overlap._HAMMING, 48 * overlap._RGB_MAE),
        ("dhash_gray", "dhash", "gray16", DH_MAX, 256 * GRAY_MAE),
    ):
        distance = (int(x[code], 16) ^ int(y[code], 16)).bit_count()
        if distance <= radius:
            error = sum(abs(a-b) for a, b in zip(bytes.fromhex(x[thumb]), bytes.fromhex(y[thumb]), strict=True))
            if error <= bound:
                return dict(reason=name, hamming=distance, abs_sum=error)
    return None


def _candidates(row, buckets, index):
    """Hamming <=6 implies one 16-bit band differs by <=1. At <=3 one is exact."""
    found = set()
    for kind in ("phash", "dhash"):
        bits = int(row[kind], 16)
        for i in range(4):
            code = (bits >> (16*i)) & 65535
            band = buckets[kind, i]
            found.update(band.get(code, ()))
            if kind == "phash":
                for bit in range(16):
                    found.update(band.get(code ^ (1 << bit), ()))
            band[code].append(index)
    return sorted(found)


def _graph(photos):
    """One deterministic representative per decoded raster in the similarity index."""
    vertices = DisjointSet(range(len(photos)))
    by_file, by_pixels, links = {}, {}, []
    prior_bytes, prior_pixels, direct = set(), set(), {}
    buckets = {(kind, i): defaultdict(list) for kind in ("phash", "dhash") for i in range(4)}

    def join(left, right, reason):
        if vertices.merge(left, right):
            links.append(dict(left=left, right=right, **reason))

    # The sorted input puts every prior photo before every candidate.
    for j, photo in enumerate(photos):
        sha, pixels = photo["sha256"], photo["decoded_sha256"]
        if photo["source"] != CANDIDATE:
            prior_bytes.add(sha)
            prior_pixels.add(pixels)
        if sha in by_file:
            i = by_file[sha]
            _require(photos[i]["decoded_sha256"] == pixels, "Same bytes decoded inconsistently")
            join(i, j, dict(reason="bytes"))
            continue
        by_file[sha] = j
        if pixels in by_pixels:
            join(by_pixels[pixels], j, dict(reason="decoded_rgb"))
            continue
        by_pixels[pixels] = j
        for i in _candidates(photo, buckets, j):
            edge = _similarity(photos[i], photo)
            if edge is None:
                continue
            join(i, j, edge)
            if photos[i]["source"] != CANDIDATE and photo["source"] == CANDIDATE:
                reason = edge["reason"]
                if pixels not in direct or METHODS.index(reason) < METHODS.index(direct[pixels]):
                    direct[pixels] = reason

    def reason(row):
        if row["sha256"] in prior_bytes:
            return "bytes"
        if row["decoded_sha256"] in prior_pixels:
            return "decoded_rgb"
        return direct.get(row["decoded_sha256"])

    return vertices, links, reason


def group_photos(rows):
    """Return a private witness graph and an aggregate-only census."""
    photos = sorted(rows, key=lambda r: (r["source"] == CANDIDATE, r["source"], r["image_id"]))
    keys = {(r["source"], r["image_id"]) for r in photos}
    _require(len(keys) == len(photos) and all(s in (*UNC, CANDIDATE) and _id(i) for s, i in keys),
             "Repeated or invalid vertex")
    vertices, links, reason = _graph(photos)
    decisions = []
    exposed_groups = clean_groups = mixed_groups = 0
    for component in vertices.subsets():
        indices = sorted(component)
        candidates = [i for i in indices if photos[i]["source"] == CANDIDATE]
        if not candidates:
            continue
        exposed = len(candidates) < len(indices)
        exposed_groups += int(exposed)
        clean_groups += int(not exposed)
        mixed_groups += int(len(candidates) > 1)
        gid = _sha(_json([[photos[i]["source"], photos[i]["image_id"], photos[i]["sha256"]]
                          for i in indices]))
        for i in candidates:
            item = photos[i]
            why = reason(item)
            _require(exposed or why is None, "Inconsistent component")
            decision = "prior_exposure" if exposed else "representative" if i == candidates[0] else "alias"
            decisions.append(dict(image_id=item["image_id"], sha256=item["sha256"], group_id=gid,
                                  decision=decision, prior_contact=why or ("transitive" if exposed else None)))
    decisions.sort(key=lambda item: item["image_id"])
    count = Counter(row["decision"] for row in decisions)
    causes = Counter(row["prior_contact"] for row in decisions)
    _require(len(decisions) == sum(p["source"] == CANDIDATE for p in photos) > 0
             and count["representative"] == clean_groups
             and len(links) == len(photos) - vertices.n_subsets, "Incomplete graph census")
    stats = dict(assigned=len(decisions), prior_photos=len(photos)-len(decisions),
                 all_components=vertices.n_subsets, candidate_groups=clean_groups+exposed_groups,
                 groups_with_multiple_candidates=mixed_groups, prior_linked_groups=exposed_groups,
                 excluded_by_prior=count["prior_exposure"], additional_aliases=count["alias"],
                 representatives_for_review=clean_groups,
                 excluded_by_reason={k: causes[k] for k in (*METHODS, "transitive")})
    return dict(photos=photos, links=links, decisions=decisions), stats


def screen(args):
    prior_root = args.unc_root.resolve()
    _require(not any(p.resolve().is_relative_to(prior_root) for p in (args.images, args.ids, args.train))
             and not prior_root.is_relative_to(args.images.resolve()), "Overlapping source roots")
    sizes = _training(args.train)
    assignment, pinned = _assignment(args.ids, args.ids_sha256, sizes)
    with _folder(args.unc_root) as root:
        prior = _prior(root)
        with _folder("images", root) as prev, _folder(args.images) as images:
            photos = [_photo(prev, *row) for row in prior]
            photos.extend(_photo(images, CANDIDATE, i, f"{i}.jpg", sizes[i], assignment[i])
                          for i in sorted(assignment))
    graph, stats = group_photos(photos)
    _require(stats["prior_photos"] == len(prior) and stats["assigned"] == len(assignment),
             "Assignment census changed")
    graph_bytes = _json(graph)
    summary = dict(schema="refclef-exclusion-v1", status="screen_only",
                   train_sha256=TRAIN[0], training_rows=TRAIN[1], training_photos=TRAIN[2],
                   assignment_sha256=args.ids_sha256, assigned_bytes_pinned=pinned,
                   full_training_pool=len(assignment) == len(sizes),
                   previous={k: dict(sha256=v[0], photos=v[1]) for k, v in UNC.items()},
                   graph_sha256=_sha(graph_bytes),
                   method=dict(phash=overlap._METHOD, dhash=dict(hamming_max=DH_MAX, gray_mae_max=GRAY_MAE),
                               decoded="unrotated RGB plus dimensions", closure="transitive"),
                   code_sha256=_sha(_json([_sha(Path(p).read_bytes()) for p in (__file__, overlap.__file__)])),
                   versions=dict(python=platform.python_version(), pillow=PIL.__version__,
                                 scipy=scipy.__version__, numpy=np.__version__), **stats)
    return graph_bytes, _json(summary)


def _path(text):
    if not text.strip():
        raise argparse.ArgumentTypeError("Empty path")
    return Path(text)


def run(args):
    dest = args.output
    _require(dest.name not in ("", "..") and ".." not in dest.parts
             and not any(p.is_symlink() for p in (dest, *dest.parents)), "Unsafe output directory")
    for src in (args.train, args.ids, args.images, args.unc_root):
        a, b = src.resolve(), dest.resolve()
        _require(not a.is_relative_to(b) and not b.is_relative_to(a), "Output overlaps an input")
    if args.verify_sha256 is not None:
        _require(_digest(args.verify_sha256), "Expected an external summary pin")
        with _folder(dest) as fd:
            _require(os.fstat(fd).st_uid == os.geteuid() and not os.fstat(fd).st_mode & 0o077,
                     "Nonprivate output directory")
            summary = _read(fd, "summary.json", pin=args.verify_sha256)
            graph = _read(fd, "groups.json", pin=_parse(summary)["graph_sha256"], limit=256 << 20)
        actual_graph, actual_summary = screen(args)
        _require(summary == actual_summary and graph == actual_graph, "Screen does not reproduce")
    else:
        _require(not dest.exists(), "Fresh output directory required")
        graph, summary = screen(args)
        dest.mkdir(mode=0o700, parents=True)
        for file, raw in (("groups.json", graph), ("summary.json", summary)):
            with open(dest/file, "xb", opener=lambda p, f: os.open(p, f, 0o600)) as out:
                out.write(raw)
                out.flush()
                os.fsync(out.fileno())
    return _parse(summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("train", "ids", "images", "unc-root", "output"):
        parser.add_argument("--"+name, required=True, type=_path)
    parser.add_argument("--ids-sha256", required=True)
    parser.add_argument("--verify-sha256", help="Recompute and verify an existing private summary without writing")
    args = parser.parse_args(argv)
    try:
        result = run(args)
    except (OSError, ValueError, KeyError, TypeError, OverflowError, Image.DecompressionBombError, SyntaxError):
        print("Excluded screen: invalid or unavailable input or receipt", file=sys.stderr)
        return 2
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
