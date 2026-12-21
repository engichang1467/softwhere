"""Screen pinned ADE training groups against valid PR59 captions, on CPU.

Use the restored overlap manifest's training descriptors only. Stream the
accepted caption order, authenticating every JPEG, even repeated content.
Retain every direct cross-corpus edge and exclude whole ADE groups. This
heuristic can miss crops or other views and cannot establish freshness.
"""
import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest, sha256
from io import BytesIO
from itertools import islice
import json
import multiprocessing
import os
from pathlib import Path
import re
import resource
import stat
from time import monotonic

from PIL import Image

from lookwhere.dense_audit import digest
from lookwhere.dense_overlap import _fingerprint, _HAMMING, _METHOD, _RGB_MAE
from lookwhere.dense_protocol import ADE_GROUPS_SHA256


CAPTION_SHA256 = "8b078512ab93192e52aca5e4863eca569b4791fb8ee505e607d97c778a0a4790"
INDEX_SHA256 = "7afaf7f30eb1e1d6db0b224ec498ace5283b397e202f652d4d7b819d242d19ce"
VALID = 558_115
_BATCH = 128
_WORKER = None


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _hash(path):
    _require(path.is_file() and not path.is_symlink(), "Missing or unsafe input")
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def _train(raw):
    obj = json.loads(raw)
    _require(digest(obj) == ADE_GROUPS_SHA256 and obj["dataset"] == "ade"
             and obj["method"] == _METHOD, "Unexpected ADE group manifest")
    rows = obj["train"]
    _require(len(rows) == 20_210 and len({r["id"] for r in rows}) == len(rows)
             and all(re.fullmatch(r"ADE_train_[0-9]{8}", r["id"]) for r in rows),
             "Invalid ADE training inventory")
    return rows


class _Index:
    """Reverse the streaming direction of dense_overlap._neighbors.

    Six flips in four bands guarantee at least one band with <=1 flip.
    Check all candidates, including near matches to another group even
    when a byte-exact match exists. No caption-to-caption links are needed.
    """

    def __init__(self, rows):
        self.exact = defaultdict(list)
        self.bands = [defaultdict(list) for _ in range(4)]
        self.descriptors = []
        for i, row in enumerate(rows):
            code = int(row["phash"], 16)
            rgb = bytes.fromhex(row["rgb4"])
            _require(len(rgb) == 48 and 0 <= code < 1 << 64, "Invalid ADE fingerprint")
            self.descriptors.append((code, rgb))
            self.exact[row["image_sha256"]].append(i)
            for j, band in enumerate(self.bands):
                band[(code >> (16 * j)) & 0xffff].append(i)

    def match(self, image_sha, phash, rgb4):
        exact = set(self.exact.get(image_sha, ()))
        code, rgb = int(phash, 16), bytes.fromhex(rgb4)
        candidates = set()
        for j, band in enumerate(self.bands):
            chunk = (code >> (16 * j)) & 0xffff
            candidates.update(band.get(chunk, ()))
            for bit in range(16):
                candidates.update(band.get(chunk ^ (1 << bit), ()))
        near = set()
        for i in candidates - exact:
            other, colors = self.descriptors[i]
            if ((code ^ other).bit_count() <= _HAMMING
                    and sum(abs(x-y) for x, y in zip(rgb, colors, strict=True)) <= 48 * _RGB_MAE):
                near.add(i)
        return exact, near


def _names(stream, chunk=1 << 20):
    """Bound the caption parser to a small part of the compact JSON array."""
    decoder = json.JSONDecoder()
    buf = stream.read(chunk)
    _require(buf.startswith("["), "Invalid caption array")
    pos = 1
    while True:
        try:
            row, end = decoder.raw_decode(buf, pos)
        except json.JSONDecodeError:
            piece = stream.read(chunk)
            _require(piece and len(buf) - pos < 2 << 20, "Incomplete or oversized caption")
            buf, pos = buf[pos:] + piece, 0
            continue
        name = row.get("image") if isinstance(row, dict) else None
        _require(isinstance(name, str) and re.fullmatch(r"[0-9]+/[0-9]+\.jpg", name),
                 "Unsafe image reference")
        yield name
        if end == len(buf):
            buf, end = stream.read(chunk), 0
        if buf.startswith("]", end):
            _require(not buf[end+1:].strip() and not stream.read(2).strip() and not stream.read(1),
                     "Trailing caption data")
            return
        _require(buf.startswith(",", end), "Invalid caption separator")
        pos = end + 1


def _jobs(manifest, inventory):
    previous = -1
    for i, (name, line) in enumerate(zip(_names(manifest), inventory, strict=True)):
        entry = json.loads(line)
        source, valid, sha = (entry[k] for k in ("source_index", "valid_index", "image_sha256"))
        _require(type(valid) is int and valid == i and type(source) is int
                 and previous < source < 558_128 and isinstance(sha, str)
                 and re.fullmatch("[0-9a-f]{64}", sha), "Invalid ordered caption index")
        previous = source
        yield name, sha


def _jpeg(root_fd, name):
    folder, file = name.split("/")
    flags = os.O_RDONLY | os.O_NOFOLLOW
    parent = os.open(folder, flags | os.O_DIRECTORY, dir_fd=root_fd)
    try:
        fd = os.open(file, flags | os.O_NONBLOCK, dir_fd=parent)
    finally:
        os.close(parent)
    with os.fdopen(fd, "rb") as f:
        info = os.fstat(fd)
        _require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= 64 << 20, "Invalid JPEG file")
        raw = f.read(info.st_size + 1)
        _require(os.fstat(fd).st_ctime_ns == info.st_ctime_ns and len(raw) == info.st_size,
                 "Image changed during read")
        return raw


def _screen(index, data, sha):
    _require(sha256(data).hexdigest() == sha, "Caption byte digest mismatch")
    with Image.open(BytesIO(data)) as image:
        _require(image.width * image.height <= 48_000_000,
                 "Unexpected caption image")
        return index.match(sha, *_fingerprint(image))


def _init(root, index):
    global _WORKER
    _WORKER = (os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW), index)


def _batch(items):
    root, index = _WORKER
    exact, near = set(), set()
    counts = Counter()
    for name, sha in items:
        try:
            a, b = _screen(index, _jpeg(root, name), sha)
        except Exception:
            raise ValueError("Caption image read or authentication failed") from None
        counts.update(scanned=1, exact_captions=int(bool(a)), near_captions=int(bool(b)),
                      matched_captions=int(bool(a or b)), exact_pairs=len(a), near_pairs=len(b))
        exact.update(a)
        near.update(b)
    return exact, near, counts, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def _summary(rows, exact, near):
    direct = exact | near

    def groups(hits):
        return {rows[i]["group_id"] for i in hits}

    a, b = groups(exact), groups(near)
    excluded = a | b
    affected = [r for r in rows if r["group_id"] in excluded]
    parts = Counter(r["partition"] for r in affected)
    return dict(excluded_groups=sorted(excluded), exact_groups=len(a), near_groups=len(b),
                exact_ade=len(exact), near_ade=len(near), direct_ade=len(direct),
                excluded_ade=len(affected), propagated_ade=len(affected)-len(direct),
                excluded_fit=parts["fit"], excluded_calibration=parts["calibration"],
                already_quarantined=parts["excluded"])

def _results(pool, jobs, workers):
    # Bound pending work and avoid constructing 558,115 futures.
    pending = deque()
    while batch := list(islice(jobs, _BATCH)):
        pending.append(pool.submit(_batch, batch))
        if len(pending) >= 4 * workers:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


def screen(ade: Path, captions: Path, inventory: Path, workers: int) -> dict:
    """Return private exclusions. Exact and near caption counts can overlap."""
    started = monotonic()
    _require(12 <= workers <= 22, "Use 12 to 22 CPU workers")
    pins = {ade: _hash(ade), captions: CAPTION_SHA256, inventory: INDEX_SHA256}
    _require(_hash(captions) == CAPTION_SHA256 and _hash(inventory) == INDEX_SHA256,
             "Wrong PR59 caption sources")
    rows = _train(ade.read_bytes())
    index = _Index(rows)
    exact, near = set(), set()
    counts = Counter()
    peak_worker = 0
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork"),
                             initializer=_init, initargs=(captions.parent, index)) as pool:
        with captions.open(encoding="utf-8") as stream, inventory.open("rb") as records:
            for a, b, partial, peak in _results(pool, _jobs(stream, records), workers):
                counts.update(partial)
                peak_worker = max(peak_worker, peak)
                exact.update(a)
                near.update(b)
                n = counts["scanned"]
                if n % 32768 == 0 or n == VALID:
                    print(f"Scanned {n} in {monotonic()-started:.1f} s", flush=True)
    _require(counts["scanned"] == VALID and all(_hash(k) == v for k, v in pins.items()),
             "Incomplete or changed caption screen")
    return dict(**_summary(rows, exact, near), **counts, workers=workers,
                method=_METHOD, ade_train=len(rows), ade_groups_sha256=ADE_GROUPS_SHA256,
                ade_file_sha256=pins[ade], caption_sha256=CAPTION_SHA256, index_sha256=INDEX_SHA256,
                elapsed_s=round(monotonic()-started, 3), peak_worker_kib=peak_worker,
                peak_parent_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ade", "captions", "inventory", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(12, 23), default=16)
    args = parser.parse_args()
    output = args.output
    _require(output.parent.is_dir() and not output.parent.is_symlink()
             and not output.exists() and not output.is_symlink(), "Need a fresh private output")
    # Linux fork workers inherit this limit. Cap even the sum of virtual
    # address spaces at 24 GiB, leaving a GiB spare under the requested cap.
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = (24 << 30) // (args.workers + 1)
    resource.setrlimit(resource.RLIMIT_AS, (min(soft, limit) if soft >= 0 else limit, hard))
    result = screen(args.ade, args.captions, args.inventory, args.workers)
    data = (json.dumps(result, sort_keys=True, allow_nan=False) + "\n").encode()
    with open(output, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    _require(output.read_bytes() == data, "Receipt readback failed")
    print(json.dumps({k: v for k, v in result.items() if k != "excluded_groups"},
                     sort_keys=True), flush=True)
    print("Excluded groups:", len(result["excluded_groups"]), "SHA-256:", sha256(data).hexdigest())


if __name__ == "__main__":
    main()

