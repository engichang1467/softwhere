"""Offline duplicate checks against the available history. No release of images or case data."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from PIL import Image
from scipy.cluster.hierarchy import DisjointSet

from lookwhere.dense_overlap import _fingerprint
from tools.vg_machine_pilot import inputs
from tools.vg_retired_draw import canonical, require, write


def fingerprint(raw, size, pin):
    require(sha256(raw).hexdigest() == pin, "JPEG changed")
    with Image.open(BytesIO(raw), formats=("JPEG",)) as im:
        require(im.size == size and getattr(im, "n_frames", 1) == 1, "image geometry")
        x = im.convert("RGB")
    rgb = x.tobytes()
    decoded = sha256(canonical(["RGB", *size]) + rgb).hexdigest()
    p, colors = _fingerprint(x)
    y = x.convert("L")
    small = y.resize((9, 8)).tobytes()
    d = sum((small[j] > small[j + 1]) << (j - j // 9) for j in range(72) if j % 9 != 8)
    return {
        "jpeg": pin,
        "decoded": decoded,
        "p": int(p, 16),
        "d": d,
        "colors": bytes.fromhex(colors),
        "gray": y.resize((16, 16)).tobytes(),
        "rgb": sha256(rgb).hexdigest(),
    }


def similar(x, y):
    if x["jpeg"] == y["jpeg"]:
        return "jpeg"
    if x["decoded"] == y["decoded"]:
        return "decoded"
    for k, channel, distance, error in (("p", "colors", 6, 16), ("d", "gray", 3, 3)):
        if (x[k] ^ y[k]).bit_count() <= distance:
            delta = sum(abs(a - b) for a, b in zip(x[channel], y[channel], strict=True))
            if delta <= error * len(x[channel]):
                return k
    return None


def closure(samples):
    buckets = defaultdict(list)
    exact = {}
    graph = DisjointSet()
    tally = Counter()
    for i, a in enumerate(samples):
        graph.add(i)
        candidates = set()
        for field in ("jpeg", "decoded"):
            k = field, a[field]
            if k in exact:
                candidates.add(exact[k])
            else:
                exact[k] = i
        for kind in ("p", "d"):
            for band in range(4):
                code = (a[kind] >> (16 * band)) & 65535
                candidates.update(buckets.get((kind, band, code), ()))
                if kind == "p":
                    for j in range(16):
                        candidates.update(buckets.get((kind, band, code ^ (1 << j)), ()))
                buckets[kind, band, code].append(i)
        for j in sorted(candidates):
            why = similar(a, samples[j])
            if why:
                graph.merge(i, j)
                tally[why] += 1
    return graph, tally


def historic(directory):
    packed = (directory / "panel.json.gz").read_bytes()
    require(
        sha256(packed).hexdigest() == (directory / "expected.sha").read_text().strip(),
        "history pin",
    )
    records = json.loads(gzip.decompress(packed))["rows"]
    require(len(records) == 3888, "history size")
    with (directory / "photos.bin").open("rb") as f:
        for r in records:
            require(f.tell() == r["offset"], "bank offset")
            item = fingerprint(f.read(r["length"]), tuple(r["size"]), r["sha256"])
            require(item["rgb"] == r["rgb_sha256"], "RGB change")
            yield item
        require(f.read(1) == b"", "unaccounted history")


def run(root, prior):
    rows, queue = inputs(root)
    items = list(historic(prior))
    length = len(items)
    current = {}
    for i, (row, (status, pin)) in enumerate(zip(rows, queue, strict=True)):
        if status != "ready":
            continue
        p = root / "private" / "images" / (row["targets"][0]["ticket"] + ".jpg")
        current[i] = len(items)
        items.append(fingerprint(p.read_bytes(), (row["width"], row["height"]), pin))
    graph, _ = closure(items)
    linked = {j for i in current.values() for j in graph.subset(i)}
    history = [i for i, j in current.items() if any(k < length for k in graph.subset(j))]
    duplicate = [i for i, j in current.items() if sum(k >= length for k in graph.subset(j)) > 1]
    result = {
        "history_size": length,
        "checked": len(current),
        "historical_matches": history,
        "duplicates": duplicate,
        "scope": "Available 3888-photo RefCLEF history and retrieved pilot only",
    }
    write(root / "private" / "identity.json", result)
    write(
        root / "private" / "components.json",
        {
            "scope": "permanent-exclusions",
            "encoded": sorted({items[x]["jpeg"] for x in linked}),
            "pixels": sorted({items[x]["decoded"] for x in linked}),
        },
    )
    print("Available history and pilot checks complete.", length, len(current))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("history", type=Path)
    args = parser.parse_args()
    run(args.root, args.history)
