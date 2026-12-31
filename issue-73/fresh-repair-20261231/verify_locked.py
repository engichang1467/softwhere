"""Private, read-only assessment of a complete PR 113 run using a second implementation.
Arguments are the fresh private records, volatile masks and pixels, original source,
retired normalized directory and the published audit.json. Never publish case files.
Run with assertions enabled. No downloads, model calls or training.
"""

import hashlib, sys, json, math
from itertools import combinations
from pathlib import Path
from PIL import Image
import numpy as np


def obj(p):
    return json.loads(p.read_bytes())


def sha(x):
    return hashlib.sha256(x).hexdigest()


def dig(x):
    return sha(json.dumps(x, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode())


def task(*f):
    return dig(["SW113", "58e5835dd882e97f9aaca178e793f9a49458c9da", *f])


def same(x, y):
    assert abs(x - y) < 1.0e-8


def geometry(box):
    if box is None:
        return None
    a, b, c, d = box["box"]
    assert 0 <= a < c <= 518 and 0 <= b < d <= 518
    return ((a + c) * 0.5, (b + d) * 0.5)


def trigger(a, b):
    if a is None or b is None:
        return False
    x, y, r, s = a["box"]
    u, v, w, z = b["box"]
    area = max(0, min(r, w) - max(x, u)) * max(0, min(s, z) - max(y, v))
    return 3 * area > (r - x) * (s - y) + (w - u) * (z - v)


def inside(p, mask):
    return 0 if p is None else int(mask[int(p[1]), int(p[0])])


def measure(proposals, ptr, labels, mask):
    xy = tuple(map(geometry, proposals))
    received = tuple(inside(z, mask) for z in xy)
    clearance = 2 * 51.8**2

    def distance(u, v):
        return sum((a - b) ** 2 for a, b in zip(u, v, strict=True))

    accepts = (
        None not in xy
        and min(distance(*xy), distance(*ptr)) >= clearance
        and all(distance(a, b) <= clearance for a, b in zip(xy, ptr, strict=True))
    )
    return int(received == labels), int(accepts), int(received[0] != 0 and received[0] == received[1])


def replay(proposals, pointer, labels, mask):
    tops = [c[0] for c in proposals[:2]]
    alternatives = [c[1] for c in proposals]
    a, accepted, collapsed = measure(tops, pointer, labels, mask)
    active = trigger(*tops)
    output = []
    for keep in (0, 1):
        methods = []
        # Slot codes 0 and 1 are color requests. 2 and 3 are the shared controls.
        for src in (1 - keep, keep, 2, 3):
            alt = alternatives[src]
            offered = active and alt is not None
            use = offered and not trigger(tops[keep], alt)
            pair = tops.copy()
            if use:
                pair[1 - keep] = alt
            correct, screen, _ = measure(pair, pointer, labels, mask)
            methods.append([offered, use, correct, screen])
        output.append(methods)
    return (a, accepted, collapsed, active), output


def verify_boot(diff, b, table):
    same(100 * diff.mean(), table["pp"])
    vals = np.percentile(b @ diff / len(diff) * 100, [1.25, 2.5, 97.5])
    for s, v in zip(["lower", "lo", "hi"], vals, strict=True):
        same(table[s], v)
    assert bool(diff.max() == diff.min()) == table["degenerate"]


def check_rows(rows, d, b):
    base, out = zip(*rows, strict=True)
    a, accepted, collapsed, tr = np.array(base, dtype=int).T
    offered, use, correct, screens = np.moveaxis(np.array(out, dtype=int), -1, 0)
    total = len(base)
    assert [d[k] for k in ("top", "collapsed", "trigger", "triggered_collapse")] == [
        sum(a),
        sum(collapsed),
        sum(tr),
        tr @ collapsed,
    ]
    own = correct[:, :, 0]
    assert d["harm"]["any"] == sum(a * (1 - own.prod(axis=1)))
    common = use.prod(axis=2)
    assert common.sum() == d["common_orders"]
    for j, name in enumerate(("displaced", "incumbent", "noun", "generic")):
        val = correct[:, :, j]
        r = d["rules"][name]
        assert offered[:, :, j].sum() == r["offered"] and use[:, :, j].sum() == r["changes"]
        assert val.sum(axis=0).tolist() == r["hits"]
        assert (val * (1 - a[:, None])).sum(axis=0).tolist() == r["rescues"]
        assert ((1 - val) * a[:, None]).sum(axis=0).tolist() == r["breaks"]
        assert r["common_hits"] == 2 * sum(a) + ((val - a[:, None]) * common).sum()
        verify_boot(val.mean(axis=1) - a, b, r["gain"])
        if j == 0:
            continue
        c = d["contrasts"][name]
        both = use[:, :, j] * use[:, :, 0]
        assert both.sum() == c["resources"]["both"]
        for e, key in [(val, "other_hits"), (own, "own_hits")]:
            assert ((e - a[:, None]) * both).sum() + 2 * sum(a) == c[key]
        for support, metric in [(both, "effect"), (common, "common"), (1, "unmatched")]:
            x = ((own - val) * support).sum(axis=1) * 0.5
            verify_boot(x, b, c[metric])
            if j < 3 and metric == "effect":
                assert c[metric]["counts"] == [int((x == v).sum()) for v in (-1, -0.5, 0, 0.5, 1)]
    for y, positive, v in zip(
        [a, *own.T], [accepted, *screens[:, :, 0].T], d["verifier"], strict=True
    ):
        assert np.bincount(y * 2 + positive, minlength=4).tolist() == [
            v[k] for k in ("tn", "fp", "fn", "tp")
        ]
        assert v["accept"] <= total


def fingerprint(row, ram):
    from scipy.fft import dctn

    with Image.open(ram / "pixels" / (row["rgb"] + ".png")) as img:
        assert img.mode == "RGB" and img.size == (518, 518) and sha(img.tobytes()) == row["rgb"]
        t = img.resize((32, 32), Image.Resampling.LANCZOS)
        a = np.round(dctn(np.array(t.convert("L"), float), norm="ortho")[:8, :8], 6)
        c = t.resize((4, 4), Image.Resampling.BOX).tobytes()
        g = img.convert("L")
        a9 = np.asarray(g.resize((9, 8)))
        p = int.from_bytes(np.packbits(a > np.median(a)).tobytes(), "big")
        d = int.from_bytes(np.packbits(a9[:, :8] > a9[:, 1:]).tobytes(), "big")
        return row["sha"], row["rgb"], p, c, d, g.resize((16, 16)).tobytes()


def twins(first, second):
    if first[0] == second[0] or first[1] == second[1]:
        return True
    for k, delta, mad in [(2, 6, 16), (4, 3, 3)]:
        if (first[k] ^ second[k]).bit_count() <= delta:
            x, y = first[k + 1], second[k + 1]
            if sum(abs(i - j) for i, j in zip(x, y, strict=True)) <= len(x) * mad:
                return True
    return False


def agree_color(pixels, target, frac):
    r, g, b = (pixels / 255.0).T
    v = np.maximum.reduce([r, g, b])
    s = v - np.minimum.reduce([r, g, b])
    hue = np.select([v == r, v == g], [g - b, b - r + 2 * s], default=r - g + 4 * s) / np.where(
        s == 0, 1, s
    )
    color = np.searchsorted([15, 42, 70, 165, 255, 290, 345], hue * 60 % 360, side="right") % 7
    color[(color == 1) & (v < 0.65)] = 7
    color = np.where(s < 0.22 * v, np.where(v > 0.80, 9, 10), color)
    color[v < 0.20] = 8
    counts = np.bincount(color)
    assert np.count_nonzero(counts == counts.max()) == 1 and counts.max() >= frac * len(pixels)
    assert (
        "red orange yellow green blue purple pink brown black white gray".split()[counts.argmax()]
        == target
    )


def check_selection(row, ram):
    with Image.open(ram / "pixels" / (row["rgb"] + ".png")) as p:
        rgb = np.array(p)
    with Image.open(ram / "masks" / (row["rgb"] + ".png")) as p:
        mask = np.array(p)
    assert mask.shape == (518, 518) and sha(mask.tobytes()) == row["mask"]
    assert set(np.unique(mask)) == {0, 1, 2} and len(set(row["colors"])) == 2
    for i, (x, y, r, b) in enumerate(row["rects"]):
        ys, xs = np.where(mask == i + 1)
        assert len(ys) == row["areas"][i] and len(xs) >= 0.01 * mask.size
        ay, ax = (ys + 0.5) / 518, (xs + 0.5) / 518
        assert np.mean((ax >= x - 0.02) & (ax < r + 0.02) & (ay >= y - 0.02) & (ay < b + 0.02)) >= 0.9
        c = (np.arange(518) + 0.5) / 518
        central = rgb[
            np.ix_(
                (c >= (3 * y + b) / 4) & (c < (y + 3 * b) / 4),
                (c >= (3 * x + r) / 4) & (c < (x + 3 * r) / 4),
            )
        ]
        agree_color(central.reshape(-1, 3), row["colors"][i], 0.35)
        agree_color(rgb[ys, xs], row["colors"][i], 0.30)
    order = int(task("order", row["key"]), 16) % 2
    assert row["order"] == [order, 1 - order]
    return mask


def roster(root, ram, source, old):
    deck = obj(root / "sealed.json")
    frame = obj(source / "frame.json")["rows"]
    exc = obj(root / "exclusions.json")
    assert (
        exc["frame"] == dig(frame) and exc["prefix"] == 1984 and exc["permanent"] == len(frame) == 3314
    )
    assert set(exc["identities"]) == {
        task("deny", r["id"], r["key"], r["md"], r["author"]) for r in frame
    }
    for k in ("author", "key", "md", "id"):
        assert len({r[k] for r in frame}) == 3314
    ids = [r["id"] for r in deck]
    assert ids == [r["id"] for r in frame[1984:] if r["id"] in set(ids)]
    assert ids == obj(root / "retire.json")["source"]
    retired = obj(source / "sealed.json")
    assert len(retired) == 450
    a = [fingerprint(r, old) for r in retired]
    b = [fingerprint(r, ram) for r in deck]
    assert not any(twins(x, y) for x in a for y in b)
    assert not any(twins(x, y) for x, y in combinations(b, 2))
    masks = [check_selection(r, ram) for r in deck]
    print(
        len(deck),
        "retained color and mask checks",
        len(a) * len(b) + len(b) * (len(b) - 1) // 2,
        "exhaustive duplicate comparisons",
        flush=True,
    )
    return deck, masks


def verify(root, ram, source, old, audit):
    lock = obj(root / "lock.json")
    f = obj(root / "frozen.json")
    deck, masks = roster(root, ram, source, old)
    n = len(deck)
    a = obj(audit)
    assert f["roster"] == dig(deck) and a["n"] == n and dig(f) == lock["commitment"]
    receipts = {}
    for model in ("dino", "owl", "clip"):
        q = obj(root / model / "jobs.json")
        assert f[model] == dig(q)
        seen = {}
        receipts[model] = {}
        for j in q:
            rec = obj(root / model / "answers" / (j["id"] + ".json"))
            assert rec["task"] == dig(j) and set(j) == {"id", "rgb", "text"}
            result = rec["result"]
            assert result == seen.setdefault((j["rgb"], j["text"]), result)
            receipts[model][j["id"]] = result
        assert len(seen) == (2 if model == "clip" else 4) * n
    assert dig(receipts) == lock["records"]
    outcomes = {"dino": [], "owl": []}
    for i, (r, m) in enumerate(zip(deck, masks, strict=True)):
        ptr = [receipts["clip"][task("job", "clip", i, "color", k)] for k in (0, 1)]
        labels = tuple(j + 1 for j in r["order"])
        for model, v in outcomes.items():
            props = [
                receipts[model][task("job", model, i, c, k)]
                for c, k in (("color", 0), ("color", 1), ("noun", 0), ("blind", 0))
            ]
            v.append(replay(props, ptr, labels, m))
    rng = np.random.default_rng(113)
    b = np.array([np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(50000)], float)
    for model, rows in outcomes.items():
        check_rows(rows, a["models"][model], b)
        print(model, "receipt binding, interventions, harms, confusion cells and bootstrap verified")


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("run without -O")
    verify(*map(Path, sys.argv[1:]))
