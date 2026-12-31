import hashlib
import json

import numpy as np

MASTER = "a78d312677dae12fea124d30a56b3751ed4493c3"
SIDE = 518

PALETTE = (
    ("red", (220, 36, 36)),
    ("blue", (35, 85, 215)),
    ("green", (28, 152, 66)),
    ("yellow", (240, 201, 28)),
    ("orange", (242, 119, 24)),
    ("purple", (143, 52, 188)),
)


def geometry(i):
    if type(i) is not int or not 0 <= i < 32:
        raise ValueError("Invalid scene index")

    def stream(domain):
        payload = json.dumps(
            ["softwhere-110-v1", MASTER, i, domain],
            separators=(",", ":"),
        ).encode("utf-8")
        digest = hashlib.sha256(payload).digest()
        seed = int.from_bytes(digest[:8], byteorder="big")
        return np.random.default_rng(seed)

    # Geometry draws in the registered order.
    rng = stream("geometry")
    shape_bit = int(rng.integers(0, 2))
    axis_bit = int(rng.integers(0, 2))
    r = int(rng.integers(46, 85))

    a = int(rng.integers(24 + r, 244 - r))
    b = int(rng.integers(275 + r, 495 - r))
    c = int(rng.integers(24 + r, 495 - r))
    d = int(rng.integers(24 + r, 495 - r))

    centers = ((a, c), (b, d)) if axis_bit == 0 else ((c, a), (d, b))

    # Independently randomized color placement and request order.
    palette = tuple(sorted(int(k) for k in stream("palette").choice(6, 2, replace=False)))
    placement_bit = int(stream("placement").integers(0, 2))
    request_bit = int(stream("requests").integers(0, 2))

    placed = palette[::-1] if placement_bit else palette
    requested = palette[::-1] if request_bit else palette

    # Resolve target identity by color lookup.
    hidden_targets = tuple(placed.index(k) for k in requested)

    # Doubled integer coordinates represent pixel centers exactly.
    pixel = 2 * np.arange(SIDE, dtype=np.int32) + 1
    masks = np.zeros((2, SIDE, SIDE), dtype=np.bool_)
    rgb = np.full((SIDE, SIDE, 3), 235, dtype=np.uint8)

    for j, (cx, cy) in enumerate(centers):
        dx = pixel[None, :] - 2 * cx
        dy = pixel[:, None] - 2 * cy

        if shape_bit == 0:
            masks[j] = dx * dx + dy * dy <= (2 * r) ** 2
        else:
            masks[j] = (dx >= -2 * r) & (dx < 2 * r) & (dy >= -2 * r) & (dy < 2 * r)

        rgb[masks[j]] = PALETTE[placed[j]][1]

    # Independent consistency checks.
    assert masks[0].any() and masks[1].any()
    assert not np.any(masks[0] & masks[1])
    assert int(masks[0].sum()) == int(masks[1].sum())
    assert not masks[:, :24, :].any()
    assert not masks[:, -24:, :].any()
    assert not masks[:, :, :24].any()
    assert not masks[:, :, -24:].any()
    assert centers[1][axis_bit] - centers[0][axis_bit] >= 2 * r + 32
    assert hidden_targets == tuple(s ^ placement_bit ^ request_bit for s in (0, 1))

    return {
        "rgb": rgb,
        "shape": ("circle", "square")[shape_bit],
        "axis": ("horizontal", "vertical")[axis_bit],
        "radius": r,
        "centers_xy": centers,
        "masks": masks,
        "palette_indices": palette,
        "center_colors": tuple(PALETTE[k][0] for k in placed),
        "center_rgb": tuple(PALETTE[k][1] for k in placed),
        "request_colors": tuple(PALETTE[k][0] for k in requested),
        "hidden_targets": hidden_targets,
    }


import sys
from fractions import Fraction as F
from functools import lru_cache
from math import comb, floor, isclose
from pathlib import Path


def fair_tail(k, n):
    """Exact P[Binomial(n, 1/2) >= k]."""
    return F(sum(comb(n, j) for j in range(k, n + 1)), 2**n)


def mcnemar_holm(pairs):
    """Six (full-only wins, control-only wins) pairs."""
    if len(pairs) != 6:
        raise ValueError("expected six comparisons")

    raw = []
    for w, l in pairs:
        if not (type(w) is type(l) is int and min(w, l) >= 0 and w + l <= 32):
            raise ValueError("invalid discordances")
        raw.append(fair_tail(w, w + l))

    adjusted = [None] * 6
    running = F(0)
    for rank, i in enumerate(sorted(range(6), key=raw.__getitem__)):
        running = min(F(1), max(running, (6 - rank) * raw[i]))
        adjusted[i] = running

    return list(zip(raw, adjusted))


@lru_cache(maxsize=None)
def cp95(k, n=32):
    """Equal-tailed 95% CP interval, rounded outward."""
    if not (type(k) is type(n) is int and n > 0 and 0 <= k <= n):
        raise ValueError("invalid binomial observation")

    def lower(x):
        if x == 0:
            return F(0)
        lo, hi = F(0), F(1)
        for _ in range(80):
            p = (lo + hi) / 2
            tail = sum(comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(x, n + 1))
            if tail < F(1, 40):
                lo = p
            else:
                hi = p
        return lo

    return lower(k), 1 - lower(n - k)


blind_tail = fair_tail(24, 32)


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check(root):
    """Independent verification of public predictions. No detector weights required."""

    def load(name):
        return json.loads((root / (name + ".json")).read_bytes())

    lock = load("lock")
    panel = load("panel")
    summary = load("results")
    rows = load("decisions")
    assert len(panel) == 32 and len(rows) == 384
    assert lock["pins"] == "0e17bc0987dfd306dc6073a5dbfa0eb7f64921556473e7626b66733fb41f4dbf"
    assert isclose(summary["blind_tail"], float(blind_tail), abs_tol=1e-14)
    answers = {name: load(name + "-predictions") for name in ["dino", "owl"]}
    assert lock["records"] == sha(answers)
    held = {"manifest": sha(panel)}
    trials = []
    gate = []
    for name in ["dino", "owl"]:
        report = summary["models"][name]
        jobs = load(name + "-requests")
        tasks = {q["id"]: q for q in jobs}
        assert len(jobs) == len(tasks) == 192 and set(tasks) == set(answers[name])
        assert jobs == sorted(jobs, key=lambda t: sha(["softwhere-110-v1", "order", name, t["id"]]))
        held[name] = sha(jobs)
        out = {k: [] for k in ["full", "noun", "blind", "sorted", "duplicate", "fixed"]}
        distinct = 0
        for i, s in enumerate(panel):
            g = geometry(i)
            assert i == s["index"] and tuple(s["targets"]) == g["hidden_targets"]
            assert s["colors"] == list(g["center_colors"]) and s["shape"] == g["shape"]
            assert (
                s["axis"] == g["axis"]
                and s["radius"] == g["radius"]
                and np.array_equal(s["centers"], g["centers_xy"])
            )
            assert s["rgb"] == hashlib.sha256(g["rgb"].tobytes()).hexdigest()
            native = g["masks"][0].astype("uint8") + 2 * g["masks"][1].astype("uint8")
            assert s["mask"] == hashlib.sha256(native.tobytes()).hexdigest()

            def ask(arm, slot):
                key = sha(["softwhere-110-v1", "opaque", name, i, arm, slot])
                prompt = {
                    "full": "the " + g["request_colors"][slot] + " " + g["shape"],
                    "noun": "the " + g["shape"],
                    "blind": "an object",
                }[arm]
                assert tasks[key] == dict(rgb=s["rgb"], id=key, text=prompt)
                boxes = answers[name][key]
                if boxes[1] is not None:
                    p, q = boxes
                    assert p["score"] >= q["score"] and p["candidate"] != q["candidate"]
                    a, b = p["box"], q["box"]
                    v = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
                        0, min(a[3], b[3]) - max(a[1], b[1])
                    )
                    assert (
                        3 * v <= (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) + 1e-9
                    )
                return boxes

            def center(x):
                if x is None:
                    return None
                a, b, c, d = x["box"]
                assert 0 <= a < c <= 518 and 0 <= b < d <= 518
                return [(a + c) * 0.5, (b + d) * 0.5]

            full = [center(ask("full", j)[0]) for j in (0, 1)]
            noun = ask("noun", 0)
            blind = ask("blind", 0)
            assert ask("noun", 1) == noun and ask("blind", 1) == blind
            distinct += int(None not in blind)
            for arm, pts in {
                "full": full,
                "noun": [center(noun[0])] * 2,
                "blind": list(map(center, blind)),
                "sorted": sorted(full, key=lambda t: t if t else [519.0, 519.0]),
                "duplicate": [center(blind[0])] * 2,
                "fixed": [[259.0, 259.0]] * 2,
            }.items():
                tags = []
                for j, p in enumerate(pts):
                    if p is None:
                        tags.append("missing")
                    else:
                        t = g["hidden_targets"][j]
                        x, y = map(floor, p)
                        tags.append(
                            "hit"
                            if g["masks"][t, y, x]
                            else "other"
                            if g["masks"][1 - t, y, x]
                            else "outside"
                        )
                group = "residual"
                if tags == ["hit"] * 2:
                    group = "both"
                elif tags == ["other"] * 2:
                    group = "reversed"
                elif sorted(tags) == ["hit", "other"]:
                    group = "collapsed"
                assert [
                    r for r in rows if r["scene"] == i and r["arm"] == arm and r["model"] == name
                ] == [dict(scene=i, arm=arm, model=name, slots=tags, pair=group, points=pts)]
                out[arm].append((tags, group))
        assert report["distinct_available"] == distinct

        def wins(k):
            return [v[1] == "both" for v in out[k]]

        for arm, outcomes in out.items():
            metrics = report["scores"][arm]
            for k in ("both", "reversed", "collapsed", "residual"):
                assert metrics[k] == sum(x == k for _, x in outcomes)
            for k in ("hit", "other", "outside", "missing"):
                assert metrics[k] == sum(t.count(k) for t, _ in outcomes)
            assert np.allclose(
                metrics["interval"], list(map(float, cp95(sum(wins(arm))))), rtol=0, atol=1e-12
            )
            for group, z in report["strata"].items():
                indices = [k for k, s in enumerate(panel) if group in [s["shape"], s["axis"]]]
                assert len(indices) == z["n"] and sum(wins(arm)[k] for k in indices) == z[arm]
        gate.append(sum(wins("full")) >= 24 and max(sum(wins(k)) for k in out if k != "full") < 24)
        assert gate[-1] == report["pass"]
        for ctl in ("noun", "blind", "sorted"):
            comparison = summary["comparisons"][len(trials)]
            assert comparison["model"] == name and comparison["control"] == ctl
            diff = [int(a) - int(b) for a, b in zip(wins("full"), wins(ctl))]
            pos, neg = diff.count(1), diff.count(-1)
            trials.append((pos, neg))
            assert (comparison["wins"], comparison["losses"], comparison["ties"]) == (
                pos,
                neg,
                diff.count(0),
            )
            assert comparison["pp"] == 100 * sum(diff) / 32
    for rec, (p, h) in zip(summary["comparisons"], mcnemar_holm(trials), strict=True):
        assert isclose(rec["p"], float(p), rel_tol=1e-12)
        assert isclose(rec["adjusted"], float(h), rel_tol=1e-12)
    assert sha(held) == lock["freeze"] and all(gate) == summary["pass"]
    print(
        "Verified labels, inputs, proposals, all 384 scored scene rows, exact intervals, Holm corrections and gate."
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
