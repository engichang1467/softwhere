"""Independent check for the authorized custodian. No images or model execution.
Only archived masks and numerical receipts are read. Do not export per-photo data.
"""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


def independent_bootstrap(scores):
    x = np.asarray(scores, dtype=np.float64)
    if x.shape != (450, 2, 6) or not np.isfinite(x).all():
        raise ValueError("invalid panel")
    if not np.array_equal(x[..., 0], x[..., 4] - x[..., 5]):
        raise ValueError("priority identity")
    if not np.array_equal(2 * x, np.rint(2 * x)):
        raise ValueError("unexpected contribution")

    rng = np.random.Generator(np.random.PCG64(112))
    means = np.empty((50000, 2, 6))
    for i in range(50000):
        ids = rng.integers(450, size=450, dtype=np.int64)
        w = np.bincount(ids, minlength=450)
        means[i] = np.einsum("i,ijk->jk", w, x) / 450

    def limits(a, q):
        return 100 * np.quantile(a, [q, 1 - q], axis=0, method="linear")

    return (100 * x.mean(0), limits(means, 0.025), limits(means[..., :3], 0.05 / 12))


def reach(top, alt):
    assert len(top) == len(alt) == 2
    assert all(x in (0, 1, -1, None) for x in (*top, *alt))

    targets = {0, 1}
    sets = [{top[i], alt[i]} & targets for i in (0, 1)]

    A = tuple(top) == (0, 1)
    R = tuple(top) == (1, 0)
    F = all(i in sets[i] for i in (0, 1))
    U = sets[0] | sets[1] == targets
    M = U and all(sets)

    assert A <= F <= M <= U
    assert A + R <= M

    collapse = top[0] == top[1] and top[0] in targets
    category = None
    if collapse:
        right = top[0]
        wrong = 1 - right
        w = alt[wrong] == wrong
        r = alt[right] == wrong
        category = ("neither", "wrong", "right", "both")[w + 2 * r]
        assert F == w
        assert M == U == (w or r)
        assert M - F == (r and not w)

    return dict(A=A, R=R, F=F, M=M, U=U, collapse=collapse, category=category)


# X, P: (450, 2, 2), ordered detector/pointer coordinates.
# Missing points encoded as [NaN, NaN]. Y: original paired success.
def verify(X, P, Y):
    r = 0.10 * np.hypot(518.0, 518.0)
    for a in (X, P):
        assert a.shape == (450, 2, 2)
        valid = np.isfinite(a) & (a >= 0) & (a < 518)
        assert (valid.all(-1) | np.isnan(a).all(-1)).all()
    M = np.isnan(X + P).any(axis=(1, 2))

    def dist(v):
        return np.hypot(v[..., 0], v[..., 1])

    D = (dist(X - P) > r).any(1)
    SD = dist(X[:, 0] - X[:, 1]) < r
    SP = dist(P[:, 0] - P[:, 1]) < r
    S = SD | SP
    accepted = ~(M | D | S)
    causes = [M, ~M & D & ~S, ~M & ~D & S, ~M & D & S]
    assert np.array_equal(np.sum(causes, axis=0), ~accepted)
    return accepted, causes, SD, SP, [(np.sum(z & Y), np.sum(z & ~Y)) for z in causes[1:3]]


def read(p):
    return json.loads(p.read_bytes())


def sha(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def midpoint(box):
    if box is None:
        return [np.nan, np.nan]
    x, y, r, b = box["box"]
    return [(x + r) / 2, (y + b) / 2]


def slot(m, order, p):
    if p is None:
        return None
    x, y = midpoint(p)
    cell = int(m[int(y), int(x)])
    return order.index(cell - 1) if cell else -1


def collision(first, second):
    if first is None or second is None:
        return False
    x, y, r, b = first["box"]
    l, t, u, v = second["box"]
    inter = max(0, min(r, u) - max(x, l)) * max(0, min(b, v) - max(y, t))
    return 3 * inter > (r - x) * (b - y) + (u - l) * (v - t)


def check(root, masks, summary):
    rows = read(root / "sealed.json")
    frozen = read(root / "frozen.json")
    lock = read(root / "lock.json")
    assert len(rows) == 450 and sha(rows) == frozen["roster"] and sha(frozen) == lock["commitment"]
    records = {}
    for name, count in [("owl", 3236), ("clip", 916), ("dino", 3236)]:
        jobs = read(root / name / "jobs.json")
        assert sha(jobs) == frozen[name] and len(jobs) == count
        records[name] = {}
        for j in jobs:
            answer = read(root / name / "answers" / (j["id"] + ".json"))
            assert sha(j) == answer["task"]
            records[name][j["id"]] = answer["result"]
        assert len(records[name]) == count
    assert sha(records) == lock["records"]
    effects = []
    for im, name in enumerate(("dino", "owl")):
        expected = summary["models"][name]
        opportunities = Counter()
        collapsed = []
        detector = []
        pointer = []
        success = []
        score = []
        trigger = [0, 0]
        repairs = {key: Counter() for key in ["displaced", "incumbent", "noun", "generic"]}
        groups = []
        for i, row in enumerate(rows):

            def get(k, j, source=name, idx=i):
                key = sha(
                    ["SW111", "24416e6ff0fd16b4f84da9809d159b6bcacdf8e6", "ticket", source, idx, k, j]
                )
                return records[source][key]

            with Image.open(masks / (row["rgb"] + ".png")) as f:
                m = np.asarray(f)
            assert hashlib.sha256(m.tobytes()).hexdigest() == row["mask"]
            boxes = [get("color", j) for j in (0, 1)]
            targets = row["order"]
            rows0 = [a[0] for a in boxes]
            top = [slot(m, targets, a) for a in rows0]
            alt = [slot(m, targets, a[1]) for a in boxes]
            detector.append([midpoint(v) for v in rows0])
            pointer.append([get("color", j, "clip") for j in [0, 1]])
            x = reach(top, alt)
            a, r, u = int(x["A"]), int(x["R"]), int(x["F"])
            same = int(x["collapse"])
            collapsed.append(same)
            success.append(a)
            area = min(row["areas"]) / 518**2
            groups.append((int(area >= 0.05) + int(area >= 0.10), 3 if row["clutter"] else 4))
            z = opportunities
            z.update(
                {
                    "top": a,
                    "reversed": r,
                    "collapsed": same,
                    "residual": 1 - a - r - same,
                    "order_mean": (a + r) / 2,
                    "assigned": u,
                    "matching": int(x["M"]),
                    "union": int(x["U"]),
                    "collapsed_saved": same * u,
                    "collapsed_extra": same * (int(x["M"]) - u),
                    "first_alt": int(alt[0] == 0 and top[1] == 1),
                    "second_alt": int(top[0] == 0 and alt[1] == 1),
                    "two_alt": int(alt == [0, 1]),
                    "available": sum(v is not None for v in alt),
                }
            )
            if same:
                z[
                    {
                        "wrong": "wrong_only",
                        "right": "right_only",
                        "both": "both_alt",
                        "neither": "neither",
                    }[x["category"]]
                ] += 1
            fire = collision(*rows0)
            trigger[0] += int(fire)
            trigger[1] += int(fire) * same
            current = {}
            for method, cost in repairs.items():
                avg = 0.0
                for replace in [0, 1]:
                    other = 1 - replace
                    cand = {
                        "displaced": boxes[replace],
                        "incumbent": boxes[other],
                        "noun": get("noun", 0),
                        "generic": get("blind", 0),
                    }[method][1]
                    offered = fire and cand is not None
                    change = offered and not collision(rows0[other], cand)
                    labels = top[:]
                    if change:
                        labels[replace] = slot(m, targets, cand)
                    y = int(labels == [0, 1])
                    avg += y / 2
                    cost.update(
                        {
                            "offered": offered / 2,
                            "changed": change / 2,
                            "success": y / 2,
                            "rescues": (1 - a) * y / 2,
                            "harms": a * (1 - y) / 2,
                            "rescued_collapse": same * y / 2,
                            "unchanged_failure": (1 - a) * (1 - y) / 2,
                            "other_points": ((labels[0] == 1) + (labels[1] == 0)) / 2,
                        }
                    )
                current[method] = avg
            value = current["displaced"]
            score.append([u - a, value - a, value - current["generic"], (a - r) / 2, u - a, 0])
        for k, v in expected["reach"].items():
            assert opportunities[k] == v, k
        for arm, ledger in repairs.items():
            for k, v in expected["policies"][arm].items():
                assert ledger[k] == v, (arm, k)
        assert trigger == [expected["trigger"][k] for k in ("fired", "collapsed")]
        correct = np.asarray(success, bool)
        X, P = np.array(detector, float), np.array(pointer, float)
        ok, causes, ds, ps, extra = verify(X, P, correct)
        fn = correct & ~ok
        ref = expected["verification"]
        assert [int((f & correct).sum()) for f in causes] == [
            ref[k] for k in ("missing", "distance", "separation", "joint")
        ]
        assert [int((f & fn).sum()) for f in [ds, ps]] == [
            ref[k] for k in ("detector_close", "pointer_close")
        ]
        assert [k[1] for k in extra] == [
            ref[k] for k in ("extra_fp_without_distance", "extra_fp_without_separation")
        ]
        assert [
            int(((ok == bool(x)) & (correct == bool(y))).sum())
            for x, y in [(1, 1), (1, 0), (0, 1), (0, 0)]
        ] == [ref[k] for k in ("tp", "fp", "fn", "tn")]
        ptrhits = 0
        for i in range(len(rows)):
            if fn[i]:
                with Image.open(masks / (rows[i]["rgb"] + ".png")) as f:
                    mask = np.array(f)
                ptrhits += int(
                    all(
                        mask[int(y), int(x)] == rows[i]["order"][j] + 1
                        for j, (x, y) in enumerate(P[i])
                    )
                )
        assert ptrhits == ref["pointer_correct"]
        sc = np.array(score, float)
        sc[:, 5] = fn
        sc[:, 0] -= fn
        effects.append(sc)
        for g, key in enumerate(["small", "medium", "large", "other_labels", "pair_label_only"]):
            member = np.array([g in v for v in groups])
            stats = expected["groups"][key]
            assert stats["n"] == int(member.sum())
            for j, v in [
                ("collapse", np.array(collapsed)),
                ("room", sc[:, 4]),
                ("fn", fn),
                ("fn_given_valid", fn),
            ]:
                idx = member & correct if j == "fn_given_valid" else member
                if stats[j] is not None:
                    assert sum(idx) >= 30 and min(sum(v[idx]), sum(idx) - sum(v[idx])) >= 10
                    assert abs(100 * v[idx].mean() - stats[j]) <= 2.50001
    mean, nom, adj = independent_bootstrap(np.stack(effects, 1))
    for j, k in enumerate(["dino", "owl"]):
        for idx, label in enumerate(
            [
                "priority",
                "repair_top",
                "repair_generic",
                "exact_gain",
                "assigned_room",
                "rejected_valid",
            ]
        ):
            values = [mean[j, idx], *nom[:, j, idx]]
            if idx < 3:
                values.extend(adj[:, j, idx])
            assert np.allclose(values, summary["models"][k]["estimates"][label], atol=1e-10, rtol=0)
    print(
        "Independent verification passed on all proposals, policy tallies, three failure flags, 12 estimates and 36 interval endpoints."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("keep assertions enabled")
    check(Path(sys.argv[1]), Path(sys.argv[2]), read(Path(sys.argv[3])))
