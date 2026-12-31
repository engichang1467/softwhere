"""Independent reproduction of the paired and verifier calculations from restricted evidence.

Nothing is downloaded. Run inside the study enclave only. No row is printed or written.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image


def read(path):
    return json.loads(path.read_bytes())


def hh(x):
    return hashlib.sha256(
        json.dumps(
            x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def center(box):
    if box is None:
        return None
    l, t, r, b = box["box"]
    return ((l + r) / 2, (t + b) / 2)


def status(pts, target, mask):
    flags = []
    for p, k in zip(pts, target, strict=True):
        if p is None:
            flags.append("missing")
        else:
            assert 0 <= p[0] < 518 and 0 <= p[1] < 518
            value = mask[int(p[1]), int(p[0])]
            flags.append("outside" if value == 0 else "intended" if value == k + 1 else "alternate")
    if set(flags) == {"intended"}:
        state = "both"
    elif set(flags) == {"alternate"}:
        state = "reversed"
    elif set(flags) == {"alternate", "intended"}:
        state = "collapsed"
    else:
        state = "residual"
    return state, flags


def accept(first, second):
    if any(p is None for p in first + second):
        return False

    def square(p, q):
        return sum((p[t] - q[t]) ** 2 for t in [0, 1])

    cut = (518**2) * 0.02
    return all(square(arr[0], arr[1]) >= cut for arr in (first, second)) and all(
        square(first[j], second[j]) <= cut for j in [0, 1]
    )


def compare(records, summary):
    assert len(records) == summary["n"]
    for label in ("both", "collapsed", "residual", "reversed"):
        assert sum(x[0] == label for x in records) == summary[label]
    for label in ("intended", "alternate", "outside", "missing"):
        assert sum(flags.count(label) for _, flags in records) == summary[label]


def verify(root, ram, out):
    report = read(out / "audit.json")
    roster = read(root / "sealed.json")
    frozen = read(root / "frozen.json")
    lock = read(root / "lock.json")
    predictions = {}
    assert len(roster) == 450 and hh(roster) == frozen["roster"] and lock["commitment"] == hh(frozen)
    for name in ("dino", "owl", "clip"):
        queue = read(root / name / "jobs.json")
        assert hh(queue) == frozen[name]
        predictions[name] = {}
        for j in queue:
            record = read(root / name / "answers" / (j["id"] + ".json"))
            assert hh(j) == record["task"]
            predictions[name][j["id"]] = record["result"]
        assert len(predictions[name]) == report["calls"][name]
    assert hh(predictions) == lock["records"]
    deltas = []
    for name in ("dino", "owl"):
        observed = report["models"][name]
        cells = {arm: [] for arm in observed["counts"]}
        separate = {"color": [], "sorted": []}
        truth = []
        predicted = []
        group = []
        for i, meta in enumerate(roster):

            def item(source, task, slot, index=0):
                k = hh(
                    [
                        "SW111",
                        "24416e6ff0fd16b4f84da9809d159b6bcacdf8e6",
                        "ticket",
                        source,
                        i,
                        task,
                        slot,
                    ]
                )
                val = predictions[source][k]
                return tuple(val) if source == "clip" else center(val[index])

            target = meta["order"]
            assert target[0] != target[1]
            independent = [item("clip", "color", s) for s in [0, 1]]
            full = [item(name, "color", s) for s in [0, 1]]
            predicted.append(accept(full, independent))
            with Image.open(ram / "masks" / (meta["rgb"] + ".png")) as f:
                mask = np.asarray(f)
            assert hashlib.sha256(mask.tobytes()).hexdigest() == meta["mask"]
            rects = np.asarray(meta["rects"])
            centers = (rects[:, :2] + rects[:, 2:]) / 2
            axis = int(np.argmax(abs(centers[1] - centers[0])))
            locs = []
            for slot in target:
                p = [259, 259]
                p[axis] = 129.5 if centers[slot, axis] < centers[1 - slot, axis] else 388.5
                locs.append(p)

            def sortpos(pts):
                return sorted(pts, key=lambda p: (p is None, p))

            selected = {
                "color": full,
                "sorted": sortpos(full),
                "noun": [item(name, "noun", 0)] * 2,
                "blind": [item(name, "blind", 0, k) for k in (0, 1)],
                "axis": [item(name, "axis", k) for k in (0, 1)],
                "spatial": locs,
                "fixed": [(259, 259)] * 2,
                "duplicate": [item(name, "blind", 0)] * 2,
            }
            if max(meta["areas"]) * 2 >= min(meta["areas"]) * 3:
                selected["size"] = [item(name, "size", k) for k in [0, 1]]
            for k, v in selected.items():
                cells[k].append(status(v, target, mask))
            separate["color"].append(status(independent, target, mask))
            separate["sorted"].append(status(sortpos(independent), target, mask))
            truth.append(cells["color"][-1][0] == "both")
            grp = int(np.searchsorted([0.05, 0.1], min(meta["areas"]) / 518**2, side="right"))
            group.append((grp, 3 if meta["clutter"] else 4))
        for key, records in cells.items():
            compare(records, observed["counts"][key])
        for key, records in separate.items():
            compare(records, report["pointer"][key])
        diff = np.asarray(truth, int) - np.asarray([s == "both" for s, _ in cells["sorted"]], int)
        assert int((diff == 1).sum()) == observed["primary"]["wins"]
        assert int((diff == -1).sum()) == observed["primary"]["losses"]
        deltas.append(diff)
        for k, tag in enumerate(("small", "medium", "large", "other_labels", "pair_label_only")):
            ids = [i for i, gs in enumerate(group) if k in gs]
            vals = observed["strata"][tag]
            assert len(ids) == vals["n"] >= 30
            row = [[s == "both" for s, _ in cells[a]] for a in ("color", "sorted", "blind")] + [
                predicted
            ]
            for v, pct in zip(row, vals["rates"], strict=True):
                assert abs(100 * sum(v[i] for i in ids) / len(ids) - pct) <= 2.500001
        for j, k in enumerate(["tn", "fp", "fn", "tp"]):
            assert (
                sum(2 * int(x) + int(y) == j for x, y in zip(truth, predicted, strict=True))
                == observed["proxy"][k]
            )
    rng = np.random.Generator(np.random.PCG64(111))
    v = np.stack(deltas, axis=-1)
    counts = []
    for _ in range(50000):
        freq = np.bincount(rng.integers(0, 450, size=450), minlength=450)
        counts.append((freq[:, None] * v).sum(axis=0))
    for j, name in enumerate(["dino", "owl"]):
        intervals = (
            np.percentile(counts, [2.5, 97.5, 1.25, 98.75], axis=0, method="linear")[:, j] * 100 / 450
        )
        assert np.allclose(
            intervals, report["models"][name]["primary"]["bootstrap"], atol=1e-10, rtol=0
        )
    print(
        "Independent check passed for both detectors, CLIPSeg, all 450 pairs, decisions, strata and bootstrap intervals."
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    p = argparse.ArgumentParser()
    for key in ["root", "ram", "out"]:
        p.add_argument(key, type=Path)
    a = p.parse_args()
    verify(a.root, a.ram, a.out)
