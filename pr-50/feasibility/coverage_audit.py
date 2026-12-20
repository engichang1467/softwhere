"""Recount private witnesses without importing the optimizer. Publish aggregate draws only."""
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np

ROOT = Path("personal/pr50")
SPLITS = {"crowded": 6, "eligible": 3}
ARMS = ("cap8", "rank8")


def count(labels):
    v = np.sort(labels, axis=-1)
    return ((v >= 0) & (np.diff(v, prepend=-1, axis=-1) > 0)).sum(axis=-1)


def edge(v):
    return np.isin(v % 37, [0, 36]) | np.isin(v // 37, [0, 36])


def check(data, z, name):
    x, y = data[name + "_native"], data["labels"]
    assert x.shape == (2019, 72) and y.shape == (2019, 1369)
    assert np.array_equal(count(y), z["sizes"])
    assert np.array_equal(data["scene"], z["scene"])
    slots = np.array([16, 17, 34, 35, 52, 53, 70, 71] if name == "soft" else list(range(64, 72)))
    anchors = np.delete(x, slots, axis=1)
    old = np.take_along_axis(y, x, 1)
    lookup = np.zeros_like(y, dtype=bool)
    lookup[np.arange(len(x))[:, None], x] = True
    hit = np.zeros((len(x), int(y.max()) + 2), dtype=bool)
    hit[np.arange(len(x))[:, None], old + 1] = True
    assert np.array_equal(z["identity"][:, -1], count(old))
    assert np.array_equal(z["identity"][:, 0], count(np.delete(old, slots, 1)))
    cap = edge(x[:, slots]).sum(1)
    for scope in ("", "native_"):
        witness = z[scope + "witness"]
        optimum = z[scope + "optimal"]
        assert witness.shape == (2019, 2, 9, 72) and 0 <= witness.min() <= witness.max() < 1369
        assert np.all(np.diff(optimum, axis=2) <= 0)
        assert np.array_equal(optimum[:, 0, 0], optimum[:, 1, 0])
        for j, arm in enumerate(ARMS):
            for step in range(9):
                w = witness[:, j, step].astype(int)
                free = w[:, slots]
                assert np.array_equal(np.delete(w, slots, 1), anchors)
                assert np.array_equal(free[:, :step], data[name + "_" + arm][:, slots[:step]])
                assert not np.take_along_axis(lookup, free, 1).any()
                assert np.all(edge(free).sum(1) <= cap)
                # Two unit squares on a 38x38 vertex lattice share a corner
                # exactly when their distinct 37x37 cells violate D2.
                corners = (38*(w // 37) + w % 37)[:, :, None] + [0, 1, 38, 39]
                assert np.all(np.diff(np.sort(corners.reshape(len(w), -1))) > 0)
                kinds = np.take_along_axis(y, w, 1)
                if scope:
                    kinds = np.where(np.take_along_axis(hit, kinds + 1, 1), kinds, -1)
                assert np.array_equal(count(kinds), optimum[:, j, step])
                actual = count(np.delete(kinds, slots[step:], axis=1))
                assert np.array_equal(actual, z[scope + "realized"][:, j, step])
    return 2 * 2019 * 2 * 9


def main():
    summary, columns, refs = {}, {}, {}
    checked = 0
    for seed in ("42", "43"):
        report = json.loads((ROOT / f"both/coverage-{seed}.json").read_bytes())
        with np.load(ROOT / f"input-{seed}.npz", allow_pickle=False) as data:
            scene = data["scene"]
            assert np.array_equal(np.unique(scene), np.arange(2010))
            for name in ("soft", "matched"):
                path = ROOT / f"both/witness-{seed}-{name}.npz"
                assert hashlib.sha256(path.read_bytes()).hexdigest() == report[name]["witness_sha256"]
                with np.load(path, allow_pickle=False) as inputs:
                    z = dict(inputs)
                checked += check(data, z, name)
                orig = z["identity"][:, -1]
                ideal = z["optimal"][:, 0, 0]
                restore = z["native_optimal"][:, 0, 0]
                assert np.all(ideal >= restore) and np.all(restore <= orig)
                for group, minimum in SPLITS.items():
                    keep = z["sizes"] >= minimum
                    label = f"{name}_{seed}_{group}"
                    d = {}
                    for kind, values in [("max", ideal), ("restore", restore),
                                         ("rank8", z["realized"][:, 1, 8])]:
                        gaps = np.maximum(0, orig - values)[keep]
                        h = np.bincount(gaps)
                        d[kind + "_deficits"] = h.tolist()
                        d[kind + "_shortfall"] = int(gaps.sum())
                    d["minimum_novel_at_max"] = int((ideal - restore)[keep].sum())
                    d["initially_lost_images"] = int((orig > z["identity"][:, 0])[keep].sum())
                    d["at_least_one_restored"] = int((z["restored"][:, 1, -1] > 0)[keep].sum())
                    summary[label] = d
                if name != "soft":
                    continue
                w = z["sizes"] >= 6
                total = np.bincount(scene, z["sizes"]*w).astype(int)
                if "components" in columns:
                    assert np.array_equal(total, columns["components"])
                columns["components"] = total
                for kind, scores, expected in [
                    ("joint", ideal, report[name]["crowded"]["rank8"][0]["ceiling_pp"]),
                    ("restore", restore, report[name]["native_only"]["crowded"]["rank8"][0]["ceiling_pp"]),
                    ("rank8", z["realized"][:, 1, -1], report[name]["crowded"]["rank8"][-1]["actual_pp"]),
                    ("cap8", z["realized"][:, 0, -1], report[name]["crowded"]["cap8"][-1]["actual_pp"]),
                    ("anchors", z["identity"][:, 0], report[name]["crowded"]["cap8"][0]["actual_pp"]),
                ]:
                    columns[kind + seed] = np.bincount(scene, (scores - orig)*w).astype(int)
                    refs[kind + seed] = expected
    # Compute by indexing and summing, independently of the frequency-matrix implementation.
    arr = np.array(list(columns.values())).T
    rng = np.random.Generator(np.random.PCG64(42))
    samples = np.vstack([arr[rng.integers(2010, size=(100, 2010))].sum(axis=1) for _ in range(200)])
    assert samples.shape == (20000, 11) and np.all(samples[:, 0] > 0)
    for j, key in enumerate(columns):
        if j:
            intervals = np.quantile(100*samples[:, j]/samples[:, 0], [.025, .975, .0125, .9875])
            np.testing.assert_allclose(intervals, refs[key][1:], rtol=0, atol=1e-11)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(columns.keys())
    writer.writerows(samples)
    (ROOT / "pooled-draws.csv.gz").write_bytes(gzip.compress(buf.getvalue().encode(), mtime=0))
    result = dict(checked_witnesses=checked, draws=len(samples), checks=summary)
    (ROOT / "witness-audit.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    print("Checked", checked, "solutions and", len(samples), "pooled draws")
    for name in summary:
        if name.endswith("_crowded"):
            print(name, summary[name])


if __name__ == "__main__":
    main()
