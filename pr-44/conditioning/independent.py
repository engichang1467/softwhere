"""Reproduce all 60 intervals from rank files using a second implementation."""
from collections import Counter, defaultdict
from hashlib import blake2b
from pathlib import Path
import json
import sys

import numpy as np
from scipy.sparse import csc_matrix
from lookwhere.dense_overlap import load_overlap


def reconstruct(scenes, seed):
    def key(role, word):
        return blake2b(f"{seed}:{role}:{word}".encode(), digest_size=16).digest()

    ordered = sorted(scenes, key=lambda x: (key("train", x), x))
    shuffled = sorted(ordered, key=lambda x: key("donor", scenes[x]))
    # The odd item replaces the second member of the first admissible pair.
    assert len(shuffled) == 2019
    other = {}
    for a, b in zip(shuffled[:1009], shuffled[1009:-1], strict=True):
        other[a], other[b] = b, a
    z = shuffled[-1]
    x = next(a for a in shuffled[:-1] if scenes[z] not in (scenes[a], scenes[other[a]]))
    other[z], other[x] = other[x], z
    assert set(other) == set(scenes) == set(other.values())
    graph = defaultdict(set)
    reps = {}
    for x, y in other.items():
        assert scenes[x] != scenes[y]
        for neighbor in (y, reps.setdefault(scenes[x], x)):
            graph[x].add(neighbor)
            graph[neighbor].add(x)
    seen = set()
    groups = []
    for root in sorted(graph):
        if root in seen:
            continue
        pending = [root]
        found = []
        while pending:
            v = pending.pop()
            if v not in seen:
                seen.add(v)
                found.append(v)
                pending.extend(graph[v])
        groups.append(found)
    return other, groups


def read_individuals(seed, kind, donor):
    root = Path("personal") / f"pr44-r{kind}{seed}" / f"pilot-{seed}"
    raw, sites = {}, {}
    for i in range(4):
        with np.load(root / f"k72-rank{i}.npz", allow_pickle=False) as shard:
            names = shard["methods"].tolist()
            columns = []
            for prefix in ("", "common_", "raw_"):
                s = prefix + f"t2{seed}_d2"
                l = prefix + ("lookwhere_d2" if prefix else "lookwhere_nms")
                columns += [names.index(m) for m in (s, l, s+"_reassigned", l+"_reassigned")]
            for x, row, indices in zip(shard["ids"], shard["counts"][:, columns],
                                       shard["sites"][:, columns], strict=True):
                assert x not in raw
                raw[x] = row.astype("float64").reshape(3, 4, 2, 150)
                sites[x] = indices.reshape(3, 4, 72)
    assert set(donor) == set(raw)
    for x, y in donor.items():
        assert np.array_equal(sites[x][:, 2:], sites[y][:, :2])
    return raw, sites


def quantities(pooled):
    units = pooled.reshape(-1, 2, 3, 4, 2, 150)
    inter, union = units[..., 0, :], units[..., 1, :]
    scores = np.nanmean(np.divide(100 * inter, union, out=np.full_like(union, np.nan), where=union!=0), axis=-1)
    s, l, sd, ld = np.moveaxis(scores, -1, 0)
    return np.stack([s-l, sd-ld, (s-l)-(sd-ld), l-ld, s-sd], axis=-1), scores


def check(result, seed):
    scenes = {r["id"]:r["group_id"] for r in load_overlap(Path("personal/ade-neighbors"))["train"]
              if r["partition"] == "calibration"}
    donor, components = reconstruct(scenes, seed)
    assert dict(Counter(str(len(c)) for c in components)) == result["clusters"]["component_sizes"]
    fast, a = read_individuals(seed, "fast", donor)
    dense, b = read_individuals(seed, "dense", donor)
    assert all(np.array_equal(a[x], b[x]) for x in a)
    for j, f in enumerate(["native", "common", "raw"]):
        for i, m in enumerate(result["policies"][f]):
            counts = [len(set(y[j,i]) & set(y[j,i+2])) for y in a.values()]
            assert np.mean(counts) == result["layout"][m]["mean_shared_sites"]
    table = np.array([np.sum([[fast[x], dense[x]] for x in group], axis=0) for group in components])
    point, scores = quantities(table.sum(axis=0))
    n = len(components)
    weights_table = csc_matrix(table.reshape(n, -1))
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(200):
        weights = np.array([np.bincount(g, minlength=n) for g in rng.integers(n,size=(100,n))],dtype=float)
        draws.append(quantities(weights @ weights_table)[0])
    limits = np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0)
    errors = []
    for i, name in enumerate(["shared","dense"]):
        for j, f in enumerate(["native","common","raw"]):
            v = result["results"][name][f]
            for k, m in enumerate(["soft_own","matched_own","soft_donor","matched_donor"]):
                errors.append(abs(scores[0,i,j,k]-v["miou_pct"][m]))
            for k, m in enumerate(["own_gap","donor_gap","interaction","matched_gain","soft_gain"]):
                actual = np.array([point[0,i,j,k], *limits[:,i,j,k]])
                saved = np.array([v["contrasts_pp"][m][col] for col in ["gain_pp","ci_low_pp","ci_high_pp"]])
                errors.extend(abs(actual - saved))
    assert len(errors)==114 and np.isfinite(errors).all() and max(errors)<1e-9
    print(seed, "components", n, "verified",len(errors),"max discrepancy",max(errors),flush=True)
    return dict(seed=seed, units=n, draws=20000, score_count=24, contrast_count=30,
                compared_values=len(errors), max_abs_error=float(max(errors)))


if __name__ == "__main__":
    evidence = json.loads(Path(sys.argv[1]).read_bytes())
    rows = [check(evidence["seeds"][str(s)],s) for s in [42,43]]
    with Path(sys.argv[2]).open("x") as f:
        json.dump(rows,f,indent=2)
        f.write("\n")
