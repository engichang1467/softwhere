"""Post-hoc linkage of the SAME held-in components across two PR55 arms and seeds.

Resample whole linked scenes on the common panel. Keep training seeds fixed.
All match rates are descriptive, including the conditional expectation below.
"""

import numpy as np

from panel import align, require

PAIRS = (
    ("live_replay", "live_exchange"), ("replay", "exchange"),
    ("live_replay", "replay"), ("live_exchange", "exchange"),
    ("live_replay", "frozen"), ("live_exchange", "frozen"),
    ("control", "frozen"), ("live_replay", "control"),
    ("live_replay", "lookwhere"), ("live_replay", "grid"),
)
SIZE_GROUPS = ("all", "3-5", "6-12", "13-25")


def components(labels, targets):
    """Flatten components per recipient, preserving empty and noncrowded rows."""
    require(labels.ndim == 2 and labels.shape == (len(targets), 37**2)
            and labels.dtype.kind == "i" and labels.min() >= -1
            and targets.dtype.kind in "iu" and np.all(targets >= 0)
            and np.array_equal(labels.max(axis=1) + 1, targets), "Invalid identities")
    starts = targets.cumsum(dtype=np.int64) - targets.astype(np.int64)
    valid = labels >= 0
    address = np.where(valid, starts[:, None] + labels, -1)
    sizes = np.bincount(address[valid], minlength=int(targets.sum()))
    require((sizes >= 3).all() and (sizes <= 25).all(), "Invalid component area")
    return address, sizes, np.repeat(np.arange(len(targets)), targets.astype(int))


def covered(address, image, sites, expected):
    n = len(expected)
    require(sites.shape == (n, 72) and sites.dtype.kind in "iu"
            and (sites >= 0).all() and (sites < 1369).all()
            and not (np.diff(np.sort(sites, axis=1), axis=1) == 0).any(), "Invalid pick set")
    picked = np.take_along_axis(address, sites, axis=1)
    seen = np.zeros(len(image), dtype=bool)
    seen[picked[picked >= 0]] = True
    require(np.array_equal(np.bincount(image[seen], minlength=n), expected),
            "Hit identity audit failed")
    return seen


def linked_changes(follow, reference, image, size):
    """Compare gain/loss across two seeds, conditional on both reference statuses.

    Uniformly permuting which components change in seed 43 within each image,
    area bin and pair of reference statuses gives E[both] = n42*n43/group_size.
    Singleton strata have no scope for permutation and contribute zero excess.
    Intervals resample exchangeable scenes, preserving all observations in each
    scene and conditioning on fixed fitted seeds. They are not permutation tests.
    """
    n = len(image)
    require(follow.shape == reference.shape == (n, 2)
            and follow.dtype == reference.dtype == bool and size.shape == (n,)
            and n > 0 and np.all(image >= 0) and np.isin(size, (0, 1, 2)).all(),
            "Unpaired component outcomes")
    delta = follow.astype(int) - reference.astype(int)
    matrix = np.bincount((delta[:, 0]+1)*3 + delta[:, 1]+1, minlength=9).reshape(3, 3)
    code = (image * 3 + size) * 4 + 2 * reference[:, 0] + reference[:, 1]
    group, inverse, total = np.unique(code, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    info, terms = {}, []
    for sign, key in ((1, "gain"), (-1, "loss")):
        a, b = (delta == sign).T
        counts_a = np.bincount(inverse[a], minlength=len(group))
        counts_b = np.bincount(inverse[b], minlength=len(group))
        expected = a * (counts_b / total)[inverse]
        both = a & b
        variable = (np.minimum(counts_a, counts_b)
                    > np.maximum(0, counts_a + counts_b - total))
        info[key] = dict(seed42=int(a.sum()), seed43=int(b.sum()), common=int(both.sum()),
                         union=int((a | b).sum()), conditional_expected=float(expected.sum()),
                         variable_groups=int(variable.sum()), variable_components=int(total[variable].sum()),
                         common_in_variable_groups=int(both[variable[inverse]].sum()),
                         minimum_common=int(np.maximum(0, counts_a + counts_b - total).sum()),
                         maximum_common=int(np.minimum(counts_a, counts_b).sum()))
        terms.append(both.astype(float) - expected)
    return dict(table=matrix.tolist(), **info), np.column_stack((delta, *terms))


def weights(groups, draws=20_000):
    rng = np.random.Generator(np.random.PCG64(42))
    for start in range(0, draws, 128):
        n = min(draws - start, 128)
        ids = rng.integers(groups, size=(n, groups)) + groups * np.arange(n)[:, None]
        yield np.bincount(ids.ravel(), minlength=n*groups).reshape(n, groups).astype(float)


def interval(point, sample):
    require(np.isfinite(sample).all() and np.isfinite(point), "Nonfinite estimate")
    low, high = np.quantile(sample, [.025, .975])
    return {"estimate": float(point), "low": float(low), "high": float(high)}


def summarize(scene, strata, values, draws=20_000):
    """Rows include noncrowded scenes with zero contribution to all ratios."""
    index, scene_for_component = scene
    names = ("seed42_pp", "seed43_pp", "excess_common_gain_pp", "excess_common_loss_pp")
    require(values.ndim == 2 and values.shape[0] == len(strata)
            and values.shape[1] % len(names) == 0, "Missing contrasts")
    pooled = np.zeros((index, len(SIZE_GROUPS), 1 + values.shape[1]))
    features = np.column_stack((np.ones(len(strata)), values))
    np.add.at(pooled[:, 0], scene_for_component, features)
    np.add.at(pooled, (scene_for_component, strata + 1), features)
    totals = pooled.sum(axis=0)
    require(np.allclose(totals[0], totals[1:].sum(axis=0), atol=1e-9), "Strata mismatch")

    def percent(a):
        require(np.all(a[..., 0] > 0), "Empty pooled component stratum")
        return 100. * a[..., 1:] / a[..., :1]

    ref = percent(totals)
    flat = pooled.reshape(index, -1)
    boot = np.empty((draws, *ref.shape))
    for i, w in enumerate(weights(index, draws)):
        boot[128*i:128*i+len(w)] = percent((w @ flat).reshape(len(w), *pooled.shape[1:]))
    return [
        {label: dict(components=int(totals[j, 0]), **{
            key: interval(ref[j, col+k], boot[:, j, col+k]) for k, key in enumerate(names)
        }) for j, label in enumerate(SIZE_GROUPS)}
        for col in range(0, values.shape[1], len(names))
    ]


def analyze(a, b):
    perm = align(a, b)
    targets = a.arms["frozen"]["targets"]
    address, sizes, image = components(a.labels, targets)
    crowded = targets[image] >= 6
    members = image[crowded]
    area = np.digitize(sizes[crowded], [6, 13])
    scene, group = np.unique(a.scenes, return_inverse=True)
    require(len(scene) == 2010 and len(members) == 8489 and len(np.unique(members)) == 810,
            "Unexpected crowded set")
    seen = {}
    for fixed in ("grid", "lookwhere"):
        require(np.array_equal(a.arms[fixed]["sites"], b.arms[fixed]["sites"][perm]),
                "Frozen spatial control changed between seeds")
    for arm, x in a.arms.items():
        y = b.arms[arm]
        require(np.array_equal(x["targets"], targets)
                and np.array_equal(y["targets"][perm], targets), "Unpaired target counts")
        seen[arm] = np.column_stack((
            covered(address, image, x["sites"], x["hits"]),
            covered(address, image, y["sites"][perm], y["hits"][perm])
        ))[crowded]

    result, terms = {}, []
    for lhs, rhs in PAIRS:
        key = lhs + "-" + rhs
        result[key], values = linked_changes(seen[lhs], seen[rhs], members, area)
        terms.append(values)
    stats = summarize((len(scene), group[members]), area, np.column_stack(terms))
    for key, by_size in zip(result, stats, strict=True):
        result[key]["paired"] = by_size
        for seed, panel in zip((42, 43), (a, b), strict=True):
            if key in panel.published["contrasts"]:
                prior = panel.published["contrasts"][key]["crowded_recall"]
                now = by_size["all"][f"seed{seed}_pp"]
                require(max(abs(now[k] - prior["delta" if k == "estimate" else k])
                            for k in now) < 1e-9, "Different paired scene draws")
    return result
