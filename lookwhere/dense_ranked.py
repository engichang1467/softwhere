"""K72 score-placement experiment. Authenticate geometry controls and replay score ranks."""

import numpy as np

from . import dense_border as border
from .dense_audit import digest
from .dense_conditioning import READOUTS
from .dense_disruption import K, require_d2
from .dense_engine import _checksum
from .dense_hybrid import N, native, vacancies
from .dense_hybrid_run import confirmed, read_panel
from .dense_ownership import ROLES
from .dense_rank_fill import ARMS, RULE, fill, priorities


METHODS = border.METHODS + ("soft_rank8", "soft_sham8", "matched_rank8", "matched_sham8")
# Native column, score plane slice, first new column
PAIRS = ((0, slice(0, 4), 8), (3, slice(4, 5), 10))
RECEIPTS = {
    "s42": "5e01cb040c655cf8f372b8e6e52fcc0117b46a437c1eb85dbfe985986f3e7bfc",
    "b42": "886d6f6d740fc177b84379515b74030b7215081995d778c8d017c8705dd4c341",
    "s43": "7cb418a792248aeb213b7fba67d40e4153987d22c6b49f50980427fb02ce1345",
    "b43": "e7cd47e7f57bed6bcf6ff862d0efa8aac199daf8fc7659604a418588662f6643",
}


def profiles(seed, role):
    """Both selectors, real and shuffled, plus every historical control."""
    focus = ("soft_rank8", "soft_cap8", "matched_rank8", "grid")
    panels = (focus, ("soft_sham8", "matched_sham8", "soft_native", "matched_native"),
              focus, ("soft_gap8", "matched_gap8", "matched_cap8", "random_d2"))
    values = panels[ROLES.index(role)]
    offset = (1 if role == "same" else 0) + 2 * (seed - 42)
    return list(values[offset:] + values[:offset])


def reference(base, source, seed, role):
    """A shape-specific, immutable PR 47 reference, never a timed-run prediction."""
    label = "score" if role == "score" else "single"
    tag = ("s" if label == "score" else "b") + str(seed)
    root = base / f"pr47-k72-{tag}" / f"border-{seed}"
    cfg, report = confirmed(root)
    keys = source["ids"]
    if (_checksum(root / "complete.json") != RECEIPTS[tag] or cfg["seed"] != seed
            or cfg["role"] != label or cfg["sources"] != source["provenance"]
            or cfg["checkpoints"] != source["config"]["checkpoints"]
            or cfg["calibration_order"] != digest(keys) or cfg["preflight"]):
        raise ValueError("Wrong shape-matched border reference")
    panels, masks, pins = read_panel(root, cfg, keys, border.METHODS)
    units = [source["scenes"][k] for k in keys]
    if (pins != report["panels"] or cfg["scene_order_sha256"] != digest(sorted(units))
            or len(units) != 2019 or len(set(units)) != 2010):
        raise ValueError("Historical controls or scene grouping changed")
    return dict(panel=panels["shared"]["sites"].astype(np.int64), masks=masks,
                controls={name: panels[name]["counts"] for name in READOUTS}, units=units,
                clusters=cfg["clusters"], receipts={tag: RECEIPTS[tag]})


def panel(original, maps, keys, seed, valid):
    """Construct all four interventions from actual scores of the physical forward."""
    rows = np.repeat(original[:, :1], len(METHODS), axis=1)
    rows[:, :len(border.METHODS)] = original
    for i in np.flatnonzero(valid):
        for raw, (start, _, first) in zip(maps, PAIRS, strict=True):
            for j, arm in enumerate(ARMS):
                rows[i, first+j] = fill(original[i, start], raw[i], arm, keys[i], seed)
    return rows


def audit_panel(sites, keys, seed):
    """Check geometry without recomputing any model output during latency."""
    if sites.shape != (len(keys), len(METHODS), K):
        raise ValueError("Invalid ranked policy grid")
    border.audit_panel(sites[:, :len(border.METHODS)], keys, seed)
    require_d2(sites)
    for start, chan, first in PAIRS:
        slots = vacancies(chan.stop - chan.start, 8)
        original = sites[:, start]
        new = sites[:, first:first+2]
        fixed = np.delete(np.arange(K), slots)
        if (np.any(original[:, None, fixed] != new[:, :, fixed])
                or (original[:, None, None, :] == new[:, :, slots, None]).any()
                or np.any((border.depth(new) == 0).sum(-1)
                          > (border.depth(original) == 0).sum(-1, keepdims=True))):
            raise ValueError("Changed anchors, reused a native ID or exceeded ring allowance")


def _ranks(v):
    ordered = np.sort(v)
    return ordered.searchsorted(v, "left") + ordered.searchsorted(v, "right") - 1


def _audit_choices(layout, scores, key, seed):
    """Independent order statistics and distance updates, recording ties per choice."""
    ties = np.zeros((4, 8), dtype=np.int64)
    y, x = np.divmod(np.arange(N, dtype=np.int32), 37)
    rings = np.minimum.reduce([x, y, 36-x, 36-y])
    priority = priorities(key, seed)
    for start, chan, first in PAIRS:
        raw = scores[chan]
        chosen = layout[start]
        if not np.array_equal(native(raw), chosen):
            raise ValueError("Score shard does not reproduce the native selector")
        slots = [16, 17, 34, 35, 52, 53, 70, 71] if start == 0 else list(range(64, 72))
        fixed = np.delete(chosen, slots)
        initial = ((x[fixed, None] - x)**2 + (y[fixed, None] - y)**2).min(0)
        initial[chosen] = -1
        allowance = int(np.sum(rings[chosen[slots]] == 0))
        if not allowance:
            initial[rings == 0] = -1
        shuffled = raw.copy()
        for depth in range(19):
            ids = np.flatnonzero((initial >= 4) & (rings == depth))
            shuffled[:, ids] = raw[:, ids[np.argsort(priority[ids])]]
        for column, values in ((first, raw), (first+1, shuffled)):
            dist, limit = initial.copy(), allowance
            for step, slot in enumerate(slots):
                ids = np.flatnonzero(dist >= 4)
                score = values[step // 2 if start == 0 else 0, ids]
                utility = _ranks(dist[ids]) + _ranks(score)
                top = ids[utility == utility.max()]
                ties[column-8, step] = len(top) > 1
                expected = top[dist[top].argmax()]
                if layout[column, slot] != expected:
                    raise ValueError("Score ranking, ordering or tie break changed")
                np.minimum(dist, (x-x[expected])**2 + (y-y[expected])**2, out=dist)
                if rings[expected] == 0:
                    limit -= 1
                    if not limit:
                        dist[rings == 0] = -1
    return ties


def verify_cells(root, panels, masks, source, ref, info):
    """Bind private host scores, original controls and reconstructed fills to the report."""
    keys = source["ids"][:info["eval_count"]]
    n, width = len(keys), len(border.METHODS)
    sites = panels["shared"]["sites"]
    if (n not in (259, 2019) or info["selection_rule"] != RULE
            or not np.array_equal(sites[:, :width], ref["panel"][:n])
            or not np.array_equal(masks[:, :width], ref["masks"][:n])):
        raise ValueError("Changed historical layouts or masks")
    audit_panel(sites, keys, info["seed"])
    for name in READOUTS:
        block = panels[name]
        if (block["ids"].tolist() != keys or not np.array_equal(block["sites"], sites)
                or not np.array_equal(block["counts"][:, :width], ref["controls"][name][:n])):
            raise ValueError("Changed historical masks, outputs or recipients")
    ties = np.zeros((4, 8), dtype=np.int64)
    hashes = []
    for rank in range(4):
        path = root / f"maps-{rank}.npz"
        rows = [i for i in range(n) if (i // 8) % 4 == rank]
        hashes.append(_checksum(path))
        with np.load(path, allow_pickle=False) as archive:
            scores = archive["maps"]
            if (str(archive["identity"]) != digest(info) or int(archive["rank"]) != rank
                    or archive["ids"].tolist() != [keys[i] for i in rows]
                    or scores.shape != (len(rows), 5, N) or scores.dtype != np.float32
                    or not np.isfinite(scores).all()):
                raise ValueError("Invalid private score receipt")
            for i, maps in zip(rows, scores, strict=True):
                ties += _audit_choices(sites[i], maps, keys[i], info["seed"])
    return dict(map_shards=hashes, ties_by_step=dict(zip(METHODS[width:], ties.tolist(), strict=True)))
