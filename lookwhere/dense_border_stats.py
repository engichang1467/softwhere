"""Prespecified differences, migration checks and decision rules for the K72 border study."""

import hashlib
import io

import numpy as np

from .dense_border import METHODS, PAIRS, binding, depth
from .dense_hybrid import _D2, vacancies


EXTERNAL = ("matched_native", "matched_gap8", "matched_cap8", "grid")
CANDIDATES = ("soft_cap8", "matched_cap8")


def contrasts(values):
    out = {f"{m}-{ref}": values[m] - values[ref]
           for m in CANDIDATES for ref in METHODS if ref != m}
    for prefix in ("soft", "matched"):
        out[f"{prefix}_gap8-{prefix}_native"] = values[f"{prefix}_gap8"] - values[f"{prefix}_native"]
    out["interaction"] = out["soft_cap8-soft_gap8"] - out["matched_cap8-matched_gap8"]
    return out


def occupancy(sites):
    rings = np.bincount(depth(sites).ravel(), minlength=19)
    row, col = np.divmod(sites, 37)
    corners = np.isin(row, [0, 36]) & np.isin(col, [0, 36])
    return dict(rings=rings.tolist(), corners=int(corners.sum()),
                cumulative_pct=(100 * np.cumsum(rings[:3]) / sites.size).tolist())


def geometry(sites, *, methods=METHODS):
    """Nearest and fifth-nearest distances from all cell centers, in grid units."""
    if (tuple(methods[:len(METHODS)]) != METHODS or sites.ndim != 3
            or sites.shape[1:] != (len(methods), 72) or not len(sites)):
        raise ValueError("Expected a complete K72 panel")
    result = {"all": {}, "replacements": {}}
    for j, name in enumerate(methods):
        row = sites[:, j]
        sums = np.zeros(2)
        for i in range(0, len(row), 32):
            block = _D2[row[i:i+32]]
            block.partition([0, 4], axis=1)
            sums += np.sqrt(block[:, [0, 4]].astype(np.float64)).sum((0, 2))
        d1, d5 = sums / (len(row) * 37**2)
        result["all"][name] = dict(**occupancy(row), nearest=float(d1), fifth=float(d5))
    for start, maps in PAIRS:
        name = METHODS[start].split("_")[0]
        slots = vacancies(maps, 8)
        native, free, capped = (sites[:, start+i, slots] for i in range(3))
        bound = binding(sites, start, maps)
        # A slot mismatch need not be a different set. Count each new site once.
        new = ~(capped[:, :, None] == free[:, None, :]).any(2)
        gone = ~(free[:, :, None] == capped[:, None, :]).any(2)
        counts = np.bincount((depth(native) == 0).sum(1), minlength=9)
        result["replacements"][name] = dict(
            binding=int(bound.sum()), allowance=counts.tolist(), changed_slots=int((free != capped).sum()),
            changed_sites=int(new.sum()), changed_sets=int(new.any(1).sum()), images=len(bound),
            displaced_rings=np.bincount(depth(free[gone]), minlength=19).tolist(),
            admitted_rings=np.bincount(depth(capped[new]), minlength=19).tolist(),
            removed=occupancy(native), unrestricted=occupancy(free), capped=occupancy(capped))
    return result


def decide(study):
    q = study["score"]
    delta = q["shared"]["delta_pp"]

    def lower(d, ref):
        return round(d[f"soft_cap8-{ref}"][1], 12)

    checks = dict(improves_native=lower(delta, "soft_native") > 0,
                  improves_random=lower(delta, "random_d2") > 0,
                  retains_gap=lower(delta, "soft_gap8") >= -.50)
    for ref in EXTERNAL:
        checks[f"quality_{ref}"] = lower(delta, ref) > .50
    for group in ("eligible", "crowded"):
        recall = q["components"][group]["any_hit"]["delta_pp"]
        checks[group + "_native"] = lower(recall, "soft_native") >= -.50
        checks[group + "_recovery"] = lower(recall, "soft_gap8") > 0
    for role in ("same", "rotate"):
        for ref in EXTERNAL:
            checks[f"{role}_{ref}"] = bool(study[role]["latency"][f"soft_cap8-{ref}"]["screen"])
    checks["b1_exact"] = (set(study["repeat"]) == set(METHODS) and
                          all(study[s]["exact"] for s in ("same", "rotate")) and
                          all(v["sites"] == v["stamps"] == v["counts"] == 0
                              for v in study["repeat"].values()))
    checks["all_pass"] = all(checks.values())
    return checks


def verify_chronology(args, seeds):
    """Verify cross-session order on the same host from the already hashed timing blocks.

    read_blocks checks every block within a session. Reopen only the two
    boundaries here and bind each to the digest used to compute latency.
    """
    previous = -1
    for seed, role in (("42", "same"), ("42", "rotate"), ("43", "rotate"), ("43", "same")):
        folder = getattr(args, role + seed)
        hashes = seeds[seed][role]["blocks"]
        if len(hashes) != 32:
            raise ValueError("Expected 32 timing blocks per session")
        edges = []
        for slot, field in ((0, "begin_ns"), (31, "end_ns")):
            raw = (folder / f"block-{slot}.npz").read_bytes()
            if hashlib.sha256(raw).hexdigest() != hashes[slot]:
                raise ValueError("Timing block changed since replay verification")
            with np.load(io.BytesIO(raw), allow_pickle=False) as block:
                edges.append(int(block[field]))
        begin, end = edges
        if not previous < begin < end:
            raise ValueError(f"Overlapping or out-of-order K72 session at {role}{seed}")
        previous = end


def conclusion(seeds):
    if set(seeds) != {"42", "43"} or seeds["42"]["scene_order"] != seeds["43"]["scene_order"]:
        raise ValueError("Expected matched calibration scenes from both seeds")
    return all(study["checks"]["all_pass"] for study in seeds.values())


if __name__ == "__main__":
    from .dense_ownership_stats import main

    main(study_name="border")
