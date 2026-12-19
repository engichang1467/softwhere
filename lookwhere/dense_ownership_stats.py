"""Rebuild the paired K72 ownership study from eight authenticated full runs."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from .dense_audit import digest, write_json
from .dense_batches import train_order
from .dense_conditioning import READOUTS
from .dense_engine import _checksum
from .dense_hybrid import METHODS
from .dense_hybrid_run import confirmed
from .dense_hybrid_stats import block_stats
from .dense_overlap import load_overlap
from .dense_ownership import CELLS, OWN, ROLES, reference, session
from .dense_ownership_run import (REPLAY, bind_single, collect_score, collect_timing, device_ids,
                                  profile_receipt, settings)
from .dense_parity import _read
from .dense_pilot import pilot_splits
from .dense_protocol import load_splits, verify_local_files
from .dense_shift_inputs import archived
from .dense_shift_stats import component_rates
from .dense_stats import _bootstrap_scores, _group_totals, _score


def contrasts(values):
    """Input and output may be scalars or aligned vectors of bootstrap draws."""
    result = {}
    for m in ("soft", "matched"):
        for geometry in ("native", "gap8"):
            name = f"{m}_{geometry}"
            result[name + "_ownership"] = values[name + "_own"] - values[name + "_donor"]
        for origin in ("own", "donor"):
            result[f"{m}_{origin}_gain"] = values[f"{m}_gap8_{origin}"] - values[f"{m}_native_{origin}"]
        result[m + "_interaction"] = result[m + "_own_gain"] - result[m + "_donor_gain"]
    result["differential"] = result["soft_interaction"] - result["matched_interaction"]
    return result


def paired(rows, groups, *, draws=20_000, cells=CELLS, differences=contrasts, canonical=False,
           adjusted=()):
    """Identical component order and RNG across shapes, probes, gains and recall."""
    if (rows.ndim != 4 or rows.shape[1:3] != (len(cells), 2) or rows.dtype.kind not in "iu"
            or np.any(rows < 0) or np.any(rows[:, :, 0] > rows[:, :, 1])
            or not rows[:, :, 1].sum((0, 2)).all() or draws < 1):
        raise ValueError("Invalid counts or sampling budget")
    if canonical:
        # Probe and inference order follow the archive. Only the bootstrap axis
        # is canonicalized so one RNG stream selects the same scenes in both seeds.
        order = np.argsort(groups, kind="stable")
        rows, groups = rows[order], np.asarray(groups)[order]
    pooled = _group_totals(rows, groups)
    estimates = _score(pooled.sum(axis=0))
    samples = _bootstrap_scores(pooled, draws, 42, 64)
    if not np.isfinite(samples).all():
        raise ValueError("Undefined bootstrap result")
    values = dict(zip(cells, (100 * np.vstack([estimates, samples])).T, strict=True))

    def intervals(series):
        return {k: [float(v[0]), *np.quantile(v[1:], [.025, .975]).tolist()] for k, v in series.items()}

    diff = differences(values)
    result = dict(percent=intervals(values), delta_pp=intervals(diff))
    if adjusted:
        # Four prespecified comparisons across two shared-population seeds.
        result["adjusted_pp"] = {k: [float(diff[k][0]), *np.quantile(
            diff[k][1:], [.025/4, 1-.025/4]).tolist()] for k in adjusted}
    return result


def negative_control(panel, units):
    """Every linked-component draw must cancel any layout-only statistic exactly."""
    if panel.shape != (len(units), 8, 72):
        raise ValueError("Malformed geometry panel")
    buckets = {}
    for i, label in enumerate(units):
        buckets.setdefault(label, []).append(i)
    for rows in buckets.values():
        # Compare complete ordered tuples, including multiplicity, for every cell.
        for j in range(0, len(CELLS), 2):
            if sorted(map(tuple, panel[rows, j])) != sorted(map(tuple, panel[rows, j+1])):
                raise ValueError("Ownership changed the within-group layout multiset")
    return len(buckets)


def disruption(panel):
    """Symmetric closest-site distance in lattice units. Images have equal weight."""
    result = {}
    for j, name in enumerate(OWN):
        rows = []
        for chunk in np.array_split(panel, min(128, len(panel))):
            a, b = chunk[:, 2*j, :, None].astype(float), chunk[:, 2*j+1, None, :].astype(float)
            d = np.hypot(a//37 - b//37, a % 37 - b % 37)
            count = (a == b).sum((1, 2))
            distance = (d.min(1).mean(1) + d.min(2).mean(1)) / 2
            rows.append(np.column_stack((count, distance)))
        overlap, offset = np.vstack(rows).T
        result[name] = dict(shared=float(overlap.mean()), distance=float(offset.mean()),
                            shared_p10_p50_p90=np.percentile(overlap, [10, 50, 90]).tolist(),
                            distance_p10_p50_p90=np.percentile(offset, [10, 50, 90]).tolist())
    return result


def align(a, b):
    """Express session B in session A's block order and require changed chips."""
    if len(a["blocks"]) != len(b["blocks"]) or a["warm"] != b["warm"] or a["seed"] != b["seed"]:
        raise ValueError("Incompatible sessions")
    mapping = {tuple(block["keys"]): j for j, block in enumerate(b["blocks"])}
    indices = []
    for i, block in enumerate(a["blocks"]):
        j = mapping.get(tuple(block["keys"]))
        if (j is None or j != (i+1) % len(a["blocks"]) or block["rank"] != i % 4
                or b["blocks"][j] != dict(block, rank=(i+1) % 4)):
            raise ValueError("Different block, owner or order")
        indices.append(j)
    return indices


def verify_rotation(plans, runs):
    """Authenticate physical devices by PCI address before a cross-chip claim."""
    a, b = (device_ids(runs[name]["chips"]) for name in ("same", "rotate"))
    order = align(*plans)
    if a != b or any(b[j % 4] != a[(i + 1) % 4] for i, j in enumerate(order)):
        raise ValueError("Physical chip assignment changed or rotation failed")
    return len(order)


def compare_sessions(roots, plans, blocks, *, methods=METHODS):
    order = align(*plans)
    checks = {m: {k: 0 for k in ("sites", "stamps", "counts")} for m in methods}
    for i, j in enumerate(order):
        with np.load(roots[0] / f"block-{i}.npz", allow_pickle=False) as a, \
                np.load(roots[1] / f"block-{j}.npz", allow_pickle=False) as b:
            for key in ("sites", "stamps", "counts"):
                left, right = a[key], b[key]
                n = (left != right).reshape(*left.shape[:2], -1).any(2).sum(0)
                for name, count in zip(methods, n, strict=True):
                    checks[name][key] += int(count)
    first, second = blocks[0]["times_ns"], blocks[1]["times_ns"][order]
    ratio = np.median(second, axis=1) / np.median(first, axis=1)
    for j, m in enumerate(methods):
        checks[m]["median_rotated_ratio"] = float(np.median(ratio[:, j]))
    return checks


def decide(study):
    q = study["score"]
    deltas = q["shared"]["delta_pp"]
    return dict(own_specific=round(deltas["soft_interaction"][1], 12) > 0,
                differential=round(deltas["differential"][1], 12) > 0,
                **{name: round(q["components"][name]["any_hit"]["delta_pp"]["soft_own_gain"][1], 12) >= -.50
                   for name in ("eligible", "crowded")},
                b1_exact=(all(study[s]["exact"] for s in ("same", "rotate")) and
                          all(v["sites"] == v["stamps"] == v["counts"] == 0
                              for v in study["repeat"].values())))


def analyze(seed, args, *, study_name="ownership"):
    if study_name == "ranked":
        from . import dense_ranked_stats as stats
    else:
        from . import dense_border_stats as stats

    policy = REPLAY.get(study_name)
    prepare = policy.reference if policy else reference
    methods = policy.METHODS if policy else METHODS
    cells = methods if policy else CELLS
    summarize = paired
    timing = block_stats
    if policy:
        adjusted = stats.PRIMARY if study_name == "ranked" else ()
        summarize = partial(paired, cells=cells, differences=stats.contrasts, canonical=True,
                            adjusted=adjusted)
        timing = partial(block_stats, methods=methods, candidates=stats.CANDIDATES)

    def components(sites, records, units):
        tracker = stats.Recovery(len(records)) if study_name == "ranked" else None
        return component_rates(sites, records, units, summarize=summarize,
                               track_cap=study_name == "border", tracker=tracker)

    base = args.archives
    groups = load_overlap(args.groups, audit=args.audit)
    probes = tuple(base / f"pr44-r{s}{seed}" / f"pilot-{seed}" for s in ("fast", "dense"))
    source = archived(probes, args.manifest, groups, seed, include_donors=True)
    train, _, _ = load_splits(args.root, args.audit, smoke=False, train_only=True)
    train, evaluation, _ = pilot_splits(train, groups, seed)
    keys = [r.id for r in evaluation]
    if (keys != source["ids"] or len(set(keys)) != 2019 or len(train) != 18176
            or digest([r.id for r in train_order(train, seed)]) != source["config"]["training_order_sha256"]):
        raise ValueError("Unexpected data partition")
    verify_local_files(evaluation, _read(args.audit / "manifest.json"), 0, 1)
    study = dict(seed=seed, images=len(keys), runs={}, donor_sha256=source["donor_sha256"],
                 probes=source["provenance"], checkpoints=source["config"]["checkpoints"])
    timing_roots, plans, blocks = [], [], []
    for role in ROLES:
        if role in ("score", "single"):
            ref = prepare(base, source, seed, role)
        elif policy and role == "same":
            bind_single(getattr(args, f"single{seed}"), source, ref, seed, args.commit, False,
                        study=study_name)
        root = getattr(args, f"{role}{seed}")
        plan = session(keys, source["scenes"], seed, False, role == "rotate", policies=methods)
        info = settings(source, ref, plan, seed, role, args.commit, False, study=study_name)
        cfg, report = confirmed(root)
        if cfg != info or _read(root / "schedule.json") != plan:
            raise ValueError("Unregistered configuration or recipient schedule")
        proof = profile_receipt(root, info["profile_by_rank"])
        if (proof != _read(root / "profiles.json")
                or _read(root / "complete.json")["profiles_sha256"] != digest(proof)):
            raise ValueError("XProf traces changed")
        study["runs"][role] = dict(chips=report["chips"], profiles_sha256=digest(proof),
                                   url=_read(root / "metrics.json")["wandb_url"],
                                   schedule=digest(plan), receipt=_checksum(root / "complete.json"))
        if role in ("score", "single"):
            rebuilt, panels, masks = collect_score(root, source, ref, info)
            sites = panels["shared"]["sites"]
            study["clusters"] = ref["clusters"]
            units = ref["units"]
            if policy:
                if units != [source["scenes"][k] for k in keys] or len(set(units)) != 2010:
                    raise ValueError("Wrong scene grouping")
                study["scene_order"] = digest(sorted(units))
            result = dict(score=report["metrics"], panels=report["panels"])
            if policy:
                result["geometry"] = stats.geometry(sites)
                if "selection" in report:
                    result["selection"] = report["selection"]
            else:
                result.update(geometry=disruption(sites), equal_geometry_units=negative_control(sites, units))
            for arm in READOUTS:
                rows = panels[arm]["counts"]
                if (rows.sum((0, 2, 3)) != 2 * 488_668_796).any():
                    raise ValueError("Wrong valid pixel population")
                result[arm] = summarize(rows, units)
            if role == "score":
                base_masks, base_sites, base_components = masks, sites, components(sites, evaluation, units)
                result["components"] = base_components
            else:
                same = np.array_equal(sites, base_sites)
                result["components"] = base_components if same else components(sites, evaluation, units)
                study["shape"] = {m: dict(masks=int((base_masks[:, j] != masks[:, j]).sum()),
                                          layouts=int((base_sites[:, j] != sites[:, j]).any(1).sum()))
                                  for j, m in enumerate(cells)}
        else:
            rebuilt, b = collect_timing(root, source, ref, plan, study=study_name)
            timing_roots.append(root)
            plans.append(plan)
            blocks.append(b)
            result = dict(timing=rebuilt["timing"], exact=bool(rebuilt["metrics"]["audit/exact"]),
                          latency=timing(b["times_ns"]), blocks=b["hashes"])
        if rebuilt != report:
            raise ValueError("Run does not match authenticated raw measurements")
        study[role] = result
    study["rotated_blocks"] = verify_rotation(plans, study["runs"])
    study["repeat"] = compare_sessions(timing_roots, plans, blocks, methods=methods)
    study["checks"] = stats.decide(study) if policy else decide(study)
    return study


def main(*, study_name="ownership"):
    p = argparse.ArgumentParser(description=f"Rebuild the K72 {study_name} study", allow_abbrev=False)
    p.add_argument("--commit", required=True)
    p.add_argument("--output", type=Path, required=True)
    for role in ROLES:
        for seed in (42, 43):
            p.add_argument(f"--{role}{seed}", type=Path, required=True)
    p.add_argument("--archives", type=Path, default=Path("personal"))
    p.add_argument("--root", type=Path, default=Path("personal/dense-data"))
    p.add_argument("--audit", type=Path, default=Path("personal/ade-audit"))
    p.add_argument("--groups", type=Path, default=Path("personal/ade-neighbors"))
    p.add_argument("--manifest", type=Path, default=Path("personal/readout44/release/quality.json"))
    args = p.parse_args()
    if len(args.commit) != 40 or any(c not in "0123456789abcdef" for c in args.commit) or args.output.exists():
        p.error("Expected the full tested Git SHA and a fresh output path")
    seeds = {str(s): analyze(s, args, study_name=study_name) for s in (42, 43)}
    if len({x["url"] for s in seeds.values() for x in s["runs"].values()}) != 8:
        raise ValueError("Run identities must be distinct")
    output = dict(commit=args.commit, draws=20_000, rng=42, seeds=seeds)
    if study_name in REPLAY:
        from .dense_border_stats import conclusion, verify_chronology

        verify_chronology(args, seeds)
        output["both_seeds_pass"] = conclusion(seeds)
    write_json(args.output, output)


if __name__ == "__main__":
    main()
