"""Authenticated paired analysis of K=72 hybrid score and latency studies."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .dense_audit import digest, write_json
from .dense_batches import train_order
from .dense_conditioning import READOUTS
from .dense_disruption import NAMES
from .dense_engine import _checksum
from .dense_hybrid import METHODS
from .dense_hybrid_latency import read_blocks, schedule, summarize_timing
from .dense_hybrid_run import PROFILE, config, confirmed, merge
from .dense_overlap import load_overlap
from .dense_parity import _read
from .dense_pilot import pilot_splits
from .dense_protocol import load_splits, verify_local_files
from .dense_shift_inputs import archived
from .dense_shift_stats import component_rates, validate_run
from .dense_stats import _bootstrap_scores, _group_totals, _score, paired_latency


REFERENCE = "af127332a88a77dc707c2bc186b25fa7fb721c0b"
EXTERNAL = ("matched_native", "matched_gap8", "grid")
INTERNAL = ("soft_native", "soft_rand8", "random_d2")
LABELS = (*METHODS, "soft_mild", "matched_mild")


def contrasts(values):
    result = {}
    for source, other in (("soft", "matched"), ("matched", "soft")):
        for n in (4, 8):
            name = f"{source}_gap{n}"
            for ref in (source + "_native", f"{source}_rand{n}", f"{other}_gap{n}",
                        other + "_native", "grid", "random_d2", source + "_mild"):
                result[f"{name}-{ref}"] = values[name] - values[ref]
    for n in (4, 8):
        result[f"interaction{n}"] = (result[f"soft_gap{n}-soft_native"] -
                                      result[f"matched_gap{n}-matched_native"])
    result["soft_gap8-soft_gap4"] = values["soft_gap8"] - values["soft_gap4"]
    result["soft_native-matched_native"] = values["soft_native"] - values["matched_native"]
    return result


def paired(rows, groups, *, draws=20_000):
    """Rows include both PR 44 mild replicates per selector, always pooled within image."""
    if (rows.ndim != 4 or rows.shape[1:3] != (len(METHODS)+4, 2)
            or rows.dtype.kind not in "iu" or len(groups) != len(rows) or draws < 1
            or np.any(rows < 0) or np.any(rows[:, :, 0] > rows[:, :, 1])
            or not rows[:, :, 1].sum((0, 2)).all()):
        raise ValueError("Invalid hybrid counts")
    # Fix the scene order across seeds, including zero-weight images.
    order = np.argsort(groups, kind="stable")
    mild = rows[:, -4:].reshape(len(rows), 2, 2, 2, -1).mean(axis=2)
    grouped = _group_totals(np.concatenate([rows[:, :-4], mild], axis=1)[order],
                            np.asarray(groups)[order].tolist())
    obs = 100 * _score(grouped.sum(axis=0))
    sim = 100 * _bootstrap_scores(grouped, draws, 42, 128)
    if not np.isfinite(sim).all():
        raise ValueError("Undefined bootstrap metric")
    values = dict(zip(LABELS, np.vstack([obs, sim]).T, strict=True))

    def intervals(by_name):
        return {m: [float(a[0]), *np.quantile(a[1:], [.025, .975]).tolist()]
                for m, a in by_name.items()}

    return dict(percent=intervals(values), delta_pp=intervals(contrasts(values)))


def geometry(sites):
    """Per-method marginal diversity and nearest-distance diagnostics."""
    axis = np.arange(37**2)
    distances = np.sqrt((axis[:, None]//37 - axis//37)**2 + (axis[:, None]%37 - axis%37)**2)
    result = {}
    for j, m in enumerate(METHODS):
        panel = sites[:, j]
        counts = np.bincount(panel.ravel().astype(np.int64), minlength=37**2)
        average = []
        for chunk in np.array_split(panel, 128):
            d = distances[chunk]
            average.append(np.partition(d, 4, axis=1)[:, :5].max(axis=1).mean(axis=1))
        nearest = np.concatenate([distances[chunk].min(axis=1).mean(axis=1)
                                  for chunk in np.array_split(panel, 128)])
        result[m] = dict(nearest=float(nearest.mean()), fifth=float(np.concatenate(average).mean()),
                         effective=float(counts.sum()**2 / (counts @ counts)), counts=counts.tolist())
    return result


def block_stats(ns, *, methods=METHODS, candidates=("soft_gap4", "soft_gap8")):
    if ns.shape != (32, 32, len(methods)) or ns.dtype.kind != "i" or ns.min() <= 0:
        raise ValueError("Require the entire warm latency matrix")
    rng = np.random.default_rng(42)
    samples = rng.integers(32, size=(20_000, 32))
    times = {m: ns[:, :, j] / 1e6 for j, m in enumerate(methods)}
    result = {}
    for name in candidates:
        for ref in methods:
            if ref == name:
                continue
            a, b = times[name], times[ref]
            stats = paired_latency(a, b)
            # The shared helper also tests a weaker speed criterion. Expose only the registered one.
            stats.pop("passed")
            ratio = np.median(a, 1) / np.median(b, 1)
            ci = np.quantile(np.median(ratio[samples], axis=1), [.025, .975])
            stats["block_ci"] = ci.tolist()
            stats["screen"] = stats["pooled_median_ratio"] <= .95 and stats["wins"] >= 25
            result[f"{name}-{ref}"] = stats
    return result


def decisions(study):
    m = study["shared"]["delta_pp"]
    tests = {}
    for ref in EXTERNAL + INTERNAL:
        tests["miou_" + ref] = m["soft_gap8-" + ref][1] > (.50 if ref in EXTERNAL else 0)
    for group in ("eligible", "crowded"):
        delta = study["components"][group]["any_hit"]["delta_pp"]["soft_gap8-soft_native"]
        tests["recall_" + group] = delta[1] >= -.50
    for ref in EXTERNAL:
        tests["speed_" + ref] = study["latency"]["soft_gap8-" + ref]["screen"]
    for m in METHODS:
        t = study["timing"][m]
        tests["parity_" + m] = all(t[k] == 0 for k in ("site_changes", "mask_changes", "count_changes"))
    return tests

def collect(seed, score_root, time_root, args):
    base = args.archives
    groups = load_overlap(args.groups, audit=args.audit)
    probes = tuple(base / f"pr44-r{s}{seed}" / f"pilot-{seed}" for s in ("fast", "dense"))
    source = archived(probes, args.manifest, groups, seed)
    train, _, _ = load_splits(args.root, args.audit, smoke=False, train_only=True)
    train, evaluation, _ = pilot_splits(train, groups, seed)
    fit = [r.id for r in train_order(train, seed)]
    keys = [r.id for r in evaluation]
    if keys != source["ids"] or len(set(keys)) != 2019 or len(set(source["scenes"].values())) != 2010:
        raise ValueError("Wrong calibration split")
    verify_local_files(evaluation, _read(args.audit / "manifest.json"), 0, 1)
    plan = schedule(keys, source["scenes"], seed, preflight=False)
    if digest(plan["blocks"]) != "702cecca0dcdbb660d259b76d5c4ce375365b5ff4ecf31b275e4c39fc1742080":
        raise ValueError("Changed registered timing schedule")
    ids = SimpleNamespace(seed=seed, preflight=False, loader="ray-cached")
    cfg = config(dict(source["config"], commit=args.commit), source, ids, plan, len(keys))
    expected = dict(cfg, role="timing", batch=1, loader="decoded-rgb", workers=0, score_chunk=1,
                    readouts=["shared"], scoring_id=digest(cfg), profile_by_rank=list(PROFILE),
                    source_receipt=_checksum(score_root / "complete.json"))
    scfg, scored = confirmed(score_root)
    tcfg, timed = confirmed(time_root)
    if (scfg != cfg or tcfg != expected or timed["replay_sha256"] != digest(scored)
            or any(_read(p / "schedule.json") != plan for p in (score_root, time_root))):
        raise ValueError("Mismatch in completed runs")
    panels, masks, pins = merge(score_root, cfg, source)
    if pins != scored["panels"]:
        raise ValueError("Scoring data changed")
    parent = base / f"pr44-shift{seed}" / f"disruption-{seed}"
    old = validate_run(parent, source, seed, fit, REFERENCE)[0]
    current = panels["shared"]
    blocks = read_blocks(time_root, plan, current["sites"], masks, current["counts"], keys)
    warm = [_read(time_root / f"warm-{r}.json") for r in range(4)]
    stats = summarize_timing(blocks, current["counts"], warm)
    if (timed["timing"] != stats or digest(warm) != timed["warm_sha256"]
            or blocks["hashes"] != timed["blocks"]
            or any(set(w) != set(METHODS) or any(len(v) != 28 for v in w.values()) for w in warm)):
        raise ValueError("Timing data changed")
    return evaluation, source, panels, old, blocks, stats, scored, timed


def analyze(seed, score_root, time_root, args):
    evaluation, source, panels, old, blocks, timing, scored, timed = collect(seed, score_root, time_root, args)
    scenes = [source["scenes"][k] for k in source["ids"]]
    mild = [NAMES.index(m + "_mild_" + rep) for m in ("soft", "matched") for rep in ("a", "b")]
    sites = panels["shared"]["sites"]
    all_sites = np.concatenate([sites, old["shared"]["sites"][:, mild]], axis=1)
    study = dict(images=2019, scenes=2010, seed=seed, timing=timing,
                 wandb=[_read(r / "metrics.json")["wandb_url"] for r in (score_root, time_root)],
                 controls=source["provenance"], checkpoints=source["config"]["checkpoints"],
                 geometry=geometry(sites), score=scored["metrics"], panels=scored["panels"],
                 latency=block_stats(blocks["times_ns"]), blocks=timed["blocks"],
                 schedule=digest(_read(score_root / "schedule.json")))
    for arm in READOUTS:
        rows = np.concatenate([panels[arm]["counts"], old[arm]["counts"][:, mild]], axis=1)
        if (rows.sum(axis=(0, 2, 3)) != 2*488668796).any():
            raise ValueError("Unexpected pixel count")
        study[arm] = paired(rows, scenes)
        for method in METHODS:
            if abs(study[arm]["percent"][method][0] - scored["metrics"][f"{arm}/{method}_miou_pct"]) > 1e-9:
                raise ValueError("Score differs from the published run")
    study["components"] = component_rates(all_sites, evaluation, scenes, summarize=paired)
    study["checks"] = decisions(study)
    return study


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--commit", required=True)
    for name in ("score42", "score43", "time42", "time43", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--archives", type=Path, default=Path("personal"))
    p.add_argument("--root", type=Path, default=Path("personal/dense-data"))
    p.add_argument("--audit", type=Path, default=Path("personal/ade-audit"))
    p.add_argument("--groups", type=Path, default=Path("personal/ade-neighbors"))
    p.add_argument("--manifest", type=Path, default=Path("personal/readout44/release/quality.json"))
    args = p.parse_args()
    if len(args.commit) != 40 or any(c not in "0123456789abcdef" for c in args.commit):
        p.error("Expected the full tested Git SHA")
    if args.output.exists():
        p.error("Use a new output path")
    seeds = {}
    for seed in (42, 43):
        seeds[str(seed)] = analyze(seed, getattr(args, f"score{seed}"), getattr(args, f"time{seed}"), args)
        print("Verified seed", seed, flush=True)
    if len({url for s in seeds.values() for url in s["wandb"]}) != 4:
        raise ValueError("Run identities must be distinct")
    advance = all(all(s["checks"].values()) for s in seeds.values())
    write_json(args.output, dict(commit=args.commit, draws=20_000, seeds=seeds, advance=advance))


if __name__ == "__main__":
    main()
