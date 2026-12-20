"""Recompute one registered K72 study from the private, sealed four-rank study and W&B receipts.

Run at the repository root with personal/ pointing at the study groups. The
output contains aggregate statistics, hashes and URLs only. No model or image
data is required to read the resulting public JSON.
"""

import argparse
import math
from pathlib import Path
import shlex
from types import SimpleNamespace

import numpy as np
import torch

from .dense_audit import digest, write_json
from .dense_batches import train_order
from .dense_credit import BATCH, LOCAL, STEPS, fingerprint
from .dense_credit_cache import cached, join, rank_order, subset
from .dense_credit_check import check_labels
from .dense_credit_eval import collect_evaluation, load_evaluation
from .dense_credit_labels import summarize
from .dense_credit_mechanism import mechanism
from .dense_credit_protocol import protocol, select_study
from .dense_credit_public import PINS, public_job
from .dense_credit_readback import _local
from .dense_credit_reference import references
from .dense_credit_windows import windows
from .dense_engine import _checksum
from .dense_overlap import load_overlap
from .dense_ownership_run import bindings
from .dense_parity import _read
from .dense_pilot import _membership, pilot_splits
from .dense_shift_inputs import archived
from .device_utils import load_state_dict_cpu


MEASURED = PINS["pr54"]
ARMS = protocol().arms  # Retain the original public PR54 tuple.
SEEDS = (42, 43)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _verify_monitor(root, *, smoke):
    """Require a sealed stream and evidence of refresh inside measured warm steps."""
    from bisect import bisect_right
    from .dense_credit_windows import SKIP, _history, _monitor

    path = root / "monitor.jsonl"
    seal = root.parent / "monitor.sha256"
    require(seal.is_file() and not seal.is_symlink() and seal.read_text().strip() == _checksum(path),
            "Monitor checksum mismatch")
    if smoke:
        return  # Warm smoke windows may contain fewer than two polls.
    times, samples = _monitor(path)
    for spans in _history(root).values():
        unique = set()
        for a, b, _ in spans[SKIP:]:
            for row in samples[bisect_right(times, a):bisect_right(times, b)]:
                unique.add(tuple(tuple(row[k]) for k in ("tensorcore_pct", "duty_pct", "hbm_pct")))
        require(len(unique) > 1, "Invariant four-chip monitor stream")


def job(seed, arm, checks, *, live=False, weight=False, retention=False):
    tag = f"{arm}{seed}"
    study = protocol(live, weight, retention)
    series, commit = study.series, PINS[study.series]
    root = Path(f"personal/{series}-{tag}/credit-{seed}")
    cfg = _read(root / "run.json")
    if weight or retention:
        _verify_monitor(root, smoke=arm == "smoke")
    require(root.with_suffix(".status").read_text().strip() == "0"
            and (root.parent / "confirmed.sha256").is_file(), "Incomplete launcher")
    done, _, artifacts = _local(root)
    cmd = ["./tpu/run_tpu_dist.sh", "-m", "lookwhere.dense_credit_run",
           "--seed", str(seed), "--arm", arm]
    if study.flag:
        cmd.append(study.flag)
    fit = arm not in ("targets", "smoke")
    if fit:
        cmd.extend(("--targets", f"personal/{series}-targets{seed}/credit-{seed}"))
    cmd.extend(("--output", str(root)))
    require(shlex.split(root.with_suffix(".command").read_text()) == cmd, "Changed invocation")
    require((root.parent / "commit").read_text().strip() == cfg["commit"] == commit
            and _checksum(Path("uv.lock")) == cfg["lock_sha256"]
            and _checksum(Path(f"docs/{study.document}.md")) == cfg["registration_sha256"]
            and digest(bindings(root)) == done["bindings_sha256"], "Wrong build or hardware")
    require(cfg == done["config"] and cfg["seed"] == seed and cfg["arm"] == arm
            and cfg["steps"] == (10 if arm == "smoke" else STEPS)
            and cfg["cadence"] == study.period(arm)
            and cfg["patch_budget"] == 72 and cfg["batch"] == BATCH and cfg["distance"] == 2,
            "Inconsistent study cell")
    audit = _read(checks / tag / "readback.json")
    capture = _read(checks / tag / "capture.json")
    done, audit, capture = public_job(done, audit, capture)
    require(audit["run_id"] == done["run_id"] and audit["url"] == done["url"]
            and audit["complete_sha256"] == _checksum(root / "complete.json")
            and audit["history_rows"] == (20 if arm == "smoke" else STEPS)
            and audit["summary_metrics"] == len(done["metrics"]), "Wrong W&B evidence")
    for kind, files in artifacts.items():
        require(audit["artifacts"][kind]["sha256"] == {k: _checksum(p) for k, p in files.items()},
                "Changed local artifact")
    for key, sha in audit["media"].items():
        require(_checksum(root / "xprof" / "rank-0" / f"xprof_{key}.png") == sha, "Changed W&B media")
    require(all(capture[k] == cfg[k] for k in ("seed", "arm", "role"))
            and len(capture["ranks"]) == 4 and capture["monitor"], "Missing profile or monitor")
    for rank, receipt in zip(capture["ranks"], _read(root / "profiles.json"), strict=True):
        require(all(rank[k] == receipt[k] for k in ("rank", "xplane_sha256", "trace_sha256"))
                and rank["active"] == receipt["active"] == 5, "Stale profile")
    if live and arm == "smoke":
        from .dense_live_report import verify_smoke

        verify_smoke(_read(root / "history.json")["train"])
    observed = windows(root)
    if arm != "smoke":
        _check_clock(observed, done["metrics"])
    return root, dict(done=done, wandb=audit, xprof=capture, trial_s=int(root.with_suffix(".wall").read_text()),
                      monitor=observed, packages_sha256=_checksum(root.parent / "packages.txt"))


def label_evidence(root, done, train, cfg):
    record = _read(root / "labels.json")
    common = record["common"]
    require(digest(record) == done["labels_sha256"] and all(cfg[k] == v for k, v in common.items()),
            "Different paired preparation")
    blocks = [cached(root, r, rank_order(train, r, STEPS), common)[0] for r in range(4)]
    if common.get("study") == "pr57":
        from .dense_retention_cache import finalize

        require(record["anchors"] == finalize(root, train, common), "Different anchor support")
        for block in blocks:
            for name in ("anchor_sites", "anchor_logp", "anchor_mass", "shuffled_mass", "anchor_count"):
                del block[name]
    history = _read(root / "history.json")["targets"]
    require(check_labels(train, blocks, history) == cfg["seed"], "Target decision seed mismatch")
    active, flips = {}, {}
    # Transpose [rank, step, image] back into global training order.
    data = {k: np.stack([x[k].reshape(STEPS, LOCAL) for x in blocks], 1).reshape(-1)
            for k in blocks[0]}
    primary = [subset(b, np.arange(STEPS * LOCAL) // LOCAL % 8 == 0) for b in blocks]
    require(record["full"] == summarize(join(blocks))
            and record["primary"] == summarize(join(primary)),
            "Disagreement with aggregate decision cache")
    for scope, stride in (("primary", 8), ("full", 1)):
        ex, rp = [data[k].reshape(STEPS, BATCH) for k in ("exchange", "replay")]
        mask = np.arange(STEPS) % stride == 0
        active[scope] = ((ex != 0).sum(axis=1) * mask).tolist()
        flips[scope] = ((ex * rp == -1).sum(axis=1) * mask).tolist()
    return record, active, flips


def _optimizer(groups):
    require(len(groups) == 1 and all(groups[0].get(k) == v for k, v in dict(
        lr=3e-5, weight_decay=.01, betas=(.9, .999), eps=1e-8, amsgrad=False,
        maximize=False).items()), "Optimizer differs from registration")


def _curves(history, *, weight=False, retention=False):
    fields = {"index", "active", "step_matches", "pixels", "seconds", "wait",
              "task_ce", "pair_loss", "grad_norm"}
    if weight:
        from .dense_weight_audit import WEIGHT_FIELDS

        fields.update(WEIGHT_FIELDS)
    if retention:
        from .dense_retention_audit import FIELDS

        fields.update(FIELDS)
    result = {}
    for arm, rows in history.items():
        require(all(set(row) == fields | {"unix"} and all(
            type(v) in (int, float) and math.isfinite(v) for v in row.values())
            for row in rows), "Unknown or invalid history field")
        result[arm] = [{k: row[k] for k in sorted(fields)} for row in rows]
    return result


def _check_clock(monitor, metrics):
    for stage, windows_ in monitor.items():
        prefix = "prep/" if stage == "targets" else "train/"
        warm = windows_["warm"]
        expected = warm["steps"] * BATCH / warm["step_s"]
        require(math.isclose(expected, metrics[prefix + "warm_images_s"], rel_tol=1e-10),
                "Bad warm timing")
        require(math.isclose(metrics[prefix + "images_s"] * metrics[prefix + "wall_s"],
                             STEPS * BATCH, rel_tol=1e-10), "Bad stage timing")


def verify_fit(root, done, record, keys, scenes, active):
    cfg, metrics = done["config"], done["metrics"]
    seed, arm = cfg["seed"], cfg["arm"]
    require(cfg["labels_sha256"] == done["labels_sha256"] == digest(record)
            and all(cfg[k] == v for k, v in record["common"].items()), "Unpaired fit")
    checkpoint = root / "selector.pt"
    require(_checksum(checkpoint) == done["selector_sha256"], "Checkpoint changed")
    saved = load_state_dict_cpu(checkpoint)
    params = saved["optimizer"]["state"]
    _optimizer(saved["optimizer"]["param_groups"])
    require(saved["identity"] == digest(cfg) and saved["cursor"] == STEPS
            and len(params) == len(saved["probe"]) and all(int(p["step"]) == STEPS for p in params.values())
            and all(torch.isfinite(v).all() for p in params.values() for v in p.values()),
            "Incomplete optimizer or checkpoint")
    head = fingerprint(saved["probe"])
    require(head == done["final_sha256"] != cfg["initial_sha256"], "Wrong fitted tensors")
    proof = _read(root / "evaluation.json")
    require(digest(proof) == done["evaluation_sha256"] and head == proof["head_sha256"]
            and proof == collect_evaluation(root, keys, scenes, seed)
            and all(metrics[k] == v for k, v in proof["metrics"].items()), "Wrong calibration evidence")
    curves = _read(root / "history.json")["train"]
    if cfg.get("study") == "pr57":
        from .dense_retention_audit import PROTECT, check_rows

        counts = record["anchors"]["counts"]
        check_rows(arm, curves, counts)
        expected = counts if arm in PROTECT else [0] * STEPS
    elif arm.startswith("live_"):
        expected = [row["accepted"] if i % 8 == 0 else 0 for i, row in enumerate(curves)]
    else:
        expected = ([0] * STEPS if arm == "control" else active["primary" if arm in ("exchange", "replay") else "full"])
    require([row["index"] for row in curves] == list(range(STEPS))
            and [row["active"] for row in curves] == expected
            and sum(expected) == metrics["train/active"] and metrics["train/exposures"] == BATCH * STEPS
            and all(x["pixels"] > 0 and math.isfinite(x["grad_norm"]) for x in curves),
            "Wrong training exposure or cadence")
    return load_evaluation(root, keys, seed), curves


def _common(base, groups, seed):
    records = [SimpleNamespace(id=k) for k in _membership(groups)]
    subset_fit, evaluation, _ = pilot_splits(records, groups, seed)
    train, keys = train_order(subset_fit, seed), [r.id for r in evaluation]
    roots = [base / f"pr44-r{kind}{seed}" / f"pilot-{seed}" for kind in ("fast", "dense")]
    source = archived(roots, base / "readout44/release/quality.json", groups, seed, include_donors=True)
    require(source["ids"] == keys and len(keys) == 2019 and len(train) == BATCH * STEPS
            and not set(keys).intersection(r.id for r in train), "Split mismatch")
    return train, keys, [source["scenes"][k] for k in keys], source


def _check_history(history, receipts, *, live=False, weight=False, retention=False):
    """Match the predeclared order and per-update valid pixel counts."""
    reference = history["control"]
    for arm in protocol(live, weight, retention).arms:
        curve = history[arm]
        require(len(curve) == STEPS and all(
            a["pixels"] == b["pixels"] for a, b in zip(curve, reference, strict=True)),
            "Valid pixel count or order changed")
        require(curve[0]["step_matches"] == BATCH and curve[0]["task_ce"] == reference[0]["task_ce"],
                "Different starting task loss or sites")
        for key in ("task_ce", "pair_loss", "grad_norm", "seconds", "wait"):
            require(all(0 <= row[key] < float("inf") for row in curve), "Invalid learning curve")
        metrics = receipts[arm]["done"]["metrics"]
        pixels = sum(x["pixels"] for x in curve)
        active = sum(x["active"] for x in curve)
        for k, v in (("pixels", pixels), ("updates", len(curve)), ("active", active),
                     ("task_ce", sum(x["task_ce"] * x["pixels"] for x in curve) / pixels),
                     ("pair_loss", sum(x["pair_loss"] * x["active"] for x in curve) / max(1, active)),
                     ("matched_slots", sum(x["step_matches"] for x in curve) / (BATCH * STEPS))):
            require(math.isclose(v, metrics["train/" + k], rel_tol=1e-12), "Wrong history summary")
    if retention:
        for arm in ("combined", "shuffled"):
            require(history[arm][0]["soft_loss"] == history["metric"][0]["soft_loss"],
                    "Different starting soft IoU")
        for arm in ("protect", "combined", "shuffled"):
            require(history[arm][0]["anchor_cost"] == 0, "Anchor penalty at initialization")
        return
    if weight:
        # Unweighted first-step equality is checked by the weight audit.
        return
    for arm in ("exchange", "replay"):
        other = "live_" + arm if live else arm + "1"
        require(history[arm][0]["pair_loss"] == history[other][0]["pair_loss"],
                "Different starting pair loss")


def _scores(a):
    totals = np.stack([a["intersection"].sum(0), a["union"].sum(0)])
    keep = totals[1] > 0
    result = dict(miou=float(100 * np.mean(totals[0, keep] / totals[1, keep])),
                  pixel_accuracy=float(100 * a["correct"].sum() / a["pixels"].sum()))
    for k, name in ((3, "small_recall"), (6, "crowded_recall")):
        include = a["targets"] >= k
        result[name] = float(100 * a["hits"][include].sum() / a["targets"][include].sum())
    return result


def _statistics(live, weight, retention=False):
    if retention:
        from . import dense_retention_stats as stats
    elif weight:
        from . import dense_weight_stats as stats
    elif live:
        from . import dense_live_stats as stats
    else:
        from . import dense_credit_contrasts as stats
    return stats


def assemble(seed, checks, *, live=False, weight=False, retention=False):
    study = protocol(live, weight, retention)
    stats = _statistics(live, weight, retention)
    treatments, commit = study.arms, PINS[study.series]
    base = Path("personal")
    groups = load_overlap(base / "ade-neighbors", audit=base / "ade-audit")
    train, keys, scenes, source = _common(base, groups, seed)
    arms = references(base, keys, scenes, seed)
    trials, history, bounds = {}, {}, {}
    _, trials["smoke"] = job(seed, "smoke", checks, live=live, weight=weight, retention=retention)
    root, trials["targets"] = job(seed, "targets", checks, live=live, weight=weight, retention=retention)
    done = trials["targets"]["done"]
    cfg = done["config"]
    require(cfg["train_order"] == digest([r.id for r in train])
            and cfg["calibration_order"] == digest(keys)
            and cfg["inputs_sha256"] == digest(dict(source["config"], commit=commit))
            and cfg["readout_sha256"] == source["provenance"]["shared"]["receipt"]["readout_sha256"],
            "Wrong source identity")
    record, active, flips = label_evidence(root, done, train, cfg)
    for part in ("primary", "full"):
        for k, v in record[part].items():
            require(done["metrics"][f"{part}/{k}"] == v, "Wrong target summary")

    order = treatments if seed == 42 else treatments[::-1]
    for arm in order:
        root, trials[arm] = job(seed, arm, checks, live=live, weight=weight, retention=retention)
        arms[arm], history[arm] = verify_fit(root, trials[arm]["done"], record, keys, scenes, active)
        curve = history[arm]
        bounds[arm] = [curve[0]["unix"] - curve[0]["seconds"], curve[-1]["unix"]]
        print(f"Verified {arm} {seed}", flush=True)
    _check_history(history, trials, live=live, weight=weight, retention=retention)
    scores = {k: _scores(v) for k, v in arms.items()}
    for arm in treatments:
        for key, value in scores[arm].items():
            require(math.isclose(value, trials[arm]["done"]["metrics"]["eval/" + key + "_pct"],
                                 rel_tol=1e-12), "Changed calibration metric")
    trained = {k: arms[k] for k in treatments}
    extra = {}
    if retention:
        from .dense_credit_mechanism import observed_panel
        from .dense_credit_reference import component_grid

        labels = component_grid(base, keys, scenes, seed)
        extra["anchors"] = record["anchors"]["summary"]
        extra["transitions"] = stats.transitions(arms, labels)
        contrasts = stats.compare(arms, scenes, labels)
        diag = observed_panel(trained, seed, treatments)
    else:
        contrasts = stats.compare(arms, scenes)
        diagnostic = stats.mechanism if live or weight else mechanism
        diag = diagnostic(trained, scenes, seed)
    for arm in treatments:
        for key in ("signed_margin", "agreed", "margin_ties"):
            require(math.isclose(diag["arms"][arm][key], trials[arm]["done"]["metrics"]["eval/" + key],
                                 rel_tol=1e-7, abs_tol=1e-9), "Changed diagnostic")
    # Withhold timestamps and every observation that could identify an image.
    if live:
        from .dense_live_report import diagnostics

        history, extra = diagnostics(history, active["primary"])
    if weight:
        from .dense_weight_audit import diagnostics

        extra["weight"] = diagnostics(history, active["full"], flips["full"])
    curves = _curves(history, weight=weight, retention=retention)
    return dict(jobs=trials, score=scores, contrasts=contrasts, diagnostics=diag, order=list(order),
                labels={k: record[k] for k in ("primary", "full")},
                active=active, flips=flips, history=curves, **extra), list(bounds.values())


def analyze(checks, *, live=False, weight=False, retention=False):
    study = protocol(live, weight, retention)
    stats = _statistics(live, weight, retention)
    count = len(SEEDS) * len(study.cells)
    results, limits, jobs = {}, [], []
    for seed in SEEDS:
        panel, spans = assemble(seed, checks, live=live, weight=weight, retention=retention)
        limits.extend(spans)
        results[seed] = panel
        jobs.extend(panel["jobs"].values())
    require(all(a[0] < a[1] for a in limits)
            and all(a[1] < b[0] for a, b in zip(limits, limits[1:])), "Overlapping or reordered fits")
    require(len({j["wandb"]["run_id"] for j in jobs}) == count
            and len({r["xplane_sha256"] for j in jobs for r in j["xprof"]["ranks"]}) == 4 * count
            and len({j["packages_sha256"] for j in jobs}) == 1, "Duplicate run or package drift")
    return dict(commit=PINS[study.series], study=results, draws=20_000, bootstrap_seed=42,
                gate=stats.decision({s: r["contrasts"] for s, r in results.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checks", type=Path)
    parser.add_argument("output", type=Path)
    select_study(parser)
    args = parser.parse_args()
    require(not args.output.exists(), "Choose a new evidence path")
    write_json(args.output, analyze(args.checks, live=args.live_study, weight=args.weight_study,
                                retention=args.retention_study))


if __name__ == "__main__":
    main()
