"""Read an H5 study or train directory and emit only aggregate, recovery-aware JSON."""

import argparse
import json
import math
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.imagenet_schedule import workload


_PLAN = workload(32)
_EPOCH = _PLAN["per_epoch"]["updates"]
_WARM, _END = (_PLAN[k]["updates"] for k in ("warm", "total"))
_GATE, _PATCHES = 1920, 1369
_STAGES = {"dense": (0, _WARM, 0)}
for _stage in _PLAN["rl"]["stages"]:
    _STAGES[f"grpo{_stage['grid']}"] = (_WARM + _stage["start_update"], _WARM + _stage["stop_update"], _stage["grid"])
_EPOCHS = set(range(_EPOCH, _END + 1, _EPOCH))
_SAVES = _EPOCHS | {50, _GATE, *(end for _, end, _ in _STAGES.values()), *range(1000, _END, 1000)}
_WINDOWS = sorted(_SAVES | {1, 10, *range(100, _END, 100)})
_MILESTONES = {_WARM: "warmup", _END: "final"}
_CONFIG = dict(recipe="h5-b128", mode="train", device="tpu", world_size=4, seed=42, batch_per_rank=32,
               global_batch=128, eval_per_rank=8, resolution=518, input_dtype="bf16", autocast="bf16",
               group_size=8, optimizer="AdamW",
               warmup_epochs=15, grpo_epochs=20, grids=[6, 18, 37], train_images=_PLAN["train_images"],
               val_images=_PLAN["val_images"], lr_extractor=1e-4, lr_selector=2e-5, dense_weight_decay=.01,
               grpo_weight_decay=.02, lambda_sparse=.2, target_keep=.1, checkpoint_interval=1000,
               early_probe_update=_GATE, metric_flush=32, device_pack=True)


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _number(x, low=0, high=math.inf):
    _check(type(x) in (int, float) and math.isfinite(x) and low <= x <= high, "Invalid aggregate metric")
    return x


def _exposure(step):
    return step * _PLAN["global_batch"] - step // _EPOCH * _PLAN["per_epoch"]["padding"]


def _read(path, *, optional=False):
    _check(not path.is_symlink(), "Linked study metadata")
    if optional and not path.exists():
        return {}
    value = json.loads(path.read_bytes())
    _check(isinstance(value, dict), "Invalid study metadata")
    return value


def _journal(path):
    """Mirror Tracker._merge without ever truncating its live append-only journal."""
    _check(not path.is_symlink(), "Linked journal")
    rows = {}
    starts = attempts = 0
    seconds = 0.
    torn = False
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                torn = True
                break
            row = json.loads(line)
            _check(isinstance(row, dict), "Malformed journal event")
            step = row.get("step")
            _check(type(step) is int and 0 <= step <= _END, "Invalid journal step")
            last = next(reversed(rows), 0)
            if "checkpoint/restored_without_timing" in row:
                marker = row["checkpoint/restored_without_timing"]
                _check(type(marker) is int and marker == 1 and step in _SAVES
                       and row.get("train/starting_update") == step
                       and "train/window_images" in rows.get(step, {})
                       and "checkpoint/seconds" not in rows[step] and "checkpoint/seconds" not in row,
                       "Invalid untimed checkpoint receipt")
            if "train/starting_update" in row:
                _check(row["train/starting_update"] == step and (step == 0 or step in _SAVES and step in rows),
                       "Invalid recovery boundary")
                starts += 1
                while rows and next(reversed(rows)) > step:
                    rows.popitem()
            else:
                _check(step >= last, "Unexpected journal rewind")
            # Count actual log windows, including later-discarded attempts. Epoch
            # timers overlap these intervals and must never be added to them.
            if "train/window_images" in row:
                ips = _number(row.get("train/images_per_second"))
                _check(ips > 0, "Invalid training rate")
                n = _number(row["train/window_images"], 1)
                duration = _number(row.get("timing/window_seconds"))
                _check(math.isclose(duration * ips, n), "Window time disagrees with the measured rate")
                seconds += duration
                attempts += 1
            for key in ("val/seconds", "checkpoint/seconds"):
                if key in row:
                    seconds += _number(row[key])
            rows.setdefault(step, {}).update(row)
    return rows, starts, attempts, seconds, torn


def _window(row, start, step):
    phase, grid = next((name, g) for name, (a, b, g) in _STAGES.items() if a < step <= b)
    epoch = (step - 1) // _EPOCH + 1
    n = _exposure(step) - _exposure(start)
    _check(row.get("train/phase") == phase and row.get("train/grid") == grid and row.get("train/epoch") == epoch
           and row.get("train/window_images") == n, "Incorrect phase, epoch or valid image count")
    k = _number(row.get("train/keep"), 1, _PATCHES)
    if not grid:
        _check(k == _PATCHES, "Dense window dropped patches")
    capacity = _number(row.get("train/capacity") if grid else k, k, _PATCHES)
    fallback = _number(row.get("train/fallback") if grid else 0, 0, 1)
    peaks = [_number(row.get(f"memory/peak_gib_{i}")) for i in range(4)]
    _check(min(peaks) > 0, "Missing per-rank peak memory")
    return dict(phase=phase, epoch=epoch, updates=step-start, images=n, rollouts=n * 8 if grid else 0,
                seconds=row["timing/window_seconds"], k=k, capacity=capacity, fallback=fallback,
                loss=_number(row.get("train/loss")), headroom=_number(row.get("memory/headroom_pct"), 0, 100),
                peaks=peaks)


def _aggregate(windows):
    n = sum(w["images"] for w in windows)
    seconds = math.fsum(w["seconds"] for w in windows)
    stats = dict(updates=sum(w["updates"] for w in windows), images=n, seconds=seconds,
                 valid_rollouts=sum(w["rollouts"] for w in windows))
    if n:
        def mean(key):
            return math.fsum(w["images"] * w[key] for w in windows) / n

        stats.update(images_per_second=n/seconds, loss=mean("loss"), mean_k=mean("k"),
                     sparsity_pct=100 * (1 - mean("k") / _PATCHES), mean_capacity=mean("capacity"),
                     fallback_pct=100 * mean("fallback"), min_headroom_pct=min(w["headroom"] for w in windows),
                     peak_gib=[max(w["peaks"][i] for w in windows) for i in range(4)])
    return stats


def _validation(row, step):
    _check(step == 0 or step in _EPOCHS, "Validation outside epoch boundary")
    fields = ("images", "correct", "correct5", "top1_pct", "top5_pct", "ce", "mean_k", "mean_capacity",
              "sparsity_pct", "fallback", "seconds", "images_per_second", "batches", "disjoint_images",
              "disjoint_top1_pct", "disjoint_top5_pct", "disjoint_ce", "disjoint_sparsity_pct")
    v = {key: _number(row.get("val/" + key)) for key in fields}
    n, m = v["images"], v["disjoint_images"]
    _check(n == 50_000 and m == 49_201 and v["batches"] == 1563 and v["seconds"] > 0
           and math.isclose(v["images_per_second"] * v["seconds"], n), "Incomplete validation")
    for prefix, count in (("", n), ("disjoint_", m)):
        _check(v[prefix+"top1_pct"] <= v[prefix+"top5_pct"] <= 100 and v[prefix+"sparsity_pct"] < 100,
               "Invalid validation percentages")
        for metric, hits in (("top1_pct", "correct"), ("top5_pct", "correct5")):
            correct = count * v[prefix+metric] / 100
            _check(math.isclose(correct, round(correct), abs_tol=1e-7)
                   and 0 <= v[hits] - round(correct) <= n - count, "Inconsistent validation counts")
    _check(1 <= v["mean_k"] <= v["mean_capacity"] <= _PATCHES and v["fallback"] <= n
           and math.isclose(v["sparsity_pct"], 100 * (1 - v["mean_k"] / _PATCHES), abs_tol=1e-8)
           and (step > _WARM or v["mean_k"] == _PATCHES and v["disjoint_sparsity_pct"] == v["fallback"] == 0),
           "Inconsistent validation sparsity")
    return dict(step=step, epoch=step//_EPOCH, policy="dense" if step <= _WARM else "native", **v)


def _probe(row):
    if "probe/images" not in row:
        return None
    stats = {k: _number(row.get("probe/" + k), 0, 100 if k.endswith("_pct") else math.inf)
             for k in ("images", "fp32_top1_pct", "bf16_top1_pct", "fp32_ce", "bf16_ce")}
    for k in ("top1_low_pp", "top1_high_pp"):
        stats[k] = _number(row.get("probe/" + k), -100, 100)
    _check(stats["images"] == 5000 and stats["top1_low_pp"] <= stats["top1_high_pp"], "Invalid probe")
    return dict(step=_GATE, **stats, passed=stats["fp32_top1_pct"] > 1 and stats["fp32_ce"] < 6.8
                and stats["top1_low_pp"] >= -.5)


def _committed(train):
    directory = train / "recovery"
    _check(not directory.is_symlink(), "Linked recovery directory")
    pointer = _read(directory / "latest.json", optional=True)
    if not pointer:
        return None
    # Reuse the production metadata checksum. Never load the checkpoint payload.
    from tpu.rank_checkpoint import state_digest

    _check(pointer.pop("index_sha256", None) == state_digest(pointer), "Invalid recovery index checksum")
    step = pointer.get("completed")
    _check(type(step) is int and step in _SAVES, "Invalid committed update")
    milestones = {name for s, name in _MILESTONES.items() if s <= step}
    _check(set(pointer.get("milestones", {})) == milestones, "Invalid committed milestone set")
    return step


def _finished(telemetry, final):
    summary = telemetry.get("summary", {})
    return (telemetry.get("success") is True and summary.get("final/step") == _END
            and summary.get("final/success") is True and "val/top1_pct" in final
            and all(summary.get("final/" + k) == v for k, v in final.items() if k.startswith("val/")))


def _checkpoint_receipts(rows):
    """Separate durable saves from sampled durations for audit and forecasting."""
    saves, untimed = {}, []
    for step, row in rows.items():
        if "checkpoint/seconds" in row:
            _check(step in _SAVES, "Unexpected checkpoint")
            saves[step] = _number(row["checkpoint/seconds"])
            _check(saves[step] > 0 and "checkpoint/restored_without_timing" not in row,
                   "Invalid timed or untimed checkpoint")
        if "checkpoint/restored_without_timing" in row:
            _check(step in _SAVES and row.get("train/starting_update") == step
                   and "train/window_images" in row, "Invalid untimed checkpoint")
            untimed.append(step)
    return saves, untimed


def summarize(root, *, strict=False, elapsed_seconds=None, usd_per_chip_hour=None):
    """Summarize the latest trajectory. Supplied wall time must cover all fit attempts."""
    root = Path(root)
    train = root / "train" if (root / "train").is_dir() else root
    _check(not root.is_symlink() and not train.is_symlink(), "Linked study directory")
    config = _read(train / "config.json")
    _check(all(config.get(k) == v for k, v in _CONFIG.items()), "Expected the H5 training recipe")
    rows, starts, attempts, logged, torn = _journal(train / "history.ndjson")
    saves, untimed = _checkpoint_receipts(rows)
    windows, validations = [], []
    previous = 0
    for step, row in rows.items():
        if step:
            _check(len(windows) < len(_WINDOWS) and step == _WINDOWS[len(windows)], "Missing or extra window")
            windows.append(_window(row, previous, step))
            previous = step
        if "val/images" in row:
            validations.append(_validation(row, step))
        if "checkpoint/milestone" in row:
            _check(row["checkpoint/milestone"] == _MILESTONES.get(step), "Incorrect milestone")
        _check("probe/images" not in row or step == _GATE, "Unexpected probe update")

    total = _aggregate(windows)
    phases = {}
    for name, (start, stop, _) in _STAGES.items():
        part = _aggregate([w for w in windows if w["phase"] == name])
        limit = max(start, min(stop, previous))
        _check(part["updates"] == limit - start and part["images"] == _exposure(limit) - _exposure(start),
               "Phase exposure mismatch")
        phases[name] = dict(start_update=start, stop_update=stop, **part)
    epochs = []
    for i in range(1, math.ceil(previous / _EPOCH) + 1):
        epoch = _aggregate([w for w in windows if w["epoch"] == i])
        start, stop = (i-1) * _EPOCH, min(i * _EPOCH, previous)
        _check(epoch["images"] == _exposure(stop) - _exposure(start) and epoch["updates"] == stop - start,
               "Epoch exposure mismatch")
        epochs.append(dict(epoch=i, **epoch))
    probe = _probe(rows.get(_GATE, {}))
    committed = _committed(train)
    receipts = saves.keys() | set(untimed)
    _check(not untimed or committed is not None, "Missing pointer for untimed checkpoint")
    if committed is not None:
        _check(max(receipts, default=0) <= committed <= previous, "Journal and recovery pointer disagree")
    telemetry = _read(train / "telemetry.json", optional=True)
    _check(not telemetry or telemetry.get("recipe") == _CONFIG["recipe"], "Mixed telemetry recipe")
    marker = train.parent / "train.ok"
    checks = dict(full_schedule=previous == _END and rows.get(0, {}).get("train/starting_update") == 0,
                  journal_intact=not torn, memory=bool(windows) and total["min_headroom_pct"] >= 10,
                  probe=bool(probe and probe["passed"]), validations=len(validations) == 36,
                  checkpoints=receipts == _SAVES and committed == _END,
                  milestones=all(rows.get(s, {}).get("checkpoint/milestone") == name for s, name in _MILESTONES.items()),
                  telemetry=_finished(telemetry, rows.get(_END, {})),
                  launcher=marker.is_file() and not marker.is_symlink() and marker.stat().st_size > 0)
    complete = all(checks.values())
    if strict and not complete:
        raise ValueError("Incomplete H5 evidence: " + ", ".join(k for k, ok in checks.items() if not ok))

    val_seconds = math.fsum(v["seconds"] for v in validations)
    save_seconds = math.fsum(saves.values())
    retained = total["seconds"] + val_seconds + save_seconds
    extra = 0. if math.isclose(logged, retained, rel_tol=1e-12) else logged - retained
    if elapsed_seconds is not None:
        _check(_number(elapsed_seconds) + 1e-5 >= logged, "Wall time is shorter than measured work")
    if usd_per_chip_hour is not None:
        _number(usd_per_chip_hour)
    chip_hours = None if elapsed_seconds is None else elapsed_seconds * 4 / 3600
    price = usd_per_chip_hour
    cost = dict(training_seconds=total["seconds"], validation_seconds=val_seconds,
                checkpoint_seconds=save_seconds, checkpoint_timing_complete=not untimed,
                superseded_seconds=extra, logged_seconds=logged,
                logged_chip_hours=logged*4/3600, logged_usd=None if price is None else logged*4/3600*price,
                elapsed_seconds=elapsed_seconds, elapsed_chip_hours=chip_hours, usd_per_chip_hour=price,
                elapsed_usd=None if price is None or chip_hours is None else price*chip_hours)
    delta = None
    if complete:
        dense, final = validations[15], validations[35]
        delta = {k.removesuffix("_pct") + "_pp": final[k] - dense[k] for k in
                 ("top1_pct", "top5_pct", "disjoint_top1_pct", "disjoint_top5_pct")}
        delta.update(ce=final["ce"] - dense["ce"], disjoint_ce=final["disjoint_ce"] - dense["disjoint_ce"])
    return dict(recipe=_CONFIG["recipe"], status="complete" if complete else "partial", checks=checks,
                final_minus_dense=delta,
                progress=dict(updates=previous, committed_updates=committed, completed_epochs=previous//_EPOCH,
                              committed_images=None if committed is None else _exposure(committed),
                              planned_updates=_END, planned_images=_exposure(_END),
                              checkpoints=len(receipts), untimed_checkpoint_steps=untimed,
                              validations=len(validations),
                              restarts=max(0, starts-1), superseded_windows=attempts-len(windows)),
                training=total, grpo=_aggregate([w for w in windows if w["rollouts"]]),
                phases=phases, epochs=epochs, validation=validations, probe=probe, cost=cost)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Study root or its train directory")
    parser.add_argument("--strict", action="store_true", help="Require completed training and all receipts")
    parser.add_argument("--elapsed-seconds", type=float, help="Measured fit wall time across all attempts")
    parser.add_argument("--usd-per-chip-hour", type=float, help="Optional rate for one chip-hour")
    args = parser.parse_args(argv)
    try:
        report = summarize(args.root, strict=args.strict, elapsed_seconds=args.elapsed_seconds,
                           usd_per_chip_hour=args.usd_per_chip_hour)
        print(json.dumps(report, allow_nan=False, indent=2))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc) if type(exc) is ValueError else "Missing or invalid H5 study evidence")


if __name__ == "__main__":
    main()
