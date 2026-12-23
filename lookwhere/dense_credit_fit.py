"""Paired decisions, synchronized selector updates and disjoint XProf replay."""

from contextlib import closing
from time import perf_counter, time

import numpy as np

from .dense_audit import digest
from .dense_credit import BATCH, LOCAL, cadence, fingerprint, optimizer_for, step, target_step
from .dense_credit_cache import finalize, rank_order, save_labels, subset
from .dense_engine import _checksum, restore_progress, save_progress
from .dense_loader import loader_for
from .dense_replay import _barrier
from .dense_shift_run import coordinated
from .device_utils import synchronize


def _fetch(reader, keys, index, ctx):
    with coordinated(ctx, "ordered Ray decode"):
        batch = next(reader)
        if list(batch[2]) != keys[index * LOCAL:(index+1) * LOCAL]:
            raise ValueError("Rank received the wrong training images")
    return batch


def recovery(root, info, ctx, head, optimizer, cursor):
    """Round-trip every rank against one atomic, CPU-portable checkpoint."""
    filename = "selector.pt" if cursor == info["steps"] else "recovery.pt"
    path = root / filename
    with coordinated(ctx, "writing training progress"):
        before = fingerprint(head)
        if ctx.is_main:
            save_progress(path, digest(info), head, optimizer, cursor)
    with coordinated(ctx, "verifying selector and AdamW state"):
        optim = optimizer_for(head)
        loaded = restore_progress(path, digest(info), head, optim, info["steps"])
        if (loaded != cursor or before != fingerprint(head)
                or len(optim.state) != len(list(head.parameters()))
                or any(int(s["step"].item()) != cursor for s in optim.state.values())):
            raise ValueError("Divergent rank or optimizer state")
        if cursor == info["steps"] and before == info["initial_sha256"]:
            raise ValueError("Selector did not move")
    return optim


def _times(history, elapsed):
    seconds = [row["seconds"] for row in history]
    warm = seconds[min(8, len(seconds) // 2):]
    return dict(wall_s=elapsed, images_s=len(seconds) * BATCH / elapsed,
                first_s=seconds[0], warm_s=float(sum(warm) / len(warm)),
                warm_images_s=len(warm) * BATCH / sum(warm),
                ray_wait_s=sum(row["wait"] for row in history))


def _log(ctx, run, history, loader, index, values, start, stage):
    synchronize(ctx.device)
    if ctx.is_main:
        row = dict(index=index, unix=time(), seconds=perf_counter() - start, wait=loader.wait[-1], **values)
        history.append(row)
        run.log({f"{stage}/{k}": v for k, v in row.items()})
        if index % 25 == 0 or (index + 1) % 568 == 0:
            print(f"{stage} step {index+1} {row}", flush=True)


def targets(ctx, root, common, model, readout, train, loader, run):
    keys = rank_order(train, ctx.rank, common["steps"])
    blocks, history = [], []
    anchors = [] if common.get("study") == "pr57" else None
    _barrier(ctx)
    started = perf_counter()
    with closing(iter(loader)) as reader:
        for i in range(common["steps"]):
            tic = perf_counter()
            batch = _fetch(reader, keys, i, ctx)
            with coordinated(ctx, "paired interventions"):
                rows = target_step(ctx, model, readout, batch, common["seed"], i,
                                   **({"anchor_blocks": anchors} if anchors is not None else {}))
                blocks.append(rows)
                ex, rp = rows["exchange"], rows["replay"]
                _log(ctx, run, history, loader, i,
                     dict(local_active=int((ex != 0).sum()), local_flips=int((ex * rp == -1).sum())),
                     tic, "target_rank0")
    _barrier(ctx)
    elapsed = perf_counter() - started
    with coordinated(ctx, "sealing training-only labels"):
        save_labels(root, ctx.rank, keys, common, blocks)
        if anchors is not None:
            from .dense_retention_cache import save

            save(root, ctx.rank, keys, common, anchors)
    result, decision = {}, None
    with coordinated(ctx, "joining training labels"):
        if ctx.is_main:
            decision = finalize(root, train, common)
            result.update({f"{part}/{k}": v for part in ("full", "primary")
                           for k, v in decision[part].items()})
            result.update({f"prep/{k}": v for k, v in _times(history, elapsed).items()})
    return history, result, decision


def _fit_arm(info):
    if info["role"] == "smoke":
        if info.get("study") == "pr57":
            return "combined"
        if info.get("study") == "pr56":
            return "flip_replay"
        return "live_replay" if info.get("study") == "pr55" else "replay"
    return info["arm"]


def _diagnostic(ctx, train, hashes, seed):
    """One untouched final fit batch, never a calibration or validation example."""
    from .dense_credit import STEPS

    loader = loader_for("ray-cached", train, hashes, seed, ctx, BATCH, 2, start=STEPS - 1)
    keys = rank_order(train, ctx.rank, STEPS)[-LOCAL:]
    with closing(iter(loader)) as reader:
        return _fetch(reader, keys, 0, ctx)


def _verify_counts(arm, history, decision, *, weight=False, retention=False):
    if retention:
        from .dense_retention_audit import check_rows

        check_rows(arm, history, decision["anchors"]["counts"])
        return
    if weight:
        from .dense_credit_protocol import WEIGHT

        expected = decision["full"]["accepted"] if WEIGHT.period(arm) else 0
        for key, field in (("weight_accepted", "accepted"), ("weight_flips", "reversed")):
            if sum(row[key] for row in history) != decision["full"][field]:
                raise ValueError("Weighting changed the paired cohort")
        if sum(row["active"] for row in history) != expected:
            raise ValueError("Weighting changed the denominator")
        return
    if arm.startswith("live_"):
        for i, row in enumerate(history):
            if (not 0 <= row["active"] <= BATCH or (i % 8 and row["active"])):
                raise ValueError("Live decision outside the registered batches")
        return
    expected = decision["primary" if cadence(arm) == 8 else "full"]["accepted"]
    if sum(row["active"] for row in history) != (expected if cadence(arm) else 0):
        raise ValueError("Training used the wrong auxiliary cohort")


def fit(ctx, root, info, model, head, readout, train, loader, data, decision, run, *, hashes=None):
    seed = info["seed"]
    arm = _fit_arm(info)
    live_study = info.get("study") == "pr55"
    observe = live_study and (arm == "control" or info["role"] == "smoke")
    diagnostic = _diagnostic(ctx, train, hashes, seed) if observe else None
    update = step
    if info.get("study") == "pr57":
        from .dense_retention import step as update
    elif info.get("study") == "pr56":
        from .dense_weight import step as update
    elif arm.startswith("live_"):
        from .dense_live import step as update
    keys = rank_order(train, ctx.rank, info["steps"])
    head.requires_grad_(True)
    optimizer = optimizer_for(head)
    history, metrics = [], {}
    _barrier(ctx)
    started = perf_counter()
    with closing(iter(loader)) as reader:
        for i in range(info["steps"]):
            tic = perf_counter()
            batch = _fetch(reader, keys, i, ctx)
            local = subset(data, slice(i * LOCAL, (i+1) * LOCAL))
            shadow_metrics = {}
            if observe and i in (0, 136, 280, 424, 560):
                from .dense_live_shadow import shadow

                start = perf_counter()
                probe = shadow(ctx, model, head, readout, optimizer, batch, diagnostic, local, seed, i)
                synchronize(ctx.device)
                shadow_metrics = {f"shadow_{k}": v for k, v in probe.items()}
                shadow_metrics["shadow_wall_s"] = perf_counter() - start
            values = update(ctx, model, head, readout, optimizer, batch, local, seed, arm, i)
            values.update(shadow_metrics)
            _log(ctx, run, history, loader, i, values, tic, "fit")
            if (i+1) % 142 == 0 or i+1 == info["steps"] or (info["role"] == "smoke" and i == 1):
                optimizer = recovery(root, info, ctx, head, optimizer, i + 1)
    _barrier(ctx)
    elapsed = perf_counter() - started
    head.requires_grad_(False)
    with coordinated(ctx, "checking exact exposures"):
        if ctx.is_main:
            active = sum(x["active"] for x in history)
            _verify_counts(arm, history, decision, weight=info.get("study") == "pr56",
                           retention=info.get("study") == "pr57")
            total = sum(x["pixels"] for x in history)
            metrics = dict(
                updates=len(history), exposures=BATCH * len(history), active=active, pixels=total,
                task_ce=sum(x["pixels"] * x["task_ce"] for x in history) / total,
                pair_loss=sum(x["active"] * x["pair_loss"] for x in history) / max(active, 1),
                matched_slots=sum(x["step_matches"] for x in history) / (len(history) * BATCH),
                grad_mean=float(np.mean([x["grad_norm"] for x in history])),
                grad_max=max(x["grad_norm"] for x in history), **_times(history, elapsed))
    return history, {f"train/{k}": v for k, v in metrics.items()}


def profile(ctx, root, info, model, head, initial, readout, train, hashes, data):
    """Only after evaluation. Rerun from step zero, include update index 8 in capture."""
    from .wandb_xprof import XProfCapture

    seed, arm = info["seed"], info["arm"]
    keys = rank_order(train, ctx.rank, info["steps"])
    labels = [f"{arm}_r{r}" for r in range(4)]
    arm = _fit_arm(info)
    update = step
    if info.get("study") == "pr57":
        from .dense_retention import step as update
    elif info.get("study") == "pr56":
        from .dense_weight import step as update
    elif arm.startswith("live_"):
        from functools import partial
        from .dense_live import step as live_step

        # XProf measures the actual treatment without the survival-only teacher.
        update = partial(live_step, audit=False)
    loader = loader_for("ray-cached", train, hashes, seed, ctx, BATCH, 2)
    if info.get("study") in ("pr56", "pr57"):
        from .dense_ray import bounded

        loader = bounded(loader, 9)
    folder = root / "xprof" / f"rank-{ctx.rank}"
    final = fingerprint(head)
    if data is not None:
        head.load_state_dict(initial)
        head.requires_grad_(True)
        optimizer = optimizer_for(head)
        checksum = _checksum(root / "selector.pt")
    _barrier(ctx)
    with (closing(iter(loader)) as reader,
          XProfCapture(ctx.device, root.name, 8, enabled=True, start_step=3,
                       active_steps=5, profile_dir=folder) as trace):
        for i in range(9):
            # One untimed primer makes step 8 the final profiled step.
            def replay():
                batch = _fetch(reader, keys, i, ctx)
                if data is None:
                    with coordinated(ctx, "profiling paired interventions"):
                        extra = {"anchor_blocks": []} if info.get("study") == "pr57" else {}
                        target_step(ctx, model, readout, batch, seed, i, **extra)
                else:
                    local = subset(data, slice(i * LOCAL, (i+1) * LOCAL))
                    update(ctx, model, head, readout, optimizer, batch, local, seed, arm, i)
                synchronize(ctx.device)

            if i == 0:
                replay()
            else:
                with trace.step_context(i-1, label=labels[ctx.rank]):
                    replay()
    _barrier(ctx)
    with coordinated(ctx, "restoring measured state"):
        if data is not None:
            head.requires_grad_(False)
            if _checksum(root / "selector.pt") != checksum:
                raise ValueError("Profiling mutated the saved selector")
            restore_progress(root / "selector.pt", digest(info), head, optimizer_for(head), info["steps"])
        if fingerprint(head) != final:
            raise ValueError("Selector state changed after profiling")
    return trace, labels
