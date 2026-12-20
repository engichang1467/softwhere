"""Score a fully specified offset policy after the authenticated geometric screen."""
import argparse
import os
from pathlib import Path
from time import perf_counter, time

import numpy as np
import torch

from .dense_audit import digest, write_json
from .dense_credit import fingerprint
from .dense_credit_reference import _SCORE, _score
from .dense_credit_run import publish
from .dense_engine import _checksum, _fp32_matmuls
from .dense_hybrid_latency import _rgb
from .dense_mask_xprof import xplanes
from .dense_ownership_run import bindings, device_record, profile_receipt
from .dense_parity import _read
from .dense_physical_run import set_inputs
from .dense_replay import _barrier, _open_output, _prepare
from .dense_shift_inputs import archived, check_sources
from .dense_shift_run import _probe, coordinated
from .dense_tile_contract import TILE, REPORT, config, order, score_row, verify_scope
from .dense_tile_eval import collect, evaluation_rank
from .dense_tile_policy import TileRequest, ARMS
from .dense_tile_screen import require_screen
from .device_utils import cleanup_distributed, init_distributed, synchronize

REFERENCES = dict(grid="grid", native="frozen", matched="lookwhere")


def check_panel(observed, reference):
    """Compare all four PR53 witnesses including actual sparse-token fingerprints."""
    for k in ("sites", "features", "masks", "counts"):
        x = np.stack([observed["intersection"], observed["union"]], 1) if k == "counts" else observed[k]
        if len(x) not in (8, 2019) or len(reference[k]) != 2019 or not np.array_equal(x, reference[k][:len(x)]):
            raise ValueError(f"PR53 B1 {k} did not reproduce")


def authenticate(args, ctx, model, train, evaluation, cfg, groups):
    s, base = args.seed, args.archives
    source = archived((args.shared, args.dense), args.manifest, groups, s, include_donors=True)
    check_sources(source["config"], cfg)
    keys = [r.id for r in evaluation]
    scenes = [source["scenes"][k] for k in keys]
    if (tuple(ARMS) != TILE.arms or ctx.world_size != 4 or ctx.device.type != "tpu"
            or len(train) != 18176 or len(keys) != 2019 or len(set(scenes)) != 2010
            or keys != source["ids"] or digest([r.id for r in train]) != cfg["training_order_sha256"]
            or cfg["donor_sha256"] != source["donor_sha256"]):
        raise ValueError("Different hardware or PR44 population")
    receipt = source["provenance"]["shared"]["receipt"]
    readout = _probe(args.shared, receipt, s, ctx.device)
    if any(p.requires_grad for net in (model, readout) for p in net.parameters()):
        raise ValueError("Expected frozen model and readout")
    screen = base / "tile-screen.json"
    if screen.is_symlink() or _checksum(screen) != os.environ.get("TILE_SCREEN_SHA256"):
        raise ValueError("Screen differs from launch receipt")
    require_screen(_read(screen), cfg["commit"])
    info = config(s, args.arm, dict(
        commit=cfg["commit"], initial_sha256=fingerprint(model.transfer.heads[s - 42]),
        inputs_sha256=digest(cfg), calibration_order=digest(keys), probe_sha256=fingerprint(readout),
        readout_sha256=receipt["readout_sha256"], lock_sha256=_checksum(Path("uv.lock")),
        registration_sha256=_checksum(Path(f"docs/{TILE.document}.md")),
        reference_sha256=_SCORE[s], capacity_sha256=_checksum(screen)))
    reference = None
    if ctx.is_main and (args.arm in REFERENCES or args.arm == "smoke"):
        reference = _score(base / f"pr53-score{s}" / f"budget-{s}", keys, s, return_panel=True)
    return TileRequest(model.eval(), readout.eval(), s, ctx.device), keys, scenes, info, reference


def score(ctx, root, request, evaluation, keys, scenes, info, reference, run):
    proof, rows, windows = {}, [], []
    s, smoke = info["seed"], info["role"] == "smoke"
    for i, arm in enumerate(order(s, info["arm"])):
        path = root / arm
        with coordinated(ctx, "opening exclusive score shards"):
            if ctx.is_main:
                path.mkdir(mode=0o700)
        _barrier(ctx)
        unix, start = time(), perf_counter()
        with coordinated(ctx, "batch one recipient scoring"):
            evaluation_rank(request, evaluation, s, arm, path, ctx.rank, smoke=smoke)
        _barrier(ctx)
        elapsed = perf_counter() - start
        windows.append([unix, time()])
        with coordinated(ctx, "joining masks, features and ordered IDs"):
            if ctx.is_main:
                data, receipt = collect(path, keys, scenes, s, arm, smoke=smoke)
                if receipt["head_sha256"] != info["initial_sha256"] or receipt["probe_sha256"] != info["probe_sha256"]:
                    raise ValueError("Mismatched model fingerprints")
                if arm in REFERENCES:
                    check_panel(data, reference[REFERENCES[arm]])
                proof[arm] = receipt
                rows.append(score_row(i, arm, receipt["metrics"], elapsed))
                run.log({"score/" + k: v for k, v in rows[-1].items()})
                print("Verified", s, arm, rows[-1], flush=True)
    if not ctx.is_main:
        return None
    total, wall = sum(x["images"] for x in rows), sum(x["seconds"] for x in rows)
    metrics = {"eval/images": total, "eval/wall_s": wall, "eval/images_s": total / wall,
               "audit/exact": 1, "audit/requests": total}
    if not smoke:
        for name in REPORT:
            key = "eval/" + name
            metrics[key] = proof[info["arm"]]["metrics"][key]
    return metrics, {"score": rows}, proof, windows


def profile(ctx, request, evaluation, info, root):
    """Only replay after measurement. Each rank owns distinct decoded recipients."""
    from .wandb_xprof import XProfCapture

    labels = [f"{info['arm']}_r{r}" for r in range(4)]
    method = info["profile_method"]
    with coordinated(ctx, "preparing the independent profile"):
        records = evaluation[:8] if info["role"] == "smoke" else evaluation[:36]
        inputs = [(_rgb(r), r.id) for r in records[ctx.rank::4]]
    _barrier(ctx)
    with XProfCapture(ctx.device, root.name, 8, enabled=True, start_step=3, active_steps=5,
                      profile_dir=root / "xprof" / f"rank-{ctx.rank}") as trace:
        request.predict(*inputs[0], method)
        synchronize(ctx.device)
        for i in range(8):
            with trace.step_context(i, label=labels[ctx.rank]):
                request.predict(*inputs[(i + 1) % len(inputs)], method)
                synchronize(ctx.device)
    _barrier(ctx)
    return trace, labels


@torch.no_grad()
def execute(args, ctx):
    from .wandb_xprof import finish_distributed_run, init_wandb_run

    s, name, root = args.seed, args.arm, args.output
    model, train, evaluation, _, _, cfg, groups = _prepare(args, ctx)
    with coordinated(ctx, "authenticating preflight and model"):
        request, keys, scenes, info, reference = authenticate(args, ctx, model, train, evaluation, cfg, groups)
    _open_output(root, info, False, ctx)
    with init_wandb_run(name=f"tile-{s}-{name}", job_type="dense-replay", device=ctx.device,
                        config=info, enabled=ctx.is_main, tags=["ade150", TILE.series, name]) as run:
        with coordinated(ctx, "binding the slice"):
            write_json(root / f"chip-{ctx.rank}.json", device_record(ctx.rank))
        with coordinated(ctx, "checking four physical ranks"):
            chips = bindings(root)
        with _fp32_matmuls():
            measured = score(ctx, root, request, evaluation, keys, scenes, info, reference, run)
            with coordinated(ctx, "checking exposure"):
                if ctx.is_main:
                    metrics, history, proof, windows = measured
                    write_json(root / "score-windows.json", windows)
                    verify_scope(info, metrics, history)
                    write_json(root / "evaluation.json", proof)
            trace, labels = profile(ctx, request, evaluation, info, root)
        with coordinated(ctx, "verifying no drift"):
            if (device_record(ctx.rank) != chips[ctx.rank]
                    or fingerprint(request.probe) != info["probe_sha256"]
                    or fingerprint(model.transfer.heads[s-42]) != info["initial_sha256"]
                    or _checksum(args.archives / "tile-screen.json") != info["capacity_sha256"]):
                raise ValueError("Placement replay changed its bindings")
        with coordinated(ctx, "publishing verified scores"):
            if ctx.is_main:
                profiles = profile_receipt(root, labels)
                write_json(root / "profiles.json", profiles)
                trace.log_to_wandb(run, title=f"K72 local placement · {name} · {s}", xplanes=xplanes(root, profiles))
                if trace.xprof_data is None:
                    raise RuntimeError("Missing XProf summary")
                result = dict(bindings_sha256=digest(chips), evaluation_sha256=digest(proof),
                              windows_sha256=_checksum(root / "score-windows.json"))
                publish(run, root, info, metrics, result, history)
    finish_distributed_run(ctx)
    with coordinated(ctx, "sealing tile replay"):
        if ctx.is_main:
            write_json(root / "complete.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--seed", type=int, choices=(42, 43), required=True)
    parser.add_argument("--arm", choices=TILE.cells, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.archives = Path("personal")
    set_inputs(args)
    os.umask(0o077)
    ctx = init_distributed()
    try:
        execute(args, ctx)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
