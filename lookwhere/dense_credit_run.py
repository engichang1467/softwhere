"""Opt-in K72 training and batch-one evaluation on the PR44 development split."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import torch

from .dense_audit import digest, write_json
from .dense_credit import BATCH, CLIP, DECAY, LR, STEPS, fingerprint
from .dense_credit_cache import _load, cached, rank_order
from .dense_credit_eval import collect_evaluation, evaluation_rank
from .dense_credit_fit import fit, profile, targets
from .dense_engine import _checksum, _fp32_matmuls
from .dense_loader import loader_for, ray_client
from .dense_credit_protocol import ALL_CELLS, FROZEN, protocol, select_study
from .dense_ray import bounded
from .dense_mask_xprof import xplanes
from .dense_ownership_run import bindings, device_record, profile_receipt
from .dense_physical_run import set_inputs
from .dense_replay import _barrier, _open_output, _prepare
from .dense_shift_inputs import archived, check_sources
from .dense_shift_run import _probe, coordinated
from .device_utils import cleanup_distributed, cpu_state_dict, init_distributed


def authenticate(args, ctx, model, train, evaluation, cfg, groups):
    seed, arm, smoke = args.seed, args.arm, args.arm == "smoke"
    source = archived((args.shared, args.dense), args.manifest, groups, seed, include_donors=True)
    check_sources(source["config"], cfg)
    keys = [r.id for r in evaluation]
    scenes = [source["scenes"][k] for k in keys]
    order = [r.id for r in train]
    if (source["ids"] != keys or len(keys) != 2019 or len(set(scenes)) != 2010
            or len(set(order)) != BATCH * STEPS or set(order).intersection(keys)
            or digest(order) != cfg["training_order_sha256"]
            or cfg["donor_sha256"] != source["donor_sha256"]):
        raise ValueError("Changed calibration or training membership")
    receipt = source["provenance"]["shared"]["receipt"]
    readout = _probe(args.shared, receipt, seed, ctx.device)
    head = model.transfer.heads[seed - 42]
    if any(p.requires_grad for net in (model, readout) for p in net.parameters()):
        raise ValueError("Expected entirely frozen initial models")
    study = protocol(args.live_study, args.weight_study, getattr(args, "retention_study", False))
    common = dict(commit=cfg["commit"], seed=seed, world_size=ctx.world_size, steps=10 if smoke else STEPS,
                  backend="tpu", train_order=digest(order), calibration_order=digest(keys),
                  batch=BATCH, initial_sha256=fingerprint(head), readout_sha256=receipt["readout_sha256"],
                  inputs_sha256=digest(cfg), lock_sha256=_checksum(Path("uv.lock")),
                  registration_sha256=_checksum(Path(f"docs/{study.document}.md")),
                  grid=37, resolution=518, maps=4, distance=2, patch_budget=72,
                  loader="ray-cached", input_dtype="float32", extractor_amp="bfloat16",
                  task="valid_pixel_ce", deadband=1e-6, gate_temperature=0.25, inference_batch=1)
    if study != FROZEN:
        # Include study identity in the frozen decision cache and recovery digest.
        common["study"] = study.series
    if study.series == "pr57":
        from .dense_retention_audit import CONFIG

        common.update(CONFIG)
    role = arm if arm in ("targets", "smoke") else "train"
    info = dict(common, role=role, arm=arm, optimizer="AdamW", learning_rate=LR, weight_decay=DECAY,
                clip=CLIP, cadence=study.period(arm))
    decision = data = None
    if role == "train":
        keys_train = rank_order(train, ctx.rank, STEPS)
        data, decision = cached(args.targets, ctx.rank, keys_train, common)
        info["labels_sha256"] = digest(decision)
    return readout, head, common, info, keys, scenes, data, decision


def _score(ctx, args, model, readout, evaluation, keys, scenes, metrics, result):
    smoke = args.arm == "smoke"
    _barrier(ctx)
    start = perf_counter()
    with coordinated(ctx, "K72 evaluation"), torch.no_grad():
        evaluation_rank(model, readout, evaluation, args.seed, args.output, ctx.rank, ctx.device, smoke=smoke)
    elapsed = perf_counter() - start
    with coordinated(ctx, "confirming full masks"):
        if ctx.is_main:
            proof = collect_evaluation(args.output, keys, scenes, args.seed, smoke=smoke)
            if (proof["head_sha256"] != result["final_sha256"]
                    or proof["readout_sha256"] != fingerprint(readout)):
                raise ValueError("Evaluation used different model tensors")
            write_json(args.output / "evaluation.json", proof)
            result["evaluation_sha256"] = digest(proof)
            result["selector_sha256"] = _checksum(args.output / "selector.pt")
            metrics.update(proof["metrics"])
            metrics["eval/wall_s"] = elapsed


def publish(run, root, info, metrics, result, history):
    """Send aggregate data only. Private checkpoints and image-level shards stay local."""
    import wandb

    name = f"credit-{info['seed']}-{info['arm']}-{run.id}"
    artifact = wandb.Artifact(name, type=f"{info.get('study', 'pr54')}-evidence")
    for stem, payload in (("metrics", dict(config=info, metrics=metrics)), ("config", info),
                          ("history", history)):
        write_json(root / f"{stem}.json", payload)
    for filename in ["metrics.json", "config.json", "history.json", "profiles.json"]:
        artifact.add_file(str(root / filename), name=filename)
    run.log_artifact(artifact)
    run.log(metrics)
    run.summary.update(metrics)
    result.update(metrics=metrics, config=info, metrics_sha256=_checksum(root / "metrics.json"),
                  history_sha256=_checksum(root / "history.json"), profiles_sha256=_checksum(root / "profiles.json"),
                  run_id=run.id, url=run.url, artifacts=[name, f"xprof-{run.id}"])


def execute(args, ctx):
    from .wandb_xprof import finish_distributed_run, init_wandb_run

    seed, arm, root = args.seed, args.arm, args.output
    model, train, evaluation, hashes, _, cfg, groups = _prepare(args, ctx)
    with coordinated(ctx, "authenticating PR44 inputs and frozen targets"):
        readout, head, common, info, keys, scenes, data, decision = authenticate(
            args, ctx, model, train, evaluation, cfg, groups)
        initial = {k: v.clone() for k, v in cpu_state_dict(head).items()}
    _open_output(root, info, False, ctx)
    result, history, metrics = {}, {}, {}
    with init_wandb_run(name=f"credit-{seed}-{arm}", job_type="dense-replay", device=ctx.device,
                        config=info, enabled=ctx.is_main, tags=["ade150", info.get("study", "pr54"), arm]) as run:
        with coordinated(ctx, "binding the slice"):
            write_json(root / f"chip-{ctx.rank}.json", device_record(ctx.rank))
        with coordinated(ctx, "checking four physical ranks"):
            chips = bindings(root)
        print(f"Verified {seed} {arm} on chip {ctx.rank}", flush=True)
        with ray_client("ray-cached"), _fp32_matmuls():
            loader = loader_for("ray-cached", train, hashes, seed, ctx, BATCH, 2)
            if args.weight_study or common.get("study") == "pr57":
                loader = bounded(loader, common["steps"])
            if arm in ("targets", "smoke"):
                history["targets"], metrics, decision = targets(
                    ctx, root, common, model, readout, train, loader, run)
                with coordinated(ctx, "checking detached targets"):
                    if fingerprint(head) != common["initial_sha256"]:
                        raise ValueError("Target generator moved the selector")
                    if arm == "smoke":
                        data = _load(root / f"decisions-{ctx.rank}.npz", ctx.rank,
                                     rank_order(train, ctx.rank, common["steps"]), common)
                        if common.get("study") == "pr57":
                            from .dense_retention_cache import load

                            train_keys = rank_order(train, ctx.rank, common["steps"])
                            data.update(load(root, ctx.rank, train_keys, common, decision))
            if arm != "targets":
                history["train"], fit_metrics = fit(
                    ctx, root, info, model, head, readout, train, loader, data, decision, run,
                    hashes=hashes)
                metrics.update(fit_metrics)
                result["final_sha256"] = fingerprint(head)
                _score(ctx, args, model, readout, evaluation, keys, scenes, metrics, result)
            if ctx.is_main:
                result["labels_sha256"] = digest(decision)
                print(f"Measured {arm} {seed} {metrics}", flush=True)
            # Separate profile replay. Smoke uses the same replay ordering.
            trace, labels = profile(ctx, root, info, model, head, initial,
                                    readout, train, hashes, data)
        with coordinated(ctx, "validating bindings and publishing evidence"):
            if device_record(ctx.rank) != chips[ctx.rank]:
                raise ValueError("Changed TPU binding")
            if ctx.is_main:
                profiles = profile_receipt(root, labels)
                write_json(root / "profiles.json", profiles)
                trace.log_to_wandb(run, title=f"K72 {arm} · seed {seed}", xplanes=xplanes(root, profiles))
                if trace.xprof_data is None:
                    raise RuntimeError("Missing XProf summary")
                result["bindings_sha256"] = digest(chips)
                publish(run, root, info, metrics, result, history)
    finish_distributed_run(ctx)
    with coordinated(ctx, "closing run"):
        if ctx.is_main:
            write_json(root / "complete.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--seed", type=int, choices=(42, 43), required=True)
    parser.add_argument("--arm", choices=ALL_CELLS, required=True)
    select_study(parser)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--targets", type=Path)
    args = parser.parse_args()
    arms = protocol(args.live_study, args.weight_study, getattr(args, "retention_study", False)).arms
    if args.arm not in ("smoke", "targets", *arms):
        parser.error("Arm incompatible with the selected protocol")
    if (args.arm in arms) != (args.targets is not None):
        parser.error("Supply --targets only to training arms")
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
