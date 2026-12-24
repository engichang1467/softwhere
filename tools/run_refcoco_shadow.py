"""Standalone four-rank scalar shadow audit of completed private #71 score roots.

Run under the same torchrun environment and pinned scoring implementation. Supply
--runs ROOT [ROOT ...] --data-dir ... --pilot ... --lookwhere-checkpoint ...
--output NEW_PRIVATE_ROOT --photos-per-rank N [--seeds 42] [--arms C D].
All decoding settings come from the score registrations. One first pair per
selected photo, with its original batch companions. Each K/checkpoint is a
separate sensitivity diagnostic. No pooling, official splits or production gate.

Resume with the identical selection and --resume. A committed cell is a directory
containing four bound receipts and a recomputable summary. Interrupted work stays
in private turn directories and is never counted. Check torchrun exit separately.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
from functools import lru_cache
import gc
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace

import torch

from tools import refcoco_shadow_panel as shadow


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("data-dir", "pilot", "lookwhere-checkpoint", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--runs", action="extend", nargs="+", required=True, type=Path)
    p.add_argument("--photos-per-rank", type=int, required=True)
    p.add_argument("--seeds", nargs="+", type=int, choices=(42, 43))
    p.add_argument("--arms", nargs="+", choices=list("ABCDX"))
    p.add_argument("--cache-dir")
    p.add_argument("--device")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)
    if args.photos_per_rank < 1 or any(x and len(set(x)) != len(x) for x in (args.seeds, args.arms)):
        p.error("Require a positive photo quota and distinct filters")
    return args


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _private(path, *, directory=False):
    _require(not path.is_symlink() and (path.is_dir() if directory else path.is_file())
             and path.stat().st_uid == os.geteuid() and not path.stat().st_mode & 0o077,
             "Missing or nonprivate shadow or score receipt")


def _read(path):
    _private(path)

    def unique(items):
        obj = dict(items)
        _require(len(items) == len(obj), "Duplicate receipt field")
        return obj

    return json.loads(path.read_text(), object_pairs_hook=unique)


def _paths(args):
    out = args.output
    _require(out.name not in ("", "..") and not out.is_symlink() and out.exists() == args.resume,
             "Use a fresh private job root or explicitly resume")
    if args.resume:
        _private(out, directory=True)
    roots = [r.resolve() for r in args.runs]
    for i, path in enumerate(roots):
        _private(args.runs[i], directory=True)
        _require(all(not (path.is_relative_to(r) or r.is_relative_to(path)) for r in roots[:i]),
                 "Overlapping score roots")
    for path in (*roots, args.pilot, args.data_dir, args.lookwhere_checkpoint, args.cache_dir):
        if path is not None:
            src = Path(path).resolve()
            _require(not out.resolve().is_relative_to(src) and not src.is_relative_to(out.resolve()),
                     "Shadow output must be disjoint from scoring and input roots")


def _settings(args, root, reg):
    # Never import a decoder or open a split selected by an unchecked receipt.
    _require(reg["mode"] == "score" and reg["decoder"] == "batched" and reg["phase"] is None
             and reg["world_size"] == 4 and reg["study"] in ("pathways", "refcoco")
             and reg["split"] in ("development", "engineering") and reg["budget"] in (16, 32, 72),
             "Require a supported fixed-cache development or engineering score registration")
    _require(all(type(reg[k]) is bool for k in ("record_geometry", "reuse_vision", "scalar_shadow",
                                                "parallel_score"))
             and (not reg["record_geometry"] or reg["study"] == "refcoco")
             and all(type(reg[k]) is int and reg[k] > 0 for k in ("update", "batch_size", "prompt_width",
                                                                   "budget", "world_size"))
             and (reg["limit"] is None or type(reg["limit"]) is int and reg["limit"] >= 4),
             "Invalid score settings")
    tags = reg["tags"]
    _require(isinstance(tags, list) and tags and all(re.fullmatch(r"4[23]-[ABCDX]", t) for t in tags),
             "Invalid score tags")
    arms = list(dict.fromkeys(t[-1] for t in tags))
    seeds = list(dict.fromkeys(int(t[:2]) for t in tags))
    _require(tags == [f"{s}-{a}" for s in seeds for a in arms]
             and (reg["study"] != "pathways" or set(arms) <= {"B", "D"}), "Invalid arm grid")
    fields = ("mode", "decoder", "split", "budget", "study", "update", "batch_size", "prompt_width",
              "limit", "record_geometry", "reuse_vision", "scalar_shadow", "parallel_score")
    return SimpleNamespace(data_dir=args.data_dir, pilot=args.pilot, cache_dir=args.cache_dir,
                           lookwhere_checkpoint=args.lookwhere_checkpoint, output=root, arms=arms,
                           seeds=seeds, **{k: reg[k] for k in fields})


def _prepare(args, driver, rank, locks):
    _paths(args)
    common = panel = None
    specs, sources, cells, checkpoints = {}, {}, {}, {}
    for number, root in enumerate(args.runs):
        if rank == 0:
            fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            locks.callback(os.close, fd)
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        reg = _read(root / "registration.json")
        options = _settings(args, root, reg)
        report = _read(root / "report.json")
        source = driver.fingerprint(reg)
        _require(report["status"] == "diagnostic" and report["registration_sha256"] == source
                 and source not in sources, "Wrong or duplicate score source")
        key = [reg[k] for k in ("audit", "teacher", "panel", "split", "limit", "update",
                                "batch_size", "prompt_width", "reuse_vision")]
        if panel is None:
            common = key
            panel = driver.panel(driver.load_manifest(args.data_dir, options.split), options.split, options.limit)
        _require(common == key, "Incompatible panels, updates or decoder settings")
        _require(len(panel[1]) >= 4*args.photos_per_rank, "Insufficient photos for four equal quotas")
        # Verify every batch (including companions, details and first-pair shadows)
        # and the final report once per root, distributing the CPU cost across ranks.
        if number % 4 == rank:
            actual, _ = driver._register(options, panel, driver._adapter(options))
            _require(driver.fingerprint(actual) == source, "Scoring code, data or checkpoint drift")
            _require(driver.fingerprint(driver._merge(root, panel, reg)) == driver.fingerprint(report),
                     "Incomplete or changed score root")
        sources[source] = dict(report=driver.digest(root / "report.json"), panel=reg["panel"],
                               audit=reg["audit"], teacher=reg["teacher"], update=reg["update"],
                               code=reg["code"], split=reg["split"], limit=reg["limit"])
        opts = {k: reg[k] for k in ("study", "split", "budget", "batch_size", "prompt_width",
                                    "record_geometry", "reuse_vision")}
        opts["photos_per_rank"] = args.photos_per_rank
        for tag in reg["tags"]:
            seed, arm = int(tag[:2]), tag[-1]
            if (args.seeds and seed not in args.seeds) or (args.arms and arm not in args.arms):
                continue
            name = f"{tag}-{options.study}-K{options.budget}"
            _require(name not in cells, "Duplicate shadow checkpoint and budget")
            if tag not in specs:
                specs[tag] = driver.checkpoint_spec(options, seed, arm, reg["teacher"], update=options.update)
            spec = specs[tag]
            checkpoint = reg["checkpoints"][tag]
            _require(checkpoints.setdefault(tag, checkpoint) == checkpoint, "Checkpoint differs across budgets")
            identity = driver.fingerprint([checkpoint, spec[2], spec[3], spec[-1]])
            _require(identity == reg["specs"][tag] and spec[2]["seed"] == seed and spec[2]["arm"] == arm,
                     "Mismatched checkpoint identity")
            cells[name] = dict(source=source, checkpoint=checkpoint, tag=tag, options=opts,
                               binding=shadow._binding(SimpleNamespace(pilot=spec[2]), panel))
    _require(specs and (not args.arms or set(args.arms) == {t[-1] for t in specs})
             and (not args.seeds or set(args.seeds) == {int(t[:2]) for t in specs})
             and (not (args.arms and args.seeds)
                  or len(specs) == len(args.arms)*len(args.seeds)), "Missing requested seed or arm")
    _require({c["source"] for c in cells.values()} == set(sources), "Unused score root")
    windows = []
    for r in range(4):
        planned = shadow.plan(panel, split=options.split, rank=r, photos_per_rank=args.photos_per_rank,
                              batch_size=options.batch_size)
        batches = driver.batches(panel, r, options.batch_size)
        _require(all(tuple(batches[w.batch]) == w.tasks for w in planned), "Changed batch companions")
        windows.append(dict(count=len(planned), sha256=driver.fingerprint(planned)))
    job = dict(schema="refcoco-shadow-v1", sources=sources, cells=cells, windows=windows,
               code=[driver.digest(Path(p)) for p in (__file__, shadow.__file__)])
    return dict(job=job, sha256=driver.fingerprint(job)), panel, specs


def _combine(driver, folder, name, registration):
    key = registration["sha256"]
    job = registration["job"]
    cell = job["cells"][name]
    _private(folder, directory=True)
    _require({p.name for p in folder.glob("rank-*")} == {f"rank-{r}.json" for r in range(4)},
             "Incomplete or duplicate ranks")
    hashes, receipts = [], []
    for rank in range(4):
        record = _read(folder / f"rank-{rank}.json")
        row = record["receipt"]
        expected = dict(cell["options"], rank=rank, batches=job["windows"][rank]["count"],
                        binding=cell["binding"])
        _require(set(row) == set(expected) | {"conditions", "effects"}
                 and driver.fingerprint({k: row[k] for k in expected}) == driver.fingerprint(expected)
                 and record["sha256"] == driver.fingerprint([key, name, rank, row]),
                 "Unbound or altered shadow shard")
        receipts.append(row)
        hashes.append(record["sha256"])
    return dict(registration_sha256=key, cell=name, source=cell["source"], checkpoint=cell["checkpoint"],
                ranks=hashes, counts=shadow.summarize(receipts))


def _readback(driver, output, registration):
    _private(output, directory=True)
    _require(driver.fingerprint(_read(output / "registration.json")) == driver.fingerprint(registration),
             "Shadow registration changed")
    results = {}
    for name in sorted(registration["job"]["cells"]):
        folder = output / name
        if folder.exists() or folder.is_symlink():
            summary = _combine(driver, folder, name, registration)
            _require(driver.fingerprint(_read(folder / "complete.json")) == driver.fingerprint(summary),
                     "Shadow seal changed")
            results[name] = summary
    report = dict(status="diagnostic", registration_sha256=registration["sha256"], cells=results)
    path = output / "report.json"
    if path.exists() or path.is_symlink():
        _require(results.keys() == registration["job"]["cells"].keys()
                 and driver.fingerprint(_read(path)) == driver.fingerprint(report),
                 "Inconsistent previous shadow report")
    return report


def _recheck(args, driver, registration, specs):
    sources = registration["job"]["sources"]
    remaining = set(sources)
    for root in args.runs:
        key = driver.fingerprint(_read(root / "registration.json"))
        _require(key in remaining and driver.digest(root / "report.json") == sources[key]["report"],
                 "Source score receipts changed")
        remaining.remove(key)
    common = next(iter(sources.values()))
    _require(not remaining and driver.digest(args.data_dir / "audit.json") == common["audit"]
             and driver.digest(args.lookwhere_checkpoint) == common["teacher"], "Input audit changed")
    checkpoints = {tag: driver.digest(spec[1]) for tag, spec in specs.items()}
    _require(all(checkpoints[c["tag"]] == c["checkpoint"] for c in registration["job"]["cells"].values()),
             "Checkpoint changed during shadow audit")


@torch.inference_mode()
def run(args, ctx, driver):
    """One independent model replica per rank. Rendezvous only at fixed boundaries."""
    together = driver._together
    device = ctx.device
    with ExitStack() as locks:
        with together(device, "shadow sources"):
            _require(ctx.enabled and ctx.world_size == 4 and ctx.rank == ctx.local_rank
                     and ctx.is_main == (ctx.rank == 0) and 0 <= ctx.rank < 4
                     and device.type == "tpu" and ctx.backend == "tpu_dist",
                     "Expected a single four-rank TorchTPU host")
            registration, data, specs = _prepare(args, driver, ctx.rank, locks)
        with together(device, "shadow consensus"):
            driver._consensus([registration, str(args.output.resolve()), args.resume], ctx)
        cells = registration["job"]["cells"]

        @lru_cache(maxsize=8)
        def read(i):
            return driver.pixels(args.data_dir, data[0][i])

        with driver._workspace(args, ctx, registration) as staging:
            with together(device, "shadow resume"):
                _private(staging, directory=True)
                previous = _readback(driver, args.output, registration)["cells"]
                pending = sorted(set(cells) - set(previous))
            with together(device, "shadow decisions"):
                driver._consensus([pending, staging.name], ctx)

            # One restore per pilot checkpoint across all K and condition families.
            # Each rank may have different numbers of batches or generated tokens.
            # Group like connector and selector graphs, then vary only K.
            tags = {cells[name]["tag"] for name in pending}
            for tag in sorted(tags, key=lambda t: ("ACXBD".index(t[-1]), t[:2])):
                selected = [name for name in pending if cells[name]["tag"] == tag]
                with together(device, "shadow restore"):
                    driver.seed_all(int(tag[:2]), device)
                    model, processor = driver.restore(specs[tag], device)
                    _require(model.pilot == specs[tag][2] and not model.training, "Wrong restored model")
                    if ctx.is_main:
                        # A bad restore must never become a resumable cell even
                        # if the original files are later put back in place.
                        first = cells[selected[0]]
                        source = registration["job"]["sources"][first["source"]]
                        _require(driver.digest(specs[tag][1]) == first["checkpoint"]
                                 and driver.digest(args.lookwhere_checkpoint) == source["teacher"],
                                 "Changed weights during restore")
                for name in selected:
                    cell = cells[name]
                    folder = staging / name
                    with together(device, "shadow inference"):
                        folder.mkdir(mode=0o700, exist_ok=True)
                        _private(folder, directory=True)
                        row = shadow.audit_rank(model, processor, data, read, rank=ctx.rank, **cell["options"])
                        driver.synchronize(device)
                        sha = driver.fingerprint([registration["sha256"], name, ctx.rank, row])
                        driver._write(folder / f"rank-{ctx.rank}.json", dict(receipt=row, sha256=sha))
                    with together(device, "shadow seal"):
                        if ctx.is_main:
                            result = _combine(driver, folder, name, registration)
                            driver._write(folder / "complete.json", result)
                            final = args.output / name
                            _require(not final.exists() and not final.is_symlink(), "Cell already committed")
                            folder.rename(final)
                with together(device, "shadow release"):
                    del model, processor
                    gc.collect()
                    driver.synchronize(device)

            with together(device, "shadow final readback"):
                if ctx.is_main:
                    _recheck(args, driver, registration, specs)
                    report = _readback(driver, args.output, registration)
                    _require(report["cells"].keys() == cells.keys(), "Incomplete shadow results")
                    target = args.output / "report.json"
                    if not target.exists():
                        driver._write(target, report)
                    _require(driver.fingerprint(_read(target)) == driver.fingerprint(report),
                             "Shadow report readback failed")


def main(argv=None):
    args = parse(argv)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled")
    from textaware import distributed_refcoco as driver

    ctx = driver.init_distributed(args.device)
    try:
        run(args, ctx, driver)
    finally:
        driver.cleanup_distributed()


if __name__ == "__main__":
    main()
