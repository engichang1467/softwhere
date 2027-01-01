"""Frozen #138 reader diagnostics on the previously seen #136 engineering fixture only.

Each rank owns whole photos. A-D cross pixels and prefix at the native ordered
sites. E/F use the #136 teacher layout. G replays the enlarged preview. H
bypasses both inserted residuals without removing the marker or its offset.
Private receipts are never a panel release or a reader qualification decision.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import torch

from device_utils import amp_autocast, synchronize
from textaware import refcoco_menu as menu
from textaware.flamingo import pathway_switch
from textaware.refcoco import Frame, digest, iou, load_manifest, pixels, prompt
from textaware.refcoco_menu import require
from tools import audit_engineering_coverage as geometry
from tools import frozen_b as fb

# Independent terminal pins. Never derive the expected hashes from a local pointer.
TERMINAL = {
    42: dict(
        start=128,
        pointer="714c300a5445fdfc816df638bcc9c80d857bd42e6382497b1b2e0b1db0e37790",
        checkpoint="8289063899c4cfa75d35836e35cfd87490042834cb72a2f7f6f0c4b4364f21fd",
    ),
    43: dict(
        start=128,
        pointer="3b3e18437ebef65871ddf7f88091be4dccc15570f8421f3eedb80912bfbeb4f6",
        checkpoint="692a4e3c03a3d875951ff0597c44e5c6b4a9b5c7b1a8cc8b88d941e542ccc154",
    ),
}
SELECTORS = {
    42: "b7ab2fa93d19224bbfe65358f493864a1efe84a538bcbe25e9b6df13c6ce4575",
    43: "c73b85ac784c27875eaf9f16f1167d59088221b94f7cc0d9a2656b95b1472e58",
}
FIELDS = {"seed", "photo", "expr", "arm", "donor", "valid", "correct",
          "iou", "prediction", "margin", "latency_ms"}


def donor_map(rows):
    """Pair successive indices within each exact rounded layout, before inference."""
    pending = {}
    donors = [None] * len(rows)
    for i, row in enumerate(rows):
        key = Frame(*row["size"]).layout
        j = pending.pop(key, None)
        if j is None:
            pending[key] = i
        else:
            donors[i], donors[j] = j, i
    return donors


def partners(row):
    """Use only recorded pairs, breaking any multiple-foil tie in manifest order."""
    refs = row["expressions"]
    options = defaultdict(list)
    for i, j in row["pairs"]:
        require(0 <= i < len(refs) and 0 <= j < len(refs) and i != j, "bad pair")
        if iou(refs[i]["box"], refs[j]["box"]) == 0:
            require(refs[i]["ann_id"] != refs[j]["ann_id"], "identical foil")
            options[i].append(j)
            options[j].append(i)
    return options


def roster(root):
    fb.receipt(root / "audit.json", geometry.AUDIT)
    fb.receipt(root / "engineering.jsonl", geometry.MANIFEST)
    rows = load_manifest(root, "engineering")
    require(len(rows) == len({r["image_id"] for r in rows}) == 32
            and all(r["split"] == "engineering" and r["expressions"] for r in rows)
            and sum(len(r["expressions"]) for r in rows) == 205
            and sum(len(geometry.distinct(r)) for r in rows) == 74
            and sum(len(r["pairs"]) for r in rows) == 85, "engineering roster drift")
    foils = [partners(r) for r in rows]
    require(sum(len(v) for d in foils for v in d.values()) == 68, "disjoint pair drift")
    return rows, donor_map(rows), foils


def representative(indices, donors, foils):
    """Prefer a donor and a disjoint foil, then any donor, then first local photo."""
    paired = [i for i in indices if donors[i] is not None]
    photo = next((i for i in paired if foils[i]), (paired or indices)[0])
    return photo, min(foils[photo], default=0)


def arms(donor):
    return "AEFGH" if donor is None else "ABCDEFGH"


def restore(args, ctx, seed):
    # Reuse only the #138 construction and checked readback functions. Never
    # dispatch its CLI, smoke backwards, optimizer setup, or checkpoint writer.
    ns = argparse.Namespace(**{**vars(args), "seed": seed, "mode": "cold", "until": 128})
    raw, proc, named, frozen, _ = fb.setup(ns, ctx)
    raw.requires_grad_(False).eval()
    require(frozen == SELECTORS[seed] and fb.STEPS == 128, "wrong native selector")
    folder = args.readers / f"seed-{seed}"

    def recover():
        state, pointer = fb.read_checkpoint(folder, named, seed, frozen, TERMINAL[seed])
        require(pointer["update"] == 128 and state["step"] == 8192, "nonterminal reader")
        return pointer

    pointer = fb.coordinated(ctx, "terminal restore", recover)
    fb.d3.consensus(ctx, pointer)
    fb.check_install(named, None, ctx)
    fb.coordinated(ctx, "frozen reader", lambda: check_frozen(raw, seed))
    return raw, proc


def check_frozen(model, seed):
    require(not any(m.training for m in model.modules())
            and all(not p.requires_grad and p.grad is None for p in model.parameters())
            and fb.fingerprint(model.resampler.head) == SELECTORS[seed], "reader drift")


def tokens(processor, ref, device):
    return {k: t[None].to(device) for k, t in prompt(processor, ref["text"]).items()}


def greedy(model, inputs, **source):
    return model.generate(**inputs, **source, do_sample=False, use_cache=False, max_new_tokens=24)


def extract(model, image, prefix, ids):
    media = model.resampler.extract_sites(image, model.vision_encoder, prefix, ids)
    require(media.shape == (1, 72, model.config.llm_hidden_size)
            and torch.isfinite(media).all().item(), "invalid media")
    return media


def native(model, image):
    """Native NMS order, including any padding. Never sort, filter or rerank it."""
    features = model.get_image_features(image)
    ids = features["patch_indices"]
    fb.validate_sites(ids)
    preview, prefix, _ = menu.preview_and_teacher(model, image)
    media = extract(model, image, prefix, ids)
    require(torch.equal(media, features["media_tokens"]), "native extraction drift")
    return ids, preview, prefix, media


def preflight(model, processor, image, inputs):
    ids, _, _, media = native(model, image)
    again = model.get_image_features(image)
    require(torch.equal(ids, again["patch_indices"]) and torch.equal(media, again["media_tokens"]),
            "native repeat drift")
    options = dict(return_dict_in_generate=True, output_logits=True)
    direct = greedy(model, inputs, pixel_values=image, **options)
    replay = greedy(model, inputs, visual_tokens=media, **options)
    spec = (inputs["input_ids"], set(processor.tokenizer.all_special_ids),
            set(model.generation_config.eos_token_id))
    fb.compare_sequence(direct, replay, *spec)
    fb.compare_sequence(replay, greedy(model, inputs, visual_tokens=media, **options), *spec)


def teacher_sites(teacher, image_cpu, row):
    """Follow PR #136's FP32 CPU ranking, valid-site pool, hash domain and fractional boxes."""
    frame = Frame(*row["size"])
    key = "refcoco-engineering:" + str(row["image_id"])
    _, _, scores = menu.preview_and_teacher(teacher, image_cpu)
    plan = menu.build_menu(scores, frame, image_key=key, seed=42)
    menu.validate_menu(plan, frame, image_key=key, seed=42)
    core = plan["core"]
    control = menu._draw(set(menu.valid_sites(frame)) - set(core), key, 42, "engineering-coverage")
    targets = {}
    for k, box in geometry.distinct(row).items():
        _, tail = geometry.probe(frame, box, core, plan["options"][0], control)
        targets[k] = sorted(core + list(tail))
    return sorted(core + control), targets


def media_for_photo(model, image, other, control):
    ids, preview, prefix, own = native(model, image)
    media = {"A": own, "H": own}
    if other is not None:
        _, donor_prefix, _ = menu.preview_and_teacher(model, other)
        media["B"] = extract(model, other, prefix, ids)
        media["C"] = extract(model, image, donor_prefix, ids)
        media["D"] = extract(model, other, donor_prefix, ids)
    replay = menu.payload_image(image, preview, (), payload="R", interpolation="bilinear")
    media["G"] = extract(model, replay, prefix, ids)
    media["E"] = extract(model, image, prefix, torch.tensor([control], device=image.device))
    return media, prefix


def decode(model, processor, inputs, media, frame, ref, foil, arm):
    from textaware.evaluate_refcoco import score

    tok = processor.tokenizer
    prefix = inputs["input_ids"]
    require(prefix.shape[0] == 1 and inputs["attention_mask"].all().item(), "non-scalar input")
    with pathway_switch(model, attention=arm != "H", feedforward=arm != "H"):
        synchronize(media.device)
        start = time.perf_counter_ns()
        output = greedy(model, inputs, visual_tokens=media)
        synchronize(media.device)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        width = prefix.shape[1]
        require(torch.equal(prefix, output[:, :width]), "generation prefix drift")
        suffix = output[0, width:].tolist()
        require(0 < len(suffix) <= 24, "generation budget drift")
        stops = set(model.generation_config.eos_token_id)
        forbidden = set(tok.all_special_ids) - stops
        well_formed = ((len(suffix) == 24 or suffix[-1] in stops)
                       and stops.isdisjoint(suffix[:-1]) and forbidden.isdisjoint(suffix))
        prediction = None
        if well_formed:
            prediction, _ = frame.parse(tok.decode(suffix, skip_special_tokens=True))
        overlap = 0.0 if prediction is None else float(iou(prediction, ref["box"]))
        margin = None
        if foil is not None:
            # Same recipient prompt, payload and residual setting for both answers.
            true, other = (score(model, tok, inputs, media, frame.encode(r["box"]), prefill=width)
                           for r in (ref, foil))
            margin = float(true - other)
    return dict(valid=prediction is not None, correct=overlap >= .5, iou=overlap,
                prediction=fb.sha(suffix), margin=margin, latency_ms=elapsed)


def measure_photo(model, processor, teacher, args, device, rows, donors, foils, photo, exprs):
    row = rows[photo]
    frame = Frame(*row["size"])
    donor = donors[photo]
    image_cpu = pixels(args.engineering, row)[None]
    control, targets = teacher_sites(teacher, image_cpu, row)
    image = image_cpu.to(device)
    other = None
    if donor is not None:
        require(donor != photo and donors[donor] == photo
                and Frame(*rows[donor]["size"]).layout == frame.layout, "bad reciprocal donor")
        other = pixels(args.engineering, rows[donor])[None].to(device)
        require(not torch.equal(image, other), "identical donor pixels")
    media, prefix = media_for_photo(model, image, other, control)
    target_cache = {}
    results = []
    for j in exprs:
        ref = row["expressions"][j]
        options = foils[photo].get(j)
        foil = row["expressions"][options[0]] if options else None
        inputs = tokens(processor, ref, device)
        k = ref["ann_id"]
        if k not in target_cache:
            ids = torch.tensor([targets[k]], device=device)
            target_cache[k] = extract(model, image, prefix, ids)
        media["F"] = target_cache[k]
        for arm in arms(donor):
            out = decode(model, processor, inputs, media[arm], frame, ref, foil, arm)
            results.append(dict(seed=args.seed, photo=photo, expr=j, arm=arm,
                                donor=donor if arm in "BCD" else None, **out))
    return results


def validate_photo(records, seed, photo, exprs, donor, foils):
    expected = [(j, a) for j in exprs for a in arms(donor)]
    require([(r["expr"], r["arm"]) for r in records] == expected, "incomplete or reordered photo")
    for r in records:
        require(set(r) == FIELDS and r["seed"] == seed and r["photo"] == photo
                and type(r["photo"]) is int and type(r["seed"]) is int
                and (r["donor"] is None or type(r["donor"]) is int)
                and r["donor"] == (donor if r["arm"] in "BCD" else None)
                and type(r["expr"]) is int, "wrong receipt identity")
        require(type(r["valid"]) is bool and type(r["correct"]) is bool
                and type(r["iou"]) is float and 0 <= r["iou"] <= 1
                and (r["valid"] or r["iou"] == 0) and r["correct"] == (r["iou"] >= .5),
                "invalid outcome")
        margin = r["margin"]
        require((type(margin) is float and math.isfinite(margin))
                if r["expr"] in foils else margin is None, "wrong margin coverage")
        key = r["prediction"]
        require(type(key) is str and len(key) == 64 and set(key) <= set("0123456789abcdef")
                and type(r["latency_ms"]) is float and math.isfinite(r["latency_ms"])
                and r["latency_ms"] > 0, "bad prediction or latency")


def atomic(path, body):
    """Private, same-directory replacement, even for the first complete photo."""
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


class Receipts:
    """Only a complete JSONL prefix commits work. Stage its checksums first."""

    def __init__(self, folder, rank, identity, resume):
        self.rows = folder / f"rank-{rank}.jsonl"
        self.sidecar = folder / f"rank-{rank}.json"
        self.identity = identity
        self.records, self.photos = [], []
        for path in (self.rows, self.sidecar):
            require(not path.is_symlink() and (resume or not path.exists()),
                    "existing output requires --resume or a fresh directory")
        complete = False
        if self.sidecar.exists():
            data = json.loads(self.sidecar.read_bytes())
            complete = data["complete"]
            require(type(complete) is bool, "invalid sidecar")
            require(data["identity"] == identity, "different run or reader")
            self.photos = data["photos"]
        if self.rows.exists():
            body = self.rows.read_text()
            require(self.sidecar.exists() and body.endswith("\n"), "uncommitted or torn receipt")
            self.records = [json.loads(line) for line in body.splitlines()]
        # A crash after the sidecar rename can leave at most one uncommitted photo.
        total = sum(p["n"] for p in self.photos)
        if not complete and total > len(self.records):
            total -= self.photos.pop()["n"]
        require(total == len(self.records), "partial or unbound receipt")
        start = 0
        for photo in self.photos:
            end = start + photo["n"]
            require(photo["n"] > 0 and fb.sha(self.records[start:end]) == photo["digest"],
                    "changed receipt")
            start = end

    def append(self, photo, batch, seconds):
        require(batch and photo not in {p["photo"] for p in self.photos}, "duplicate or empty photo")
        self.photos.append(dict(photo=photo, n=len(batch), seconds=seconds, digest=fb.sha(batch)))
        self.records.extend(batch)
        self.write_sidecar(False)
        atomic(self.rows, "".join(fb.d3.canonical(r) + "\n" for r in self.records))

    def write_sidecar(self, complete):
        data = dict(identity=self.identity, photos=self.photos, complete=complete)
        atomic(self.sidecar, fb.d3.canonical(data) + "\n")


def plan(rows, donors, foils, rank, mode):
    local = list(range(rank, len(rows), fb.WORLD))
    first = representative(local, donors, foils)
    if mode == "measure":
        tasks = [(i, list(range(len(rows[i]["expressions"])))) for i in local]
    elif mode == "smoke":
        tasks = [(first[0], [first[1]])]
    else:
        tasks = []
    return first, tasks


def identity(args, rank, model, first, tasks, donors, foils):
    gates = model.gate_values()
    require(len(gates) == 18 and all(math.isfinite(v) for v in gates.values()), "bad gate readback")
    return dict(schema="engineering-reader-diagnostic-v1", seed=args.seed, mode=args.mode,
                rank=rank, world=fb.WORLD, engineering=geometry.MANIFEST,
                terminal=TERMINAL[args.seed], selector=SELECTORS[args.seed],
                recipe=fb.sha(fb.policy(args.seed)), source=fb.source_digest(),
                diagnostic=digest(Path(__file__)), geometry=digest(Path(geometry.__file__)),
                representative=list(first), gates=gates, plan=fb.sha([tasks, donors, foils]),
                multiple_foils=sum(len(v) > 1 for d in foils for v in d.values()),
                directed_margins=sum(map(len, foils)), donor_photos=sum(x is not None for x in donors),
                selector_updates=0, reader_updates=0, scientific_release=False)


def resume_cursor(book, tasks, seed, donors, foils):
    n = len(book.photos)
    require(n <= len(tasks), "too many photos")
    offset = 0
    for entry, (i, exprs) in zip(book.photos, tasks[:n], strict=True):
        require(entry["photo"] == i, "unexpected restart photo")
        end = offset + entry["n"]
        validate_photo(book.records[offset:end], seed, i, exprs, donors[i], foils[i])
        offset = end
    return n


def run_seed(args, ctx, dataset, teacher):
    rows, donors, foils = dataset
    first, tasks = plan(rows, donors, foils, ctx.rank, args.mode)
    folder = args.output / args.mode / f"seed-{args.seed}"
    raw, proc = restore(args, ctx, args.seed)

    def prepare():
        require(folder.resolve() == folder, "redirected output")
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        info = identity(args, ctx.rank, raw, first, tasks, donors, foils)
        book = Receipts(folder, ctx.rank, info, args.resume)
        cursor = resume_cursor(book, tasks, args.seed, donors, foils)
        i, j = first
        image = pixels(args.engineering, rows[i])[None].to(ctx.device)
        inputs = tokens(proc, rows[i]["expressions"][j], ctx.device)
        preflight(raw, proc, image, inputs)
        return book, cursor, image, inputs

    with torch.no_grad(), amp_autocast(ctx.device):
        book, cursor, image, inputs = fb.coordinated(ctx, "engineering preflight", prepare)
        if args.mode == "profile":
            from tools.reader_telemetry import profile_steps

            profile_dir = args.profile_dir or folder / "trace"

            def callback():
                features = raw.get_image_features(image)
                greedy(raw, inputs, visual_tokens=features["media_tokens"])
                synchronize(ctx.device)

            # Every rank enters the profiler together. No target lookup or scoring.
            profile_steps(ctx, profile_dir, callback)
        else:
            def one_photo(index, i, exprs):
                if index < cursor:
                    return
                start = time.perf_counter()
                batch = measure_photo(raw, proc, teacher, args, ctx.device, rows, donors, foils, i, exprs)
                validate_photo(batch, args.seed, i, exprs, donors[i], foils[i])
                book.append(i, batch, time.perf_counter() - start)

            # Each rank always enters the same number of rounds, including resume.
            for pos, (i, exprs) in enumerate(tasks):
                fb.coordinated(ctx, f"photo round {pos}", lambda: one_photo(pos, i, exprs))
                if ctx.is_main:
                    print(f"seed={args.seed} rounds={pos+1}/{len(tasks)}", flush=True)

    def finish():
        check_frozen(raw, args.seed)
        require(len(book.photos) == len(tasks), "incomplete worker")
        book.write_sidecar(True)

    fb.coordinated(ctx, "finish checks", finish)
    count = torch.tensor(len(book.records), dtype=torch.int32, device=ctx.device)
    total = int(fb.train.all_reduce_sum(count).item())
    expected = sum(len(arms(donors[i])) * len(exprs) for rank in range(fb.WORLD)
                   for i, exprs in plan(rows, donors, foils, rank, args.mode)[1])
    require(total == expected, "incomplete engineering receipts")
    if ctx.is_main:
        print(fb.d3.canonical(dict(mode=args.mode, seed=args.seed, rows=total,
                                   donor_photos=book.identity["donor_photos"],
                                   multiple_foils=book.identity["multiple_foils"],
                                   updates=0, release=False)), flush=True)


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", required=True, choices=("smoke", "measure", "profile"))
    parser.add_argument("--seed", type=int, choices=tuple(TERMINAL),
                        help="Default: both readers sequentially, 42 then 43")
    for name in ("readers", "heads", "teacher", "cache", "data", "engineering", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--profile-dir", type=Path,
                        help="Shared trace directory (per-seed subdirs when running both)")
    parser.add_argument("--resume", action="store_true", help="Verify and reuse complete photos")
    args = parser.parse_args(argv)
    require(args.mode == "profile" or args.profile_dir is None, "profile directory outside profile")
    require(args.mode != "profile" or not args.resume, "profiles require fresh output")
    sources = [getattr(args, k).resolve() for k in
               ("readers", "heads", "teacher", "cache", "data", "engineering")]
    for target in (args.output, args.profile_dir):
        if target is not None:
            require(target.is_absolute() and target == target.resolve()
                    and all(not target.is_relative_to(x) and not x.is_relative_to(target)
                            for x in sources), "output must be private and separate from inputs")
    return args


def main(argv=None):
    os.umask(0o077)
    args = parse(argv)
    require(os.getenv("WORLD_SIZE") == os.getenv("LOCAL_WORLD_SIZE") == "4",
            "requires torchrun on four local chips")
    ctx = fb.train.init_distributed("tpu")
    try:
        fb.d3.topology(ctx)
        fb.d3.consensus(ctx, {k: str(v) for k, v in vars(args).items()})
        dataset = fb.coordinated(ctx, "engineering roster", lambda: roster(args.engineering))
        teacher = None
        if args.mode != "profile":
            teacher = fb.coordinated(ctx, "CPU teacher", lambda: geometry.fixture_model(args.teacher))
        for seed in ((args.seed,) if args.seed else tuple(TERMINAL)):
            ns = argparse.Namespace(**{**vars(args), "seed": seed})
            if args.profile_dir is not None and not args.seed:
                ns.profile_dir = args.profile_dir / f"seed-{seed}"
            run_seed(ns, ctx, dataset, teacher)
            gc.collect()
    finally:
        fb.train.cleanup_distributed()


if __name__ == "__main__":
    main()
