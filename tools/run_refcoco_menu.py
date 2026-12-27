"""Private #75 menu replay. One frozen #69 B checkpoint and one dataset per root.

Schema k72-menu-v1 (JSON, one pair per photograph):
  dataset: refcoco+ | refclef | refcocos
  role: primary | fallback | stress, respectively
  split: train
  purpose: menu
  eligibility_sha256: digest of the independently approved exposure/split audit
  photos: [{image_id, group_id, image, sha256, size: [width,height],
            expressions: [{ann_id,sent_id,text,box: [left,top,right,bottom]}, ...]}]
The top-level schema field is required. Boxes are original-pixel xyxy. The caller
must pin the manifest bytes AFTER blinded eligibility, source and duplicate checks.
The source auditor separately signs off a k72-eligibility-v1 JSON receipt.
It binds dataset, role, split, purpose, approved=true, expected_count, the
exposure_sha256 of that audit and photos_sha256=fingerprint(photos) in manifest
order. Pin the raw SHA-256 of that receipt independently. The receipt conveys
the auditor's release decision. The evaluator cannot establish freshness alone.
Do not create a release for an ineligible panel. The synthetic end-to-end test
is tests/test_run_refcoco_menu.py::test_synthetic_smoke_and_completed_resume.

Example (PYTHONPATH includes the repository root and lookwhere):
  python -m tools.run_refcoco_menu --manifest "$PANEL" --manifest-sha256 "$PIN" \
      --eligibility "$RELEASE" --eligibility-sha256 "$RELEASE_PIN" --expected-count 256 \
      --images "$IMAGES" --pilot "$PILOT" --lookwhere-checkpoint "$TEACHER" \
      --cache-dir "$CACHE" --reader 42-B --menu-seed 42 --output "$NEW"
Pass --resume with unchanged arguments after interruption. Use a fresh root per
reader or interpolation. No default training decision. No official split loader.
Every file in the output root is private. Only the aggregate returned by run()
may be shared, subject to the caller's release review.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import torch

from textaware import refcoco_menu as menu
from textaware.refcoco import Frame, digest, pixels
from textaware.refcoco_menu import fingerprint, require


# #69 four-chip reruns, optimizer update 128. The historical training audit
# is intentionally distinct from each new evaluation-only manifest.
CHECKPOINTS = {
    "42-B": "8b24f0e5117fc93ff426f649f10ea8352312c699de26962da65b580fb3f90f09",
    "43-B": "cbfb0599002c71ab854eb08d503e29b5d50816ce8269d00413ac6b72871d9a23",
}
TRAIN_AUDIT = "363db62b2077d500db8fd3f08950192fd0b721093b03ddeff7c42e40fdd5b08d"
ROLES = {"refcoco+": "primary", "refclef": "fallback", "refcocos": "stress"}
DATASETS = tuple(ROLES)
SHA = re.compile(r"[0-9a-f]{64}")


def _path(text):
    if not text.strip() or text.strip() != text:
        raise argparse.ArgumentTypeError("Empty or ambiguous path")
    return Path(text)


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("manifest", "eligibility", "images", "pilot", "lookwhere-checkpoint", "cache-dir", "output"):
        parser.add_argument("--"+name, type=_path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--eligibility-sha256", required=True)
    parser.add_argument("--expected-count", required=True, type=int)
    parser.add_argument("--reader", choices=tuple(CHECKPOINTS), required=True)
    parser.add_argument("--menu-seed", type=int, default=42)
    parser.add_argument("--interpolation", choices=menu.MODES, default="bilinear")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if (not SHA.fullmatch(args.manifest_sha256) or not SHA.fullmatch(args.eligibility_sha256)
            or not 1 <= args.expected_count <= 256 or not 0 <= args.menu_seed < 2**63):
        parser.error("Expected both SHA-256 pins, a registered photo count and a nonnegative menu seed")
    return args


def _object(pairs):
    row = dict(pairs)
    require(len(row) == len(pairs), "Duplicate JSON key")
    return row


def _private(path, *, directory=False):
    require(not path.is_symlink() and (path.is_dir() if directory else path.is_file()),
            "Missing or linked private input")
    s = path.stat()
    require(s.st_uid == os.geteuid() and not s.st_mode & 0o077, "Nonprivate file or directory")


def _read(path, pin=None):
    _private(path)
    raw = path.read_bytes()
    require(pin is None or hashlib.sha256(raw).hexdigest() == pin, "Changed manifest bytes or eligibility receipt")
    value = json.loads(raw, object_pairs_hook=_object)
    fingerprint(value)  # Reject nonfinite constants, including exponent overflow.
    return value


def _atomic(path, value):
    """Only this run's exclusive writer may commit a complete new file."""
    require(not path.is_symlink() and not path.exists(), "Refusing to replace a receipt")
    with NamedTemporaryFile(mode="w", dir=path.parent, prefix=".pending-", delete=False) as f:
        json.dump(value, f, allow_nan=False, sort_keys=True, separators=(",", ":"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)
    fd = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _identifier(value):
    return ((type(value) is int and value >= 0)
            or (type(value) is str and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,127}", value)))


def _relative_image(name):
    require(type(name) is str and re.fullmatch(r"[a-zA-Z0-9_./-]+", name)
            and all(p and not p.startswith(".") and not re.search(
                r"(?:^|[_.-])(?:val(?:idation)?|test[ab]?)[0-9]*(?:[_.-]|$)", p, re.I) for p in name.split("/"))
            and Path(name).suffix.lower() in (".png", ".jpg", ".jpeg"), "Invalid relative training image")


def load_panel(path, pin):
    """Validate the entire allowlist before resolving any image or model paths."""
    require(isinstance(pin, str) and SHA.fullmatch(pin), "Missing manifest pin")
    panel = _read(path, pin)
    require(set(panel) == {"schema", "dataset", "role", "split", "purpose", "eligibility_sha256", "photos"}
            and panel["schema"] == "k72-menu-v1" and panel["dataset"] in DATASETS
            and panel["role"] == ROLES[panel["dataset"]]
            and panel["split"] == "train" and panel["purpose"] == "menu"
            and SHA.fullmatch(panel["eligibility_sha256"])
            and isinstance(panel["photos"], list) and panel["photos"], "Unapproved menu manifest")
    seen = {k: set() for k in ("image_id", "group_id", "sha256", "image")}
    for row in panel["photos"]:
        require(set(row) == {"image_id", "group_id", "image", "sha256", "size", "expressions"}
                and _identifier(row["image_id"]) and _identifier(row["group_id"])
                and SHA.fullmatch(row["sha256"]) and type(row["size"]) is list
                and len(row["size"]) == 2 and all(type(x) is int and x > 0 for x in row["size"]),
                "Invalid private photo record")
        _relative_image(row["image"])
        for key, used in seen.items():
            require(str(row[key]) not in used, "Repeated photograph or overlap group")
            used.add(str(row[key]))
        refs = row["expressions"]
        require(type(refs) is list and len(refs) == 2 and all(
            set(r) == {"ann_id", "sent_id", "text", "box"} and _identifier(r["ann_id"])
            and _identifier(r["sent_id"]) and type(r["box"]) is list for r in refs)
            and all(str(refs[0][k]) != str(refs[1][k]) for k in ("ann_id", "sent_id")),
            "Expected one vetted pair")
        frame = Frame(*row["size"])
        menu.check_pair(frame, refs)
        require(len(menu.valid_sites(frame)) >= 84, "Insufficient support in approved panel")
    return panel


def eligibility(args, panel):
    """An independent, externally pinned audit must authorize this ordered roster."""
    count = args.expected_count
    require(type(count) is int and 1 <= count <= 256 and len(panel["photos"]) == count
            and (panel["role"] == "stress" or count == 256), "Wrong registered dataset size")
    require(isinstance(args.eligibility_sha256, str) and SHA.fullmatch(args.eligibility_sha256)
            and panel["eligibility_sha256"] == args.eligibility_sha256
            and args.eligibility.resolve() != args.manifest.resolve(), "Unbound eligibility receipt")
    receipt = _read(args.eligibility, args.eligibility_sha256)
    expected = dict(schema="k72-eligibility-v1", dataset=panel["dataset"], role=panel["role"],
                    purpose="menu", split="train", approved=True, expected_count=count,
                    photos_sha256=fingerprint(panel["photos"]), exposure_sha256=receipt["exposure_sha256"])
    require(SHA.fullmatch(receipt["exposure_sha256"]) and fingerprint(receipt) == fingerprint(expected),
            "Eligibility review does not release this roster")
    return receipt


def _image_path(root, row):
    path = root / row["image"]
    require(not path.is_symlink() and path.resolve() == root.resolve()/row["image"]
            and path.is_file() and digest(path) == row["sha256"], "Missing, linked or changed training image")
    return path


def _paths(args):
    out = args.output
    require(out.name not in ("", "..") and ".." not in out.parts and out.exists() == args.resume
            and not any(p.is_symlink() for p in (out, *out.parents)), "Use a fresh or explicit resume root")
    require(args.images.is_dir() and not args.images.is_symlink(), "Invalid image root")
    for original in (args.manifest, args.eligibility, args.images, args.pilot,
                     args.lookwhere_checkpoint, args.cache_dir):
        a, b = original.resolve(), out.resolve()
        require(not a.is_relative_to(b) and not b.is_relative_to(a), "Output overlaps an input")


def _restore(args, device):
    from device_utils import seed_all
    from textaware.config import QWEN3_REVISION
    from textaware.evaluate import checkpoint_spec, restore

    reader_seed = int(args.reader[:2])
    teacher = digest(args.lookwhere_checkpoint)
    spec = checkpoint_spec(args, reader_seed, "B", teacher, update=128)
    config, checkpoint, identity, steps, protocol = spec
    require(protocol["dataset"] == "refcoco" and protocol["engineering"] is False
            and protocol["manifest"] == TRAIN_AUDIT and config.llm_revision == QWEN3_REVISION
            and steps == 128 * protocol["grad_acc_steps"] and identity["seed"] == reader_seed
            and identity["arm"] == "B" and digest(checkpoint) == CHECKPOINTS[args.reader],
            "Wrong B reader or training provenance")
    seed_all(reader_seed, device)
    model, processor = restore(spec, device, precision="auto")
    require(model.pilot == identity and not model.training and digest(checkpoint) == CHECKPOINTS[args.reader]
            and digest(args.lookwhere_checkpoint) == teacher, "Changed reader during restore")
    return model, processor, dict(teacher=teacher, checkpoint=CHECKPOINTS[args.reader], selector=identity["selector_sha256"],
                                  protocol=fingerprint(protocol), revision=QWEN3_REVISION, update=128)


def _runtime(model, processor, device):
    from device_utils import get_amp_dtype

    root = Path(__file__).resolve().parents[1]
    files = ["tools/run_refcoco_menu.py", "lookwhere/modeling.py", "lookwhere/device_utils.py"]
    files += ["textaware/"+name+".py" for name in ("refcoco_menu", "refcoco", "evaluate_refcoco",
              "evaluate", "model", "vision", "data", "precision", "flamingo", "config", "train")]
    tok = processor.tokenizer
    vocab = [tok.backend_tokenizer.to_str(), tok.chat_template, processor.chat_options, model.image_token_id]
    return dict(source=fingerprint({name: digest(root/name) for name in files}),
                versions={p: importlib.metadata.version(p) for p in
                          ("torch", "torchvision", "transformers", "tokenizers", "numpy", "Pillow", "timm")},
                tokenizer=fingerprint(vocab), generation=fingerprint(model.generation_config.to_dict()),
                precision=fingerprint([(n, str(p.dtype)) for n, p in model.named_parameters()]),
                device=device.type, amp=str(get_amp_dtype(device)))


def _key(panel, row):
    return panel["dataset"] + ":" + str(row["image_id"])


def _path_for(root, index):
    return root / f"photo-{index:06d}.json"


def _binding(reg_sha, index, row):
    return fingerprint([reg_sha, index, row])


def _rebuild_menu(result, model, image, frame, image_key, seed):
    """Recheck cached ranks, block maximization and replay inputs without decoding."""
    preview, prefix, scores = menu.preview_and_teacher(model, image)
    tensors = dict(image=image, preview=preview, prefix=prefix, map=scores)
    require(all(menu.tensor_sha(t) == result[k+"_sha256"] for k, t in tensors.items()),
            "Stale source, preview, prefix or teacher scores")
    rebuilt = menu.build_menu(scores, frame, image_key=image_key, seed=seed)
    require(fingerprint(result["menu"]) == fingerprint(rebuilt), "Cached options differ from teacher ranking")


def _read_row(path, index, row, panel, reg, model, processor):
    record = _read(path)
    binding = _binding(fingerprint(reg), index, row)
    require(set(record) == {"binding", "result", "sha256"} and record["binding"] == binding
            and record["sha256"] == fingerprint([binding, record["result"]]), "Damaged or stale menu receipt")
    menu.validate_result(record["result"], model, processor, row, image_key=_key(panel, row),
                         seed=reg["menu_seed"], interpolation=reg["interpolation"])
    return record["result"], record["sha256"]


@contextmanager
def _workspace(args, ctx, reg, driver):
    fd = None
    try:
        with driver._together(ctx.device, "menu workspace"):
            if ctx.is_main:
                if not args.resume:
                    args.output.mkdir(mode=0o700, parents=True)
                _private(args.output, directory=True)
                fd = os.open(args.output, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                path = args.output/"registration.json"
                if args.resume:
                    require(fingerprint(_read(path)) == fingerprint(reg), "Stale menu registration")
                else:
                    _atomic(path, reg)
        yield
    finally:
        if fd is not None:
            os.close(fd)


def _inventory(root, n):
    expected = {_path_for(root, i).name for i in range(n)}
    files = set()
    for p in root.iterdir():
        if p.name.startswith(".pending-"):
            _private(p)
            continue  # An interrupted writer never produced a committed record.
        _private(p)
        files.add(p.name)
    complete = "complete.json" in files
    require(files <= expected | {"registration.json", "complete.json"}
            and (not complete or expected <= files), "Unexpected or missing sealed menu records")
    return files & expected


def _finish(args, panel, reg, model, processor):
    root = args.output
    rows = panel["photos"]
    require(digest(args.manifest) == reg["manifest_sha256"]
            and digest(args.eligibility) == reg["eligibility_sha256"]
            and fingerprint(_read(root/"registration.json")) == fingerprint(reg)
            and len(_inventory(root, len(rows))) == len(rows), "Incomplete or changed menu inventory")
    hashes = []

    def verified():
        for i, row in enumerate(rows):
            _image_path(args.images, row)
            result, sha = _read_row(_path_for(root, i), i, row, panel, reg, model, processor)
            hashes.append(sha)
            yield result

    summary = menu.public_summary(verified())
    complete = dict(registration_sha256=fingerprint(reg), records_sha256=fingerprint(hashes), summary=summary)
    path = root/"complete.json"
    if path.exists() or path.is_symlink():
        require(fingerprint(_read(path)) == fingerprint(complete), "Changed menu completion seal")
    else:
        _atomic(path, complete)
    return summary


@torch.inference_mode()
def run(args, ctx):
    from textaware import distributed_refcoco as driver

    with driver._together(ctx.device, "menu registration"):
        panel = load_panel(args.manifest, args.manifest_sha256)
        release = eligibility(args, panel)
        _paths(args)
        rows = panel["photos"]
        for row in rows[ctx.rank::ctx.world_size]:
            _image_path(args.images, row)
    with driver._together(ctx.device, "menu reader"):
        model, processor, reader = _restore(args, ctx.device)
        reg = dict(schema="k72-menu-run-v1", dataset=panel["dataset"], role=panel["role"],
                   photos=len(rows), exposure_sha256=release["exposure_sha256"],
                   eligibility_sha256=panel["eligibility_sha256"], manifest_sha256=args.manifest_sha256,
                   reader=args.reader, weights=reader, runtime=_runtime(model, processor, ctx.device),
                   menu_seed=args.menu_seed, interpolation=args.interpolation,
                   payloads=list(menu.PAYLOADS), options=list(menu.OPTIONS), world_size=ctx.world_size)
    driver._consensus([reg, str(args.output.resolve()), args.resume], ctx)
    summary = None
    with _workspace(args, ctx, reg, driver):
        with driver._together(ctx.device, "menu resume audit"):
            existing = _inventory(args.output, len(rows))
            for i in range(ctx.rank, len(rows), ctx.world_size):
                path = _path_for(args.output, i)
                if path.name in existing:
                    result, _ = _read_row(path, i, rows[i], panel, reg, model, processor)
                    x = pixels(args.images, rows[i])[None].to(ctx.device)
                    _rebuild_menu(result, model, x, Frame(*rows[i]["size"]), _key(panel, rows[i]), args.menu_seed)
        driver._consensus(sorted(existing), ctx)
        for start in range(0, len(rows), ctx.world_size):
            with driver._together(ctx.device, "menu photo"):
                i = start + ctx.rank
                if i >= len(rows) or _path_for(args.output, i).name in existing:
                    continue
                row = rows[i]
                x = pixels(args.images, row)[None].to(ctx.device)
                with driver.amp_autocast(ctx.device):
                    result = menu.evaluate_pair(model, processor, x, row, row["expressions"],
                                                image_key=_key(panel, row), seed=args.menu_seed,
                                                interpolation=args.interpolation)
                driver.synchronize(ctx.device)
                menu.validate_result(result, model, processor, row, image_key=_key(panel, row),
                                     seed=args.menu_seed, interpolation=args.interpolation)
                binding = _binding(fingerprint(reg), i, row)
                _atomic(_path_for(args.output, i), dict(binding=binding, result=result,
                                                        sha256=fingerprint([binding, result])))
        with driver._together(ctx.device, "menu completion"):
            if ctx.is_main:
                summary = _finish(args, panel, reg, model, processor)
    return summary


def main(argv=None):
    args = parse(argv)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled")
    from device_utils import init_distributed, cleanup_distributed

    ctx = init_distributed(args.device)
    try:
        summary = run(args, ctx)
        if ctx.is_main:
            print(json.dumps(summary, sort_keys=True, allow_nan=False))
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
