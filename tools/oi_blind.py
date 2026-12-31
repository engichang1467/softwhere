"""Offline detector and independent CLIPSeg workers for the frozen private panel."""

import argparse
import hashlib
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image

from tools.oi_natural_panel import tasks
from tools.synthetic_blind import check_job, pin_models, predict, tokenize, validate
from tools.synthetic_panel import SIZE, hash_value, raster, read
from tools.vg_blind_locate import digest, require
from tools.vg_retired_draw import write

WORKERS = {"dino": 24, "owl": 18, "clip": 6}
REV = "999e0328d9e10b484360c477313983f9afdd7050"
CLIP_WEIGHTS = "d00ca85d6b859f9d07b7cfb8ef26fe9771cb275b34c9368f2ecf603139307f55"


def pins(root, detectors, name):
    if name != "clip":
        pin_models(detectors, name)
        return detectors / name
    trusted = read(Path(__file__).resolve().parents[1] / "docs/research/pr111-pins.json")
    files = {k: v for k, v in trusted.items() if k.startswith("models/")}
    require(
        len(files) == 7
        and files["models/model.safetensors"] == CLIP_WEIGHTS
        and all(digest(root / k) == v for k, v in files.items()),
        "pointer source mismatch",
    )
    return root / "models"


def enrollment(root, ram):
    deck = read(root / "sealed.json")
    require(len(deck) == 450 and len({r["rgb"] for r in deck}) == 450, "roster")
    for k in ("id", "author", "md", "key"):
        require(len({r[k] for r in deck}) == 450, "repeated identity")
    for r in deck:
        rgb = raster(ram / "pixels" / (r["rgb"] + ".png"))
        with Image.open(ram / "masks" / (r["rgb"] + ".png")) as img:
            m = np.asarray(img)
        require(
            hashlib.sha256(rgb.tobytes()).hexdigest() == r["rgb"]
            and hashlib.sha256(m.tobytes()).hexdigest() == r["mask"],
            "changed input",
        )
        require(
            m.shape == (SIZE, SIZE)
            and np.unique(m).tolist() == [0, 1, 2]
            and [int((m == k).sum()) for k in [1, 2]] == r["areas"],
            "target mismatch",
        )
        require(sorted(r["order"]) == [0, 1] and len(set(r["colors"])) == 2, "identity binding")
    return deck


def check(root, ram, detectors):
    from transformers import AutoProcessor

    deck = enrollment(root, ram)
    frozen = {"roster": hash_value(deck), "retired": digest(root / "retire.json")}
    for name in WORKERS:
        folder = pins(root, detectors, name)
        proc = AutoProcessor.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        q = tasks(deck, name)
        for job in q:
            check_job(job)
        for text in {row["text"] for row in q}:
            if name == "clip":
                require(
                    len(proc.tokenizer(text, truncation=False)["input_ids"]) <= 77, "pointer length"
                )
            else:
                tokenize(proc, name, text)
        (root / name / "answers").mkdir(exist_ok=True, parents=True)
        write(root / name / "jobs.json", q)
        frozen[name] = hash_value(q)
        print(name, len(q), "registered requests")
    write(root / "frozen.json", frozen)


def point(model, processor, pixels, prompt):
    """Spatial argmax of native query logits. The target mask is never provided."""
    import torch

    encoded = processor(text=[prompt], images=[Image.fromarray(pixels)], return_tensors="pt")
    expected = processor.tokenizer(prompt, truncation=False)["input_ids"]
    require(encoded["input_ids"][0].tolist() == expected, "pointer prompt drift")
    with torch.inference_mode():
        scores = model(**encoded).logits
        require(
            scores.ndim == 3 and scores.shape[0] == 1 and torch.isfinite(scores).all(),
            "pointer output",
        )
        h, w = scores.shape[1:]
        y, x = divmod(int(scores.flatten().argmax()), w)
        return [(x + 0.5) * SIZE / w, (y + 0.5) * SIZE / h]


def valid(name, value):
    if name == "clip":
        require(
            isinstance(value, list)
            and len(value) == 2
            and all(isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v < SIZE for v in value),
            "invalid pointer",
        )
    else:
        validate(value)


def run(root, ram, detectors, name, shard, workers):
    import torch
    import transformers as tf

    require(not (root / "lock.json").exists() and 0 <= shard < workers <= WORKERS[name], "work stage")
    jobs = read(root / name / "jobs.json")
    require(hash_value(jobs) == read(root / "frozen.json")[name], "queue pin")
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.manual_seed(111)
    torch.use_deterministic_algorithms(True)
    tf.utils.logging.set_verbosity_error()
    tf.utils.logging.disable_progress_bar()
    folder = pins(root, detectors, name)
    opts = {"trust_remote_code": False, "local_files_only": True}
    processor = tf.AutoProcessor.from_pretrained(folder, **opts)
    cls = {
        "clip": tf.CLIPSegForImageSegmentation,
        "dino": tf.GroundingDinoForObjectDetection,
        "owl": tf.Owlv2ForObjectDetection,
    }[name]
    model = cls.from_pretrained(folder, dtype=torch.float32, use_safetensors=True, **opts)
    model.eval().requires_grad_(False)
    require(
        all(
            not p.requires_grad
            and p.device.type == "cpu"
            and (not p.is_floating_point() or p.dtype == torch.float32)
            for p in model.parameters()
        ),
        "training not permitted",
    )
    for j in jobs[shard::workers]:
        check_job(j)
        dest = root / name / "answers" / (j["id"] + ".json")
        if dest.exists():
            old = read(dest)
            require(not dest.is_symlink() and old["task"] == hash_value(j), "recovery mismatch")
            valid(name, old["result"])
            continue
        pixels = raster(ram / "pixels" / (j["rgb"] + ".png"))
        require(hashlib.sha256(pixels.tobytes()).hexdigest() == j["rgb"], "pixel drift")
        v = (
            point(model, processor, pixels, j["text"])
            if name == "clip"
            else predict(model, processor, name, pixels, j["text"])
        )
        valid(name, v)
        write(dest, {"task": hash_value(j), "result": v})


def collect(root):
    frozen = read(root / "frozen.json")
    results = {}
    for name in WORKERS:
        folder = root / name / "answers"
        jobs = read(root / name / "jobs.json")
        require(
            frozen[name] == hash_value(jobs)
            and len(jobs) == len({j["id"] for j in jobs})
            and {f.name for f in folder.iterdir()} == {j["id"] + ".json" for j in jobs},
            "incomplete queue",
        )
        values = {}
        repeats = {}
        for j in jobs:
            check_job(j)
            f = folder / (j["id"] + ".json")
            a = read(f)
            require(
                not f.is_symlink() and set(a) == {"task", "result"} and a["task"] == hash_value(j),
                "receipt drift",
            )
            valid(name, a["result"])
            k = (j["text"], j["rgb"])
            require(repeats.setdefault(k, a["result"]) == a["result"], "repeatability failure")
            values[j["id"]] = a["result"]
        results[name] = values
        print(name, "complete", len(values), "repeats", len(jobs) - len(repeats))
    return results, {"commitment": hash_value(frozen), "records": hash_value(results)}


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run", "lock"))
    parser.add_argument("root", type=Path)
    parser.add_argument("ram", type=Path)
    parser.add_argument("detectors", type=Path)
    parser.add_argument("--name", choices=tuple(WORKERS))
    parser.add_argument("--shard", type=int)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    if args.action == "check":
        check(args.root, args.ram, args.detectors)
    if args.action == "run":
        run(
            args.root,
            args.ram,
            args.detectors,
            args.name,
            args.shard,
            args.workers or WORKERS[args.name],
        )
    if args.action == "lock":
        _, lock = collect(args.root)
        write(args.root / "lock.json", lock)
        print("Both detectors and pointer sealed before reference evaluation.")


if __name__ == "__main__":
    main()
