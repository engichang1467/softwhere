"""Blinded synthetic detector queue. A call sees only one RGB array and one text."""

import argparse
import hashlib
import math
from pathlib import Path

from tools.synthetic_panel import SIZE, WORKERS, hash_value, raster, read
from tools.vg_blind_locate import REVISIONS, TENSORS, checked_prompt, digest, require
from tools.vg_retired_draw import write

PIN = "0e17bc0987dfd306dc6073a5dbfa0eb7f64921556473e7626b66733fb41f4dbf"


def pin_models(folder, name):
    manifest = folder / "pins.json"
    require(digest(manifest) == PIN, "model manifest drift")
    pins = read(manifest)
    keys = [key for key in pins if key.startswith(name + "/")]
    require(bool(keys) and pins[name + "/model.safetensors"] == TENSORS[name], "wrong weights")
    require(all(digest(folder / k) == pins[k] for k in keys), "model or processor drift")


def tokenize(proc, name, text):
    prompt = checked_prompt(name, text)
    tokens = proc.tokenizer(prompt, add_special_tokens=True, truncation=False)["input_ids"]
    require(0 < len(tokens) <= (16 if name == "owl" else 256), "invalid prompt length")
    return prompt, tokens


def check_job(job):
    require(
        set(job) == {"id", "rgb", "text"}
        and all(
            len(job[k]) == 64 and all(c in "0123456789abcdef" for c in job[k]) for k in ("id", "rgb")
        )
        and isinstance(job["text"], str)
        and bool(job["text"].strip()),
        "bad task",
    )


def preflight(root, models):
    from transformers import AutoProcessor

    for name in REVISIONS:
        pin_models(models, name)
        proc = AutoProcessor.from_pretrained(
            models / name, local_files_only=True, trust_remote_code=False
        )
        jobs = read(root / name / "queue.json")
        require(
            len(jobs) == 192 and read(root / "frozen.json")[name] == hash_value(jobs),
            "unexpected queue",
        )
        for job in jobs:
            check_job(job)
            tokenize(proc, name, job["text"])
    write(root / "checked.json", {"pins": PIN, "freeze": hash_value(read(root / "frozen.json"))})


def overlap(a, b):
    x = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - x * y
    return x * y / union


def proposals(scores, boxes):
    """A missing top prediction is never replaced by a lower-ranked box."""
    require(len(scores) == len(boxes) and all(math.isfinite(s) for s in scores), "bad ranking")
    primary = None
    for rank, i in enumerate(sorted(range(len(scores)), key=lambda j: -scores[j])):
        raw = boxes[i]
        require(len(raw) == 4, "bad candidate")
        if not all(math.isfinite(v) for v in raw):
            if rank == 0:
                break
            continue
        rect = [float(max(0, min(SIZE, v))) for v in raw]
        if rect[2] <= rect[0] or rect[3] <= rect[1]:
            if rank == 0:
                break
            continue
        candidate = {"candidate": i, "score": float(scores[i]), "box": rect}
        if rank == 0:
            primary = candidate
        elif overlap(primary["box"], rect) <= 0.5:
            return [primary, candidate]
    return [primary, None]


def predict(model, proc, name, pixels, text):
    import torch
    from PIL import Image

    prompt, tokens = tokenize(proc, name, text)
    encoded = proc(
        images=Image.fromarray(pixels), text=[prompt] if name == "owl" else prompt, return_tensors="pt"
    )
    require(
        encoded["input_ids"].reshape(-1)[encoded["attention_mask"].reshape(-1).bool()].tolist()
        == tokens,
        "altered prompt",
    )
    with torch.inference_mode():
        output = model(**encoded)
        res = proc.image_processor.post_process_object_detection(
            output, threshold=-1.0, target_sizes=[(SIZE, SIZE)]
        )[0]
        require(len(res["scores"]) == output.pred_boxes.shape[1], "unexpected filtering")
        return proposals(res["scores"].tolist(), res["boxes"].tolist())


def validate(result):
    require(type(result) is list and len(result) == 2, "receipt format")
    for p in result:
        if p is None:
            continue
        require(
            set(p) == {"candidate", "score", "box"}
            and type(p["candidate"]) is int
            and p["candidate"] >= 0
            and math.isfinite(p["score"]),
            "bad proposal",
        )
        box = p["box"]
        require(len(box) == 4 and all(0 <= box[j] < box[j + 2] <= SIZE for j in (0, 1)), "invalid box")
    a, b = result
    if b is not None:
        require(
            a is not None
            and a["score"] >= b["score"]
            and a["candidate"] != b["candidate"]
            and overlap(a["box"], b["box"]) <= 0.5,
            "invalid second proposal",
        )


def process(root, models, name, shard):
    import torch
    import transformers as tf

    require(
        not (root / "lock.json").exists() and 0 <= shard < WORKERS[name], "closed or unknown shard"
    )
    require(
        read(root / "checked.json") == {"pins": PIN, "freeze": hash_value(read(root / "frozen.json"))},
        "missing preflight",
    )
    torch.manual_seed(110)
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    tf.utils.logging.set_verbosity_error()
    tf.utils.logging.disable_progress_bar()
    pin_models(models, name)
    kwargs = {"local_files_only": True, "trust_remote_code": False}
    proc = tf.AutoProcessor.from_pretrained(models / name, **kwargs)
    cls = tf.Owlv2ForObjectDetection if name == "owl" else tf.GroundingDinoForObjectDetection
    model = cls.from_pretrained(models / name, **kwargs, dtype=torch.float32, use_safetensors=True)
    model.eval().requires_grad_(False)
    require(
        all(
            not p.requires_grad
            and p.device.type == "cpu"
            and (not p.is_floating_point() or p.dtype == torch.float32)
            for p in model.parameters()
        ),
        "training or precision violation",
    )
    jobs = read(root / name / "queue.json")
    require(len(jobs) == 192 and hash_value(jobs) == read(root / "frozen.json")[name], "changed queue")
    for job in jobs[shard :: WORKERS[name]]:
        check_job(job)
        output = root / name / "records" / (job["id"] + ".json")
        if output.exists():
            require(
                not output.is_symlink() and read(output)["task"] == hash_value(job), "recovery drift"
            )
            validate(read(output)["proposals"])
            continue
        image = raster(root / "pixels" / (job["rgb"] + ".png"))
        require(hashlib.sha256(image.tobytes()).hexdigest() == job["rgb"], "image drift")
        result = predict(model, proc, name, image, job["text"])
        validate(result)
        write(output, {"task": hash_value(job), "proposals": result})


def collect(root):
    """Check full coverage in both queues before joining anything to targets."""
    freeze = read(root / "frozen.json")
    require(
        read(root / "checked.json") == {"pins": PIN, "freeze": hash_value(freeze)}, "altered preflight"
    )
    combined = {}
    for name in REVISIONS:
        batch = read(root / name / "queue.json")
        require(
            len(batch) == len({r["id"] for r in batch}) == 192 and hash_value(batch) == freeze[name],
            "missing or duplicate IDs",
        )
        files = root / name / "records"
        require(
            {f.name for f in files.iterdir()} == {r["id"] + ".json" for r in batch}, "incomplete queue"
        )
        outcomes = {}
        for row in batch:
            check_job(row)
            file = files / (row["id"] + ".json")
            require(not file.is_symlink(), "bad receipt")
            value = read(file)
            require(
                set(value) == {"task", "proposals"} and value["task"] == hash_value(row),
                "wrong prompt or pixels",
            )
            validate(value["proposals"])
            outcomes[row["id"]] = value["proposals"]
        combined[name] = outcomes
    return combined, {"freeze": hash_value(freeze), "pins": PIN, "records": hash_value(combined)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["check", "infer", "lock"])
    p.add_argument("root", type=Path)
    p.add_argument("--models", type=Path)
    p.add_argument("--name", choices=list(REVISIONS))
    p.add_argument("--shard", type=int)
    a = p.parse_args()
    if a.action == "check":
        preflight(a.root, a.models)
    elif a.action == "infer":
        process(a.root, a.models, a.name, a.shard)
    else:
        _, pins = collect(a.root)
        write(a.root / "lock.json", pins)
        print("Complete detector lock", pins)


if __name__ == "__main__":
    main()
