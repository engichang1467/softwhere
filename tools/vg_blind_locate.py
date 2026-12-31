"""Isolated, machine-only Locate. Input shards have no boxes or donor keys."""

import argparse
import json
import math
import os
from hashlib import file_digest, sha256
from pathlib import Path

from PIL import Image

REVISIONS = {
    "dino": ["IDEA-Research/grounding-dino-tiny", "a2bb814dd30d776dcf7e30523b00659f4f141c71"],
    "owl": ["google/owlv2-base-patch16-ensemble", "cfd3195ba4ea9592eec887ded089f4c08eff231d"],
}
TENSORS = {
    "owl": "e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7",
    "dino": "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3",
}
FIELDS = {"ticket", "image", "text", "sha", "state"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(p):
    with p.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def stable(value):
    data = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(data.encode()).hexdigest()


def binding(name, task, run, result):
    """The same ticket belongs to two detectors. Bind each result separately."""
    return stable(["vg108-v2", run, name, REVISIONS[name], TENSORS[name], task, result])


def wrap(name, task, run, result):
    return {"version": 2, "binding": binding(name, task, run, result), "result": result}


def unwrap(name, task, run, record):
    require(type(record) is dict and set(record) == {"version", "binding", "result"}
            and record["version"] == 2, "invalid receipt format")
    result = record["result"]
    require(type(result) is dict and result.get("ticket") == task["ticket"]
            and record["binding"] == binding(name, task, run, result), "receipt identity drift")
    return result


def checked_scope(root, expected):
    """Workers receive opaque commitments, never the reference or exclusion files."""
    path = root / "blind" / "scope.json"
    require(path.is_file() and not path.is_symlink() and digest(path) == expected, "wrong scope")
    scope = json.loads(path.read_bytes())
    require(scope.get("version") == 2 and
            scope["models"] == digest(root / "models" / "pins.json"), "model manifest drift")
    for name in REVISIONS:
        tasks = path.parent / name / "tasks.json"
        require(not tasks.is_symlink() and digest(tasks) == scope["queues"][name], "queue drift")
    return scope


def checked_prompt(name, text):
    require(name in REVISIONS and bool(text.strip()), "malformed prompt")
    if name == "dino":
        text = text.strip().lower()
        if not text.endswith("."):
            text += "."
    return text


def store_one(path, result):
    tmp = path.with_suffix(".tmp" + str(os.getpid()))
    with tmp.open("xb") as fp:
        fp.write(json.dumps(result, sort_keys=True, allow_nan=False).encode())
        fp.flush()
        os.fsync(fp.fileno())
    os.link(tmp, path)
    tmp.unlink()


def locate(name, model, proc, task, pixels):
    import torch

    require(set(task) == FIELDS, "unexpected input or reference leakage")
    ticket = task["ticket"]
    if task["state"] != "ready":
        return {"ticket": ticket, "state": task["state"]}
    prompt = checked_prompt(name, task["text"])
    ids = proc.tokenizer(prompt, add_special_tokens=True, truncation=False)["input_ids"]
    maximum = 16 if name == "owl" else 256
    if len(ids) > maximum:
        return {"ticket": ticket, "state": "overlength"}
    require(Path(task["image"]).name == task["image"], "bad photo path")
    file = pixels / task["image"]
    require(digest(file) == task["sha"], "image changed")
    with Image.open(file, formats=["JPEG"]) as im:
        x = im.convert("RGB")
    enc = proc(images=x, text=[prompt] if name == "owl" else prompt, return_tensors="pt")
    seq = enc["input_ids"].reshape(-1)[enc["attention_mask"].reshape(-1).bool()].tolist()
    require(seq == ids, "altered or truncated wording")
    with torch.inference_mode():
        out = model(**enc)
        result = proc.image_processor.post_process_object_detection(
            out, threshold=-1.0, target_sizes=[(x.height, x.width)]
        )[0]
        scores, boxes = result["scores"], result["boxes"]
        require(
            scores.ndim == 1
            and len(scores) == out.pred_boxes.shape[1]
            and bool(torch.isfinite(scores).all())
            and bool(torch.isfinite(boxes).all()),
            "invalid predictions",
        )
        k = int(scores.argmax())
        box = boxes[k].tolist()
        require(len(box) == 4 and all(math.isfinite(x) for x in box), "coordinate error")
    return {"ticket": ticket, "state": "located", "box": box}


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name", choices=list(REVISIONS))
    p.add_argument("shard", type=int)
    p.add_argument("workers", type=int)
    p.add_argument("--input-pin", required=True)
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    require(0 <= args.shard < args.workers <= 40 and 1 <= args.threads <= 16, "bad concurrency")
    root, name = args.root, args.name
    checked_scope(root, args.input_pin)
    inp = root / "blind" / name
    path = inp / "tasks.json"
    require(digest(path) == (inp / "tasks.sha").read_text(), "input drift")
    rows = json.loads(path.read_bytes())
    require(
        len(rows) == 1600
        and len({r["ticket"] for r in rows}) == 1600
        and all(
            set(r) == FIELDS
            and len(r["ticket"]) == 64
            and all(c in "0123456789abcdef" for c in r["ticket"])
            for r in rows
        ),
        "incomplete roster",
    )
    dest = inp / "answers"
    require(not dest.is_symlink() and not (inp.parent / "lock.json").exists(), "blind phase closed")
    import torch
    import transformers as tf

    tf.utils.logging.set_verbosity_error()
    tf.utils.logging.disable_progress_bar()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(108)
    folder = root / "models" / name
    require(digest(folder / "model.safetensors") == TENSORS[name], "incorrect weights")
    pins = json.loads((folder.parent / "pins.json").read_bytes())
    require(
        all(digest(folder.parent / f) == s for f, s in pins.items() if f.startswith(name + "/")),
        "detector drift",
    )
    proc = tf.AutoProcessor.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    cls = tf.Owlv2ForObjectDetection if name == "owl" else tf.GroundingDinoForObjectDetection
    model = (
        cls.from_pretrained(
            folder,
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.float32,
            trust_remote_code=False,
        )
        .eval()
        .requires_grad_(False)
    )
    require(
        not any(
            p.requires_grad
            or p.device.type != "cpu"
            or p.is_floating_point()
            and p.dtype != torch.float32
            for p in model.parameters()
        ),
        "unsafe model state",
    )
    for row in rows[args.shard :: args.workers]:
        f = dest / (row["ticket"] + ".json")
        if f.exists():
            require(not f.is_symlink(), "bad recovery")
            unwrap(name, row, args.input_pin, json.loads(f.read_bytes()))
            continue
        result = locate(name, model, proc, row, root / "private" / "images")
        store_one(f, wrap(name, row, args.input_pin, result))


if __name__ == "__main__":
    main()
