"""Draft and validate paired ADE20K questions in the model's center crop."""

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image

from softwhere_experiment_utils import connected_components
from transfer_data import _patch_modes


def normalize(text):
    """Fixed exact match after Unicode, case, punctuation and whitespace normalization."""
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def validate_pair(questions):
    if len(questions) != 2:
        raise ValueError("Expected two questions per image")
    seen = set()
    for q in questions:
        ids = q["target"]
        if (not ids or any(type(i) is not int or not 0 <= i < 37**2 for i in ids)
                or len(set(ids)) != len(ids) or seen.intersection(ids)):
            raise ValueError("Targets must be nonempty disjoint sets of 37x37 patch IDs")
        seen.update(ids)
        prompt, answer = normalize(q["question"]), normalize(q["answer"])
        if not prompt or not answer or f" {answer} " in f" {prompt} " or "<image>" in q["question"]:
            raise ValueError("Empty or answer-revealing question")
    if normalize(questions[0]["question"]) == normalize(questions[1]["question"]):
        raise ValueError("Duplicate questions")


def draft_pair(labels, names):
    """Pick distinct classes with a single component and separated interior points."""
    candidates = []
    for sites in connected_components(labels):
        ids = sorted(sites)
        cls = int(labels.flat[ids[0]])
        if cls not in names or np.count_nonzero(labels == cls) != len(ids):
            continue
        coords = np.array(divmod(np.array(ids), 37)).T
        center = coords[np.linalg.norm(coords - coords.mean(0), axis=1).argmin()]
        y, x = [int(round((v + 0.5) * 100 / 37)) for v in center]
        q = {"question": f"What object is at {x}% from the left and {y}% from the top? Answer with its name.",
             "answer": names[cls], "target": ids}
        candidates.append((center, q))
    for i, (center, first) in enumerate(candidates):
        for other, second in candidates[i+1:]:
            if np.linalg.norm(center - other) < 6 or normalize(first["answer"]) == normalize(second["answer"]):
                continue
            try:
                validate_pair([first, second])
            except ValueError:
                continue
            return [first, second]
    return None


def fingerprint(image):
    return hashlib.sha256(str(image.size).encode() + image.convert("RGB").tobytes()).hexdigest()


def read_pairs(path, root):
    rows = []
    keys, hashes = set(), set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        validate_pair(row["questions"])
        with Image.open(root / row["image"]) as image:
            actual = fingerprint(image)
        if actual != row["sha256"] or actual in hashes or row["id"] in keys:
            raise ValueError("Changed or duplicate evaluation image")
        keys.add(row["id"])
        hashes.add(actual)
        rows.append(row)
    if not rows:
        raise ValueError("No localized question pairs")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=["training", "validation"], default="validation")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    names = {}
    for line in (args.root / "objectInfo150.txt").read_text().splitlines():
        fields = line.split("\t")
        if fields[0].strip().isdigit():
            names[int(fields[0])] = fields[-1].split(",")[0].strip()
    if not names:
        raise ValueError("Missing ADE20K class names")
    count = 0
    with args.output.open("x") as stream:
        for path in sorted((args.root / "images" / args.split).glob("*.jpg")):
            mask_path = args.root / "annotations" / args.split / (path.stem + ".png")
            with Image.open(path) as image, Image.open(mask_path) as mask:
                if image.size != mask.size:
                    raise ValueError(f"Unaligned mask for {path.stem}")
                questions = draft_pair(_patch_modes(mask), names)
                if questions:
                    row = dict(id=path.stem, image=str(path.relative_to(args.root)), sha256=fingerprint(image),
                               reviewed=False, fresh=False, questions=questions)
                    stream.write(json.dumps(row) + "\n")
                    count += 1
    if not count:
        raise ValueError("No eligible image pairs")
    print(f"Wrote {count} draft pairs for review")


if __name__ == "__main__":
    main()
