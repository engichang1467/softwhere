"""Join the training-only UNC mirror to the historical pairs, retaining no text."""
import hashlib
import json
from pathlib import Path
import argparse

SOURCE = "66ff9a728b7ee45b8a2d72061d244685a75ba4c90956e0640b0165e71cd5afaa"
MANIFEST = "2198f1dc0500c47840e3f2b45a2f296022b848281c90013dc69bdc1d062befa5"
AUDIT = "363db62b2077d500db8fd3f08950192fd0b721093b03ddeff7c42e40fdd5b08d"


def pin(file, expected):
    with file.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Changed input bytes")


def prepare(training, root, out):
    import pyarrow.parquet as pq

    pin(training, SOURCE)
    pin(root / "audit.json", AUDIT)
    pin(root / "development.jsonl", MANIFEST)
    fields = ["image_id", "ann_id", "category_id", "split", "raw_anns"]
    catalog = {}
    for batch in pq.ParquetFile(training).iter_batches(columns=fields):
        for item in batch.to_pylist():
            raw = json.loads(item["raw_anns"])
            if (item["split"] != "train" or item["ann_id"] != raw["id"]
                    or item["image_id"] != raw["image_id"] or item["category_id"] != raw["category_id"]
                    or type(raw["category_id"]) is not int or raw["category_id"] <= 0):
                raise ValueError("Unverified training lookup")
            key = raw["id"]
            if catalog.setdefault(key, raw) != raw:
                raise ValueError("Conflicting annotation identity")
    classes = {}
    photos = pairs = support = covered = 0
    for line in (root / "development.jsonl").read_text().splitlines():
        row = json.loads(line)
        if not row["pairs"]:
            continue
        photos += 1
        cats = []
        for ref in row["expressions"]:
            ann = catalog[ref["ann_id"]]
            x, y, w, h = ann["bbox"]
            box = (x, y, x + w, y + h)
            if (ann["image_id"] != row["image_id"]
                    or any(abs(a - b) > 1e-5 for a, b in zip(box, ref["box"], strict=True))):
                raise ValueError("Historical training geometry mismatch")
            classes[str(ann["id"])] = ann["category_id"]
            cats.append(ann["category_id"])
        pairs += len(row["pairs"])
        n = sum(cats[a] == cats[b] for a, b in row["pairs"])
        support += n
        covered += int(n > 0)
    if (photos, pairs) != (1538, 5068) or not support:
        raise ValueError("Unexpected historical support")
    payload = dict(schema="unc-development-categories-v1", audit_sha256=AUDIT, categories=classes)
    data = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()
    if out.is_symlink() or out.exists() or out.parent.stat().st_mode & 0o077:
        raise ValueError("Need a new file in a private directory")
    with out.open("xb") as stream:
        out.chmod(0o600)
        stream.write(data)
    print(json.dumps(dict(category_sha256=hashlib.sha256(data).hexdigest(), photos=photos, pairs=pairs,
                          annotations=len(classes), same_category_pairs=support,
                          photos_with_same_category_pair=covered), sort_keys=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("training", "root", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    prepare(args.training, args.root, args.out)
