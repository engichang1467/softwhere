"""Rebuild a tiny, deterministic RefCOCO engineering-only fit for distributed smoke tests."""
import argparse
import json
from pathlib import Path
import shutil

from textaware.refcoco import FORMAT, digest, load_manifest


def prepare(root, output, photos=4):
    if photos < 1:
        raise ValueError("Need at least one photo")
    items = []
    for row in load_manifest(root, "engineering"):
        if not row["pairs"]:
            continue
        i, j = row["pairs"][0]
        if i == j or min(i, j) < 0 or max(i, j) >= len(row["expressions"]):
            raise ValueError("Invalid engineering pair")
        items.append(dict(row, expressions=[row["expressions"][i], row["expressions"][j]], pairs=[[0, 1]]))
        if len(items) == photos:
            break
    if len({item["image_id"] for item in items}) != photos:
        raise ValueError("Insufficient distinct engineering photos")
    output.mkdir(parents=True, exist_ok=False)
    dest = output / "engineering.jsonl"
    with dest.open("x") as stream:
        for row in items:
            p = Path(row["image"])
            if p.is_absolute() or ".." in p.parts or not (root / p).resolve().is_relative_to(root.resolve()):
                raise ValueError("Invalid engineering image path")
            if digest(root / p) != row["sha256"]:
                raise ValueError("Image checksum changed")
            (output / p).parent.mkdir(parents=True, exist_ok=True)
            with (root / p).open("rb") as src, (output / p).open("xb") as dst:
                shutil.copyfileobj(src, dst)
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    audit = dict(format=FORMAT, engineering_only=True, subset="first-pair-per-photo-v1",
                 parent_sha256=digest(root / "audit.json"), splits={"engineering": dict(
                     images=photos, pairs=photos, expressions=2 * photos, sha256=digest(dest))})
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--photos", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(prepare(args.data_dir, args.output, args.photos)))
