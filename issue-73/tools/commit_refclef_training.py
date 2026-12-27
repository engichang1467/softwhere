"""Commit to sorted membership lists from the predeclared training export only.

This audit accepts no raw mixed-split release. An independent custodian can
compute matching digests using its existing, authorized UNC training projection.
A count or a local hash cannot itself establish the origin of the split.
"""
import argparse
import hashlib
import json
import unicodedata
from pathlib import Path

FILE_PIN = "0e58b79cdc2a557b713e934fb8d16c9671774c55f56764ac229129ce23d73756"


def commitment(rows):
    """Sort by native tuple order and retain multiplicity, except for the photos."""
    photos = set()
    targets = []
    expressions = []
    for row in rows:
        if row.get("split", "train") != "train":
            raise ValueError("A training-only source is required")
        photo = row["image_id"]
        if (type(photo) is not int or photo < 0 or
                not Path(row["image_path"]).stem.isdecimal() or int(Path(row["image_path"]).stem) != photo):
            raise ValueError("Photo ID must agree with the filename")
        coords = row["bbox"]
        if len(coords) != 4 or any(type(x) not in (int, float) or not float(x).is_integer() for x in coords):
            raise ValueError("Expected integer-valued XYWH")
        target = (photo, *map(int, coords))
        if min(target[1:3]) < 0 or min(target[3:]) <= 0:
            raise ValueError("Invalid box")
        photos.add((photo,))
        targets.append(target)
        if not row["sentences"]:
            raise ValueError("Missing referring expression")
        for sentence in row["sentences"]:
            label = " ".join(unicodedata.normalize("NFC", sentence).casefold().split())
            if not label:
                raise ValueError("Empty referring expression")
            expressions.append((*target, label))
    if not photos:
        raise ValueError("Empty population")
    out = {"schema": "refclef-train-commitment-v1"}
    for name, records in (("images", photos), ("boxes", targets), ("expressions", expressions)):
        h = hashlib.sha256()
        for record in sorted(records):
            h.update((json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
        out[name] = {"count": len(records), "sha256": h.hexdigest()}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", type=Path, required=True)
    p.add_argument("--compare", type=Path, help="An independently supplied aggregate receipt only")
    args = p.parse_args()
    data = args.training.read_bytes()
    if hashlib.sha256(data).hexdigest() != FILE_PIN:
        p.error("Wrong training source")
    result = commitment(json.loads(data))
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.compare is not None:
        if json.loads(args.compare.read_bytes()) != result:
            p.error("Mismatch. Keep scoring blocked.")
        print("Digests agree. Verify independent provenance and all other eligibility checks separately.")


if __name__ == "__main__":
    main()
