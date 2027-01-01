"""Upper bounds from *public metadata* only. No pixels, recipient roster or mask reads."""

import argparse
import csv
import json
import re
from collections import defaultdict
from hashlib import file_digest
from pathlib import Path

from tools.flickr_qualification import original
from tools.grounding_source_screen import require

TRAIN = "7fac836ec29afdbda7396fe5473c4156908d60d248cae75892f5a94f08016516"
OVERLAPS = "8c94d5b639b89016ebb970e192eb5a65d301916ece2c731eb5a211f14b4cf8a2"
MASK_INDEX = "d0c3c35d7209ad792d1d5acaafd490f234778010c7ecbad829d3455fceb4ae34"


def checked(path, expected):
    with path.open("rb") as handle:
        require(file_digest(handle, "sha256").hexdigest() == expected, "source digest mismatch")


def ceiling(train, crosswalk, labels):
    ids = [original(s.strip()) for s in train]
    require(ids and len(set(ids)) == len(ids), "duplicate training identifier")
    training = set(ids)
    links = defaultdict(set)
    mapping = csv.DictReader(crosswalk)
    require(mapping.fieldnames == ["flickr30k_id", "open_images_id"], "wrong mapping columns")
    pairs = 0
    for row in mapping:
        fid, oid = original(row["flickr30k_id"]), row["open_images_id"]
        require(re.fullmatch("[0-9a-f]{16}", oid) is not None, "malformed image key")
        pairs += 1
        if fid in training:
            links[fid].add(oid)

    # Keep only mask identifiers for already linked photographs. A relation is
    # optimistic: neither the correct object nor semantic usability is implied.
    masks = {oid: set() for group in links.values() for oid in group}
    table = csv.reader(labels)
    header = next(table, [])
    require(header[:4] == ["MaskPath", "ImageID", "LabelName", "BoxID"], "wrong mask columns")
    rows = 0
    for fields in table:
        require(len(fields) == len(header), "malformed training index")
        rows += 1
        if fields[1] in masks:
            require(bool(fields[0] and fields[3]), "empty annotation")
            masks[fields[1]].add(fields[0])

    # Two single-mask matches to different OID images are not a two-target match.
    occupancy = [max(len(masks[k]) for k in group) for group in links.values()]
    counts = [sum(n >= minimum for n in occupancy) for minimum in (0, 1, 2)]
    return {
        "training_photos": len(training),
        "mapping_rows_all_splits": pairs,
        "segmentation_index_rows": rows,
        "mapped_training_photos": counts[0],
        "any_mask_training_photos": counts[1],
        "two_masks_same_image_photos": counts[2],
        "two_mask_block_upper_bound": counts[2] // 2,
        "pixels_accessed": 0,
        "cleared_blocks": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("train", "crosswalk", "index"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    checked(args.train, TRAIN)
    checked(args.crosswalk, OVERLAPS)
    checked(args.index, MASK_INDEX)
    with (
        args.train.open(encoding="utf-8") as train,
        args.crosswalk.open(encoding="utf-8-sig", newline="") as mapping,
        args.index.open(encoding="utf-8-sig", newline="") as labels,
    ):
        result = ceiling(train, mapping, labels)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
