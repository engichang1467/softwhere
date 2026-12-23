"""Convert the pinned UNC release to grouped, content-checked TextAware inputs."""

import argparse
import hashlib
import itertools
import json
import math
import pickle
import shutil
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from textaware.refcoco import FORMAT, SPLITS, Frame, digest, iou

ARCHIVE_SHA256 = "7f924bb7ed8dc4568058e4ff626281918d56e5206f4c868c5a80f088f38c8bf0"


ARCHIVE_URL = ("https://web.archive.org/web/20220413011718id_/"
               "https://bvisionweb1.cs.unc.edu/licheng/referit/data/refcoco.zip")


def download(archive, photos, smoke):
    """Fetch the pinned archive and only the COCO files referenced by UNC."""
    import httpx

    archive.parent.mkdir(parents=True, exist_ok=True)
    photos.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        tmp = archive.with_suffix(".part")
        with httpx.stream("GET", ARCHIVE_URL, follow_redirects=True, timeout=90) as response, tmp.open("wb") as f:
            response.raise_for_status()
            for chunk in response.iter_bytes():
                f.write(chunk)
        if digest(tmp) != ARCHIVE_SHA256:
            raise ValueError("Unexpected UNC download checksum")
        tmp.replace(archive)
    instances, refs = read_archive(archive)
    ordered = split_images(instances, refs, 32)
    names = [Path(r["image"]).name for r in ordered.values() if not smoke or r["split"] == "engineering"]
    with httpx.Client(timeout=45) as client:
        def fetch(name):
            path = photos/name
            if path.exists():
                return
            tmp = path.with_suffix(".part")
            for attempt in range(4):
                try:
                    data = client.get("https://s3.amazonaws.com/images.cocodataset.org/train2014/"+name)
                    data.raise_for_status()
                    tmp.write_bytes(data.content)
                    with Image.open(tmp) as im:
                        im.load()
                    tmp.replace(path)
                    return
                except (httpx.HTTPError, OSError):
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)
        with ThreadPoolExecutor(8) as pool:
            for _ in pool.map(fetch, names):
                pass


class PrimitiveReader(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError("Expected primitive UNC annotation data")


def read_archive(path):
    if digest(path) != ARCHIVE_SHA256:
        raise ValueError("Unexpected UNC archive checksum")
    with zipfile.ZipFile(path) as z:
        with z.open("refcoco/refs(unc).p") as f:
            refs = PrimitiveReader(f, encoding="latin1").load()
        with z.open("refcoco/instances.json") as f:
            instances = json.load(f)
    return instances, refs


def unique(rows):
    result = {row["id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate COCO ID")
    return result


def group(instances, refs):
    images = unique(instances["images"])
    annotations = unique(instances["annotations"])
    seen, sentences, grouped = set(), set(), {}
    for ref in refs:
        iid, rid, aid = ref["image_id"], ref["ref_id"], ref["ann_id"]
        im, ann = images[iid], annotations[aid]
        if (ann["image_id"] != iid or rid in seen or ref["split"] not in ("train", "val", "testA", "testB")
                or not ref["sentences"] or im["file_name"] != f"COCO_train2014_{iid:012}.jpg"):
            raise ValueError("Invalid RefCOCO join or reference")
        seen.add(rid)
        width, height = im["width"], im["height"]
        x, y, w, h = ann["bbox"]
        if not (0 <= x < x+w <= width + 1e-5 and 0 <= y < y+h <= height + 1e-5):
            raise ValueError("Invalid COCO box")
        row = grouped.setdefault(iid, dict(image_id=iid, size=[width, height], split=ref["split"],
                                           image="images/"+im["file_name"], expressions=[]))
        if row["split"] != ref["split"]:
            raise ValueError("Image occurs in multiple splits")
        for sentence in ref["sentences"]:
            sid, text = sentence["sent_id"], sentence["sent"].strip()
            if sid in sentences or not text or "<image>" in text:
                raise ValueError("Invalid expression or duplicate sentence ID")
            sentences.add(sid)
            row["expressions"].append(dict(ref_id=rid, ann_id=aid, sent_id=sid, text=text,
                                           box=[x, y, min(width, x+w), min(height, y+h)]))
    return grouped


def partition(grouped, engineering=32):
    # Reserve engineering IDs in the pinned instances order, before any inspection of predictions.
    train = [i for i, row in grouped.items() if row["split"] == "train"]
    if len(train) <= engineering + 1:
        raise ValueError("Need disjoint training, development and engineering photos")
    ordered = sorted(train[engineering:], key=lambda i: hashlib.sha256(f"refcoco-v1/{i}".encode()).digest())
    for i in train[:engineering]:
        grouped[i]["split"] = "engineering"
    for n, i in enumerate(ordered):
        grouped[i]["split"] = "development" if n < max(1, round(len(train)*0.1)) else "fit"


def split_images(instances, refs, engineering):
    grouped = group(instances, refs)
    ordered = {im["id"]: grouped[im["id"]] for im in instances["images"] if im["id"] in grouped}
    partition(ordered, engineering)
    return ordered


def pairs(expressions):
    # Deterministic maximal matching. Each sentence participates at most once.
    used, result = set(), []
    for a, b in itertools.combinations(range(len(expressions)), 2):
        if a in used or b in used:
            continue
        x, y = expressions[a], expressions[b]
        if (x["ann_id"] != y["ann_id"] and x["text"].casefold() != y["text"].casefold()
                and iou(x["box"], y["box"]) < 0.5):
            result.append([a, b])
            used.update((a, b))
    return result


def check_release(files, grouped):
    """Match LMMS rows to original IDs without treating its 'val' as UNC validation."""
    import pyarrow.parquet as pq
    from re import fullmatch

    counts = Counter()
    for path in sorted(files):
        for batch in pq.ParquetFile(path).iter_batches(columns=["file_name", "question_id", "answer", "bbox"]):
            for item in batch.to_pylist():
                match = fullmatch(r"COCO_train2014_([0-9]+)_[0-9]+[.]jpg", item["file_name"])
                row = grouped.get(int(match[1])) if match else None
                if not row:
                    counts["unmatched_image"] += 1
                    continue
                x, y, w, h = item["bbox"]
                candidates = {r["ann_id"] for r in row["expressions"]
                              if all(math.isclose(a, b, abs_tol=1e-3) for a, b in zip(
                                  r["box"], [x, y, x+w, y+h], strict=True))}
                if len(candidates) != 1:
                    counts["unresolved_box"] += 1
                    continue
                texts = {r["text"].casefold() for r in row["expressions"] if r["ann_id"] in candidates}
                counts["matched_box_"+row["split"]] += 1
                counts["missing_expression"] += sum(s.strip().casefold() not in texts for s in item["answer"])
                counts["different_question_id"] += int(str(next(iter(candidates))) != item["question_id"])
    return dict(counts)


def check_thumbnail(image, split, iid, buckets):
    """Screen cross-split near copies by 64-bit difference hash and thumbnail error."""
    gray = image.convert("L")
    low = gray.resize((9, 8)).tobytes()
    code = sum((low[i] > low[i+1]) << (i-i//9) for i in range(72) if i % 9 != 8)
    thumb = gray.resize((16, 16)).tobytes()
    # At most three differing bits guarantees one shared 16-bit chunk.
    for shift in range(0, 64, 16):
        bucket = buckets[shift, (code >> shift) & 65535]
        for other, old_id, old_code, old_thumb in bucket:
            if other != split and (code ^ old_code).bit_count() <= 3:
                if sum(abs(a-b) for a, b in zip(thumb, old_thumb)) <= 3*len(thumb):
                    return other, old_id
    for shift in range(0, 64, 16):
        buckets[shift, (code >> shift) & 65535].append((split, iid, code, thumb))
    return None


def prepare(instances, refs, photos, output, *, engineering=32, smoke=False, quarantine=False,
            overfit_pair=False, source=ARCHIVE_SHA256):
    if overfit_pair and not smoke:
        raise ValueError("Single-pair overfit is for engineering only")
    ordered = split_images(instances, refs, engineering)
    output.mkdir(parents=True, exist_ok=True)
    (output/"images").mkdir(exist_ok=True)
    audit = dict(format=FORMAT, source_sha256=source, engineering_only=smoke, splits={})
    hashes, thumbnails = {}, defaultdict(list)
    rows = defaultdict(list)
    # Keep official evaluation photos first. A lower-priority duplicate is
    # excluded before sentence expansion, including from image distillation.
    priority = ("testA", "testB", "val", "development", "engineering", "fit")
    for row in sorted(ordered.values(), key=lambda r: (priority.index(r["split"]), r["image_id"])):
        iid = row["image_id"]
        split = row["split"]
        if smoke and split != "engineering":
            continue
        target = output/row["image"]
        path = photos/target.name
        sha = digest(path)
        row["sha256"] = sha
        with Image.open(path) as image:
            image.load()
            if list(image.size) != row["size"]:
                raise ValueError("Wrong photo dimensions")
            exact = sha in hashes and hashes[sha][0] != split
            match = hashes[sha] if exact else check_thumbnail(image, split, iid, thumbnails)
        if match:
            if not quarantine:
                raise ValueError("Duplicate photo crosses splits. Review or pass --quarantine-cross-split")
            audit.setdefault("quarantine", []).append(dict(
                excluded=iid, split=split, retained=match[1], retained_split=match[0], exact=exact))
            continue
        hashes[sha] = split, iid
        if not target.exists():
            try:
                target.hardlink_to(path)
            except OSError:
                shutil.copyfile(path, target)
        if digest(target) != sha:
            raise ValueError("Prepared photo differs from its source")
        row["pairs"] = pairs(row["expressions"])
        rows[split].append(row)
    if overfit_pair:
        first = next((r for r in rows["engineering"] if r["pairs"]), None)
        if first is None:
            raise ValueError("No eligible engineering pair")
        rows["engineering"] = [dict(first, expressions=[first["expressions"][i] for i in first["pairs"][0]],
                                    pairs=[[0, 1]])]
        audit["overfit_pair"] = True
    for split in (("engineering",) if smoke else SPLITS):
        data = rows[split]
        if not data:
            raise ValueError(f"Missing {split} records")
        path = output/f"{split}.jsonl"
        tmp = path.with_suffix(".tmp")
        quality = defaultdict(list)
        with tmp.open("w") as out:
            for row in data:
                out.write(json.dumps(row, sort_keys=True, allow_nan=False)+"\n")
                frame = Frame(*row["size"])
                for ref in row["expressions"]:
                    box = ref["box"]
                    area = (box[2]-box[0])*(box[3]-box[1])
                    size = "small" if area < 32**2 else "medium" if area < 96**2 else "large"
                    quality[size].append(iou(frame.decode(frame.encode(box)), box))
        tmp.replace(path)
        audit["splits"][split] = dict(
            sha256=digest(path), images=len(data), pairs=sum(len(r["pairs"]) for r in data),
            unpaired_images=sum(not r["pairs"] for r in data),
            references=len({e["ref_id"] for r in data for e in r["expressions"]}),
            expressions=sum(len(r["expressions"]) for r in data),
            quantization_iou={k: sum(v)/len(v) for k, v in quality.items()})
    temp = output/"audit.tmp"
    temp.write_text(json.dumps(audit, indent=2, sort_keys=True)+"\n")
    temp.replace(output/"audit.json")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quarantine-cross-split", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--overfit-pair", action="store_true", help="Keep only the first engineering pair")
    parser.add_argument("--engineering-only", action="store_true")
    parser.add_argument("--lmms-val", type=Path, nargs="+")
    args = parser.parse_args()
    if args.overfit_pair and not args.engineering_only:
        parser.error("--overfit-pair requires --engineering-only")
    if args.download:
        download(args.archive, args.photos, args.engineering_only)
    instances, refs = read_archive(args.archive)
    if args.lmms_val:
        print(json.dumps(check_release(args.lmms_val, group(instances, refs))))
    print(json.dumps(prepare(instances, refs, args.photos, args.output, smoke=args.engineering_only,
                             quarantine=args.quarantine_cross_split, overfit_pair=args.overfit_pair)))


if __name__ == "__main__":
    main()
