"""Read the original mixed annotation archive, retrieve fit JPEGs only and verify the frozen roster."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Lock

from PIL import Image

from textaware.refcoco import digest
from tools import prepare_refcoco as unc
from tools.d3_reader import AUDIT

FIT = "718088973d7d4c05ea8032dc2a55c334d43d953c5388488c911546193d575cce"
ALLOWLIST = "a8d9aaeedd421b3334b50875e6fdb058b4f2192bbef4cfb2bacb4e3a2c9ef30b"
SOURCE = "https://s3.amazonaws.com/images.cocodataset.org/train2014/"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def roster(archive, audit_file):
    require(digest(audit_file) == AUDIT, "wrong original audit")
    meta = json.loads(audit_file.read_bytes())
    require(
        meta["source_sha256"] == unc.ARCHIVE_SHA256 and meta["splits"]["fit"]["sha256"] == FIT,
        "wrong data identity",
    )
    entries = unc.split_images(*unc.read_archive(archive), 32)
    skip = {row["excluded"] for row in meta["quarantine"] if row["split"] == "fit"}
    require(len(skip) == 1 and all(entries[i]["split"] == "fit" for i in skip), "quarantine drift")
    result = []
    for key, row in sorted(entries.items()):
        if key in skip or row["split"] != "fit":
            continue
        require(row["image"] == f"images/COCO_train2014_{key:012}.jpg", "bad input path")
        row["pairs"] = unc.pairs(row["expressions"])
        result.append(row)
    require(
        len(result) == 15262
        and sum(len(v["expressions"]) for v in result) == 108472
        and sum(len(v["pairs"]) for v in result) == 46717,
        "counts changed",
    )
    return result


def recover(rows, folder, *, download):
    from httpx import Client, HTTPError

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "images").mkdir(exist_ok=True)
    require(not folder.is_symlink() and not (folder / "images").is_symlink(), "unsafe output")
    require(
        all(
            r["split"] == "fit" and r["image"] == f"images/COCO_train2014_{r['image_id']:012}.jpg"
            for r in rows
        )
        and len({r["image_id"] for r in rows}) == len(rows),
        "role error",
    )
    allowed = {row["image"] for row in rows}
    identity = sha256(("\n".join(sorted(allowed)) + "\n").encode()).hexdigest()
    require(
        identity == ALLOWLIST and len(rows) == len(allowed) == 15262, "wrong approved image allowlist"
    )
    attempts = 0
    guard = Lock()
    with Client(timeout=35, follow_redirects=False) as client:

        def get(row):
            nonlocal attempts
            p = folder / row["image"]
            require(not p.is_symlink(), "redirected file")
            if not p.exists() and download:
                for attempt in range(4):
                    try:
                        require("images/" + p.name in allowed, "unapproved request")
                        with guard:
                            attempts += 1
                        data = client.get(SOURCE + p.name)
                        data.raise_for_status()
                        temp = p.with_suffix(".part")
                        require(not temp.is_symlink(), "redirected temporary file")
                        temp.write_bytes(data.content)
                        with Image.open(temp) as image:
                            image.verify()
                        temp.replace(p)
                        break
                    except (HTTPError, OSError):
                        if attempt == 3:
                            return False
                        time.sleep(2**attempt)
            if not p.is_file():
                return False
            with Image.open(p) as im:
                require(list(im.size) == row["size"] and im.format == "JPEG", "bad dimensions or format")
                im.verify()
            row["sha256"] = digest(p)
            return True

        count = 0
        with ThreadPoolExecutor(12) as pool:
            for n, ok in enumerate(pool.map(get, rows), 1):
                count += int(ok)
                if n % 500 == 0 or n == len(rows):
                    print("examined", n, "verified", count, flush=True)
    require(count == len(rows), "incomplete collection")
    return attempts


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for label in ("archive", "audit", "output"):
        p.add_argument("--" + label, type=Path, required=True)
    p.add_argument("--download-fit-only", action="store_true")
    args = p.parse_args()
    rows = roster(args.archive, args.audit)
    attempts = recover(rows, args.output, download=args.download_fit_only)
    body = "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows).encode()
    require(sha256(body).hexdigest() == FIT, "reader fit digest mismatch")
    require(digest(args.audit) == AUDIT, "changed source")
    for name, data in (("fit.jsonl", body), ("audit.json", args.audit.read_bytes())):
        out = args.output / name
        if out.exists():
            require(not out.is_symlink() and out.read_bytes() == data, "prior artifact mismatch")
        else:
            with out.open("xb") as stream:
                stream.write(data)
    print(
        json.dumps(
            dict(
                fit_sha256=FIT,
                audit_sha256=AUDIT,
                images=len(rows),
                pairs=46717,
                expressions=108472,
                requests=attempts,
                allowlist=ALLOWLIST,
                selector_updates=0,
            )
        )
    )


if __name__ == "__main__":
    main()
