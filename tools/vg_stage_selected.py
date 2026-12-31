"""Retrieve only sealed Stanford VG training photos. Never log per-photo data."""

import argparse
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import HTTPRedirectHandler, Request, build_opener

from PIL import Image


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def source(row):
    path = row["path"]
    if (
        not re.fullmatch(r"/people/rak248/(VG_100K|VG_100K_2)/[0-9]+\.jpg", path)
        or Path(path).name != row["key"] + ".jpg"
    ):
        raise ValueError("source outside registered collection")
    return "https://cs.stanford.edu" + path


def inspect_image(data, row):
    if not (64 <= len(data) <= 8 * 1024 * 1024):
        raise ValueError("file extent")
    with Image.open(BytesIO(data), formats=["JPEG"]) as im:
        if im.size != (row["width"], row["height"]):
            raise ValueError("geometry")
        if im.getexif().get(274, 1) != 1:
            raise ValueError("orientation")
        im.convert("RGB").load()
    return sha256(data).hexdigest()


def fetch(item):
    dest, row = item
    if not row["unique_source"]:
        return "identity_quarantine", None
    url = source(row)
    if dest.exists():
        return "ready", inspect_image(dest.read_bytes(), row)
    status = "unavailable"
    for delay in (0, 2, 9):
        time.sleep(delay)
        try:
            with build_opener(NoRedirect).open(
                Request(url, headers={"User-Agent": "VG-training-research/1.0"}), timeout=18
            ) as req:
                if req.status != 200:
                    raise ValueError("unavailable")
                data = req.read((8 << 20) + 1)
            digest = inspect_image(data, row)
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(data)
            os.replace(tmp, dest)
            return "ready", digest
        except ValueError as exc:
            return (
                str(exc) if str(exc) in {"orientation", "geometry", "file extent"} else "invalid"
            ), None
        except (OSError, EOFError, SyntaxError) as exc:
            status = str(getattr(exc, "code", "unavailable"))
            if status in ("401", "403", "404", "410"):
                break
    return status, None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("private", type=Path)
    ap.add_argument("--expected", required=True)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--private-research-approved", action="store_true", required=True)
    args = ap.parse_args()
    if args.private.is_symlink() or args.private.stat().st_mode & 0o077:
        raise ValueError("requires private directory")
    os.umask(0o077)
    raw = (args.private / "sealed.json").read_bytes()
    if sha256(raw).hexdigest() != args.expected or not 1 <= args.workers <= 6:
        raise ValueError("roster or concurrency")
    rows = [r for block in json.loads(raw)["blocks"] for r in block]
    if len(rows) != 800 or len({source(r) for r in rows}) != 800:
        raise ValueError("source set")
    if any(not re.fullmatch(r"[0-9a-f]{64}", r["targets"][0]["ticket"]) for r in rows):
        raise ValueError("bad key")
    out = args.private / "images"
    out.mkdir(exist_ok=True, mode=0o700)
    if out.is_symlink():
        raise ValueError("no link")

    def path(r):
        return out / (r["targets"][0]["ticket"] + ".jpg")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        completed = []
        for record in pool.map(fetch, [(path(r), r) for r in rows]):
            completed.append(record)
            if len(completed) % 100 == 0:
                print(
                    "Processed",
                    len(completed),
                    "ready",
                    sum(s == "ready" for s, _ in completed),
                    flush=True,
                )
    (args.private / "availability.json").write_text(json.dumps(completed))
    print(dict(Counter(s for s, _ in completed)))


if __name__ == "__main__":
    main()
