"""Train-only source identity exclusions for the frozen frame. No evaluation labels."""

import hashlib
import json
import re
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile


def digest(a):
    return hashlib.sha256(a).hexdigest()


class Ranged:
    def __init__(self, url):
        self.url = url
        with urlopen(Request(url, method="HEAD"), timeout=60) as f:
            self.end = int(f.headers["Content-Length"])
        self.pos = 0

    def seekable(self):
        return True

    def seek(self, v, w=0):
        self.pos = [0, self.pos, self.end][w] + v
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        n = min(self.end - self.pos, n if n >= 0 else self.end)
        if n <= 0:
            return b""
        r = Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        with urlopen(r, timeout=90) as f:
            if f.status != 206:
                raise ValueError("range required")
            a = f.read(n + 1)
            if len(a) != n:
                raise ValueError("truncated member")
        self.pos += n
        return a


def prior(base):
    with ZipFile(base / "image_data.json") as z:
        vg = json.loads(z.read("image_data.json"))
    ids = {str(r["flickr_id"]) for r in vg if r.get("flickr_id")}
    with ZipFile(base / "annotations.zip") as z:
        ids.update(Path(k).stem for k in z.namelist() if k.endswith(".xml"))
    return ids


def coco_train():
    ids = set()
    url = "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip"
    with ZipFile(Ranged(url)) as z:
        b = z.read("annotations/instances_train2017.json")
        # Parse only train image metadata. Do not read official validation members.
        info = json.loads(b[: b.index(b'"annotations":')].rstrip().rstrip(b",") + b"}")
    for row in info["images"]:
        x = re.search(r"/(\d+)_", row["flickr_url"])
        if x:
            ids.add(x.group(1))
    return ids, digest(b)


if __name__ == "__main__":
    import os

    root = Path(os.environ["JOB"]) / "private"
    old = prior(Path(os.environ["PREV"]) / "work")
    c, pin = coco_train()
    if len(c) < 110000 or len(old) < 100000:
        raise ValueError("incomplete original-ID history")
    body = json.dumps(sorted(old | c), separators=(",", ":")).encode()
    (root / "exclude.json").write_bytes(body)
    print(
        "VG plus Flickr30k", len(old), "COCO train", len(c), "total", len(old | c), "train digest", pin
    )
