"""Download publisher training-annotation mask archives into a private cache."""

import hashlib
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from tools.vg_retired_draw import write


def download(item):
    root, code = item
    dest = root / ("masks-" + code + ".zip")
    url = f"https://storage.googleapis.com/openimages/v5/train-masks/train-masks-{code}.zip"
    for delay in (0, 3, 10):
        time.sleep(delay)
        try:
            if not dest.exists():
                temp = dest.with_suffix(".part")
                with urllib.request.urlopen(url, timeout=100) as r, temp.open("wb") as f:
                    assert r.status == 200 and int(r.headers["Content-Length"]) < 1500000000
                    while chunk := r.read(1024**2):
                        f.write(chunk)
                    assert f.tell() == int(r.headers["Content-Length"])
                with ZipFile(temp) as z:
                    assert len(z.namelist()) > 50000
                temp.rename(dest)
            with dest.open("rb") as f:
                h = hashlib.file_digest(f, "sha256").hexdigest()
            print(code, "validated", flush=True)
            return code, h
        except (ValueError, OSError, BadZipFile, AssertionError) as e:
            print(code, type(e).__name__, getattr(e, "code", None), flush=True)
    raise RuntimeError("unavailable train mask archive")


if __name__ == "__main__":
    root = Path(os.environ["JOB"]) / "private"
    with ThreadPoolExecutor(5) as workers:
        pairs = list(workers.map(download, [(root, c) for c in "0123456789abcdef"]))
    write(root / "archives.json", dict(pairs))
