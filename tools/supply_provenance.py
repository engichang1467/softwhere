"""PR 118. Metadata only. No images, mask decoding, outcomes or public row exports."""

import json
import re
from collections import defaultdict
from hashlib import file_digest
from math import ceil
from urllib.parse import unquote, urlsplit

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.stats import binom, nbinom

from tools.oi_train_frame import NOUNS
from tools.scale_frame import ADDED

WORDS = NOUNS | ADDED
PANELS = (4615, 10500)
PINS = {
    "nutb-official.json": "e7efaf664cc5b091ff8d2a8c68262d605965e39b1beb49c6db8d5a0c24442792",
    "coco.json": "610fce4944abdeb15354cc765333805529359d12d88f2f711393ca586901d01d",
    "lvis.json": "3741bead824ff960d4f3780a33988588289a58fa3505ee8a6fb7d6a7b1629487",
    "unlabeled.json": "659476821f469b90e8e47f44e95aee7afe7d59961bdb8d61418556a31ac5a11d",
    "paco.json": "99d5bb11554393f56f50622e0d7b91448763931fbde87e2c7efa06fe7923fd12",
    "nut365.json": "a1fa2f5791a02ae49c76eb854c5cbc32e8397278f8d37031ad11e6a1a832ed90",
    "nutb.jsonl": "6881d304dfc9793b6363dcd5a9818072f553101b42a62b6cfe12b62a345b284c",
}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def check(file, h):
    with file.open("rb") as stream:
        need(file_digest(stream, "sha256").hexdigest() == h, "source digest")


def unique(pairs):
    d = dict(pairs)
    need(len(d) == len(pairs), "duplicate field")
    return d


def nonfinite(x):
    raise ValueError("nonfinite number")


def read(file):
    with file.open() as stream:
        return json.load(stream, object_pairs_hook=unique, parse_constant=nonfinite)


def archive(root, source):
    p = root / (source + ".json")
    check(p, PINS[p.name])
    return read(p)


def original(url):
    p = urlsplit(url)
    if not (p.hostname or "").endswith(
        (".staticflickr.com", ".static.flickr.com", ".static.flickr.net", ".flickr.com")
    ):
        return ""
    m = re.search(r"/(\d+)_", p.path)
    return str(int(m[1])) if m else ""


def owner(url):
    p = urlsplit(url)
    if p.hostname not in {"flickr.com", "www.flickr.com"}:
        return ""
    m = re.fullmatch(r"/(?:photos|people)/([^/]+)/?", unquote(p.path))
    return m[1].strip().casefold() if m else ""


def parental(work, blocked, originals):
    from tools.grounding_source_screen import PINS as PRIOR_PINS
    from tools.oi_source_history import prior

    for name in ("image_data.json", "annotations.zip"):
        check(work / name, PRIOR_PINS[name])
    old = prior(work)
    need(len(blocked) == 203315 and blocked == old | originals, "history changed")
    return {
        "prior": len(old),
        "coco": len(originals),
        "both": len(old & originals),
        "union": len(blocked),
    }


def capacity(edges):
    # Components are built BEFORE owner matching. Certify the maximum using an
    # alternating path vertex cover, including when a greedy choice is suboptimal.
    if not edges:
        return 0
    a, b = {}, {}
    rows, cols = [], []
    for h, j in set(edges):
        rows.append(a.setdefault(h, len(a)))
        cols.append(b.setdefault(j, len(b)))
    graph = csr_matrix(([1] * len(rows), (rows, cols)), shape=(len(a), len(b)))
    matches = maximum_bipartite_matching(graph, perm_type="column")
    inverse = {j: i for i, j in enumerate(matches) if j >= 0}
    start = {i for i, j in enumerate(matches) if j < 0}
    seen = set()
    stack = list(start)
    while stack:
        i = stack.pop()
        for j in graph.indices[graph.indptr[i] : graph.indptr[i + 1]]:
            if j not in seen:
                seen.add(j)
                need(j in inverse, "augmenting path")
                if inverse[j] not in start:
                    stack.append(inverse[j])
                    start.add(inverse[j])
    need(
        len(a) - len(start) + len(seen) == len(inverse)
        and all(x not in start or y in seen for x, y in zip(rows, cols, strict=True)),
        "cover",
    )
    return len(inverse)


class Groups:
    def __init__(self):
        self.parent = {}
        self.size = defaultdict(int)

    def top(self, x):
        p = self.parent
        p.setdefault(x, x)
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def add(self, x, y):
        a, b = self.top(x), self.top(y)
        if a == b:
            return
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b] + 1


def minimum(k, p):
    need(k > 0 and 0 < p <= 1, "panel design")
    low, hi = k - 1, ceil(k / p)
    while binom.sf(k - 1, hi, p) < 0.975:
        hi *= 2
    while hi > low + 1:
        mid = (low + hi) // 2
        if binom.sf(k - 1, mid, p) >= 0.975:
            hi = mid
        else:
            low = mid
    need(
        hi == k + nbinom.ppf(0.975, k, p)
        and binom.sf(k - 1, hi - 1, p) < 0.975 <= binom.sf(k - 1, hi, p),
        "tail check",
    )
    return hi


def planning():
    return [
        {
            "rate": p,
            "expectation": ceil(sum(PANELS) / p),
            "calibration": minimum(PANELS[0], p),
            "validation": minimum(PANELS[1], p),
        }
        for p in (0.05, 0.1, 654 / 5740, 0.15, 0.2, 0.3)
    ]
