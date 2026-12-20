"""Enumerate the bounded PR55 output-map replacement experiment on saved evidence."""

import argparse
from hashlib import sha256
import itertools
import json
import os
from pathlib import Path

import numpy as np

import attribution
import component_game
import interleave
import order_check
from panel import FIT_COMMIT, REPORTER, STUDY_SHA256, align, load, receipt, require


ORDERS = tuple("".join(p) for p in itertools.permutations("1234"))
METHODS = ("live_exchange", "live_replay")
PROTOCOL = "c222e68d62b8b76479a9209461cf0cd3fd5ff8fd5b0a4523746b520fe91d362d"


def run_panel(panel):
    """Only pooled counts, hashes of complete arrays and paired intervals leave here."""
    e, r = (panel.arms[arm] for arm in METHODS)
    selected = np.flatnonzero(e["targets"] >= 6)
    targets = e["targets"][selected].astype(np.int64)
    unique, scene = np.unique(panel.scenes, return_inverse=True)
    require(len(selected) == 810 and targets.sum() == 8489 and len(unique) == 2010,
            "Wrong calibration support")
    n = len(selected)
    totals = {key: np.zeros((24, 16), np.int64)
              for key in ("hits", "gained", "lost", "duplicates", "off")}
    game = np.empty((n, 24, 16, 2), np.int64)
    processed = sha256()
    for j, i in enumerate(selected):
        x, y = e["scores"][i], r["scores"][i]
        layout = interleave.layouts(x, y)
        order_check.verify(x, y, layout)
        row = component_game.evaluate(panel.labels[i], layout, e["sites"][i], r["sites"][i])
        require(row["hits"][0, 0] == e["hits"][i] and row["hits"][0, 15] == r["hits"][i],
                "Native endpoint changed")
        for key in totals:
            totals[key] += row[key]
        processed.update(np.asarray(layout, dtype="<i2").tobytes())
        game[j] = np.stack((row["gained"], row["lost"]), axis=-1)
        if j % 135 == 134:
            print(panel.seed, j+1, "of", n, "crowded images certified", flush=True)
    require(np.all(totals["hits"] + totals["duplicates"] + totals["off"] == n*72)
            and np.array_equal(totals["hits"] - totals["hits"][:, :1],
                               totals["gained"] - totals["lost"]), "Incomplete composition")
    attr = attribution.analyze(game, targets, scene[selected].astype(np.int64))
    primary = panel.published["contrasts"]["live_replay-live_exchange"]["crowded_recall"]
    native = attr["gap"]["native"]["net_pp"]
    for name in ("estimate", "low", "high"):
        require(abs(native[name] - primary["delta" if name=="estimate" else name]) < 1e-10,
                "Native gap does not match the release")
    shifts = totals["hits"][:, 15] - totals["hits"][:, 0]
    counts = dict(positive=int((shifts > 0).sum()), zero=int((shifts == 0).sum()),
                  negative=int((shifts < 0).sum()))
    return dict(seed=panel.seed, attr=attr, counts=counts, totals={k: a.tolist() for k,a in totals.items()},
                episode_sha256=processed.hexdigest(),
                outcome_sha256=sha256(np.asarray(game, dtype="<i8").tobytes()).hexdigest(),
                observed=dict(images=int(n), components=int(targets.sum()), layouts=n*24*16))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("release", type=Path)
    p.add_argument("receipts", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    require(os.environ.get("SOFTWHERE_BACKEND") == "cpu" and not args.destination.exists(),
            "Use offline CPU with a new location")
    require(sha256(Path(__file__).with_name("order_protocol.md").read_bytes()).hexdigest()
            == PROTOCOL, "Wrong protocol")
    record = receipt(args.release)
    panels = [load(seed, record, args.receipts, exposures=True) for seed in (42, 43)]
    align(*panels)
    out = dict(study_sha256=STUDY_SHA256, fit=FIT_COMMIT, reporter=REPORTER,
               protocol_sha256=PROTOCOL, orders=list(ORDERS), draws=20000, bootstrap_seed=42,
               seeds={str(panel.seed): run_panel(panel) for panel in panels})
    require(sum(item["observed"]["layouts"] for item in out["seeds"].values()) == 622080,
            "Incomplete factorial study")
    content = (json.dumps(out, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()
    with args.destination.open("xb") as fh:
        fh.write(content)
    print("Verified linked K72 decompositions", sha256(content).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
