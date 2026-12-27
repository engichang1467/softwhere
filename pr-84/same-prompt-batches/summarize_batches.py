"""Summarize the differential control without exporting tokens or model outputs."""

import csv
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

from unpadded_batch import make_groups


def main():
    orig = Path("toy-batch-results.json").read_bytes()
    d = json.loads(orig)
    assert d["kind"] == "tiny-cpu-generation-diagnostic" and d["budget"] == 72
    assert d["weights"] == "random" and not any(
        d[k]
        for k in (
            "training",
            "real_images",
            "pretrained",
            "accelerator",
            "input_padding",
            "language_cache",
        )
    )
    rows = d["sequences"]
    keys = ("width", "mode", "seed", "side", "bf16")
    used = {tuple(r[k] for k in keys) for r in rows}
    expected = set(
        itertools.product(
            (1, 2, 4, 8),
            ("image_only", "question_aware"),
            (42, 43),
            (0, 1),
            (False, True),
        )
    )
    assert len(rows) == len(used) == 64 and expected == used
    out = []
    metrics = (
        "cells",
        "through_stop_differences",
        "stop_differences",
        "likelihood_differences",
        "box_differences",
        "decision_differences",
        "scalar_valid",
        "batch_valid",
        "record_differences",
        "control_failures",
        "calls",
        "rows_forwarded",
    )
    counts = []
    for width in (1, 2, 4, 8):
        shape = make_groups(width)
        partial = make_groups(width, reuse=True)
        assert shape[-1] == partial[-1] == ("sham",)
        assert all(
            r["cells"] == 13 and r["calls"] == len(shape)
            for r in rows
            if r["width"] == width
        )
        # 2 seeds; 10,136 B requests per seed and 64 D anchors per seed use the full layout.
        groups = Counter()
        for schedule, num in ((shape, 2 * (10136 + 64)), (partial, 2 * (10136 - 64))):
            for g in schedule:
                groups[len(g)] += num
        assert sum(k * v for k, v in groups.items()) == 466640
        assert sum(groups.values()) <= 466640
        counts.append(
            dict(
                width=width,
                grouped_calls=sum(groups.values()),
                blocks=dict(sorted(groups.items())),
            )
        )
        for bf16 in (False, True):
            a = [r for r in rows if r["width"] == width and r["bf16"] == bf16]
            assert len(a) == 8
            record = dict(
                width=width,
                precision="cpu_bf16" if bf16 else "cpu_fp32",
                **{k: sum(r[k] for r in a) for k in metrics},
            )
            if width == 1:
                assert (
                    not record["record_differences"] and not record["control_failures"]
                )
            out.append(record)
    result = dict(
        diagnostic=d["kind"],
        source_sha256=hashlib.sha256(orig).hexdigest(),
        synthetic_only=True,
        training=False,
        accelerator_measured=False,
        toy_counts=out,
        analytical_design_counts=counts,
    )
    with Path("batch-summary.json").open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    with Path("batch-summary.csv").open("x") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    print(Path("batch-summary.csv").read_text().strip())
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
