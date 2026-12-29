"""Independent, CPU-only geometry check for the paired development panel in #68.

Read only audit.json and development.jsonl. Never load photos, checkpoints,
predictions or other splits. Size bins use bounding-box area in original
pixels as in evaluate_refcoco, not mask area or normalized coordinates.
Densities describe all 37 x 37 patch centers, not selected K72 patches.
"""

import argparse
import hashlib
import json
import math
import os
import tempfile
from bisect import bisect_left
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

AUDIT = "363db62b2077d500db8fd3f08950192fd0b721093b03ddeff7c42e40fdd5b08d"
EXPECTED = (1699, 4194, 11941, 1538, 5068, 10136)
BINS = ("small", "medium", "large")
CENTERS = tuple(range(7, 518, 14))
SITES = 37**2
METRICS = (
    "center_accuracy", "target_native_area", "donor_native_area",
    "target_canvas_area", "donor_canvas_area", "padding_canvas_area",
    "target_grid_fraction", "donor_grid_fraction", "padding_grid_fraction",
    "target_valid_grid_fraction", "donor_valid_grid_fraction",
    "box_iou", "no_target_center",
)


def _require(condition):
    if not condition:
        raise ValueError("Invalid development manifest, pairing or geometry")


def _area(box):
    x, y, right, bottom = box
    return (right - x) * (bottom - y)


def _bin(area):
    return "small" if area < 32**2 else "medium" if area < 96**2 else "large"


def _iou(a, b):
    dx = min(a[2], b[2]) - max(a[0], b[0])
    dy = min(a[3], b[3]) - max(a[1], b[1])
    intersection = max(0, dx) * max(0, dy)
    return intersection / (_area(a) + _area(b) - intersection)


def _pairs(refs):
    """Reconstruct ordered greedy pairs independently of the stored indices."""
    used, pairs = set(), []
    for i, j in combinations(range(len(refs)), 2):
        if i in used or j in used:
            continue
        a, b = refs[i], refs[j]
        if (a["ann_id"] != b["ann_id"] and a["text"].casefold() != b["text"].casefold()
                and _iou(a["box"], b["box"]) < .5):
            pairs.append([i, j])
            used.update((i, j))
    return pairs


def _project(box, width, height):
    # Match Frame.layout including half-even rounding and asymmetric padding.
    scale = 518 / max(width, height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    dx, dy = (518-w)//2, (518-h)//2
    x, y, r, b = box
    return dx + x*w/width, dy + y*h/height, dx + r*w/width, dy + b*h/height


def _sites(box):
    # Half-open box: a patch center exactly on the right/bottom edge is outside.
    x, y, r, b = (bisect_left(CENTERS, v) for v in box)
    return (r-x) * (b-y)


def _inventory(rows):
    image_ids, sentences, all_refs, paired_refs = set(), set(), {}, set()
    totals = Counter()
    bins = {k: dict.fromkeys(BINS, 0) for k in (
        "development_expressions", "excluded_expressions", "paired_recipients",
        "paired_unique_references", "paired_rescaled_recipients")}
    groups = []
    for row in rows:
        iid, refs = row["image_id"], row["expressions"]
        _require(row["split"] == "development" and type(iid) is int and iid not in image_ids and refs)
        image_ids.add(iid)
        w, h = row["size"]
        _require(type(w) is int and type(h) is int and min(w, h) > 0)
        for ref in refs:
            sid, rid, aid = ref["sent_id"], ref["ref_id"], ref["ann_id"]
            _require(all(type(k) is int for k in (sid, rid, aid)) and sid not in sentences)
            _require(isinstance(ref["text"], str) and ref["text"].strip())
            sentences.add(sid)
            x, y, r, b = ref["box"]
            _require(all(type(k) in (int, float) and math.isfinite(k) for k in (x, y, r, b)))
            _require(0 <= x < r <= w and 0 <= y < b <= h and _area(ref["box"]) > 0)
            identity = (iid, aid, tuple(ref["box"]))
            _require(all_refs.setdefault(rid, identity) == identity)
            bins["development_expressions"][_bin(_area(ref["box"]))] += 1

        pairs = _pairs(refs)
        _require(row["pairs"] == pairs and all(type(i) is int for p in row["pairs"] for i in p))
        used = {i for pair in pairs for i in pair}
        for i, ref in enumerate(refs):
            if i not in used:
                bins["excluded_expressions"][_bin(_area(ref["box"]))] += 1
        if not pairs:
            totals["excluded_on_unpaired_images"] += len(refs)
            continue
        totals["pairs"] += len(pairs)
        center = (w/4, h/4, 3*w/4, 3*h/4)
        frame = _project((0, 0, w, h), w, h)
        valid = _sites(frame)
        _require(valid > 0)
        measures = []
        for i, j in pairs:
            for target, donor in ((refs[i], refs[j]), (refs[j], refs[i])):
                box, other = target["box"], donor["box"]
                a, b = _project(box, w, h), _project(other, w, h)
                na, nb = _sites(a), _sites(b)
                size = _bin(_area(box))
                bins["paired_recipients"][size] += 1
                bins["paired_rescaled_recipients"][_bin(_area(a))] += 1
                if target["ref_id"] not in paired_refs:
                    paired_refs.add(target["ref_id"])
                    bins["paired_unique_references"][size] += 1
                totals["both_sides_ge_96"] += int(min(box[2]-box[0], box[3]-box[1]) >= 96)
                correct = int(_iou(center, box) >= .5)
                totals["center_correct"] += correct
                measures.append((
                    correct, _area(box)/(w*h), _area(other)/(w*h),
                    _area(a)/518**2, _area(b)/518**2, 1 - _area(frame)/518**2,
                    na/SITES, nb/SITES, 1 - valid/SITES, na/valid, nb/valid,
                    _iou(box, other), int(na == 0),
                ))
        groups.append(np.asarray(measures, dtype=np.float64))

    _require(groups)
    n = 2 * totals["pairs"]
    counts = dict(images=len(image_ids), references=len(all_refs), expressions=len(sentences),
                  paired_images=len(groups), pairs=totals["pairs"], recipients=n,
                  paired_references=len(paired_refs), excluded_references=len(all_refs)-len(paired_refs),
                  excluded_images=len(image_ids)-len(groups), excluded_expressions=len(sentences)-n,
                  excluded_on_unpaired_images=totals["excluded_on_unpaired_images"],
                  excluded_on_paired_images=len(sentences)-n-totals["excluded_on_unpaired_images"],
                  center_correct=totals["center_correct"], both_sides_ge_96=totals["both_sides_ge_96"])
    return counts, bins, groups


def summarize(rows, *, draws=20_000, seed=42):
    """Aggregate fractional outcomes. Each photo gets equal weight in the bootstrap."""
    _require(type(draws) is int and draws > 0 and type(seed) is int and seed >= 0)
    counts, bins, groups = _inventory(rows)
    # Every pair has two directions. Sum them first so exchanging the
    # recipient and donor cannot introduce a floating-point order effect.
    paired = [group.reshape(-1, 2, len(METRICS)).mean(axis=1) for group in groups]
    per_image = np.stack([group.mean(axis=0) for group in paired])
    per_recipient = np.concatenate(paired).mean(axis=0)
    means = per_image.mean(axis=0)
    _require(np.isfinite(per_image).all() and np.all((per_image >= 0) & (per_image <= 1)))
    rng = np.random.Generator(np.random.PCG64(seed))
    # Resample whole images including every direction and every pair on that image.
    samples = np.empty((draws, len(METRICS)))
    for start in range(0, draws, 100):
        batch = samples[start:start+100]
        index = rng.integers(len(groups), size=(len(batch), len(groups)))
        batch[:] = per_image[index].mean(axis=1)
    bounds = np.quantile(samples, [.025, .975], axis=0)
    metrics = {name: dict(image_mean=float(means[i]), ci95=bounds[:, i].tolist(),
                          recipient_mean=float(per_recipient[i])) for i, name in enumerate(METRICS)}
    nonlarge = counts["recipients"] - bins["paired_recipients"]["large"]
    return dict(split="development", counts=counts, area_bins=bins, metrics=metrics,
                bootstrap=dict(unit="paired image", draws=draws, seed=seed, method="PCG64 percentile"),
                nonlarge_recipients=nonlarge, all_large_supported=nonlarge == 0,
                center_matches_report=abs(metrics["center_accuracy"]["image_mean"]-.0451) <= .00005 + 1e-12,
                units="Fractions. Size bins use original box area in pixels squared unless rescaled. "
                      "Small <1024, medium [1024,9216), large >=9216. Canvas is letterboxed to 518 square. "
                      "Grid uses all 1369 patch centers. Valid grid excludes padding. No K72 predictions.")


def audit(root: Path):
    """Accept only the #68 release digest and the exact development split."""
    raw = (root / "audit.json").read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == AUDIT)
    meta = json.loads(raw)["splits"]["development"]
    raw = (root / "development.jsonl").read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == meta["sha256"])
    result = summarize(json.loads(line) for line in raw.splitlines())
    counts = result["counts"]
    _require(all(meta[k] == counts[k] for k in ("images", "references", "expressions", "pairs")))
    _require(meta["unpaired_images"] == counts["excluded_images"])
    _require(tuple(counts[k] for k in ("images", "references", "expressions", "paired_images",
                                       "pairs", "recipients")) == EXPECTED)
    return dict(result, audit_sha256=AUDIT, manifest_sha256=meta["sha256"])


def _plot(result, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter, StrMethodFormatter

    fig = Figure(figsize=(12, 5.5))
    FigureCanvasAgg(fig)
    fig.subplots_adjust(top=.77, bottom=.20, left=.075, right=.955, wspace=.62)
    counts = result["counts"]
    fig.text(.065, .91, "RefCOCO UNC  /  Paired development geometry", fontsize=18, weight="bold")
    fig.text(.065, .84, f'{counts["paired_images"]:,} photos   ·   {counts["pairs"]:,} pairs   ·   '
             f'{counts["recipients"]:,} recipient expressions   ·   {counts["paired_references"]:,} distinct references',
             fontsize=11, color="#465669")
    left, right = fig.subplots(1, 2)
    x = np.arange(3)
    for shift, source, label, color in (
        (-.2, "paired_recipients", "Original pixels", "#185b75"),
        (.2, "paired_rescaled_recipients", "Resized pixels", "#d98231"),
    ):
        y = [result["area_bins"][source][k] for k in BINS]
        bars = left.bar(x + shift, y, width=.38, label=label, color=color)
        left.bar_label(bars, labels=[f"{v:,}" for v in y], padding=3, fontsize=9)
    left.set_xticks(x, ["Small", "Medium", "Large"])
    left.set_ylim(0, counts["recipients"] * 1.26)
    left.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    left.set_ylabel("Recipient expressions")
    left.legend(frameon=False, fontsize=9, loc="upper left")
    names = ["target_native_area", "target_canvas_area", "target_grid_fraction",
             "padding_grid_fraction", "center_accuracy"]
    labels = ["Original box area", "Letterboxed area", "Target grid share",
              "Padding grid share", "Center-box Acc@0.5"]
    rows = [result["metrics"][name] for name in names]
    for i, row in enumerate(rows):
        v, (lo, hi) = row["image_mean"], row["ci95"]
        right.hlines(i, lo, hi, lw=3, color="#185b75")
        right.plot(v, i, "o", color="#185b75" if i < 4 else "#bc522c")
        right.annotate(f"{v:.2%}", (hi, i), xytext=(7, -4), textcoords="offset points", fontsize=10)
    right.set_yticks(range(len(names)), labels)
    right.set_ylim(len(names)-.5, -.5)
    right.set_xlim(0, 1.3 * max(.1, max(row["ci95"][1] for row in rows)))
    right.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    right.set_xlabel("Image mean with nominal 95% interval")
    for ax in (left, right):
        ax.spines[["right", "top"]].set_visible(False)
    fig.text(.065, .073, "Box-area thresholds are 1,024 and 9,216 square pixels. "
             "Grid shares use every patch center in the 37 × 37 grid.", fontsize=10)
    fig.text(.065, .03, "Both pair directions enter each image mean, so target and donor densities coincide. "
             "Selected K72 outcomes require model records.", color="#465669", fontsize=9)
    fig.savefig(path, dpi=150)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="Fresh private output directory")
    p.add_argument("--plot", action="store_true", help="Also render panel.png using matplotlib")
    args = p.parse_args(argv)
    try:
        result = audit(args.data_dir)
    except FileNotFoundError:
        print("Development manifest or audit unavailable")
        return 2
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError):
        print("Rejected development manifest or audit")
        return 1
    old = os.umask(0o077)
    try:
        args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
        if args.plot:
            previous = os.environ.get("MPLCONFIGDIR")
            with tempfile.TemporaryDirectory(dir=args.output) as temp:
                try:
                    os.environ["MPLCONFIGDIR"] = temp
                    _plot(result, args.output / "panel.png")
                finally:
                    if previous is None:
                        os.environ.pop("MPLCONFIGDIR", None)
                    else:
                        os.environ["MPLCONFIGDIR"] = previous
        with (args.output / "summary.json").open("x") as f:
            json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
    finally:
        os.umask(old)
    print(json.dumps({k: result[k] for k in ("counts", "area_bins", "all_large_supported", "center_matches_report")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
