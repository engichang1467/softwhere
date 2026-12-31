"""Assemble the prespecified private Open Images training cohort. No model scores."""

import csv
import hashlib
import io
import os
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from tools.oi_train_frame import LICENSE, rank
from tools.synthetic_panel import SIZE, read
from tools.vg_blind_locate import digest
from tools.vg_exposure_audit import fingerprint, similar
from tools.vg_retired_draw import canonical, require, write

COLORS = (
    "red",
    "orange",
    "yellow",
    "green",
    "blue",
    "purple",
    "pink",
    "brown",
    "black",
    "white",
    "gray",
)
BOUND = (15.0, 42.0, 70.0, 165.0, 255.0, 290.0, 345.0)
COLUMNS = ["color", "axis", "size", "noun", "blind"]


def color_map(rgb):
    """HSV on decoded 8-bit sRGB after square resizing. Upper hue bin wins at an edge."""
    x = rgb.astype(np.float64) / 255
    r, g, b = x.transpose(2, 0, 1)
    v = x.max(-1)
    d = v - x.min(-1)
    z = np.where(d > 0, d, 1)
    h = np.where(v == r, (g - b) / z, np.where(v == g, 2 + (b - r) / z, 4 + (r - g) / z)) * 60 % 360
    hue = np.digitize(h, BOUND) % 7
    hue[(hue == 1) & (v < 0.65)] = 7
    gray = d < 0.22 * v
    hue[gray] = np.where(v[gray] > 0.80, 9, 10)
    hue[v < 0.20] = 8
    return hue


def mode(x, fraction):
    if not x.size:
        return None
    n = np.bincount(x.ravel(), minlength=len(COLORS))
    return (
        COLORS[int(n.argmax())] if n.max() >= x.size * fraction and (n == n.max()).sum() == 1 else None
    )


def axis_and_order(row):
    box = row["rects"]
    delta = [(box[0][i] + box[0][i + 2] - box[1][i] - box[1][i + 2]) / 2 for i in (0, 1)]
    axis = int(abs(delta[1]) > abs(delta[0]))
    return axis, int(delta[axis] > 0)


def language(row):
    axis, side = axis_and_order(row)
    locs = [["on the left", "on the right"], ["at the top", "at the bottom"]][axis]
    noun = "the " + row["noun"]
    full = ["the " + c + " " + row["noun"] for c in row["colors"]]
    position = [noun + " " + locs[i ^ side] for i in (0, 1)]
    names = {"color": full, "axis": position, "noun": [noun], "blind": ["an object"]}
    a, b = row["areas"]
    if max(a, b) >= 1.5 * min(a, b):
        names["size"] = [
            "the " + ("larger" if s == max(a, b) else "smaller") + " " + row["noun"] for s in (a, b)
        ]
    return {k: [v[j] for j in row["order"]] if len(v) == 2 else v for k, v in names.items()}


def trial_task(name, i, group, slot):
    return rank("ticket", name, i, group, slot)


def tasks(rows, name):
    jobs = []
    for i, row in enumerate(rows):
        for group, sequence in language(row).items():
            if name == "clip" and group != "color":
                continue
            for j, q in enumerate(sequence):
                jobs.append({"id": trial_task(name, i, group, j), "rgb": row["rgb"], "text": q})
            if i < 16 and (group in ("noun", "blind") or (name == "clip" and group == "color")):
                jobs.append(
                    {
                        "id": trial_task(name, i, "repeat-" + group, 0),
                        "rgb": row["rgb"],
                        "text": sequence[0],
                    }
                )
    require(len(jobs) == len({j["id"] for j in jobs}), "task repetition")
    return sorted(jobs, key=lambda j: rank("queue", name, j["id"]))


def fetch(key):
    # No original per-image URL from a data file is used to issue requests.
    if len(key) != 16 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("unsafe source")
    for sec in (0, 1, 3):
        time.sleep(sec)
        try:
            url = "https://open-images-dataset.s3.amazonaws.com/train/" + key + ".jpg"
            with urllib.request.urlopen(url, timeout=16) as f:
                if f.status == 200 and f.url == url:
                    return f.read((12 << 20) + 1)
        except OSError:
            pass
    return None


def inspect(row, archives, retired):
    key = row["key"]
    require(
        row["credit"][1] == LICENSE
        and len(set(row["paths"])) == 2
        and all(p.startswith(key + "_") and p.endswith(".png") and "/" not in p for p in row["paths"]),
        "rights or mask binding",
    )
    raw = fetch(key)
    if not raw or len(raw) > 12 << 20:
        return "unavailable"
    sha = hashlib.sha256(raw).hexdigest()
    if sha in retired[0]:
        return "known"
    try:
        with Image.open(io.BytesIO(raw), formats=["JPEG"]) as im:
            w, h = im.size
            if min(w, h) < 128 or w * h > 20000000 or im.getexif().get(274, 1) != 1:
                return "geometry"
            native = im.convert("RGB")
            if hashlib.sha256(canonical(["RGB", w, h]) + native.tobytes()).hexdigest() in retired[1]:
                return "known"
            rgb = np.asarray(native.resize((SIZE, SIZE), Image.Resampling.BILINEAR))
        masks = []
        shapes = []
        for part in row["paths"]:
            path = archives[key[0]]
            with Image.open(io.BytesIO(path.read(part)), formats=["PNG"]) as pic:
                shapes.append(pic.size)
                if abs(pic.width * h / (pic.height * w) - 1) > 0.02:
                    return "geometry"
                orig = np.asarray(pic.convert("L"))
                if np.unique(orig).size != 2 or orig.min() != 0:
                    return "invalid_mask"
                mask = np.asarray(pic.convert("L").resize((SIZE, SIZE), Image.Resampling.NEAREST)) > 0
                if mask.mean() < 0.01:
                    return "mask_size"
                masks.append(mask)
    except (OSError, ValueError, KeyError):
        return "invalid"
    if shapes[0] != shapes[1] or (masks[0] & masks[1]).any():
        return "overlap"
    ys, xs = np.ogrid[:SIZE, :SIZE]
    xs = (xs + 0.5) / SIZE
    ys = (ys + 0.5) / SIZE
    labels = color_map(rgb)
    colors = []
    for (x, y, r, b), mask in zip(row["rects"], masks, strict=True):
        area = (xs >= x - 0.02) & (xs < r + 0.02) & (ys >= y - 0.02) & (ys < b + 0.02)
        if (mask & area).sum() < 0.9 * mask.sum():
            return "alignment"
        mid = (
            (xs >= (3 * x + r) / 4)
            & (xs < (x + 3 * r) / 4)
            & (ys >= (3 * y + b) / 4)
            & (ys < (y + 3 * b) / 4)
        )
        majority = mode(labels[mid], 0.35)
        if not majority or mode(labels[mask], 0.30) != majority:
            return "unstable_color"
        colors.append(majority)
    if colors[0] == colors[1]:
        return "same_color"
    fp = fingerprint(raw, (w, h), sha)
    return rgb, masks, colors, fp


def others(root, chosen):
    targets = {r["key"]: r["noun"] for r in chosen}
    with (root / "names.csv").open() as fp:
        names = dict(csv.reader(fp))
    extra = set()
    with (root / "train-labels.csv").open() as fp:
        for r in csv.DictReader(fp):
            k = r["ImageID"]
            if k in targets and names[r["LabelName"]].lower() != targets[k]:
                extra.add(k)
    for row in chosen:
        row["clutter"] = row["key"] in extra


def qualify(root, ram, history):
    require(
        not (root / "sealed.json").exists() and ram.resolve().parent == Path("/dev/shm"), "wrong stage"
    )
    ram.mkdir(mode=0o700, exist_ok=True)
    require(not ram.is_symlink() and ram.stat().st_mode & 0o077 == 0, "unsafe staging")
    for sub in ("pixels", "masks"):
        (ram / sub).mkdir(mode=0o700, exist_ok=True)
    allrows = read(root / "frame.json")["rows"]
    require(len(allrows) == 3314 and len({r["author"] for r in allrows}) == 3314, "frame drift")
    pins = read(root / "archives.json")
    require(set(pins) == set("0123456789abcdef"), "missing masks")
    for name, pin in read(root / "public-source-pins.json").items():
        require(digest(root / name) == pin, "public source hash changed")
    archives = {}
    for k, pin in pins.items():
        file = root / ("masks-" + k + ".zip")
        require(digest(file) == pin, "corrupt archive")
        archives[k] = ZipFile(file)
    reference = read(history / "components.json")
    previous = (set(reference["encoded"]), set(reference["pixels"]))
    require(len(previous[0]) == len(previous[1]) == 796, "retired inventory drift")
    picks = []
    identities = []
    rejected = Counter()
    attempted = 0
    with ThreadPoolExecutor(12) as pool:
        for pos in range(0, len(allrows), 64):
            batch = allrows[pos : pos + 64]
            values = list(pool.map(lambda r: inspect(r, archives, previous), batch))
            for row, value in zip(batch, values, strict=True):
                attempted += 1
                if isinstance(value, str):
                    rejected[value] += 1
                    continue
                rgb, masks, colors, fp = value
                if any(similar(fp, p) for p in identities):
                    rejected["duplicate"] += 1
                    continue
                identities.append(fp)
                raster = hashlib.sha256(rgb.tobytes()).hexdigest()
                union = masks[0].astype(np.uint8) + 2 * masks[1].astype(np.uint8)
                ref = hashlib.sha256(union.tobytes()).hexdigest()
                require(all(raster != r["rgb"] for r in picks), "duplicate raster")
                Image.fromarray(rgb).save(ram / "pixels" / (raster + ".png"))
                Image.fromarray(union).save(ram / "masks" / (raster + ".png"))
                first = int(rank("order", row["key"]), 16) % 2
                picks.append(
                    {
                        **row,
                        "order": [first, 1 - first],
                        "rgb": raster,
                        "mask": ref,
                        "sha": fp["jpeg"],
                        "areas": [int(m.sum()) for m in masks],
                        "colors": colors,
                    }
                )
                if len(picks) == 450:
                    break
            print(
                "Candidates", attempted, "eligible", len(picks), "rejected", dict(rejected), flush=True
            )
            if len(picks) == 450:
                break
    require(len(picks) == 450, "insufficient panel")
    others(root, picks)
    write(
        root / "screen.json",
        {"attempted": attempted, "rejected": dict(rejected), "prefetch": pos + len(batch) - attempted},
    )
    write(
        root / "retire.json",
        {
            "exclude": ["training", "transfer", "confirmation", "80", "76"],
            "source": [rank("source", r["id"]) for r in picks],
            "normalized": [r["rgb"] for r in picks],
        },
    )
    write(root / "sealed.json", picks)
    print("Panel ready for independent checks", len(picks))


if __name__ == "__main__":
    os.umask(0o077)
    qualify(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
