"""Reproducible two-instance color binding fixtures and blinded task manifests."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from tools.vg_blind_locate import REVISIONS, require
from tools.vg_retired_draw import canonical, write

VERSION = "softwhere-110-v1"
MASTER = "a78d312677dae12fea124d30a56b3751ed4493c3"
SIZE = 518
COUNT = 32
PALETTE = {
    "red": (220, 36, 36),
    "blue": (35, 85, 215),
    "green": (28, 152, 66),
    "yellow": (240, 201, 28),
    "orange": (242, 119, 24),
    "purple": (143, 52, 188),
}
CONDITIONS = ("full", "noun", "blind")
WORKERS = {"dino": 12, "owl": 8}


def hash_value(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def stream(index, domain):
    payload = canonical([VERSION, MASTER, index, domain])
    seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    return np.random.default_rng(seed)


def design(index):
    rng = stream(index, "geometry")
    noun = ("circle", "square")[int(rng.integers(2))]
    vertical = bool(rng.integers(2))
    r = int(rng.integers(46, 85))
    along = [int(rng.integers(24 + r, 244 - r)), int(rng.integers(275 + r, 495 - r))]
    across = rng.integers(24 + r, 495 - r, size=2).tolist()
    centers = [[y, x] if vertical else [x, y] for x, y in zip(along, across, strict=True)]
    names = [list(PALETTE)[i] for i in sorted(stream(index, "palette").choice(6, 2, replace=False))]
    place = int(stream(index, "placement").integers(2))
    ask = int(stream(index, "requests").integers(2))
    return {
        "index": index,
        "shape": noun,
        "axis": "vertical" if vertical else "horizontal",
        "centers": centers,
        "radius": r,
        "colors": [names[place], names[1 - place]],
        "targets": [ask ^ place, 1 - (ask ^ place)],
    }


def render(scene):
    """Return unmarked RGB and native labels 0 (background), 1 and 2."""
    r = scene["radius"]
    y, x = np.ogrid[:SIZE, :SIZE]
    pixels = np.full((SIZE, SIZE, 3), 235, dtype=np.uint8)
    masks = np.zeros((SIZE, SIZE), dtype=np.uint8)
    for i, (cx, cy) in enumerate(scene["centers"]):
        dx, dy = x + 0.5 - cx, y + 0.5 - cy
        if scene["shape"] == "circle":
            region = dx**2 + dy**2 <= r**2
        else:
            require(scene["shape"] == "square", "unknown shape")
            region = (dx >= -r) & (dx < r) & (dy >= -r) & (dy < r)
        require(bool(region.any()) and not masks[region].any(), "invalid masks")
        masks[region] = i + 1
        pixels[region] = PALETTE[scene["colors"][i]]
    return pixels, masks


def manifest():
    require(np.__version__ == "2.5.5", "use registered NumPy 2.5.5")
    scenes = []
    for index in range(COUNT):
        s = design(index)
        a, b = s["centers"]
        r = s["radius"]
        require(
            max(abs(a[j] - b[j]) for j in (0, 1)) >= 2 * r + 32
            and all(24 + r <= k <= 494 - r for k in a + b),
            "invalid spacing",
        )
        pixels, masks = render(s)
        s["rgb"] = hashlib.sha256(pixels.tobytes()).hexdigest()
        s["mask"] = hashlib.sha256(masks.tobytes()).hexdigest()
        scenes.append(s)
    require(len({s["rgb"] for s in scenes}) == COUNT, "repeated scenes")
    return scenes


def prompt(scene, condition, slot):
    noun = scene["shape"]
    if condition == "blind":
        return "an object"
    if condition == "noun":
        return "the " + noun
    require(condition == "full", "unknown condition")
    color = scene["colors"][scene["targets"][slot]]
    return f"the {color} {noun}"


def ticket(name, index, condition, slot):
    return hash_value([VERSION, "opaque", name, index, condition, slot])


def queue(scenes, name):
    jobs = [
        {"id": ticket(name, s["index"], c, j), "rgb": s["rgb"], "text": prompt(s, c, j)}
        for s in scenes
        for c in CONDITIONS
        for j in range(2)
    ]
    require(len(jobs) == len({t["id"] for t in jobs}) == 192, "queue coverage")
    return sorted(jobs, key=lambda x: hash_value([VERSION, "order", name, x["id"]]))


def raster(path):
    with Image.open(path, formats=["PNG"]) as im:
        require(im.mode == "RGB" and im.size == (SIZE, SIZE) and not im.info, "marked input")
        return np.array(im)


def prepare(root):
    require(not (root / "lock.json").exists(), "closed study")
    root.mkdir(exist_ok=True, parents=True)
    inputs = root / "pixels"
    inputs.mkdir(exist_ok=True)
    scenes = manifest()
    for s in scenes:
        rgb, _ = render(s)
        path = inputs / (s["rgb"] + ".png")
        if not path.exists():
            with path.open("xb") as f:
                Image.fromarray(rgb).save(f, format="PNG")
        require(not path.is_symlink() and np.array_equal(raster(path), rgb), "changed input")
    require(len(list(inputs.iterdir())) == COUNT, "unexpected inputs")
    write(root / "scenes.json", scenes)
    seal = {"manifest": hash_value(scenes)}
    for name in REVISIONS:
        (root / name / "records").mkdir(exist_ok=True, parents=True)
        jobs = queue(scenes, name)
        write(root / name / "queue.json", jobs)
        seal[name] = hash_value(jobs)
    write(root / "frozen.json", seal)
    return seal


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(prepare(parser.parse_args().root))
