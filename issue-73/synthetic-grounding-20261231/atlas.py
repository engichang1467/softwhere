"""Pack the registered raw native RGB and indexed masks without altering model inputs.
Only the verified synthetic panel is read. No detector or external assets required.
"""

import hashlib
import json

import numpy as np


MASTER = "a78d312677dae12fea124d30a56b3751ed4493c3"
SIDE = 518

PALETTE = (
    ("red", (220, 36, 36)),
    ("blue", (35, 85, 215)),
    ("green", (28, 152, 66)),
    ("yellow", (240, 201, 28)),
    ("orange", (242, 119, 24)),
    ("purple", (143, 52, 188)),
)


def geometry(i):
    if type(i) is not int or not 0 <= i < 32:
        raise ValueError("Invalid scene index")

    def stream(domain):
        payload = json.dumps(
            ["softwhere-110-v1", MASTER, i, domain],
            separators=(",", ":"),
        ).encode("utf-8")
        digest = hashlib.sha256(payload).digest()
        seed = int.from_bytes(digest[:8], byteorder="big")
        return np.random.default_rng(seed)

    # Geometry draws in the registered order.
    rng = stream("geometry")
    shape_bit = int(rng.integers(0, 2))
    axis_bit = int(rng.integers(0, 2))
    r = int(rng.integers(46, 85))

    a = int(rng.integers(24 + r, 244 - r))
    b = int(rng.integers(275 + r, 495 - r))
    c = int(rng.integers(24 + r, 495 - r))
    d = int(rng.integers(24 + r, 495 - r))

    centers = ((a, c), (b, d)) if axis_bit == 0 else ((c, a), (d, b))

    # Independently randomized color placement and request order.
    palette = tuple(sorted(int(k) for k in stream("palette").choice(6, 2, replace=False)))
    placement_bit = int(stream("placement").integers(0, 2))
    request_bit = int(stream("requests").integers(0, 2))

    placed = palette[::-1] if placement_bit else palette
    requested = palette[::-1] if request_bit else palette

    # Resolve target identity by color lookup.
    hidden_targets = tuple(placed.index(k) for k in requested)

    # Doubled integer coordinates represent pixel centers exactly.
    pixel = 2 * np.arange(SIDE, dtype=np.int32) + 1
    masks = np.zeros((2, SIDE, SIDE), dtype=np.bool_)
    rgb = np.full((SIDE, SIDE, 3), 235, dtype=np.uint8)

    for j, (cx, cy) in enumerate(centers):
        dx = pixel[None, :] - 2 * cx
        dy = pixel[:, None] - 2 * cy

        if shape_bit == 0:
            masks[j] = dx * dx + dy * dy <= (2 * r) ** 2
        else:
            masks[j] = (dx >= -2 * r) & (dx < 2 * r) & (dy >= -2 * r) & (dy < 2 * r)

        rgb[masks[j]] = PALETTE[placed[j]][1]

    # Independent consistency checks.
    assert masks[0].any() and masks[1].any()
    assert not np.any(masks[0] & masks[1])
    assert int(masks[0].sum()) == int(masks[1].sum())
    assert not masks[:, :24, :].any()
    assert not masks[:, -24:, :].any()
    assert not masks[:, :, :24].any()
    assert not masks[:, :, -24:].any()
    assert centers[1][axis_bit] - centers[0][axis_bit] >= 2 * r + 32
    assert hidden_targets == tuple(s ^ placement_bit ^ request_bit for s in (0, 1))

    return {
        "rgb": rgb,
        "shape": ("circle", "square")[shape_bit],
        "axis": ("horizontal", "vertical")[axis_bit],
        "radius": r,
        "centers_xy": centers,
        "masks": masks,
        "palette_indices": palette,
        "center_colors": tuple(PALETTE[k][0] for k in placed),
        "center_rgb": tuple(PALETTE[k][1] for k in placed),
        "request_colors": tuple(PALETTE[k][0] for k in requested),
        "hidden_targets": hidden_targets,
    }


from PIL import Image
from pathlib import Path


def make(root):
    frames = json.loads((root / "panel.json").read_bytes())
    rgb = Image.new("RGB", (8 * SIDE, 4 * SIDE))
    masks = Image.new("P", rgb.size)
    masks.putpalette([20, 38, 56, 12, 168, 151, 250, 167, 55] + [0] * 759)
    for i, s in enumerate(frames):
        r = geometry(i)
        data = r["rgb"]
        mask = r["masks"][0].astype("uint8") + 2 * r["masks"][1].astype("uint8")
        assert hashlib.sha256(data.tobytes()).hexdigest() == s["rgb"]
        assert hashlib.sha256(mask.tobytes()).hexdigest() == s["mask"]
        pos = ((i % 8) * SIDE, (i // 8) * SIDE)
        rgb.paste(Image.fromarray(data), pos)
        tile = Image.frombytes("P", (SIDE, SIDE), mask.tobytes())
        tile.putpalette(masks.getpalette())
        masks.paste(tile, pos)
    for k, img in (("inputs", rgb), ("masks", masks)):
        dest = root / (k + ".png")
        img.save(dest, format="PNG", optimize=True)
        with Image.open(dest) as restored:
            assert restored.mode == img.mode
            for i, s in enumerate(frames):
                x, y = (i % 8) * SIDE, (i // 8) * SIDE
                t = restored.crop((x, y, x + SIDE, y + SIDE))
                assert hashlib.sha256(t.tobytes()).hexdigest() == s["mask" if k == "masks" else "rgb"]
    print("All 32 RGB tiles and 32 native mask tiles match frozen hashes.")


if __name__ == "__main__":
    make(Path(__file__).resolve().parent)
