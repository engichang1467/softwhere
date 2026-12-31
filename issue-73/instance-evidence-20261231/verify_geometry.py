"""Extra outcome-free boundary checks. Run with the tested PR 117 tree on PYTHONPATH."""

import numpy as np
from tools.instance_support import field_result, exclusive, witness, SIDE, TIE


def slow_region(a, b):
    def overlap(x, y, r):
        return max(0, min(x + 1, r[2]) - max(x, r[0])) * max(0, min(y + 1, r[3]) - max(y, r[1]))

    cross = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    return np.array(
        [[overlap(x, y, a) - overlap(x, y, cross) for x in range(SIDE)] for y in range(SIDE)]
    )


def run():
    a, b = (20.2, 3.25, 139.125, 282.875), (110.4, 52.9, 324.25, 245.75)
    w, areas, ok = exclusive(a, b)
    assert ok and all(areas > 256)
    for grid, r, s in zip(w, [a, b], [b, a], strict=True):
        np.testing.assert_allclose(grid, slow_region(r, s), atol=1e-10, rtol=0)
    zones, fields, _ = witness()
    flat = np.zeros_like(fields)
    flat[0, 25, 88] = 5
    flat[1, 25, 264] = 5
    t = field_result(flat, zones)
    assert t["spacing"] and abs(t["margin"]) <= TIE and not t["accept"]
    np.testing.assert_allclose(t["areas"], [21504.0, 21504.0], atol=1e-9, rtol=0)
    # Coordinate axis versus independent mirrored and transposed trials.
    assert field_result(fields, zones)["accept"]
    assert not field_result(fields, zones[::-1])["accept"]
    assert field_result(fields[::-1], zones[::-1])["accept"]
    assert exclusive([0, 0, 16, 16], [100, 100, 116, 116])[2]
    assert not exclusive([0, 0, 16, 15.999], [100, 100, 116, 116])[2]
    assert exclusive([0, 0, 100, 100], [10, 0, 110, 100])[2]
    assert not exclusive([0, 0, 100, 100], [9.999, 0, 110, 100])[2]
    print(
        "Spacing-valid zero contrast abstained. Both fractional supports checked cell by cell. Order and area guards passed."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    run()
