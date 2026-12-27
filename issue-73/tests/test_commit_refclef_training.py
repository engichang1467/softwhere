import json

import pytest
from tools.commit_refclef_training import commitment


def sample(n):
    return {"image_id": n, "image_path": f"x/{n:05d}.jpg", "bbox": [0, 1, 2, 3], "sentences": ["A", " Café "]}


def test_no_text_or_ids_and_order_invariance():
    r = commitment([sample(4), sample(3)])
    s = commitment([dict(sample(3), sentences=["CAFE\u0301", "a"]), sample(4)])
    assert r == s
    assert all(k not in json.dumps(r) for k in ["Café", "café", "00004.jpg", "image_id"])
    triple = commitment([sample(4), sample(3), sample(4)])
    assert r["images"] == triple["images"] and r["boxes"] != triple["boxes"]
    changed = commitment([dict(sample(4), sentences=["A"]), sample(3)])
    assert changed["boxes"] == r["boxes"] and changed["expressions"] != r["expressions"]


@pytest.mark.parametrize("rows", [[], [dict(sample(5), split="unapproved")],
                                  [dict(sample(1), image_id=2)], [dict(sample(1), sentences=[" "])],
                                  [dict(sample(1), bbox=[0, 0, 0, 3])]])
def test_bad_receipt(rows):
    with pytest.raises(ValueError):
        commitment(rows)
