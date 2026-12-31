"""Adversarial metadata fixtures for PR 118. No image or private archive dependency."""

from itertools import combinations

import pytest

from tools.oi_train_frame import LICENSE
from tools.supply_coco import (
    ingest,
    instance,
    pan_screen,
    polygon,
    registered,
    single,
    split,
    valid_area,
)
from tools.supply_openimages import landing, pair_stage, screen
from tools.supply_provenance import (
    capacity,
    check,
    minimum,
    original,
    owner,
    planning,
    read,
)


def test_all_small_matchings():
    edges = [(i, j) for i in range(3) for j in range(3)]
    for n in range(10):
        for e in combinations(edges, n):
            ref = max(
                len(s)
                for m in range(4)
                for s in combinations(e, m)
                if len({a for a, b in s}) == len({b for a, b in s}) == m
            )
            assert capacity(e) == ref
    assert capacity([(0, 0), (0, 1), (1, 0), (1, 0)]) == 2


def test_digests_and_malformed(tmp_path):
    f = tmp_path / "input.json"
    for raw in ['{"a":1,"a":2}', '{"a":NaN}', '{"a":Infinity}']:
        f.write_text(raw)
        with pytest.raises(ValueError):
            read(f)
    with pytest.raises(ValueError):
        check(f, "0" * 64)


def test_fields():
    assert original("https://farm4.staticflickr.com/a/0123_45.jpg") == "123"
    assert not original("https://other.example/a/123_45.jpg")
    assert not owner("https://farm4.staticflickr.com/a/123_45.jpg")
    assert owner("https://www.flickr.com/people/Foo%40X/") == owner("http://flickr.com/photos/foo@x")
    assert landing("https://flickr.com/photos/none/0011/") == "11"
    assert not landing("https://flickr.com.example/photos/none/0011/")


def test_thresholds():
    assert minimum(2, 1) == 2
    with pytest.raises(ValueError):
        minimum(1, 0)
    assert [d["expectation"] for d in planning()] == [
        302300,
        151150,
        (15115 * 5740 + 653) // 654,
        100767,
        75575,
        50384,
    ]
    assert all(d["calibration"] + d["validation"] > d["expectation"] for d in planning())


def test_pair_counts_before_eligibility():
    a = {
        "MaskPath": "a",
        "PredictedIoU": ".8",
        "Clicks": "y",
        "BoxXMin": 0,
        "BoxYMin": 0,
        "BoxXMax": 0.1,
        "BoxYMax": 0.1,
    }
    b = dict(a, MaskPath="b")
    assert pair_stage([a, b]) == 4
    assert pair_stage([a, b, dict(b, Clicks="")]) == 0
    assert pair_stage([a, a]) == 1
    for diff in [{"Clicks": " "}, {"PredictedIoU": "nan"}, {"PredictedIoU": "0.799"}]:
        assert pair_stage([a, dict(b, **diff)]) == 2
    assert pair_stage([a, dict(b, BoxXMax=2)]) == 3


def photo(key, fid, md, user):
    return {
        "ImageID": key,
        "OriginalLandingURL": f"https://www.flickr.com/photos/{user}/{fid}/",
        "OriginalMD5": md,
        "AuthorProfileURL": f"https://www.flickr.com/people/{user}/",
        "Author": "A",
        "Rotation": "0",
        "Subset": "train",
        "License": LICENSE,
    }


def test_transitive_alias_and_unresolved():
    rows = [
        photo("x", 1, "1", "A"),
        photo("a", 2, "1", "A"),
        photo("b", 2, "2", "A"),
        photo("c", 3, "2", "A"),
        photo("d", 4, "3", "B"),
        photo("e", 5, "4", "B"),
        photo("f", 6, "5", "C"),
    ]
    keys = {"all": set("cdef")}
    rows[-1]["Author"] = ""
    out = screen(lambda: iter(rows), keys, [], {"1"}, {("9", "8", "b")})["all"]
    assert out["blocked"] == 1 and out["invalid"] == 1
    assert out["components"] == 2 and out["maximum"] == 1 and out["after_supplement"] == 0
    rows.append(dict(rows[-1]))
    with pytest.raises(ValueError):
        screen(lambda: iter(rows), keys, [], set(), set())


def test_conflicting_and_retired_attribution():
    rows = [photo("a", 1, "a", "x"), photo("b", 1, "a", "y"), photo("c", 2, "b", "z")]
    old = [{"id": "3", "key": "d", "md": "c", "author": "https://flickr.com/photos/Z"}]
    v = screen(lambda: iter(rows), {"case": {"a", "c"}}, old, set(), [])["case"]
    assert v["conflict"] == v["retired_author"] == 1
    assert v["maximum"] == 0


def parent():
    return {
        "id": 7,
        "coco_url": "http://images.cocodataset.org/train2017/000007.jpg",
        "flickr_url": "https://farm1.staticflickr.com/x/13_45.jpg",
        "width": 100,
        "height": 100,
        "license": 4,
    }


def test_parent_must_match():
    reg = {}
    p = parent()
    ingest([p], reg, "train2017")
    assert registered(p, reg)
    for d in [{"license": 3}, {"width": 110}, {"flickr_url": p["flickr_url"].replace("13_", "15_")}]:
        assert not registered(dict(p, **d), reg)
    held = dict(p, coco_url=p["coco_url"].replace("train", "val"))
    assert split(held) == "unknown" and not registered(held, reg)
    with pytest.raises(ValueError):
        ingest([held], {}, "train2017")


def object_record():
    return {
        "image_id": 7,
        "id": 8,
        "category_id": 1,
        "segmentation": [[0, 0, 10, 0, 10, 10, 0, 10]],
        "area": 100,
        "bbox": [0, 0, 10, 10],
    }


def test_labels_and_exhaustivity():
    p = parent()
    r = object_record()
    reg = {}
    ingest([p], reg, "train2017")
    d = {"images": [p], "categories": [{"id": 1, "name": "dog"}], "annotations": [r, dict(r, id=9)]}

    def counts():
        return instance(d, "lvis", reg, {"13"})[0]

    assert counts()["frozen"] == 1 and counts()["all_summary"]["unlisted"] == 0
    p["not_exhaustive_category_ids"] = [1]
    assert counts()["geometry"] == 1 and counts()["technical"] == 0
    p["not_exhaustive_category_ids"] = []
    d["annotations"].append(dict(r, id=10, area=1))
    assert counts()["two"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        {"iscrowd": 1},
        {"bbox": [98, 0, 11, 10]},
        {"segmentation": []},
        {"segmentation": [[1, 1, 2, 2, 3, 3]]},
        {"segmentation": [[0, 1, 2, 3, 4, 5, 6]]},
        {"segmentation": {"counts": [0, 1, 2]}},
        {"area": 99},
        {"area": float("inf")},
    ],
)
def test_invalid_geometry(bad):
    assert not polygon(dict(object_record(), **bad), 100, 100)


def test_color():
    assert not single({"unknown_color": 1, "dom_color_ids": [0]}, {0: "black"})
    assert not single({"unknown_color": 0, "dom_color_ids": [0, 1]}, {0: "black"})
    assert not single({"unknown_color": 0, "dom_color_ids": [29]}, {0: "black"})
    assert single({"unknown_color": 0, "dom_color_ids": [0]}, {0: "black"}) == "black"


def test_panoptic_missing_fields():
    assert not valid_area(None, 5, 5)
    reg = {}
    ingest([parent()], reg, "train2017")

    def run(area, crowd, foreign=False):
        z = [(1, 1, area, crowd, 1), (2, 1, area, crowd, 1), (3, 1, area, 0, 0)]
        return pan_screen([(7, 100, 100, 4, z)], {1: "dog"}, reg, set(), foreign)[0]

    assert run(None, 0)["proxy"] == 1 and run(None, 0)["area"] == 0
    assert run(110, None, True)["area"] == 1 and run(110, None, True)["technical"] == 0
    assert run(110, 1)["proxy"] == 0 and run(110, 0)["technical"] == 1


def test_derivative_rights_conflict():
    reg = {}
    ingest([parent()], reg, "train2017")
    diag, _ = pan_screen(
        [(7, 100, 100, 1, [(1, 1, 121, 0, 1), (2, 1, 121, 0, 1)])], {1: "dog"}, reg, set()
    )
    assert diag["license_conflict"] == 1 and diag["proxy"] == 0


def test_foreign_id_quarantine():
    from tools.supply_coco import incomplete, large_rows

    doc = {
        "images": [{"file_name": "1.jpg", "width": 120, "height": 120}],
        "annotations": [{"image_id": 1, "segments_info": []}],
    }
    assert incomplete(doc)["unmatched"] == 1 and not list(large_rows(doc))
    doc["annotations"] *= 2
    with pytest.raises(ValueError):
        incomplete(doc)


def test_attribute_difference_is_conditional():
    one = dict(object_record(), unknown_color=0, dom_color_ids=[1])
    reg = {}
    im = parent()
    ingest([im], reg, "train2017")
    d = {
        "images": [im],
        "annotations": [one, dict(one, id=9, dom_color_ids=[2])],
        "categories": [{"id": 1, "name": "dog", "supercategory": "OBJECT"}],
        "attributes": [
            {"id": i, "name": {1: "light_blue", 2: "blue", 3: "green"}.get(i, str(i))}
            for i in range(29)
        ],
    }

    def counts():
        return instance(d, "paco", reg, set())[0]

    assert counts()["both_known"] == 1 and counts()["different"] == 0
    d["annotations"][1]["dom_color_ids"] = [3]
    assert counts()["different"] == 1
    d["annotations"][1]["unknown_color"] = 1
    assert counts()["pair_color_counts"] == [0, 1, 0] and not counts()["both_known"]


def test_inclusive_area_at_exact_boundary():
    assert valid_area(1792, 448, 400)
    assert valid_area(1792.0, 448, 400)
    assert not valid_area(1791.99999, 448, 400)
    assert valid_area(1792, 400, 448)


def test_same_size_exclusion_swap_fails(monkeypatch, tmp_path):
    from tools import oi_source_history, supply_provenance
    from tools.supply_openimages import verify_exclusions

    prior = {str(i) for i in range(100, 203414)}
    monkeypatch.setattr(oi_source_history, "prior", lambda _: prior)
    monkeypatch.setattr(supply_provenance, "check", lambda *args: None)
    monkeypatch.setattr(supply_provenance, "archive", lambda *_: {"images": [parent()]})
    verify_exclusions(prior | {"13"}, tmp_path, tmp_path)
    with pytest.raises(ValueError, match="history changed"):
        verify_exclusions(prior | {"14"}, tmp_path, tmp_path)
