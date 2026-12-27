import pytest

from tools.audit_refclef_training import screen, separate


def r(box, word, image=1, **kwargs):
    return dict(width=500, height=500, bbox=box, image_id=image,
                image_path=str(image), sentences=[word], **kwargs)


def check(*records):
    return screen(records, box_from_mask=lambda x: x.get("fixed", x["bbox"]))["counts"]


def test_touching_edges_and_intersection():
    assert separate((0, 0, 3, 2), (3, 0, 4, 3))
    assert not separate((0, 0, 4, 2), (3, 0, 4, 3))


def test_group_by_photo_and_keep_diagnostic_mismatches():
    a = r((0, 0, 3, 3), "a")
    b = r((3, 0, 3, 3), "b", fixed=(2, 0, 4, 3))
    c = r((7, 0, 3, 3), "c", image=2)
    got = check(a, b, c)
    assert got["photo_count"] == 2 and got["annotation_pair_photos"] == 1
    assert got["box_mismatches"] == 1
    assert got.get("mask_pair_photos", 0) == got.get("matching_pair_photos", 0) == 0


def test_unique_expression_is_required_for_both_targets():
    a = r((0, 0, 10, 10), "red")
    a["sentences"].append("bright")
    b = r((25, 0, 10, 10), " RED ")
    stats = check(a, b)
    assert stats["matching_pair_photos"] == stats["photos_with_repeated_text_across_targets"] == 1
    assert "distinct_normalized_text_pair_photos" not in stats
    b["sentences"].append("second")
    assert check(a, b)["distinct_normalized_text_pair_photos"] == 1


@pytest.mark.parametrize("bad", [(0, 0, 0, 3), (0, 0, 4.3, 4), (0, 0, 501, 5), (-1, 1, 1, 1)])
def test_reject_bad_box(bad):
    with pytest.raises(ValueError):
        check(r(bad, "x"))


def test_reject_nontraining_and_inconsistent_identity():
    a = r((0, 0, 10, 10), "a")
    with pytest.raises(ValueError, match="Non-training"):
        check(dict(a, split="forbidden"))
    with pytest.raises(ValueError, match="Ambiguous"):
        check(a, dict(a, image_path="other"))
