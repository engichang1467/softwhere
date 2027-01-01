"""Supply thresholds use two separate directional tests on a retired pilot."""
from math import comb

import pytest

from tools.flickr_supply import Photo, counts, cutoff, language_filter, pinned


@pytest.mark.parametrize(("total", "yes", "no"), [(8186, 54, 33), (8094, 55, 33), (4811, 88, 63), (4807, 88, 63)])
def test_cutoffs_by_integer_enumeration(total, yes, no):
    result = cutoff(total)
    assert (result["minimum_successes"], result["maximum_for_stop"]) == (yes, no)
    # At x positives in the sample, the population under each boundary
    # includes these x cases as well as 1727 or 1728 in the remainder.
    for x in (yes - 1, yes, no, no + 1):
        for demand, tail, expected in [(1727, range(x, 201), x >= yes),
                                       (1728, range(x + 1), x <= no)]:
            k = x + demand
            ways = sum(comb(k, t) * comb(total-k, 200-t) for t in tail)
            assert (20 * ways <= comb(total, 200)) == expected


def test_short_supply_and_bad_input():
    assert not cutoff(1927)["structurally_possible"]
    assert cutoff(1928)["minimum_successes"] is None
    assert cutoff(1929)["minimum_successes"] is None
    assert cutoff(1929)["maximum_for_stop"] == 198
    for n in (0, True, 200, 200.5):
        with pytest.raises(ValueError):
            cutoff(n)


def test_odd_layouts_are_not_interchangeable():
    photos = [Photo(str(i), 640, 480) for i in range(3)] + [Photo("4", 480, 640)]
    assert counts(photos) == dict(photos=4, odd=2, blocks=1, classes=2)


def test_lexical_sensitivity():
    def obj(i, left):
        return (f"<object><name>{i}</name><bndbox><xmin>{left}</xmin><ymin>1</ymin>"
                f"<xmax>{left+8}</xmax><ymax>10</ymax></bndbox></object>")

    def ok(text, extra=""):
        xml = f"<annotation>{obj(1,1)}{obj(2,10)}{extra}</annotation>"
        return language_filter(xml, text, (18, 10))[0]

    caption = "[/EN#1/thing the red hat] [/EN#2/thing blue hat]"
    assert ok(caption)
    assert not ok(caption.replace("the red", "the"))
    assert not ok(caption.replace("the red", "blue"))
    assert not ok(caption, obj(2, 10))
    assert not ok(caption, obj(3, 1))
    assert not ok(caption, "<object><name>1</name><scene>1</scene></object>")


def test_reject_metadata_drift(tmp_path):
    path = tmp_path/"train.txt"
    path.write_text("changed")
    with pytest.raises(ValueError, match="changed metadata"):
        pinned(path)


def test_support_boundary_excludes_touching_edges_and_padding():
    from tools.flickr_supply import Frame, sites
    square = Frame(518,518)
    assert sites((0,0,14,14),square)==1
    assert sites((13,13,15,15),square)==4
    assert sites((0,0,126,112),square)==72
    assert sites((0,0,1,1),Frame(518,401))==0


def test_provenance_and_missingness():
    from tools.flickr_supply import identities, supply_status
    ids, info = identities([None,"",0,-1,"junk","123","00123", 24])
    assert ids == {"123","24"}
    assert info == dict(rows=8, missing=2, unresolved=3, valid=3, unique=2, duplicate_rows=1)
    ids, info = identities(["https://example.org/a","https://x.staticflickr.com/a/40_q.jpg"], url=True)
    assert ids=={"40"} and info["unresolved"]==1
    design = cutoff(8094)
    assert supply_status(design,54,100)=="inconclusive"
    assert supply_status(design,55,20)=="sufficient_operational_supply"
    assert supply_status(design,33,1)=="inconclusive"
    assert supply_status(design,33,0)=="insufficient_even_if_resolved"
    with pytest.raises(ValueError):
        supply_status(design,1,200)
