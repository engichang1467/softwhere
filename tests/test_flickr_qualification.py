"""Synthetic fixtures only. No enrollment or sampling."""

from itertools import permutations

import pytest

from tools.flickr_qualification import (
    Photo,
    blocks,
    bundle,
    phrases,
    scenario,
    stamp,
    unique_components,
)


def fixture(n, layout=(518, 518, 0, 0)):
    return Photo(str(n + 1), layout, stamp("test-captions", str(n)), ("x", "y"), True, True)


def test_bundle_order_alias_ids_and_case():
    a, n, _ = bundle("[/EN#7/people A girl] waves.\nA small hat\n")
    b, m, _ = bundle("A small hat\n[/EN#3/people A GIRL]   waves.")
    assert a == b and n == m == 2


def test_component_exclusion_propagates_through_non_candidates():
    ids = {"a": "1", "b": "1", "c": "2", "d": "3", "e": "3", "f": "4"}
    keep, n = unique_components(ids, {"c"}, [("b", "c")])
    assert n == 2 and len(keep) == 2 and "f" in keep
    assert not keep.intersection(("a", "b", "c"))
    assert len(keep.intersection(("d", "e"))) == 1
    with pytest.raises(ValueError):
        unique_components(ids, set(), [("a", "out")])


def test_reciprocity_layout_and_order():
    a, b, c = [fixture(i) for i in range(3)]
    d = fixture(4, (518, 400, 0, 59))
    for order in permutations([a, b, c, d]):
        edges, odd = blocks(order)
        assert edges == blocks([a, b, c, d])[0] and len(edges) == 1 and odd == 2
        assert d not in edges[0]
    with pytest.raises(ValueError):
        blocks([a, a])
    with pytest.raises(ValueError):
        blocks([a, Photo("501", b.layout, a.bundle, b.pair, True, True)])


def test_role_exclusions_precede_rematching_and_thresholds():
    rows = [fixture(i) for i in range(1000)]
    baseline = scenario(rows, 0)
    ten = scenario(rows, 10)
    twenty = scenario(rows, 20)
    assert [r["candidate_blocks"] for r in (baseline, ten, twenty)] == [500, 450, 400]
    assert twenty["planning"]["total"] == 400
    assert all(
        r["reserved"] + r["candidate_blocks"] * 2 + r["odd"] == 1000 for r in (baseline, ten, twenty)
    )
    assert len({r["digest"] for r in (baseline, ten, twenty)}) == 3
    with pytest.raises(ValueError):
        scenario(rows, 30)


def test_ambiguous_alias_multiowner_and_scene():
    def item(key, x):
        return (
            f"<object><name>{key}</name><bndbox><xmin>{x}</xmin><ymin>2</ymin>"
            f"<xmax>{x + 120}</xmax><ymax>222</ymax></bndbox></object>"
        )

    def select(caption, more=""):
        xml = f"<annotation>{item(1, 1)}{item(2, 122)}{more}</annotation>"
        return phrases(xml.encode(), caption, (518, 518), "abc")

    caption = "[/EN#1/p young person] [/EN#2/p old person]"
    (a, b), lex, support = select(caption)
    assert a[0] != b[0] and lex and support
    assert select(caption.replace("young ", ""))[1] is False
    with pytest.raises(ValueError):
        select(caption.replace("young", "old"))
    for extra in (item(3, 1), item(1, 1), "<object><name>2</name><scene>1</scene></object>"):
        with pytest.raises(ValueError):
            select(caption, extra)


def test_canonical_splits_and_transitive_forbidden():
    from tools.flickr_qualification import split_edges

    with pytest.raises(ValueError, match="cross-role"):
        split_edges({"train": {"7"}, "test": {"007"}})
    edges = split_edges({"train": {"007", "7", "8", "008", "9"}})
    keep, _ = unique_components({"007": "a", "7": "b", "8": "b", "008": "c", "9": "z"}, {"008"}, edges)
    assert keep == {"9"}
    with pytest.raises(ValueError, match="reused"):
        blocks([fixture(6), Photo("007", (518, 518, 0, 0), "zzz", ("a", "b"), True, True)])


def test_bundles_require_five_and_preserve_multiplicity():
    text = "[/EN#1/people One Person] walks."
    lines = [text, "a", "b", "c", "c"]
    x, _, v = bundle("\n".join(lines))
    y, _, w = bundle("\n".join(reversed(lines)).replace("#1/", "#3/"))
    assert v and w and x == y
    assert bundle("\n".join(lines[:-1] + ["b"]))[0] != x
    assert not bundle("\n".join(lines[:4]))[2]
    assert not bundle("\n".join(lines).replace("]", ""))[2]


def test_component_selection_keeps_an_eligible_alias_when_possible():
    linkage = {"1": "x", "2": "x", "3": "x", "4": "q"}
    available = set(linkage)
    winner = next(iter(unique_components(linkage, set(), candidates={"1", "2", "3"})[0]))
    available.remove(winner)
    keep, _ = unique_components(linkage, set(), candidates=available)
    assert len(keep) == 2 and winner not in keep and "4" in keep
    blocked, _ = unique_components(linkage, {winner}, candidates=available)
    assert blocked == {"4"}


def test_synonyms_do_not_change_entity_choice():
    xml = (
        "<root>"
        + "".join(
            f"<object><name>{k}</name><bndbox><xmin>{k * 20}</xmin>"
            f"<ymin>2</ymin><xmax>{k * 20 + 10}</xmax><ymax>14</ymax>"
            "</bndbox></object>"
            for k in (1, 2, 3)
        )
        + "</root>"
    )
    original = "[/EN#1/p A man] [/EN#2/p A black dog] [/EN#3/p Two women]"
    for key in ("4", "233", "1945"):
        first = phrases(xml.encode(), original, (518, 518), key)
        more = phrases(xml.encode(), original + " [/EN#2/p This animal]", (518, 518), key)
        assert [a[0] for a in first[0]] == [a[0] for a in more[0]]
