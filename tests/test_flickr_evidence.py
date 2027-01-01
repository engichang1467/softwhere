"""Synthetic PR #139 regression cases. No source files, real pilot or model calls."""

from dataclasses import replace
from hashlib import sha256
from io import StringIO
import json
from math import comb

import pytest

from textaware.refcoco import Frame
from tools import flickr_evidence as ev
from tools import flickr_qualification as q


def candidate(key="1", *, supported=True):
    pair = (("1", "A RED hat", (0, 0, 28, 28)), ("2", "a dog", (42, 0, 70, 28)))
    return q.Photo(key, Frame(518, 518).layout, "bundle-" + key, pair, False, supported)


CAPTION = (
    "[/EN#1/t A RED hat] [/EN#1/t bright cap] [/EN#2/t a dog] "
    "[/EN#2/t a Wet Dog] [/EN#2/t Black Dog] [/EN#3/t white cat]"
)


def xml_fixture():
    spans = []
    for n, x in enumerate((0, 42, 84), 1):
        spans.append(
            f"<object><name>{n}</name><bndbox><xmin>{x+1}</xmin><ymin>1</ymin>"
            f"<xmax>{x+28}</xmax><ymax>28</ymax></bndbox></object>"
        )
    return ("<annotation>" + "".join(spans) + "</annotation>").encode()


def test_alias_uses_exact_text_same_objects_and_no_replacement_when_already_eligible():
    fixed = candidate()
    chosen = ev.same_entities(fixed, CAPTION)
    assert chosen.pair[0] == fixed.pair[0]
    assert chosen.pair[1][1] in {"a Wet Dog", "Black Dog"}
    assert chosen.pair[1][::2] == fixed.pair[1][::2]
    assert ev.same_entities(chosen, CAPTION) == chosen
    reversed_text = "[" + " [".join(reversed(CAPTION[1:].split(" [")))
    assert ev.same_entities(fixed, reversed_text) == chosen
    assert fixed == candidate()


def test_ambiguous_aliases_blocked_even_without_eligible_competing_box():
    # The second dog's two aliases also occur on an unboxed entity and a scene.
    caption = CAPTION + " [/EN#0/t  A wet dog] [/EN#4/t BLACK dog]"
    xml = xml_fixture().replace(
        b"</annotation>", b"<object><name>4</name><scene>1</scene></object></annotation>"
    )
    item = ev.options(xml, caption, Frame(518, 518), candidate())
    assert item.alternate is None
    assert item.flags(0) == item.flags(1) == (False, False, True)


def test_four_site_rule_per_target_with_alternate_wording():
    fixed = candidate(supported=False)
    small = ("2", "a dog", (42, 0, 48, 28))
    xml = xml_fixture().replace(b"<xmax>70", b"<xmax>48")
    item = ev.options(xml, CAPTION, Frame(518, 518), replace(fixed, pair=(fixed.pair[0], small)))
    assert item.flags(0) == (False, True, True)
    assert item.flags(1) == (False, False, True)
    with pytest.raises(ValueError, match="nested"):
        ev.options(xml, CAPTION.replace("white cat", "cat"), Frame(518, 518), candidate())


def read_synthetic_map(tmp_path, content, rows, unresolved=()):
    raw = content.encode()
    spec = ev.MapSpec("map.csv", "coco_id", rows, sha256(raw).hexdigest(), unresolved)
    (tmp_path / spec.filename).write_bytes(raw)
    return ev.read_map(tmp_path, spec)


def test_map_preserves_zeroes_skips_scientific_notation_and_counts_duplicate_edges(tmp_path):
    oid = "000000000000001a"
    raw = (
        f"coco_id,open_images_id\n01,{oid}\n1,{oid}\n1,0000000000000001\n"
        "2,1.23E+10\n3,9.12500E+13\n"
    )
    links, report = read_synthetic_map(tmp_path, raw, 5, (8, 11))
    assert links == {"1": {oid, "0000000000000001"}}
    assert report["unresolved_oid_rows"] == 2
    assert report["usable_edges"] == 2 and report["duplicate_edges"] == 1
    assert oid not in json.dumps(report)
    with pytest.raises(ValueError, match="unresolved"):
        read_synthetic_map(tmp_path, raw, 5)
    with pytest.raises(ValueError, match="digest"):
        ev.read_map(tmp_path, ev.MapSpec("map.csv", "coco_id", 5, "0"*64))


@pytest.mark.parametrize("raw", [
    "wrong,open_images_id\n1,aaaaaaaaaaaaaaaa\n",
    "coco_id,open_images_id\n1,aaaaaaaaaaaaaaaa,extra\n",
    "coco_id,open_images_id\n1,1234\n",
    "coco_id,open_images_id\n1,aaaaaaaaaaaaaaaa\n2,bbbbbbbbbbbbbbbb\n",
    "coco_id,open_images_id\n-1,aaaaaaaaaaaaaaaa\n",
])
def test_map_schema_drift(tmp_path, raw):
    with pytest.raises(ValueError):
        read_synthetic_map(tmp_path, raw, 1)


def test_typed_graph_and_excluded_intermediates():
    # COCO 7 and Flickr 7 must not join merely because their IDs have the same spelling.
    flickr = {"2": {"a"}, "3": {"b"}, "50": {"c"}}
    coco = {"7": {"a", "b"}, "8": {"c"}, "9": {"d"}}
    train = {"2", "3", "4", "5", "6", "7"}
    mapped, stats = ev.connected_exclusions(train, flickr, coco, {"8": "4", "9": "6"})
    assert mapped == {"2", "3", "4", "6"}
    assert stats["direct_train_ids"] == 2 and stats["indirect_train_ids"] == 2
    assert stats["multi_train_components"] == 1 and stats["train_components_with_coco"] == 3
    assert stats["shared_oids"] == 3 and stats["coco_ids_outside_indexes"] == 1
    assert stats["direct_train_ids_with_shared_oid"] == 2
    signatures = {"2": "x", "3": "y", "4": "z", "004": "w", "5": "w", "7": "t"}
    edges = q.split_edges({"train": set(signatures)})
    eligible = {"2", "5", "7"}
    assert ev.representatives(signatures, set(), edges, eligible) == eligible
    assert ev.representatives(signatures, set(), edges, eligible, mapped) == {"7"}


def test_coco_bridge_rejects_conflicting_originals(monkeypatch):
    def fake_archive(root, kind):
        num = 111 if kind == "coco" else 112
        return {"images": [{"id": 9, "flickr_url": f"https://x.staticflickr.com/a/{num}_q.jpg"}]}
    monkeypatch.setattr(ev.identity, "archive", fake_archive)
    assert ev.coco_originals(None, {"8"}) == {}
    with pytest.raises(ValueError, match="ambiguous"):
        ev.coco_originals(None, {"9"})


def test_mask_support_is_per_mapped_oid_and_original_not_crosswalk_row(tmp_path, monkeypatch):
    content = (
        "MaskPath,ImageID\nm1,a\nm1,a\nm2,b\nm1,c\nm2,c\nm3,c\nm4,d\nm5,d\n"
    )
    # Two linked OIDs with one distinct mask each cannot supply a pair.
    links = {"1": {"a", "b"}, "2": {"c", "d"}, "3": {"none"}, "4": {"d"}}
    path = tmp_path / "synthetic.csv"
    path.write_text(content)
    with pytest.raises(ValueError, match="digest"):
        ev.mask_support(path, {"1", "2", "3"}, links)
    monkeypatch.setattr(ev, "TRAIN_LABELS", sha256(content.encode()).hexdigest())
    report = ev.mask_support(path, {"1", "2", "3", "6"}, links)
    assert report["mapped_train_ids"] == 3
    assert report["train_with_any_mask"] == 2 and report["train_with_two_masks"] == 1
    assert report["optimistic_blocks"] == 0 and report["masks_opened"] == 0
    with pytest.raises(ValueError, match="columns"):
        ev.mask_counts(StringIO("ImageID,Other\na,m1\n"), {"1"}, links)


@pytest.mark.parametrize("n", [0, 1, 199, 200, 201, 1927, 1928, 1954, 1955])
def test_exact_limits(n):
    from tools.supply_operating_curve import cutoff

    row = ev.exact_cut(n)
    expected = cutoff(n)
    assert row["total"] == expected.total
    assert row["maximum_for_stop"] == expected.maximum_for_stop
    assert row["minimum_successes"] == expected.minimum_successes
    if n <= 200:
        assert row["maximum_for_stop"] == (200 if n == 200 else None)
    assert row["structurally_possible"] == (n >= 1928)
    assert (row["minimum_successes"] is not None) == (n >= 1955)
    if n == 1955:
        assert row["minimum_successes"] == 200


def test_integer_check_detects_bad_limit(monkeypatch):
    def incorrect(n):
        return dict(structurally_possible=True, minimum_successes=0, maximum_for_stop=0)
    monkeypatch.setattr(ev.supply, "cutoff", incorrect)
    with pytest.raises(ValueError, match="pass boundary"):
        ev.exact_cut(2201)


def test_order_statistic_counts_agree_with_direct_hypergeometric_tails():
    n, m, d = 12, 4, 5
    ways = [comb(d+x-1, x)*comb(n-d-x, m-x) for x in range(m+1)]
    for x in range(m+1):
        for k, tail, expected in (
            (d+x-1, range(x, m+1), sum(ways[x:])),
            (d+x, range(x+1), sum(ways[:x+1])),
        ):
            assert sum(comb(k,j)*comb(n-k,m-j) for j in tail) == expected


def test_operational_uses_both_originals_and_locked_verbatim_aliases():
    photo = candidate()
    item = ev.options(xml_fixture(), CAPTION, Frame(518, 518), photo)
    result = ev.operational([photo], {photo.key: item})
    assert result["changed_photos"] == result["replaced_phrases"] == 1
    assert result["original_photos"] == 0
    alternate = item.alternate
    assert alternate is not None
    with pytest.raises(ValueError, match="target drift"):
        swapped = replace(alternate, pair=alternate.pair[::-1])
        ev.operational([photo], {photo.key: replace(item, alternate=swapped)})
    with pytest.raises(ValueError, match="qualifying original"):
        other = replace(alternate, pair=(("1", "bright cap", photo.pair[0][2]), alternate.pair[1]))
        ev.operational([photo], {photo.key: replace(item, alternate=other)})


def test_alias_across_reserved_prefix_is_rejected():
    rows = [candidate(str(i)) for i in range(1, 11)]
    keys = {p.key for p in rows}
    for field, value in (("key", "001"), ("bundle", rows[0].bundle)):
        last = replace(rows[-1], **{field: value})
        with pytest.raises(ValueError, match="alias"):
            ev.scenarios(rows[:-1] + [last], {}, keys - {"10"}, {})


def test_cli_on_synthetic_archives(tmp_path, monkeypatch, capsys):
    """Exercise the six CLI inputs with invented records and independently counted cells."""
    from zipfile import ZipFile

    def write(name, data):
        target = tmp_path / name
        target.write_bytes(data.encode())
        return sha256(target.read_bytes()).hexdigest()

    def pin(name, data):
        monkeypatch.setitem(ev.prior.PINS, name, write(name, data))

    ids = [str(70000000 + i) for i in range(10)]
    pin("train.txt", "\n".join(ids))
    pin("val.txt", "99")
    pin("test.txt", "100")
    pin("UNRELATED_CAPTIONS", "# none")
    vg = tmp_path / "image_data.json"
    with ZipFile(vg, "w") as archive:
        archive.writestr(vg.name, json.dumps([{"flickr_id": 6600}]))
    monkeypatch.setitem(ev.prior.PINS, vg.name, sha256(vg.read_bytes()).hexdigest())
    for i, name in enumerate(("coco", "unlabeled"), 1):
        row = {"id": i, "flickr_url": f"https://x.staticflickr.com/a/{6600+i}_q.jpg"}
        digest = write(name + ".json", json.dumps({"images": [row]}))
        monkeypatch.setitem(ev.identity.PINS, name + ".json", digest)

    photos = []
    archive_path = tmp_path / "annotations.zip"
    with ZipFile(archive_path, "w") as archive:
        for k in ids:
            caption = f"[/EN#1/t Hidden Hat] [/EN#2/t Private Dog]\nA\nB\nC\n{k}"
            metadata = f"<filename>{k}.jpg</filename>" + "<size><width>518</width><height>518</height></size>"
            xml = xml_fixture().replace(b"<annotation>", b"<annotation>" + metadata.encode())
            archive.writestr(f"Sentences/{k}.txt", caption)
            archive.writestr(f"Annotations/{k}.xml", xml)
            photos.append(q.Photo(k, Frame(518, 518).layout, q.bundle(caption)[0], (
                ("1", "Hidden Hat", (0, 0, 28, 28)),
                ("2", "Private Dog", (42, 0, 70, 28)),
            ), True, True))
    monkeypatch.setitem(ev.prior.PINS, archive_path.name, sha256(archive_path.read_bytes()).hexdigest())
    photos.sort(key=lambda p: q.stamp("reserve", p.key))
    plans = {str(k): q.scenario(photos, k) for k in (0, 10, 20)}
    reference = dict(train_ids=10, candidates=10, planning=plans,
                     indexed_source_counts=ev.supply.prior_ids(tmp_path, tmp_path)[1])
    monkeypatch.setattr(ev, "BASELINE", write("baseline.json", json.dumps(reference)))

    rows = {}
    for rate, n in ((0, 10), (10, 9), (20, 8)):
        cell = dict(photos=n, blocks=n // 2, odd=n % 2, test=ev.exact_cut(n // 2))
        for name in ev.FILTERS:
            rows[f"{name}_{rate}"] = dict.fromkeys(ev.POLICIES, cell)
    monkeypatch.setattr(ev, "CONDITIONS", write("conditions.json", json.dumps({"rows": rows})))

    oid = "0000000000a12345"
    for name, key in (("FLICKR", photos[0].key), ("COCO", "1")):
        spec = getattr(ev, name)
        digest = write(spec.filename, f"{spec.column},open_images_id\n{key},{oid}\n")
        monkeypatch.setattr(ev, name, replace(spec, digest=digest, rows=1, unresolved_lengths=()))
    labels = f"ImageID,MaskPath\n{oid},mask-one\n{oid},mask-two\n"
    monkeypatch.setattr(ev, "TRAIN_LABELS", write("masks.csv", labels))

    args = [
        "--metadata", str(tmp_path), "--history", str(tmp_path), "--maps", str(tmp_path),
        "--baseline", str(tmp_path / "baseline.json"), "--conditions", str(tmp_path / "conditions.json"),
        "--train-labels", str(tmp_path / "masks.csv"),
    ]
    ev.main(args)
    raw = capsys.readouterr().out
    ev.main(args)
    assert raw == capsys.readouterr().out
    private = [str(tmp_path), "Hidden Hat", "Private Dog", oid, "mask-one", *ids]
    assert not any(x in raw for x in private)
    result = json.loads(raw)
    assert result["baseline"] == rows
    assert result["exclusions"] == dict(
        before=10, after=9, removed=1, direct=1, additional_connected=0
    )
    # The removed row was already inside the 10% prefix. Do not reserve another.
    assert result["reservations"]["conservative"]["10"]["reserved"] == 0
    for rate, n in ((0, 9), (10, 9), (20, 8)):
        for group in ev.FILTERS:
            for field in ev.POLICIES:
                cell = result["conservative"][f"{group}_{rate}"][field]
                assert cell["photos"] == 2 * cell["blocks"] + cell["odd"] == n
    assert result["confirmed_exposure"] is None
    assert result["mask_support"]["train_with_two_masks"] == 1
    assert result["enrolled_blocks"] == result["cleared_blocks"] == result["photos_opened"] == 0
    assert not (result["pilot_drawn"] or result["release"] or result["training"])
    rows["four_sites_0"]["same_entities"] = {}
    monkeypatch.setattr(ev, "CONDITIONS", write("conditions.json", json.dumps({"rows": rows})))
    with pytest.raises(ValueError, match="18-cell"):
        ev.main(args)
