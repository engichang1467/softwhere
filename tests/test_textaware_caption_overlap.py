"""Synthetic tests only. No private image or manifest reads."""
from hashlib import sha256
from io import BytesIO, StringIO
import json
from random import Random

from PIL import Image
import pytest

from lookwhere.dense_overlap import _fingerprint, _neighbors
from textaware import caption_overlap as co


def row(code, group, color=0, sha=None, part="fit"):
    return dict(group_id=group, partition=part, image_sha256=sha or group,
                phash=f"{code:016x}", rgb4=bytes([color] * 48).hex())


def test_exact_aliases_and_multiple_groups():
    # Hamming distance six split 2,2,1,1. No 16-bit band is identical.
    edge = 3 | (3 << 16) | (1 << 32) | (1 << 48)
    data = [row(0, "alias", sha="abc"), row(0, "alias", sha="abc"),
            row(edge, "edge", 16), row(edge, "color", 17),
            row(edge | (2 << 48), "distant"), row(1, "close", 1),
            row(0xffff, "edge", part="calibration")]
    hits = co._Index(data).match("abc", "0"*16, "00"*48)
    assert hits == ({0, 1}, {2, 5})
    report = co._summary(data, *hits)
    assert report["excluded_groups"] == ["alias", "close", "edge"]
    assert report["direct_ade"] == 4 and report["propagated_ade"] == 1
    assert report["excluded_fit"] == 4 and report["excluded_calibration"] == 1


def test_color_guard_boundary_and_prior_exclusions():
    rows = [row(0, "a", 16, part="excluded"), row(0, "b", 16), row(0, "a", 16)]
    rows[1]["rgb4"] = "11" + "10" * 47  # 769 vs 768
    hits = co._Index(rows).match("other", "0"*16, "00"*48)
    assert hits == (set(), {0, 2})
    summary = co._summary(rows, *hits)
    assert summary["already_quarantined"] == 1 and summary["near_groups"] == 1


def test_index_matches_brute_force_and_source_rules():
    rng = Random(42)
    for count in range(10):
        code = rng.getrandbits(64)
        q = row(code, "caption", 128)
        rows = []
        for i in range(40):
            flips = sum(1 << k for k in rng.sample(range(64), count))
            r = row(code ^ flips, str(i), rng.randrange(109, 148))
            rows.append(r)
        _, near = co._Index(rows).match("caption", q["phash"], q["rgb4"])
        expected = set()
        for i, r in enumerate(rows):
            matches = ((int(r["phash"], 16) ^ code).bit_count() <= 6
                       and abs(int(r["rgb4"][:2], 16) - 128) <= 16)
            if matches:
                expected.add(i)
            # Compare single edges. _neighbors compresses transitive links.
            _, links = _neighbors([(("a",), r), (("b",), q)])
            assert bool(links) == matches
        assert near == expected


def test_batch_hash_check_and_duplicate_caption_rows(monkeypatch):
    stream = BytesIO()
    Image.new("RGB", (16, 8), (25, 88, 59)).save(stream, format="JPEG")
    data = stream.getvalue()
    sha = sha256(data).hexdigest()
    with Image.open(BytesIO(data)) as image:
        phash, rgb = _fingerprint(image)
    index = co._Index([dict(image_sha256=sha, phash=phash, rgb4=rgb),
                       dict(image_sha256="different", phash=phash, rgb4=rgb)])
    monkeypatch.setattr(co, "_WORKER", (None, index))
    monkeypatch.setattr(co, "_jpeg", lambda *args: data)
    a, b, counts, _ = co._batch([("same", sha)] * 2)
    assert (a, b) == ({0}, {1})
    assert counts == dict(scanned=2, exact_captions=2, near_captions=2, matched_captions=2,
                          exact_pairs=2, near_pairs=2)
    with pytest.raises(ValueError, match="authentication"):
        co._batch([("same", "0"*64)])


def _array():
    return json.dumps([{"image": "100/200.jpg", "text": "🟩,}]"},
                       {"image": "101/201.jpg"}], separators=(",", ":")) + "\n"


@pytest.mark.parametrize("width", [1, 2, 3, 7, 29, 50, 63, 128])
def test_stream_handles_boundary_and_escaped_text(width):
    assert list(co._names(StringIO(_array()), chunk=width)) == ["100/200.jpg", "101/201.jpg"]


@pytest.mark.parametrize("name", ["", "/1/2.jpg", "1/../2.jpg", "1/2.png", None, "1/2.jpg/3.jpg"])
def test_reject_path(name):
    with pytest.raises(ValueError):
        list(co._names(StringIO(json.dumps([dict(image=name)]))))


@pytest.mark.parametrize("case", ["valid", "source", "sha", "short", "long", "trailing", "ok"])
def test_pairing_skips_quarantine_but_cannot_skip_valid_rows(case):
    manifest = _array()
    entries = [dict(source_index=s, valid_index=i, image_sha256=str(i) * 64)
               for i, s in enumerate((0, 3))]
    if case == "short":
        entries.pop()
    elif case == "long":
        entries.append(entries[-1])
    elif case == "trailing":
        manifest += "garbage"
    elif case == "source":
        entries[-1]["source_index"] = 0
    elif case == "sha":
        entries[-1]["image_sha256"] = "abc"
    elif case == "valid":
        entries[-1]["valid_index"] = 2
    jobs = co._jobs(StringIO(manifest), map(json.dumps, entries))
    if case == "ok":
        assert list(jobs) == [("100/200.jpg", "0" * 64), ("101/201.jpg", "1" * 64)]
    else:
        with pytest.raises(ValueError):
            list(jobs)


def test_ade_pin_and_empty_match():
    with pytest.raises(ValueError, match="manifest"):
        co._train(b'{"train":[]}')
    rows = [row(1, "a")]
    assert co._summary(rows, set(), set())["excluded_groups"] == []

