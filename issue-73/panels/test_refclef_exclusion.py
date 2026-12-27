"""Artificial metadata, byte streams and photos. No production data or model calls."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from PIL import Image
import pytest

from tools import refclef_exclusion as audit


def _sha(raw):
    return sha256(raw).hexdigest()


def jpeg(level, size=(32, 24)):
    out = BytesIO()
    Image.new("RGB", size, (level,)*3).save(out, "JPEG", quality=95)
    return out.getvalue()


def annotated(raw):
    return raw[:2] + b"\xff\xfe\x00\x06test" + raw[2:]


@pytest.fixture
def root():
    with TemporaryDirectory(dir=".") as directory:
        yield Path(directory)


@pytest.fixture
def inputs(root, monkeypatch):
    pool = root/"pool"
    unc = root/"prior"
    pool.mkdir()
    (unc/"images").mkdir(parents=True)
    allowed = {}
    for key, (split, level) in enumerate(zip(("fit", "engineering", "development"), (64, 20, 180)), 1):
        image = jpeg(level)
        name = f"images/COCO_train2014_{key:012d}.jpg"
        (unc/name).write_bytes(image)
        row = dict(image_id=key, size=[32, 24], image=name, split=split, sha256=_sha(image),
                   expressions=[{"text": "PRIVATE"}])
        data = audit._json(row)
        (unc/(split+".jsonl")).write_bytes(data)
        allowed[split] = (_sha(data), 1)
    monkeypatch.setattr(audit, "UNC", allowed)
    # A shared numeric ID across different datasets has no membership meaning.
    candidates = {7: jpeg(64), 8: annotated(jpeg(64)), 9: jpeg(80), 10: jpeg(96),
                  1: jpeg(230), 12: annotated(jpeg(230))}
    for key, raw in candidates.items():
        (pool/f"{key}.jpg").write_bytes(raw)
    records = [dict(image_id=key, image_path=f"TRAIN/{key}.jpg", width=32, height=24,
                    sentences=["PRIVATE LABEL"]) for key in [*candidates, 7, 7, 8, 15]]
    train = root/"train.json"
    train.write_bytes(audit._json(records))
    monkeypatch.setattr(audit, "TRAIN", (_sha(train.read_bytes()), len(records), 7))
    ids = root/"ids.json"
    ids.write_bytes(audit._json([dict(image_id=i, sha256=_sha(raw)) for i,raw in candidates.items()]))
    return ["--train", str(train), "--ids", str(ids), "--ids-sha256", _sha(ids.read_bytes()),
            "--unc-root", str(unc), "--images", str(pool), "--output", str(root/"screen")]


def test_private_scope_exact_rgb_and_transitive(root, inputs, monkeypatch, capsys):
    # The root also contains irrelevant files. Detect a directory scan or any
    # read outside the allowlist even if the unexpected file is harmless.
    (root/"pool/15.jpg").write_bytes(b"UNASSIGNED")
    (root/"prior/images/unlisted.jpg").write_bytes(b"UNLISTED")
    allowed_names = {"train.json", "ids.json", "fit.jsonl", "engineering.jsonl", "development.jsonl",
                     *(f"{i}.jpg" for i in (1, 7, 8, 9, 10, 12)),
                     *(f"COCO_train2014_{i:012d}.jpg" for i in (1, 2, 3))}
    calls = []
    original = audit._read

    def checked(fd, name, **kw):
        assert name in allowed_names
        calls.append(name)
        return original(fd, name, **kw)

    with monkeypatch.context() as m:
        m.setattr(audit, "_read", checked)
        m.setattr(Path, "iterdir", lambda *a: pytest.fail("Unexpected directory scan"))
        assert audit.main(inputs) == 0
    assert Counter(calls) == Counter(allowed_names)
    raw = capsys.readouterr().out
    summary = json.loads(raw)
    assert not any(x in raw for x in (str(root), ".jpg", "PRIVATE", "image_id", "rgb4", "gray16"))
    assert summary["status"] == "screen_only" and summary["assigned_bytes_pinned"]
    assert not summary["full_training_pool"] and summary["assigned"] == 6
    assert (summary["prior_photos"], summary["excluded_by_prior"], summary["additional_aliases"],
            summary["representatives_for_review"]) == (3, 4, 1, 1)
    assert summary["excluded_by_reason"] == dict(bytes=1, decoded_rgb=1, phash_rgb=1,
                                                dhash_gray=0, transitive=1)
    out = root/"screen"
    assert not out.stat().st_mode & 0o077
    assert all(not p.stat().st_mode & 0o077 for p in out.iterdir())
    graph = (out/"groups.json").read_bytes()
    assert _sha(graph) == summary["graph_sha256"] and b"PRIVATE" not in graph
    data = json.loads(graph)
    decisions = {x["image_id"]: x for x in data["decisions"]}
    assert decisions[1]["decision"] == "representative" and decisions[12]["decision"] == "alias"
    assert decisions[1]["group_id"] == decisions[12]["group_id"]
    assert len({decisions[i]["group_id"] for i in (7, 8, 9, 10)}) == 1
    assert decisions[10]["prior_contact"] == "transitive"
    assert len(data["links"]) == 9 - summary["all_components"]


def test_reverification_readonly_and_failure(root, inputs, capsys):
    assert audit.main(inputs) == 0
    raw = capsys.readouterr().out
    out = root/"screen"
    original = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in out.iterdir()}
    check = [*inputs, "--verify-sha256", _sha(original["summary.json"][1])]
    assert audit.main(check) == 0
    assert capsys.readouterr().out == raw
    assert {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in out.iterdir()} == original
    assert audit.main(inputs) == 2  # Never overwrite.
    assert audit.main([*check[:-1], "0"*64]) == 2
    (out/"groups.json").write_bytes(b"corrupt")
    assert audit.main(check) == 2
    msg = capsys.readouterr()
    assert not msg.out and str(root) not in msg.err and "corrupt" not in msg.err


@pytest.mark.parametrize("typed", [False, True])
def test_ids_only_are_bound_on_first_pass(root, inputs, typed, capsys):
    ids = root/"ids.json"
    ids.write_bytes(b"[1, 8]" if typed else b"8\n1\n")
    inputs[5] = _sha(ids.read_bytes())
    assert audit.main(inputs) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["assigned"] == 2 and not summary["assigned_bytes_pinned"]
    path = root/"screen/summary.json"
    (root/"pool/1.jpg").write_bytes(jpeg(229))
    assert audit.main([*inputs, "--verify-sha256", _sha(path.read_bytes())]) == 2


@pytest.mark.parametrize("bad", [b"[]", b"0", b"01", b"-7", b"7.0", b"1 7", b"[1,true]", b"[1,1]",
                                 b"[1,67]", b"[1,{}]", b"../1.jpg", b"1\n\n7", b"[1.0]", b"[NaN]",
                                 b'[{"image_id":1,"image_id":7,"sha256":"ignored"}]', b'["1"]'])
def test_bad_assignment_rejected_before_photo(root, inputs, monkeypatch, bad):
    (root/"ids.json").write_bytes(bad)
    inputs[5] = _sha(bad)
    monkeypatch.setattr(audit, "_photo", lambda *a: pytest.fail("Read a photo"))
    assert audit.main(inputs) == 2
    assert not (root/"screen").exists()


@pytest.mark.parametrize("bad", ["train", "ids", "unc_pin", "unc_name", "unc_split", "unc_repeat",
                                 "dir_link", "image_link", "wrong_bytes", "wrong_size", "missing", "broken",
                                 "inconsistent", "nested_output", "source_key"])
def test_corruption_and_unsafe_paths(root, inputs, bad, monkeypatch):
    train = root/"train.json"
    prior = root/"prior"
    path = prior/"development.jsonl"
    if bad == "train":
        train.write_bytes(b"[]")
    elif bad == "ids":
        inputs[5] = "f"*64
    elif bad == "unc_pin":
        path.write_bytes(b"{}")
    elif bad in ("unc_split", "unc_name", "unc_repeat"):
        row = json.loads(path.read_bytes())
        if bad == "unc_split":
            row["split"] = "other"
        elif bad == "unc_name":
            row["image"] = "images/../unlisted.jpg"
        else:
            row.update(image_id=1, image="images/COCO_train2014_000000000001.jpg")
        raw = audit._json(row)
        path.write_bytes(raw)
        monkeypatch.setitem(audit.UNC, "development", (_sha(raw), 1))
    elif bad == "dir_link":
        (prior/"images").rename(prior/"actual")
        (prior/"images").symlink_to("actual")
    elif bad == "image_link":
        (root/"pool/7.jpg").rename(root/"pool/real.jpg")
        (root/"pool/7.jpg").symlink_to("real.jpg")
    elif bad == "wrong_bytes":
        (root/"pool/7.jpg").write_bytes(jpeg(65))
    elif bad in ("wrong_size", "broken"):
        (root/"pool/7.jpg").write_bytes(jpeg(64, (24, 32)) if bad == "wrong_size" else b"bad")
        (root/"ids.json").write_bytes(b"7")
        inputs[5] = _sha(b"7")
    elif bad == "missing":
        (root/"pool/7.jpg").rename(root/"pool/absent.jpg")
    elif bad == "nested_output":
        inputs[-1] = str(root/"pool/results")
    elif bad in ("inconsistent", "source_key"):
        rows = json.loads(train.read_bytes())
        rows[0]["width" if bad == "inconsistent" else "image_path"] = 44 if bad == "inconsistent" else "8.jpg"
        raw = audit._json(rows)
        train.write_bytes(raw)
        monkeypatch.setattr(audit, "TRAIN", (_sha(raw), len(rows), 7))
    if bad in ("train", "ids", "unc_pin", "unc_name", "unc_split", "unc_repeat", "dir_link",
               "source_key", "inconsistent"):
        monkeypatch.setattr(audit, "_photo", lambda *a: pytest.fail("Read before allowlist validation"))
    assert audit.main(inputs) == 2
    assert not (root/"screen").exists()


def point(i, phash, dhash, color, gray, source="refclef"):
    return dict(image_id=i, source=source, sha256=_sha(f"file{i}".encode()),
                decoded_sha256=_sha(f"rgb{i}".encode()), phash=f"{phash:016x}", dhash=f"{dhash:016x}",
                rgb4=bytes([color]*48).hex(), gray16=bytes([gray]*256).hex())


@pytest.mark.parametrize("channel,bits,level,match", [
    ("p", 6, 16, True), ("p", 7, 16, False), ("p", 6, 17, False),
    ("d", 3, 3, True), ("d", 4, 3, False), ("d", 3, 4, False)])
def test_index_hamming_and_secondary_thresholds(channel, bits, level, match):
    flips = sum(1 << j for j in (0, 16, 32, 48, 1, 17, 33)[:bits])
    other = (1 << 64) - 1
    x = point(1, 0, 0, 0, 0, "fit")
    y = point(2, flips if channel == "p" else other, flips if channel == "d" else other, level, level)
    graph, stats = audit.group_photos([y, x])
    assert bool(stats["excluded_by_prior"]) is match
    if match:
        assert graph["links"][0]["reason"] == ("phash_rgb" if channel == "p" else "dhash_gray")


def test_index_matches_independent_exhaustive_closure():
    rng = random.Random(73)
    rows = []
    for i in range(1, 90):
        values = []
        for j in range(2):
            proto = random.Random(80*j + rng.randrange(8)).getrandbits(64)
            values.append(proto ^ sum(1 << b for b in rng.sample(range(64), rng.randrange(6))))
        rows.append(point(i, *values, rng.randrange(32), rng.randrange(6), "fit" if i <= 5 else "refclef"))
    components = {i: {i} for i in range(len(rows))}
    for i, x in enumerate(rows):
        for j, y in enumerate(rows[:i]):
            def close(code, distances, colors, allowance):
                distance = (int(x[code], 16) ^ int(y[code], 16)).bit_count()
                a, b = (bytes.fromhex(r[colors]) for r in (x, y))
                return distance <= distances and sum(abs(v-w) for v, w in zip(a,b)) <= allowance
            if close("phash", 6, "rgb4", 768) or close("dhash", 3, "gray16", 768):
                merged = components[i] | components[j]
                for k in merged:
                    components[k] = merged
    graph, stats = audit.group_photos(rows)
    assert (graph, stats) == audit.group_photos(rows[::-1])
    decisions = graph["decisions"]
    for i, x in enumerate(decisions, 5):
        assert (x["decision"] == "prior_exposure") == bool(set(range(5)) & components[i])
        for j, y in enumerate(decisions, 5):
            assert (x["group_id"] == y["group_id"]) == (j in components[i])


def test_rgb_dimensions_and_dhash_reference():
    image = Image.new("RGB", (32, 24), (10, 20, 30))
    for y in range(24):
        for x in range(32):
            image.putpixel((x, y), (x*5, y*7, (x+y)*3))
    buffer = BytesIO()
    image.save(buffer, "JPEG", quality=96)
    row = audit._descriptor(buffer.getvalue(), image.size)
    with Image.open(BytesIO(buffer.getvalue())) as rgb:
        gray = rgb.convert("L")
        a = gray.resize((9, 8))
        expected = sum((a.getpixel((x,y)) > a.getpixel((x+1,y))) << (8*y+x)
                       for y in range(8) for x in range(8))
        assert int(row["dhash"],16) == expected
        assert row["gray16"] == gray.resize((16,16)).tobytes().hex()
        assert (row["phash"], row["rgb4"]) == audit.overlap._fingerprint(rgb)
    assert audit._descriptor(jpeg(32, (24,32)), (24,32))["decoded_sha256"] != audit._descriptor(
        jpeg(32, (32,24)), (32,24))["decoded_sha256"]


def test_direct_census(root, inputs):
    from argparse import Namespace
    args = Namespace(train=root/"train.json", ids=root/"ids.json", ids_sha256=inputs[5],
                     images=root/"pool", unc_root=root/"prior", output=root/"screen", verify_sha256=None)
    result = audit.run(args)
    assert result["assigned"] == (result["excluded_by_prior"] + result["additional_aliases"]
                                  + result["representatives_for_review"])


@pytest.mark.parametrize("field", ["--images", "--train", "--ids"])
def test_reject_candidate_inputs_inside_prior_tree(root, inputs, monkeypatch, field):
    inputs[inputs.index(field)+1] = str(root/"prior/images")
    monkeypatch.setattr(audit, "_read", lambda *a, **kw: pytest.fail("Touched overlapping source"))
    assert audit.main(inputs) == 2
    assert not (root/"screen").exists()


def test_byte_match_takes_priority_over_visual_alias():
    first = point(1, 1, 2, 3, 4, "development")
    another = dict(first, source="fit", image_id=2, sha256="2"*64)
    candidate = dict(another, source="refclef", image_id=3)
    graph, stats = audit.group_photos([candidate, another, first])
    assert graph["decisions"][0]["prior_contact"] == "bytes"
    assert stats["excluded_by_reason"]["bytes"] == 1
    assert stats["prior_linked_groups"] == 1
    assert stats["representatives_for_review"] == 0
