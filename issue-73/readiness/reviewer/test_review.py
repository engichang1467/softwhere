"""Offline artificial tickets only. No HTTP listener is created by any test."""
from base64 import b64decode
from contextlib import closing
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from urllib.parse import urlencode

import numpy as np
from PIL import Image
import pytest

import review as ui


@pytest.fixture
def root():
    with TemporaryDirectory(dir=".") as path:
        yield Path(path)


def encode(binary):
    """Small independent encoder for the artificial fixture's compressed COCO RLE."""
    counts = [0]
    for bit in binary.flatten(order="F"):
        if bit != (len(counts)-1) % 2:
            counts.append(0)
        counts[-1] += 1
    text = []
    for i, count in enumerate(counts):
        x = count - (counts[i-2] if i > 2 else 0)
        while True:
            part = x & 31
            x >>= 5
            more = x != (-1 if part & 16 else 0)
            text.append(chr(48 + part + (32 if more else 0)))
            if not more:
                break
    return {"size": list(binary.shape), "counts": "".join(text)}


@pytest.fixture
def artificial(root, monkeypatch):
    photos = root/"pics"
    photos.mkdir()
    items, masks, arrays = [], [], {}
    for i in (0, 1):
        ticket = sha256(bytes([i])).hexdigest()
        name = str(90000+i)+".jpg"
        meta = Image.Exif()
        meta[274] = 6
        meta[270] = "SYNTHETIC_PRIVATE_METADATA"
        Image.new("RGB", (12, 7), (60+i, 81, 33)).save(photos/name, exif=meta)
        refs = []
        encoded = []
        for j, (x,y) in enumerate(((0,0), (8,4))):
            bits = np.zeros((7, 12), dtype=np.uint8)
            bits[y:y+3,x:x+4] = 1
            bits[y+1,x+1] = 0
            encoded.append(encode(bits))
            arrays[encoded[-1]["counts"]] = bits
            refs.append(dict(text="first <img src=x> & <script>" if not j else "other phrase",
                             box=[x,y,x+4,y+3]))
        items.append(dict(ticket=ticket, image=name, sha256=sha256((photos/name).read_bytes()).hexdigest(),
                          size=[12,7], expressions=refs))
        masks.append(dict(ticket=ticket, masks=encoded))
    monkeypatch.setattr(ui, "N", 2)
    # Exercise the native decoder for every synthetic ticket when installed.
    # A minimal CPU environment can still test the UI, never the live CLI.
    if find_spec("pycocotools") is None:
        def synthetic_decode(rle):
            assert isinstance(rle["counts"], bytes)
            result = arrays[rle["counts"].decode("ascii")].copy()
            assert list(result.shape) == rle["size"]
            return result
        monkeypatch.setattr(ui, "_decoder", lambda: synthetic_decode)
    else:
        for enc, expected in arrays.items():
            assert np.array_equal(ui._decode({"counts":enc, "size":list(expected.shape)}), expected)
    queue, lookup = root/"q.jsonl", root/"m.jsonl"

    def load():
        for records, file, key in ((items, queue, "QUEUE"), (masks, lookup, "MASKS")):
            data = b"".join((json.dumps(item)+"\n").encode() for item in records)
            file.write_bytes(data)
            monkeypatch.setattr(ui, key, sha256(data).hexdigest())
        return ui.load_panel(queue, lookup)

    return SimpleNamespace(root=root, images=photos, items=items, masks=masks, queue=queue,
                           lookup=lookup, load=load, rows=load())


def test_real_pycocotools_when_installed():
    pytest.importorskip("pycocotools.mask")
    a = np.zeros((7, 12), dtype=np.uint8)
    a[2:6, 8:12] = 1
    a[3:5, 9:11] = 0
    decoded = ui._decode(encode(a))
    assert np.array_equal(decoded, a)


@pytest.mark.parametrize("fault", ["order","swap","digest","mask_digest","annotation","overlap",
                                   "wrong_axis","traversal","role","duplicate","same_file","size","few","pair"])
def test_invalid_inputs(artificial, fault):
    d = artificial
    entry = d.items[0]
    if fault in ("digest","mask_digest"):
        path = d.queue if fault == "digest" else d.lookup
        path.write_bytes(path.read_bytes()+b" ")
        with pytest.raises(ValueError):
            ui.load_panel(d.queue,d.lookup)
        return
    if fault == "order":
        d.masks.reverse()
    elif fault == "swap":
        d.masks[0]["masks"].reverse()
    elif fault == "annotation":
        entry["expressions"][0]["box"][2] = 3
    elif fault == "overlap":
        entry["expressions"][1] = entry["expressions"][0]
        d.masks[0]["masks"][1] = d.masks[0]["masks"][0]
    elif fault == "wrong_axis":
        d.masks[0]["masks"][0]["size"] = [12,7]
    elif fault == "traversal":
        entry["image"] = "../90000.jpg"
    elif fault == "role":
        entry["role"] = "FORBIDDEN"
    elif fault == "duplicate":
        entry["ticket"] = d.masks[0]["ticket"] = d.masks[1]["ticket"]
    elif fault == "same_file":
        entry["image"] = d.items[1]["image"]
    elif fault == "size":
        entry["size"] = [12,8]
    elif fault == "few":
        d.items.pop()
    elif fault == "pair":
        entry["expressions"].pop()
    with pytest.raises(ValueError):
        d.load()


def test_no_exif_and_half_open_overlay(artificial):
    d = artificial
    image = ui.pixels(d.images, d.rows[0])
    assert image.size == (12,7) and not image.info and not image.getexif()
    data = b64decode(ui.png(image).split(",")[1])
    assert b"SYNTHETIC_PRIVATE_METADATA" not in data and b"eXIf" not in data
    mask = ui.overlay(d.rows[0], 0)
    assert mask.getpixel((3,2))[-1] == 255 and mask.getpixel((4,2))[-1] == 0
    assert mask.getpixel((1,1))[-1] == 0 and mask.getpixel((2,1))[-1] == 96
    assert not mask.getpixel((8,4))[-1]
    path=d.images/d.rows[0]["image"]
    path.write_bytes(b"altered")
    with pytest.raises(ValueError):
        ui.pixels(d.images,d.rows[0])
    link = d.root/"linked"
    link.symlink_to(d.images.resolve())
    with pytest.raises(ValueError):
        ui.pixels(link,d.rows[1])


def _browser(r, d):
    app = ui.App(r, d.images, 8740)
    headers = dict(Host=app.host, Origin="http://"+app.host)
    headers["Content-Type"] = "application/x-www-form-urlencoded"
    login = app.request("POST", "/unlock", headers, urlencode({"code":app.unlock}).encode())
    assert login[0] == 303 and "HttpOnly" in login[2]["Set-Cookie"]
    headers["Cookie"] = login[2]["Set-Cookie"].split(";")[0]
    return app, headers


def test_server_gates_and_resume(artificial, monkeypatch):
    d = artificial
    state = d.root/"state"
    with closing(ui.Review(d.rows, state, "A")) as r:
        app, headers = _browser(r,d)
        def never(*args):
            pytest.fail("Image access on a language page")
        with monkeypatch.context() as m:
            m.setattr(ui,"pixels",never)
            first = app.request("GET", "/", headers)[1]
        assert "&lt;img" in first and "other phrase" not in first
        assert "<img " not in first and "src=x>" not in first
        assert all(x not in first for x in ("90000.jpg", d.items[0]["ticket"], "SYNTHETIC", "mask", "role"))
        action = urlencode(dict(step=app.step,label="both",x="",y="")).encode()
        assert app.request("POST", "/save", headers, action)[0] == 303
        with pytest.raises(ValueError):
            app.request("POST", "/save", headers, action)
        assert len(r.history) == 1 and not r.totals()["complete"]
    with pytest.raises(ValueError):
        ui.Review(d.rows, state, "B", resume=True)
    with pytest.raises(FileExistsError):
        ui.Review(d.rows, state, "A")
    with closing(ui.Review(d.rows, state, "A", resume=True)) as r:
        assert r.history == [ui.Entry("both")]
        app, headers = _browser(r,d)
        for label in ("fine","location","neither"):
            r.save(ui.Entry(label))
        for i in range(4):
            body = app.request("GET", "/", headers)[1]
            assert body.count("data:image/png") == 1 and 'id="marks"' not in body
            assert ("other phrase" in body) == (i >= 2)
            assert d.items[i%2]["image"] not in body
            with pytest.raises(ValueError):
                r.save(ui.Entry("accept"))
            with pytest.raises(ValueError):
                r.save(ui.Entry("unique"))
            with pytest.raises(ValueError):
                r.save(ui.Entry("unique", x=12, y=2))
            xy = (0,0) if i < 2 else (8,4)
            body = urlencode(dict(step=app.step,label="unique",x=xy[0],y=xy[1])).encode()
            assert app.request("POST", "/save", headers, body)[0] == 303
        body = app.request("GET", "/", headers)[1]
        assert body.count("data:image/png") == 2 and 'id="marks"' in body and "<circle" in body
        assert r.previous("language").label=="both" and r.previous("identify").x==0
        for _ in range(4):
            r.save(ui.Entry("accept"))
        assert "All decisions saved" in app.request("GET", "/", headers)[1]
        with pytest.raises(ValueError):
            r.save(ui.Entry("accept"))
        assert r.totals()["complete"]
    assert not (state/"decisions.sqlite3").stat().st_mode & 0o077
    database = (state/"decisions.sqlite3").read_bytes()
    assert b"other phrase" not in database and b"90000.jpg" not in database


def test_server_is_local_and_rejects_injected_requests(artificial):
    d = artificial
    with closing(ui.Review(d.rows, d.root/"seat", "A")) as review:
        app, h = _browser(review, d)
        data = urlencode(dict(step=app.step,label="both",x="",y="")).encode()
        for replacement in [dict(Host="foreign"),dict(Origin="null"),dict(Cookie=""),{"Content-Type":"text/plain"}]:
            with pytest.raises(ValueError):
                app.request("POST","/save",{**h, **replacement},data)
        for bad in (data+b"&label=both", data+b"&role=1", data.replace(b"both",b"accept"), b"x"*513):
            with pytest.raises(ValueError):
                app.request("POST","/save",h,bad)
        with pytest.raises(ValueError):
            app.request("GET","/image",h)
        assert "first" not in app.request("GET","/",{"Host":app.host})[1]
        assert not review.history
        # Exercise the actual HTTP handler without a socket or a listener.
        def response(request):
            result = BytesIO()
            class Handler(ui.handler(app)):
                def setup(self):
                    self.rfile, self.wfile = BytesIO(request), result
                def finish(self):
                    pass
            Handler(None,("127.0.0.1", 1),None)
            return result.getvalue()
        payload = response(f"GET / HTTP/1.0\r\nHost: {app.host}\r\nCookie: {h['Cookie']}\r\n\r\n".encode())
        assert b"200 OK" in payload and b"default-src 'none'" in payload and b"no-store" in payload
        assert b"HttpOnly" not in payload and b"data:image" not in payload
        assert b"409" in response(b"GET / HTTP/1.0\r\nHost: invalid\r\n\r\n")


def test_integrity_and_concurrent_writer(artificial):
    d = artificial
    dest=d.root/"log"
    with closing(ui.Review(d.rows,dest,"A")) as r, closing(ui.Review(d.rows,dest,"A",resume=True)) as other:
        r.save(ui.Entry("both"))
        with pytest.raises(ValueError):
            other.save(ui.Entry("location"))
        with r.db:
            r.db.execute("UPDATE decisions SET label='fine' WHERE seq=0")
    with pytest.raises(ValueError):
        ui.Review(d.rows,dest,"A",resume=True)


def test_independence_and_custodian_summary(artificial, monkeypatch, capsys):
    d = artificial
    paths = [d.root/"one",d.root/"two"]
    with closing(ui.Review(d.rows, paths[0], "A")) as a, closing(ui.Review(d.rows, paths[1], "B")) as b:
        for review in (a,b):
            for i in range(4):
                review.save(ui.Entry("both" if review is a or i else "neither"))
            for i in range(4):
                if i==0 and review is a:
                    review.save(ui.Entry("multiple"))
                else:
                    x,y=(1,1) if i==1 else (0,0) if i<2 else (8,4)
                    review.save(ui.Entry("unique",x=x,y=y))
            if review is a:
                with pytest.raises(ValueError):
                    review.save(ui.Entry("accept"))
                review.save(ui.Entry("multiple","description"))
            else:
                review.save(ui.Entry("accept"))
            review.save(ui.Entry("accept"))
            review.save(ui.Entry("invalid","visibility"))
            review.save(ui.Entry("mismatch","mask"))
        out = ui.agreement(a,b)
        assert out["label_disagreements"] == dict(language=1,identify=1,alignment=1)
        assert out["accepted_point_outside_mask"] == 2 and out["tickets_requiring_review"] == 2
        assert not out["scoring_cleared"] and not out["training_cleared"]
    def no_listener(*a, **kw):
        pytest.fail("Unexpected listener")
    monkeypatch.setattr(ui, "ThreadingHTTPServer", no_listener)
    flags = ["--queue",str(d.queue),"--masks",str(d.lookup)]
    ui.main([*flags,"--check","--images",str(d.images)])
    assert json.loads(capsys.readouterr().out)["checks_passed"]
    ui.main([*flags,"--agreement",*map(str, paths)])
    assert json.loads(capsys.readouterr().out) == out
    assert all(sum(v.values()) == 4 for v in out["dispositions"].values())


def test_fail_before_inputs_or_service(monkeypatch):
    def fail():
        raise ValueError("Unavailable")
    monkeypatch.setattr(ui, "_decoder", fail)
    monkeypatch.setattr(ui, "load_panel", lambda *a: pytest.fail("Read inputs without mask decoder"))
    monkeypatch.setattr(ui, "ThreadingHTTPServer", lambda *a: pytest.fail("Started service"))
    with pytest.raises(ValueError, match="Unavailable"):
        ui.main(["--check", "--queue", "synthetic", "--masks", "synthetic", "--images", "synthetic"])


def test_incomplete_reviews_cannot_be_combined(artificial):
    d = artificial
    with closing(ui.Review(d.rows,d.root/"a","A")) as a, closing(ui.Review(d.rows,d.root/"b","B")) as b:
        a.save(ui.Entry("neither"))
        assert not b.history
        with pytest.raises(ValueError):
            ui.agreement(a,b)
        with pytest.raises(ValueError):
            ui.agreement(a,a)
        assert not a.totals()["complete"]


def test_private_stage_change_cannot_be_relabelled(artificial, monkeypatch):
    d = artificial
    with closing(ui.Review(d.rows,d.root/"a","A")) as a:
        a.save(ui.Entry("neither"))
    monkeypatch.setattr(ui, "MASKS", "0"*64)
    with pytest.raises(ValueError):
        ui.Review(d.rows,d.root/"a","A",resume=True)
