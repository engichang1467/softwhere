"""Local two-reviewer RefCLEF annotation review. No model or experiment release.

Only the public 8d4cbb18 queue/mask commitments are accepted on the CLI.
Each invocation serves one reviewer on loopback. Keep the two state directories
and browser profiles isolated. See README.md for the operator protocol.
"""
from __future__ import annotations

import argparse
from base64 import b64encode
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from html import escape
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from functools import lru_cache
from importlib.metadata import version
from io import BytesIO
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import stat
import sys
from threading import Lock
from urllib.parse import parse_qsl

import numpy as np
from PIL import Image, ImageDraw


QUEUE = "82cedcc5471bcf4bde4db39d63165b7f69b44f0433b4bbf0a50b4bd7bcfc9035"
MASKS = "332738d9bbb8f1f5bf9b07e9a4f56424d659c2c7469e3f0724cc8b2d8f2c8e9c"
N = 3888
PROTOCOL = "refclef-blind-v1"
STAGES = ("language", "identify", "alignment")
OPTIONS = {
    "language": ("neither", "fine", "location", "both"),
    "identify": ("unique", "multiple", "unidentifiable", "invalid"),
    "alignment": ("accept", "multiple", "unidentifiable", "invalid", "mismatch"),
}
DIGEST = re.compile("[0-9a-f]{64}")
REASONS = ("as_marked", "description", "visibility", "orientation", "box", "mask", "other")
LOOPBACK = "127.0.0.1"


def require(ok):
    if not ok:
        raise ValueError("Private review integrity check failed")


def fingerprint(value):
    return sha256(json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                             separators=(",", ":")).encode()).hexdigest()


def read_file(path, expected, limit):
    require(path.name not in ("", "..") and not any(p.is_symlink() for p in (path, *path.parents)))
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= limit)
        data = stream.read(info.st_size + 1)
        require(len(data) == info.st_size and sha256(data).hexdigest() == expected)
    return data


def _unique(pairs):
    row = dict(pairs)
    require(len(row) == len(pairs))
    return row


@lru_cache(maxsize=1)
def _decoder():
    require(version("pycocotools") == "2.0.10")
    from pycocotools import mask
    return mask.decode


def _decode(rle):
    return _decoder()({"size": rle["size"], "counts": rle["counts"].encode("ascii")})


def foreground(row, side):
    width, height = row["size"]
    rle = row["masks"][side]
    require(set(rle) == {"size", "counts"} and rle["size"] == [height, width]
            and all(type(n) is int for n in rle["size"])
            and re.fullmatch("[0-o]+", rle["counts"]))
    # Only byte-pinned RLE reaches the native decoder. Recheck orientation,
    # binary values and actual extent rather than trusting the metadata.
    binary = _decode(rle)
    require(binary.shape == (height, width) and np.isin(binary, (0, 1)).all())
    yy = np.flatnonzero(binary.any(axis=1))
    xx = np.flatnonzero(binary.any(axis=0))
    require(len(xx) and len(yy) and row["expressions"][side]["box"] ==
            [int(xx[0]), int(yy[0]), int(xx[-1])+1, int(yy[-1])+1])
    return binary.astype(np.uint8, copy=False)


def load_panel(queue, masks):
    lines = read_file(queue, QUEUE, 64 << 20).splitlines()
    bindings = read_file(masks, MASKS, 256 << 20).splitlines()
    require(len(lines) == len(bindings) == N)
    rows, tickets, images = [], set(), set()
    for line, binding in zip(lines, bindings, strict=True):
        row = json.loads(line, object_pairs_hook=_unique)
        attached = json.loads(binding, object_pairs_hook=_unique)
        require(set(row) == {"ticket", "image", "sha256", "size", "expressions"}
                and set(attached) == {"ticket", "masks"} and row["ticket"] == attached["ticket"]
                and DIGEST.fullmatch(row["ticket"]) and DIGEST.fullmatch(row["sha256"])
                and re.fullmatch(r"[1-9][0-9]*\.jpg", row["image"])
                and row["ticket"] not in tickets and row["image"] not in images
                and len(row["expressions"]) == len(attached["masks"]) == 2)
        w, h = row["size"]
        require(type(w) is type(h) is int and min(w, h) > 0 and w*h <= 48_000_000)
        tickets.add(row["ticket"])
        images.add(row["image"])
        row["masks"] = attached["masks"]
        for side, ref in enumerate(row["expressions"]):
            require(set(ref) == {"box", "text"} and isinstance(ref["text"], str) and ref["text"].strip())
            box = ref["box"]
            require(len(box) == 4 and all(type(t) in (int, float) and int(t) == t for t in box))
            ref["box"] = list(map(int, box))
            foreground(row, side)
        a, b = [r["box"] for r in row["expressions"]]
        require(a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])
        rows.append(row)
    return rows


def pixels(root, row):
    data = read_file(root/row["image"], row["sha256"], 64 << 20)
    with Image.open(BytesIO(data), formats=["JPEG"]) as original:
        require(list(original.size) == row["size"] and getattr(original, "n_frames", 1) == 1)
        # Strip EXIF, name, ICC and all extra metadata. No exif_transpose.
        return Image.frombytes("RGB", original.size, original.convert("RGB").tobytes())


def overlay(row, side):
    image = Image.new("RGBA", tuple(row["size"]), (0, 0, 0, 0))
    image.paste((35, 210, 196, 96), mask=Image.fromarray(foreground(row, side)*255))
    x, y, r, b = row["expressions"][side]["box"]
    ImageDraw.Draw(image).rectangle((x, y, r-1, b-1), outline=(255, 190, 37, 255), width=1)
    return image


def png(image):
    data = BytesIO()
    image.save(data, format="PNG")
    return "data:image/png;base64," + b64encode(data.getvalue()).decode("ascii")


def locate(index, n):
    """Preserve the sealed order in every pass, separating sibling descriptions."""
    wave, ticket = divmod(index, n)
    return ticket, wave % 2, STAGES[wave//2]


@dataclass(frozen=True)
class Entry:
    label: str
    reason: str = "as_marked"
    x: int | None = None
    y: int | None = None


class Review:
    """One private reviewer per immutable workspace. No access to another review."""
    def __init__(self, rows, state, reviewer, *, resume=False, readonly=False):
        require(reviewer in ("A", "B") and len(rows) == N and N > 0)
        require(state.name not in ("", "..") and ".." not in state.parts
                and not any(p.is_symlink() for p in (state, *state.parents)))
        self.rows = rows
        self.reviewer = reviewer
        self.total = len(rows)*6
        self.history = []
        self.header = fingerprint([PROTOCOL, QUEUE, MASKS, N, reviewer, sha256(Path(__file__).read_bytes()).hexdigest()])
        self.head = self.header
        db = state/"decisions.sqlite3"
        if not resume:
            require(not readonly)
            state.mkdir(mode=0o700, exist_ok=False)
            fd = os.open(db, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(fd)
        require(state.is_dir() and db.is_file() and not db.is_symlink())
        if os.name == "posix":
            for p in (state, db):
                require(p.stat().st_uid == os.geteuid() and not p.stat().st_mode & 0o077)
        mode = "ro" if readonly else "rw"
        self.db = sqlite3.connect(db.resolve().as_uri()+"?mode="+mode, uri=True, check_same_thread=False)
        try:
            if not readonly:
                self.db.execute("PRAGMA synchronous=FULL")
            if not resume:
                with self.db:
                    self.db.execute("CREATE TABLE header (value TEXT NOT NULL)")
                    self.db.execute("INSERT INTO header VALUES(?)", (self.header,))
                    self.db.execute("CREATE TABLE decisions (seq INTEGER PRIMARY KEY, ticket TEXT, side INTEGER,"
                                    "stage TEXT, label TEXT, reason TEXT, x INTEGER, y INTEGER, digest TEXT,"
                                    "UNIQUE(ticket,side,stage))")
            require(self.db.execute("SELECT value FROM header").fetchall() == [(self.header,)])
            require(self.db.execute("PRAGMA quick_check").fetchall() == [("ok",)])
            for seq, ticket, side, stage, label, reason, x, y, stored in self.db.execute(
                    "SELECT * FROM decisions ORDER BY seq"):
                entry = Entry(label, reason, x, y)
                row = self._record(entry)
                require((seq, ticket, side, stage, label, reason, x, y, stored) == row)
                self.history.append(entry)
                self.head = stored
        except BaseException:
            self.db.close()
            raise

    def close(self):
        self.db.close()

    def current(self):
        require(len(self.history) < self.total)
        i, side, stage = locate(len(self.history), len(self.rows))
        return self.rows[i], side, stage

    def previous(self, stage):
        n = len(self.rows)
        i = STAGES.index(stage)*2*n + len(self.history) % (2*n)
        return self.history[i]

    def _record(self, entry):
        row, side, stage = self.current()
        require(entry.label in OPTIONS[stage] and entry.reason in REASONS)
        if stage != "alignment" or entry.label == "accept":
            require(entry.reason == "as_marked")
        if entry.label == "unique":
            w, h = row["size"]
            require(type(entry.x) is type(entry.y) is int and 0 <= entry.x < w and 0 <= entry.y < h)
        else:
            require(entry.x is None and entry.y is None)
        if entry.label == "accept":
            require(self.previous("identify").label == "unique")
        fields = (len(self.history), row["ticket"], side, stage, entry.label, entry.reason, entry.x, entry.y)
        return (*fields, fingerprint([self.head, *fields]))

    def save(self, entry):
        record = self._record(entry)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            last = self.db.execute("SELECT seq, digest FROM decisions ORDER BY seq DESC LIMIT 1").fetchone()
            require(last == ((len(self.history)-1, self.head) if self.history else None))
            self.db.execute("INSERT INTO decisions VALUES(?,?,?,?,?,?,?,?,?)", record)
        self.history.append(entry)
        self.head = record[-1]

    def totals(self):
        return dict(decisions=len(self.history), expected=self.total, complete=len(self.history)==self.total,
                    protocol=PROTOCOL, digest=self.head)


def agreement(a, b):
    """Custodian-only comparison. Never issue eligibility or start a study."""
    require(a.reviewer == "A" and b.reviewer == "B" and a.total == b.total == len(a.history) == len(b.history))
    n = len(a.rows)
    different = Counter()
    categories = {"A": Counter(), "B": Counter()}
    flags = set()
    called = Counter()
    for j, (left, right) in enumerate(zip(a.history, b.history, strict=True)):
        ticket, side, stage = locate(j, n)
        require(a.rows[ticket]["ticket"] == b.rows[ticket]["ticket"])
        if left.label != right.label:
            different[stage] += 1
            flags.add(ticket)
        if stage == "alignment":
            categories["A"][left.label] += 1
            categories["B"][right.label] += 1
            if left.label != "accept" or right.label != "accept":
                flags.add(ticket)
            for user, final in ((a, left), (b, right)):
                if final.label == "accept":
                    mark = user.history[j-2*n]
                    if not foreground(a.rows[ticket], side)[mark.y, mark.x]:
                        called["accepted_point_outside_mask"] += 1
                        flags.add(ticket)
    return dict(tickets=n, targets=2*n, label_disagreements={k: different[k] for k in STAGES},
                dispositions={k: {v: t[v] for v in OPTIONS["alignment"]} for k, t in categories.items()},
                accepted_point_outside_mask=called["accepted_point_outside_mask"],
                tickets_requiring_review=len(flags), scoring_cleared=False, training_cleared=False)


STYLE = """
*{box-sizing:border-box}
:root{color-scheme:dark;--fg:#e9eef4;--sub:#b1c1cf;--ink:#101722;--hi:#70e5ca}
body{margin:0;background:#0d131d;font:16px/1.45 system-ui,sans-serif;color:var(--fg)}
main{max-width:1400px;margin:auto;padding:18px 3vw}
header,.bar,footer{display:flex;align-items:center;justify-content:space-between;gap:15px;flex-wrap:wrap}
header{font-size:.86rem;letter-spacing:.02em;color:var(--sub)}
strong{color:var(--hi)} small,p{color:var(--sub)}
progress{width:100%;accent-color:var(--hi);height:6px;margin:14px 0 10px}
h1{font-size:clamp(1.6rem,3vw,2.4rem);line-height:1.2;overflow-wrap:anywhere;margin:12px 0 18px}
.wrap{display:grid;grid-template-columns:minmax(0,1.7fr) minmax(300px,1fr);gap:24px;align-items:start}
.single{max-width:680px;margin:5vh auto}.panel{background:#151f2d;border:1px solid #334358;border-radius:14px;padding:18px}
button,select,input{font:inherit}button,select,.opt,input[type=password]{padding:11px 15px;border-radius:9px;
border:1px solid #44586e;background:#1e2b3c;color:var(--fg)}
button,.opt,select{cursor:pointer}button:focus-visible,input:focus-visible,.opt:focus-within{outline:3px solid #ffc85c}
.opt{display:flex;align-items:center;gap:10px;margin:8px 0}.opt:hover{border-color:var(--hi)}
.opt:has(:checked){background:#114c49;border-color:var(--hi)}.opt:has(:disabled){opacity:.45;cursor:default}
.opt input{accent-color:var(--hi);margin:0}kbd{font:13px monospace;color:var(--sub);margin-left:auto}
button[type=submit]{color:#062620;background:var(--hi);font-weight:700;margin-top:14px;width:100%}
button:disabled{opacity:.4;cursor:default}select{margin-top:6px;width:100%}
.viewer{overflow:auto;background:#090d14;border:1px solid #344356;border-radius:12px;max-height:68vh}
.scene{position:relative;margin:auto;width:100%}.scene.zoom{width:200%}
.scene img{display:block;width:100%;height:auto;user-select:none}.scene .marks{position:absolute;inset:0;pointer-events:none}
.scene img[hidden],.pin[hidden]{display:none}.pin{position:absolute;pointer-events:none;width:15px;height:15px;
transform:translate(-50%,-50%);border:2px solid white;border-radius:50%;box-shadow:0 0 0 2px black}
#photo.pick{cursor:crosshair}.bar{padding:8px 0}.bar button{padding:7px 13px}
footer{padding-top:12px;font-size:.85rem;color:var(--sub)}p{margin:.4rem 0 .9rem}
@media(max-width:790px){.wrap{grid-template-columns:1fr}.viewer{max-height:54vh}.single{margin:1rem auto}}
"""
SCRIPT = """
const form=document.querySelector('#decision');
if(form) {
  const el=id=>document.getElementById(id), choices=[...document.querySelectorAll('input[name=label]')];
  const current=()=>choices.find(x=>x.checked)?.value;
  const refresh=()=>{
    const selected=current(), unique=selected==='unique';
    if(!unique){el('x').value=''; el('y').value=''; if(el('pin')&&el('photo')?.classList.contains('pick'))el('pin').hidden=true}
    if(el('reason')){el('reason').disabled=selected==='accept';if(el('reason').disabled)el('reason').value='as_marked'}
    el('save').disabled=!selected || (unique && !el('x').value);
  };
  for(const option of choices)option.onchange=refresh;
  if(el('photo')?.classList.contains('pick')){
    el('photo').onclick=ev=>{
      const rect=ev.currentTarget.getBoundingClientRect();
      const px=Math.floor((ev.clientX-rect.left)*ev.currentTarget.naturalWidth/rect.width);
      const py=Math.floor((ev.clientY-rect.top)*ev.currentTarget.naturalHeight/rect.height);
      if(px<0||py<0||px>=ev.currentTarget.naturalWidth||py>=ev.currentTarget.naturalHeight)return;
      el('x').value=px;el('y').value=py;
      el('pin').style.left=((px+0.5)*100/ev.currentTarget.naturalWidth)+'%';
      el('pin').style.top=((py+0.5)*100/ev.currentTarget.naturalHeight)+'%';el('pin').hidden=false;
      choices[0].checked=true;refresh();
    };
  }
  if(el('zoom'))el('zoom').onclick=()=>{el('zoom').textContent=el('scene').classList.toggle('zoom')?'Fit image':'Zoom 2×'};
  if(el('toggle'))el('toggle').onclick=()=>{const box=el('marks');box.hidden=!box.hidden;
    el('toggle').textContent=box.hidden?'Show reference':'Hide reference'};
  document.onkeydown=ev=>{
    if(ev.repeat||ev.altKey||ev.metaKey||ev.ctrlKey||ev.target.tagName==='SELECT')return;
    if(/^[1-5]$/.test(ev.key)){ev.preventDefault();choices[Number(ev.key)-1]?.click()}
    if(ev.key==='z')el('zoom')?.click();
    if(ev.key==='v')el('toggle')?.click();
    if(ev.key==='Enter'&&ev.target.tagName!=='BUTTON'){ev.preventDefault();if(!el('save').disabled)form.requestSubmit()}
  };
  form.onsubmit=()=>{el('save').disabled=true};
  window.addEventListener('pageshow',ev=>{if(ev.persisted)location.replace('/')});
  refresh();
}
"""
LABELS = dict(neither="Neither cue", fine="Fine attribute only", location="Coarse location only",
              both="Both cues", unique="One object · click it", multiple="Multiple plausible objects",
              unidentifiable="Cannot identify", invalid="Invalid description or image",
              accept="Accept reference", mismatch="Wrong object, box or mask")
TITLES = ("Describe the wording", "Locate without annotations", "Check the reference")
HELP = (
    "Fine attributes include color, clothing, material or markings. Coarse location includes side, "
    "position or a spatial relation. Judge the wording alone.",
    "Click inside the one object you would choose. If several fit or you cannot tell, "
    "choose the corresponding label. Nothing is preselected.",
    "Compare your initial choice with the yellow box and teal mask. Toggle the overlay to inspect edges. "
    "Accept only a unique referent with a correctly aligned box and mask."
)


def page(body, nonce):
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<meta name="referrer" content="same-origin"><title>Private review</title>'
            f'<style nonce="{nonce}">{STYLE}</style></head><body><main>{body}</main>'
            f'<script nonce="{nonce}">{SCRIPT}</script></body></html>').encode()


def render(review, images, step):
    index, total = len(review.history), review.total
    if index == total:
        return '<div class="single panel"><strong>All decisions saved</strong><p>Close this window.</p></div>'
    row, side, stage = review.current()
    n = len(review.rows)
    i, wave = index % n, index // n
    ticket = fingerprint(["display", row["ticket"]])[:12]
    title = TITLES[wave//2]
    expression = escape(row["expressions"][side]["text"])
    head = (f'<header><strong>PRIVATE REVIEW &nbsp; / &nbsp; {title}</strong>'
            f'<span>Pass {wave+1} of 6 · {i+1:,} of {n:,}</span><span>Ticket {ticket}</span></header>'
            f'<progress value="{index}" max="{total}"></progress>')
    image_box = previous = detail = ""
    first = None
    if stage != "language":
        image = pixels(images, row)
        marks, toggle, pin = "", "", '<span id="pin" class="pin" hidden></span>'
        if stage == "alignment":
            first = review.previous("identify")
            marks = f'<img class="marks" id="marks" alt="Reference box and mask" src="{png(overlay(row, side))}">'
            toggle = '<button type="button" id="toggle">Hide reference</button>'
            if first.label == "unique":
                x, y = (first.x+.5)*100/image.width, (first.y+.5)*100/image.height
                # SVG coordinates avoid inline style attributes under a strict CSP.
                pin = (f'<svg class="marks" width="100%" height="100%" aria-label="Your original click">'
                       f'<circle cx="{x}%" cy="{y}%" r="8" stroke="black" stroke-width="4" fill="none"/>'
                       f'<circle cx="{x}%" cy="{y}%" r="8" stroke="white" stroke-width="2" fill="none"/></svg>')
            wording = "One object marked" if first.label == "unique" else LABELS[first.label]
            previous = f'<p>Your first decision · <strong>{wording}</strong></p>'
            detail = ('<label>Reason for concern<select name="reason" id="reason">'
                      + ''.join(f'<option value="{v}">{v.replace("_"," ").capitalize()}</option>' for v in REASONS)
                      + '</select></label>')
        pick = "pick" if stage == "identify" else ""
        image_box = (f'<section><div class="viewer"><div id="scene" class="scene">'
                     f'<img class="{pick}" draggable="false" alt="Unrotated scene" id="photo" src="{png(image)}">'
                     f'{marks}{pin}</div></div><div class="bar"><button id="zoom" type="button">Zoom 2×</button>'
                     f'{toggle}<small>Stored orientation</small></div></section>')
    buttons = []
    for pos, value in enumerate(OPTIONS[stage], 1):
        disabled = " disabled" if value == "accept" and first.label != "unique" else ""
        buttons.append(f'<label class="opt"><input type="radio" name="label" value="{value}" required{disabled}>'
                       f'{LABELS[value]}<kbd>{pos}</kbd></label>')
    style = "wrap" if image_box else "single"
    return (head + f'<form id="decision" method="post" action="/save" autocomplete="off">'
            f'<input name="step" type="hidden" value="{step}"><input name="x" id="x" type="hidden">'
            f'<input name="y" id="y" type="hidden"><div class="{style}">{image_box}'
            f'<section class="panel"><h1 dir="auto">{expression}</h1><p>{HELP[wave//2]}</p>{previous}'
            f'{"".join(buttons)}{detail}<button type="submit" id="save" disabled>Save and continue · Enter</button>'
            f'<footer><span>{index:,} saved · no edits after saving</span><span>Keys 1–5 · Z zoom · V overlay</span>'
            '</footer></section></div></form>')


class App:
    """Single-seat capability, expiring on restart. No paths, votes or IDs in URLs."""
    def __init__(self, review, images, port):
        self.review, self.images = review, images
        self.host = f"{LOOPBACK}:{port}"
        self.cookie = f"review{port}"
        self.unlock = secrets.token_urlsafe(18)
        self.session = secrets.token_urlsafe(32)
        self.step = secrets.token_urlsafe(24)
        self.lock = Lock()

    def request(self, method, path, headers, data=b""):
        # Caller serializes requests. Always render from current committed state.
        require(headers.get("Host") == self.host and path in ("/", "/unlock", "/save"))
        cookie = SimpleCookie()
        cookie.load(headers.get("Cookie", ""))
        valid = self.cookie in cookie and secrets.compare_digest(cookie[self.cookie].value, self.session)
        if method == "GET":
            require(path == "/" and not data)
            if valid:
                return 200, render(self.review, self.images, self.step), {}
            return 200, ('<section class="single panel"><h1>Private review</h1>'
                         '<form method="post" action="/unlock" autocomplete="off">'
                         '<label>Local access code <input type="password" name="code" required></label>'
                         '<button type="submit">Unlock</button></form></section>'), {}
        require(method == "POST" and headers.get("Origin") == "http://"+self.host
                and headers.get("Content-Type") == "application/x-www-form-urlencoded" and len(data) <= 512)
        form = _unique(parse_qsl(data.decode("ascii"), strict_parsing=True, keep_blank_values=True, max_num_fields=5))
        extra = {"Location": "/"}
        if path == "/unlock":
            require(set(form) == {"code"} and secrets.compare_digest(form["code"], self.unlock))
            extra["Set-Cookie"] = f"{self.cookie}={self.session}; HttpOnly; SameSite=Strict; Path=/"
        else:
            require(valid and path == "/save" and set(form) in
                    ({"step","label","x","y"}, {"step","label","x","y","reason"}))
            require(secrets.compare_digest(form["step"], self.step))
            point = []
            for field in ("x", "y"):
                require(re.fullmatch("[0-9]{0,6}", form[field]))
                point.append(int(form[field]) if form[field] else None)
            self.review.save(Entry(form["label"], form.get("reason","as_marked"), *point))
            self.step = secrets.token_urlsafe(24)
        return 303, "", extra


def handler(app):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(20)

        def log_message(self, *args):
            pass

        def send_error(self, code, *args, **kwargs):
            self.send_response(code)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def respond(self):
            nonce = secrets.token_urlsafe(18)
            try:
                require(self.client_address[0] == LOOPBACK and "Transfer-Encoding" not in self.headers
                        and all(len(self.headers.get_all(k, [])) <= 1 for k in
                                ("Host","Cookie","Origin","Content-Length","Content-Type")))
                length = int(self.headers.get("Content-Length", "0"))
                require(0 <= length <= 512)
                with app.lock:
                    status, body, extra = app.request(self.command, self.path, self.headers,
                                                      self.rfile.read(length) if length else b"")
            except Exception:
                status, body, extra = 409, '<p>Request rejected. Reload the current item. Contact the custodian if it persists.</p><a href="/">Reload</a>', {}
            content = page(body, nonce) if body else b""
            self.send_response(status)
            for k, v in extra.items():
                self.send_header(k, v)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store, private")
            self.send_header("Referrer-Policy", "same-origin")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Content-Security-Policy",
                             f"default-src 'none'; img-src data:; style-src 'nonce-{nonce}'; "
                             f"script-src 'nonce-{nonce}'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
            self.end_headers()
            self.wfile.write(content)

        do_GET = do_POST = respond
    return Handler


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("queue","masks"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--reviewer", choices=("A","B"))
    parser.add_argument("--port", type=int, default=8740)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--serve", action="store_true")
    mode.add_argument("--agreement", nargs=2, type=Path, metavar=("STATE_A","STATE_B"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.serve:
        require(args.images and args.state and args.reviewer and 1024 <= args.port <= 65535)
        for src in (args.images, args.queue, args.masks):
            a, b = args.state.resolve(), src.resolve()
            require(not a.is_relative_to(b) and not b.is_relative_to(a))
    elif args.agreement:
        require(not args.resume and not args.state and not args.reviewer and not args.images)
    else:
        require(args.images and not args.state and not args.reviewer and not args.resume)
    _decoder()  # Verify the native dependency before opening either private stream.
    rows = load_panel(args.queue, args.masks)
    if args.agreement:
        with (closing(Review(rows, args.agreement[0], "A", resume=True, readonly=True)) as a,
              closing(Review(rows, args.agreement[1], "B", resume=True, readonly=True)) as b):
            print(json.dumps(agreement(a, b), sort_keys=True))
        return
    if args.check:
        for row in rows:
            pixels(args.images, row)
        print(json.dumps(dict(tickets=len(rows), masks=2*len(rows), checks_passed=True,
                              scoring_cleared=False, training_cleared=False)))
        return
    # No unattended startup, remote bind, file service or administrative route.
    require(sys.stderr.isatty())
    with closing(Review(rows, args.state, args.reviewer, resume=args.resume)) as review:
        app = App(review, args.images, args.port)
        with ThreadingHTTPServer((LOOPBACK, args.port), handler(app)) as server:
            print(f"Open http://{app.host}/ in a private browser. Local access code {app.unlock}",
                  file=sys.stderr, flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
        print(json.dumps(review.totals(), sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        raise SystemExit("Review stopped. Check the private inputs, dependencies and workspace.") from None
