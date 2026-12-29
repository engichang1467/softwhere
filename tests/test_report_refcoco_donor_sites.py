"""Private archive fixtures and independent whole-photo oracles. No images or checkpoints."""
from copy import deepcopy
from hashlib import sha256
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from tools import refcoco_decoder_dependence as dependence
from tools import report_refcoco_donor_sites as r
from tools.verify_refcoco_decoder import _fp


def save(path, value):
    path.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    raw = json.dumps(value, sort_keys=True).encode()
    path.write_bytes(raw)
    path.chmod(0o600)
    return sha256(raw).hexdigest()


def pred(ref, hit):
    return dict(tokens=[5 if hit else 4, 2], box=ref["box"] if hit else None, eos=[2, 2],
                correct=bool(hit), invalid=not hit, iou=float(hit), at_limit=False)


def make_panel(n=32, *, classes=True):
    rows, history, cats = [], {}, {}
    layout = [37*y+x for y in range(0, 37, 2) for x in range(0, 37, 2)][:72]
    for i in range(n):
        count = 2 if i == 0 else 1
        refs = [dict(box=[5*j, 0, 5*j+4, 4], ann_id=10*i+j, sent_id=10*i+j,
                     text=f"fixture {j}") for j in range(count*2)]
        cats.update({ref["ann_id"]: 1 for ref in refs})
        pairs = [[2*j, 2*j+1] for j in range(count)]
        rows.append(dict(image_id=i, sha256=f"{i:064x}", size=[30, 10], split="development",
                         pairs=pairs, expressions=refs))
        for tag in r.TAGS:
            for j, pair in enumerate(pairs):
                for s in (0, 1):
                    ref = refs[pair[s]]
                    previous = None
                    ids = layout
                    if tag.endswith("D"):
                        ids = layout[::-1] if s else layout
                        previous = {key: pred(ref, key == "matched" and (i+j) % 3 == 0)
                                    for key in r.REUSED}
                    history[tag, i, j, s] = (ids, previous)
    return r.Panel({}, rows, (np.arange(n)^1).tolist(), np.arange(n)//2, history,
                   cats if classes else None, {"panel": "9"*64})


def batch(panel, tag, tasks):
    result = []
    for i, j in tasks:
        for side in (0, 1):
            _, ref, _, extra = r.target_info(panel, i, j, side)
            ids, previous = panel.history[tag, i, j, side]
            other = panel.history[tag, i, j, 1-side][0]
            cells = {}
            for c in r.CELLS:
                native = c.removesuffix("_raster")
                if native == "sham":
                    native = "matched"
                hit = native in ("matched", "swapped") and (i+j) % 3 == 0
                observed = previous[native] if previous and native in previous else pred(ref, hit)
                cells[c] = dict(prediction=deepcopy(observed), true=-1., foil=-3.,
                                same_foil=None if extra is None else -3.)
            result.append(dict(key=[i, j, side], donor=panel.donors[i], layouts=_fp([ids, other]),
                               anchor=previous is not None and i//4 < 8 and j == 0, cells=cells))
    return result


def make_archive(root, panel, *, smoke=True, width=3, witness=None):
    root.mkdir(mode=0o700)
    overlap = None if smoke else {t: [_fp(batch(panel, t, [(rank, 0)])) for rank in range(4)]
                                  for t in r.TAGS}
    reg = r.registration(panel, smoke, width, {"fixture": "1"}, witness, overlap)
    save(root/"registration.json", reg)
    for tag in r.TAGS:
        (root/tag).mkdir(mode=0o700)
        for rank, shard in enumerate(r.plan(panel, smoke, width)):
            for n, tasks in enumerate(shard):
                path, key = r.paths(root, reg, tag, rank, n, tasks)
                rows = batch(panel, tag, tasks)
                save(path, dict(binding=key, rows=rows, sha256=_fp([key, rows])))
    seal, _ = r.summarize_archive(root, panel, reg)
    save(root/"complete.json", seal)
    return reg, seal


def test_full_report_private_uneven_and_receipt_drift(tmp_path, monkeypatch):
    panel = make_panel()
    root = tmp_path/"full"
    monkeypatch.setattr(dependence, "PHOTOS", 32)
    reg, seal = make_archive(root, panel, smoke=False, witness="a"*64)
    report = r.analyze(root, panel, _fp(reg))
    assert report["status"] == "diagnostic" and report["category_control_complete"]
    assert report["draws"] == 20000 and report["historical_D_two_seed_gate_passed"] is False
    assert report["smoke_overlap_verified"]
    assert seal["cells"]["42-D"]["anchors"] == 64
    b = report["fits"]["42-B"]
    assert b["recipients"] == 66 and b["photos"] == 32
    assert b["cells"]["matched"]["accuracy_pct"] == pytest.approx(100*10.5/32)
    assert b["cells"]["matched"]["margin_nats"] == 2.
    assert b["contrasts"]["recipient_site"]["accuracy_pct"]["estimate"] == 0
    assert b["contrasts"]["recipient_site"]["accuracy_pct"]["lo95"] is None
    assert b["same_category"]["original_same_category_pairs"] == 33
    assert b["same_category"]["margin_nats"]["wrong_swapped"] == 2.
    assert b["recipient_changes"]["image_own"] == {"repairs": 22, "harms": 0}
    serialized = json.dumps(report, allow_nan=False)
    for x in ("fixture ", "image_id", "ann_id", "tokens", "sent_id", str(tmp_path), "prediction"):
        assert x not in serialized
    with pytest.raises(ValueError, match="Registration"):
        r.analyze(root, panel, "b"*64)
    path = root/"42-D/rank-0/batch-000000.json"
    data = r.read(path)
    data["rows"][0]["cells"]["wrong_swapped"]["true"] -= 1.
    save(path, data)
    with pytest.raises(ValueError, match="checksum"):
        r.summarize_archive(root, panel, reg)
    data["sha256"] = _fp([data["binding"], data["rows"]])
    save(path, data)
    # A coherently rehashed file still differs from the full run seal.
    with pytest.raises(ValueError, match="Smoke/full mismatch"):
        r.analyze(root, panel, _fp(reg))


def test_same_archive_altered_outside_overlap_still_misses_seal(tmp_path, monkeypatch):
    panel = make_panel()
    root = tmp_path/"full"
    monkeypatch.setattr(dependence, "PHOTOS", 32)
    reg, _ = make_archive(root, panel, smoke=False, witness="a"*64)
    path = root/"42-D/rank-0/batch-000000.json"
    data = r.read(path)
    data["rows"][2]["cells"]["wrong_swapped"]["true"] -= 1.
    data["sha256"] = _fp([data["binding"], data["rows"]])
    save(path, data)
    with pytest.raises(ValueError, match="Unsealed"):
        r.analyze(root, panel, _fp(reg))


def test_active_support_ignores_tiny_cancellation_residue():
    n = 8
    cells = {k: np.zeros((n, 4)) for k in r.CELLS}
    order = np.arange(n).reshape(-1, 2)
    cells["matched"][:2, 0] = 10.
    cells["matched"][2:4, 0] = 1e-12
    cells["swapped"][4:6, 0] = 5e-13
    result = r.contrasts(cells, order, "42-D", draws=31)["interaction"]["accuracy_pct"]
    assert result["nonzero_clusters"] == 1
    assert result["lo95"] is result["hi95"] is result["adj_lo"] is result["adj_hi"] is None
    cells["swapped"][4:6, 0] = np.nextafter(1e-12, np.inf)
    result = r.contrasts(cells, order, "42-D", draws=31)["interaction"]["accuracy_pct"]
    assert result["nonzero_clusters"] == 2
    assert result["adj_lo"] is not None


def test_missing_category_smoke_and_private_cli(tmp_path, monkeypatch, capsys):
    panel = make_panel(classes=False)
    root = tmp_path/"smoke"
    reg, seal = make_archive(root, panel)
    report = r.analyze(root, panel, _fp(reg))
    assert report["draws"] == 0 and not report["category_control_complete"]
    assert report["fits"]["42-B"]["same_category"]["status"] == "missing"
    assert report["status"] == "smoke" and "contrasts" not in report["fits"]["43-D"]
    assert seal["cells"]["43-D"]["anchors"] == 8
    monkeypatch.setattr(r, "inputs", lambda _: panel)
    out = tmp_path/"summary.json"
    args = ["--root", str(root), "--output", str(out), "--registration-sha256", _fp(reg),
            "--data-dir", str(tmp_path/"data"), "--scores", str(tmp_path/"scores"),
            "--replay", str(tmp_path/"previous"), "--donor-replay", str(tmp_path/"donor")]
    monkeypatch.setattr(r.os, "umask", lambda *_: None)
    r.main(args)
    assert json.loads(out.read_text()) == report
    assert str(root) not in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        r.main(args)


def test_balanced_bootstrap_interactions_and_orientation():
    n, draws = 20, 269
    rng = np.random.default_rng(91)
    cells = {k: rng.random((n, 4)) for k in r.CELLS}
    order = rng.permutation(n).reshape(-1, 2)
    stats = r.contrasts(cells, order, "42-D", draws=draws)
    m, s, w, x = [cells[k][:, 0] for k in r.NATIVE[:4]]
    recipient, donor = m-s, w-x
    for name, vector in (("recipient_site", recipient), ("donor_site", donor[order].mean(1)),
                         ("interaction", (recipient-donor)[order].mean(1)),
                         ("image_paired", (s-x)[order].mean(1))):
        sampled = np.random.default_rng(42).integers(len(vector), size=(draws, len(vector)))
        dist = vector[sampled].mean(1)
        entry = stats[name]["accuracy_pct"]
        assert stats[name]["clusters"] == len(vector)
        assert entry["estimate"] == pytest.approx(vector.mean())
        assert [entry["lo95"], entry["hi95"]] == pytest.approx(np.quantile(dist, [.025, .975]))
        if name == "interaction":
            assert [entry["adj_lo"], entry["adj_hi"]] == pytest.approx(np.quantile(dist, [.00625, .99375]))
        else:
            assert "adj_lo" not in entry
    bad = order.copy()
    bad[0] = bad[1]
    with pytest.raises(ValueError):
        r.contrasts(cells, bad, "42-D", draws=1)


def test_category_selection_requires_pinned_exact_mapping(tmp_path):
    panel = make_panel(4)
    src = tmp_path/"classes.json"
    args = NS(categories=src, categories_sha256=None)
    payload = dict(schema="unc-development-categories-v1", audit_sha256="a"*64,
                   categories={str(k): v for k, v in panel.classes.items()})
    pin = save(src, payload)
    with pytest.raises(ValueError, match="Pin"):
        r.category_map(args, panel.rows, "a"*64)
    args.categories_sha256 = pin
    assert r.category_map(args, panel.rows, "a"*64) == panel.classes
    with pytest.raises(ValueError):
        r.category_map(args, panel.rows, "b"*64)
    row = panel.rows[0]
    assert r.category_foil(row, [0, 1], 0, panel.classes)["ann_id"] == 1
    panel.classes[1] = 2
    assert r.category_foil(row, [0, 1], 0, panel.classes)["ann_id"] == 2
    panel.classes[2] = panel.classes[3] = 3
    assert r.category_foil(row, [0, 1], 0, panel.classes) is None
    payload["categories"].pop("0")
    args.categories_sha256 = save(src, payload)
    with pytest.raises(ValueError, match="cover"):
        r.category_map(args, panel.rows, "a"*64)


@pytest.mark.parametrize("damage", ["direction", "donor", "layout", "anchor", "value", "missing",
                                    "sham", "historical", "eos", "inactive", "same", "logp"])
def test_resigned_bad_row_rejected(damage):
    panel = make_panel()
    tag = "42-B" if damage == "same" else "42-D"
    tasks = [(0, 0)]
    rows = batch(panel, tag, tasks)
    item = rows[0]
    cells = item["cells"]
    if damage == "direction":
        rows.reverse()
    elif damage == "donor":
        item["donor"] = 3
    elif damage == "layout":
        item["layouts"] = "a"*64
    elif damage == "anchor":
        item["anchor"] = False
    elif damage == "value":
        cells["blank"]["true"] = float("nan")
    elif damage == "missing":
        cells.pop("wrong_swapped")
    elif damage == "sham":
        cells["sham"]["true"] -= 1
    elif damage == "historical":
        cells["wrong_image"]["prediction"] = pred(panel.rows[0]["expressions"][0], True)
    elif damage == "eos":
        cells["blank"]["prediction"]["eos"] = None
    elif damage == "inactive":
        cells["blank"]["same_foil"] = None
    elif damage == "same":
        cells["wrong_swapped"]["true"] -= 1
    elif damage == "logp":
        cells["blank"]["foil"] = .01
    with pytest.raises(ValueError):
        r.validate_rows(panel, tag, tasks, rows, set(), set())
