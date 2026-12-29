"""Synthetic four-rank RefCOCO receipts. No model, photos or network."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from tools import report_refcoco_budgets as b


def _hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _put(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data, sort_keys=True))


def _get(path):
    return json.loads(path.read_text())


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest(tmp_path):
    root = tmp_path/"input"
    root.mkdir()
    rows = []
    for i, (l, r) in enumerate(((31, 96), (31, 31), (32, 95), (96, 100), (32, 96))):
        refs = []
        for j in range(6 if i == 0 else 2):
            refs.append(dict(box=[256-r, 0, 256, r] if j % 2 else [0, 0, l, l],
                             ref_id=2*i+j % 2, ann_id=2*i+j % 2, sent_id=10*i+j, text=f"private phrase {j}"))
        rows.append(dict(size=[256, 256], image_id=i+1000, sha256=f"{i+50:064x}", split="development",
                         expressions=refs, pairs=[[j, j+1] for j in range(0, len(refs), 2)]))
    path = root/"development.jsonl"
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))
    _put(root/"audit.json", dict(splits={"development": dict(images=5, pairs=7, sha256=_digest(path))}))
    return root, rows


def _geo(boxes, chosen, sets):
    # Independent square-image fixture, inverse projection in original pixels.
    def count(box, sites):
        a, b0, x, y = box
        return sum(a <= (i % 37+.5)*256/37 < x and b0 <= (i//37+.5)*256/37 < y for i in sites)
    k = len(chosen)
    shared = len(set(sets[0]) & set(sets[1]))
    g = dict(valid_count=k, valid_grid_count=1369, padding_count=0, no_valid_sites=False, padding_fraction=0.,
             center_fraction=count([64, 64, 192, 192], chosen)/k, jaccard=shared/(2*k-shared),
             set_changed=shared != k, order_changed=sets[0] != sets[1], turnover_fraction=(k-shared)/k)
    for target, prefix in zip(boxes, ("target_", "donor_"), strict=True):
        n, m = count(target, chosen), count(target, range(1369))
        area = target[3]**2/65536
        g.update({prefix+key: val for key, val in dict(
            count=n, grid_count=m, area_fraction=area, reachable=bool(m), fraction=n/k,
            valid_fraction=n/k, area_excess=n/k-area, grid_excess=n/k-m/1369).items()})
    g.update(hit=bool(g["target_count"]), target_minus_donor=(g["target_count"]-g["donor_count"])/k)
    return g


def _pair(i, row, arm, k, drift):
    boxes = [r["box"] for r in row["expressions"][:2]]
    sets = [[y*37+x+off for y in range(0, 37, 2) for x in range(0, 36, 2)][:k]
            for off in (0, int(arm in "CDX"))]
    sides = []
    for j in range(2):
        stats, geo = {}, {}
        for c, name in enumerate(b.CONDITIONS):
            # i0 has three pairs. It should contribute exactly 1/5 of the mean.
            hit = arm in "CD" and ((k == 16 and i == 0 and c == 0)
                                   or (k == 72 and i == 1 and c == 1))
            if arm == "D" and j == 1:
                hit = False
            if drift and c == 4:
                hit = True
            stats[name] = dict(correct=hit, valid=True, iou=.75 if hit else .25, bad_syntax=False,
                               at_limit=False, bad_extent=False, outside_image=False, margin_nats=1. if hit else -1.)
            if c < 2:
                geo[name] = _geo(boxes[j:]+boxes[:j], sets[j ^ c], sets)
        sides.append(dict(area_px=boxes[j][3]**2, sites=sets[j], metrics=stats, geometry=geo))
    return sides


def _run(root, rows, k, tags=("42-A", "42-C"), geometry=True, limit=None, drift=False, checkpoint="v1"):
    out = root.parent/f"scores{k}"
    ids = list(range(5))
    if limit is not None:
        ids = sorted(sorted(ids, key=lambda i: _hash(["refcoco-diagnostic-v1", rows[i]["sha256"]]))[:limit])
    donors = [1, 0, 3, 4, 2]
    pairs = sum(len(rows[i]["pairs"]) for i in ids)
    reg = dict(record_geometry=geometry, study="refcoco", mode="score", phase=None, world_size=4, split="development",
               limit=limit, images=len(ids), pairs=pairs, budget=k, audit=_digest(root/"audit.json"), teacher=_hash(8),
               update=128, batch_size=2, decoder="batched", prompt_width=128, tags=list(tags), code=_hash(9),
               checkpoints={t: _hash([t, checkpoint]) for t in tags}, specs={t: _hash(t) for t in tags},
               panel=_hash([[i, rows[i]["sha256"], donors[i], rows[i]["pairs"]] for i in ids]))
    _put(out/"registration.json", reg)
    means = {}
    for tag in tags:
        images = {i: [] for i in ids}
        for rank in range(4):
            tasks = [(i, j) for i in ids[rank::4] for j in range(len(rows[i]["pairs"]))]
            for j in range(0, len(tasks), 2):
                work = tasks[j:j+2]
                path = out/tag/f"rank-{rank}"/f"batch-{j//2:06d}.json"
                binding = _hash([reg, tag, rank, j//2, work])
                payload, values = [], []
                for i, _ in work:
                    pair = _pair(i, rows[i], tag[-1], k, drift)
                    payload.append(pair)
                    mean = [[sum(r["metrics"][c][m] for r in pair)/2 for m in b.METRICS] for c in b.CONDITIONS]
                    images[i].append(mean)
                    values.append(mean)
                _put(path, dict(values=values, reuse=False, sha256=_hash([binding, values, False])))
                if geometry:
                    _put(path.with_suffix(".details"), dict(binding=binding, payload=payload, sha256=_hash([binding, payload])))
        scores = np.stack([np.mean(images[i], 0) for i in ids]).mean(0)
        means[tag] = {c: dict(zip(b.METRICS, v.tolist())) for c, v in zip(b.CONDITIONS, scores)}
    fields = {k: reg[k] for k in ("study", "split", "limit", "update", "budget", "checkpoints", "audit", "images", "pairs")}
    outcomes = 2*pairs*len(tags)*5
    _put(out/"report.json", dict(**fields, registration_sha256=_hash(reg), means=means, recipients=2*pairs,
                                 source_images=5, status="diagnostic", decodes=outcomes, outcomes=outcomes,
                                 invariant_copies=0, bootstrap=dict(unit="image", clusters=len(ids), draws=20000, seed=42)))
    return out


def _find(report, scope, name, metric="correct", stratum="all"):
    return next(x for x in report["contrasts"] if (x["scope"], x["contrast"], x["metric"], x["stratum"], x["seed"])
                == (scope, name, metric, stratum, 42))


def test_full_matrix_paired_differences_and_unequal_photo_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "DRAWS", 503)
    root, rows = _manifest(tmp_path)
    tags = [f"{s}-{a}" for a in "ACBDX" for s in (42, 43)]
    runs = [_run(root, rows, k, tags) for k in b.K]
    report = b.analyze(root, runs)
    assert not report["missing_cells"] and report["status"] == "partial diagnostic"  # tiny panel
    assert (report["scored_cells"], report["geometry_cells"]) == (30, 30)
    assert report["controls"] == {"cross_k_text_checked": 20, "image_only_swap_checked": 12}
    assert _find(report, "K16", "C-A")["estimate"] == 20
    assert _find(report, "K16", "D-B")["estimate"] == 10
    assert _find(report, "K16", "D-swap")["estimate"] == 10
    assert _find(report, "K32", "D-swap")["estimate"] == 0
    assert _find(report, "K16", "C-swap-order")["estimate"] == 20
    assert _find(report, "K16", "C-raster-swap")["estimate"] == 0
    assert _find(report, "K16", "C-A", "margin_nats")["estimate"] == pytest.approx(.4)
    assert _find(report, "K16", "C-swap", stratum="small")["estimate"] == 50
    assert _find(report, "K16", "C-X-swap")["estimate"] == 20
    for arm, weight in (("C", 1.), ("D", .5)):
        contrast = _find(report, "K16-K72", arm+"-swap")
        assert contrast["family_size"] == 4
        assert contrast["estimate"] == pytest.approx(40*weight)
        ids = np.random.default_rng(42).integers(5, size=(503, 5))
        boot = np.array([weight, weight, 0., 0., 0.])[ids].mean(1)
        expected = 100*np.quantile(boot, [.025, .975, .00625, .99375])
        np.testing.assert_allclose([contrast[x] for x in ("lo95", "hi95", "adj_lo", "adj_hi")], expected)
    assert [s["recipients"] for s in report["strata"]] == [14, 5, 3, 6]
    assert report == b.analyze(root, list(reversed(runs)))


def test_twenty_thousand_draws_and_legacy_partial_panel(tmp_path):
    root, rows = _manifest(tmp_path)
    run = _run(root, rows, 16, geometry=False)
    report = b.analyze(root, [run])
    c = _find(report, "K16", "C-swap")
    assert report["draws"] == 20000 and c["family_size"] == 12
    assert c["within_k_lo"] is not None and report["geometry_cells"] == 0
    assert c["adj_lo"] <= c["lo95"] <= c["hi95"] <= c["adj_hi"]
    assert len(report["missing_cells"]) == 22
    assert all(x["stratum"] == "all" and x["jaccard"] is None for x in report["cells"])
    assert not any(x["scope"] != "K16" for x in report["contrasts"])
    for flag in ("--require-complete", "--require-geometry"):
        with pytest.raises(ValueError):
            b.main(["--data-dir", str(root), "--runs", str(run), "--output", str(tmp_path/"unused"), flag])


def test_limited_panel_and_private_output(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "DRAWS", 80)
    root, rows = _manifest(tmp_path)
    run = _run(root, rows, 16, limit=4)
    dest = tmp_path/"output"
    cmd = ["--data-dir", str(root), "--runs", str(run), "--output", str(dest)]
    b.main(cmd)
    assert _get(dest/"report.json")["photos"] == 4
    assert (dest/"budgets.pdf").read_bytes().startswith(b"%PDF")
    assert (dest/"03-controls.png").read_bytes().startswith(b"\x89PNG")
    assert (dest/"04-coverage.png").is_file() and (dest/"contrasts.csv").is_file()
    for line in (dest/"SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        assert _digest(dest/name) == digest
    for p in dest.iterdir():
        raw = p.read_bytes()
        for secret in (str(root).encode(), b"private phrase", b"sent_id", b"image_id", b'"sites"', b'"box"'):
            assert secret not in raw
    assert all(type(v) in (int, float) and np.isfinite(v) for v in _get(dest/"wandb.json").values())
    with pytest.raises(ValueError):
        b.main(cmd)


@pytest.mark.parametrize("fault", [
    "missing_rank", "extra_rank", "missing_batch", "orphan", "binding", "wrong_update", "wrong_report",
    "altered_panel", "invariant_reuse", "manifest", "duplicate", "image_only", "missing_detail",
    "stale_detail", "order", "box", "site", "geometry", "score", "invalid_iou", "invalid_limit",
    "finite", "wrong_shape", "profile", "pathway", "condition", "duplicate_key", "changed_means",
])
def test_refuse_corrupt_receipts(tmp_path, fault):
    root, rows = _manifest(tmp_path)
    run = _run(root, rows, 16)
    rank = run/"42-C"/"rank-0"
    batch = rank/"batch-000000.json"
    side = batch.with_suffix(".details")
    if fault == "missing_rank":
        rank.rename(rank.with_name("old"))
    elif fault == "extra_rank":
        (rank.parent/"rank-4").mkdir()
    elif fault == "missing_batch":
        batch.unlink()
    elif fault == "orphan":
        _put(rank/"batch-999999.details", {})
    elif fault == "manifest":
        with (root/"development.jsonl").open("a") as f:
            f.write("\n")
    elif fault in ("wrong_update", "altered_panel", "profile", "pathway"):
        reg = _get(run/"registration.json")
        reg.update({"profile": {"mode": "profile"}, "pathway": {"study": "pathways"},
                    "wrong_update": {"update": 129}, "altered_panel": {"panel": "0"*64}}[fault])
        _put(run/"registration.json", reg)
    elif fault in ("wrong_report", "changed_means"):
        report = _get(run/"report.json")
        if fault == "wrong_report":
            report["pairs"] -= 1
        else:
            report["means"]["42-C"]["matched"]["correct"] += .01
        _put(run/"report.json", report)
    elif fault == "missing_detail":
        side.unlink()
    elif fault == "duplicate_key":
        batch.write_text('{"reuse":false,'+batch.read_text()[1:])
    elif fault in ("binding", "invariant_reuse", "wrong_shape", "finite", "invalid_iou", "invalid_limit"):
        values = _get(batch)
        if fault == "invariant_reuse":
            values["reuse"] = True
        if fault == "wrong_shape":
            values["values"].pop()
        if fault == "finite":
            values["values"][0][0][-1] = float("nan")
        if fault == "invalid_iou":
            values["values"][0][0][2] = .4999
        if fault == "invalid_limit":
            values["values"][0][0][3] = .25
        values["sha256"] = _hash(["0"*64 if fault == "binding" else _get(side)["binding"],
                                  values["values"], values["reuse"]])
        _put(batch, values)
    elif fault != "duplicate":
        if fault == "image_only":
            side = run/"42-A"/"rank-0"/side.name
        record = _get(side)
        pair = record["payload"][0]
        entry = pair[0]
        if fault == "stale_detail":
            record["binding"] = "0"*64
        elif fault == "order":
            pair.reverse()
        elif fault == "site":
            entry["sites"][1] = 1
        elif fault == "image_only":
            entry["sites"].reverse()
        elif fault == "geometry":
            entry["geometry"]["matched"]["donor_count"] += 1
        elif fault == "box":
            entry["area_px"] += 2
        elif fault == "condition":
            del entry["metrics"]["matched_raster"]
        elif fault == "score":
            entry["metrics"]["matched"]["margin_nats"] += 1.
        record["sha256"] = _hash([record["binding"], record["payload"]])
        _put(side, record)
    with pytest.raises(ValueError):
        b.analyze(root, [run, run] if fault == "duplicate" else [run])


@pytest.mark.parametrize("field", ["checkpoint", "text", "limit"])
def test_cross_budget_identity(tmp_path, field):
    root, rows = _manifest(tmp_path)
    base = _run(root, rows, 16)
    other = _run(root, rows, 72, drift=field == "text", limit=4 if field == "limit" else None,
                 checkpoint="v2" if field == "checkpoint" else "v1")
    with pytest.raises(ValueError, match={"checkpoint": "Checkpoint", "text": "Text-only", "limit": "incompatible"}[field]):
        b.analyze(root, [other, base])


def test_all_padding_and_rounded_letterbox():
    # 200x100 -> 518x259, centered with 129 top padding rows, 130 bottom.
    sites = list(range(0, 32, 2))
    g = b._geometry([200, 100], [0, 0, 100, 100], [100, 0, 200, 100], sites, 16, False)
    assert g["no_valid_sites"] and g["target_valid_fraction"] is None
    assert g["padding_fraction"] == 1 and g["jaccard"] == 1 and g["target_area_fraction"] == .5
    assert g["valid_grid_count"] == 37*19
    assert g["target_grid_count"] == 18*19 and g["donor_grid_count"] == 19*19
    # The middle center is exactly the start of the right-hand half.
    g = b._geometry([200, 100], [0, 0, 100, 100], [100, 0, 200, 100], [18*37+18], 0, True)
    assert not g["hit"] and g["donor_count"] == 1 and g["set_changed"]


def test_single_arm_no_fake_missing_contrasts(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "DRAWS", 15)
    root, rows = _manifest(tmp_path)
    report = b.analyze(root, [_run(root, rows, 72, tags=["43-C"], geometry=False)])
    assert {e["contrast"] for e in report["contrasts"]} == {"C-swap", "C-text", "C-order", "C-raster-swap", "C-swap-order"}
    assert all(e["seed"] == 43 for e in report["contrasts"])
    assert all(c["correct_count"] == 0 for c in report["cells"] if c["condition"] == "matched")
    assert all(c["correct_count"] == 2 for c in report["cells"] if c["condition"] == "swapped")


def test_partial_size_identified_only_when_all_contributing_pairs_resolvable(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "DRAWS", 55)
    root, rows = _manifest(tmp_path)
    # Make all mixed pairs small-or-medium. Add a second all-large photo.
    rows[0]["expressions"] = [dict(r, box=[220, 0, 256, 36]) if j % 2 else r
                              for j, r in enumerate(rows[0]["expressions"])]
    rows[4]["expressions"][0]["box"] = [0, 0, 96, 96]
    path = root/"development.jsonl"
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))
    audit = _get(root/"audit.json")
    audit["splits"]["development"]["sha256"] = _digest(path)
    _put(root/"audit.json", audit)
    result = b.analyze(root, [_run(root, rows, 16, geometry=False)])
    assert {row["stratum"] for row in result["cells"]} == {"all", "large"}
    assert _find(result, "K16", "C-swap", stratum="large")["photos"] == 2


def test_wrong_bootstrap_unit_rejected(tmp_path):
    root, rows = _manifest(tmp_path)
    run = _run(root, rows, 72)
    detail = _get(run/"report.json")
    detail["bootstrap"]["unit"] = "recipient"
    _put(run/"report.json", detail)
    with pytest.raises(ValueError):
        b.analyze(root, [run])


def test_interval_reference_full_draws():
    effects = np.random.default_rng(321).integers(-3, 4, size=(17, 4))/3
    draws = np.random.Generator(np.random.PCG64(42)).integers(17, size=(20000, 17))
    families = [4, 12, 4, 12]
    bounds = b._intervals(effects, families, 20000)
    for j, m in enumerate(families):
        oracle = np.quantile(effects[:, j][draws].mean(1), [.025, .975, .025/m, 1-.025/m, .00625, .99375])
        np.testing.assert_allclose(bounds[j], oracle, rtol=0, atol=2e-15)
