"""CPU-only K72 evaluation receipts from synthetic images and in-memory archives."""

from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from lookwhere import dense_budget, dense_budget_score, dense_credit_eval as ev
from lookwhere.dense_audit import digest


KEYS = [f"fixture-{i}" for i in range(8)]
SCENES = [f"scene-{i}" for i in range(8)]
ROOT = Path("evaluation")
DEVICE = torch.device("cpu")
ORIGINAL = [37*y+x for y in range(0, 37, 3) for x in range(0, 37, 3)][:72]
STEP = 18
PICK = ORIGINAL[STEP]
ALT = PICK + 1
VALID = 6 * 4 * 14**2


class _Image(BytesIO):
    def read_bytes(self):
        return self.getvalue()


def record(key):
    image, mask = _Image(), _Image()
    Image.new("RGB", (518, 518)).save(image, format="PNG")
    modes = np.zeros((37, 37), dtype=np.uint8)
    modes[:12:2, :4] = 1  # Six disjoint four-cell regions, background is void.
    Image.fromarray(modes.repeat(14, 0).repeat(14, 1)).save(mask, format="PNG")
    return SimpleNamespace(id=key, image=image, mask=mask)


class Model(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.seed = seed
        self.transfer = torch.nn.Module()
        self.transfer.heads = torch.nn.ModuleList([torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)])
        self.calls = 0

    def _scores(self, images, name):
        assert not self.training and not torch.is_grad_enabled()
        assert name == f"t2{self.seed}_d2" and images.shape == (1, 3, 518, 518)
        maps = torch.zeros(1, 4, 1369)
        maps[0, 0, ALT] = 4  # Maximum-map margin has the opposite sign.
        maps[0, 1, ALT], maps[0, 1, PICK] = .25, .5
        self.calls += 1
        return torch.zeros(1, 5, 768), maps

    def extract(self, images, prefix, sites):
        assert sites.shape == (1, 72)
        return torch.zeros(1, 72, 768)


def decision(i):
    exchange = ORIGINAL.copy()
    exchange[STEP] = ALT
    replay = exchange.copy()
    replay[-1] = 1368
    loss = [1., 1.25, .75] if i % 2 == 0 else [1., .75, 1.25]
    return dict(step=STEP, owner=1, skip=None, original=ORIGINAL, exchange=exchange, replay=replay,
                changed=1, slots=1, later_map=True, valid=VALID, loss=loss,
                fp64=loss if i < 2 else [1., 1.25, 1.25])


def archive(seed, blobs, monkeypatch):
    base = Path(f"personal/pr53-probe{seed}/budget-{seed}")
    cfg = dict(seed=seed, role="probe", mode="budget-replay", inference_batch=1,
               sparse_update=0, calibration_order=digest(KEYS))
    blobs[base / "run.json"] = json.dumps(cfg).encode()
    hashes = []
    for rank in range(4):
        rows = [dict(identity=digest(cfg), key=KEYS[i], rank=rank, probes=dict(soft72=decision(i)))
                for i in range(rank, 8, 4)]
        raw = b"".join(json.dumps(r).encode() + b"\n" for r in rows)
        blobs[base / f"probes-{rank}.jsonl"] = raw
        hashes.append(sha256(raw).hexdigest())
    scoring = dict(probes=hashes, metrics={"soft72/robust": ev._CONFIRMED[seed]})
    complete = dict(identity=digest(cfg), scoring_sha256=digest(scoring))
    blobs[base / "scoring.json"] = json.dumps(scoring).encode()
    raw = json.dumps(complete).encode()
    blobs[base / "complete.json"] = raw
    monkeypatch.setitem(ev._PROBE, seed, sha256(raw).hexdigest())
    return base


@pytest.fixture(scope="module")
def predictions():
    # Keep the real BudgetRequest selection, sparse feature path, PR #53
    # oracle and count conversion. Stub the two 150 x 518 x 518 logit buffers.
    blobs = {}

    @contextmanager
    def save(path, mode, **kwargs):
        assert mode == "xb" and path not in blobs
        stream = BytesIO()
        yield stream
        blobs[path] = stream.getvalue()

    class Endpoint:
        replays = 0

        def __call__(self, logits):
            assert logits.shape == (1, 150, 37, 37)
            return torch.zeros(1, 518, 518, dtype=torch.uint8)

    model, probe = Model(43), torch.nn.Linear(768, 150).requires_grad_(False)
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(ev._ORDER, 43, (digest(KEYS), digest(KEYS)))
        mp.setattr(ev, "open", save, raising=False)
        mp.setattr(dense_budget, "MaskEndpoint", lambda device, kind: Endpoint())
        mp.setattr(dense_budget_score, "dense_argmax", lambda *args: torch.zeros(1, 518, 518))
        mp.setattr(ev, "_archive", lambda *args: pytest.fail("Archive read during prediction"))
        evaluation = [record(k) for k in KEYS] + [SimpleNamespace(id="beyond-smoke")]
        for rank in range(4):
            ev.evaluation_rank(model, probe, evaluation, 43, ROOT, rank, DEVICE, smoke=True)
        assert model.calls == 16
    return blobs, ev.fingerprint(model.transfer.heads[1])


@pytest.fixture
def bundle(predictions, monkeypatch):
    blobs = predictions[0].copy()
    monkeypatch.setitem(ev._ORDER, 43, (digest(KEYS), digest(KEYS)))
    base = archive(43, blobs, monkeypatch)
    monkeypatch.setattr(Path, "read_bytes", lambda path: blobs[path])
    return blobs, base


def test_aligned_smoke_predictions_and_fixed_owner(bundle, predictions):
    blobs, _ = bundle
    rows = ev.load_evaluation(ROOT, KEYS, 43, smoke=True)
    assert set(rows) == {"sites", "margins", "signs", "intersection", "union",
                         "correct", "pixels", "hits", "targets"}
    assert rows["sites"].shape == (8, 72)
    assert rows["intersection"].shape == (8, 150)
    np.testing.assert_array_equal(rows["intersection"], rows["union"])
    assert (rows["pixels"] == VALID).all() and (rows["correct"] == VALID).all()
    assert (rows["targets"] == 6).all()
    # Two picks in the same component still count as a single hit.
    expected = sum(bool(set(range(37*y, 37*y+4)) & set(rows["sites"][0])) for y in range(0, 12, 2))
    assert (rows["hits"] == expected).all() and expected > 0
    assert rows["signs"].tolist() == [1, -1] + [0]*6
    assert rows["margins"].tolist() == [-.25, -.25] + [0.]*6

    report = ev.collect_evaluation(ROOT, KEYS + ["extra"], SCENES + ["extra"], 43, smoke=True)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["shards"] == [sha256(blobs[ROOT / f"evaluation-{r}.npz"]).hexdigest() for r in range(4)]
    assert report["head_sha256"] == predictions[1]
    m = report["metrics"]
    assert m["eval/miou_pct"] == m["eval/pixel_accuracy_pct"] == 100.
    assert m["eval/crowded_recall_pct"] == m["eval/small_recall_pct"] == 100 * expected / 6
    assert m["eval/confirmed"] == 2 and m["eval/replay_agreement_pct"] == 50
    assert m["eval/signed_margin"] == 0.
    assert m["eval/changed_sets"] == m["eval/changed_orders"] == 8


@pytest.mark.parametrize("field", ["rank", "ids", "seed", "smoke", "head", "readout",
                                   "sites", "scores", "correct", "pixels", "hits", "targets"])
def test_reject_mixed_or_invalid_shards(bundle, field):
    blobs, _ = bundle
    path = ROOT / "evaluation-2.npz"
    with np.load(BytesIO(blobs[path]), allow_pickle=False) as z:
        data = dict(z)
    if field == "sites":
        data[field][0, :2] = data[field][0, :2][::-1]
    elif field == "scores":
        data[field][0, 0, 1368] = 100.
    else:
        data[field] = dict(rank=1, ids=data["ids"][::-1], seed=42, smoke=False, head="a"*64,
                           readout="b"*64, correct=data["correct"] - 1, pixels=data["pixels"] - 1,
                           hits=np.full(2, 7), targets=np.zeros(2, dtype=int))[field]
    out = BytesIO()
    np.savez(out, **data)
    blobs[path] = out.getvalue()
    with pytest.raises(ValueError):
        ev.load_evaluation(ROOT, KEYS, 43, smoke=True)


@pytest.mark.parametrize("name", ["complete.json", "run.json", "scoring.json", "probes-3.jsonl"])
def test_reject_tampered_archive(bundle, name):
    blobs, base = bundle
    path = base / name
    blobs[path] = blobs[path].replace(b"probe", b"other") if name == "run.json" else (
        blobs[path].replace(b"robust", b"altered") if name == "scoring.json" else blobs[path] + b" ")
    with pytest.raises(ValueError, match="PR #53"):
        ev.load_evaluation(ROOT, KEYS, 43, smoke=True)


def test_reject_changed_panel_before_input_or_archive_access(bundle):
    for keys in (KEYS[::-1], KEYS[:-1], KEYS[:-1] + ["validation"]):
        with pytest.raises(ValueError, match="calibration"):
            ev.evaluation_rank(None, None, [SimpleNamespace(id=k) for k in keys], 43, ROOT, 0, DEVICE, smoke=True)
    with pytest.raises(ValueError, match="scenes"):
        ev.collect_evaluation(ROOT, KEYS, SCENES[:-1], 43, smoke=True)
    with pytest.raises(ValueError, match="calibration"):
        ev.load_evaluation(ROOT, KEYS, 43)


@pytest.mark.parametrize("bad", ["fallback", "label", "shape", "nonfinite"])
def test_reject_bad_live_outputs_before_scoring(bad):
    request = SimpleNamespace(endpoint=SimpleNamespace(replays=int(bad == "fallback")))

    def predict(*args):
        request.maps = np.zeros((4, 1369), dtype=np.float32)
        mask = torch.zeros(1, 518, 518, dtype=torch.uint8)
        if bad == "label":
            mask[0, 0, 0] = 150
        if bad == "nonfinite":
            request.maps[1, 0] = np.nan
        return np.array(ORIGINAL), mask, torch.ones(1, 71 if bad == "shape" else 72, 768)

    request.predict = predict
    with pytest.raises(ValueError, match="Invalid live"):
        ev._prediction(request, None, KEYS[0], False)
