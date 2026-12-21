"""Synthetic CPU-only tile receipts. No calibration archive or accelerator."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from lookwhere import dense_credit_eval, dense_tile_eval as ev
from lookwhere.dense_audit import digest
from lookwhere.dense_hybrid_latency import Request


KEYS = [f"private-image-{i}" for i in range(2019)]
SCENES = [f"private-scene-{i % 2010}" for i in range(2019)]
GRID = ev.grid(72)


class _PNG(BytesIO):
    def read_bytes(self):
        return self.getvalue()


def _records(targets):
    records = [SimpleNamespace(id=k) for k in KEYS]
    for r, n in zip(records[:8], targets, strict=True):
        r.image, r.mask = _PNG(), _PNG()
        Image.new("RGB", (518, 518)).save(r.image, format="PNG")
        mask = np.zeros(37**2, dtype=np.uint8)
        for site in GRID[:n]:
            mask[site-1:site+2] = 1
        raw = mask.reshape(37, 37).repeat(14, 0).repeat(14, 1)
        Image.fromarray(raw).save(r.mask, format="PNG")
    return records


def _components(targets):
    labels = np.full((2019, 37**2), -1, dtype=np.int16)
    for row, count in zip(labels, targets):
        for j, site in enumerate(GRID[:count]):
            row[site-1:site+2] = j
    return labels


class _Request:
    prepare = Request.prepare

    def __init__(self, seed=42):
        self.seed = seed
        self.dataset = ev.DenseDataset([], "ade")
        self.model = SimpleNamespace(transfer=SimpleNamespace(heads=[torch.nn.Identity()] * 2))
        self.probe = torch.nn.Identity()
        self.verified = []

    def predict(self, rgb, key, arm):
        assert not torch.is_grad_enabled()
        i = KEYS.index(key)
        picked = GRID.copy() if arm == "grid" else GRID + i % 2
        return picked, torch.full((1, 518, 518), i % 2, dtype=torch.uint8), torch.full((1, 72, 768), float(i))

    def verify(self, rgb, key, arm, ids, mask, features):
        assert key not in self.verified and not torch.is_grad_enabled()
        assert features[0, 0, 0] == KEYS.index(key)
        self.verified.append(key)


@pytest.fixture
def root(monkeypatch):
    for seed in (42, 43):
        monkeypatch.setitem(dense_credit_eval._ORDER, seed, (digest(KEYS), digest(KEYS[:8])))
    monkeypatch.setattr(ev, "component_grid", lambda *a: pytest.fail("Unexpected component access"))
    with TemporaryDirectory(dir=".") as directory:
        yield Path(directory)


def _smoke(root, monkeypatch, *, seed=42, arm="soft", targets=(0, 1, 2, 3, 4, 5, 6, 6)):
    records, request = _records(targets), _Request(seed)
    for rank in range(4):
        ev.evaluation_rank(request, records, seed, arm, root, rank, smoke=True)
    assert request.verified == [KEYS[i] for r in range(4) for i in range(r, 8, 4)]

    def authenticated(path, keys, scenes, actual):
        assert path == Path("personal") and keys == KEYS and seed == actual
        if scenes != SCENES:
            raise ValueError("Changed scene order")
        return _components(targets)

    monkeypatch.setattr(ev, "component_grid", authenticated)
    return records


@pytest.mark.parametrize("seed,arm", [(42 + i % 2, arm) for i, arm in enumerate(ev.ARMS)])
def test_exclusive_aligned_smoke_and_aggregate_proof(root, monkeypatch, seed, arm):
    records = _smoke(root, monkeypatch, seed=seed, arm=arm)
    rows, proof = ev.collect(root, KEYS, SCENES, seed, arm, smoke=True)
    assert set(rows) == {"intersection", "union", "correct", "pixels", "hits", "targets",
                         "sites", "masks", "features"}
    assert rows["intersection"].shape == rows["union"].shape == (8, 150)
    np.testing.assert_array_equal(rows["targets"], [0, 1, 2, 3, 4, 5, 6, 6])
    np.testing.assert_array_equal(rows["hits"], rows["targets"])
    np.testing.assert_array_equal(rows["pixels"], rows["targets"] * 3 * 14**2)
    np.testing.assert_array_equal(rows["correct"], rows["pixels"] * (np.arange(8) % 2 == 0))
    for i in range(8):
        np.testing.assert_array_equal(rows["sites"][i], GRID + (i % 2 if arm != "grid" else 0))
        assert rows["masks"][i] == sha256(bytes([i % 2]) * 518**2).hexdigest()
        assert rows["features"][i] == sha256(np.full((72, 768), i, dtype=np.float32)).hexdigest()
    assert rows["masks"].dtype == rows["features"].dtype == np.dtype("U64")
    assert set(proof) == {"metrics", "shards", "pixels", "correct", "head_sha256", "probe_sha256"}
    assert "private-" not in json.dumps(proof, allow_nan=False)
    m = proof["metrics"]
    assert all(type(v) in (int, float) for v in m.values())
    assert m["eval/verified"] == m["eval/images"] == m["eval/scenes"] == 8
    assert m["eval/miou_pct"] == pytest.approx(50 * 12 / 27)
    assert m["eval/pixel_accuracy_pct"] == pytest.approx(100 * 12 / 27)
    assert m["eval/small_targets"] == 24 and m["eval/crowded_targets"] == 12
    assert m["eval/small_recall_pct"] == m["eval/crowded_recall_pct"] == 100.
    for rank, stamp in enumerate(proof["shards"]):
        path = root / f"evaluation-{rank}.npz"
        assert path.stat().st_mode & 0o777 == 0o600
        assert sha256(path.read_bytes()).hexdigest() == stamp
    retry = _Request(seed)
    with pytest.raises(FileExistsError):
        ev.evaluation_rank(retry, records, seed, arm, root, 0, smoke=True)
    assert not retry.verified


def test_smoke_uses_complete_panel_and_omits_undefined_recall(root, monkeypatch):
    records = _smoke(root, monkeypatch, targets=[2] * 8)
    _, proof = ev.collect(root, KEYS, SCENES, 42, "soft", smoke=True)
    assert not any(k.endswith("recall_pct") for k in proof["metrics"])
    with pytest.raises(ValueError):
        ev.evaluation_rank(_Request(), records[:8], 42, "soft", root, 1, smoke=True)
    with pytest.raises(ValueError):
        ev.collect(root, KEYS[:-1] + ["new"], SCENES, 42, "soft", smoke=True)
    with pytest.raises(ValueError, match="scene order"):
        ev.collect(root, KEYS, SCENES[:-2] + SCENES[-2:][::-1], 42, "soft", smoke=True)
    with pytest.raises(ValueError):
        ev.collect(root, KEYS, SCENES, 42, "soft", smoke=False)
    with pytest.raises(ValueError):
        ev.collect(root, KEYS, SCENES, 42, "teacher", smoke=True)


def test_wrong_live_seed_or_rank_never_starts(root):
    request = _Request(43)
    records = _records([1] * 8)
    with pytest.raises(ValueError, match="selector seed"):
        ev.evaluation_rank(request, records, 42, "soft", root, 0, smoke=True)
    for rank in (True, -1, 4):
        with pytest.raises(ValueError, match="rank"):
            ev.evaluation_rank(request, records, 43, "teacher", root, rank, smoke=True)
    assert not request.verified and not list(root.iterdir())


def test_reject_unverified_row_before_writing(root, monkeypatch):
    request = _Request()
    monkeypatch.setattr(request, "verify", lambda *args: False)
    with pytest.raises(ValueError, match="prediction check"):
        ev.evaluation_rank(request, _records([1] * 8), 42, "teacher", root, 3, smoke=True)
    assert not list(root.iterdir())


def test_changed_shard_and_semantically_invalid_resealed_fields(root, monkeypatch):
    _smoke(root, monkeypatch)
    path = root / "evaluation-2.npz"
    with np.load(path, allow_pickle=False) as z:
        data = dict(z)
    broken = dict(data, features=np.full(2, "f" * 64))
    np.savez(path, **broken)
    with pytest.raises(ValueError, match="checksum"):
        ev.collect(root, KEYS, SCENES, 42, "soft", smoke=True)

    del data["checksum"]
    duplicate = data["sites"].copy()
    duplicate[0, 0] = duplicate[0, 1]
    outside = data["sites"].copy()
    outside[0, 0] -= 2  # Legal D2 site, outside its tile.
    for field, value in (
        ("ids", data["ids"][::-1]), ("seed", 43), ("rank", 3), ("arm", "teacher"),
        ("smoke", 1), ("head", "a" * 64), ("readout", "b" * 64),
        ("sites", duplicate), ("sites", outside), ("sites", data["sites"].astype(np.int32)),
        ("intersection", data["intersection"][:, :-1]), ("union", data["union"] + 1),
        ("pixels", data["pixels"] - 1), ("correct", data["correct"] - 1),
        ("hits", data["hits"] - 1), ("targets", data["targets"] + 1),
        ("masks", np.full(2, "x" * 64)),
    ):
        fields = {**data, field: np.asarray(value)}
        np.savez(path, checksum=ev._checksum(fields), **fields)
        with pytest.raises(ValueError):
            ev.collect(root, KEYS, SCENES, 42, "soft", smoke=True)


def test_full_uneven_shards_recompute_population(root, monkeypatch):
    targets = np.zeros(2019, dtype=np.int64)
    targets[:810] = 10
    targets[:389] += 1
    targets[810:1356] = 3
    targets[810:1298] += 1
    labels = _components(targets)
    monkeypatch.setattr(ev, "component_grid", lambda *args: labels)
    pixels = np.full(2019, 488_668_796 // 2019, dtype=np.int64)
    pixels[:488_668_796 % 2019] += 1
    for rank, n in enumerate((505, 505, 505, 504)):
        counts = np.zeros((n, 150), dtype=np.int64)
        counts[:, 0] = pixels[rank::4]
        hashes = np.full(n, "f" * 64)
        shard = dict(rank=rank, seed=43, arm="teacher", smoke=False, ids=KEYS[rank::4],
                     head="a" * 64, readout="b" * 64, masks=hashes, features=hashes,
                     sites=np.tile(GRID, (n, 1)), intersection=counts, union=counts,
                     correct=pixels[rank::4], pixels=pixels[rank::4],
                     hits=targets[rank::4], targets=targets[rank::4])
        fields = {k: np.asarray(v) for k, v in shard.items()}
        np.savez(root / f"evaluation-{rank}.npz", checksum=ev._checksum(fields), **fields)
    rows, proof = ev.collect(root, KEYS, SCENES, 43, "teacher")
    np.testing.assert_array_equal(rows["targets"], targets)
    assert proof["pixels"] == proof["correct"] == 488_668_796
    m = proof["metrics"]
    assert m["eval/images"] == 2019 and m["eval/scenes"] == 2010
    assert m["eval/crowded_hits"] == 8489 and m["eval/small_hits"] == 10615
    assert m["eval/miou_pct"] == 100.
    labels[0, GRID[0]] = -1
    with pytest.raises(ValueError, match="component counts"):
        ev.collect(root, KEYS, SCENES, 43, "teacher")
