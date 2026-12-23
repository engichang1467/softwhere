"""Synthetic PR57 shard pairing, global-step reconstruction and tamper checks."""

from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

from lookwhere import dense_retention_cache as cache
from lookwhere.dense_audit import digest, write_json
from lookwhere.dense_credit import BATCH, LOCAL, STEPS
from lookwhere.dense_credit_cache import rank_order
from lookwhere.dense_retention_anchors import summarize_anchors


@pytest.fixture(scope="module")
def train():
    return [SimpleNamespace(id=f"fit-{i:05}") for i in range(STEPS * BATCH)]


def _data(keys):
    # Six equal weights per occupied band are invariant to its keyed permutation.
    ids = np.array([int(k.split("-")[1]) for k in keys], dtype=np.int64)
    counts = np.where(ids < BATCH, 0, (ids // BATCH + ids // LOCAL + ids % 3) % 5 * 6)
    j = np.arange(72, dtype=np.int64)
    sites = j // 19 * 74 + (j % 19) * 2
    mass = (j[None, :] < counts[:, None]).astype(np.float32)
    return dict(anchor_sites=np.tile(sites, (len(keys), 1)),
                anchor_logp=np.full(mass.shape, -np.log(37**2), np.float32),
                anchor_mass=mass, shuffled_mass=mass.copy(), anchor_count=counts)


def _blocks(keys):
    return [_data(keys[i:i + LOCAL]) for i in range(0, len(keys), LOCAL)]


def _common(train, seed=42):
    return dict(study="pr57", seed=seed, steps=10, world_size=4, batch=BATCH,
                train_order=digest([r.id for r in train]), initial_sha256="a"*64)


def _write(root, train, common):
    for rank in range(4):
        keys = rank_order(train, rank, common["steps"])
        assert cache.save(root, rank, keys, common, _blocks(keys)) is None
    return dict(common=common, anchors=cache.finalize(root, train, common), shards=["pair"] * 4)


@pytest.mark.parametrize("seed", [42, 43])
def test_global_batches_and_smoke_peers(tmp_path, train, seed):
    common = _common(train, seed)
    decision = _write(tmp_path, train, common)
    receipt = decision["anchors"]
    n = common["steps"] * BATCH
    expected = _data([r.id for r in train[:n]])
    counts = expected["anchor_count"].reshape(-1, BATCH).sum(axis=1).tolist()
    assert receipt["counts"] == counts and counts[0] == 0 and len(set(counts)) > 2
    assert receipt["summary"] == summarize_anchors(expected)
    assert receipt["summary"]["components"] == sum(counts)
    assert not (tmp_path / "labels.json").exists()
    write_json(tmp_path / "labels.json", decision)
    assert "fit-" not in json.dumps(receipt)
    for rank in range(4):
        path = tmp_path / f"anchors-{rank}.npz"
        assert path.stat().st_mode & 0o077 == 0
        assert receipt["shards"][rank] == sha256(path.read_bytes()).hexdigest()
        keys = rank_order(train, rank, common["steps"])
        for proof in (decision, None):
            local = cache.load(tmp_path, rank, keys, common, proof)
            assert set(local) == set(expected)
            for key, a in expected.items():
                view = a.reshape(-1, 4, LOCAL, *a.shape[1:])[:, rank]
                np.testing.assert_array_equal(local[key], view.reshape(-1, *a.shape[1:]), strict=True)


def test_private_exclusive_and_exact_batches(tmp_path, train):
    common = _common(train)
    keys = rank_order(train, 2, common["steps"])
    blocks = _blocks(keys)
    bad = dict(blocks[0], original=np.zeros(LOCAL, np.int64))
    short = {k: a[:-1] for k, a in blocks[0].items()}
    long = {k: a[[*range(LOCAL), 0]] for k, a in blocks[1].items()}
    bad_dtype = dict(blocks[0], anchor_count=blocks[0]["anchor_count"].astype(np.int32))
    for attempt in (blocks[:-1], [bad, *blocks[1:]], [short, long, *blocks[2:]], [bad_dtype, *blocks[1:]]):
        with pytest.raises(ValueError):
            cache.save(tmp_path, 2, keys, common, attempt)
    for rank, ids in ((4, keys), (-1, keys), (True, keys), (2, keys[:-1]), (2, keys[:1] + keys[:-1])):
        with pytest.raises(ValueError):
            cache.save(tmp_path, rank, ids, common, blocks)
    assert not list(tmp_path.iterdir())
    cache.save(tmp_path, 2, keys, common, blocks)
    with pytest.raises(FileExistsError):
        cache.save(tmp_path, 2, keys, common, blocks)
    with pytest.raises(ValueError):
        cache.finalize(tmp_path, train, common)


def test_shard_pairing_and_missing_smoke_receipt(tmp_path, train):
    common = _common(train)
    decision = _write(tmp_path, train, common)
    keys = rank_order(train, 1, common["steps"])
    with pytest.raises(ValueError):
        cache.load(tmp_path, 1, keys, common, None)
    with pytest.raises(ValueError):
        cache.load(tmp_path, 1, keys[::-1], common, decision)
    for cfg in (dict(common, seed=43), dict(common, initial_sha256="b"*64)):
        with pytest.raises(ValueError):
            cache.load(tmp_path, 1, keys, cfg, dict(decision, common=cfg))
    write_json(tmp_path / "labels.json", dict(decision, common=dict(common, seed=43)))
    with pytest.raises(ValueError):
        cache.load(tmp_path, 1, keys, common, None)
    with pytest.raises(ValueError):
        cache.finalize(tmp_path, train[::-1], common)
    for bad in (None, {}, dict(decision["anchors"], shards=[None]*4),
                dict(decision["anchors"], counts=[0]*common["steps"])):
        with pytest.raises(ValueError):
            cache.load(tmp_path, 1, keys, common, dict(decision, anchors=bad))


def test_swapped_bytes_even_with_new_pin(tmp_path, train):
    common = _common(train)
    decision = _write(tmp_path, train, common)
    keys = rank_order(train, 0, common["steps"])
    first, second = [tmp_path / f"anchors-{r}.npz" for r in range(2)]
    first.write_bytes(second.read_bytes())
    with pytest.raises(ValueError, match="checksum"):
        cache.load(tmp_path, 0, keys, common, decision)
    pins = decision["anchors"]["shards"]
    pins[:2] = pins[1::-1]
    with pytest.raises(ValueError, match="rank"):
        cache.load(tmp_path, 0, rank_order(train, 1, common["steps"]), common, decision)
    with pytest.raises(ValueError):
        cache.finalize(tmp_path, train, common)
    first.unlink()
    first.symlink_to(second)
    with pytest.raises(ValueError, match="linked"):
        cache.load(tmp_path, 0, keys, common, decision)


def test_real_validator_rejects_owner_and_band_substitution(tmp_path, train):
    import torch
    from lookwhere.dense_retention_anchors import anchors

    common = dict(_common(train), steps=1)
    keys = rank_order(train, 0, 1)
    sites = _data(keys)["anchor_sites"]
    maps = torch.zeros(LOCAL, 4, 37**2, dtype=torch.float32)
    target = torch.full((LOCAL, 518, 518), 255, dtype=torch.uint8)
    for i in range(6):
        target[:, :14, 70*i:70*i + 42] = i
    block = anchors(maps, sites, target, keys, common["seed"])
    assert (block["anchor_count"] == 6).all() and (block["anchor_mass"] == .5).any()
    cache.save(tmp_path, 0, keys, common, [block])
    path = tmp_path / "anchors-0.npz"
    with np.load(path, allow_pickle=False) as z:
        original = dict(z)
    # Include a wrong permutation that still preserves every owner-band histogram.
    empty = np.flatnonzero(block["shuffled_mass"][0, :6] == 0)[0]
    for dest in (empty, 12, 36):
        altered = original["shuffled_mass"].copy()
        src = np.flatnonzero(altered[0, :6])[0]
        assert not altered[0, dest]
        altered[0, [src, dest]] = altered[0, [dest, src]]
        np.savez(path, **dict(original, shuffled_mass=altered))
        pins = [sha256(path.read_bytes()).hexdigest(), "1"*64, "2"*64, "3"*64]
        summary = summarize_anchors(cache.join([block] * 4))
        proof = dict(common=common, anchors=dict(shards=pins, counts=[4 * 48], summary=summary))
        with pytest.raises(ValueError, match="owner|band|keyed"):
            cache.load(tmp_path, 0, keys, common, proof)


def test_full_cache_handoff_to_paired_training(tmp_path, train):
    from lookwhere import dense_credit_cache as paired
    from lookwhere.dense_credit_labels import NO_NEIGHBOR, _DTYPES

    root = tmp_path / "credit-42"
    root.mkdir()
    common = dict(_common(train), steps=STEPS)
    rejected = {name: np.zeros(LOCAL, dtype=dtype) for name, dtype in _DTYPES.items()}
    rejected["status"].fill(NO_NEIGHBOR)
    for rank in range(4):
        keys = rank_order(train, rank, STEPS)
        paired.save_labels(root, rank, keys, common, [rejected] * STEPS)
        cache.save(root, rank, keys, common, _blocks(keys))

    decision = paired.finalize(root, train, common)
    assert json.loads((root / "labels.json").read_bytes()) == decision
    assert decision["shards"] != decision["anchors"]["shards"]
    receipt = root / "complete.json"
    write_json(receipt, dict(config=dict(common, role="targets", arm="targets"), labels_sha256=digest(decision)))
    (tmp_path / "confirmed.sha256").write_text(f"{sha256(receipt.read_bytes()).hexdigest()}  {receipt}\n")
    totals = np.zeros(STEPS, np.int64)
    for rank in range(4):
        keys = rank_order(train, rank, STEPS)
        local, proof = paired.cached(root, rank, keys, common)
        assert decision == proof and set(local) == set(rejected) | set(_data(keys[:1]))
        assert (local["status"] == NO_NEIGHBOR).all()
        totals += local["anchor_count"].reshape(STEPS, LOCAL).sum(axis=1)
    assert totals.tolist() == decision["anchors"]["counts"]
    assert totals.sum() == decision["anchors"]["summary"]["components"]
    decision["anchors"]["counts"].reverse()
    write_json(root / "labels.json", decision)
    with pytest.raises(ValueError, match="decision receipt"):
        paired.cached(root, rank, keys, common)


def test_rehashed_metadata_and_layout_substitution(tmp_path, train):
    common = _common(train)
    decision = _write(tmp_path, train, common)
    keys = rank_order(train, 3, common["steps"])
    path = tmp_path / "anchors-3.npz"
    with np.load(path, allow_pickle=False) as z:
        data = dict(z)
    for change in (dict(seed=43), dict(rank=2), dict(ids=keys[::-1]), dict(identity="0"*64),
                   dict(anchor_mass=data["anchor_mass"][:, :-1]),
                   dict(anchor_count=data["anchor_count"].astype(np.int32)),
                   dict(owner=np.zeros(len(keys), dtype=np.int64))):
        np.savez(path, **{**data, **change})
        decision["anchors"]["shards"][3] = sha256(path.read_bytes()).hexdigest()
        with pytest.raises(ValueError, match="identity|field"):
            cache.load(tmp_path, 3, keys, common, decision)
