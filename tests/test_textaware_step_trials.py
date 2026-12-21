"""Disposable CPU trial tests with synthetic captions and no Ray service."""

from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

pytest.importorskip("transformers")

from device_utils import make_grad_scaler
from textaware import step_trials as trials
from textaware import train


@pytest.mark.parametrize("seed", [42, 43])
def test_windows_are_next_seven_disjoint_global_updates(seed):
    windows = trials.rank_windows(seed)
    got = torch.tensor(windows)
    assert got.shape == (4, 7, 64)
    assert got.unique().numel() == 7 * 256
    perm = torch.randperm(558115, generator=torch.Generator().manual_seed(seed))
    assert torch.equal(got.permute(1, 2, 0).reshape(-1), perm[128 * 256:135 * 256])


def test_bad_shards_and_wrong_population(monkeypatch):
    with pytest.raises(ValueError):
        trials.rank_windows(42, 558114)
    monkeypatch.setattr(train, "epoch_indices", lambda *args: range(558115))
    with pytest.raises(ValueError, match="shard"):
        trials.rank_windows(43)  # Four copies of the same valid-looking rank.


@pytest.mark.parametrize("seed", [42, 43])
def test_screen_and_counterbalanced_pairs(seed):
    order = ("host", "resident", "ray", "deferred", "fixed")
    paths = ("native", *(order if seed == 42 else order[::-1]))
    assert trials.schedule(seed, "screen") == [
        (phase, 0, (path,)) for path in paths for phase in ("warm", "screen")
    ] + [("repeat", 0, ("native",))]
    for candidate in ("b2", "b4", "b8"):
        assert trials.schedule(seed, "screen", candidate) == [
            (phase, 0, (path,)) for path in ("native", candidate) for phase in ("warm", "screen")
        ]
    for candidate in ("ray", "deferred", "fixed", "b2", "b4", "b8", "resident"):
        plan = trials.schedule(seed, "pairs", candidate)
        first = ("native", candidate) if seed == 42 else (candidate, "native")
        assert plan[0] == ("warm", 0, first)
        assert plan[1:] == [("pair", i, first if i % 2 else first[::-1]) for i in range(1, 7)]


def test_paths_and_invalid_options():
    assert {p: trials.width(p) for p in trials.PATHS} == dict(
        native=1, host=1, resident=1, ray=1, deferred=1, fixed=1, b2=2, b4=4, b8=8)
    with pytest.raises(ValueError):
        trials.width("b16")
    for args in ((42, "pairs", "host"), (43, "pairs", "native"), (42, "pairs", None),
                 (43, "screen", "ray"), (42, "unknown", "b4"), (40, "screen"), (42., "screen")):
        with pytest.raises(ValueError):
            trials.schedule(*args)


def test_boundary_hash_covers_exact_bits_and_metadata():
    fields = ("params", "grads", "exp_avg", "exp_avg_sq")
    snap = dict(step=129, step_dtype="torch.float32", metadata="synthetic")
    for key in fields:
        snap[key] = {"z": torch.tensor([1., 2.]), "a": torch.tensor(0.)}
    digest = trials.state_hash(snap)
    assert len(bytes.fromhex(digest)) == 32
    for key in fields:
        assert trials.state_hash({**snap, key: dict(reversed(list(snap[key].items())))}) == digest
        changed = deepcopy(snap)
        changed[key]["a"].fill_(-0.)
        assert trials.state_hash(changed) != digest
    for key, value in (("step", 128), ("step_dtype", "torch.float64"), ("metadata", "other"),
                       ("grads", None), ("params", {"a": torch.zeros(1), "z": snap["params"]["z"]})):
        assert trials.state_hash({**snap, key: value}) != digest


class _Captions:
    max_seq_len = 129

    def __init__(self):
        self.seen = []
        self.pixels = torch.zeros(3, 518, 518)

    def __len__(self):
        return 558115

    def __getitem__(self, i):
        self.seen.append(i)
        # Alternating short and long answers have very different likelihoods.
        answer = [4, 4, 4] if i % 2 else [1]
        ids = torch.tensor([7, 2, 10 + i % 64, *answer])
        return dict(input_ids=ids, pixel_values=self.pixels, attention_mask=torch.ones_like(ids),
                    question_mask=ids.eq(2), labels=torch.tensor([-100] * 3 + answer))


def _initial():
    x = torch.zeros(80)
    x[1] = 4.
    return x


class _CaptionModel(nn.Module):
    config = SimpleNamespace(connector_type="mlp", selection_mode="question_aware")
    image_token_id = 7
    num_media_tokens = 72

    def __init__(self):
        super().__init__()
        self.scores = nn.Parameter(_initial())
        self.calls = []

    def get_input_embeddings(self):
        return SimpleNamespace(num_embeddings=80)

    def forward(self, input_ids, pixel_values, question_mask, attention_mask, use_cache,
                labels=None, *, verified_single_image=None):
        assert use_cache is False
        n = len(input_ids)
        self.calls.append((self.training, n, verified_single_image, labels is not None))
        logits = self.scores.expand(n, 199, -1)
        loss = None
        if labels is not None:
            # The single marker in these synthetic prompts occupies slot 0.
            shifted = F.pad(labels[:, 1:], (71, 1), value=-100)
            loss = F.cross_entropy(logits.reshape(-1, 80), shifted.flatten())
        j = (torch.arange(72) + input_ids[:, 2:3] - 10) % 72
        sites = 74 * (j // 19) + 2 * (j % 19)
        return SimpleNamespace(loss=loss, logits=logits, patch_indices=sites,
                               spatial_kl=(self.scores[0] + 1).square(),
                               diversity_loss=(self.scores[2] + 0.25).square())


class _Step:
    device = torch.device("cpu")
    tokenizer = SimpleNamespace(pad_token_id=0)
    info = {"seed": 42}

    def __init__(self):
        self.raw = _CaptionModel()
        self.ddp = DDP(self.raw)
        self.trainable = list(self.raw.parameters())
        self.dataset = _Captions()
        self.sync = []
        self.ddp.register_forward_pre_hook(lambda m, args: self.sync.append(m.require_backward_grad_sync))

    def restore(self):
        self.ddp.train()
        self.ddp.zero_grad(set_to_none=True)
        with torch.no_grad():
            self.raw.scores.copy_(_initial())
        self.optimizer = torch.optim.AdamW(self.trainable, lr=1e-4, weight_decay=0.)
        self.scheduler = train.build_lr_scheduler(self.optimizer, 2000, .03, 1e-4)
        self.scaler = make_grad_scaler(self.device)
        # Seed the exact schedule and moments without a model or data forward.
        self.raw.scores.grad = torch.zeros_like(self.raw.scores)
        for _ in range(128):
            self.optimizer.step()
            self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)


@pytest.fixture(scope="module")
def gloo():
    if not dist.is_gloo_available() or dist.is_initialized():
        pytest.skip("Requires a private CPU Gloo process group")
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


_ORDER = tuple(range(64))
_CTX = SimpleNamespace(rank=0, world_size=4, device=torch.device("cpu"))


def _measure(step, path, *, audit=True, indices=_ORDER):
    # One real Gloo reducer. Simulate four identical contributions only for
    # the protocol's global count check, without weakening valid_count itself.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(trials, "all_reduce_sum", lambda x: 4 * x)
        return trials.measure(step, _CTX, None, indices, path, 0, audit=audit)


@pytest.fixture(scope="module")
def native(gloo):
    return _measure(_Step(), "native")


@pytest.mark.parametrize("path", ["native", "fixed", "deferred", "b2", "b4", "b8", "ray", "host", "resident"])
def test_one_disposable_step(native, path, monkeypatch):
    step = _Step()
    validated = []
    validate = trials.validate_single_image

    def check(batch, **kwargs):
        validated.append(batch["input_ids"][0, 2].item())
        return validate(batch, **kwargs)

    def synthetic_stream(sock, rank, indices, *, prefetch):
        assert path == "ray" and rank == 0 and indices == list(_ORDER) and prefetch == 4
        return trials.native_batches(step.dataset, indices, 0)

    phase, transfers = ["staging"], []
    begin, end, copy = trials.begin_memory, trials.end_memory, trials.to_device

    def begin_window(device):
        assert step.dataset.seen == (list(_ORDER) if path in {"host", "resident"} else [])
        phase[0] = "training"
        return begin(device)

    def end_window(device, token):
        assert step.dataset.seen == list(_ORDER)
        phase[0] = "audit"
        return end(device, token)

    def transfer(batch, device):
        transfers.append(phase[0])
        return copy(batch, device)

    monkeypatch.setattr(trials, "begin_memory", begin_window)
    monkeypatch.setattr(trials, "end_memory", end_window)
    monkeypatch.setattr(trials, "to_device", transfer)
    monkeypatch.setattr(trials, "validate_single_image", check)
    monkeypatch.setattr(trials, "iter_batches", synthetic_stream)
    candidate = _measure(step, path)
    record = candidate.record
    size = trials.width(path)
    count = 64 // size
    fixed = True if path == "fixed" else None
    upload = "staging" if path == "resident" else "training"
    assert transfers == [upload] * count + ["audit"] * count
    assert record["path"] == path and record["width"] == size and record["accumulation"] == count
    assert record["rows"] == 64 and record["answer_tokens"] == 128
    assert step.dataset.seen == list(_ORDER)
    assert validated == (list(range(10, 74)) * 2 if fixed else [])
    assert step.raw.calls == [(True, size, fixed, size == 1)] * count + [(False, size, fixed, False)] * count
    assert step.sync == [path != "deferred"] * (count - 1) + [True]
    assert step.ddp.training and step.raw.training and step.raw._media_state is None
    assert record["input_sha256"] == native.record["input_sha256"]
    assert record["start_sha256"] == native.record["start_sha256"] == trials.state_hash(candidate.after["before"])
    assert record["end_sha256"] == trials.state_hash(candidate.after) != record["start_sha256"]
    assert candidate.after["step"] == step.scheduler.last_epoch == 129
    assert candidate.after["before"]["step"] == 128
    assert step.raw.scores.grad is None and 0 < record["next_lr"] < record["lr"]
    assert record["decoder_length"] == 199 and record["length"] == 5
    assert record["kl"] == 1 and record["diversity"] == .0625
    logp = _initial().log_softmax(0)
    row_mean, token_mean = -float(logp[1] + logp[4]) / 2, -float(logp[1] + 3 * logp[4]) / 4
    assert record["ce"] == pytest.approx(row_mean, abs=5e-6)
    assert abs(record["ce"] - token_mean) > .9
    assert record["loss"] == pytest.approx(row_mean + 1, abs=5e-6)
    gradient = logp.exp()
    gradient[[1, 4]] -= .5
    gradient[0] += 2
    assert record["preclip_l2"] == pytest.approx(gradient.norm().item(), abs=5e-6)
    torch.testing.assert_close(candidate.after["grads"]["scores"], gradient / (gradient.norm() + 1e-6),
                               atol=2e-6, rtol=1e-5)
    assert torch.equal(candidate.sites, candidate.predicted["sites"])
    assert torch.equal(candidate.sites[:, 0], 74 * (torch.arange(64) // 19) + 2 * (torch.arange(64) % 19))
    comparison = trials.compare(native, candidate)
    assert comparison["predictions"]["tokens"] == 128 and comparison["train_site_changes"] == 0
    if size == 1:
        assert comparison["exact"]
    json.dumps([record, comparison], allow_nan=False)


def test_unaudited_reversed_window(native):
    step = _Step()
    other = _measure(step, "native", audit=False, indices=_ORDER[::-1])
    assert other.predicted is None and len(step.raw.calls) == 64
    assert torch.equal(other.sites, native.sites.flip(0))
    assert other.record["input_sha256"] != native.record["input_sha256"]
    with pytest.raises(ValueError):
        trials.compare(native, other)


@pytest.mark.parametrize("key", ["seed", "rank", "window", "input_sha256", "start_sha256",
                                 "rows", "answer_tokens", "lr", "next_lr"])
def test_reject_mismatched_comparison_metadata(native, key):
    original = native.record[key]
    changed = "e" * 64 if isinstance(original, str) else original + 1
    other = replace(native, record={**native.record, key: changed})
    with pytest.raises(ValueError):
        trials.compare(native, other)


def test_reject_wrong_reference_or_incomplete_pairs(native):
    other = replace(native, record=dict(native.record, path="fixed"))
    with pytest.raises(ValueError):
        trials.compare(other, native)
    for key, value in (("rows", 63), ("answer_tokens", 0)):
        incomplete = replace(native, record={**native.record, key: value})
        with pytest.raises(ValueError):
            trials.compare(incomplete, incomplete)
    with pytest.raises(ValueError):
        trials.compare(native, replace(native, predicted=None))
    after = deepcopy(native.after)
    after["before"]["params"]["scores"][0] += 1
    with pytest.raises(ValueError):
        trials.compare(native, replace(native, after=after))


def test_distinguish_changed_order_prediction_and_state(native):
    sites = native.sites.clone()
    sites[1, :2] = sites[1, :2].flip(0)
    result = trials.compare(native, replace(native, sites=sites))
    assert not result["exact"] and result["train_site_changes"] == 2 and result["train_rows_changed"] == 1
    pred = {k: v.clone() for k, v in native.predicted.items()}
    first = int(pred["mask"][0].long().argmax())
    pred["greedy"][0, first] += 1
    result = trials.compare(native, replace(native, predicted=pred))
    assert not result["exact"] and result["predictions"]["first_changes"] == 1
    after = deepcopy(native.after)
    after["exp_avg"]["scores"][1] += .25
    other = replace(native, after=after, record=dict(native.record, end_sha256=trials.state_hash(after)))
    result = trials.compare(native, other)
    assert not result["exact"] and result["state"]["exp_avg"]["changed"] == 1


@pytest.mark.parametrize("window,indices", [(-1, _ORDER), (7, _ORDER), (True, _ORDER),
                                            (0, _ORDER[:-1]), (0, _ORDER[:-1] + (0,))])
def test_reject_bad_window_before_restore(window, indices):
    with pytest.raises(ValueError, match="window"):
        trials.measure(None, _CTX, None, indices, "native", window, audit=False)


def test_optimizer_and_validation_guards(gloo, monkeypatch):
    step = _Step()
    restore = step.restore

    def wrong_step():
        restore()
        step.optimizer.state[step.raw.scores]["step"].sub_(1)

    monkeypatch.setattr(step, "restore", wrong_step)
    with pytest.raises(ValueError, match="starting optimizer"):
        _measure(step, "fixed")
    assert not step.dataset.seen and not step.raw.calls

    def wrong_horizon():
        restore()
        step.scheduler._schedulers[1].T_max += 1

    monkeypatch.setattr(step, "restore", wrong_horizon)
    with pytest.raises(ValueError, match="horizon"):
        _measure(step, "b8", audit=False)
    assert all(call[0] for call in step.raw.calls)

    monkeypatch.setattr(step, "restore", restore)
    step.raw.calls.clear()
    native_batches = trials.native_batches

    def corrupt(*args):
        stream = native_batches(*args)
        row = next(stream)
        row["question_mask"][0, 3] = True
        yield row
        yield from stream

    monkeypatch.setattr(trials, "native_batches", corrupt)
    with pytest.raises(ValueError, match="question"):
        _measure(step, "fixed")
    assert not step.raw.calls
    with pytest.raises(ValueError, match="global"):
        trials.valid_count(next(native_batches(step.dataset, _ORDER, 0)), step, 1)


@pytest.mark.parametrize("key,value", [("path", "unknown"), ("width", 8), ("accumulation", 2)])
def test_reject_mislabelled_treatment(native, key, value):
    other = replace(native, record={**native.record, key: value})
    _must_not_certify(native, other)


def _must_not_certify(a, b):
    try:
        comparison = trials.compare(a, b)
    except ValueError:
        return
    assert not comparison["exact"]


@pytest.mark.parametrize("key", ["start_sha256", "end_sha256"])
def test_reject_shared_stale_hash(native, key):
    bad = replace(native, record={**native.record, key: "0" * 64})
    _must_not_certify(bad, bad)


def test_no_exact_for_partial_audit(native):
    bad = replace(native, predicted={k: v[:1] for k, v in native.predicted.items()})
    _must_not_certify(bad, bad)
