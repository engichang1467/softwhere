"""Synthetic CPU inputs, host handoffs and trace files. No device or process group."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace as NS

import pytest
import torch

pytest.importorskip("transformers")
from textaware import distributed_refcoco as driver
from tools import refcoco_decoder_profile as probe


class Tokenizer:
    pad_token_id = 0

    def __call__(self, box, **kwargs):
        return {"input_ids": torch.tensor([[4, 5]])}


def batch(arm="C"):
    table = torch.nn.Embedding(16, 8)
    lm = torch.nn.Module().eval()
    lm.config = NS(model_type="qwen3", layer_types=["full_attention"],
                   _attn_implementation="sdpa", max_position_embeddings=512)
    model = NS(pilot=dict(seed=43, arm=arm, selector_sha256="a"*64), training=False,
               config=NS(softwhere_topk_patches=72, selection_mode="question_aware",
                         connector_type="gated" if arm == "D" else "mlp"),
               language_model=lm, get_input_embeddings=lambda: table, num_media_tokens=72,
               image_token_id=3, generation_config=NS(eos_token_id=2, suppress_tokens=[9]),
               media_marker_delta=None, calls=[])
    entries = []
    for i in range(128):
        ids = torch.tensor([3, 6, 7] + [8]*(i % 2))
        p = dict(input_ids=ids, attention_mask=torch.ones_like(ids), question_mask=ids.eq(6))
        own = torch.full((1, 72, 8), float(i+1), dtype=torch.bfloat16)
        entries.append(dict(cpu=p, media=dict(own=own, other=-own), target="a", foil="b"))

    def generate(*, input_ids, attention_mask, question_mask, visual_tokens, **kw):
        assert torch.is_inference_mode_enabled()
        assert kw == dict(max_new_tokens=24, do_sample=False, use_cache=False)
        assert input_ids.tolist() == [[3, 6, 7]] and attention_mask.all()
        assert question_mask.tolist() == [[False, True, False]]
        assert torch.equal(visual_tokens, entries[0]["media"]["own"])
        model.calls.append("scalar")
        return torch.tensor([[3, 6, 7, 4, 2]])

    model.generate = generate
    return model, NS(tokenizer=Tokenizer()), entries


def ctx(rank):
    return NS(enabled=True, world_size=4, backend="tpu_dist", device=NS(type="tpu"),
              rank=rank, local_rank=rank, is_main=rank == 0)


@pytest.fixture
def root():
    with TemporaryDirectory(dir=".") as d:
        yield Path(d)


@pytest.fixture
def cpu(monkeypatch):
    # Use the real owner_turn, workspace, JSON receipts, Kineto validation and seal.
    active = []
    filters = []

    class Capture(nullcontext):
        def __init__(self, device, name, steps, *, enabled, start_step, active_steps, profile_dir, tpu_host_tracer_level,
                     tpu_annotations_only):
            assert tpu_host_tracer_level == 2
            filters.append(tpu_annotations_only)
            super().__init__(self)
            assert enabled and (steps, start_step, active_steps) == (8, 3, 5)
            assert not active
            active.append(name)
            self.folder = profile_dir
            self.events = [dict(name="process_name", pid=2, args={"name": "/device:TPU:0"})]

        @contextmanager
        def step_context(self, i, *, label):
            assert active == [label]
            self.events.extend([dict(name=f"{label}#{i}", cat="user_annotation", ph="X",
                                     ts=i*100, dur=60, pid=1),
                                dict(name="private", pid=2, ph="X", ts=i*100+5, dur=40)])
            yield

        def __exit__(self, *exc):
            self.folder.mkdir(mode=0o700)
            (self.folder/"sample.xplane.pb").write_bytes(active.pop().encode())
            (self.folder/"sample.pt.trace.json").write_text(json.dumps(dict(traceEvents=self.events)))

    def greedy(model, prefix, blocked):
        assert torch.is_inference_mode_enabled()
        text, live, _, media, _ = prefix
        assert blocked.nonzero().flatten().tolist() == [3, 9]
        if model.pilot["arm"] == "C":
            assert media is None and text.shape == (128, 199, 8)
            assert live.sum(1).tolist() == [74, 75]*64
            assert text[:, -4, 0].tolist() == list(range(1, 129))
        else:
            assert text.shape == (128, 128, 8)
            assert live.sum(1).tolist() == [3, 4]*64
            assert media[0][:, 0, 0, 0].tolist() == list(range(1, 129))
        model.calls.append("fixed")
        return torch.full((128, 24), 7), torch.tensor(True)

    monkeypatch.setattr(probe.fixed, "_greedy", greedy)
    monkeypatch.setattr(probe.fixed, "_scores", lambda *a: pytest.fail("Scoring inside generation"))
    monkeypatch.setattr(driver, "amp_autocast", lambda device: nullcontext())
    monkeypatch.setattr(driver, "synchronize", lambda device: None)
    monkeypatch.setattr(driver, "XProfCapture", Capture)
    return filters


def run_ranks(output, decoder, samples, monkeypatch, annotations_only=False):
    fence = Barrier(4, timeout=15)
    identities = []

    @contextmanager
    def together(device, phase):
        try:
            yield
        finally:
            fence.wait()

    monkeypatch.setattr(driver, "_together", together)
    monkeypatch.setattr(driver, "_consensus", lambda identity, ctx: identities.append(identity))

    def run(rank):
        return probe.profile(*samples[rank], decoder=decoder, output=output, ctx=ctx(rank), driver=driver,
                             annotations_only=annotations_only)

    with ThreadPoolExecutor(4) as pool:
        result, *peers = pool.map(run, range(4))
    assert peers == [None]*3 and identities == [identities[0]]*4
    return result


@pytest.mark.parametrize("arm", ["C", "D"])
@pytest.mark.parametrize("filtered", [False, True])
def test_isolated_sessions(cpu, root, monkeypatch, arm, filtered):
    samples = [batch(arm) for _ in range(4)]
    hashes = []
    for decoder, n in (("scalar", 1), ("fixed", 128)):
        output = root / decoder
        report = run_ranks(output, decoder, samples, monkeypatch, filtered)
        assert cpu[-4:] == [filtered]*4
        assert report == json.loads((output/"capture.json").read_text())
        assert report["active_markers"] == 20 and report["recipients_per_step"] == n
        assert report["decoder"] == decoder and report["arm"] == arm
        assert report.get("annotations_only", False) is filtered
        assert "private" not in json.dumps(report)
        assert len(report["ranks"]) == len(report["timing"]) == 4
        hashes.append(report["input_sha256"])
        for model, _, _ in samples:
            assert model.calls == [decoder]*8
            model.calls.clear()
            assert getattr(model, "_media_state", None) is None
    assert hashes[0] == hashes[1]
    with pytest.raises(ValueError):
        run_ranks(output, decoder, samples, monkeypatch)


@pytest.mark.parametrize("error", ["width", "nan", "marker", "label", "rows", "mode", "train", "seed"])
def test_reject_inputs(error):
    model, processor, entries = batch()
    if error == "width":
        entries[3]["media"]["own"] = torch.zeros((1, 32, 8))
    elif error == "nan":
        entries[0]["media"]["own"].fill_(float("nan"))
    elif error == "marker":
        entries[127]["cpu"]["input_ids"][0] = 1
    elif error == "label":
        entries[0]["cpu"]["labels"] = torch.tensor([4])
    elif error == "rows":
        entries.pop()
    elif error == "train":
        model.training = True
    elif error == "seed":
        model.pilot["seed"] = 99
    with pytest.raises(ValueError):
        probe._registration(model, entries, "other" if error == "mode" else "scalar")
        probe._stage(model, processor, entries, "scalar")
    assert not model.calls


def test_input_digest_includes_order_and_companions():
    args = batch()
    original = probe._stage(*args, "scalar")[1]
    entries = args[-1]
    entries[-1], entries[-3] = entries[-3], entries[-1]
    assert probe._stage(*args, "fixed")[1] != original
    entries[-1], entries[-3] = entries[-3], entries[-1]
    entries[-1]["cpu"]["input_ids"][2] = 5
    assert probe._stage(*args, "scalar")[1] != original


@pytest.mark.parametrize("failure", ["drift", "prefix", "stop", "blocked", "nonfinite"])
def test_reject_outputs(failure):
    model, _, entries = batch()
    decoder = "fixed" if failure == "nonfinite" else "scalar"
    rows = [(torch.tensor([[3, 6, 7, 8, 2]]), None) for _ in range(8)]
    if decoder == "fixed":
        rows = [(torch.ones((128, 24), dtype=torch.long), torch.tensor(False))]*8
    else:
        pos, value = {"drift": (3, 5), "prefix": (1, 1), "stop": (4, 4), "blocked": (3, 9)}[failure]
        rows[-1][0][0, pos] = value
    with pytest.raises(ValueError):
        probe._validate(model, entries[0]["cpu"]["input_ids"], rows, decoder)


@pytest.mark.parametrize("failure", ["truncated", "missing", "activity"])
def test_no_seal_for_bad_trace(cpu, root, monkeypatch, failure):
    seal = driver._seal

    def inject(folder, info, label):
        path = folder/"rank-3"/"sample.pt.trace.json"
        blob = json.loads(path.read_text())
        if failure == "truncated":
            blob["trace_truncated"] = True
        elif failure == "missing":
            blob["traceEvents"].pop(-2)
        else:
            blob["traceEvents"].pop()
        path.write_text(json.dumps(blob))
        return seal(folder, info, label)

    monkeypatch.setattr(driver, "_seal", inject)
    with pytest.raises(ValueError):
        run_ranks(root/"capture", "scalar", [batch() for _ in range(4)], monkeypatch)
    assert not (root/"capture"/"capture.json").exists()


@torch.inference_mode()
def test_real_fixed_cache_generation_only(monkeypatch):
    """One tiny random CPU layer. Exercise production packing, prefill and cache calls."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    model, processor, entries = batch()
    config = Qwen3Config(hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                         num_attention_heads=1, num_key_value_heads=1, head_dim=8,
                         vocab_size=16, eos_token_id=2, pad_token_id=0)
    model.language_model = Qwen3ForCausalLM(config).eval()
    model.get_input_embeddings = model.language_model.get_input_embeddings
    monkeypatch.setattr(probe.fixed, "_scores", lambda *a: pytest.fail("Unexpected answer scoring"))
    shapes = []

    def observe(module, args, kwargs):
        assert kwargs["use_cache"] and kwargs["logits_to_keep"] == 1
        shapes.append(tuple(kwargs["inputs_embeds"].shape))

    step, _ = probe._stage(model, processor, entries, "fixed")
    with model.language_model.register_forward_pre_hook(observe, with_kwargs=True):
        tokens, finite = step()
    assert shapes == [(128, 199, 8)] + [(128, 1, 8)]*23
    assert finite.item() and tokens.shape == (128, 24) and model._media_state is None


@pytest.mark.parametrize("decoder", ["scalar", "fixed"])
def test_measured_prediction_must_replay_through_first_end_token(decoder):
    model, _, entries = batch()
    prompt = entries[0]["cpu"]["input_ids"]
    if decoder == "scalar":
        rows = [(torch.tensor([[3, 6, 7, 4, 2]]), None)]
        expected = [[4, 2]]
    else:
        rows = [(torch.tensor([[4, 2] + [5]*22]*128), torch.tensor(True))]
        expected = [[4, 2] for _ in range(128)]
    probe._validate(model, prompt, rows, decoder, expected)
    with pytest.raises(ValueError, match="Incomplete"):
        probe._validate(model, prompt, rows, decoder, expected[:-1])
    expected[-1][0] = 5
    with pytest.raises(ValueError, match="sealed replay"):
        probe._validate(model, prompt, rows, decoder, expected)


@pytest.mark.parametrize("level", [0, 1, 2])
def test_explicit_host_trace_level(level):
    capture = driver.XProfCapture("cpu", "probe", 8, enabled=False, tpu_host_tracer_level=level)
    assert capture.tpu_host_tracer_level == level
    assert driver.XProfCapture("cpu", "probe", 8, enabled=False).tpu_host_tracer_level == 2


@pytest.mark.parametrize("level", [True, -1, 2.0, 3])
def test_invalid_host_trace_level(level):
    with pytest.raises(ValueError):
        driver.XProfCapture("cpu", "probe", 8, enabled=False, tpu_host_tracer_level=level)


def test_annotation_setting_is_opt_in_and_typed():
    default = driver.XProfCapture("cpu", "test", 8, enabled=False)
    assert default.tpu_annotations_only is False
    with pytest.raises(ValueError, match="boolean"):
        driver.XProfCapture("cpu", "test", 8, enabled=False, tpu_annotations_only="yes")
