"""The new 4B registration never inherits a decision from the prior reader."""

from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")

from textaware.config import QWEN4B_REVISION, QWEN4B_TEMPLATE_SHA256
from textaware.d3 import (
    LEGACY,
    PRIMARY,
    ReaderPin,
    check_panel_partition,
    check_reader_identity,
)
from textaware.evaluate_refcoco import decode
from textaware.refcoco import Frame
from tools.check_d3_tokens import make_manifest


def pin(seed):
    def mark(name):
        return sha256(name.encode()).hexdigest()

    return ReaderPin(
        seed,
        PRIMARY,
        QWEN4B_REVISION,
        QWEN4B_TEMPLATE_SHA256,
        mark(f"reader-{seed}"),
        mark(f"selector-{seed}"),
        mark("teacher"),
        mark(f"protocol-{seed}"),
        "B",
        128,
        False,
    )


def test_d3_is_the_instruct_revision():
    a, b = pin(42), pin(43)
    assert PRIMARY == "Qwen/Qwen3-4B-Instruct-2507"
    assert a.revision == "cdbee75f17c01a7cc42f958dc650907174af0554"
    assert check_reader_identity((a, b), (a, b)) is None
    for change in (
        dict(model="Qwen/Qwen3-1.7B"),
        dict(model="Qwen/Qwen3-4B"),
        dict(revision="old"),
        dict(checkpoint=next(iter(LEGACY))),
        dict(checkpoint=b.checkpoint),
        dict(template="old"),
        dict(arm="D"),
        dict(engineering=True),
        dict(update=2),
        dict(protocol=""),
        dict(seed=44),
        dict(teacher=b.selector),
    ):
        bad = replace(a, **change)
        with pytest.raises(ValueError):
            check_reader_identity((bad, b), (bad, b))
    for changed in [(a,), (b, a), (a, replace(b, selector=a.selector))]:
        with pytest.raises(ValueError):
            check_reader_identity((a, b), changed)


def test_synthetic_split_invariants():
    blocks = [(str(j), str(j + 1)) for j in range(0, 3456, 2)]
    reader, menu = blocks[:1600], blocks[1600:]
    check_panel_partition(reader, menu, excluded=set())
    for invalid, excluded in [
        (menu[:-1], set()),
        (menu, {"123"}),
        ([reader[-1]] + menu[1:], set()),
        ([("foo", "foo")] + menu[1:], set()),
        ([("1",)] + menu[1:], set()),
    ]:
        with pytest.raises(ValueError):
            check_panel_partition(reader, invalid, excluded=excluded)


def test_d3_geometry_without_pixels(tmp_path):
    assert make_manifest(tmp_path) > 0.97
    assert len((tmp_path / "engineering.jsonl").read_text().splitlines()) == 6
    assert not list(tmp_path.glob("*.jpg"))


@pytest.mark.parametrize(
    "text,flag",
    [
        ("[000,249,375,748]", "correct"),
        ("[624,249,999,748]", "valid"),
        ("[000,249,375]", "bad_syntax"),
        ("[999,249,010,748]", "bad_extent"),
        ("[000,010,100,045]", "outside_image"),
    ],
)
@pytest.mark.parametrize("stops", [[2, 11], [151645, 151643]])
@pytest.mark.parametrize("n,end", [(19, 0), (24, 0), (24, 1), (24, None)])
def test_scalar_stop_and_geometry_are_orthogonal(text, flag, n, end, stops):
    stop = 7 if end is None else stops[end]
    ids = torch.tensor([[1, 3] + [4] * (n - 1) + [stop]])

    def generate(**kwargs):
        assert not kwargs["use_cache"] and not kwargs["do_sample"] and kwargs["max_new_tokens"] == 24
        return ids

    model = SimpleNamespace(generate=generate, generation_config=SimpleNamespace(eos_token_id=stops))
    tok = SimpleNamespace(decode=lambda *a, **k: text)
    stats = decode(
        model, tok, {"input_ids": ids[:, :2]}, None, Frame(80, 40), [0, 0, 30, 40], track_thinking=True
    )
    assert stats[flag]
    assert stats["correct"] == (flag == "correct")
    assert stats["generated_tokens"] == n
    assert stats["early_stop"] == (n < 24)
    assert stats["at_limit"] == (n == 24)
    assert stats["token_cutoff"] == (n == 24 and stop == 7)


def test_positive_synthetic_gate_cannot_clear_training():
    from textaware.d3 import synthetic_decisions
    from textaware.synthetic_reader import exercise
    from textaware.synthetic_menu import evaluate_synthetic

    reader = exercise()
    menu = evaluate_synthetic()
    outcome = synthetic_decisions(reader, menu)
    assert outcome["joint_fixture"] == {"positive": True, "prefix_only": False, "one_failure": False}
    assert outcome["scientific_gate_decision"] is None and not outcome["training_authorized"]
    menu["readers"]["B43"]["bounds"]["separate_minus_shared"]["lower95"] = 0.0
    failed = synthetic_decisions(reader, menu)
    assert failed["menu_checks"] == 9 and not any(failed["joint_fixture"].values())
    for key, value in (("source", "machine"), ("released", True), ("reader_calls", 1)):
        with pytest.raises(ValueError, match="synthetic diagnostics"):
            synthetic_decisions(reader, dict(menu, **{key: value}))
    reader["geometry"]["donor_blocks"] += 1
    reader["controls"]["positive"]["readers"]["B42"]["primary"]["patch_recipient_prefix"]["n"] += 1
    with pytest.raises(ValueError, match="reader units"):
        synthetic_decisions(reader, menu)
    reader["geometry"]["donor_blocks"] -= 1
    reader["controls"]["positive"]["readers"]["B42"]["primary"]["patch_recipient_prefix"]["n"] -= 1
    menu["readers"]["B43"]["bounds"]["image_margin_nats"]["n"] = 256
    with pytest.raises(ValueError, match="unit count"):
        synthetic_decisions(reader, menu)


def test_seed_protocol_and_stop_list(tmp_path):
    import json
    from tools.check_d3_tokens import check_generation
    a, b = pin(42), pin(43)
    malformed = (a, replace(b, protocol=a.protocol))
    with pytest.raises(ValueError, match="seed-specific"):
        check_reader_identity(malformed, malformed)
    path = tmp_path / "generation_config.json"
    row = dict(stop_ids=[2, 11], pad=0)
    for bad in ([2], [2, 12], [11, 2]):
        path.write_text(json.dumps(dict(eos_token_id=bad, pad_token_id=0)))
        with pytest.raises(ValueError, match="generation settings"):
            check_generation(path, row)


@pytest.mark.parametrize("sequence", [[0,2,11], [1,3], [1,3,7], [1,3,2,4,11], [1,3,99,11]])
def test_scalar_malformed_sequences(sequence):
    model = SimpleNamespace(generate=lambda **kw: torch.tensor([sequence]),
                            generation_config=SimpleNamespace(eos_token_id=[2,11]))
    tok = SimpleNamespace(decode=lambda *a, **k: "[000,249,375,748]", additional_special_tokens=['<image>'], convert_tokens_to_ids=lambda x: 99)
    with pytest.raises(ValueError, match="engineering generation"):
        decode(model, tok, {"input_ids": torch.tensor([[1,3]])}, None, Frame(80,40), [0,0,30,40],
               track_thinking=True)
