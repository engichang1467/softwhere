"""Synthetic, local-only mixed-pilot inputs. Never load models or real panels."""
from collections import Counter
from copy import copy, deepcopy
from functools import partial
import hashlib
from itertools import islice
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
import pytest
import torch

pytest.importorskip("datasets")
pytest.importorskip("transformers")
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from textaware import mixed_regions as mix
from textaware.data import AlignmentDataset, FlamingoProcessor
from textaware.evaluate import prompt_inputs
from textaware.localized import fingerprint
from textaware.train import _fixed_collate, epoch_indices
from softwhere_experiment_utils import image_transform


CAPTION = "blip_laion_cc_sbu_558k.json"


def _pin(rows):
    return tuple((len(part), hashlib.sha256(
        "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in part).encode()
    ).hexdigest()) for part in (rows[:2], rows[2:]))


@pytest.fixture
def data(monkeypatch):
    with TemporaryDirectory(dir=Path(__file__).parent) as directory:
        root = Path(directory)
        (root / "images" / "training").mkdir(parents=True)
        (root / "00000").mkdir()
        Image.new("RGB", (17, 26), "red").save(root / "00000/00000.jpg")
        record = dict(image="00000/00000.jpg", conversations=[
            {"from": "human", "value": "Describe this image\n<image>"},
            {"from": "gpt", "value": "red chair"},
        ])
        rows = []
        for i, color in enumerate(("blue", "green", "gray")):
            stem = f"ADE_train_{i:08d}"
            name = f"images/training/{stem}.jpg"
            image = Image.new("RGB", (41, 25), color)
            image.paste((255, 170, 55), (15, 8, 32, 22))
            image.save(root / name)
            questions = [
                dict(question="What is the main color of the bed? Reply in one color word.",
                     answer="blue", target=[3, 4, 5]),
                dict(question="What is the main color of the chest of drawers? Reply in one color word.",
                     answer="red", target=[17, 18, 19]),
            ] if i < 2 else [
                dict(question="Which object is directly above the bed? Reply with its name.",
                     answer="lamp", target=[20, 21, 22]),
                dict(question="Which object is directly to the left of the bed? Reply with its name.",
                     answer="coffee table", target=[80, 81, 82]),
            ]
            with Image.open(root / name) as im:
                rows.append(dict(id=stem, image=name, sha256=fingerprint(im), origin="fit",
                                 fresh=False, reviewed=False, visual_checks=2, questions=questions))

        words = ("[UNK] [PAD] <image> user assistant thought stop Describe this image red chair "
                 "What is the main color of bed? Reply in one word. chest drawers? blue "
                 "Which object directly above with its name. to left lamp coffee table").split()
        backend = Tokenizer(models.WordLevel(dict(zip(words, range(len(words)))), unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]")
        tok.add_special_tokens({"additional_special_tokens": ["<image>"]})
        tok.chat_template = (
            "user {{ messages[0]['content'] }} assistant "
            "{% if enable_thinking is false %}thought {% endif %}"
            "{% if messages|length > 1 %}{{ messages[1]['content'] }} stop{% endif %}"
        )
        proc = FlamingoProcessor.__new__(FlamingoProcessor)
        proc.tokenizer, proc.chat_options = tok, {"enable_thinking": False}
        proc.question_aware, proc.lookwhere_transform = True, image_transform()
        ds = AlignmentDataset.__new__(AlignmentDataset)
        ds.dataset = [record] * 259  # one 256-example update plus incomplete last global step
        ds.data_dir, ds.processor, ds.max_seq_len = root, proc, 129
        manifest = json.dumps(ds.dataset).encode()
        (root / CAPTION).write_bytes(manifest)
        monkeypatch.setattr(mix, "VALID", len(ds))
        monkeypatch.setattr(mix, "CAPTION_SHA256", hashlib.sha256(manifest).hexdigest())
        monkeypatch.setattr(mix, "_FIT", _pin(rows))
        yield ds, rows, root


def mixed(data, **options):
    return mix.MixedRegions(*data, **dict(dict(seed=42, rank=0, world_size=4), **options))


def _equal(a, b):
    assert a.keys() == b.keys()
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)


@pytest.mark.parametrize("seed", [42, 43])
def test_four_rank_order_and_resume(data, seed):
    ds, rows, _ = data
    ranks = []
    for rank in range(4):
        opts = dict(rank=rank, seed=seed)
        own = mixed(data, **opts)
        plan = own.indices(0)
        assert len(own) == len(ds) and len(plan) == 64
        assert plan == mixed(data, swap=True, **opts).indices(0)
        assert plan[23:] == own.indices(0)[23:]
        native = epoch_indices(len(ds), 0, rank, 4, seed)
        assert all(isinstance(k, tuple) if i % 4 == 3 else k == native[i] for i, k in enumerate(plan))
        ranks.append(plan)
    counts = Counter()
    for keys in list(zip(*ranks, strict=True))[3::4]:
        assert len(set(keys)) == 4
        assert Counter(q for _, q in keys) == {0: 2, 1: 2}
        assert len({i for i, _ in keys}) == 2
        counts.update(keys)
    assert sum(counts.values()) == 64
    assert max(counts.values()) - min(counts.values()) <= 1
    assert all(counts[i, 0] == counts[i, 1] for i in range(len(rows)))


@pytest.mark.parametrize("size", [1, 2, 3, 4, 7, 232])
def test_cycle_boundaries_and_balance(size):
    batches = list(islice(mix._batches(size, 42), 4 * size))
    assert batches == list(islice(mix._batches(size, 42), 4 * size))
    assert batches != list(islice(mix._batches(size, 43), 4 * size))
    assert all(len(set(keys)) == min(4, size * 2) for keys in batches)
    assert Counter(k for batch in batches for k in batch) == {
        (i, q): 8 for i in range(size) for q in (0, 1)
    }


def test_caption_and_swapped_question_parity(data):
    ds, rows, root = data
    original = deepcopy(rows)
    own, swapped = mixed(data), mixed(data, swap=True)
    proc = ds.processor
    pad = proc.tokenizer.pad_token_id
    caption = own[0]
    _equal(caption, swapped[0])
    base = ds[0]
    _equal(base, {k: caption[k] for k in base})
    assert set(caption) == set(base) | mix._EXTRA
    for name in mix._TEXT:
        assert torch.equal(caption["selector_" + name], base[name][base["labels"] == -100])

    for i, q in ((0, 0), (0, 1), (2, 0), (2, 1)):
        item, intervention = own[i, q], swapped[i, q]
        row = rows[i]
        recipient = row["questions"][q]
        native = copy(ds)
        native.data_dir = root
        native.dataset = [dict(image=row["image"], conversations=[
            dict(value="<image>\n" + recipient["question"]), dict(value=recipient["answer"]),
        ])]
        sample = native[0]
        for record, choice in ((item, q), (intervention, 1-q)):
            assert set(record) == set(sample) | mix._EXTRA
            _equal(sample, {k: record[k] for k in sample})
            reference = prompt_inputs(proc.tokenizer, proc.chat_options,
                                      row["questions"][choice]["question"], "cpu")
            _equal({k: t[0] for k, t in reference.items()},
                   {k: record["selector_" + k] for k in mix._TEXT})
            assert proc.tokenizer.decode(record["labels"][record["labels"].ne(-100)]) == (
                recipient["answer"] + " stop")
        assert not torch.equal(item["selector_input_ids"], intervention["selector_input_ids"])
    assert rows == original and len(ds) == 259

    # In one direction the donor prompt exceeds the recipient's first supervised position.
    items = [swapped[0, 0], swapped[0, 1], caption]
    batch = mix.collate_mixed(items, pad_token_id=pad, length=128)
    native = _fixed_collate(items, pad_token_id=pad, length=128)
    _equal(native, {k: batch[k] for k in native})
    assert len(items[0]["selector_input_ids"]) > int(items[0]["labels"].eq(-100).sum())
    for key in mix._EXTRA:
        assert batch[key].shape == (3, 128)
        for j, record in enumerate(items):
            n = record[key].numel()
            assert torch.equal(batch[key][j, :n], record[key])
            assert batch[key][j, n:].eq(pad if key == "selector_input_ids" else 0).all()


def test_image_only_and_selector_isolation(data):
    ds, _, _ = data
    conditioned = mixed(data)
    before = conditioned[0]
    ds.dataset[0]["conversations"][1]["value"] = "blue"
    after = conditioned[0]
    assert not torch.equal(before["labels"], after["labels"])
    assert all(torch.equal(before[k], after[k]) for k in mix._EXTRA)
    # All three arms preprocess identically. LA drops only the extra fields.
    items = [conditioned[0], conditioned[0, 0]]
    actual = mix.collate_mixed(items, pad_token_id=1, length=128)
    recipients = [{k: v for k, v in item.items() if k not in mix._EXTRA} for item in items]
    _equal({k: v for k, v in actual.items() if k not in mix._EXTRA},
           _fixed_collate(recipients, pad_token_id=1, length=128))
    ds.processor.question_aware = False
    with pytest.raises(ValueError):
        mixed(data)
    with pytest.raises(ValueError):
        mixed(data, swap=True)


@pytest.mark.parametrize("option", [dict(world_size=1), dict(rank=True), dict(rank=-1),
                                    dict(rank=4), dict(seed=-1), dict(swap=1)])
def test_invalid_options(data, option):
    with pytest.raises(ValueError):
        mixed(data, **option)


def test_invalid_keys_widths_and_masks(data):
    ds = mixed(data, swap=True)
    with pytest.raises(ValueError):
        ds.indices(1)
    for key in (True, -1, len(ds), (0,), (-1, 0), (0, True), (0, 2), (3, 0)):
        with pytest.raises(ValueError):
            ds[key]
    item = ds[0, 0]
    for key, value in (("selector_question_mask", torch.empty(0)),
                       ("selector_attention_mask", torch.zeros_like(item["selector_attention_mask"])),
                       ("selector_input_ids", torch.arange(130))):
        with pytest.raises(ValueError):
            mix.collate_mixed([dict(item, **{key: value})], pad_token_id=1, length=128)
    # Isolate a one-token selector overflow while the recipient still fits.
    width = len(item["input_ids"])
    assert len(item["selector_input_ids"]) == width
    mix.collate_mixed([item], pad_token_id=1, length=width)
    longer = dict(item)
    for key in mix._EXTRA:
        longer[key] = torch.cat((item[key], item[key][-1:]))
    with pytest.raises(ValueError, match="selector prompt"):
        mix.collate_mixed([longer], pad_token_id=1, length=width)
    with pytest.raises(ValueError):
        mix.collate_mixed([{k: v for k, v in item.items() if k != "selector_input_ids"}],
                          pad_token_id=1, length=128)


def test_fit_integrity(data, monkeypatch):
    ds, rows, root = data
    for bad in ([], rows[:-1], rows[::-1], [rows[0], rows[1], rows[0]],
                [dict(rows[0], origin="calibration"), *rows[1:]]):
        with pytest.raises(ValueError):
            mixed((ds, bad, root))
    for change in (dict(origin="smoke"), dict(origin="calibration"), dict(visual_checks=1),
                   dict(fresh=True), dict(image="../photo.jpg"), dict(id="not_a_training_image")):
        bad = [dict(rows[0], **change), *rows[1:]]
        monkeypatch.setattr(mix, "_FIT", _pin(bad))
        with pytest.raises(ValueError):
            mixed((ds, bad, root))
    monkeypatch.setattr(mix, "_FIT", _pin(rows))
    with pytest.raises(ValueError):
        mixed((ds, rows, ""))
    path = root / rows[0]["image"]
    Image.new("RGB", (41, 25), "orange").save(path)
    with pytest.raises(ValueError, match="image changed"):
        mixed(data)
    path.unlink()
    path.symlink_to(root / rows[1]["image"])
    with pytest.raises(ValueError):
        mixed(data)


def test_caption_integrity_and_overflow(data):
    ds, _, root = data
    for seq in (128, 130):
        ds.max_seq_len = seq
        with pytest.raises(ValueError):
            mixed(data)
    ds.max_seq_len = 129
    stream = mixed(data)
    ds.dataset[0]["image"] = "../outside.jpg"
    with pytest.raises(ValueError):
        stream[0]
    ds.dataset[0]["image"] = "00000/00000.jpg"
    ds.dataset[0]["conversations"][1]["value"] = "red " * 180
    with pytest.raises(ValueError):
        stream[0]
    ds.dataset[0]["conversations"][1]["value"] = "<image> red"
    with pytest.raises(ValueError):
        stream[0]
    record = ds.dataset.pop()
    with pytest.raises(ValueError):
        mixed(data)
    ds.dataset.append(record)
    (root / CAPTION).write_bytes(b"[]")
    with pytest.raises(ValueError, match="manifest"):
        mixed(data)


@pytest.mark.parametrize("seed", [42, 43])
def test_full_size_synthetic_schedule(seed):
    # Only plan indices, no data or tokenizer. Reproduce native four-rank truncation.
    plans = []
    for rank in range(4):
        ds = mix.MixedRegions.__new__(mix.MixedRegions)
        ds.seed, ds.rank = seed, rank
        ds.captions, ds._regions = range(558_115), range(464)
        plan = ds.indices(0)
        assert len(plan) == 139_528
        native = epoch_indices(len(ds), 0, rank, 4, seed)
        for offset in range(3):
            assert plan[offset::4] == native[offset:len(plan):4]
        plans.append(plan[3::4])
    counts = Counter()
    for batch in zip(*plans, strict=True):
        assert len(set(batch)) == 4
        counts.update(batch)
    assert len(counts) == 464 and sum(counts.values()) == 139_528
    assert set(counts.values()) == {300, 301}
    assert all(counts[i, 0] == counts[i, 1] for i in range(232))


def test_dataloader_cursor_and_cached_prompt_immutability(data):
    ds = mixed(data, rank=2, swap=True)
    plan = ds.indices(0)
    # Reconstruct a loader starting at the fourth microstep.
    collate = partial(mix.collate_mixed, pad_token_id=1, length=128)
    loader = torch.utils.data.DataLoader(ds, sampler=plan[3:8], batch_size=1,
                                         num_workers=0, collate_fn=collate)
    for key, batch in zip(plan[3:8], loader, strict=True):
        _equal(batch, collate([ds[key]]))
    cached = ds[plan[3]]
    ds[plan[3]]["selector_input_ids"].zero_()
    _equal(cached, ds[plan[3]])
