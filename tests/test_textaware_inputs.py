"""Synthetic-only checks for the offline LLaVA audit."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
import pytest

from tools import verify_textaware_inputs as audit

pytest.importorskip("transformers")
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from textaware.config import QWEN3_REVISION


@pytest.fixture
def data(monkeypatch):
    with TemporaryDirectory(dir=Path(__file__).parent) as folder:
        root = Path(folder)
        (root / "images").mkdir()
        image = root / "images" / "private.png"
        Image.new("RGB", (7, 9), "blue").save(image)
        vocab = ["[UNK]", "[PAD]", "question", "red", "blue", "assistant", "user", "stop", "thought"]
        backend = Tokenizer(models.WordLevel(dict(zip(vocab, range(len(vocab)))), unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]")
        tok.chat_template = (
            "user {{ messages[0]['content'] }} assistant "
            "{% if enable_thinking is false %}thought {% endif %}"
            "{% if messages|length > 1 %}{{ messages[1]['content'] }} stop{% endif %}"
        )

        def offline(name, **kwargs):
            assert name == "Qwen/Qwen3-1.7B"
            assert kwargs["revision"] == QWEN3_REVISION
            assert kwargs["use_fast"] and kwargs["local_files_only"]
            assert not kwargs["token"] and not kwargs["trust_remote_code"]
            assert kwargs["cache_dir"] == str(root / "cache")
            return tok

        monkeypatch.setattr(AutoTokenizer, "from_pretrained", offline)
        yield root


def row(image="images/private.png", prompt="<image>\nquestion blue", answer="red"):
    return {"id": "private-id", "image": image, "conversations": [
        {"from": "human", "value": prompt}, {"from": "gpt", "value": answer},
    ]}


def manifest(root, rows):
    (root / audit.MANIFEST).write_text(json.dumps(rows))


def run(root, name="audit", workers=2):
    return audit.verify(root, root / "cache", root / name, workers)


def records(root, name):
    return [json.loads(line) for line in (root / "audit" / "private" / name).read_text().splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_duplicates_preserve_order_and_bytes(data, monkeypatch):
    monkeypatch.setattr(audit, "BATCH", 2)
    first = data / "images" / "private.png"
    second = data / "images" / "other.png"
    Image.new("RGB", (9, 7), "red").save(second)
    (data / "images" / "copy.png").write_bytes(first.read_bytes())
    rows = [row(), row("images/other.png"), row(), row("images/copy.png"), row()]
    manifest(data, rows)
    result = run(data, workers=1)
    assert run(data, "repeat", 4) == result
    assert result["valid"] == result["decoded"] == result["rows"] == 5
    assert result["quarantined"] == 0
    assert result["duplicates"]["image_path"]["extra_rows"] == 2
    assert result["duplicates"]["image_bytes"]["extra_rows"] == 3
    assert result["duplicates"]["id"]["extra_rows"] == 4
    assert result["duplicates"]["question"]["unique"] == 1
    assert result["warnings"] == ["duplicate_inputs_observed"]
    private = data / "audit" / "private"
    assert json.loads((private / audit.MANIFEST).read_text()) == rows
    assert result["source_sha256"] == sha(data / audit.MANIFEST)
    assert result["valid_sha256"] == sha(private / audit.MANIFEST) == result["source_sha256"]
    assert result["index_sha256"] == sha(private / "index.jsonl")
    assert result["quarantine_sha256"] == sha(private / "quarantine.jsonl")
    assert records(data, "quarantine.jsonl") == []
    hashes = [sha(first), sha(second), sha(first), sha(first), sha(first)]
    idx = records(data, "index.jsonl")
    assert [r["source_index"] for r in idx] == list(range(5))
    assert [r["valid_index"] for r in idx] == list(range(5))
    assert [r["image_sha256"] for r in idx] == hashes
    assert result["ordered_images_sha256"] == hashlib.sha256(bytes.fromhex("".join(hashes))).hexdigest()
    assert json.loads((data / "audit" / "summary.json").read_text()) == result
    for p in [data / "audit", private, *private.iterdir()]:
        assert not p.stat().st_mode & 0o077
    with pytest.raises(FileExistsError):
        run(data)


def test_lengths_match_alignment_and_template(data):
    from textaware.data import AlignmentDataset, FlamingoProcessor
    import torch

    tok, _ = audit._tokenizer(data / "cache")
    rows = [row(answer="blue red"), row(prompt="  question blue <image>  ", answer="red blue red")]
    manifest(data, rows)
    report = run(data)
    processor = FlamingoProcessor.__new__(FlamingoProcessor)
    processor.tokenizer = tok
    processor.chat_options = {"enable_thinking": False}
    processor.question_aware = True
    processor.lookwhere_transform = lambda _: torch.zeros(3, 2, 2)
    dataset = AlignmentDataset.__new__(AlignmentDataset)
    dataset.data_dir, dataset.dataset, dataset.processor, dataset.max_seq_len = data, rows, processor, 2048
    for i, entry in enumerate(records(data, "index.jsonl")):
        example = dataset[i]
        sizes = entry["lengths"]
        assert sizes["full"] == len(example["input_ids"])
        assert sizes["prompt"] == int(example["labels"].eq(-100).sum())
        assert sizes["question"] == int(example["question_mask"].sum()) == 2
        assert sizes["answer"] == i + 2
        assert sizes["supervised"] == int(example["labels"].ne(-100).sum()) == sizes["answer"] + 1
    assert report["lengths"]["answer"]["histogram"] == {"2": 1, "3": 1}


def test_true_full_lengths_overflow_and_quarantine(data):
    # One user, marker, two question tokens, assistant, thought and trailing stop.
    rows = [row(answer=" ".join(["red"] * n)) for n in (2041, 2042, 1, 2250)]
    manifest(data, rows)
    report = run(data)
    assert report["overflow"] == report["quarantined"] == 2
    assert report["overflow_answers"] == {"complete": 1, "partial": 1, "absent": 0, "invalid_span": 0}
    assert report["lengths"]["full"]["histogram"] == {"2048": 1, "2049": 1, "8": 1, "2257": 1}
    assert report["lengths"]["full"]["p50"] == 2048
    assert report["lengths"]["full"]["p99"] == report["lengths"]["full"]["max"] == 2257
    assert report["lengths"]["valid_full"]["max"] == 2048
    assert [r["source_index"] for r in records(data, "index.jsonl")] == [0, 2]
    assert [r["source_index"] for r in records(data, "quarantine.jsonl")] == [1, 3]
    assert json.loads((data / "audit" / "private" / audit.MANIFEST).read_text()) == rows[::2]


def test_bad_images_and_containment(data):
    images = data / "images"
    (images / "broken.png").write_bytes(b"invalid")
    (images / "link").symlink_to("private.png")
    (images / "dirlink").symlink_to(images, target_is_directory=True)
    os.mkfifo(images / "pipe")
    unsafe = ["../images/private.png", "images/../images/private.png", "images//private.png",
              "images/./private.png", "images/link", "images/dirlink/private.png",
              "images\\private.png", "images/\x00bad", str(images / "private.png"), "images/pipe"]
    manifest(data, [row(v) for v in unsafe] + [row("images/broken.png"), row("images/missing.png"), row()])
    report = run(data)
    assert report["reasons"] == {"unsafe_path": len(unsafe), "decode_error": 1, "missing_image": 1}
    assert report["valid"] == report["decoded"] == 1
    assert report["lengths"]["full"]["count"] == len(unsafe) + 3
    assert records(data, "quarantine.jsonl")[-2]["image_sha256"] == sha(images / "broken.png")


def test_bad_turns_mask_and_prefix_checks(data, monkeypatch):
    reversed_roles = row()
    reversed_roles["conversations"].reverse()
    rows = [reversed_roles, {}, row(prompt="question"), row(prompt="<image><image> question"),
            row(answer="<image> red"), row(prompt=" <image>  "), row(answer="\n"),
            row(answer="red <|im_end|>"), row(prompt="<image> <think>"), row()]
    manifest(data, rows)
    result = run(data)
    assert result["valid"] == 1
    assert result["reasons"] == {"conversation": 2, "unsafe_path": 1, "marker": 3, "empty_question": 1,
                                 "empty_answer": 1, "control_token": 2}
    tok, _ = audit._tokenizer(data / "cache")
    monkeypatch.setattr(tok, "chat_template", tok.chat_template.replace("{{ messages[1]['content'] }}", "blue"))
    manifest(data, [row()])
    assert run(data, "changed")["reasons"] == {"answer_span": 1}
    tok.chat_template = "{% if add_generation_prompt %}blue {% endif %}" + tok.chat_template
    assert run(data, "mismatch")["reasons"] == {"prompt_prefix": 1}


def test_cli_no_private_output(data, capsys, monkeypatch):
    for key in ("HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "HF_HUB_DISABLE_PROGRESS_BARS",
                "TRANSFORMERS_VERBOSITY", "RAYON_NUM_THREADS"):
        monkeypatch.setenv(key, "1")
    manifest(data, [row(), row("images/secret-missing.png")])
    args = ["--data-dir", str(data), "--cache-dir", str(data / "cache"),
            "--output-dir", str(data / "out"), "--workers", "1"]
    assert audit.main(args) == 1
    text = (data / "out" / "summary.json").read_text() + capsys.readouterr().out
    for forbidden in ("private-id", "private.png", "secret-missing", "blue", "\"red\"", str(data)):
        assert forbidden not in text
    assert audit.main(args) == 2
    assert str(data) not in capsys.readouterr().err
    manifest(data, [row()])
    args[5] = str(data / "clean")
    assert audit.main(args) == 0
    assert json.loads(capsys.readouterr().out)["valid"] == 1


@pytest.mark.parametrize("value", ["[]", "{}", "[", '[{"image":"a","image":"b"}]', "[NaN]"])
def test_reject_broken_manifest(data, value):
    (data / audit.MANIFEST).write_text(value)
    with pytest.raises(ValueError):
        run(data)
    assert not (data / "audit").exists()


@pytest.mark.parametrize("workers", [0, -1, 129, True])
def test_reject_worker_bounds(data, workers):
    with pytest.raises(ValueError):
        run(data, workers=workers)


def test_truncated_prompt_and_no_valid_rows(data):
    manifest(data, [row(prompt="<image> " + "blue " * audit.LIMIT)])
    report = run(data)
    assert report["overflow"] == report["overflow_answers"]["absent"] == 1
    assert report["lengths"]["valid_full"] == {"count": 0, "histogram": {}}
    assert records(data, "index.jsonl") == []
    assert json.loads((data / "audit" / "private" / audit.MANIFEST).read_text()) == []


def test_special_only_spans_and_token_boundary(data):
    # A chat suffix cannot stand in for an empty content span.
    prefix = "<image> q "
    text = prefix + "a stop"
    args = ("<image> q", "a", prefix, text)
    offsets = [(0, 7), (8, 9), (10, 11), (12, 16)]
    ids = [1, 2, 3, 4]
    spans, reason = audit._spans(*args, ids[:2], ids, offsets, 1, {1, 3})
    assert not spans and reason == "answer_span"
    assert audit._spans(*args, ids[:2], ids, offsets, 1, {1, 2})[1] == "question_span"
    assert audit._spans(*args, [1, 4], ids, offsets, 1, {1})[1] == "prompt_prefix"
    assert audit._spans(*args, ids[:2], ids, offsets[:-1] + [(12, 17)], 1, {1})[1] == "token_offsets"
    assert audit._spans(*args, ids[:2], ids, offsets, 1, {1})[0]["answer"] == 1


def test_input_change_blocks_public_receipt(data, monkeypatch):
    manifest(data, [row()])
    original = audit._image

    def changing(*args):
        manifest(data, [row(answer="blue")])
        return original(*args)

    monkeypatch.setattr(audit, "_image", changing)
    with pytest.raises(RuntimeError, match="Manifest changed"):
        run(data)
    assert not (data / "audit" / "summary.json").exists()


def test_symlink_manifest_rejected(data):
    (data / audit.MANIFEST).symlink_to(data / "images" / "private.png")
    with pytest.raises(ValueError, match="manifest"):
        run(data)


def test_decimal_layout_and_original_prefix(data):
    names = ["00000/00000.jpg", "12/3456789.jpg", "images/nested/image.jpg"]
    for name in names:
        (data / name).parent.mkdir()
        Image.new("RGB", (9, 7), "blue").save(data / name)
    manifest(data, [row(name) for name in names])
    report = run(data)
    assert report["valid"] == report["decoded"] == 3
    assert report["quarantined"] == 0
    assert [r["image_sha256"] for r in records(data, "index.jsonl")] == [sha(data / name) for name in names]
    assert report["valid_sha256"] == report["source_sha256"]


def test_unprefixed_exact_ascii_and_no_symlinks(data):
    (data / "00").mkdir()
    (data / "00" / "1.jpg").symlink_to(data / "images" / "private.png")
    (data / "01").symlink_to(data / "00", target_is_directory=True)
    bad = ["00/1.jpg", "01/1.jpg", "00/1.JPG", "00/1.jpeg", "00/1.png", "00/1xjpg", "00/1.jpg\n",
           "00/1.jpg.bak", "00//1.jpg", "00/2/1.jpg", "00/../1.jpg", "/00/1.jpg", "./00/1.jpg",
           "a/1.jpg", "0/1a.jpg", "1.jpg", "０/1.jpg", "00/٣.jpg", "00\\1.jpg", "0/ 1.jpg"]
    manifest(data, [row(name) for name in bad] + [row("00/2.jpg")])
    assert run(data)["reasons"] == {"unsafe_path": len(bad), "missing_image": 1}
