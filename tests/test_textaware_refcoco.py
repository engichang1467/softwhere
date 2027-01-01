"""No network, COCO files or pretrained model downloads required."""

import json
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

pytest.importorskip("transformers")
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

from test_ablation_features import weights  # noqa: F401
from test_textaware_qwen3 import tiny_qwen
from textaware import data, train
from textaware.evaluate_refcoco import contrasts, main as replay, raster
from textaware.refcoco import Alignment, Frame, Images, iou, load_manifest, prompt
from tools.prepare_refcoco import prepare


@pytest.mark.parametrize("size", [(401, 108), (108, 401), (517, 518), (518, 517)])
def test_frame(size):
    frame = Frame(*size)
    assert frame.pixels(Image.new("RGB", size)).shape == (3, 518, 518)
    for box in [(0, 0, *size), (5, 1, 54, 61)]:
        assert iou(frame.decode(frame.encode(box)), box) > .97
    w, h = size
    assert frame.decode(frame.encode((w-1, h-1, w, h))) is not None
    for text in ["", "box [000,000,999,999]", "[999,000,000,999]", "[000,000,1000,999]", "[001,001,001,002]"]:
        assert frame.decode(text) is None
        assert iou(None, (0, 0, 1, 1)) == 0


def sources(root):
    images, annotations, refs = [], [], []
    for i, split in enumerate(["train"]*6 + ["val", "testA", "testB"]):
        name = f"COCO_train2014_{i:012}.jpg"
        images.append(dict(id=i, width=80, height=40, file_name=name))
        Image.new("RGB", (80, 40), (25*i, 20, 0)).save(root/name)
        for j, text in enumerate(["red bus", "blue car"]):
            k = 2*i+j
            annotations.append(dict(id=k, image_id=i, bbox=[50*j, 0, 30, 40]))
            refs.append(dict(ref_id=k, image_id=i, ann_id=k, split=split,
                             sentences=[dict(sent_id=2*k, sent=text), dict(sent_id=2*k+1, sent=text)]))
    return dict(images=images, annotations=annotations), refs


@pytest.fixture
def prepared(tmp_path):
    instances, refs = sources(tmp_path)
    root = tmp_path/"prepared"
    result = prepare(instances, refs, tmp_path, root, engineering=1)
    assert result == prepare(instances, refs, tmp_path, root, engineering=1)
    assert result["splits"]["fit"]["images"] == 4
    assert result["splits"]["fit"]["pairs"] == 8
    return root


def test_leaks_and_tampering(tmp_path, prepared):
    instances, refs = sources(tmp_path)
    refs[0]["split"] = "testA"
    with pytest.raises(ValueError, match="multiple splits"):
        prepare(instances, refs, tmp_path, prepared, engineering=1)
    refs[0]["split"] = "train"
    (tmp_path/instances["images"][-1]["file_name"]).write_bytes(
        (tmp_path/instances["images"][0]["file_name"]).read_bytes())
    with pytest.raises(ValueError, match="Duplicate photo"):
        prepare(instances, refs, tmp_path, prepared, engineering=1)
    # Only the engineering image and a test image share bytes here.
    # Use two engineering images to leave one after quarantine.
    audit = prepare(instances, refs, tmp_path, tmp_path/"clean", engineering=2, quarantine=True)
    assert audit["quarantine"] == [dict(excluded=0, split="engineering", retained=8,
                                         retained_split="testB", exact=True)]
    assert [r["image_id"] for r in load_manifest(tmp_path/"clean", "engineering")] == [1]
    images = Images(prepared)
    (prepared/images.rows[0]["image"]).write_bytes(b"modified")
    with pytest.raises(ValueError, match="image changed"):
        images[0]
    (prepared/"fit.jsonl").write_text("")
    with pytest.raises(ValueError, match="manifest changed"):
        load_manifest(prepared, "fit")


def tokenizer(*args, vocab_size=10, **kwargs):
    vocab = ["[PAD]", "[UNK]", "user", "assistant", "red", "bus", "blue", "car",
             *(Frame(80, 40).encode([x, 0, x + 30, 40]) for x in (0, 50))]
    vocab.extend(f"unused_{i}" for i in range(len(vocab), vocab_size))
    backend = Tokenizer(models.WordLevel(dict(zip(vocab, range(len(vocab)))), unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]")
    tok.chat_template = ("user {{ messages[0]['content'] }} assistant "
                         "{% if messages|length > 1 %}{{ messages[1]['content'] }}{% endif %}")
    tok.add_special_tokens({"additional_special_tokens": ["<image>"]})
    return tok


def test_expression_only_and_donor(prepared):
    tok = tokenizer()
    processor = SimpleNamespace(tokenizer=tok, chat_options={})
    c = Alignment(processor, prepared, 64, "C")
    x = Alignment(processor, prepared, 64, "X")
    assert len(c) == len(x) == 16
    assert len(c.images) == 4
    first, donor = c[0], x[0]
    for k in first:
        assert torch.equal(first[k], donor[k])
    assert tok.decode(first["input_ids"][first["question_mask"]]) == "red bus"
    assert tok.decode(donor["selector_input_ids"][donor["selector_question_mask"]]) == "blue car"
    assert first["labels"][first["question_mask"]].eq(-100).all()
    assert torch.equal(first["input_ids"][:-1], prompt(processor, "red bus")["input_ids"])
    padded = train._fixed_collate([donor, x[1]], pad_token_id=0, length=64)
    assert padded["selector_input_ids"].shape == (2, 64)
    assert not (padded["selector_question_mask"] & ~padded["selector_attention_mask"].bool()).any()
    with pytest.raises(ValueError, match="exceeds"):
        Alignment(processor, prepared, 3)[0]


def test_default_and_invalid_arms():
    args = ["--data-dir", "x", "--lookwhere-checkpoint", "lookwhere_dinov2.pt"]
    cfg = train.parse_args(args)
    assert cfg.dataset == "refcoco" and cfg.connector_type == "mlp" and cfg.fixed_padding
    assert train.parse_args(args + ["--arms", *"ABCDX"]).arms == list("ABCDX")
    with pytest.raises(SystemExit):
        train.parse_args(args + ["--dataset", "llava-pretrain", "--arms", "X"])


def test_paired_and_order():
    indices = torch.tensor([[2, 0, 1]])
    assert raster(indices[:, :, None], indices).flatten().tolist() == [0, 1, 2]
    scores = {}
    for seed in (42, 43):
        for arm, condition in (("A", "matched"), ("C", "matched"), ("C", "swapped")):
            scores[seed, arm, condition] = torch.full((5,), float((arm, condition) == ("C", "matched"))).numpy()
        scores[seed, "B", "matched"] = torch.full((5,), 0.25).numpy()
        scores[seed, "D", "matched"] = torch.full((5,), 0.75).numpy()
        scores[seed, "D", "swapped"] = torch.ones(5).numpy()
    gated = contrasts(scores, "gated")
    for seed in (42, 43):
        assert gated[f"{seed}/D-B"]["delta_pp"] == 50
        assert gated[f"{seed}/D-swap"]["delta_pp"] == -25
    results = contrasts(scores)
    assert len(results) == 4
    assert all(c["adjusted_pp"] == [100, 100] for c in results.values())


def test_grounding_pilot_and_replay(prepared, weights, tmp_path, monkeypatch):
    monkeypatch.setattr(data.AutoTokenizer, "from_pretrained", tokenizer)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained",
                        lambda *a, **kw: AutoModelForCausalLM.from_config(tiny_qwen()))
    common = ["--data-dir", str(prepared), "--device", "cpu", "--lookwhere-checkpoint", str(weights[0])]
    args = [*common, "--output-dir", str(tmp_path), "--arms", *"ABCDX", "--cross-attn-every-n-layers", "2",
            "--batch-size", "1",
            "--num-workers", "0", "--grad-acc-steps", "1", "--distill-steps", "1", "--max-steps", "2",
            "--wandb-mode", "disabled", "--max-seq-len", "48", "--check-answer-every", "1"]
    train.main([*args, "--stop-after-updates", "1"])
    train.main(args)
    for arm in "ABCDX":
        run = tmp_path/"seed-42"/f"seed-42-{arm}"
        assert (run/"checkpoint_1.pt").exists()
        assert (run/"checkpoint_2.pt").exists()
        metrics = [json.loads(line) for line in (run/"metrics.jsonl").read_text().splitlines()]
        assert [row["train/step"] for row in metrics] == [1, 2]
        assert all(row["probe/answer_head_grad"] > 0 for row in metrics)
        if arm in "BD":
            assert all(row["probe/attention_gate"] > 0 for row in metrics)
            assert all(("probe/answer_question_grad" in row) == (arm == "D") for row in metrics)
    output = tmp_path/"report"
    replay([*common, "--pilot", str(tmp_path), "--output", str(output), "--seeds", "42", "--update", "2"])
    report = json.loads((output/"report.json").read_text())
    assert len(report["contrasts"]) == 2 and report["images"] == 1
    assert report["means"]["42-A"]["matched/jaccard"] == 1
    assert "42" in report["controls"]
    assert set(report["gated_contrasts"]) == {"42/D-B", "42/D-swap"}
    assert report["means"]["42-B"]["matched/jaccard"] == 1
    assert "swapped_raster/correct" in report["means"]["42-D"]
    assert "text_only/correct" in report["means"]["42-B"]
    assert report["matched_by_size"]["42-C"]["medium"]["expressions"] == 4
    for full in (False, True):
        gated = tmp_path / f"gated-{full}"
        replay([*common, "--pilot", str(tmp_path), "--output", str(gated), "--seeds", "42",
                "--update", "2", "--arms", "B", "D", *(["--full"] if full else [])])
        result = json.loads((gated / "report.json").read_text())
        assert set(result["means"]) == {"42-B", "42-D"}
        assert "contrasts" not in result and "controls" not in result
        assert ("gated_contrasts" in result) == (not full)
        assert ("swapped/correct" in result["means"]["42-D"]) == (not full)
    with (prepared/"audit.json").open("a") as f:
        f.write(" ")
    with pytest.raises(ValueError, match="protocol changed"):
        train.main(args)


def test_overfit_pair_requires_engineering(tmp_path):
    instances, refs = sources(tmp_path)
    root = tmp_path/"overfit"
    with pytest.raises(ValueError, match="engineering only"):
        prepare(instances, refs, tmp_path, root, engineering=1, overfit_pair=True)
    audit = prepare(instances, refs, tmp_path, root, engineering=1, smoke=True, overfit_pair=True)
    assert set(audit["splits"]) == {"engineering"}
    rows = load_manifest(root, "engineering")
    assert len(rows) == 1 and rows[0]["pairs"] == [[0, 1]] and len(rows[0]["expressions"]) == 2
    with pytest.raises(ValueError, match="split"):
        load_manifest(root, "fit")


def test_lmms_validation_is_audit_only(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tools.prepare_refcoco import check_release, group

    instances, refs = sources(tmp_path)
    file = tmp_path/"val-000.parquet"
    pq.write_table(pa.Table.from_pylist([
        dict(file_name="COCO_train2014_000000000000_1.jpg", question_id="0", answer=["red bus"],
             bbox=[0., 0., 30., 40.]),
        dict(file_name="COCO_train2014_000000000006_1.jpg", question_id="12", answer=["missing"],
             bbox=[0., 0., 30., 40.]),
        dict(file_name="COCO_train2014_000000000006_1.jpg", question_id="12", answer=["red bus"],
             bbox=[0., 0., 10., 40.]),
    ]), file)
    counts = check_release([file], group(instances, refs))
    assert counts["matched_box_train"] == counts["matched_box_val"] == 1
    assert counts["missing_expression"] == counts["unresolved_box"] == 1


def test_decode_failure_categories():
    frame = Frame(640, 320)
    assert frame.parse("invalid") == (None, "syntax")
    assert frame.parse("[010,025,009,030]") == (None, "nonpositive_extent")
    assert frame.parse("[010,025,090,030]") == (None, "outside_image")
    assert frame.parse("[010,300,090,500]")[1] is None


@pytest.mark.parametrize("size", [10, 208])
def test_fixture_boxes_have_distinct_non_unknown_tokens(size):
    tok = tokenizer(vocab_size=size)
    answers = [Frame(80, 40).encode([x, 0, x+30, 40]) for x in (0, 50)]
    assert answers == ["[000,249,375,748]", "[624,249,999,748]"]
    ids = [tok.encode(s, add_special_tokens=False) for s in answers]
    assert ids[0] != ids[1] and all(len(z)==1 and tok.unk_token_id not in z for z in ids)
    assert [tok.decode(z) for z in ids] == answers
