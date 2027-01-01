"""Check actual training token spans and lengths without loading any weights."""

import argparse
import hashlib
import json
from pathlib import Path

from textaware.config import (DEFAULT_LLM, LLM_NAMES, NEMOTRON, QWEN4B, REFCOCO_STOPS, REFCOCO_LLMS,
                              TextAwareConfig, decoder_identity)
from textaware.data import FlamingoProcessor
from textaware.refcoco import Alignment, Frame, INSTRUCTION, digest, prompt
from textaware.train import _fixed_collate


def verify(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--engineering", action="store_true")
    parser.add_argument("--llm", choices=REFCOCO_LLMS, default=DEFAULT_LLM)
    parser.add_argument("--cache-dir")
    parser.add_argument("--max-seq-len", type=int, default=128)
    args = parser.parse_args(argv)
    if args.llm != DEFAULT_LLM and not args.engineering:
        parser.error("Use the engineering split for the bounded decoder checks")
    if args.llm == NEMOTRON and args.max_seq_len != 128:
        parser.error("Nemotron token verification requires 128 tokens")
    config = TextAwareConfig(llm_model_name=LLM_NAMES[args.llm],
                             lookwhere_checkpoint="lookwhere_dinov2.pt", cache_dir=args.cache_dir)
    processor = FlamingoProcessor(config)
    processor.tokenizer.add_special_tokens({"additional_special_tokens": [config.image_token]})
    tok = processor.tokenizer
    marker = tok.convert_tokens_to_ids(config.image_token)
    stops = REFCOCO_STOPS[config.llm_model_name]
    template_sha256 = hashlib.sha256(tok.chat_template.encode()).hexdigest()
    expected = decoder_identity(config).get("tokenizer")
    if args.llm == DEFAULT_LLM:
        # Preserve the legacy control checkpoint payload while auditing its actual tokenizer.
        expected = dict(image_token_id=151669,
                        template_sha256="a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8")
    if (marker != expected["image_token_id"] or template_sha256 != expected["template_sha256"]):
        raise ValueError("Unexpected image marker or chat template")
    instruct = args.llm == QWEN4B
    options = {} if instruct else {"enable_thinking": False}
    eos_pad = (stops[-1], expected["pad_id"]) if args.llm == NEMOTRON else stops
    if ((tok.eos_token_id, tok.pad_token_id) != eos_pad or marker in stops
            or tok.encode(config.image_token, add_special_tokens=False) != [marker]
            or marker not in tok.all_special_ids or processor.chat_options != options):
        raise ValueError("Unexpected special tokens or thinking mode")
    split = "engineering" if args.engineering else "fit"
    data = Alignment(processor, args.data_dir, args.max_seq_len, split=split)
    maximum = answer_max = 0
    for i in range(len(data)):
        tokens = data.tokens(i)
        row_index, recipient, _ = data.indices[i]
        row = data.images.rows[row_index]
        ref = row["expressions"][recipient]
        frame = Frame(*row["size"])
        answer = frame.encode(ref["box"])
        batch = _fixed_collate([dict(tokens, pixel_values=None)], pad_token_id=tok.pad_token_id,
                               length=args.max_seq_len)
        ids = batch["input_ids"][0]
        labels = batch["labels"][0]
        supervised = labels.ne(-100)
        target = labels[supervised].tolist()
        question = tok.decode(ids[batch["question_mask"][0]])
        length = len(tokens["input_ids"])
        if (not batch["attention_mask"][0, :length].eq(1).all()
                or batch["attention_mask"][0, length:].any()
                or not ids[length:].eq(tok.pad_token_id).all()
                or supervised[length:].any() or batch["question_mask"][0, length:].any()
                or not supervised[length-len(target):length].all()):
            raise ValueError(f"Invalid attention, label or padding mask at index {i}")
        prefix = tok.apply_chat_template(
            [{"role": "user", "content": "<image>\n" + INSTRUCTION + ref["text"]}],
            tokenize=False, add_generation_prompt=True, **processor.chat_options,
        )
        if ids[:int(supervised.long().argmax())].tolist() != tok(prefix, add_special_tokens=False)["input_ids"]:
            raise ValueError(f"Unexpected decoder prefix at index {i}")
        if len(target) > 24:
            raise ValueError("Answer exceeds the evaluation generation budget")
        if instruct:
            valid_prefix = prefix.endswith("<|im_start|>assistant\n") and "<think>" not in prefix and "</think>" not in prefix
        elif args.llm == NEMOTRON:
            valid_prefix = prefix.endswith("<think></think>")
        else:
            valid_prefix = prefix.endswith("<think>\n\n</think>\n\n")
        if ("".join(question.split()) != "".join(ref["text"].split()) or answer in prefix or ids.eq(marker).sum() != 1
                or not valid_prefix
                or not labels[supervised].equal(ids[supervised])
                or target != tok(answer + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
                or tok.eos_token_id not in target or tok.decode(target, skip_special_tokens=True).strip() != answer
                or frame.decode(answer) is None):
            raise ValueError(f"Inconsistent RefCOCO token or box contract at index {i}")
        maximum = max(maximum, len(tokens["input_ids"]))
        answer_max = max(answer_max, int(tokens["labels"].ne(-100).sum()))
    donors = Alignment(processor, args.data_dir, args.max_seq_len, arm="X", split=split)
    for i, (row_index, recipient, donor) in enumerate(donors.indices):
        row = donors.images.rows[row_index]
        ref, other = (row["expressions"][index] for index in (recipient, donor))
        tokens = donors.tokens(i)
        answer = Frame(*row["size"]).encode(ref["box"])
        recipient_tokens = prompt(processor, ref["text"], answer=answer)
        selector = prompt(processor, other["text"])
        batch = _fixed_collate([dict(tokens, pixel_values=None)], pad_token_id=tok.pad_token_id,
                               length=args.max_seq_len)
        ids = batch["selector_input_ids"][0]
        mask = batch["selector_question_mask"][0]
        used = batch["selector_attention_mask"][0].bool()
        length = len(selector["input_ids"])
        if ("selector_labels" in tokens or not used[:length].all() or used[length:].any()
                or not ids[length:].eq(tok.pad_token_id).all()
                or ref["text"] == other["text"] or ids.eq(marker).sum() != 1 or (mask & ~used).any()
                or "".join(tok.decode(ids[mask]).split()) != "".join(other["text"].split())
                or any(not tokens[k].equal(v) for k, v in recipient_tokens.items())
                or any(not tokens["selector_"+k].equal(v) for k, v in selector.items())):
            raise ValueError(f"Inconsistent donor isolation at index {i}")
    return dict(split=split, expressions=len(data), donor_checks=len(donors), max_length=maximum, max_answer_length=answer_max,
                          model=config.llm_model_name, tokenizer=config.llm_revision,
                          template_sha256=template_sha256,
                          marker=marker, pad=tok.pad_token_id, stop_ids=stops, audit=digest(args.data_dir/"audit.json"))


def main(argv=None):
    print(json.dumps(verify(argv)))


if __name__ == "__main__":
    main()
