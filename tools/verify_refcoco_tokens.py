"""Check actual training token spans and lengths without loading any weights."""

import argparse
import hashlib
import json
from pathlib import Path

from textaware.config import DEFAULT_LLM, LLM_NAMES, NEMOTRON, REFCOCO_STOPS, TextAwareConfig, decoder_identity
from textaware.data import FlamingoProcessor
from textaware.refcoco import Alignment, Frame, digest, prompt
from textaware.train import _fixed_collate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--engineering", action="store_true")
    parser.add_argument("--llm", choices=(DEFAULT_LLM, NEMOTRON), default=DEFAULT_LLM)
    parser.add_argument("--cache-dir")
    parser.add_argument("--max-seq-len", type=int, default=128)
    args = parser.parse_args(argv)
    if args.llm == NEMOTRON and (not args.engineering or args.max_seq_len != 128):
        parser.error("Nemotron token verification requires --engineering and 128 tokens")
    config = TextAwareConfig(llm_model_name=LLM_NAMES[args.llm],
                             lookwhere_checkpoint="lookwhere_dinov2.pt", cache_dir=args.cache_dir)
    processor = FlamingoProcessor(config)
    processor.tokenizer.add_special_tokens({"additional_special_tokens": [config.image_token]})
    tok = processor.tokenizer
    marker = tok.convert_tokens_to_ids(config.image_token)
    stops = REFCOCO_STOPS[config.llm_model_name]
    template_sha256 = hashlib.sha256(tok.chat_template.encode()).hexdigest()
    expected = decoder_identity(config).get("tokenizer")
    if expected and (marker != expected["image_token_id"] or template_sha256 != expected["template_sha256"]):
        raise ValueError("Unexpected Nemotron image marker or chat template")
    eos_pad = (stops[-1], expected["pad_id"]) if expected else stops
    suffix = "<think></think>" if expected else "<think>\n\n</think>\n\n"
    if ((tok.eos_token_id, tok.pad_token_id) != eos_pad or marker in stops
            or tok.encode(config.image_token, add_special_tokens=False) != [marker]
            or marker not in tok.all_special_ids or processor.chat_options != {"enable_thinking": False}):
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
        prefix = tok.decode(ids[:int(supervised.long().argmax())])
        length = len(tokens["input_ids"])
        if (not batch["attention_mask"][0, :length].eq(1).all()
                or batch["attention_mask"][0, length:].any()
                or not ids[length:].eq(tok.pad_token_id).all()
                or supervised[length:].any() or batch["question_mask"][0, length:].any()
                or not supervised[length-len(target):length].all()):
            raise ValueError(f"Invalid attention, label or padding mask at index {i}")
        if ("".join(question.split()) != "".join(ref["text"].split()) or answer in prefix or ids.eq(marker).sum() != 1
                or not prefix.endswith(suffix)
                or not labels[supervised].equal(ids[supervised])
                or target != tok(answer + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
                or tok.eos_token_id not in target or tok.decode(target, skip_special_tokens=True).strip() != answer
                or frame.decode(answer) is None):
            raise ValueError(f"Inconsistent RefCOCO token or box contract at index {i}")
        maximum = max(maximum, len(tokens["input_ids"]))
        answer_max = max(answer_max, int(tokens["labels"].ne(-100).sum()))
    paired = Alignment(processor, args.data_dir, args.max_seq_len, arm="X", split=split)
    for i, (row_index, recipient, donor) in enumerate(paired.indices):
        row = paired.images.rows[row_index]
        expressions = row["expressions"]
        tokens = paired.tokens(i)
        answer = Frame(*row["size"]).encode(expressions[recipient]["box"])
        recipient_prompt = prompt(processor, expressions[recipient]["text"], answer=answer)
        donor_prompt = prompt(processor, expressions[donor]["text"])
        batch = _fixed_collate([dict(tokens, pixel_values=None)], pad_token_id=tok.pad_token_id,
                               length=args.max_seq_len)
        length = len(donor_prompt["input_ids"])
        if (batch["selector_question_mask"][0, length:].any()
                or batch["selector_attention_mask"][0, length:].any()
                or not batch["selector_input_ids"][0, length:].eq(tok.pad_token_id).all()
                or any(not tokens[k].equal(v) for k, v in recipient_prompt.items())
                or any(not tokens["selector_"+k].equal(v) for k, v in donor_prompt.items())
                or "selector_labels" in tokens):
            raise ValueError(f"Donor leaked into the decoder or received labels at index {i}")
    if answer_max > 24:
        raise ValueError("Answer exceeds the evaluation generation budget")
    print(json.dumps(dict(split=split, expressions=len(data), max_length=maximum, max_answer_length=answer_max,
                          model=config.llm_model_name, tokenizer=config.llm_revision,
                          template_sha256=template_sha256,
                          marker=marker, pad=tok.pad_token_id, stop_ids=stops, audit=digest(args.data_dir/"audit.json"))))


if __name__ == "__main__":
    main()
