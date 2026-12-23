"""Check actual training token spans and lengths without loading any weights."""

import argparse
import json
from pathlib import Path

from textaware.config import TextAwareConfig
from textaware.data import FlamingoProcessor
from textaware.refcoco import Alignment, digest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--engineering", action="store_true")
    parser.add_argument("--cache-dir")
    parser.add_argument("--max-seq-len", type=int, default=128)
    args = parser.parse_args(argv)
    config = TextAwareConfig(lookwhere_checkpoint="lookwhere_dinov2.pt", cache_dir=args.cache_dir)
    processor = FlamingoProcessor(config)
    processor.tokenizer.add_special_tokens({"additional_special_tokens": [config.image_token]})
    split = "engineering" if args.engineering else "fit"
    data = Alignment(processor, args.data_dir, args.max_seq_len, split=split)
    maximum = answer_max = 0
    for i in range(len(data)):
        tokens = data.tokens(i)
        maximum = max(maximum, len(tokens["input_ids"]))
        answer_max = max(answer_max, int(tokens["labels"].ne(-100).sum()))
    if answer_max > 24:
        raise ValueError("Answer exceeds the evaluation generation budget")
    print(json.dumps(dict(split=split, expressions=len(data), max_length=maximum, max_answer_length=answer_max,
                          tokenizer=config.llm_revision, audit=digest(args.data_dir/"audit.json"))))


if __name__ == "__main__":
    main()
