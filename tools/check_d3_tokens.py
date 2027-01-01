"""D3 tokenizer qualification. Uses local tokenizer files and invented text and boxes only."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def make_manifest(root: Path):
    """A two-direction example for each aspect ratio, including letterbox boundaries."""
    from textaware.refcoco import FORMAT, Frame, digest, iou

    rows = []
    overlaps = []
    for width, height in ((80, 40), (40, 80), (518, 518), (401, 108), (108, 401), (517, 518)):
        frame = Frame(width, height)
        boxes = ([0, 0, width // 3, height], [width * 2 // 3, 0, width, height])
        answers = [frame.encode(box) for box in boxes]
        if len(set(answers)) != 2:
            raise ValueError("Codec collapsed the two synthetic boxes")
        for box, answer in zip(boxes, answers, strict=True):
            decoded = frame.decode(answer)
            if decoded is None or frame.encode(decoded) != answer:
                raise ValueError("Unstable coordinate round trip")
            overlaps.append(iou(decoded, box))
        rows.append(
            dict(
                size=[width, height],
                pairs=[[0, 1]],
                expressions=[
                    dict(text="the red bus on the left", box=boxes[0]),
                    dict(text="the blue car on the right", box=boxes[1]),
                ],
            )
        )
    dest = root / "engineering.jsonl"
    dest.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    (root / "audit.json").write_text(
        json.dumps(
            dict(format=FORMAT, splits={"engineering": {"sha256": digest(dest)}}), sort_keys=True
        )
    )
    return min(overlaps)


def check_generation(path, row):
    config = json.loads(path.read_text())
    if config.get("eos_token_id") != list(row["stop_ids"]) or config.get("pad_token_id") != row["pad"]:
        raise ValueError("unmatched generation settings")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--synthetic", action="store_true", required=True)
    parser.add_argument("--tokenizer-cache", type=Path, required=True)
    parser.add_argument("--also-nemotron", action="store_true", help="Independent engineering control")
    args = parser.parse_args(argv)
    # Require offline operation before the first import of any Hugging Face package.
    if os.environ.get("HF_HUB_OFFLINE") != "1" or not args.tokenizer_cache.is_dir():
        parser.error("Set HF_HUB_OFFLINE=1 and supply a populated local tokenizer cache")
    from huggingface_hub import constants, hf_hub_download

    from textaware.config import NEMOTRON, QWEN4B
    from tools.verify_refcoco_tokens import verify

    if not constants.HF_HUB_OFFLINE:
        raise RuntimeError("Hugging Face must be offline")
    with TemporaryDirectory() as name:
        root = Path(name)
        overlap = make_manifest(root)
        report = {}
        for alias in [QWEN4B, NEMOTRON] if args.also_nemotron else [QWEN4B]:
            row = verify(
                [
                    "--data-dir",
                    name,
                    "--engineering",
                    "--llm",
                    alias,
                    "--cache-dir",
                    str(args.tokenizer_cache),
                ]
            )
            if row["expressions"] != 12 or row["donor_checks"] != 12:
                raise ValueError("Incomplete synthetic token check")
            settings = hf_hub_download(row["model"], "generation_config.json",
                                       revision=row["tokenizer"], token=False,
                                       local_files_only=True, cache_dir=args.tokenizer_cache)
            check_generation(Path(settings), row)
            report[alias] = row
    print(
        json.dumps(
            dict(
                primary=QWEN4B,
                checks=report,
                min_coordinate_roundtrip_iou=overlap,
                source="synthetic",
                model_calls=0,
                training_updates=0,
                reader_qualified=False,
                scientific_release=False,
            ),
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
