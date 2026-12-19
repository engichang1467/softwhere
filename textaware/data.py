"""LLaVA-Pretrain caption alignment data for the TextAware Flamingo VLM.

Ported from expedition-tayavision ``pipeline/data.py`` and
``src/processing.py``. Each image keeps exactly one ``<image>`` marker token
in the text: vision enters through cross-attention, not the sequence.
"""

from __future__ import annotations

from pathlib import Path

import torch
from datasets import Dataset as HFDataset
from PIL import Image
from transformers import AutoImageProcessor, AutoTokenizer


class FlamingoProcessor:
    """SigLIP2 image processor + Tiny Aya tokenizer.

    The ``<image>`` token is registered by
    ``TextAwareForConditionalGeneration.setup_tokenizer``, which also resizes
    the LLM embeddings. Pass this processor's tokenizer there before
    tokenizing anything.
    """

    def __init__(self, config):
        self.image_processor = AutoImageProcessor.from_pretrained(
            config.vision_model_name, cache_dir=config.cache_dir
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.llm_model_name, cache_dir=config.cache_dir
        )

    def __call__(self, text: str, images=None, **kwargs) -> dict[str, torch.Tensor]:
        out = dict(self.tokenizer(text, return_tensors="pt", **kwargs))
        if images is not None:
            out["pixel_values"] = self.image_processor(
                images=images, return_tensors="pt"
            )["pixel_values"]
        return out


class AlignmentDataset(torch.utils.data.Dataset):
    """LLaVA-Pretrain image-caption pairs, loss on the caption only."""

    def __init__(self, processor: FlamingoProcessor, data_dir: str | Path, max_seq_len: int = 2048):
        self.data_dir = Path(data_dir)
        # Arrow-backed: the first call converts JSON once, later calls memory-map.
        self.dataset = HFDataset.from_json(str(self.data_dir / "blip_laion_cc_sbu_558k.json"))
        self.processor = processor
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        image = Image.open(self.data_dir / item["image"]).convert("RGB")
        prompt = item["conversations"][0]["value"]
        response = item["conversations"][1]["value"]

        tokenizer = self.processor.tokenizer
        if tokenizer.chat_template is not None:
            user = {"role": "user", "content": prompt}
            full_text = tokenizer.apply_chat_template(
                [user, {"role": "assistant", "content": response}],
                tokenize=False,
                add_generation_prompt=False,
            )
            prompt_text = tokenizer.apply_chat_template(
                [user], tokenize=False, add_generation_prompt=True
            )
        else:
            full_text = prompt + response
            prompt_text = prompt

        processed = self.processor(
            full_text, images=image, truncation=True, max_length=self.max_seq_len
        )
        input_ids = processed["input_ids"].squeeze(0)
        num_prompt_tokens = self.processor(prompt_text)["input_ids"].shape[-1]
        labels = input_ids.clone()
        labels[:num_prompt_tokens] = -100
        return {
            "input_ids": input_ids,
            "attention_mask": processed["attention_mask"].squeeze(0),
            "pixel_values": processed["pixel_values"].squeeze(0),
            "labels": labels,
        }


def collate_fn(batch, pad_token_id: int) -> dict[str, torch.Tensor | None]:
    pad = torch.nn.utils.rnn.pad_sequence
    images = [item["pixel_values"] for item in batch if item["pixel_values"] is not None]
    return {
        "input_ids": pad([b["input_ids"] for b in batch], batch_first=True, padding_value=pad_token_id),
        "attention_mask": pad([b["attention_mask"] for b in batch], batch_first=True, padding_value=0),
        "pixel_values": torch.stack(images) if images else None,
        "labels": pad([b["labels"] for b in batch], batch_first=True, padding_value=-100),
    }
