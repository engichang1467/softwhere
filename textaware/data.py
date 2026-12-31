"""Shared TextAware processor and collator plus the legacy caption dataset.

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
    """LookWhere or SigLIP2 image processor + Qwen3 or Tiny Aya tokenizer.

    The ``<image>`` token is registered by
    ``TextAwareForConditionalGeneration.setup_tokenizer``, which also resizes
    the LLM embeddings. Pass this processor's tokenizer there before
    tokenizing anything.
    """

    def __init__(self, config):
        from textaware.config import DEFAULT_LLM, LLM_NAMES, NEMOTRON

        disable_thinking = config.llm_model_name in (LLM_NAMES[DEFAULT_LLM], LLM_NAMES[NEMOTRON])
        self.chat_options = {"enable_thinking": False} if disable_thinking else {}
        self.question_aware = config.selection_mode == "question_aware"
        self.lookwhere_transform = None
        if config.lookwhere_checkpoint:
            from softwhere_experiment_utils import image_transform

            self.lookwhere_transform = image_transform()
        else:
            self.image_processor = AutoImageProcessor.from_pretrained(
                config.vision_model_name, cache_dir=config.cache_dir
            )
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.llm_model_name, revision=config.llm_revision, cache_dir=config.cache_dir
        )

        if config.llm_model_name == LLM_NAMES[NEMOTRON]:
            # Generation pins pad=0 (<unk>), but the tokenizer leaves it unset.
            if self.tokenizer.pad_token_id not in (None, 0):
                raise ValueError("Unexpected Nemotron padding")
            self.tokenizer.pad_token_id = 0

    def __call__(self, text: str, images=None, **kwargs) -> dict[str, torch.Tensor]:
        out = dict(self.tokenizer(text, return_tensors="pt", **kwargs))
        if images is not None and self.lookwhere_transform is not None:
            batch = images if isinstance(images, (list, tuple)) else [images]
            out["pixel_values"] = torch.stack([self.lookwhere_transform(image) for image in batch])
        elif images is not None:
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
                **self.processor.chat_options,
            )
            prompt_text = tokenizer.apply_chat_template(
                [user], tokenize=False, add_generation_prompt=True, **self.processor.chat_options
            )
        else:
            full_text = prompt + response
            prompt_text = prompt

        token_options = {}
        if self.processor.chat_options:
            if not full_text.startswith(prompt_text):
                raise ValueError("Qwen3 chat template did not preserve the generation prompt")
            token_options["add_special_tokens"] = False
        extra = dict(token_options)
        if self.processor.question_aware:
            # Locate user content in the prompt alone. Searching the entire
            # conversation could accidentally match a repeated answer.
            content = prompt.strip()
            start = prompt_text.find(content)
            if (not content or start < 0 or prompt_text.count(content) != 1
                    or not full_text.startswith(prompt_text[:start + len(content)])):
                raise ValueError("Cannot uniquely locate question in rendered prompt")
            extra["return_offsets_mapping"] = True

        processed = self.processor(
            full_text, images=image, truncation=True, max_length=self.max_seq_len, **extra
        )
        input_ids = processed["input_ids"].squeeze(0)
        prompt_ids = self.processor(prompt_text, **token_options)["input_ids"][0]
        num_prompt_tokens = len(prompt_ids)
        if self.processor.chat_options and (len(input_ids) <= num_prompt_tokens
                                            or not torch.equal(input_ids[:num_prompt_tokens], prompt_ids)):
            raise ValueError("Truncated or inconsistent Qwen3 prompt leaves no reliable answer span")
        labels = input_ids.clone()
        labels[:num_prompt_tokens] = -100
        item = {
            "input_ids": input_ids,
            "attention_mask": processed["attention_mask"].squeeze(0),
            "pixel_values": processed["pixel_values"].squeeze(0),
            "labels": labels,
        }
        if self.processor.question_aware:
            left, right = processed["offset_mapping"].squeeze(0).unbind(-1)
            mask = (left >= start) & (right <= start + len(content)) & (right > left)
            # Qwen tokenizes the newline beside <image> separately.
            mask &= torch.tensor([bool(full_text[a:b].strip()) for a, b in zip(left.tolist(), right.tolist())])
            mask &= ~torch.isin(input_ids, torch.tensor(tokenizer.all_special_ids, dtype=input_ids.dtype))
            item["question_mask"] = mask & labels.eq(-100) & item["attention_mask"].bool()
        return item


def collate_fn(batch, pad_token_id: int) -> dict[str, torch.Tensor | None]:
    pad = torch.nn.utils.rnn.pad_sequence
    images = [item["pixel_values"] for item in batch if item["pixel_values"] is not None]
    result = {
        "input_ids": pad([b["input_ids"] for b in batch], batch_first=True, padding_value=pad_token_id),
        "attention_mask": pad([b["attention_mask"] for b in batch], batch_first=True, padding_value=0),
        "pixel_values": torch.stack(images) if images else None,
        "labels": pad([b["labels"] for b in batch], batch_first=True, padding_value=-100),
    }
    if any("question_mask" in b for b in batch):
        result["question_mask"] = pad(
            [b["question_mask"] for b in batch], batch_first=True, padding_value=False
        )
    if any("selector_input_ids" in b for b in batch):
        for key, fill in (("selector_input_ids", pad_token_id), ("selector_attention_mask", 0),
                          ("selector_question_mask", False)):
            result[key] = pad([b[key] for b in batch], batch_first=True, padding_value=fill)
    return result
