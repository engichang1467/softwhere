"""Frozen Qwen3-4B formatting control, without a trained visual connector.

The only permitted prompts are the first engineering image's three pairs.
Compare the entire generated sequence with independent uncached greedy steps.
No images, model adaptations, reference scoring or projected boxes are exported.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from textaware.refcoco import Frame, INSTRUCTION, digest, load_manifest, prompt

BASE = "Qwen/Qwen3-4B-Instruct-2507"
REV = "cdbee75f17c01a7cc42f958dc650907174af0554"
MANIFEST = "c0014117d7937cd0f5be013cafa3afa669ff3147bc04513ce30f7adcd9cd8a12"
AUDIT = "239a4cc145f3368e92dab1ca43ae0f9ebb8ab2fac181766d885ce26822586d73"
TEMPLATE = "64f85b198065d0fba2a81f37e10ed68161ce2c19a754c7100e67e0ca2ee9c326"
SHARDS = (
    "75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6",
    "0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1",
    "7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d",
)
FILES = {
    "config.json": "5beea1a4a34c62782bfb2f911c606741a3bab8f92d80a118fa053c28af12e8ba",
    "generation_config.json": "835fffe355c9438e7a25be099b3fccaa98350b83451f9fd2d99512e74f1ade48",
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
    "model.safetensors.index.json": "d6c42883a895dfef5b0080ed2116a1bcd764f558406b98923d675978a1abf29c",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "a62ff0a2472a0fa1b8eaabcb57c59b58afa42a22831dc141400b6e0cf2b65ce3",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}
MARKER = 151669
STOPS = (151645, 151643)
LIMIT = 24
FORMAT_ONLY = ("Output only one bounding box. Use exactly three decimal digits per coordinate, "
               "zero padded from 000 to 999, in [xxx,yyy,xxx,yyy] order. "
               "No spaces, explanation or other text.\n")


def require(test, reason):
    if not test:
        raise ValueError(reason)


def prompts(processor, expression, marker, strict):
    if not strict:
        return prompt(processor, expression, visual=marker)["input_ids"][None]
    content = ("<image>\n" if marker else "") + FORMAT_ONLY + expression
    text = processor.tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    return processor.tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]


def classify(tok, frame, tokens):
    require(0 < len(tokens) <= LIMIT and MARKER not in tokens and not set(tokens[:-1]) & set(STOPS),
            "malformed continuation")
    ended = tokens[-1] in STOPS
    require(ended or len(tokens) == LIMIT, "premature termination")
    clean = tokens[:-1] if ended else tokens
    parts = [tok.decode(clean[:i], skip_special_tokens=True) for i in range(1, len(clean)+1)]
    text = parts[-1] if parts else ""
    box, reason = frame.parse(text)
    return dict(category=reason or "valid", cutoff=not ended, eos=ended,
                early=ended and len(tokens) < LIMIT, steps=len(tokens),
                valid_prefix_lost=box is None and any(frame.decode(p) is not None for p in parts),
                leading_bracket=text.lstrip().startswith("["))


@torch.inference_mode()
def compare(model, ids, tok, frame):
    run = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=LIMIT,
                         use_cache=False, do_sample=False, num_beams=1, suppress_tokens=[MARKER],
                         return_dict_in_generate=True, output_logits=True, output_scores=True)
    seq = run.sequences
    require(torch.equal(seq[:, :ids.size(1)], ids), "changed prompt")
    generated = seq[0, ids.size(1):].tolist()
    require(len(run.logits) == len(run.scores) == len(generated), "incomplete token trace")
    stats = classify(tok, frame, generated)
    trace = Counter()
    first = winner = None
    for i, token in enumerate(generated):
        prefix = seq[:, :ids.size(1)+i]
        output = model(input_ids=prefix, attention_mask=torch.ones_like(prefix),
                       position_ids=torch.arange(prefix.size(1))[None], use_cache=False,
                       logits_to_keep=1)
        raw = output.logits[:, -1].float()
        ref = run.logits[i].float()
        require(raw.shape == ref.shape and torch.isfinite(raw).all() and torch.isfinite(ref).all(),
                "invalid next-token logits")
        trace["vectors"] += 1
        if not torch.equal(raw, ref):
            trace["changed_vectors"] += 1
            if first is None:
                first = i + 1
        # Check marker suppression independently from unprocessed raw-logit identity.
        raw = raw.clone()
        raw[:, MARKER] = -torch.inf
        changed = raw.argmax(-1).item() != token
        trace["different_winners"] += int(changed)
        if changed and winner is None:
            winner = i + 1
        require(torch.isneginf(run.scores[i][0, MARKER]) and run.scores[i].argmax(-1).item() == token,
                "processor or greedy decision mismatch")
    return stats, trace, first, winner


def verify_snapshot(root):
    shards = {f"model-{i:05}-of-00003.safetensors": h for i, h in enumerate(SHARDS, 1)}
    expected = {**FILES, **shards}
    require({f.name for f in root.iterdir()} == set(expected), "unexpected snapshot file")
    for name, pin in expected.items():
        require(digest(root/name) == pin, "changed snapshot artifact")
    index = json.loads((root/"model.safetensors.index.json").read_text())
    require(set(index["weight_map"].values()) == set(shards), "unexpected shard map")


def run(cache, engineering):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    require(digest(engineering/"audit.json") == AUDIT
            and digest(engineering/"engineering.jsonl") == MANIFEST, "wrong engineering inputs")
    rows = load_manifest(engineering, "engineering")
    require(len(rows) == 32 and len(rows[0]["pairs"]) == 3, "changed engineering roster")
    root = cache / "models--Qwen--Qwen3-4B-Instruct-2507" / "snapshots" / REV
    verify_snapshot(root)
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    tok.add_special_tokens({"additional_special_tokens": ["<image>"]})
    require(sha256(tok.chat_template.encode()).hexdigest() == TEMPLATE
            and tok.encode("<image>", add_special_tokens=False) == [MARKER]
            and (tok.eos_token_id, tok.pad_token_id) == STOPS, "tokenizer drift")
    processor = SimpleNamespace(tokenizer=tok, chat_options={})
    model, info = AutoModelForCausalLM.from_pretrained(
        root, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
        output_loading_info=True)
    model.requires_grad_(False).eval()
    config = model.generation_config
    require(not any(info.values()) and tuple(config.eos_token_id) == STOPS
            and config.pad_token_id == STOPS[1] and model.config.hidden_size == 2560
            and model.config.num_hidden_layers == 36
            and model.get_input_embeddings().weight is model.get_output_embeddings().weight,
            "unexpected base or generation contract")
    config.do_sample, config.temperature, config.top_p, config.top_k = False, 1., 1., 50
    row = rows[0]
    frame = Frame(*row["size"])
    reports = {}
    for name, marker, strict in (("original_marker", True, False), ("original_text", False, False),
                                  ("format_marker", True, True), ("format_text", False, True)):
        totals = Counter(dict.fromkeys(("valid", "syntax", "nonpositive_extent", "outside_image",
                                        "eos", "early", "cutoff", "valid_prefix_lost",
                                        "leading_bracket", "vectors", "changed_vectors",
                                        "different_winners"), 0))
        firsts, winners = [], []
        for pair in row["pairs"]:
            for j in pair:
                ids = prompts(processor, row["expressions"][j]["text"], marker, strict)
                require(ids.shape[0] == 1 and int((ids == MARKER).sum()) == int(marker)
                        and ids.size(1)+LIMIT <= 128, "invalid prompt")
                stats, trace, first, winner = compare(model, ids, tok, frame)
                totals[stats.pop("category")] += 1
                totals.update(stats)
                totals.update(trace)
                if first is not None:
                    firsts.append(first)
                if winner is not None:
                    winners.append(winner)
        reports[name] = dict(totals, requests=6, syntactically_complete=6-totals["syntax"],
                             first_vector_difference=min(firsts, default=None),
                             first_winner_difference=min(winners, default=None),
                             same_prefix_parity=not firsts and not winners)
        print("finished", name, flush=True)
    return dict(source="frozen_text_base_only", model=BASE, revision=REV, training_updates=0,
                reader_calls=0, generated_requests=24, checkpoint_104_recovered=False,
                visual_inputs=0, localization_estimated=False, gate_release=False,
                original_instruction=INSTRUCTION, format_instruction=FORMAT_ONLY, limit=LIMIT,
                dtype="bfloat16", backend="cpu", cases=reports)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--engineering", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if os.environ.get("HF_HUB_OFFLINE") != "1" or args.output.exists():
        parser.error("Use offline mode and a new output")
    result = run(args.cache, args.engineering)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
