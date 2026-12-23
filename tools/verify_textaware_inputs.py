"""Offline audit for the controlled TextAware LLaVA pilot.

Only summary.json is suitable for sharing. The private JSON array retains input
order, multiplicity and relative image names. Pair it with the audited images.
The private JSONL files partition zero-based source_index. The accepted index
also binds each valid_index to its image bytes. Lengths are unpadded text
tokens, before any visual expansion. Exit 0 is clean, 1 requires quarantine
review, 2 is fatal. Use a new output directory for each audit.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import warnings

from PIL import Image


MANIFEST = "blip_laion_cc_sbu_558k.json"
LIMIT = 2048
BATCH = 256
MARKER = "<image>"


def _tokenizer(cache_dir):
    # Import only after the CLI has disabled Hub access.
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from textaware.config import LLM_NAMES, QWEN3_REVISION
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        LLM_NAMES["qwen3"], revision=QWEN3_REVISION, cache_dir=str(cache_dir),
        local_files_only=True, trust_remote_code=False, token=False, use_fast=True,
    )
    tok.add_special_tokens({"additional_special_tokens": [MARKER]})
    if (not tok.is_fast or not tok.chat_template or tok.pad_token_id is None
            or tok.convert_tokens_to_ids(MARKER) not in tok.all_special_ids):
        raise ValueError("Incompatible tokenizer")
    return tok, QWEN3_REVISION


def _object(items):
    out = dict(items)
    if len(out) != len(items):
        raise ValueError("Ambiguous JSON fields")
    return out


def _reject_constant(_):
    raise ValueError("Nonfinite JSON number")


def _file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _image(root_fd, name):
    """Open relative to a stable root, refusing symlinks at every level."""
    if not isinstance(name, str) or "\\" in name or "\x00" in name:
        return None, "unsafe_path"
    parts = name.split("/")
    numeric = re.fullmatch(r"[0-9]+/[0-9]+\.jpg", name)
    if not numeric and (len(parts) < 2 or parts[0] != "images" or any(p in ("", ".", "..") for p in parts)):
        return None, "unsafe_path"
    flags = os.O_RDONLY | os.O_NOFOLLOW
    with ExitStack() as stack:
        fd = root_fd
        try:
            for part in parts[:-1]:
                fd = os.open(part, flags | os.O_DIRECTORY, dir_fd=fd)
                stack.callback(os.close, fd)
            fd = os.open(parts[-1], flags | os.O_NONBLOCK, dir_fd=fd)
        except FileNotFoundError:
            return None, "missing_image"
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.ENAMETOOLONG):
                return None, "unsafe_path"
            raise
        stack.callback(os.close, fd)
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            return None, "unsafe_path"
        stream = stack.enter_context(os.fdopen(fd, "rb", closefd=False))
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        problem = None
        try:
            with Image.open(stream) as im:
                im.load()
                with im.convert("RGB") as rgb:
                    rgb.load()
        except (Image.DecompressionBombError, Image.DecompressionBombWarning, ValueError, SyntaxError):
            problem = "decode_error"
        except OSError as exc:
            if exc.errno is not None:
                raise
            problem = "decode_error"
        if os.fstat(fd).st_ctime_ns != before.st_ctime_ns:
            raise RuntimeError("Image changed during audit")
        return sha, problem


def _conversation(row):
    turns = row.get("conversations")
    if (not isinstance(turns, list) or len(turns) != 2
            or any(not isinstance(t, dict) or not isinstance(t.get("value"), str) for t in turns)
            or [t.get("from") for t in turns] != ["human", "gpt"]):
        return None, "conversation"
    prompt, answer = (t["value"] for t in turns)
    if prompt.count(MARKER) != 1 or MARKER in answer:
        return None, "marker"
    if not prompt.replace(MARKER, "").strip():
        return None, "empty_question"
    if not answer.strip():
        return None, "empty_answer"
    if any(token in prompt or token in answer for token in ("<|", "<think>", "</think>")):
        return None, "control_token"
    return (prompt, answer), None


def _spans(prompt, answer, prefix, text, prompt_ids, ids, offsets, marker, special):
    """Match AlignmentDataset's question span and verify actual caption labels."""
    n = len(prompt_ids)
    if len(ids) != len(offsets):
        raise RuntimeError("Offset mismatch")
    if ids.count(marker) != 1 or prompt_ids.count(marker) != 1:
        return None, "marker"
    if not text.startswith(prefix) or len(ids) <= n or ids[:n] != prompt_ids:
        return None, "prompt_prefix"
    content = prompt.strip()
    start = prefix.find(content)
    if start < 0 or prefix.count(content) != 1:
        return None, "question_span"
    end = start + len(content)
    caption = answer.strip()
    tail = text[len(prefix):]
    if not tail.lstrip().startswith(caption):
        return None, "answer_span"
    left = len(text) - len(tail.lstrip())
    right = left + len(caption)
    q = a = included = 0
    last = left
    for j, (token, (lo, hi)) in enumerate(zip(ids, offsets, strict=True)):
        if not 0 <= lo <= hi <= len(text):
            return None, "token_offsets"
        if token in special or lo == hi or not text[lo:hi].strip():
            continue
        if j < n and start <= lo and hi <= end:
            q += 1
        if lo < right and hi > left:
            if j < n or text[last:lo].strip():
                return None, "answer_span"
            a += 1
            included += j < LIMIT
            last = max(last, hi)
    if not q:
        return None, "question_span"
    if not a or last < right:
        return None, "answer_span"
    return {"prompt": n, "question": q, "answer": a, "supervised": len(ids) - n,
            "answer_at_limit": included}, None


def _batch_text(tok, selected):
    """Render both chat forms and encode true lengths, including suffix tokens."""
    if not selected:
        return
    users = [[{"role": "user", "content": p}] for _, (p, _) in selected]
    chats = [u + [{"role": "assistant", "content": a}] for u, (_, (_, a)) in zip(users, selected, strict=True)]
    opts = dict(tokenize=False, enable_thinking=False)
    prefixes = tok.apply_chat_template(users, add_generation_prompt=True, **opts)
    texts = tok.apply_chat_template(chats, add_generation_prompt=False, **opts)
    opts = dict(add_special_tokens=False, truncation=False, padding=False, return_attention_mask=False)
    prompts = tok(prefixes, **opts)["input_ids"]
    full = tok(texts, return_offsets_mapping=True, **opts)
    special = set(tok.all_special_ids)
    marker = tok.convert_tokens_to_ids(MARKER)
    for (i, (p, a)), prefix, text, pid, ids, offsets in zip(
            selected, prefixes, texts, prompts, full["input_ids"], full["offset_mapping"], strict=True):
        spans, problem = _spans(p, a, prefix, text, pid, ids, offsets, marker, special)
        yield i, len(ids), spans, problem


def _distribution(hist):
    """Exact frequencies and empirical nearest-rank percentiles."""
    pairs = sorted(hist.items())
    total = sum(hist.values())
    result = {"count": total, "histogram": {str(k): v for k, v in pairs}}
    if total:
        result.update(min=pairs[0][0], max=pairs[-1][0])
        for key, thousandths in (("p50", 500), ("p90", 900), ("p95", 950), ("p99", 990), ("p99_9", 999)):
            count = 0
            for length, frequency in pairs:
                count += frequency
                if count * 1000 >= total * thousandths:
                    result[key] = length
                    break
    return result


def _writer(path):
    return open(path, "x", encoding="utf-8", opener=lambda p, flags: os.open(p, flags, 0o600))


def _scan(rows, raw, root_fd, tok, private, workers):
    hist = {k: Counter() for k in ("full", "valid_full", "prompt", "question", "answer", "supervised")}
    errors = Counter()
    duplicates = {k: Counter() for k in ("id", "image_path", "image_bytes", "question")}
    paths = {}
    ordered = hashlib.sha256()
    accepted = []
    decoded = overflow = 0
    at_limit = dict(complete=0, partial=0, absent=0, invalid_span=0)
    with (ThreadPoolExecutor(max_workers=workers) as pool,
          _writer(private / "index.jsonl") as index,
          _writer(private / "quarantine.jsonl") as quarantine):
        for base in range(0, len(rows), BATCH):
            chunk = rows[base:base+BATCH]
            jobs, selected, reasons = [], [], [[] for _ in chunk]
            for i, row in enumerate(chunk):
                if not isinstance(row, dict):
                    row = {}
                name = row.get("image")
                jobs.append(pool.submit(_image, root_fd, name))
                if isinstance(name, str):
                    duplicates["image_path"][name] += 1
                if type(row.get("id")) in (int, str):
                    duplicates["id"][row["id"]] += 1
                pair, problem = _conversation(row)
                if problem:
                    reasons[i].append(problem)
                else:
                    selected.append((i, pair))
                    duplicates["question"][pair[0].replace(MARKER, "").strip()] += 1
            lengths = {}
            for i, size, spans, problem in _batch_text(tok, selected):
                hist["full"][size] += 1
                if problem:
                    reasons[i].append(problem)
                if size > LIMIT:
                    overflow += 1
                    reasons[i].append("overflow")
                    if spans is None:
                        at_limit["invalid_span"] += 1
                    elif spans["answer_at_limit"] == spans["answer"]:
                        at_limit["complete"] += 1
                    elif spans["answer_at_limit"]:
                        at_limit["partial"] += 1
                    else:
                        at_limit["absent"] += 1
                if spans is not None:
                    spans.pop("answer_at_limit")
                    lengths[i] = {"full": size, **spans}
            for i, job in enumerate(jobs):
                sha, problem = job.result()
                row = chunk[i]
                if sha is not None:
                    duplicates["image_bytes"][sha] += 1
                    if paths.setdefault(row["image"], sha) != sha:
                        raise RuntimeError("Repeated path changed")
                if problem:
                    reasons[i].append(problem)
                else:
                    decoded += 1
                record = dict(source_index=base + i, image_sha256=sha)
                if reasons[i]:
                    errors.update(reasons[i])
                    quarantine.write(json.dumps(dict(**record, reasons=reasons[i])) + "\n")
                    continue
                for key, value in lengths[i].items():
                    hist["valid_full" if key == "full" else key][value] += 1
                ordered.update(bytes.fromhex(sha))
                index.write(json.dumps(dict(**record, valid_index=len(accepted), lengths=lengths[i])) + "\n")
                accepted.append(row)
    # Preserve the pilot protocol's original manifest digest on a clean audit.
    with _writer(private / MANIFEST) as valid:
        if len(accepted) == len(rows):
            valid.buffer.write(raw)
        else:
            valid.write("[")
            for i, row in enumerate(accepted):
                if i:
                    valid.write(",")
                valid.write(json.dumps(row, separators=(",", ":"), allow_nan=False))
            valid.write("]\n")

    repeated = {
        key: {"observed": sum(d.values()), "unique": len(d), "repeated_groups": sum(v > 1 for v in d.values()),
              "extra_rows": sum(d.values()) - len(d)}
        for key, d in duplicates.items()
    }
    notices = []
    if errors:
        notices.append("quarantine_review_required")
    if any(repeated[key]["extra_rows"] for key in ("id", "image_path", "image_bytes")):
        notices.append("duplicate_inputs_observed")
    return dict(rows=len(rows), valid=len(accepted), quarantined=len(rows) - len(accepted), decoded=decoded,
                limit=LIMIT, overflow=overflow, overflow_answers=at_limit, reasons=dict(errors),
                duplicates=repeated, warnings=notices,
                lengths={k: _distribution(v) for k, v in hist.items()}, ordered_images_sha256=ordered.hexdigest())


def verify(data_dir: Path, cache_dir: Path, output_dir: Path, workers: int = 8) -> dict:
    """Audit a single official JSON array. Only the returned aggregate may be shared.

    full covers structurally valid pairs including overflow and image failures.
    overflow_answers describes caption content kept by truncating at LIMIT.
    Every overflow is quarantined, even when only a suffix would be lost.
    valid_full and the other histograms cover accepted rows only. supervised
    includes chat suffix tokens. answer excludes control and whitespace tokens.
    Duplicate excess counts use the original input, before quarantine.
    """
    if type(workers) is not int or not 1 <= workers <= 128:
        raise ValueError("Expected 1 to 128 workers")
    source = data_dir / MANIFEST
    if source.is_symlink() or not source.is_file():
        raise ValueError("Invalid manifest")
    raw = source.read_bytes()
    source_hash = hashlib.sha256(raw).hexdigest()
    rows = json.loads(raw, object_pairs_hook=_object, parse_constant=_reject_constant)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected nonempty manifest")
    tok, revision = _tokenizer(cache_dir)
    template_hash = hashlib.sha256(tok.get_chat_template().encode()).hexdigest()
    tokenizer_hash = hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest()
    output_dir.mkdir(mode=0o700)
    private = output_dir / "private"
    private.mkdir(mode=0o700)
    with ExitStack() as stack, warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        root_fd = os.open(data_dir, os.O_RDONLY | os.O_DIRECTORY)
        stack.callback(os.close, root_fd)
        report = _scan(rows, raw, root_fd, tok, private, workers)
    if _file_hash(source) != source_hash:
        raise RuntimeError("Manifest changed during audit")
    report.update(source_sha256=source_hash, tokenizer_revision=revision,
                  tokenizer_sha256=tokenizer_hash, chat_template_sha256=template_hash,
                  valid_sha256=_file_hash(private / MANIFEST), index_sha256=_file_hash(private / "index.jsonl"),
                  quarantine_sha256=_file_hash(private / "quarantine.jsonl"))
    with _writer(output_dir / "summary.json") as out:
        json.dump(report, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("data-dir", "cache-dir", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8, help="Parallel image reads and decodes (1–128, default 8)")
    args = parser.parse_args(argv)
    os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, min(4, args.workers))))
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                      TRANSFORMERS_VERBOSITY="error")
    try:
        report = verify(**vars(args))
    except Exception as exc:
        print(f"Input audit aborted ({type(exc).__name__})", file=sys.stderr)
        return 2
    keys = ("rows", "decoded", "valid", "quarantined", "overflow", "valid_sha256", "index_sha256", "warnings")
    print(json.dumps({k: report[k] for k in keys}, sort_keys=True))
    return int(report["quarantined"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
