"""Unadapted 4B engineering ablations. No visual features, optimization or split choice."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import math
import os

import torch

from textaware.refcoco import Frame, digest, iou, load_manifest
from tools import diagnose_qwen4b as base

PATTERN = "[ddd,ddd,ddd,ddd]"
CONDITIONS = (("original_marker", True, False), ("original_text", False, False),
              ("format_marker", True, True), ("format_text", False, True))


def alphabet(tok):
    """A grammar over the full coordinate domain, without access to the two targets."""
    mapping = {c:tok.encode(c, add_special_tokens=False) for c in "0123456789[,]"}
    base.require(all(len(s) == 1 for s in mapping.values()), "non-atomic symbols")
    ids = {k:v[0] for k,v in mapping.items()}
    base.require(len(set(ids.values())) == 13 and not set(ids.values()) & set(tok.all_special_ids),
                 "ambiguous vocabulary")
    return ids


def allowed(prefix, codes):
    n = len(prefix)
    base.require(n <= len(PATTERN), "already complete")
    if n == len(PATTERN):
        return list(base.STOPS)
    if PATTERN[n] != "d":
        return [codes[PATTERN[n]]]
    digits = {codes[str(i)]:str(i) for i in range(10)}
    axis, offset = divmod(n-1, 4)
    slot = 4*axis+1
    begin = "".join(digits[t] for t in prefix[slot:])
    # A legal lower corner needs a strictly larger upper corner.
    lo, hi = 0, 998
    if axis >= 2:
        source = slot-8
        lo = 1 + int("".join(digits[t] for t in prefix[source:source+3]))
        hi = 999
    places = 10**(2-offset)
    valid = [codes[str(i)] for i in range(10)
             if int(begin+str(i))*places <= hi and (int(begin+str(i))+1)*places > lo]
    base.require(bool(valid), "empty grammar")
    return valid


def score(model, prompt_ids, answer):
    """Unnormalized summed log P(box | prompt) in nats, answer tokens only."""
    ids = torch.cat([prompt_ids, answer], dim=-1)
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    logits = out.logits[:,prompt_ids.size(1)-1:-1,:].float()
    base.require(logits.shape[:2] == answer.shape, "bad causal shift")
    parts = logits.log_softmax(-1).gather(-1,answer[...,None]).flatten()
    base.require(torch.isfinite(parts).all(), "nonfinite likelihood")
    return parts.sum().item()


def directional(table):
    base.require(len(table) == 2 and all(len(x)==2 for x in table)
                 and all(math.isfinite(t) for x in table for t in x), "bad pair scores")
    return table[0][0]-table[0][1], table[1][1]-table[1][0]


def grade(tokens, limit, frame, gold, tok):
    seq = tokens[:limit]
    base.require(0 < len(seq) <= limit and not set(base.STOPS).intersection(seq[:-1])
                 and base.MARKER not in seq, "invalid generated ids")
    stopped = seq[-1] in base.STOPS
    base.require(stopped or len(seq)==limit, "unexpected stop")
    raw = set(tok.all_special_ids) - set(base.STOPS)
    base.require(raw.isdisjoint(seq), "unexpected control token")
    response = tok.decode(seq,skip_special_tokens=True)
    box, reason = frame.parse(response)
    return dict(syntax=int(reason!="syntax"), valid=int(box is not None),
                control_tokens=sum(t in raw for t in seq),
                nonpositive_extent=int(reason=="nonpositive_extent"),
                outside_image=int(reason=="outside_image"),
                success=int(iou(box,gold)>=.5), cutoff=int(not stopped), tokens=len(seq),
                geometry=int(reason in {"nonpositive_extent","outside_image"}))


def verify_prefix(short, check, long, raw):
    base.require(len(short)==len(check) and len(long)==len(raw) and short==long[:24],
                 "shared prefix ID drift")
    base.require(all(a.dtype==b.dtype and torch.equal(a,b)
                     for a,b in zip(check,raw[:24],strict=True)), "shared prefix logit drift")


def generate(model, x, cap, codes=None):
    flags = {}
    if codes is not None:
        flags["prefix_allowed_tokens_fn"] = lambda _, ids: allowed(ids[x.size(1):].tolist(),codes)
    y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False,
                       do_sample=False, num_beams=1, max_new_tokens=cap,
                       suppress_tokens=[base.MARKER], return_dict_in_generate=True,
                       output_logits=True, **flags)
    seq = y.sequences
    base.require(torch.equal(seq[:, :x.size(1)], x), "generation changed prefix")
    answer = seq[0,x.size(1):].tolist()
    base.require(len(answer)==len(y.logits) and all(torch.isfinite(z).all() for z in y.logits),
                 "incomplete raw logits")
    return answer, y.logits


@torch.inference_mode()
def run(cache, engineering):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base.require(digest(engineering/"audit.json")==base.AUDIT
                 and digest(engineering/"engineering.jsonl")==base.MANIFEST, "wrong engineering data")
    row = load_manifest(engineering,"engineering")[0]
    base.require(len(row["pairs"])==3, "wrong pair count")
    folder = cache / "models--Qwen--Qwen3-4B-Instruct-2507" / "snapshots" / base.REV
    base.verify_snapshot(folder)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    tok.add_special_tokens({"additional_special_tokens":["<image>"]})
    base.require(sha256(tok.chat_template.encode()).hexdigest()==base.TEMPLATE
                 and tok.encode("<image>",add_special_tokens=False)==[base.MARKER]
                 and (tok.eos_token_id,tok.pad_token_id)==base.STOPS, "tokenizer drift")
    codes = alphabet(tok)
    model, info = AutoModelForCausalLM.from_pretrained(folder, local_files_only=True,
        trust_remote_code=False, dtype=torch.bfloat16, output_loading_info=True)
    model.requires_grad_(False).eval()
    cfg = model.generation_config
    base.require(not any(info.values()) and tuple(cfg.eos_token_id)==base.STOPS
                 and cfg.pad_token_id==base.STOPS[1] and model.config.hidden_size==2560
                 and model.config.num_hidden_layers==36, "model drift")
    cfg.do_sample,cfg.top_p,cfg.top_k,cfg.temperature=False,1.,50,1.
    processor = SimpleNamespace(tokenizer=tok,chat_options={})
    frame = Frame(*row["size"])
    results = {}
    for label,marker,strict in CONDITIONS:
        counts = {k:Counter() for k in ("free24","free48","grammar24")}
        margins, wins = [], 0
        checks = Counter(dict(gained=0,lost=0,changed_box=0,unchanged=0,interventions=0,
                              first_box_wins=0,second_box_wins=0,preference_switches=0))
        for a,b in row["pairs"]:
            refs = [row["expressions"][i] for i in (a,b)]
            boxes = [frame.encode(ref["box"]) for ref in refs]
            answers = [tok(s,add_special_tokens=False,return_tensors="pt")["input_ids"] for s in boxes]
            base.require(boxes[0]!=boxes[1] and all(ids.shape==(1,17)
                         and ids[0].tolist()==[codes[c] for c in text]
                         for ids,text in zip(answers,boxes,strict=True)), "box tokenization drift")
            table = []
            for ref in refs:
                x = base.prompts(processor,ref["text"],marker,strict)
                base.require(x.shape[0]==1 and int((x==base.MARKER).sum())==int(marker),
                             "prompt contract")
                base.require(x.size(1)+48 <= model.config.max_position_embeddings, "context bound")
                free, raw = generate(model,x,48)
                short, check = generate(model,x,24)
                verify_prefix(short, check, free, raw)
                checks["prefix_logits"] += len(short)
                grammar, constrained = generate(model,x,24,codes)
                for token, logit in zip(grammar, constrained, strict=True):
                    direct = logit.clone()
                    direct[:,base.MARKER] = -torch.inf
                    checks["interventions"] += int(direct.argmax(-1).item()!=token)
                small, large = [frame.parse(tok.decode(row,skip_special_tokens=True))[0]
                                for row in (short,free)]
                if (small is None) != (large is None):
                    checks["gained" if small is None else "lost"] += 1
                else:
                    checks["changed_box" if small != large else "unchanged"] += 1
                base.require(len(grammar)==18 and grammar[-1] in base.STOPS, "grammar error")
                for name,stream,cap in (("free24",free,24),("free48",free,48),("grammar24",grammar,24)):
                    counts[name].update(grade(stream,cap,frame,ref["box"],tok))
                ranks = [score(model,x,y) for y in answers]
                reverse = [score(model,x,y) for y in reversed(answers)]
                base.require(ranks==reverse[::-1], "order-sensitive candidate scores")
                checks["first_box_wins"] += int(ranks[0] > ranks[1])
                checks["second_box_wins"] += int(ranks[0] < ranks[1])
                table.append(ranks)
            deltas = directional(table)
            wins += int(min(deltas)>0)
            checks["preference_switches"] += int(deltas[0]*deltas[1]>0)
            margins.extend(deltas)
        results[label] = dict(requests=6, checks=checks, coordinates_per_box=4, coordinate_digits=12, box_tokens=17, pairs=3, both_positive=wins, ties=margins.count(0),
                              positive=sum(t>0 for t in margins),
                              mean_margin_nats=math.fsum(margins)/len(margins), **counts)
        print("Finished",label,flush=True)
    return dict(scope="text_only_engineering",revision=base.REV,photos=1,pairs=3,
                visual_features=False, training_updates=0, scientific_release=False,
                same_prefix_24_from_48=True, conditions=results)


def main():
    p=argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("cache","engineering","output"):
        p.add_argument("--"+name,required=True,type=Path)
    args=p.parse_args()
    base.require(os.getenv("HF_HUB_OFFLINE")=="1" and not args.output.exists(),"offline and new output required")
    report=run(args.cache,args.engineering)
    with args.output.open("x") as f:
        print(json.dumps(report,sort_keys=True,allow_nan=False,indent=2),file=f)


if __name__ == "__main__":
    main()
