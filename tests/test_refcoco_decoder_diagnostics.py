"""Regression fixtures for the supplementary checks. No source data required."""
from copy import deepcopy
from hashlib import sha256
import json

import pytest

from tools import report_refcoco_decoder_frontier as f
from tools import report_refcoco_decoder_repeat as r
from tools import verify_refcoco_decoder as v


def prediction(hit):
    return dict(tokens=[1, 2] if hit else [3, 2], box=[0,0,5,5] if hit else None,
                iou=float(hit), correct=hit, invalid=not hit, at_limit=False, eos=[2,2])


def sample(i, j, side):
    own = dict(scalar=prediction(True), fixed=prediction(False))
    swap = dict(scalar=prediction(False), fixed=prediction(True))
    return dict(photo=i, pair=j, side=side, matched=own, swapped=swap)


def test_first_pair_only_and_equal_photo_weight():
    case = [sample(i, 0, side) for i in range(1538) for side in (0, 1)]
    extra = [sample(0, 1, side) for side in (0, 1)]
    for row in extra:
        row["matched"] = deepcopy(row["swapped"])
    ref = dict(photos=32, recipients=64,
               conditions={c: r._summary(case[:64], c) for c in v.CONDITIONS})
    joint = r._joint(case[:64], ref["conditions"])
    assert joint["sign_reversal_photos"] == joint["changed_photos"] == 32
    ref["effects"] = {"matched_minus_swapped": joint}
    joint["changed_photos"] = 31
    ref["conditions"]["matched"]["tokens_mismatches"] -= 1
    prefix, result = r.compare(extra + case[::-1], ref)
    assert len(prefix) == 64 and result["prefix_pairs"]["interaction_pp"] == -200
    assert result["prefix_all"]["scalar_ms_pp"] == pytest.approx(100*(31.5/32))
    assert result["remainder"]["scalar_ms_pp"] == 100
    assert result["history"]["matched"]["delta"] == {"tokens_mismatches": 1}
    assert not result["history"]["swapped"]["delta"]
    assert result["history"]["matched_minus_swapped"]["delta"] == {"changed_photos":1}


def test_witness_detects_token_only_change_and_rejects_seal_drift(tmp_path):
    selected, hashes = {}, []
    for i in range(4):
        path = tmp_path/"42-C"/f"rank-{i}"
        path.mkdir(parents=True)
        rows = [sample(i, 0, j) for j in (0, 1)]
        raw = json.dumps(dict(rows=rows)).encode()
        hashes.append(sha256(raw).hexdigest())
        (path/"batch-000000.json").write_bytes(raw)
        selected.update({(i,0,j): row for j,row in enumerate(rows)})
    selected[(0,0,0)]["matched"]["fixed"]["tokens"][0] += 1
    seal = {"cells":{"42-C":{"sha256":v._fp(hashes)}}}
    changes = r._check_smoke(tmp_path, "42-C", selected, seal)
    assert changes == {"fixed_records":1, "fixed_token_sequences":1, "scalar_records":0, "scalar_token_sequences":0}
    seal["cells"]["42-C"]["sha256"] = "bad"
    with pytest.raises(v.Invalid, match="seal"):
        r._check_smoke(tmp_path, "42-C", selected, seal)


def diff():
    row = dict(step=4, first_logit_step=1, cached_mask_steps=4, diverged=1, fixed_rows_verified=128,
               key_max_abs=.2, value_max_abs=.3, key_changed=42, value_changed=30,
               key_first_layer=2, value_first_layer=1, scalar_eos=0, fixed_eos=0,
               attention_sdpa=1, attention_eager=0)
    row["has_padding"] = 1
    for k in ("repeat", "pad_content", "unpadded_width", "padded_width", "companions", "row_rotation"):
        row[k+"_flip"] = 0
        row[k+"_max_abs"] = 0.
    for path in f.PATHS:
        row[path+"_margin"] = .125
        row[path+"_scalar_win"] = int(path in ("scalar","last","unpadded","tight","fresh"))
        row[path+"_fixed_win"] = 1-row[path+"_scalar_win"]
    for edge in f.EDGES:
        row[edge+"_flip"] = int(edge in ("padding", "cache_only", "incremental", "endpoint", "static"))
        row[edge+"_max_abs"] = .25
    return row


def test_cohorts_and_first_edge():
    a = f._group([diff(), dict(diverged=0, step=0)])
    assert (a["probed"], a["diverged"], a["multi_edge"], a["earlier_logit_change"]) == (2,1,1,1)
    assert a["first_changed_edge"]["padding"] == 1
    assert a["geometry"]["pad_content"]["checked"] == 1
    assert f._group([dict(diff(), has_padding=0)])["geometry"]["pad_content"]["checked"] == 0
    with pytest.raises(v.Invalid):
        f._group([dict(diff(), row_rotation_flip=1)])
    assert a["edges"]["incremental"]["flips"] == 1
    assert f._group([])["step"] is None
    control = dict(diff(),key_changed=0,key_first_layer=0,key_max_abs=0.)
    cache = f._group([diff(),control])["cache"]["key"]
    assert cache["unchanged"] == 1 and cache["first_layer"]["median"] == 2
    with pytest.raises(v.Invalid):
        f._group([dict(control,key_changed=4)])
    assert f._group([dict(diverged=0, step=0)])["edges"]["padding"]["max_abs"] is None
    for bad in ({"fixed_rows_verified":127}, {"step":0}, {"first_logit_step":7}, {"scalar_margin":float("nan")},
                {"attention_sdpa":"text"}, {"cached_mask_steps":2}, {"endpoint_max_abs":0}):
        with pytest.raises(v.Invalid):
            f._group([dict(diff(), **bad)])


def test_known_winners_constrain_flips_but_third_tokens_can_differ():
    with pytest.raises(v.Invalid, match="contradicts"):
        f._group([dict(diff(), wrapper_flip=1)])
    with pytest.raises(v.Invalid, match="Impossible winner"):
        f._group([dict(diff(), padded_scalar_win=1)])
    third = dict(diff(), last_scalar_win=0, unpadded_scalar_win=0, wrapper_flip=1)
    for mask in (0, 1):
        assert f._group([dict(third, mask_flip=mask)])["edges"]["mask"]["flips"] == mask


def test_paired_order_flips_are_computed_on_the_same_witnesses():
    rows = [dict(diff(), batching_flip=a, cached_batching_flip=b,
                 batch_scalar_win=a, batch_fixed_win=1-a, single_kv_scalar_win=b, single_kv_fixed_win=1-b,
                 cache_only_flip=1-a, static_flip=1-a, singleton_cache_flip=b, batch_cache_flip=a)
            for a, b in ((0, 1), (1, 0), (1, 0), (1, 1))]
    stats = f._group(rows + [dict(diverged=0, step=0)])
    assert stats["fixed_rows_verified"] == 4 * 128
    assert stats["order_checks"]["batching"] == {
        "both": 1, "neither": 0, "batching_only": 2, "cached_batching_only": 1}
    assert stats["order_checks"]["cache"] == {
        "both": 1, "neither": 0, "singleton_cache_only": 1, "batch_cache_only": 2}


def test_against_changed_trace(tmp_path):
    reg = dict(schema="decoder-probes-v1", probe="trace", fits=list(v.TAGS),
               decoder=None, replay="full", checkpoints={k:"test" for k in v.TAGS})
    seal = dict(registration=v._fp(reg), fits={}, prefill={})
    scores = dict(verification=dict(seal_sha256="full"), checkpoints=reg["checkpoints"])
    (tmp_path/"registration.json").write_text(json.dumps(reg))
    for t in v.TAGS:
        seal["fits"][t] = []
        for rank in range(4):
            rows = [dict(group="registered", condition=c, observation=dict(diverged=0, step=0))
                    for c in v.CONDITIONS]
            if rank == 0:
                rows.append(dict(group="exploratory", condition="matched", observation=diff()))
            repeat = dict(distinct_media=False) if t.endswith("D") else None
            if repeat:
                seal["prefill"].setdefault(t, []).append(repeat)
            seal["fits"][t].extend(rows)
            digest = v._fp([reg, t, rank, rows, repeat])
            proof = dict(records=rows, prefill=repeat, sha256=digest)
            (tmp_path/f"{t}-{rank}.json").write_text(json.dumps(proof))
    (tmp_path/"complete.json").write_text(json.dumps(seal))
    result = f.summarize(tmp_path, scores)
    for t in v.TAGS:
        assert result["fits"][t]["registered"]["probed"] == 8
        assert result["fits"][t]["exploratory"]["probed"] == 1
    seal["fits"]["42-C"].clear()
    (tmp_path/"complete.json").write_text(json.dumps(seal))
    with pytest.raises(v.Invalid, match="Seal"):
        f.summarize(tmp_path, scores)
