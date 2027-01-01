"""No model downloads. Exercise the grammar, directional metric and causal shift."""
from types import SimpleNamespace

import pytest
import torch

from tools import box_serialization as box
from textaware.refcoco import Frame


def test_allowed_extremes_and_ordering():
    table = {s:ord(s) for s in "0123456789[,]"}
    for target in ("[000,000,001,001]", "[998,998,999,999]", "[099,100,100,101]"):
        seq = []
        for ch in target:
            assert table[ch] in box.allowed(seq, table)
            seq.append(table[ch])
        assert tuple(box.allowed(seq, table)) == tuple(box.base.STOPS)
    for prefix, digit in [("[99","9"), ("[998,998,","8"), ("[001,099,002,","0")]:
        assert table[digit] not in box.allowed(list(map(ord, prefix)), table)


    with pytest.raises(ValueError, match="empty grammar"):
        box.allowed(list(map(ord, "[001,099,002,0")), table)


def test_reject_overlapping_tokens():
    tok = SimpleNamespace(encode=lambda *args, **kw: [1], all_special_ids=[])
    with pytest.raises(ValueError, match="ambiguous"):
        box.alphabet(tok)


def test_both_directions_are_required():
    assert box.directional([[0,-1],[-2,0]]) == (1,2)
    assert box.directional([[0,-1],[0,-1]]) == (1,-1)
    assert box.directional([[1,1],[1,1]]) == (0,0)
    with pytest.raises(ValueError):
        box.directional([[1,float("nan")],[1,1]])


def test_only_answer_tokens_are_scored():
    def forward(input_ids, attention_mask, use_cache):
        assert not use_cache and attention_mask.all()
        assert input_ids.tolist() == [[1, 1, 0, 1, 0]]
        logits = torch.zeros(1,5,2)
        logits[0,1:4] = torch.tensor([[2.,0.],[0.,2.],[2.,0.]])
        return SimpleNamespace(logits=logits)
    observed = box.score(forward, torch.tensor([[1,1]]), torch.tensor([[0,1,0]]))
    expected = -3 * torch.log1p(torch.exp(torch.tensor(-2.))).item()
    assert observed == pytest.approx(expected)


def test_invalid_and_cutoff_are_different():
    frame = Frame(518,518)
    tok = SimpleNamespace(all_special_ids=list(box.base.STOPS),decode=lambda ids, **kw: "".join(chr(i) for i in ids if i < 128))
    gold = [0,0,518,518]
    end = [box.base.STOPS[0]]
    ids = list(map(ord, "[000,000,999,999]"))
    free = box.grade(ids+end, 17, frame, gold, tok)
    assert free["valid"] == free["success"] == free["cutoff"] == 1
    assert box.grade(ids+end, 24, frame, gold, tok)["cutoff"] == 0
    assert box.grade([65]+end, 24, frame, gold, tok)["success"] == 0
    assert box.grade(ids, 16, frame, gold, tok)["syntax"] == 0
    with pytest.raises(ValueError):
        box.grade([box.base.MARKER]+end,24,frame,gold,tok)


def test_prefix_guards_against_both_winner_and_logit_drift():
    logits = [torch.tensor([[0., 1.]])]
    box.verify_prefix([1],logits,[1],logits)
    with pytest.raises(ValueError,match="ID drift"):
        box.verify_prefix([1],logits,[0],[torch.tensor([[1.,0.]])])
    with pytest.raises(ValueError,match="logit drift"):
        box.verify_prefix([1],logits,[1],[torch.tensor([[0.,1.001]])])


def test_stop_at_cap_and_hidden_special():
    end = box.base.STOPS[0]
    seq = [32]*6 + list(map(ord,"[000,000,999,999]")) + [end]
    assert len(seq)==24
    tok = SimpleNamespace(all_special_ids=[*box.base.STOPS,98765],
                          decode=lambda ids, **kw: "".join(chr(i) for i in ids if i < 128))
    frame = Frame(518,518)
    gold = [0,0,518,518]
    result = box.grade(seq,24,frame,gold,tok)
    assert result["valid"]==1 and result["cutoff"]==0
    assert box.grade(seq,22,frame,gold,tok)["valid"]==0
    with pytest.raises(ValueError,match="unexpected control"):
        box.grade([98765]+seq[1:],24,frame,gold,tok)
