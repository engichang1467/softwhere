import pytest
import torch
from tools.probe_paired_credit import candidates, compare, fixture


def test_stress_including_saturation_and_swaps():
    g = torch.Generator().manual_seed(43)
    h, r = torch.randint(-20,21,(2,103,2,4),generator=g).float()
    success = (h>0).float()
    out = compare(h,r,success)
    assert out["paired"]["clipped"] > .25 and out["half"]["clipped"] == 0
    flipped = compare(h.flip(1),r.flip(1),success.flip(1))
    for k in ("changed", "unique_changes", "repairs", "harms"):
        assert flipped[k] == out[k]


def test_neutral_replay_and_shared_component():
    h = torch.tensor([[[2.,1.,0.,0.],[2.,1.,0.,0.]]])
    r = torch.tensor([[[8.,0.,0.,0.],[8.,0.,0.,0.]]])
    a, b = candidates(h, r)
    assert a.argmax(-1).tolist() == [[1,1]]
    assert torch.equal(b,h)
    assert compare(h,torch.zeros_like(h),torch.ones_like(h))["changed"] == 0
    with pytest.raises(ValueError):
        candidates(h,r[:,0])


@pytest.mark.parametrize("reader", ["B42","B43"])
def test_all_winning_masks_and_scale(reader):
    checks = fixture(reader)
    assert checks["small"]["paired"]["clipped"] == 0
    assert checks["stress"]["paired"]["clipped"] > 0
    for row in checks.values():
        assert row["requests"] == 512 and row["comparisons"] == 1536
        assert row["changed"] == row["changed_with_ties"] + row["unique_changes"]
        assert row["changed"] >= row["repairs"] + row["harms"]
        assert row["changed"] == checks["small"]["changed"]
