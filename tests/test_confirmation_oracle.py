import numpy as np
import pytest

from textaware import synthetic_confirmation as c
from tools.confirmation_oracle import exact, fixture, rational_vectors
from tools.synthetic_confirmation import examples


def test_exact_enumeration_against_paired_reducer(monkeypatch):
    rows = list(fixture())
    keys = {(r.photo,r.pair) for r in rows}
    vectors = c.photo_vectors(reversed(rows),expected_pairs=keys)
    assert c.DRAWS == 10000
    for i, reader in enumerate(c.READERS):
        reference = rational_vectors(rows,reader)
        estimates, lower, raw, adjusted, draws, buckets = exact(reference)
        assert len(draws) == 4**4 and buckets == 35
        np.testing.assert_allclose(vectors[i,:,:16], np.asarray(reference,float), atol=1e-14)
        with monkeypatch.context() as patch:
            patch.setattr(c, "DRAWS", len(draws))
            actual = c._report(vectors[i],np.asarray(draws,float))
        assert c.DRAWS == 10000
        effects = list(actual["effects"].values())
        matched = list(actual["matched"].values())
        for got, wanted in (([r["estimate"] for r in effects],estimates[:8]),
                            ([r["lower95"] for r in effects],lower),
                            ([r["raw_p"] for r in matched],raw),
                            ([r["holm_p"] for r in matched],adjusted)):
            np.testing.assert_allclose(got,np.asarray(wanted,float),atol=1e-14,rtol=0)


@pytest.mark.parametrize("case,failed",[("r4_matched_null","H_minus_R4"),
                                         ("r4_interaction_null","D_H_minus_D_R4")])
def test_each_attribution_term_is_necessary(case,failed):
    reports = c.assess(examples(case))
    for result in reports.values():
        assert result["six"] and not result["eight"]
        assert [k for k,v in result["effects"].items() if not v["passed"]] == [failed]
        for arm in ("fixed_image","learned_image"):
            cells = list(result["accuracy"][arm].values())
            assert cells[::2] == cells[1::2]


def test_cancellation_keeps_repairs_and_harms():
    rows = list(examples("positive"))
    for x in rows:
        x.iou[0,0] = float(x.direction)
        x.iou[1,0] = float(1-x.direction)
    report = c.assess(rows)["B42"]
    assert report["effects"]["H_minus_ordinary"]["estimate"] == 0
    assert report["changes"]["ordinary"]["H_own"] == dict(repairs=.5,harms=.5)
