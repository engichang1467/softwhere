from fractions import Fraction
import itertools
import pytest

from audit_size import miss, required, scenarios


def test_against_complete_enumeration():
    for n in range(1,10):
        for bad in range(n+1):
            for k in range(n+1):
                selections=list(itertools.combinations(range(n),k))
                empirical=Fraction(sum(all(i>=bad for i in s) for s in selections),len(selections))
                assert miss(n,bad,k)==empirical


@pytest.mark.parametrize("n",[1,2,29,256,3200,3888])
@pytest.mark.parametrize("rate",[Fraction(1,200),Fraction(1,100),Fraction(1,50)])
def test_first_sufficient_size(n,rate):
    alpha=Fraction(1,40)
    d=required(n,rate,alpha)
    k=d["sample"]
    assert miss(n,d["defect_count"],k)<=alpha<miss(n,d["defect_count"],k-1)
    assert Fraction(d["defect_count"]-1,n)<rate<=Fraction(d["defect_count"],n)


@pytest.mark.parametrize("args",[(0,0,0),(10,11,0),(5,0,-1),(5,0,6),(5,1,2.2),(5,1,True)])
def test_invalid(args):
    with pytest.raises(ValueError):
        miss(*args)


def test_no_release():
    doc=scenarios()
    assert not doc["scoring_cleared"] and not doc["training_cleared"] and not doc["design_approved"]
    assert doc["observations"]==0
    assert all(row["design_risk_union_bound"]<=.05 for row in doc["scenarios"])
