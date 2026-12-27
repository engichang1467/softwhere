"""Plan a zero-discrepancy photo audit using public population sizes only.

No row selection, panel edits, scores or eligibility decisions. The output is a
design sensitivity for a possible future, separately registered audit.
"""
from __future__ import annotations

from fractions import Fraction
from math import comb
import json


def miss(n, defects, sample):
    if not all(type(v) is int for v in (n, defects, sample)):
        raise ValueError("Use whole photos")
    if not (n>=1 and 0<=defects<=n and 0<=sample<=n):
        raise ValueError("Invalid population")
    return Fraction(comb(n-sample,defects),comb(n,defects))


def required(n, rate, alpha):
    if type(n) is not int or n<1 or not all(isinstance(x,Fraction) and 0<x<1 for x in (rate,alpha)):
        raise ValueError("Require positive population and exact open-interval rate and risk")
    defects=(n*rate.numerator+rate.denominator-1)//rate.denominator
    left,right=0,n
    while left<right:
        mid=(left+right)//2
        if miss(n,defects,mid)<=alpha:
            right=mid
        else:
            left=mid+1
    before=miss(n,defects,left-1)
    after=miss(n,defects,left)
    if not (after<=alpha<before):
        raise ValueError("Audit is not minimal")
    return dict(photos=n,defect_count=defects,sample=left,
                miss_probability=float(after),miss_with_one_fewer=float(before))


def scenarios():
    rows=[]
    for rate in (Fraction(1,200),Fraction(1,100),Fraction(2,100)):
        r={study:required(n,rate,Fraction(1,40)) for study,n in (("80",3200),("76",256))}
        total=sum(j["sample"] for j in r.values())
        rows.append(dict(rate=float(rate),panels=r,total_audited_photos=total,
                         two_reviewer_target_checks=4*total,
                         design_risk_union_bound=sum(j["miss_probability"] for j in r.values())))
    return dict(design="sensitivity only",assumed_per_panel_alpha=0.025,decision_rule="zero defects",
                experimental_unit="photo with both targets",strata=2,alternates_audited=False,
                full_population=3456,without_replacement=True,observations=0,scoring_cleared=False,
                training_cleared=False,design_approved=False,scenarios=rows)


if __name__=="__main__":
    print(json.dumps(scenarios(),indent=2,sort_keys=True))
