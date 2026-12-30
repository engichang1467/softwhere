"""Calculations for a future harm-bound replication. These scenarios cannot change the registered test."""
import math
from functools import lru_cache
def cdf(m,n,p):
    if m<0:return 0.
    r=math.exp(n*math.log1p(-p));z=r
    for y in range(m):
        r*=(n-y)/(y+1)*(p/(1-p))
        z+=r
    return z
@lru_cache(maxsize=None)
def first(m):
    # Find the first n with Clopper-Pearson upper limit strictly below 0.5%.
    a,b=m, max(1024,m+2)
    while cdf(m,b,.005)>=.025:
        b*=2
        assert b<130000
    while b>a+1:
        c=(a+b)//2
        if cdf(m,c,.005)<.025:b=c
        else:a=c
    assert cdf(m,b-1,.005)>=.025>cdf(m,b,.005)
    return b
def design(rate,power=.90):
    for j in range(240):
        n=first(j)
        success=cdf(j,n,rate)
        if success>=power:
            return dict(harm_rate_pct=100*rate,required_photos=n,permitted_photos=j,probability=success)
    return None
def scenarios():
    rows=[design(p) for p in [0.,.0005,.001,.002,.003]]
    assert rows[0]['required_photos']==736 and all(rows)
    return rows
if __name__=='__main__':print(scenarios())

