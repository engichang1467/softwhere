"""Prospective paired-scene power. No detector measurements or images used."""
import math
from functools import lru_cache

import numpy as np
from scipy.stats import binom

N=450
ALPHA=.025

@lru_cache(maxsize=None)
def critical(k,denominator=40):
    """Smallest wins giving an inclusive fair-coin upper tail <= 1 / denominator."""
    num=0
    for i in range(k,-1,-1):
        num+=math.comb(k,i)
        if num*denominator>2**k:
            return i+1
    raise ArithmeticError


def power(n,delta,discordance,denominator=40):
    if not 0<=abs(delta)<=discordance<=1 or n<=0 or denominator<2:
        raise ValueError("invalid paired design")
    if discordance==0:
        return 0.
    counts=np.arange(n+1)
    odds=.5+delta/(2*discordance)
    cutoff=np.array([critical(k,denominator) for k in range(n+1)])
    probability=binom.pmf(counts,n,discordance)@binom.sf(cutoff-1,counts,odds)
    return min(1.,max(0.,float(probability)))


def planning():
    rows=[]
    for n in (250,300,350,400,425,450,475,500,600):
        for delta in (0.,.05,.075,.10,.125,.15):
            for rho in (.15,.2,.3,.4,.5,.6,.8,1.):
                p=power(n,delta,rho)
                rows.append({"n":n,"difference":delta,"discordance":rho,"marginal":p,
                            "joint_lower":max(0.,2*p-1)})
    return rows

if __name__=="__main__":
    print("450 photos, +10pp, .30 discordance",power(450,.10,.30))
    for z in planning():
        if z["n"]==450 and z["difference"]==.10:
            print(z)
