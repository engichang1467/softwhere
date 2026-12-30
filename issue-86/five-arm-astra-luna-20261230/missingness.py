"""Worst-case sensitivity to incomplete responses. No imputation and no new model calls."""
from stats5 import prob,up
from functools import lru_cache
import json,math
from pathlib import Path
def uncertainty(a):
    m=sum(a['failures'].values())
    z=a['primary']['cells']
    b=a['all_cost']['broad'];T=a['all_cost']['triggers'];k=a['all_cost']['confirm']
    labels=['probe_veto','target_veto','target_keep','probe_keep']
    core=tuple(z.get(k,0) for k in labels)
    correct=not a['all_cost']['overflow'] and b+m<=312
    d=a['contrasts']['D-B']['change']
    out=dict(unknown=m,outer_only=True,quota_stable=correct,
        triggers=[max(0,T-m),min(4608,T+m)],max_broad=b+m,observed_confirm=k,
        policy_pp=[100*(d-m)/9216,100*(d+m)/9216] if correct else a['outer_bounds']['D-B'],
        can_restore_primary=False)
    if m>4 or not correct:
        return dict(out,discordance_p=[0,1],upper_loss=[0,100],test_state_count=None)
    states={core}
    # One missing observation can add one primary case, replace the previous
    # representative of that photo, or leave it unchanged. Allow deletions
    # as an outer envelope for incomplete Astra judgments as well.
    for _ in range(m):
        new=set(states)
        for s in states:
            for remove in [-1,0,1,2,3]:
                if remove!=-1 and not s[remove]:continue
                for add in [-1,0,1,2,3]:
                    t=tuple(x-int(i==remove)+int(i==add) for i,x in enumerate(s));new.add(t)
        states=new
    ps=[prob(w,l) for w,l,c,q in states]
    bounds=[up(l,c+l) for w,l,c,q in states if c+l>0]
    return dict(out,discordance_p=[min(ps),max(ps)],upper_loss=[min(bounds),max(bounds)] if bounds else None,
       missing_denominator_possible=any(l+c==0 for w,l,c,q in states),
       test_state_count=len(states),favorable=[min(x[0] for x in states),max(x[0] for x in states)],
       adverse=[min(x[1] for x in states),max(x[1] for x in states)])
if __name__=='__main__':
    a=json.loads(Path('aggregate.json').read_text());s=uncertainty(a)
    assert s==json.loads(Path('missingness.json').read_text())
    print('Alternative completion envelope verified.')

