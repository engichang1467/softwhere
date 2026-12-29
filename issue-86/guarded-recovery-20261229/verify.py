"""Verify public numeric evidence with Python 3.10+ and no network or extra dependencies."""
from pathlib import Path
import csv,json,hashlib,math
from collections import Counter
P=Path(__file__).resolve().parent
def check(ok,msg):
    if not ok:raise ValueError(msg)
def load(f):return json.loads((P/f).read_bytes())
def fhash(name):return hashlib.sha256((P/name).read_bytes()).hexdigest()
def equal(x,y):return abs(x-y)<1e-11
def quantile(a,t):
    z=t*(len(a)-1);j=math.floor(z)
    return a[j]+(z-j)*(a[min(j+1,len(a)-1)]-a[j])
def main():
    names=[]
    for s in (P/'SHA256SUMS.txt').read_text().splitlines():
        h,n=s.split('  ',1)
        check(n==Path(n).name and n not in names and fhash(n)==h,'checksum '+n)
        names.append(n)
    A=load('aggregate.json');M=A['methods'];B=A['inference'];S=A['stages']
    check(len([x for x in names if x.endswith('.png')])==12 and 'guarded-recovery.pdf' in names,'figures or report')
    check(A['training']==0 and A['released']==A['defaults_changed']==False,'research hold')
    check(A['study'] in (P/'registration.md').read_text() and A['route_sha'] in (P/'routing.md').read_text(),'study lock')
    check(A['study']==B['study'] and B['route']==A['route_sha'] and B['tip']==A['receipt_sha'],'identities')
    for label in ['rules.py','independent.py','test_rules.py','reference.py','trial.py']:
        check(load('public-commitments.json')['code'][label]==fhash(label),'implementation hash')
    check(hashlib.sha256((json.dumps(load('public-commitments.json')['code'],sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n').encode()).hexdigest()==A['code'],'code manifest')
    for name,m in M.items():
        c=m['changes']
        check(m['offers']==2048 and m['prompts']==1024 and m['supported']==768,'denominator')
        check(m['retained']+m['withheld']==768 and m['withheld']+m['false_accepts']==m['errors'],'classification')
        check(m['false_accepts']==m['wrong_box']+m['ambiguous']+m['absent'],'probe partitions')
        check(m['errors']==M['luna']['errors']-c['recovered']-c['removed_probe']+c['lost']+c['added_probe'],'transition accounting')
        check(equal(m['error_pct'],100*m['errors']/2048),'rate')
    g=M['guard']['changes']
    check(g['lost']==0 and g['removed_probe']==0,'guard retention')
    flow=A['flow']
    check(flow['staged']-flow['metadata_reject']-flow['screen_reject']-flow['unused']==512==flow['distinct_authors'],'cohort')
    for group in ['stratum','kind','subtype','occluded','part']:
        rows=[t for k,t in A['strata'].items() if k.startswith(group+'_')]
        for m in set(M)-{'raw'}:
            for field in ['offers','supported','retained','withheld','wrong_box','absent','ambiguous','errors','eligible']:
                check(sum(j[m][field] for j in rows)==M[m][field],group+' '+field)
    K=A['quota'];U=A['distinct'];E=A['diagnostics']['eligible']
    check(K==min(E,112) and K<=U<=3*K,'union sizes')
    check(A['diagnostics']['conflict']==E+A['diagnostics']['sibling'],'eligibility')
    check(B['calls']==4096+flow['unique_descriptions']+3*U==sum(v['n'] for v in S.values()),'task counts')
    check(B['ties']==sum(v['ties'] for v in S.values()),'unresolved count')
    for s,v in S.items():
        input0,cache,write,output=(8000,400,10000,40000) if s.startswith('a_') else (100,10,125,0 if s in ('verify','describe') else 500)
        check((v['inputs']-v['cache_writes']-v['cached'])*input0+cache*v['cached']+write*v['cache_writes']+output*v['outputs']==v['nano'],'price '+s)
    check(sum(v['nano'] for v in S.values())==B['spend']==A['luna_cost']+A['astra_union']<=B['peak']<=8*10**9 and B['holds']==0,'cap and settlement')
    for mode,r in A['dollar_sensitivity'].items():
        for cap,t in r.items():
            check(0<=t['paid']<=t['budget'] and 0<=t['n']<=K and t['offers']==2048,'spend prefix')
            if t['n']==K: check(t['errors']==M[mode]['errors'],'full prefix')
    hist=load('photo-counts.json')
    methods=['luna','guard','replace','uncertainty','random','uncertainty_guard','random_guard']
    n=good=bad=harm=repairs=gross=opportunities=changed=0;prod=1.;strata=Counter();totals=Counter();diffs=Counter()
    for row in hist:
        kind,repaired,harms,eligible,*v=row
        count=v.pop()
        check(len(v)==len(methods) and v[1]-v[0]==harms-repaired,'photo outcomes')
        n+=count;strata[kind]+=count;delta=v[1]-v[0];diffs[delta]+=count
        good+=count*(delta<0);bad+=count*(delta>0)
        harm+=count*(harms>0);gross+=count*harms;repairs+=count*repaired;opportunities+=count*(eligible>0);changed+=count*(harms+repaired>0)
        prod*=(1-delta/2)**count
        for label,num in zip(methods,v):totals[label]+=count*num
    check(strata==dict(ordinary=256,ambiguous=128,absent=128) and n==512,'stratification')
    primary=A['primary']
    check(opportunities==primary['opportunities'] and changed==primary['changed_photos'],'opportunity count')
    check(gross==g['added_probe'] and repairs==g['recovered'] and harm==primary['harm_photos'],'gross changes')
    check(math.isclose(primary['e'],prod,rel_tol=1e-12),'product')
    check(all(totals[k]==M[k]['errors'] for k in methods),'policy totals')
    if harm==0:check(equal(primary['global_upper'],100*(1-.025**(1/512))),'upper risk')
    freq=load('bootstrap-counts.json')
    for name,s in A['intervals'].items():
        l,r=name.split('-')
        check(s['errors']==M[l]['errors']-M[r]['errors'] and equal(s['delta'],s['errors']*100/2048),'difference')
        a=sorted(x*100/2048 for k,c in freq[name].items() for x in [int(k)]*c)
        check(len(a)==20000 and s['improved']+s['tied']+s['worse']==512,'draws')
        for field,level in [('ci95',.025),('ci975',.0125)]:
            check(all(equal(v,quantile(a,q)) for v,q in zip(s[field],(level,1-level))),'quantiles')
    reg=A['intervals']['guard-luna']
    check(good==reg['improved'] and bad==reg['worse'],'signs')
    gate=dict(improved_11_or_more=good>=11,ci_negative=reg['ci975'][1]<0,e_at_least_40=prod>=40,zero_probe_additions=gross==0,zero_lost_supported=g['lost']==0,capacity=E<=112)
    check(gate==primary['gate'] and all(gate.values())==primary['passes'],'final gate')
    d=load('diagnostic.json')
    check(sum(d['missed_support_by_first_block'].values())==M['luna']['withheld'],'diagnostic')
    check(d['missed_support_by_first_block']['restored']==g['recovered'],'restored')
    sw=load('switches.json')
    t=sw['counts'];sb=sw['two_point_denominators']
    check(t['eligible']==E and t['other_offer_gain']+t['shared_gain']==M['replace']['changes']['recovered'] and t['shared_gain']==g['recovered'],'alternate box')
    check(sb['both_mismatch']==sb['supported']+sb['probe'] and sb['confirmed_supported']==t['other_offer_gain']==sb['astra_confirmed'],'exploratory denominator')
    for name in names:
        if name.endswith('.csv'):
            with (P/name).open() as f:rec=list(csv.reader(f))
            check(len(rec)>1 and len(set(map(len,rec)))==1,'CSV '+name)
    print('Verified',len(names),'SHA-256 entries, 512 photos, 2048 offers,',B['calls'],'requests, every interval and the registered decision.')
    print('Guarded errors',M['guard']['errors'],'strict errors',M['luna']['errors'],'passed',primary['passes'])
if __name__=='__main__':main()
