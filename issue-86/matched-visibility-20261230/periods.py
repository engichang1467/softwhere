"""Secondary diagnostic requested in the five-agent review. No additional outcomes."""
import json,csv,itertools
from pathlib import Path
P=Path(__file__).resolve().parent
def secondary(r):
    results=[]
    for tag in ('fabricated','panel'):
        for fixture,group in r[tag]['groups'].items():
            record=dict(cohort=tag,fixture=fixture)
            for period in (0,1):
                t={}
                for shown in (0,1):
                    z=[(item,n) for ax,seq,item,n in group if (seq ^ period)==shown]
                    t[shown]=sum(n*item[('v' if shown else 'h')+'_reversed'] for item,n in z)*50/sum(n for _,n in z)
                    record[f'period{period+1}_'+('shown' if shown else 'hidden')]=t[shown]
                record[f'period{period+1}_delta']=t[1]-t[0]
            s=r[tag]['results'][fixture]
            record['pooled']=s['false_pp']
            record['hidden_first']=s['hidden_first'];record['shown_first']=s['visible_first']
            assert record['pooled']==(record['period1_delta']+record['period2_delta'])/2
            if fixture=='carry':
                assert record['period1_delta']==0 and record['period2_delta']==-100 and record['pooled']==-50
            if fixture=='period2':
                assert record['period1_delta']==0==record['period2_delta']==record['pooled']
            results.append(record)
    return results
if __name__=='__main__':
    for r in secondary(json.loads((P/'results.json').read_bytes())):
        if r['fixture'] in ['carry','period2','single']:print(r)

