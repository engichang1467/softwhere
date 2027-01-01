"""Collect verified absolute tanh gates and repetition aggregates without prediction text."""
import argparse
from pathlib import Path
import json,math,re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def check(ok):
    if not ok:
        raise ValueError("inconsistent terminal evidence")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--receipts',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    data=json.loads((args.report/'summary.json').read_text())
    check(data['sidecars_verified'] and data['training_updates']==0)
    evidence={}
    for seed in (42,43):
        gs=[]
        for rank in range(4):
            d=json.loads((args.receipts/f'seed-{seed}'/f'rank-{rank}.json').read_text())
            ident=d['identity']
            check(d['complete'] and ident['rank']==rank and ident['seed']==seed and ident['mode']=='measure')
            check(ident['selector_updates']==ident['reader_updates']==0)
            g=ident['gates']
            check(len(g)==18 and all(re.fullmatch(r'gates/(attn|ff)_layer_\d+',k) and math.isfinite(v) and 0<=v<=1 for k,v in g.items()))
            gs.append(g)
        check(all(g==gs[0] for g in gs))
        idx=sorted({int(k.split('_')[-1]) for k in g})
        check(len(idx)==9)
        evidence[str(seed)]={'layers':idx,'attention':[g[f'gates/attn_layer_{i}'] for i in idx],
                              'ff':[g[f'gates/ff_layer_{i}'] for i in idx]}
    result=dict(quantity='Absolute tanh gate at update 128. Exact agreement across four ranks.',readers=evidence)
    render(result,data,args.report)
    (args.report/'gates.json').write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n')

def render(gates,data,root):
    ink='#122D43'
    colors=['#116F87','#B44726']
    fig=plt.figure(figsize=(12.8,7.8),facecolor='#FCFDFE')
    fig.text(.052,.928,'SOFTWHERE   /   FROZEN READERS      +      ENGINEERING ONLY',fontsize=11,weight='bold',color=colors[0])
    fig.text(.05,.843,'Visual gates and repeated outputs',color=ink,fontsize=24,weight='bold')
    fig.text(.052,.784,'Absolute gate values show the strength of each residual switch. They do not measure the effect on grounding.',color='#42576B',fontsize=12)
    for j,(kind,label) in enumerate([('attention','Cross-attention'),('ff','Feed-forward')]):
        ax=fig.add_axes([.076+j*.479,.417,.410,.255])
        ax.set_title(label,loc='left',fontsize=15,pad=12,weight='bold',color=ink)
        for i,seed in enumerate(['42','43']):
            r=gates['readers'][seed]
            ax.plot(r['layers'],1000*np.array(r[kind]),'o-',label=f'B{seed}',color=colors[i],lw=2.2)
        ax.set_xticks(r['layers'])
        ax.spines[:].set_visible(False)
        ax.grid(axis='y',color='#DDE6EF',zorder=0)
        ax.set_ylim(bottom=0,top=ax.get_ylim()[1]*1.25)
        ax.legend(ncol=2,frameon=False,loc='upper left',fontsize=9)
        ax.tick_params(length=0,labelsize=9,pad=5)
        ax.set_ylabel('Gate magnitude × 1,000',size=10)
        ax.set_xlabel('Decoder layer index',size=10)
    fig.text(.052,.26,'Native K72     /     same output for two different requests on the same photo',fontsize=13,color=ink,weight='bold')
    for j,seed in enumerate(['42','43']):
        a=data['readers'][seed]['arms']['A']
        rep=a['repetition']
        fig.text(.054+j*.479,.181,f"B{seed}     {rep['same_as_foil_pct']:.1f}% of disjoint pairs    ·    {rep['distinct_suffixes']}/{a['expressions']} distinct suffixes",color=colors[j],fontsize=12,weight='bold')
    fig.text(.052,.075,"Equality compares full generated token suffixes, including invalid outputs. There are 34 disjoint pairs and 205 requests per reader.",fontsize=10.5,color='#42576B')
    fig.savefig(root/'gates.png',dpi=150)
    plt.close(fig)

if __name__=='__main__':
    main()

