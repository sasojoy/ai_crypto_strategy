"""Stage 1b: re-score the strongest training genomes on a fixed training set (2018-2023) against their coin-flip twins,
then score them once on validation (2024-2025) and pick at most one finalist per signal family (max 5)."""
import numpy as np, json
from run import *
from engine import PR
A=load_all()
hof=json.load(open('hof_all.json'))
allc=sorted([(v[0]/v[1],k) for k,v in hof.items() if v[1]>=1800 and int(k.split(',')[0])!=9],reverse=True)
from collections import defaultdict
_c=defaultdict(list)
for sc,k in allc:
    f=int(k.split(',')[0])
    if len(_c[f])<20: _c[f].append((sc,k))
cand=[x for v in _c.values() for x in v]
print(len(cand),'candidates')
TR=draw_starts(A,'2018-01-01','2024-01-01',4000,99)
VA=draw_starts(A,'2024-01-01','2026-01-01',2000,77)
TWS=10
def twin(g,starts,ntr_mean):
    # same money management, random entries; entry probability matched to the genome's trade count
    best=None
    for p in range(len(PR)):
        tg=g.copy(); tg[0]=9; tg[1]=0; tg[10]=p
        r=run(A,tg,starts[:500]); d=abs(r[3].mean()-ntr_mean)
        if best is None or d<best[0]: best=(d,p)
    tg=g.copy(); tg[0]=9; tg[1]=0; tg[10]=best[1]
    surv=np.zeros(len(starts))
    for s in range(TWS):
        r=run(A,tg,starts,seeds=np.arange(len(starts))*31+s*7919); surv+=(r[0]==1)
    return surv/TWS, tg
rows=[]
for sc,k in cand:
    g=np.array(list(map(int,k.split(','))))
    r=run(A,g,TR); s_tr=(r[0]==1).mean()
    tw,tg=twin(g,TR,r[3].mean())
    rows.append(dict(g=g.tolist(),fam=FAMS[g[0]],hof=sc,train=s_tr,train_twin=tw.mean(),trades=r[3].mean(),twin_g=tg.tolist()))
rows.sort(key=lambda x:-(x['train']-x['train_twin']))
for x in [r for r in rows if r['train']>r['train_twin']]:
    g=np.array(x['g']); r=run(A,g,VA); x['val']=(r[0]==1).mean()
    tw,_=twin(g,VA,r[3].mean()); x['val_twin']=tw.mean()
json.dump(rows,open('select.json','w'),indent=0)
for x in rows: print(x['fam'],x['g'],'train %.3f twin %.3f | val %.3f twin %.3f | trades %.1f'%(x['train'],x['train_twin'],x.get('val',np.nan),x.get('val_twin',np.nan),x['trades']))
