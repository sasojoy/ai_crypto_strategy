"""Descriptive, after the one-shot: per-year survival of the passed genome vs its coin-flip-direction twin, and its neighbours."""
import numpy as np, json
from run import *
from engine import GENE_SIZES
A=load_all(); F={f['name']:f for f in json.load(open('finalists.json'))}
g=np.array(F['brk1d']['g'])
def surv(g,st,flip=False,seeds=10):
    if not flip: return (run(A,g,st)[0]==1).mean()
    s=0
    for k in range(seeds): s+=(run(A,np.r_[g,1],st,seeds=np.arange(len(st))*17+k*104729)[0]==1).mean()
    return s/seeds
print('per year, brk1d vs flip twin')
for y in range(2018,2027):
    st=draw_starts(A,f'{y}-01-01',f'{y+1}-01-01' if y<2026 else '2026-12-18',800,y)
    r=run(A,g,st); print(y,'surv %.3f flip %.3f liq %.3f meanEq %.0f'%((r[0]==1).mean(),surv(g,st,True),(r[0]==-2).mean(),np.where(r[0]<0,0,r[1]).mean()))
print('neighbours on 2018-2023 and 2026 (one gene changed)')
TR=draw_starts(A,'2018-01-01','2024-01-01',2000,99); TE=draw_starts(A,'2026-01-01','2026-12-18',1000,2026)
names=['fam','filt','side','slm','tp','risk','K','hold','be','endg','prand']
for k in range(1,10):
    for v in range(GENE_SIZES[k]):
        if v==g[k]: continue
        h=g.copy(); h[k]=v
        print(names[k],v,'train %.3f  2026 %.3f'%(surv(h,TR),surv(h,TE)))
