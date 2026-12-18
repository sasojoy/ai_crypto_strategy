"""Stage 1c: for the best 5 per family (by validation edge over the random-entry twin), add the direction-flip twin
(same coin and same moment, direction by coin flip; 10 seeds) on train and validation. Finalists: per family the genome
with the largest validation edge over the direction-flip twin, among those beating both twins on train AND validation;
top 5 families."""
import numpy as np, json
from run import *
A=load_all(); R=json.load(open('select.json'))
TR=draw_starts(A,'2018-01-01','2024-01-01',4000,99); VA=draw_starts(A,'2024-01-01','2026-01-01',2000,77)
from collections import defaultdict
b=defaultdict(list)
for r in R:
    if 'val' in r: b[r['fam']].append(r)
out=[]
for f,rs in b.items():
    rs.sort(key=lambda r:-(r['val']-r['val_twin']))
    for r in rs[:5]:
        g=np.array(r['g']+[1])
        for nm,st in (('train',TR),('val',VA)):
            s=np.zeros(len(st))
            for k in range(10): s+=(run(A,g,st,seeds=np.arange(len(st))*17+k*104729)[0]==1)
            r[nm+'_dflip']=(s/10).mean()
        out.append(r); print(f,r['g'],'train %.3f rnd %.3f flip %.3f | val %.3f rnd %.3f flip %.3f'%(r['train'],r['train_twin'],r['train_dflip'],r['val'],r['val_twin'],r['val_dflip']),flush=True)
json.dump(out,open('select2.json','w'),indent=0)
