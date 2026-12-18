"""Round B selection: target 2x, fitness = mean ending equity (liquidation/ruin = 0).
Top 10 per family by breeding score -> re-score on 2018-23 (4000 drops) and 2024-25 (2000 drops) with the
coin-flip-direction twin (10 seeds). Finalist per family: largest 2024-25 EV among genomes whose EV > 5000 AND > twin EV
on both periods. Up to 5 families by 2024-25 EV."""
import numpy as np, json, glob, sys
sys.path.insert(0,'/home/user/sc/b')
from run import *
A=load_all()
def ev(r): return np.where(r[0]<0,0.0,r[1])
TR=draw_starts(A,'2018-01-01','2024-01-01',4000,99); VA=draw_starts(A,'2024-01-01','2026-01-01',2000,77)
rows=[]
for f in sorted(glob.glob('hof_f*.json')):
    h=json.load(open(f)); c=sorted([(v[0]/v[1],k) for k,v in h.items() if v[1]>=1800],reverse=True)[:10]
    for sc,k in c:
        g=np.array(list(map(int,k.split(','))))
        x=dict(g=g.tolist(),fam=FAMS[g[0]],breed=sc)
        for nm,st in (('train',TR),('val',VA)):
            r=run(A,g,st); e=ev(r); x[nm]=e.mean(); x[nm+'_surv']=(r[0]==1).mean(); x[nm+'_liq']=(r[0]==-2).mean(); x[nm+'_trades']=r[3].mean()
            if g[0]!=9:
                t=0
                for s in range(10): t+=ev(run(A,np.r_[g[:11],1],st,seeds=np.arange(len(st))*17+s*104729)).mean()
                x[nm+'_flip']=t/10
            else: x[nm+'_flip']=np.nan
        rows.append(x); print(x['fam'],x['g'],'train %.0f flip %.0f surv %.3f | val %.0f flip %.0f surv %.3f | tr %.1f'%(x['train'],x['train_flip'],x['train_surv'],x['val'],x['val_flip'],x['val_surv'],x['train_trades']),flush=True)
json.dump(rows,open('select_ev.json','w'),indent=0)
