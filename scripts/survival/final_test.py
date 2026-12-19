"""Stage 2: the 2026 final exam. Run once, after the PREREG commit. Reads finalists.json (frozen)."""
import numpy as np, json, pandas as pd
from run import *
A=load_all(); F=json.load(open('finalists.json'))
import sys
DRY=len(sys.argv)>1 and sys.argv[1]=='dry'   # dry run on 2025 validation drops, to check the code; never reads 2026
TE=draw_starts(A,'2025-01-01','2026-01-01',300,5) if DRY else draw_starts(A,'2026-01-01','2026-12-18',1000,2026)
t26=bar_of(A,'2025-01-01' if DRY else '2026-01-01'); blk=(TE-t26)//960
q=np.array([pd.Timestamp(A['T0']*10**6+int(b)*900*10**9).quarter for b in TE])
rng=np.random.default_rng(1)
def boot_p(d):
    ub=np.unique(blk); obs=d.mean(); bm=[]
    idx={b:np.where(blk==b)[0] for b in ub}
    for _ in range(10000):
        pick=rng.choice(ub,len(ub)); ii=np.concatenate([idx[b] for b in pick]); bm.append(d[ii].mean())
    bm=np.array(bm); return float(((bm-obs)>=obs).mean()), np.percentile(bm,[2.5,97.5]).tolist()
res=[]
for f in F:
    g=np.array(f['g']); tg=np.array(f['twin_g']); fg=np.array(f['g']+[1])
    r=run(A,g,TE); s=(r[0]==1).astype(float)
    tw=np.zeros(len(TE)); rt=np.zeros(len(TE))
    for k in range(20):
        tw+=(run(A,fg,TE,seeds=np.arange(len(TE))*17+k*104729)[0]==1)   # PRIMARY twin: same coin+moment, coin-flip direction
        rt+=(run(A,tg,TE,seeds=np.arange(len(TE))*31+k*7919)[0]==1)     # descriptive twin: random coin+moment
    tw/=20; rt/=20; d=s-tw; p,ci=boot_p(d)
    qd=[float(d[q==k].mean()) for k in (1,2,3,4)]
    res.append(dict(name=f['name'],g=f['g'],surv=s.mean(),twin=tw.mean(),rand_twin=rt.mean(),twin_by_q=[float(tw[q==k].mean()) for k in (1,2,3,4)],diff=d.mean(),diff_ci=ci,p=p,q_diff=qd,
        q_better=int(sum(x>0 for x in qd)),liq=float((r[0]==-2).mean()),ruin=float((r[0]==-1).mean()),timeout=float((r[0]==0).mean()),
        mean_eq=float(np.where(r[0]==1,r[1],np.where(r[0]<0,0,r[1])).mean()),median_eq=float(np.median(r[1])),trades=float(r[3].mean()),
        hours_to_target=float(np.median(r[2][r[0]==1])/4) if (r[0]==1).any() else None, surv_by_q=[float(s[q==k].mean()) for k in (1,2,3,4)]))
# Holm
order=np.argsort([x['p'] for x in res]); m=len(res); prev=0
for rank,i in enumerate(order):
    adj=min(1.0,max(prev,(m-rank)*res[i]['p'])); res[i]['p_holm']=adj; prev=adj
for x in res:
    x['verdict']='PASS' if (x['p_holm']<0.05 and x['q_better']>=3) else ('CONSISTENT' if all(v>0 for v in x['q_diff']) else 'NOT HELD')
json.dump(res,open('dry_result.json' if DRY else 'final_result.json','w'),indent=1)
for x in res: print(x['name'],'surv %.3f twin %.3f diff %+.3f p %.3f holm %.3f q %s %s'%(x['surv'],x['twin'],x['diff'],x['p'],x['p_holm'],[round(v,3) for v in x['q_diff']],x['verdict']))
