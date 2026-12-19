"""Round B 2026 exam (target 2x, money question). Run once after the PREREG commit.
H_B: mean ending equity > 5000 (liquidation/ruin = 0). One-sided 10-day block bootstrap, Holm over 5.
PASS = p_holm < 0.05 AND mean ending equity above the coin-flip-direction twin AND >= 3 of 4 quarters above 5000."""
import numpy as np, json, pandas as pd, sys
sys.path.insert(0,'/home/user/sc/b')
from run import *
A=load_all(); F=json.load(open('finalists_ev.json'))
DRY=len(sys.argv)>1 and sys.argv[1]=='dry'
TE=draw_starts(A,'2025-01-01','2026-01-01',300,5) if DRY else draw_starts(A,'2026-01-01','2026-12-18',1000,2026)
t0=bar_of(A,'2025-01-01' if DRY else '2026-01-01'); blk=(TE-t0)//960
q=np.array([pd.Timestamp(A['T0']*10**6+int(b)*900*10**9).quarter for b in TE]); rng=np.random.default_rng(1)
def ev(r): return np.where(r[0]<0,0.0,r[1])
def boot_p(d):
    ub=np.unique(blk); obs=d.mean(); idx={b:np.where(blk==b)[0] for b in ub}; bm=[]
    for _ in range(10000):
        pick=rng.choice(ub,len(ub)); bm.append(d[np.concatenate([idx[b] for b in pick])].mean())
    bm=np.array(bm); return float(((bm-obs)>=obs).mean()), np.percentile(bm,[2.5,97.5]).tolist()
res=[]
for f in F:
    g=np.array(f['g']); r=run(A,g,TE); e=ev(r)
    tw=np.zeros(len(TE)); fg=g[:12].copy(); fg[11]=1
    for k in range(20): tw+=ev(run(A,fg,TE,seeds=np.arange(len(TE))*17+k*104729))
    tw/=20; p,ci=boot_p(e-5000.0)
    res.append(dict(name=f['name'],g=f['g'],mean_eq=float(e.mean()),ci=[c+5000 for c in ci],p=p,twin=float(tw.mean()),
        surv=float((r[0]==1).mean()),liq=float((r[0]==-2).mean()),median_eq=float(np.median(e)),q_eq=[float(e[q==k].mean()) for k in (1,2,3,4)],trades=float(r[3].mean())))
order=np.argsort([x['p'] for x in res]); m=len(res); prev=0
for rank,i in enumerate(order):
    adj=min(1.0,max(prev,(m-rank)*res[i]['p'])); res[i]['p_holm']=adj; prev=adj
for x in res:
    x['verdict']='PASS' if (x['p_holm']<0.05 and x['mean_eq']>x['twin'] and sum(v>5000 for v in x['q_eq'])>=3) else 'NOT HELD'
json.dump(res,open('dry_ev.json' if DRY else 'final_ev_result.json','w'),indent=1)
for x in res: print(x['name'],'EV %.0f ci %s twin %.0f p %.3f holm %.3f surv %.3f liq %.3f q %s %s'%(x['mean_eq'],[round(c) for c in x['ci']],x['twin'],x['p'],x['p_holm'],x['surv'],x['liq'],[round(v) for v in x['q_eq']],x['verdict']))
