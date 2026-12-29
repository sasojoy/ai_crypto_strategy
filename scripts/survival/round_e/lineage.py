"""Round E lineage: traders dropped every 12 h from 2018-03-01 to 2026-12-07, in time order. Trader m samples its own
personality from a distribution fitted ONLY on traders whose 10 days had already ended before m's drop (no peeking).
Update (cross-entropy style): elite = survivors among the last 300 finished (at least the top 20 by ending equity),
mean <- 0.7 mean + 0.3 elite mean, spread <- max(0.35, 0.7 spread + 0.3 elite spread) so nobody is a copy.
Lessons from deaths (last 300 finished deaths): > 60 % liquidated -> base-risk mean -0.02; > 60 % timed out -> boldness mean +0.02.
Controls on the same drops and seeds: a non-learning lineage (always the starting distribution) and a coin-flip-direction
twin of every learning trader (5 seeds)."""
import numpy as np, json, sys, pandas as pd
sys.path.insert(0,'/home/user/sc/e')
from engine_e import *
D=np.load('/home/user/sc/data15.npz'); S=np.load('/home/user/sc/c/sigc.npz')
FAM=['brk4h','brk1d','brk1w','rsivol','fade24','crashbuy','funding','xmom','emax','squeeze','btclead']
A=[D[k].astype(np.float64) for k in 'OHLC']; V1h=S['v1h'].astype(np.float64); Fd=D['F'].astype(np.float64)
CONF=np.stack([S['conf_'+f] for f in FAM]); elig=S['elig']; sigd=S['sigd'].astype(np.float64); trend=S['trend']
syms=list(D['syms']); slip=np.array([0.0003 if s in('BTCUSDT','ETHUSDT') else 0.001 for s in syms]); T0=int(D['T0'])
def bar(ts): return int((pd.Timestamp(ts,tz='UTC').value//10**6-T0)//900000)
drops=np.arange(bar('2018-03-01'),bar('2026-12-07'),48)
def go(th,s,flip,seed): return sim(int(s),th,flip,A[0],A[1],A[2],A[3],V1h,Fd,CONF,elig,sigd,trend,slip,seed)
rng=np.random.default_rng(2026)
mu=np.zeros(NP); sd=np.ones(NP); fin=[]   # finished traders: (end_bar, z, status, eq)
out=[]; ptr=0; order=[]
for m,s in enumerate(drops):
    # traders finished before this drop
    done=[x for x in out if x['end']<=s]
    if len(done)>=50:
        rec=done[-300:]
        surv=[x for x in rec if x['st']==1]
        if len(surv)<20: surv=sorted(rec,key=lambda x:-x['eq'])[:20]
        Z=np.array([x['z'] for x in surv])
        mu=0.7*mu+0.3*Z.mean(0); sd=np.maximum(0.35,0.7*sd+0.3*Z.std(0))
        deaths=[x for x in rec if x['st']!=1]
        if deaths:
            liq=np.mean([x['st']==-2 for x in deaths]); tmo=np.mean([x['st']==0 for x in deaths])
            if liq>0.6: mu[26]-=0.02
            if tmo>0.6: mu[27]+=0.02
    e1=rng.standard_normal(NP)
    z=mu+sd*e1; th=theta_of(z); z0=e1; th0=theta_of(z0)       # learning trader and non-learning control (same noise)
    st,eq,kk,nt=go(th,s,0,m)
    st0,eq0,_,nt0=go(th0,s,0,m)
    fl=[go(th,s,1,m*7+q)[0]==1 for q in range(5)]
    out.append(dict(i=m,start=int(s),end=int(s)+961+int(kk),st=int(st),eq=float(eq),trades=int(nt),z=z.tolist(),
                    st0=int(st0),eq0=float(eq0),flip=float(np.mean(fl)),mu=mu.tolist() if m%50==0 else None))
    out[-1]['end']=int(s)+kk+2   # the trader's run ends here (death/target/time-up)
    if m%500==0: print(m,pd.Timestamp(T0*10**6+int(s)*900*10**9).date(),'recent surv learn %.3f nolearn %.3f'%(np.mean([x['st']==1 for x in out[-500:]]),np.mean([x['st0']==1 for x in out[-500:]])),flush=True)
json.dump(dict(drops=drops.tolist(),T0=T0,fam=FAM,traders=out),open('lineage.json','w'))
