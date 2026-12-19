"""Round G lineage = round F lineage with every trader forced to enter with resting limit orders (trait 33 fixed on),
combining the two things that helped: lineage pacing (round E) and lower entry cost (round D).
Round F lineage = round E lineage + trade notebook. Every finished trader leaves its trades: market regime (BTC 20/50d
trend), the 11 families' recent signs on that coin at the decision, the direction taken and the outcome in R.
A newcomer dropped at bar s reads ONLY notes of traders whose runs ended before s (last 4,000 notes of each regime), fits a
ridge regression (lambda 50) of the long-direction outcome (direction x R, clipped to +-3) on the 11 signs, and sets its
signal weights to that lesson (scaled to max |w| = 0.95) plus its own personality noise (sd 0.5 in logit space).
Its other 13 traits come from the round E update (survivors, min spread 0.35, death-cause lessons). Same drops and noise
seeds as round E. Coin-flip-direction twins (5 seeds) as in round E."""
import numpy as np, json, sys, pandas as pd
sys.path.insert(0,'/home/user/sc/g')
from engine_f import *
D=np.load('/home/user/sc/data15.npz'); S=np.load('/home/user/sc/c/sigc.npz')
FAM=['brk4h','brk1d','brk1w','rsivol','fade24','crashbuy','funding','xmom','emax','squeeze','btclead']
A=[D[k].astype(np.float64) for k in 'OHLC']; V1h=S['v1h'].astype(np.float64); Fd=D['F'].astype(np.float64)
CONF=np.stack([S['conf_'+f] for f in FAM]); elig=S['elig']; sigd=S['sigd'].astype(np.float64); trend=S['trend']
syms=list(D['syms']); slip=np.array([0.0003 if s in('BTCUSDT','ETHUSDT') else 0.001 for s in syms]); T0=int(D['T0'])
def bar(ts): return int((pd.Timestamp(ts,tz='UTC').value//10**6-T0)//900000)
drops=np.arange(bar('2018-03-01'),bar('2026-12-07'),48)
NB=np.zeros((64,4))
def go(th,s,flip,seed):
    r=sim(int(s),th,flip,A[0],A[1],A[2],A[3],V1h,Fd,CONF,elig,sigd,trend,slip,seed,NB); return r,NB[:r[4]].copy()
rng=np.random.default_rng(2026)
mu=np.zeros(NP); sd=np.ones(NP); out=[]; notes=[]   # notes: (available_from_bar, regime, signs[11], y)
def lesson(s):
    av=[x for x in notes if x[0]<=s]
    W=np.zeros(22); ok=True
    for reg in (0,1):
        rows=[x for x in av if x[1]==reg][-4000:]
        if len(rows)<300: return None
        X=np.array([x[2] for x in rows],float); y=np.clip(np.array([x[3] for x in rows]),-3,3)
        w=np.linalg.solve(X.T@X+50*np.eye(11),X.T@y); W[reg*11:(reg+1)*11]=0.95*w/(np.abs(w).max()+1e-12)
    return W
for m,s in enumerate(drops):
    done=[x for x in out if x['end']<=s]
    if len(done)>=50:
        rec=done[-300:]; surv=[x for x in rec if x['st']==1]
        if len(surv)<20: surv=sorted(rec,key=lambda x:-x['eq'])[:20]
        Z=np.array([x['z'] for x in surv]); mu=0.7*mu+0.3*Z.mean(0); sd=np.maximum(0.35,0.7*sd+0.3*Z.std(0))
        deaths=[x for x in rec if x['st']!=1]
        if deaths:
            if np.mean([x['st']==-2 for x in deaths])>0.6: mu[26]-=0.02
            if np.mean([x['st']==0 for x in deaths])>0.6: mu[27]+=0.02
    e1=rng.standard_normal(NP); z=mu+sd*e1
    W=lesson(s); used=W is not None
    if used:
        p=np.clip((W+1)/2,0.01,0.99); z[:22]=np.log(p/(1-p))+0.5*e1[:22]
    z[33]=8.0   # always use limit entries
    th=theta_of(z)
    (st,eq,kk,nt,nn),nb_=go(th,s,0,m)
    fl=[go(th,s,1,m*7+q)[0][0]==1 for q in range(5)]
    end=int(s)+int(kk)+2
    for row in nb_:
        dec=int(row[0]); j=int(row[1]); reg=0 if trend[dec,0]>0 else 1
        notes.append((end,reg,CONF[:,dec,j].astype(float),row[2]*row[3]))
    out.append(dict(i=m,start=int(s),end=end,st=int(st),eq=float(eq),trades=int(nt),z=z.tolist(),flip=float(np.mean(fl)),lesson=used,
                    W=W.tolist() if (used and m%50==0) else None))
    if m%500==0: print(m,pd.Timestamp(T0*10**6+int(s)*900*10**9).date(),'recent surv %.3f flip %.3f notes %d'%(np.mean([x['st']==1 for x in out[-500:]]),np.mean([x['flip'] for x in out[-500:]]),len(notes)),flush=True)
json.dump(dict(T0=T0,fam=FAM,traders=out),open('lineage_g.json','w'))
