"""Descriptive: per-trade R of the passed genome's entries (1-day breakout + 20/50-day trend filter,
SL 2x daily vol, TP 1R, max 10 days), one trade per coin at a time, no leverage/sizing effects.
Same intrabar rules as the engine. Cost: taker in+out + slippage."""
import numpy as np, numba as nb, pandas as pd
from run import load_all
A=load_all(); S=np.load('/home/user/sc/sig.npz')
sig=S['brk1d'].astype(np.float64); trend=S['trend']; elig=S['elig']; sigd=A['sigd']
O,H,L,C=A['O'],A['H'],A['L'],A['C']; slip=A['slip']
@nb.njit
def go(sig,trend,elig,sigd,O,H,L,C,slip,flip,slm,tpr,maxh):
    T,N=C.shape; res=[]
    for j in range(N):
        t=0
        while t<T-2:
            s=sig[t,j]
            if s==0 or not elig[t,j]: t+=1; continue
            d=1.0 if s>0 else -1.0
            if trend[t,j]!=d: t+=1; continue
            if flip: d=-d
            e=O[t+1,j]
            if e!=e: t+=1; continue
            e=e*(1+d*slip[j]); dist=slm*sigd[t,j]*e
            sl=e-d*dist; tp=e+d*tpr*dist; out=np.nan; k=t+1
            while k<min(T,t+1+maxh):
                if H[k,j]!=H[k,j]: k+=1; continue
                if (d>0 and L[k,j]<=sl) or (d<0 and H[k,j]>=sl):
                    ref=min(sl,O[k,j]) if d>0 else max(sl,O[k,j]); px=ref*(1-d*slip[j]); out=d*(px-e)/dist-(0.0005*2*e)/dist; break
                if (d>0 and H[k,j]>=tp) or (d<0 and L[k,j]<=tp):
                    out=tpr-(0.0007*e)/dist; break
                k+=1
            if out!=out:
                k=min(k,T-1); px=C[k,j]
                if px==px: out=d*(px-e)/dist-(0.001*e)/dist
            if out==out: res.append((t,j,out))
            t=k+1
    return res
T0=A['T0']
def table(flip):
    r=np.array(go(sig,trend,elig,sigd,O,H,L,C,slip,flip,2.0,1.0,960))
    yr=pd.to_datetime(T0*10**6+r[:,0].astype(np.int64)*900*10**9).year
    return pd.DataFrame({'y':yr,'R':r[:,2]})
a=table(False); b=table(True)
out=pd.DataFrame({'n':a.groupby('y').R.size(),'meanR':a.groupby('y').R.mean().round(3),'win':a.groupby('y').R.apply(lambda x:(x>0).mean()).round(3),'flip_meanR':b.groupby('y').R.mean().round(3)})
print(out); print('2018-25 meanR %.3f (n %d) flip %.3f'%(a[a.y<2026].R.mean(),(a.y<2026).sum(),b[b.y<2026].R.mean()))
