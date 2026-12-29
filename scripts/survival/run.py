import numpy as np, numba as nb, time
from engine import *
import signals
FAMS=signals.FAMS
def load_all():
    D=np.load('/home/user/sc/data15.npz'); S=np.load('/home/user/sc/sig.npz')
    A={k:D[k].astype(np.float64) for k in 'OHLCF'}
    A['V1h']=S['v1h'].astype(np.float64); A['elig']=S['elig']; A['sigd']=S['sigd'].astype(np.float64); A['trend']=S['trend']
    A['SIG']={f:S[f].astype(np.float32) for f in FAMS[:-1]}; A['SIG']['random']=np.zeros((1,1),np.float32)
    syms=list(D['syms']); slip=np.array([0.0003 if s in('BTCUSDT','ETHUSDT') else 0.001 for s in syms])
    A['slip']=slip; A['T0']=int(D['T0']); return A
@nb.njit(parallel=True,cache=True)
def batch(starts,g,O,H,L,C,V1h,F,SIG,elig,sigd,trend,slip,seeds):
    n=len(starts); st=np.zeros(n,np.int64); eq=np.zeros(n); kk=np.zeros(n,np.int64); nt=np.zeros(n,np.int64)
    for i in nb.prange(n):
        a,b,c,d=sim(starts[i],g,O,H,L,C,V1h,F,SIG,elig,sigd,trend,slip,seeds[i]); st[i]=a; eq[i]=b; kk[i]=c; nt[i]=d
    return st,eq,kk,nt
def run(A,g,starts,seeds=None):
    g=np.asarray(g,np.int64)
    if seeds is None: seeds=np.arange(len(starts))+12345
    S=A['SIG'][FAMS[g[0]]]
    if FAMS[g[0]]=='random': S=A['SIG']['brk4h']   # not read by the random family
    return batch(np.asarray(starts,np.int64),g,A['O'],A['H'],A['L'],A['C'],A['V1h'],A['F'],S,A['elig'],A['sigd'],A['trend'],A['slip'],np.asarray(seeds,np.int64))
def bar_of(A,ts):
    import pandas as pd
    return int((pd.Timestamp(ts,tz='UTC').value//10**6-A['T0'])//(15*60*1000))
def draw_starts(A,lo,hi,n,seed):
    a=bar_of(A,lo); b=bar_of(A,hi)-961
    rng=np.random.default_rng(seed); return a+4*rng.integers(0,(b-a)//4,n)   # on the hour; decision at close of start bar
if __name__=='__main__':
    A=load_all(); st=draw_starts(A,'2018-01-01','2024-01-01',2000,1)
    for g in ([9,0,0,3,5,5,0,3,0,0,1],[0,0,0,3,2,3,0,2,0,0,0]):
        t=time.time(); r=run(A,g,st); print(g,'surv',(r[0]==1).mean(),'liq',(r[0]==-2).mean(),'ruin',(r[0]==-1).mean(),'meanEq',r[1].mean().round(0),'trades',r[3].mean(),round(time.time()-t,2),'s')
