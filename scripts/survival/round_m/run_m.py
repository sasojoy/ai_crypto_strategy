import numpy as np, numba as nb, pandas as pd
import sys; sys.path.append("/home/user/sc/d")
from engine_m import *
from signals_c import FAMS
CONFMAP=[f for f in FAMS if f!='random']   # gene conf: 0 = none, c>0 -> CONFMAP[c-1] (11 options)
def load_all():
    D=np.load('/home/user/sc/data15.npz'); S=np.load('/home/user/sc/c/sigc.npz')
    A={k:D[k].astype(np.float64) for k in 'OHLCF'}
    A['V1h']=S['v1h'].astype(np.float64); A['elig']=S['elig']; A['sigd']=S['sigd'].astype(np.float64); A['trend']=S['trend']
    A['SIG']={f:S[f].astype(np.float32) for f in FAMS if f!='random'}
    A['CONF']={f:S['conf_'+f] for f in CONFMAP}
    syms=list(D['syms']); A['slip']=np.array([0.0003 if s in('BTCUSDT','ETHUSDT') else 0.001 for s in syms]); A['T0']=int(D['T0'])
    A['zconf']=np.zeros((1,1),np.int8); return A
@nb.njit(parallel=True,cache=True)
def batch(starts,g,TARGET,O,H,L,C,V1h,F,SIG,CONF,elig,sigd,trend,slip,seeds):
    n=len(starts); st=np.zeros(n,np.int64); eq=np.zeros(n); kk=np.zeros(n,np.int64); nt=np.zeros(n,np.int64)
    for i in nb.prange(n):
        a,b,c,d=sim(starts[i],g,TARGET,O,H,L,C,V1h,F,SIG,CONF,elig,sigd,trend,slip,seeds[i]); st[i]=a; eq[i]=b; kk[i]=c; nt[i]=d
    return st,eq,kk,nt
def run(A,g,starts,target,seeds=None):
    g=np.asarray(g,np.int64)
    if seeds is None: seeds=np.arange(len(starts))+12345
    f=FAMS[g[0]]; S=A['SIG'][f] if f!='random' else A['SIG']['brk4h']
    Cf=A['CONF'][CONFMAP[g[12]-1]] if g[12]>0 else A['CONF']['brk4h']
    return batch(np.asarray(starts,np.int64),g,float(target),A['O'],A['H'],A['L'],A['C'],A['V1h'],A['F'],S,Cf,A['elig'],A['sigd'],A['trend'],A['slip'],np.asarray(seeds,np.int64))
def bar_of(A,ts): return int((pd.Timestamp(ts,tz='UTC').value//10**6-A['T0'])//(15*60*1000))
def draw_starts(A,lo,hi,n,seed):
    a=bar_of(A,lo); b=bar_of(A,hi)-961; rng=np.random.default_rng(seed); return a+4*rng.integers(0,(b-a)//4,n)
def ev(r): return np.where(r[0]<0,0.0,r[1])
