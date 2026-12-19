"""Round J = round D + gene 17 'market regime': 0 trade always; 1 open new trades only when BTC's 7-day realized volatility is
above its trailing 365-day median (big-move regime, where a 4x is more reachable); 2 only when below. Causal (bars <= t).
Engine unchanged: the regime is applied by passing a masked eligibility array."""
import numpy as np, pandas as pd, sys
sys.path.insert(0,'/home/user/sc/d')
import run_d
from run_d import *
GENE_SIZES=np.r_[run_d.GENE_SIZES,3]
def load_all():
    A=run_d.load_all()
    c=pd.Series(A['C'][:,0]); lr=np.log(c).diff()
    v=lr.rolling(672,min_periods=600).std(); med=v.rolling(35040,min_periods=17520).median()
    hi=(v>med).values; lo=(v<=med).values & med.notna().values
    A['ELIG']=[A['elig'],A['elig']&hi[:,None],A['elig']&lo[:,None]]
    return A
def run(A,g,starts,target,seeds=None):
    g=np.asarray(g,np.int64)
    if seeds is None: seeds=np.arange(len(starts))+12345
    f=FAMS[g[0]]; S=A['SIG'][f] if f!='random' else A['SIG']['brk4h']
    Cf=A['CONF'][CONFMAP[g[12]-1]] if g[12]>0 else A['CONF']['brk4h']
    E=A['ELIG'][g[17]] if len(g)>17 else A['elig']
    return batch(np.asarray(starts,np.int64),g[:17].copy(),float(target),A['O'],A['H'],A['L'],A['C'],A['V1h'],A['F'],S,Cf,E,A['sigd'],A['trend'],A['slip'],np.asarray(seeds,np.int64))
