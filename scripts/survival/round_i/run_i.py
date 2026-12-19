"""Round I = round D + 'ensemble vote' confirmation: three extra options for gene 12 (conf). vote2/vote3/vote4 = enter only
if the net count of signal families whose recent sign (conf_* arrays, last 16 bars) agrees with the trade direction is >= 2/3/4.
Engine unchanged (the vote array is passed through the existing confirmation input)."""
import numpy as np, sys
sys.path.insert(0,'/home/user/sc/d')
import run_d
from run_d import *
GENE_SIZES=run_d.GENE_SIZES.copy(); GENE_SIZES[12]=15
VOTES=['vote2','vote3','vote4']
def load_all():
    A=run_d.load_all()
    net=np.zeros(A['CONF']['brk4h'].shape,np.int16)
    for f in run_d.CONFMAP: net+=A['CONF'][f]
    for v,nm in zip((2,3,4),VOTES): A['CONF'][nm]=np.where(np.abs(net)>=v,np.sign(net),0).astype(np.int8)
    return A
CONFMAP=run_d.CONFMAP+VOTES
def run(A,g,starts,target,seeds=None):
    g=np.asarray(g,np.int64)
    if seeds is None: seeds=np.arange(len(starts))+12345
    f=FAMS[g[0]]; S=A['SIG'][f] if f!='random' else A['SIG']['brk4h']
    Cf=A['CONF'][CONFMAP[g[12]-1]] if g[12]>0 else A['CONF']['brk4h']
    return batch(np.asarray(starts,np.int64),g,float(target),A['O'],A['H'],A['L'],A['C'],A['V1h'],A['F'],S,Cf,A['elig'],A['sigd'],A['trend'],A['slip'],np.asarray(seeds,np.int64))
