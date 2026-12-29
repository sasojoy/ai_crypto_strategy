import numpy as np, pandas as pd, sys, time
sys.path.insert(0,'/home/user/ai_crypto_strategy/paper_trading')
import survival_signals as ss
D=np.load('/home/user/sc/data15.npz'); T0=int(D['T0']); step=900000
w0=(pd.Timestamp('2025-01-01',tz='UTC').value//10**6-T0)//step
sl={k:D[k][w0:] for k in 'OHLCVF'}
t=time.time(); S=ss.compute(sl); print('compute s',time.time()-t)
R=np.load('/home/user/sc/c/sigc.npz')
chk=(pd.Timestamp('2026-04-01',tz='UTC').value//10**6-T0)//step - w0
bad=0
for k in S:
    a=S[k][chk:]; b=R[k][w0+chk:]
    if a.dtype==bool or a.dtype==np.int8: d=(a!=b).sum()
    else: d=(~np.isclose(a,b,rtol=1e-5,atol=1e-7)).sum()
    if d: print(k,d,a.size); bad+=1
print('mismatching arrays',bad,'of',len(S))
a=S['trend'][chk:]; b=R['trend'][w0+chk:]
print('per coin', (a!=b).sum(0))
print('per month', [(a[i:i+2880]!=b[i:i+2880]).sum() for i in range(0,len(a),2880)])
j=int(np.argmax((a!=b).sum(0))); i=np.where(a[:,j]!=b[:,j])[0][:5]; print(j,i,a[i,j],b[i,j])
e=R['elig'][w0+chk:]
print('trend mismatches where eligible', ((a!=b)&e).sum(), 'of', e.sum())
a=S['conf_btclead'][chk:]; b=R['conf_btclead'][w0+chk:]
print('conf_btclead mismatches where eligible', ((a!=b)&e).sum(), 'per coin', (a!=b).sum(0).nonzero())
for k in S:
    a=S[k][chk:]; b=R[k][w0+chk:]
    m=(a!=b) if a.dtype in (bool,np.int8) else ~np.isclose(a,b,rtol=1e-5,atol=1e-7)
    if (m&e).sum(): print('ELIG MISMATCH',k,(m&e).sum())
