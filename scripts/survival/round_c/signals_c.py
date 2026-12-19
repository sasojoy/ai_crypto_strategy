"""Round C additions (causal): squeeze breakout, BTC-lead, and 'recent sign' arrays for 2-signal confirmation."""
import numpy as np, pandas as pd
FAMS=['brk4h','brk1d','brk1w','rsivol','fade24','crashbuy','funding','xmom','emax','random','squeeze','btclead']
def compute():
    D=np.load('/home/user/sc/data15.npz'); S=dict(np.load('/home/user/sc/sig.npz'))
    C=D['C'].astype(np.float64); H=D['H'].astype(np.float64); L=D['L'].astype(np.float64); T,N=C.shape
    Cd=pd.DataFrame(C)
    sd=Cd.rolling(96,min_periods=96).std()/Cd.rolling(96,min_periods=96).mean()
    q10=sd.rolling(2880,min_periods=1440).quantile(0.10)
    tight=(sd.shift(1)<=q10.shift(1)).values
    b=S['brk1d']; s=np.where(tight,b,0).astype(np.float32); S['squeeze']=s
    btc=np.sign(S['brk4h'][:,0])
    s=np.zeros((T,N),np.float32); m=btc!=0
    s[m,:]=(btc[m,None]*S['sigd'][m,:]).astype(np.float32); s[:,0]=0; S['btclead']=s
    for f in FAMS:
        if f=='random': continue
        x=pd.DataFrame(np.sign(S[f])).replace(0,np.nan).ffill(limit=16).fillna(0).values.astype(np.int8)
        S['conf_'+f]=x
    np.savez('/home/user/sc/c/sigc.npz',**S)
    for f in ('squeeze','btclead'): print(f,(S[f]!=0).sum(0).mean())
if __name__=='__main__': compute()
