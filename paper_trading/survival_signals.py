"""Causal signal arrays for the survival forward monitor: scripts/survival/signals.py (round A) plus the round C additions
(squeeze, btclead, conf_* arrays) from scripts/survival/round_c, copied unchanged. Every value at bar t uses only bars <= t.
The 15m grid must start at 00:00 UTC (rsivol uses hour closes at index 3,7,..; xmom uses day closes at 95,191,..)."""
import numpy as np, pandas as pd
FAMS=['brk4h','brk1d','brk1w','rsivol','fade24','crashbuy','funding','xmom','emax','random','squeeze','btclead']
def compute(D):
    O,H,L,C,V,F=[D[k].astype(np.float64) for k in 'OHLCVF']
    T,N=C.shape
    Cd=pd.DataFrame(C); Hd=pd.DataFrame(H); Ld=pd.DataFrame(L); Vd=pd.DataFrame(V)
    lr=np.log(Cd).diff()
    sig_d=(lr.rolling(672,min_periods=400).std()*np.sqrt(96)).values.astype(np.float32)   # daily vol
    out={}
    # eligibility: >=180d history (>=90% bars) and top-30 by trailing 30d quote volume
    hist=Cd.notna().rolling(96*180,min_periods=1).sum().values>=0.9*96*180
    v30=Vd.fillna(0).rolling(96*30,min_periods=1).sum().values
    v30m=np.where(hist,v30,-1)
    rank=(-v30m).argsort(1).argsort(1)
    elig=hist&(rank<30)&np.isfinite(C)&np.isfinite(sig_d)
    out['elig']=elig; out['sigd']=np.nan_to_num(sig_d,nan=1.0)
    out['v1h']=Vd.fillna(0).rolling(4,min_periods=1).sum().values.astype(np.float32)
    def mk(up,dn,st):
        s=np.zeros((T,N),np.float32); s[up]=np.abs(st[up]); s[dn]=-np.abs(st[dn]); return np.nan_to_num(s)
    for n,name in ((16,'brk4h'),(96,'brk1d'),(672,'brk1w')):
        hh=Hd.shift(1).rolling(n,min_periods=n).max().values; ll=Ld.shift(1).rolling(n,min_periods=n).min().values
        with np.errstate(invalid='ignore',divide='ignore'):
            st=(C-np.where(C>hh,hh,ll))/(C*sig_d)
            out[name]=mk(C>hh,C<ll,st)
    # RSI(14) on 1h closes + 1h volume > 2x mean of last 20h  (momentum continuation, project test 22-24)
    hc=Cd.iloc[3::4]; hv=Vd.astype(float).rolling(4).sum().iloc[3::4]
    dlt=hc.diff(); up=dlt.clip(lower=0).ewm(alpha=1/14,adjust=False).mean(); dn=(-dlt.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean()
    rsi=100-100/(1+up/dn); vr=hv/hv.shift(1).rolling(20).mean()
    s=np.zeros((T,N),np.float32); idx=np.arange(3,T,4)
    r=rsi.values; v=vr.values
    with np.errstate(invalid='ignore'):
        lo=(r>70)&(v>2); sh=(r<30)&(v>2)
    blk=np.zeros((len(idx),N),np.float32); blk[lo]=v[lo]; blk[sh]=-v[sh]; s[idx]=np.nan_to_num(blk); out['rsivol']=s
    # fade 24h extreme
    with np.errstate(invalid='ignore',divide='ignore'):
        z=(np.log(C)-np.log(Cd.shift(96).values))/sig_d
    out['fade24']=mk(z<-3,z>3,z)
    # market crash buy: BTC 24h < -8% -> long coin that fell most
    btc=(Cd[0]/Cd[0].shift(96)-1).values
    r24=(Cd/Cd.shift(96)-1).values
    s=np.zeros((T,N),np.float32); m=(btc<-0.08)[:,None]&np.isfinite(r24)
    s[m]=np.abs(np.nan_to_num(r24))[m]+1e-3; out['crashbuy']=s
    # funding crowding (3-day avg per 8h)
    fa=pd.DataFrame(F).rolling(288,min_periods=288).sum().values/9
    out['funding']=mk(fa<-0.0003,fa>0.0005,fa*1e4)
    # cross-sectional 7d momentum at daily close: top/bottom by z
    r7=(np.log(C)-np.log(Cd.shift(672).values))
    with np.errstate(invalid='ignore'):
        z7=r7/(sig_d*np.sqrt(7))
    s=np.zeros((T,N),np.float32); di=np.arange(95,T,96)
    zz=np.nan_to_num(z7[di]); s[di]=np.where(np.abs(zz)>1.5,zz,0); out['xmom']=s
    # EMA trend state (20d vs 50d) for the trend filter
    ef=Cd.ewm(span=96*20,adjust=False,min_periods=96*20).mean().values; es=Cd.ewm(span=96*50,adjust=False,min_periods=96*50).mean().values
    out['trend']=np.nan_to_num(np.sign(ef-es)).astype(np.int8)
    # 4h EMA cross (fast 20x4h, slow 60x4h) -> new trend
    f4=Cd.ewm(span=16*20,adjust=False,min_periods=16*20).mean(); s4=Cd.ewm(span=16*60,adjust=False,min_periods=16*60).mean()
    st=np.sign(f4-s4); cr=(st!=st.shift(1))&st.shift(1).notna()&(st!=0)
    s=np.zeros((T,N),np.float32); cv=cr.values; s[cv]=st.values[cv]; out['emax']=s
    sd=Cd.rolling(96,min_periods=96).std()/Cd.rolling(96,min_periods=96).mean()
    q10=sd.rolling(2880,min_periods=1440).quantile(0.10)
    tight=(sd.shift(1)<=q10.shift(1)).values
    S=out; b=S['brk1d']; s=np.where(tight,b,0).astype(np.float32); S['squeeze']=s
    btc=np.sign(S['brk4h'][:,0])
    s=np.zeros((T,N),np.float32); m=btc!=0
    s[m,:]=(btc[m,None]*S['sigd'][m,:]).astype(np.float32); s[:,0]=0; S['btclead']=s
    for f in FAMS:
        if f=='random': continue
        x=pd.DataFrame(np.sign(S[f])).replace(0,np.nan).ffill(limit=16).fillna(0).values.astype(np.int8)
        S['conf_'+f]=x
    return out
