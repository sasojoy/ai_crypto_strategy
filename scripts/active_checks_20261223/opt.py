import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','paper_trading'))
import numpy as np,pandas as pd
import signal_backtest as B, signal_rules as R
SL=.0003
def ctx(D,ix):
    S=R.big_signals(D); T=len(ix); A={k:D[k][:,:2].astype(float) for k in 'OHLCV'}; F=D['F'][:,:2].astype(float)
    C,H,L,V,O=[pd.DataFrame(A[k]) for k in 'CHLVO']; sg=pd.DataFrame(S['sigd'].astype(float)).iloc[:,:2]
    X={}
    lc=np.log(C); r=lc.diff()
    X['ret4h']=lc.diff(16)/sg; X['ret24h']=lc.diff(96)/sg; X['ret7d']=lc.diff(672)/sg; X['ret30d']=lc.diff(2880)/sg
    X['ema_1d20']=np.log(C/C.ewm(span=96*20).mean())/sg; X['ema1h20']=np.log(C/C.ewm(span=80).mean())/sg
    X['u_range24']=np.log(H.shift(1).rolling(96).max()/L.shift(1).rolling(96).min())/sg
    X['u_range4']=np.log(H.shift(1).rolling(16).max()/L.shift(1).rolling(16).min())/sg
    X['u_vol7_30']=r.rolling(672).std()/r.rolling(2880).std(); X['u_vol1_7']=r.rolling(96).std()/r.rolling(672).std(); X['u_vol7']=sg
    X['u_volume4h']=V.rolling(16).sum()/V.rolling(672).sum()*42; X['u_volume24']=V.rolling(96).sum()/V.rolling(2880).sum()*30
    X['u_barvol']=V/V.shift(1).rolling(96).mean()
    X['bar']=(C-O)/C/sg; X['clv']=((C-L)-(H-C))/(H-L).replace(0,np.nan)
    f=pd.DataFrame(F); X['fund7d']=f.rolling(672).sum()*1e4; X['fund30']=f.rolling(2880).sum()*1e4
    hc=C.iloc[3::4]; q=hc.diff(); u=q.clip(lower=0).ewm(alpha=1/14,adjust=False).mean(); dn=(-q.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean()
    X['rsi1h']=((100-100/(1+u/dn))-50).reindex(range(T)).ffill()
    hw=H.shift(1).rolling(672).max(); lw=L.shift(1).rolling(672).min(); X['pos7d']=(C-lw)/(hw-lw)*2-1
    X['other24h']=X['ret24h'].iloc[:,::-1].set_axis([0,1],axis=1); X['other4h']=X['ret4h'].iloc[:,::-1].set_axis([0,1],axis=1)
    X={k:v.values for k,v in X.items()}
    return dict(S=S,A=A,F=F,X=X,ix=ix,D=D,T=T)
D,ix=B.cache(); D2,ix2=B.store(); W=[ctx(D,ix),ctx(D2,ix2)]
def trades(**kw):
    out=[]
    for n,w in enumerate(W):
        for p in R.run_big(w['D'],S=w['S'],**kw):
            if p['status']=='CLOSED' and (n==0 or w['ix'][p['t']]>ix[-1]): out.append((p,w))
    return out
def tstat(x,day):
    s=pd.Series(np.asarray(x)).groupby(np.asarray(day)).sum(); return s.sum()/np.sqrt((s**2).sum())
def diffT(x,day,m):   # day-clustered t of mean difference in vs out
    x=np.asarray(x,float); m=np.asarray(m,bool); 
    if m.sum()<15 or (~m).sum()<15: return np.nan
    z=np.where(m,(x-x[m].mean())/m.sum(),-(x-x[~m].mean())/(~m).sum())
    s=pd.Series(z).groupby(np.asarray(day)).sum(); return (x[m].mean()-x[~m].mean())/np.sqrt((s**2).sum())
