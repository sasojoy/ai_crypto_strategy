"""Screen order-flow (taker-buy imbalance) features for predictive power. Train window 2018-01-01..2024-01-01 only.
Features causal at bar t close; target = return from open of t+1 to close of t+h, divided by daily vol (sigd)."""
import numpy as np, pandas as pd, sys
D=np.load('/home/user/sc/data15.npz'); S=np.load('/home/user/sc/sig.npz')
C=D['C'].astype(float); O=D['O'].astype(float); V=D['V'].astype(float); TB=np.load('tbq.npy').astype(float)
T0=int(D['T0']); step=900000; bar=lambda s:(pd.Timestamp(s,tz='UTC').value//10**6-T0)//step
elig=S['elig']; sigd=S['sigd'].astype(float)
Vd=pd.DataFrame(V); TBd=pd.DataFrame(TB); Cd=pd.DataFrame(C)
feats={}
for n,nm in ((4,'1h'),(16,'4h'),(96,'1d'),(672,'1w')):
    imb=((2*TBd-Vd).rolling(n,min_periods=n).sum()/Vd.rolling(n,min_periods=n).sum())
    mu=imb.rolling(2880,min_periods=1440).mean().shift(1); sd=imb.rolling(2880,min_periods=1440).std().shift(1)
    feats['imb_'+nm]=((imb-mu)/sd).values
    ret=np.log(Cd).diff(n)
    feats['div_'+nm]=feats['imb_'+nm]-(ret/ (pd.DataFrame(sigd)*np.sqrt(n/96))).values   # buyers aggressive but price did not follow
np.save('feat_names.npy',np.array(list(feats)))
def fwd(h):
    return (np.roll(C,-h,0)/np.roll(O,-1,0)-1)/ (sigd*np.sqrt(h/96))
lo,hi=bar('2018-07-01'),bar('2024-01-01')
rows=[]
for h,hn in ((16,'4h'),(96,'1d')):
    y=fwd(h)
    idx=np.arange(lo,hi,16)
    for f,X in feats.items():
        ics=[];tsx=[];tsy=[]
        for t in idx:
            m=elig[t]&np.isfinite(X[t])&np.isfinite(y[t])
            if m.sum()<10: continue
            a=X[t,m]; b=y[t,m]
            ra=a.argsort().argsort(); rb=b.argsort().argsort()
            ics.append(np.corrcoef(ra,rb)[0,1]); tsx.append(a); tsy.append(b)
        ics=np.array(ics); xx=np.concatenate(tsx); yy=np.concatenate(tsy); yy=np.clip(yy,-5,5)
        # yearly IC
        yrs=np.array([pd.Timestamp(T0+t*step,unit='ms').year for t in idx[:len(ics)]])
        by={int(Y):round(float(ics[yrs==Y].mean()),4) for Y in np.unique(yrs)}
        # pooled long-short: mean y when X>1 minus when X<-1
        ls=yy[xx>1].mean()-yy[xx<-1].mean()
        rows.append((hn,f,round(ics.mean(),4),round(ics.mean()/ics.std()*np.sqrt(len(ics)/ (h/16)),2),round(ls,3),by))
for r in sorted(rows,key=lambda r:-abs(r[3])): print(r)
