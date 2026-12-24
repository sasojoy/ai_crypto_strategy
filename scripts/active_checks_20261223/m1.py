# 把先前在 BTC/ETH 2020～2026 上挑出來的優化，原封不動拿到別的資料上重測（跑之前寫下，方向照當初樣本內的結果）：
#  O1 10R：PC 停利改 10R、停損不移動 → 總 R 高於現行
#  O2 順勢：跳過逆 30 天漲跌的訊號 → 每筆 R 較高
#  O3 雙順：30 天與 3 天回歸線都順才做 → 每筆 R 較高、回撤較小；雙逆單每筆 < 0
#  O4 RSI 退場：1H RSI 走到反方向（多單 <40、空單 >60）就收盤出場（「順勢機率太低就放棄」）→ 總 R 高於現行
#  O5 12 小時內沒到過 +1R 就出場 → 總 R 高於現行
#  O6 波動在自己一年內前 10% 高時不做 → 總 R 高於現行
#  O7 最長只抱 48 小時 → 和現行差不多
# 互相印證（同一機制的話應該成立）：10R 的好處集中在雙順單；RSI 退場的好處集中在非雙順單。
# 資料：bfx 2013-04～2017-08（沒用過）、幣安現貨 2017-08～2019-12（只測過雙順）、另外 48 幣與養蠱 48 幣 2020～2026（現行規則在這些幣上沒有優勢，
# 看的是「優化是不是突破單的通性」）、BTC/ETH 2020-24 與 2025-26（挑參數用的，只當對照）。成本同現行（山寨滑價實際更高，偏樂觀）。
import os,sys,pickle,warnings; warnings.simplefilter('ignore')
HD=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.join(HD,'..','..','paper_trading'))
import numpy as np,pandas as pd, signal_backtest as B, signal_rules as R
SL=.0003; NB=288; XX=(np.arange(NB)-(NB-1)/2)[::-1]
def ctx(D,ix,names,lo=None,hi=None):
    S=R.big_signals(D); A={k:D[k][:,:2].astype(float) for k in 'OHLC'}; C=pd.DataFrame(A['C']); lc=np.log(C)
    hc=C.iloc[3::4]; q=hc.diff(); u=q.clip(lower=0).ewm(alpha=1/14,adjust=False).mean(); dn=(-q.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean()
    sg=pd.DataFrame(S['sigd'][:,:2].astype(float)).where(C.notna())
    return dict(S=S,A=A,F=np.nan_to_num(D['F'][:,:2].astype(float)),ix=ix,T=len(ix),names=names,lo=lo,hi=hi,
        r30=lc.diff(2880).values, rsi=((100-100/(1+u/dn))-50).reindex(range(len(ix))).ffill().values,
        s3=np.column_stack([np.r_[np.full(NB,np.nan),np.convolve(np.nan_to_num(A['C'][:,j]),XX,'valid')[:-1]] for j in(0,1)]),
        vp=sg.rolling(96*365,min_periods=96*120).rank(pct=True).values)
def flow(w,skip=None,ex=None,mod=None,hold=None):
    rows=[]; S=w['S']; T=w['T']
    for j in(0,1):
        O,H,L,C=[w['A'][k][:,j] for k in 'OHLC']; F=np.cumsum(w['F'][:,j]); sd=S['sigd'][:,j].astype(float); el=S['elig'][:,j]; cf=S['conf_rsivol'][:,j]
        sg={r:np.where(el,np.sign(S[R.BIG[r]['fam']][:,j]),0) for r in R.ORDER}
        full={r:np.where(sg[r]==cf,sg[r],0) for r in R.ORDER}; nz=np.nonzero((full['PC']!=0)|(full['PA']!=0))[0]; p=None; t=0
        while t<T:
            if p is None:
                i=np.searchsorted(nz,t)
                if i==len(nz): break
                t=int(nz[i]); r='PC' if full['PC'][t] else 'PA'; d=int(full[r][t])
                if skip and skip(w,j,t,d): t+=1; continue
                b=dict(R.BIG[r],**(mod or {}).get(r,{})); ds=b['slm']*sd[t]*C[t]; p=dict(r=r,d=d,t=t,e=C[t],ds=ds,sl=C[t]-d*ds,tp=C[t]+d*b['tp']*ds,f=None,b=b,fav=0); t+=1; continue
            if not np.isfinite(H[t]): t+=1; continue
            d,e,ds,b=p['d'],p['e'],p['ds'],p['b']; just=False
            if p['f'] is None:
                if (L[t]<e if d>0 else H[t]>e): p['f']=t; p['best']=e; just=True
                else:
                    if t>=p['t']+4: p=None
                    t+=1; continue
            px=None; fee=R.TAKER
            if (L[t]<=p['sl'] if d>0 else H[t]>=p['sl']): px=(p['sl'] if just else (min(p['sl'],O[t]) if d>0 else max(p['sl'],O[t])))*(1-d*SL)
            elif not just and (H[t]>=p['tp'] if d>0 else L[t]<=p['tp']): px=p['tp']; fee=R.MAKER
            else:
                p['best']=max(p['best'],C[t]) if d>0 else min(p['best'],C[t]); p['fav']=max(p['fav'],d*((H[t] if d>0 else L[t])-e)/ds)
                tr=p['best']-d*b['trail']*ds; p['sl']=max(p['sl'],tr) if d>0 else min(p['sl'],tr); k=t-p['f']+1
                if k>=(min(b['hold'],hold) if hold else b['hold']): px=C[t]*(1-d*SL)
                elif ex and ex(w,j,t,d,k,p): px=C[t]*(1-d*SL)
            if px is not None:
                ts=w['ix'][p['t']]
                if (w['lo'] is None or ts>w['lo']) and (w['hi'] is None or ts<w['hi']):
                    t0=p['t']; x3=a3(w,j,t0,d); x30=a30(w,j,t0,d)
                    rows.append((ts,w['names'][j],p['r'],d,(d*(px-e)-(R.MAKER*e+fee*px))/ds-d*(F[t]-F[p['f']-1])*e/ds,'雙順' if not(x3 or x30) else '雙逆' if (x3 and x30) else '混合'))
                p=None
            t+=1
    return rows
a3=lambda w,j,t,d:not d*w['s3'][t,j]>0; a30=lambda w,j,t,d:not d*w['r30'][t,j]>0
both=lambda w,j,t,d:a3(w,j,t,d) or a30(w,j,t,d); nonboth=lambda w,j,t,d:not both(w,j,t,d)
TEN={'PC':dict(tp=10.0,trail=1e9)}; rsix=lambda w,j,t,d,k,p:w['rsi'][t,j]*d<-10; n1r=lambda w,j,t,d,k,p:k==48 and p['fav']<1
V={'現行':{}, 'O1 10R':dict(mod=TEN), 'O2 順勢':dict(skip=a30), 'O3 雙順':dict(skip=both), 'O4 RSI退場':dict(ex=rsix), 'O5 12h未到1R出場':dict(ex=n1r),
   'O6 高波動不做':dict(skip=lambda w,j,t,d:w['vp'][t,j]>.9), 'O7 最長48h':dict(hold=192),
   '雙順+10R':dict(skip=both,mod=TEN), '非雙順':dict(skip=nonboth), '非雙順+10R':dict(skip=nonboth,mod=TEN), '雙順+RSI退場':dict(skip=both,ex=rsix), '非雙順+RSI退場':dict(skip=nonboth,ex=rsix)}
# ---------- 資料 ----------
SETS={}
def pairset(f,lab):
    z=np.load(HD+'/'+f); ix=pd.date_range('2020-01-01',periods=z['C'].shape[0],freq='15min',tz='UTC'); sy=[s.replace('USDT','') for s in z['syms']]; ws=[]
    for a in range(2,50,2): ws.append(ctx({k:z[k][:,a:a+2] for k in 'OHLCVF'},ix,sy[a:a+2]))
    SETS[lab]=ws
def frame(sp,keys,ix0,qv='qv'):
    cols={}
    for K,k in zip('OHLCV',('o','h','l','c',qv)):
        m=[]
        for s in keys:
            x=sp[s]; c=x['c'].reindex(ix0); live=(ix0>=x.index[0]); cf=c.ffill()
            v=x[k].reindex(ix0); v=v.fillna(0) if K=='V' else v.fillna(cf)        # 沒成交的 K：價格沿用前收、量 0
            m.append(np.where(live,v,np.nan))
        cols[K]=np.column_stack(m).astype(np.float32)
    f=np.zeros(cols['C'].shape,np.float32); f[(np.arange(len(ix0))%32)==0]=1e-4; cols['F']=f; return cols
bf=pickle.load(open(HD+'/bfx1317.pkl','rb')); i0=pd.date_range('2013-04-01','2017-08-17 03:45',freq='15min',tz='UTC'); SETS['bfx 2013-04~2017-08（沒用過）']=[ctx(frame(bf,('BTCUSD','ETHUSD'),i0),i0,('BTC','ETH'))]
sp=pickle.load(open(HD+'/spot1719.pkl','rb')); i1=pd.date_range('2017-08-17 04:00','2020-01-01 23:45',freq='15min',tz='UTC'); SETS['現貨 2017-08~2019-12（只測過雙順）']=[ctx(frame(sp,('BTCUSDT','ETHUSDT'),i1),i1,('BTC','ETH'))]
D,ix=B.cache(); D2,ix2=B.store(); SETS['BTC/ETH 2020~2026（挑參數用）']=[ctx(D,ix,('BTC','ETH')),ctx(D2,ix2,('BTC','ETH'),lo=ix[-1])]
pairset('other48.npz','另外48幣 2020~2026（沒用過）'); pairset('pool50.npz','養蠱48幣 2020~2026')
res={}
for lab,ws in SETS.items():
    for v,kw in V.items():
        res[lab,v]=pd.DataFrame([r for w in ws for r in flow(w,**kw)],columns='t coin r d R cl'.split())
    print(lab,len(res[lab,'現行']),flush=True)
pickle.dump(res,open(HD+'/m1_res.pkl','wb'))
