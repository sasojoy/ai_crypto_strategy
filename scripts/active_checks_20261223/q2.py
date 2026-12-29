# q1 的山寨幣版（2026-12-29，跑之前寫下）：使用者平常也會做 NEAR、ADA 和剛暴漲的妖幣。
# 資料：養蠱 50 幣與 other48 裡 BTC、ETH 以外的 96 個幣，幣安永續 15 分 K，2020～2026-11。每個幣每 4 小時假設市價做多、做空各一次。
# 框架、分類、出場與 q1 相同；滑價改 0.06%（山寨較差）。多一個分類「三天漲跌」：三天漲超過 30% = 暴漲，跌超過 30% = 暴跌。
# 事前假設：A1 全部平均 R < 0；A2 雙逆、接刀仍然最差（和 BTC/ETH 同方向）；A3 暴漲後追多 < 0；A4 暴漲後放空不一定為正（軋空風險），看數據。
# 山寨沒有 2020 以前的資料，只分 3 段（2020-22、2023-24、2025-26）。
import os,sys,json,warnings; warnings.simplefilter('ignore')
HD=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.join(HD,'..','..','paper_trading'))
import numpy as np,pandas as pd,signal_rules as R
from numba import njit
src=open(HD+'/q1.py',encoding='utf-8').read(); exec(src[src.index('@njit'):src.index("FR={")].replace('cache=True','cache=False'))
FR={'F5':(5.,2.,960),'F10':(10.,1e9,960),'F2':(2.,1e9,96)}; SL=.0006; NB=288; XX=(np.arange(NB)-(NB-1)/2)[::-1]; rows=[]
for fn in ('pool50.npz','other48.npz'):
    z=np.load(HD+'/'+fn); sy=[str(s).replace('USDT','') for s in z['syms']]; T=z['C'].shape[0]; ix=pd.date_range('2020-01-01',periods=T,freq='15min',tz='UTC')
    for j in range(2,len(sy)):
        O,H,L,C=[np.ascontiguousarray(z[k][:,j].astype(float)) for k in 'OHLC']; cf=np.cumsum(np.nan_to_num(z['F'][:,j].astype(float)))
        cs=pd.Series(C); lc=np.log(cs); sd=(lc.diff().rolling(672,min_periods=400).std()*96**.5).values
        r30=lc.diff(2880).values; r3=(cs/cs.shift(288)-1).values; s3=np.r_[np.full(NB,np.nan),np.convolve(np.nan_to_num(C),XX,'valid')[:-1]]
        hc=cs.iloc[3::4]; q=hc.diff(); u=q.clip(lower=0).ewm(alpha=1/14,adjust=False).mean(); dn=(-q.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean()
        rsi=((100-100/(1+u/dn))-50).reindex(range(T)).ffill().values
        hi=pd.Series(H).rolling(96).max().values; lo=pd.Series(L).rolling(96).min().values
        ok=cs.notna().rolling(2881).sum().values==2881
        idx=np.arange(2880+3+4*(j%4),T-961,16); idx=idx[ok[idx]&np.isfinite(sd[idx])&np.isfinite(rsi[idx])&(hi[idx]>lo[idx])]
        if not len(idx): continue
        ds=R.BIG['PC']['slm']*sd[idx]*C[idx]; pos=(C[idx]-lo[idx])/(hi[idx]-lo[idx])
        for d in (1,-1):
            x3=d*s3[idx]>0; x30=d*r30[idx]>0; rz=d*rsi[idx]; p=pos if d>0 else 1-pos
            df=pd.DataFrame(dict(t=ix[idx],coin=sy[j],d=d,al=np.where(x3&x30,'雙順',np.where(x3|x30,'混合','雙逆')),
                rsi=np.where(rz>20,'追',np.where(rz<-20,'接刀','中性')),loc=np.where(p>.8,'貼近突破',np.where(p<.2,'區間另一頭','區間中段')),
                pump=np.where(r3[idx]>.3,'暴漲',np.where(r3[idx]<-.3,'暴跌','一般'))))
            for k,(tp,tr,hd) in FR.items(): df[k]=sim(O,H,L,C,cf,idx,d,ds,tp,tr,hd,SL,R.TAKER,R.MAKER)
            rows.append(df)
    print(fn,'done',flush=True)
X=pd.concat(rows,ignore_index=True).dropna(subset=['F5']); X['day']=X.t.dt.floor('D'); y=X.t.dt.year
X['per']=np.where(y<2023,'2020-22',np.where(y<2025,'2023-24','2025-26')); PER=['2020-22','2023-24','2025-26']; X.to_pickle(HD+'/q2_res.pkl')
def st(g,k='F5'):
    dd=g.groupby('day')[k].agg(['sum','size']); m=g[k].mean(); se=(dd['sum']-m*dd['size']).std()*len(dd)**.5/len(g)
    return len(g),m,m/se if se>0 else 0,(g[k]>0).mean()
def cell(g):
    n,m,t,wr=st(g); pp=[g[g.per==p].F5.mean() for p in PER]
    return dict(n=n,days=int(g.day.nunique()),F5=round(m,3),t=round(t,1),win=round(wr,3),F10=round(g.F10.mean(),3),F2=round(g.F2.mean(),3),win2=round((g.F2>0).mean(),3),
        per=[None if not np.isfinite(v) else round(float(v),2) for v in pp],pos=int(sum(v>0 for v in pp)),np=3,long=round(g[g.d==1].F5.mean(),3),short=round(g[g.d==-1].F5.mean(),3),r25=round(g[g.per=='2025-26'].F5.mean(),3))
def line(lab,g):
    c=cell(g); print(f"{lab:26s} n {c['n']:8d} 天 {c['days']:5d} F5 {c['F5']:+.3f}R (t {c['t']:+5.1f}) 勝率 {c['win']:.0%} | F10 {c['F10']:+.3f} F2 {c['F2']:+.3f} | 各期 {c['per']} 正 {c['pos']}/3"); return c
print('樣本',len(X),'幣數',X.coin.nunique()); tab={'全部':line('A1 全部',X)}
for d,nm in ((1,'做多'),(-1,'做空')): line('  '+nm,X[X.d==d])
print('-- 趨勢'); [line(a,X[X.al==a]) for a in ('雙順','混合','雙逆')]
print('-- RSI'); [line(a,X[X.rsi==a]) for a in ('追','中性','接刀')]
print('-- 位置'); [line(a,X[X['loc']==a]) for a in ('貼近突破','區間中段','區間另一頭')]
print('-- 三天漲跌 × 方向')
for pu in ('暴漲','暴跌','一般'):
    for d,nm in ((1,'多'),(-1,'空')):
        g=X[(X.pump==pu)&(X.d==d)]
        if len(g)>=200: tab[f'pump/{pu}/{nm}']=line(f'{pu} 後做{nm}',g)
print('-- 27 格')
for a in ('雙順','混合','雙逆'):
    for r in ('追','中性','接刀'):
        for l in ('貼近突破','區間中段','區間另一頭'):
            g=X[(X.al==a)&(X.rsi==r)&(X['loc']==l)]
            if len(g)>=200: tab[f'{a}/{r}/{l}']=line(f'{a}/{r}/{l}',g)
for c in ('NEAR','ADA'):
    if (X.coin==c).any(): line('  單看 '+c,X[X.coin==c])
json.dump(tab,open(HD+'/../../paper_trading/advisor_stats_alt.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
