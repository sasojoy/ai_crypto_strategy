# 妖幣（剛暴漲／暴跌的山寨）再細看（2026-12-29，描述用，不是檢定；跑之前寫下分級，不調）：
# 96 個山寨 2020～2026，每小時取樣，只留「24 小時漲跌」或「三天漲跌」達到下列門檻的時點，各假設做多、做空一次，框架同 q2（滑價 0.06%）。
# 分級：24 小時 +20～50%、+50% 以上、−20% 以下；三天 +50～100%、+100% 以上。沒有事前預期方向，只看數字與各期是否一致。
# 限制：這 96 個幣都是上市已久、活到 2026 的幣；剛上市就暴漲的新幣不在裡面，那種幣只會更極端。
import os,sys,warnings; warnings.simplefilter('ignore')
HD=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.join(HD,'..','..','paper_trading'))
import numpy as np,pandas as pd,signal_rules as R
from numba import njit
src=open(HD+'/q1.py',encoding='utf-8').read(); exec(src[src.index('@njit'):src.index("FR={")].replace('cache=True','cache=False'))
FR={'F5':(5.,2.,960),'F10':(10.,1e9,960),'F2':(2.,1e9,96)}; SL=.0006; rows=[]
for fn in ('pool50.npz','other48.npz'):
    z=np.load(HD+'/'+fn); sy=[str(s).replace('USDT','') for s in z['syms']]; T=z['C'].shape[0]; ix=pd.date_range('2020-01-01',periods=T,freq='15min',tz='UTC')
    for j in range(2,len(sy)):
        O,H,L,C=[np.ascontiguousarray(z[k][:,j].astype(float)) for k in 'OHLC']; cf=np.cumsum(np.nan_to_num(z['F'][:,j].astype(float)))
        cs=pd.Series(C); sd=(np.log(cs).diff().rolling(672,min_periods=400).std()*96**.5).values; r1=(cs/cs.shift(96)-1).values; r3=(cs/cs.shift(288)-1).values
        idx=np.arange(2883,T-961,4); idx=idx[np.isfinite(sd[idx])&np.isfinite(r3[idx])&((np.abs(r1[idx])>.2)|(r3[idx]>.5))]
        if not len(idx): continue
        ds=R.BIG['PC']['slm']*sd[idx]*C[idx]
        for d in (1,-1):
            df=pd.DataFrame(dict(t=ix[idx],coin=sy[j],d=d,r1=r1[idx],r3=r3[idx],dist=ds/C[idx]))
            for k,(tp,tr,hd) in FR.items(): df[k]=sim(O,H,L,C,cf,idx,d,ds,tp,tr,hd,SL,R.TAKER,R.MAKER)
            rows.append(df)
X=pd.concat(rows,ignore_index=True).dropna(subset=['F5']); X['day']=X.t.dt.floor('D'); y=X.t.dt.year; X['per']=np.where(y<2023,'2020-22',np.where(y<2025,'2023-24','2025-26'))
def line(lab,g):
    if len(g)<100: print(f"{lab:22s} 樣本太少 {len(g)}"); return
    dd=g.groupby('day').F5.agg(['sum','size']); m=g.F5.mean(); se=(dd['sum']-m*dd['size']).std()*len(dd)**.5/len(g)
    print(f"{lab:22s} n {len(g):6d} 天 {len(dd):4d} 幣 {g.coin.nunique():2d} F5 {m:+.2f}R (t {m/se:+.1f}) 勝率 {(g.F5>0).mean():.0%} | F10 {g.F10.mean():+.2f} F2 {g.F2.mean():+.2f}（勝率 {(g.F2>0).mean():.0%}）| 各期 "+' '.join(f"{g[g.per==p].F5.mean():+.2f}" for p in ('2020-22','2023-24','2025-26'))+f" | 1R 距離中位 {g.dist.median()*100:.1f}%")
for lab,m in (('24h +20~50%',(X.r1>.2)&(X.r1<=.5)),('24h +50% 以上',X.r1>.5),('24h -20% 以下',X.r1<-.2),('3天 +50~100%',(X.r3>.5)&(X.r3<=1)),('3天 +100% 以上',X.r3>1)):
    for d,nm in ((1,'追多'),(-1,'放空')): line(f'{lab} {nm}',X[m&(X.d==d)])
