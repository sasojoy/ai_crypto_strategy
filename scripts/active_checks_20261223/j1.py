# 備案 C（E2S）前向判定線：指標 = 每筆「超額」的平均（該筆做空 5 天淨報酬 − 同期整個幣池任意做空的平均），這樣山寨整體漲跌不算在內。
# 用 48 幣 2024-01～2026-11 的歷史，以週為區塊重抽 2 萬次。停損線 = 維持那段水準時的 5% 分位；確認線 = 沒有擇時本事（超額平均歸零）時的 95% 分位。
import os,numpy as np,pandas as pd,warnings; warnings.simplefilter('ignore')
HD=os.path.dirname(os.path.abspath(__file__)); src=open(HD+'/g3.py',encoding='utf-8').read().split("x=run(); yr=")[0]; exec(src)
x=run(); bm=np.nanmean(np.column_stack([R[s] for s in sy[2:]]),1); x['ex']=x.r-bm[x.t]; x['d']=day[x.t]
print('全期 每筆超額bp',round(x.ex.mean()*1e4,1),'逐年',(x.groupby(x.d.dt.year).ex.mean()*1e4).round(0).to_dict(),'每筆淨bp 逐年',(x.groupby(x.d.dt.year).r.mean()*1e4).round(0).to_dict())
q=x[x.d>=pd.Timestamp('2024-01-01')]; w=q.groupby(q.d.dt.to_period('W')).ex.agg(['sum','size']).reindex(pd.period_range('2024-01-01','2026-11-30',freq='W')).fillna(0)
mu=w['sum'].sum()/w['size'].sum(); print('2024+ 每筆超額bp',round(mu*1e4,1),'每週筆數',round(w['size'].mean(),1),'筆數',len(q))
S_,N_=w['sum'].values,w['size'].values; nb=len(S_)
for dys in(30,91,182,365):
    k=int(round(dys/7)); i=g.integers(0,nb,(20000,k)); n=N_[i].sum(1); m=S_[i].sum(1)/np.maximum(n,1); m0=m-mu
    print(f'{dys:3d}天 筆數約 {n.mean():.0f} 停損線 {np.quantile(m,.05)*1e4:+6.1f}bp 確認線 {np.quantile(m0,.95)*1e4:+6.1f}bp 有效時超過確認線機率 {(m>np.quantile(m0,.95)).mean():.2f} 有效時仍為負機率 {(m<0).mean():.2f}')
