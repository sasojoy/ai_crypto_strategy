# 備案 C（散戶多空比反向 E2）在 48 個沒看過的幣上的一次性檢定（2026-12-23，資料下載完成前寫下）。規則照 prereg_positioning.py：
# 全體帳戶多空比 count_long_short_ratio，當天最後一筆；取對數後對自己過去 90 天（>=60）算 z（含當天，因果）；日收盤 |z|>1 → 反向（z>1 做空、z<-1 做多），抱 5 天，持倉中不重進；
# 報酬 = 方向×對數報酬 − 付出的資金費 − 0.14%。期間 2021-12～2026-11。
# H_E2   多空都做：每筆淨報酬 >0、以進場日重抽單尾 p<0.05，且 2022-23、2024-25、2026 三段都 >0。
# H_E2S  只做空側（z>1）：同標準。這是研究紀錄裡「看完 2026 結果才想到」的版本；這 48 幣沒參與那次觀察，所以這裡是乾淨的檢定。
# 兩項 Holm。另報多側、逐年。不調參數，只跑一次。
import os,numpy as np,pandas as pd,warnings; warnings.simplefilter('ignore')
HD=os.path.dirname(os.path.abspath(__file__)); g=np.random.default_rng(20261223)
z=np.load(os.path.join(HD,'other48.npz')); sy=[str(s) for s in z['syms']]; C=z['C'].astype(float); T=C.shape[0]//96*96; nd=T//96; day=pd.date_range('2020-01-01',periods=nd,freq='D')
dd_=C[:T].reshape(nd,96,-1); px=pd.DataFrame(dd_[:,95,:],index=day,columns=sy); fd=pd.DataFrame(z['F'][:T].astype(float).reshape(nd,96,-1).sum(1),index=day,columns=sy)
rows=[]
for s in sy[2:]:
    p=os.path.join(HD,'g_metrics',s+'.csv')
    if not os.path.exists(p): continue
    m=pd.read_csv(p,parse_dates=['day']).set_index('day')['count_long_short_ratio'].astype(float); m=np.log(m[m>0]).reindex(day)
    zz=(m-m.rolling(90,min_periods=60).mean())/m.rolling(90,min_periods=60).std(); busy=None
    for d in zz.index[zz.abs()>1]:
        e=d+pd.Timedelta(days=5)
        if (busy is not None and d<busy) or e not in px.index or not np.isfinite(px.at[d,s]) or not np.isfinite(px.at[e,s]): continue
        dr=-int(np.sign(zz[d])); rows.append((d,s,dr,dr*np.log(px.at[e,s]/px.at[d,s])-dr*fd.loc[d+pd.Timedelta(days=1):e,s].sum()-0.0014)); busy=e
x=pd.DataFrame(rows,columns=['d','c','dir','r']); print('幣數',x.c.nunique(),'筆數',len(x),x.d.min().date(),'~',x.d.max().date())
def per(idx): y=pd.DatetimeIndex(idx).year; return np.where(y<=2023,'2022-23',np.where(y<=2025,'2024-25','2026'))
def t(lab,x):
    s=x.groupby('d').r.agg(['sum','size']); n=len(s); i=g.integers(0,n,(10000,n)); p=float((s['sum'].values[i].sum(1)/s['size'].values[i].sum(1)<=0).mean()); seg=x.groupby(per(x.d)).r.mean()
    print(f"{lab:14s} 筆數 {len(x):5d} 天數 {n:4d} 每筆 {x.r.mean()*1e4:+7.1f}bp 勝率 {(x.r>0).mean():.2f} p {p:.4f} | 分段bp {(seg*1e4).round(1).to_dict()} | 逐年bp {(x.groupby(x.d.dt.year).r.mean()*1e4).round(0).to_dict()} → {'通過' if x.r.mean()>0 and p<0.05 and (seg>0).all() else '未通過'}"); return p
pa=t('H_E2 多空都做',x); ps=t('H_E2S 只做空側',x[x.dir<0]); t('（描述）多側',x[x.dir>0])
lo,hi=sorted([pa,ps]); print('Holm: 較小 p',lo,'門檻 0.025；較大 p',hi,'門檻 0.05')
