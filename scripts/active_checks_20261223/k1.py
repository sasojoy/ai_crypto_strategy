# 第三批沒看過的幣（third60：2022-01～2024-06 上市、不在前兩批）上的一次性檢定，2026-12-23，資料下載完成前寫下。週日收盤換倉、每邊 0.5、權重變動每邊 0.07%、實收實付資金費（同 K1 機制）。
# 只放「橫截面、市場中性」的規則：這類規則靠的是挑幣，換一批幣就是獨立樣本。靠挑時間的規則（備案 C）換幣不算獨立（同一批日子），這裡只描述。
# T1 K1 資金費率套息：分數=過去 7 天平均費率，多最低 20%、空最高 20%。third60，2022-07～2026-11。
# T2 反著大戶持倉（研究紀錄 E3「跟大戶」顯著為負，反過來做從沒被登記檢定過）：分數=大戶持倉多空比 sum_toptrader_long_short_ratio 取對數後對自己過去 90 天（>=60）的 z；
#    多 z 最低 20%（大戶最偏空）、空 z 最高 20%（大戶最偏多）。分別在 other48（2022-03～2026-11，這個欄位之前沒讀過）與 third60 檢定。
# T3 反著散戶帳戶比的橫截面版（Q1）在研究裡 2026 已失敗，不重測。
# 通過（每個）：每週淨報酬平均 >0、單尾 bootstrap p<0.05，且 2022-23、2024-25、2026 三段都 >0。主檢定 3 個（T1、T2×2），Holm。
# 描述用：T1 在 158 幣合併；備案 C（E2S）在 third60 的每筆淨報酬與「所有幣一起平移」安慰劑。
import os,numpy as np,pandas as pd,warnings; warnings.simplefilter('ignore')
HD=os.path.dirname(os.path.abspath(__file__)); g=np.random.default_rng(20261224)
T=pd.read_pickle(HD+'/third60.pkl'); k,f,m=T['k'],T['f'],T['m']; m['day']=pd.to_datetime(m.day)
days=pd.date_range('2022-01-01','2026-11-30'); px3=k.pivot_table(index='day',columns='sym',values='c').reindex(days); fd3=f.groupby(['day','sym']).rate.sum().unstack().reindex(days).where(px3.notna())
top3=m.pivot_table(index='day',columns='sym',values='top_pos').reindex(days); cr3=m.pivot_table(index='day',columns='sym',values='crowd').reindex(days)
z=np.load(HD+'/other48.npz'); sy=[str(s) for s in z['syms']][2:]; C=z['C'].astype(float); n=C.shape[0]//96; d0=pd.date_range('2020-01-01',periods=n)
px4=pd.DataFrame(C[:n*96].reshape(n,96,-1)[:,95,2:],index=d0,columns=sy).reindex(days); fd4=pd.DataFrame(z['F'][:n*96].astype(float).reshape(n,96,-1).sum(1)[:,2:],index=d0,columns=sy).reindex(days)
top4=pd.DataFrame({s:pd.read_csv(f'{HD}/g_metrics/{s}.csv',parse_dates=['day']).set_index('day')['sum_toptrader_long_short_ratio'] for s in sy}).reindex(days)
def zs(x): L=np.log(x.where(x>0)); return (L-L.rolling(90,min_periods=60).mean())/L.rolling(90,min_periods=60).std()
def per(i): y=pd.DatetimeIndex(i).year; return np.where(y<=2023,'2022-23',np.where(y<=2025,'2024-25','2026'))
def book(px,fd,score,longlow=True):
    out={}; wold=pd.Series(0.,index=px.columns)
    for s in [d for d in px.index if d.weekday()==6 and d+pd.Timedelta(days=7) in px.index]:
        e=s+pd.Timedelta(days=7); sc=score(s)
        ok=[c for c in sc.dropna().index if np.isfinite(px.at[s,c]) and np.isfinite(px.at[e,c])]; sc=sc[ok].sort_values(); q=int(round(len(sc)*.2))
        if q<3: continue
        w=pd.Series(0.,index=px.columns); w[sc.index[:q]]=.5/q; w[sc.index[-q:]]=-.5/q
        if not longlow: w=-w
        out[s]=(w*(px.loc[e]/px.loc[s]-1).fillna(0)).sum()-(w*fd.loc[s+pd.Timedelta(days=1):e].sum()).sum()-0.0007*(w-wold).abs().sum(); wold=w
    return pd.Series(out)
PV={}
def rep(lab,r,main=True):
    p=float((r.values[g.integers(0,len(r),(10000,len(r)))].mean(1)<=0).mean()); seg=r.groupby(per(r.index)).mean()*5200; eq=(1+r).cumprod()
    if main: PV[lab]=p
    print(f"{lab:26s} 週數 {len(r):3d} 年化 {r.mean()*5200:+6.1f}% Sharpe {r.mean()/r.std()*52**.5:+.2f} 回撤 {(1-eq/eq.cummax()).max()*100:4.1f}% p {p:.4f} | 分段年化% {seg.round(1).to_dict()} | 逐年% {(r.groupby(r.index.year).sum()*100).round(1).to_dict()} → {'通過' if r.mean()>0 and p<0.05 and (seg>0).all() else '未通過'}")
f7=lambda fd:(lambda s:fd.loc[s-pd.Timedelta(days=6):s].mean()[fd.loc[s-pd.Timedelta(days=6):s].notna().sum()>=5])
print('third60 每天有價格的幣數 逐年中位',px3.notna().sum(1).groupby(px3.index.year).median().to_dict())
rep('T1 K1 third60',book(px3,fd3,f7(fd3)))
Z4,Z3=zs(top4),zs(top3); rep('T2 反大戶 other48',book(px4,fd4,lambda s:Z4.loc[s])); rep('T2 反大戶 third60',book(px3,fd3,lambda s:Z3.loc[s]))
ps=sorted(PV.items(),key=lambda kv:kv[1]); print('Holm:',[(a,round(p,4),'過' if p<0.05/(len(ps)-i) else '不過') for i,(a,p) in enumerate(ps)])
print('-- 描述用')
pa=pd.concat([px3,px4],axis=1); fa=pd.concat([fd3,fd4],axis=1); rep('K1 third60+other48',book(pa,fa,f7(fa)),False)
P=pd.read_pickle(HD+'/pool_daily.pkl') if os.path.exists(HD+'/pool_daily.pkl') else None
Zc=zs(cr3); R={}; SIG={}; nd=len(days)
for s in px3.columns:
    lp=np.log(px3[s].values); cf=np.cumsum(np.nan_to_num(fd3[s].values)); r=np.full(nd,np.nan); r[:-5]=-(lp[5:]-lp[:-5])+(cf[5:]-cf[:-5])-0.0014; R[s]=r; SIG[s]=(Zc[s]>1).values
def run(kk=0):
    out=[]
    for s in px3.columns:
        sg=np.roll(SIG[s],kk) if kk else SIG[s]; r=R[s]; t=0
        while t<nd-5:
            if sg[t] and np.isfinite(r[t]): out.append((t,r[t])); t+=5
            else: t+=1
    return pd.DataFrame(out,columns=['t','r'])
x=run(); pl=np.array([run(int(q)).r.mean() for q in g.integers(30,nd-30,1000)]); bm=np.nanmean(np.column_stack(list(R.values())),1)
print(f"備案C third60: 筆數 {len(x)} 每筆 {x.r.mean()*1e4:+.1f}bp 逐年 {(x.groupby(days.year[x.t]).r.mean()*1e4).round(0).to_dict()} | 任意日做空 {np.nanmean(bm)*1e4:+.1f}bp | 共同平移安慰劑 平均 {pl.mean()*1e4:+.1f} SD {pl.std()*1e4:.1f} p {(pl>=x.r.mean()).mean():.3f} | 挑幣(同期超額) {(x.r-bm[x.t]).mean()*1e4:+.1f}bp")
