# 備案候選的一次性檢定（2026-12-23，跑之前寫下；規則照原登記腳本，不調參數）。資料：pool50.npz（養蠱 50 幣）、other48.npz（沒看過的 48 幣），15m→日線／4H，2020-01～2026-11。
# 這些規則都在研究紀錄裡登記過；這裡只做兩種「還沒用掉」的檢定：(a) 放到規則從沒看過的 48 幣（2020～2026 全期）；(b) 2026 年從沒讀過的規則跑 2026。
# K1  橫截面資金費率套息（prereg_xs_funding）：週日收盤換倉，分數=過去 7 天平均費率，多最低 20%、空最高 20%，各 0.5，權重變動每邊 0.07%，實收實付資金費。
#     檢定 (a)：48 幣。通過 = 每週淨報酬平均 >0、單尾 bootstrap p<0.05，且 2020-23、2024-25、2026 三段都 >0。另報 50 幣 2026-10～11（封存區之後的新資料，只描述）。
# U1L 極負費率後做多 2 天（prereg_short_horizon_2）：f3=近 3 日的日均費率平均，對自己過去 90 天（>=60）算 z；日收盤 z<-1 且 f3<0 進多，抱 2 天，成本 0.14%+資金費，持倉中不重進。
#     檢定 (b)：50 幣 2026。通過 = 每筆淨報酬 >0、以進場日重抽 p<0.05。檢定 (a)：48 幣全期，同標準且 2020-23、2024-25、2026 都 >0。
# CE  全市場急跌後多籃子 24 小時（prereg_ta_crashevent，k=3）：4H，BTC 24 小時對數報酬 z 向下穿過 -3 為事件（前一事件 6 根內不算），籃子每幣做多，停損 3 ATR(14)，6 根後收盤出場，成本 0.14%+資金費，1R=3ATR，事件結果=籃子平均 R。
#     檢定 (b)：50 幣 2026；(a)：48 幣全期。通過 = 每事件平均 R>0、事件重抽 p<0.05；事件少於 15 個 = 樣本不足，不下結論。
# R1  山寨失血（prereg_alt_bleed）：週日收盤，空全部山寨（合計 0.5、等權）、多 BTC 0.5×beta（山寨籃對 BTC 的 90 日 beta，夾在 0.5～2），只在 BTC 資金費率 30 日年化 <=10% 的週持有，成本與資金費同 K1。
#     檢定 (b)：50 幣 2026；(a)：48 幣全期。通過標準同 K1。
# 多重比較：共 7 個主檢定，Holm。全部結果都報告，不挑。
import numpy as np,pandas as pd,warnings; warnings.simplefilter('ignore')
g=np.random.default_rng(20261223)
def load(fn):
    z=np.load(fn); sy=[str(s) for s in z['syms']]; C=z['C'].astype(float); T=C.shape[0]//96*96; nd=T//96
    day=pd.date_range('2020-01-01',periods=nd,freq='D')
    dd_=C[:T].reshape(nd,96,-1); fz=pd.DataFrame(np.nanmax(dd_,1)==np.nanmin(dd_,1)).rolling(3,min_periods=1).sum().values>=3   # 連 3 天整天沒動 = 已停止交易，當作沒有資料
    px=pd.DataFrame(np.where(fz,np.nan,dd_[:,95,:]),index=day,columns=sy)               # 日收盤（隔日 00:00 UTC）
    fd=pd.DataFrame(z['F'][:T].astype(float).reshape(nd,96,-1).sum(1),index=day,columns=sy).where(px.notna())
    b4={k:z[k][:T].astype(float).reshape(T//16,16,-1) for k in 'HLC'}
    h4=dict(H=np.nanmax(b4['H'],1),L=np.nanmin(b4['L'],1),C=b4['C'][:,15,:],F=z['F'][:T].astype(float).reshape(T//16,16,-1).sum(1)); return sy,px,fd,h4
P50=load('pool50.npz'); O48=load('other48.npz')
def boot(x,unit=None):
    x=np.asarray(x,float)
    if unit is None: return float((x[g.integers(0,len(x),(10000,len(x)))].mean(1)<=0).mean())
    s=pd.Series(x).groupby(np.asarray(unit)).agg(['sum','size']); n=len(s); i=g.integers(0,n,(10000,n)); return float((s['sum'].values[i].sum(1)/s['size'].values[i].sum(1)<=0).mean())
def per(idx): y=pd.DatetimeIndex(idx).year; return np.where(y<=2023,'2020-23',np.where(y<=2025,'2024-25','2026'))
def wk(lab,r,PV):
    r=r.dropna(); p=boot(r.values); seg=r.groupby(per(r.index)).mean()*52*100; eq=(1+r).cumprod(); dd=(1-eq/eq.cummax()).max()
    ok=r.mean()>0 and p<0.05 and (seg>0).all(); PV[lab]=p
    print(f"{lab:26s} 週數 {len(r):3d} 年化 {r.mean()*52*100:+6.1f}% Sharpe {r.mean()/r.std()*52**.5:+.2f} 回撤 {dd*100:4.1f}% p {p:.4f} | 分段年化% {seg.round(1).to_dict()} | 逐年% {(r.groupby(r.index.year).sum()*100).round(1).to_dict()} → {'通過' if ok else '未通過'}")
def sundays(px): return [d for d in px.index if d.weekday()==6 and d+pd.Timedelta(days=7) in px.index]
def k1(sy,px,fd,cols):
    out={}; wold=pd.Series(0.,index=cols)
    for s in sundays(px):
        if s<px.index[7]: continue
        e=s+pd.Timedelta(days=7); f7=fd.loc[s-pd.Timedelta(days=6):s,cols]; sc=f7.mean()[f7.notna().sum()>=5]
        ok=[c for c in sc.index if np.isfinite(px.at[s,c]) and np.isfinite(px.at[e,c])]; sc=sc[ok].sort_values(); n=int(round(len(sc)*.2))
        if n<2: continue
        w=pd.Series(0.,index=cols); w[sc.index[:n]]=.5/n; w[sc.index[-n:]]=-.5/n
        ret=(px.loc[e,cols]/px.loc[s,cols]-1).fillna(0); fs=fd.loc[s+pd.Timedelta(days=1):e,cols].sum()
        out[s]=(w*ret).sum()-(w*fs).sum()-0.0007*(w-wold).abs().sum(); wold=w
    return pd.Series(out)
def r1(sy,px,fd,alts,btc_px,btc_fd):
    out={}; wold=0.; bold=0.; rr=px[alts].pct_change(); rb=btc_px.pct_change(); gate=btc_fd.rolling(30).mean()*365
    for s in sundays(px):
        if s<px.index[95]: continue
        e=s+pd.Timedelta(days=7); a=[c for c in alts if rr.loc[:s,c].tail(90).notna().sum()>=90 and np.isfinite(px.at[e,c])]
        if len(a)<5 or not np.isfinite(gate[s]): continue
        on=gate[s]<=0.10; x=rb.loc[:s].tail(90); y=rr.loc[x.index,a].mean(1); beta=float(np.clip(np.cov(x,y)[0,1]/x.var(),.5,2))
        w=(.5 if on else 0.); b=(.5*beta if on else 0.)
        ret=-(w*(px.loc[e,a]/px.loc[s,a]-1).mean())+b*(btc_px[e]/btc_px[s]-1)
        fu=w*fd.loc[s+pd.Timedelta(days=1):e,a].sum().mean()-b*btc_fd.loc[s+pd.Timedelta(days=1):e].sum()
        cost=0.0007*(abs(w-wold)+abs(b-bold)); wold,bold=w,b
        if on: out[s]=ret+fu-cost
    return pd.Series(out)
def u1(sy,px,fd,cols):
    rows=[]
    for c in cols:
        f3=(fd[c]/3).rolling(3).mean(); z=(f3-f3.rolling(90,min_periods=60).mean())/f3.rolling(90,min_periods=60).std(); p=px[c]; busy=None
        for d in z.index[(z<-1)&(f3<0)]:
            e=d+pd.Timedelta(days=2)
            if (busy is not None and d<busy) or e not in p.index or not np.isfinite(p[d]) or not np.isfinite(p[e]): continue
            rows.append((d,c,p[e]/p[d]-1-0.0014-fd.loc[d+pd.Timedelta(days=1):e,c].sum())); busy=e
    return pd.DataFrame(rows,columns=['d','c','r'])
def tr(lab,x,PV,need3=True):
    if len(x)<15: print(f"{lab:26s} 筆數 {len(x)} → 樣本不足"); return
    p=boot(x.r.values,x.d.values); seg=x.groupby(per(x.d)).r.mean(); ok=x.r.mean()>0 and p<0.05 and (not need3 or (seg>0).all()); PV[lab]=p
    print(f"{lab:26s} 筆數 {len(x):5d} 天數 {x.d.nunique():4d} 每筆 {x.r.mean()*1e4:+7.1f}bp 勝率 {(x.r>0).mean():.2f} p {p:.4f} | 分段bp {(seg*1e4).round(1).to_dict()} | 逐年bp {(x.groupby(x.d.dt.year).r.mean()*1e4).round(0).to_dict()} → {'通過' if ok else '未通過'}")
def ce(btc4,h4,cols_idx,k=3):
    C=btc4; lr=np.diff(np.log(C),prepend=np.nan); sd=pd.Series(lr).rolling(180,min_periods=180).std().shift(6).values; z=(np.log(C)-np.log(np.roll(C,6)))/(sd*6**.5); z[:6]=np.nan
    H,L,Cc,F=h4['H'],h4['L'],h4['C'],h4['F']; pc=np.vstack([Cc[:1],Cc[:-1]]); trg=np.nanmax(np.stack([H-L,abs(H-pc),abs(L-pc)]),0); atr=pd.DataFrame(trg).ewm(alpha=1/14,adjust=False,min_periods=14).mean().values
    ev=[]; last=-99
    for t in range(1,len(z)-6):
        if z[t]<-k and not z[t-1]<-k and t-last>6:
            last=t; rs=[]
            for j in cols_idx:
                e=Cc[t,j]; a=atr[t,j]
                if not(np.isfinite(e) and np.isfinite(a) and a>e*1e-3 and np.isfinite(Cc[t+6,j])): continue
                stop=e-3*a; hit=np.nanmin(L[t+1:t+7,j])<=stop; ex=stop if hit else Cc[t+6,j]
                rs.append(((ex-e)-0.0014*e-F[t+1:t+7,j].sum()*e)/(3*a))
            if rs: ev.append((pd.Timestamp('2020-01-01')+pd.Timedelta(hours=4*(t+1)),np.mean(rs)))
    return pd.DataFrame(ev,columns=['d','r'])
def evt(lab,x,PV):
    if len(x)<15: print(f"{lab:26s} 事件 {len(x)} 平均 {x.r.mean() if len(x) else float('nan'):+.3f}R → 樣本不足，不下結論"); return
    p=boot(x.r.values); seg=x.groupby(per(x.d)).r.mean(); PV[lab]=p
    print(f"{lab:26s} 事件 {len(x):3d} 每事件 {x.r.mean():+.3f}R 正的比例 {(x.r>0).mean():.2f} p {p:.4f} | 分段R {seg.round(3).to_dict()} | 逐年(數/R) {x.groupby(x.d.dt.year).r.agg(['size','mean']).round(2).to_dict('index')} → {'通過' if x.r.mean()>0 and p<0.05 and (seg>0).all() else '未通過'}")
PV={}; sy5,px5,fd5,h5=P50; sy4,px4,fd4,h4=O48; o48=sy4[2:]; y26=lambda s:s[s.index>=pd.Timestamp('2025-12-28')]
print('== K1 橫截面資金費率套息'); a=k1(sy4,px4,fd4,o48); wk('K1 48幣(沒看過) 全期',a,PV); b=k1(sy5,px5,fd5,sy5); wk('K1 50幣 全期(重現,描述)',b,{}); print('   50幣 2026-10～11 各週%',(b[b.index>=pd.Timestamp('2026-09-27')]*100).round(2).to_dict())
al=sy5+o48; pxa=pd.concat([px5,px4[o48]],axis=1); fda=pd.concat([fd5,fd4[o48]],axis=1); wk('K1 98幣 全期(描述)',k1(al,pxa,fda,al),{})
print('== U1L 極負費率後做多 2 天'); x=u1(sy5,px5,fd5,sy5); tr('U1L 50幣 2026',x[x.d>=pd.Timestamp('2026-01-01')],PV,False); tr('U1L 50幣 2020-25(重現,描述)',x[x.d<pd.Timestamp('2026-01-01')],{},False); tr('U1L 48幣(沒看過) 全期',u1(sy4,px4,fd4,o48),PV)
print('== CE 全市場急跌後多籃子 24h'); btc4=h5['C'][:,0]; x=ce(btc4,h5,list(range(1,50))); evt('CE 50幣 2026',x[x.d>=pd.Timestamp('2026-01-01')],PV); evt('CE 50幣 2020-25(重現,描述)',x[x.d<pd.Timestamp('2026-01-01')],{}); evt('CE 48幣(沒看過) 全期',ce(btc4,h4,list(range(2,50))),PV)
print('== R1 山寨失血（費率閘門關的週）'); x=r1(sy5,px5,fd5,sy5[1:],px5['BTCUSDT'],fd5['BTCUSDT']); wk('R1 50幣 2026',y26(x),PV); wk('R1 50幣 2020-25(重現,描述)',x[x.index<pd.Timestamp('2025-12-28')],{}); wk('R1 48幣(沒看過) 全期',r1(sy4,px4,fd4,o48,px4['BTCUSDT'],fd4['BTCUSDT']),PV)
ps=sorted(PV.items(),key=lambda kv:kv[1]); m=len(ps); print('\nHolm（主檢定 %d 個）:'%m)
for i,(k,p) in enumerate(ps): print(f'  {k:26s} p {p:.4f} 門檻 {0.05/(m-i):.4f} {"過" if p<0.05/(m-i) else "不過"}')
