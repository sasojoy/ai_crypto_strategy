# 「任何時間自己想開單」的歷史結果（2026-12-29，跑之前寫下）。用途：給 /check 指令一張「像現在這樣進場，歷史上結果如何」的表。
# 做法：BTC、ETH 每小時整點的 15 分 K 收盤，各假設市價做多一次、做空一次（彼此獨立，不管有沒有突破訊號）。
#   1R = 0.5 × 日波動 × 價格（和突破規則 PC 相同）。進場吃單 0.05% + 滑價 0.03%，停損出場同，停利掛單 0.02%，資金費照算。
#   出場三種：F5 = 停利 5R、獲利後停損跟在最佳收盤後 2R、最長 240 小時（現行框架，/多 /空 指令給的就是這個）；
#             F10 = 停利 10R、停損不動、最長 240 小時；F2 = 停利 2R、停損不動、最長 24 小時。
# 分類（進場當下看得到的三件事，切點事先定死，不調）：
#   趨勢：雙順／混合／雙逆（30 天漲跌、3 天回歸線，和 /now 相同）
#   RSI ：1 小時 RSI 往進場方向過熱（做多 >70、做空 <30）＝「追」；反方向極端（做多 <30、做空 >70）＝「接刀」；其餘「中性」
#   位置：現價在 24 小時高低區間裡，靠進場方向那一端 20% 內＝「貼近突破」；靠反方向那端 20% 內＝「區間另一頭」；其餘「區間中段」
# 事前假設：H1 全部混在一起平均 R <= 0（任意時間進場扣成本後沒有優勢）；H2 雙順 > 混合 > 雙逆；H3「接刀」最差；
#   H4 雙順＋貼近突破是唯一可能為正的格子。看各段時期方向是否一致，不一致的格子不當成結論。
# 資料：bfx 2013-04～2017-08、幣安現貨 2017-08～2019-12、永續 2020～2026；分 5 段報告。
import os,sys,json,pickle,warnings; warnings.simplefilter('ignore')
HD=os.path.dirname(os.path.abspath(__file__)); __file__=HD+'/m1.py'
src=open(HD+'/m1.py',encoding='utf-8').read().split("pairset('other48.npz'")[0]; exec(src)
from numba import njit
@njit(cache=True)
def sim(O,H,L,C,cf,idx,d,ds,tp,trail,hold,slip,taker,maker):
    T=len(C); out=np.full(len(idx),np.nan)
    for i in range(len(idx)):
        t0=idx[i]; q=ds[i]
        if not (q>0) or t0+hold>=T: continue
        e=C[t0]*(1+d*slip); sl=e-d*q; tpx=e+d*tp*q; best=e; px=np.nan; fee=taker; te=t0
        for t in range(t0+1,t0+hold+1):
            if np.isnan(H[t]): continue
            te=t
            if (d>0 and L[t]<=sl) or (d<0 and H[t]>=sl):
                px=(min(sl,O[t]) if d>0 else max(sl,O[t]))*(1-d*slip); break
            if (d>0 and H[t]>=tpx) or (d<0 and L[t]<=tpx):
                px=tpx; fee=maker; break
            best=max(best,C[t]) if d>0 else min(best,C[t]); tr=best-d*trail*q
            sl=max(sl,tr) if d>0 else min(sl,tr)
        if np.isnan(px): px=C[te]*(1-d*slip)
        out[i]=(d*(px-e)-(taker*e+fee*px))/q-d*(cf[te]-cf[t0])*e/q
    return out
FR={'F5':(5.,2.,960),'F10':(10.,1e9,960),'F2':(2.,1e9,96)}
rows=[]
for lab,ws in SETS.items():
    for w in ws:
        ix=w['ix']; T=w['T']; S=w['S']
        for j in (0,1):
            O,H,L,C=[np.ascontiguousarray(w['A'][k][:,j]) for k in 'OHLC']; cf=np.cumsum(w['F'][:,j]); sd=S['sigd'][:,j].astype(float)
            hi=pd.Series(H).rolling(96).max().values; lo=pd.Series(L).rolling(96).min().values
            idx=np.arange(2880+3,T-961,4); idx=idx[np.isfinite(C[idx])&np.isfinite(sd[idx])&np.isfinite(w['r30'][idx,j])&np.isfinite(w['rsi'][idx,j])&(hi[idx]>lo[idx])]
            if w['lo'] is not None: idx=idx[ix[idx]>w['lo']]
            ds=R.BIG['PC']['slm']*sd[idx]*C[idx]; pos=(C[idx]-lo[idx])/(hi[idx]-lo[idx])
            for d in (1,-1):
                x3=d*w['s3'][idx,j]>0; x30=d*w['r30'][idx,j]>0; rz=d*w['rsi'][idx,j]; p=pos if d>0 else 1-pos
                df=pd.DataFrame(dict(t=ix[idx],coin=w['names'][j],d=d,al=np.where(x3&x30,'雙順',np.where(x3|x30,'混合','雙逆')),
                    rsi=np.where(rz>20,'追',np.where(rz<-20,'接刀','中性')),loc=np.where(p>.8,'貼近突破',np.where(p<.2,'區間另一頭','區間中段'))))
                for k,(tp,tr,hd) in FR.items(): df[k]=sim(O,H,L,C,cf,idx,d,ds,tp,tr,hd,SL,R.TAKER,R.MAKER)
                rows.append(df)
X=pd.concat(rows,ignore_index=True).dropna(subset=['F5']); X['day']=X.t.dt.floor('D'); y=X.t.dt.year
X['per']=np.where(y<2017,'2013-16',np.where(y<2020,'2017-19',np.where(y<2023,'2020-22',np.where(y<2025,'2023-24','2025-26'))))
X.loc[(X.per=='2013-16')&(X.t>=pd.Timestamp('2017-01-01',tz='UTC')),'per']='2017-19'
X.to_pickle(HD+'/q1_res.pkl'); PER=['2013-16','2017-19','2020-22','2023-24','2025-26']
def st(g,k='F5'):
    dd=g.groupby('day')[k].agg(['sum','size']); m=g[k].mean(); se=(dd['sum']-m*dd['size']).std()*len(dd)**.5/len(g)
    return len(g),m,m/se if se>0 else 0,(g[k]>0).mean()
def line(lab,g):
    n,m,t,wr=st(g); pp=[g[g.per==p].F5.mean() for p in PER]
    print(f"{lab:28s} n {n:7d} F5 {m:+.3f}R (t {t:+5.1f}) 勝率 {wr:.0%} | F10 {g.F10.mean():+.3f} F2 {g.F2.mean():+.3f} | 各期 F5 "+' '.join(f"{v:+.2f}" for v in pp)+f" | 正的期數 {sum(v>0 for v in pp)}/5")
print('樣本',len(X),'期間筆數',X.per.value_counts().reindex(PER).to_dict())
line('H1 全部',X)
for d,nm in ((1,'做多'),(-1,'做空')): line('  '+nm,X[X.d==d])
for c in ('BTC','ETH'): line('  '+c,X[X.coin==c])
print('-- H2 趨勢'); [line(a,X[X.al==a]) for a in ('雙順','混合','雙逆')]
print('-- H3 RSI'); [line(a,X[X.rsi==a]) for a in ('追','中性','接刀')]
print('-- 位置'); [line(a,X[X['loc']==a]) for a in ('貼近突破','區間中段','區間另一頭')]
print('-- 27 格'); tab={}
for a in ('雙順','混合','雙逆'):
    for r in ('追','中性','接刀'):
        for l in ('貼近突破','區間中段','區間另一頭'):
            g=X[(X.al==a)&(X.rsi==r)&(X['loc']==l)]
            if len(g)<200: print(f"{a}/{r}/{l} 樣本太少 {len(g)}"); continue
            line(f"{a}/{r}/{l}",g); n,m,t,wr=st(g); pp=[g[g.per==p].F5.mean() for p in PER]
            tab[f"{a}/{r}/{l}"]=dict(n=n,days=int(g.day.nunique()),F5=round(m,3),t=round(t,1),win=round(wr,3),F10=round(g.F10.mean(),3),F2=round(g.F2.mean(),3),
                win2=round((g.F2>0).mean(),3),per=[None if not np.isfinite(v) else round(float(v),2) for v in pp],pos=int(sum(v>0 for v in pp)),
                long=round(g[g.d==1].F5.mean(),3),short=round(g[g.d==-1].F5.mean(),3),r25=round(g[g.per=='2025-26'].F5.mean(),3))
n,m,t,wr=st(X); tab['全部']=dict(n=n,F5=round(m,3),t=round(t,1),win=round(wr,3),F10=round(X.F10.mean(),3),F2=round(X.F2.mean(),3))
json.dump(tab,open(HD+'/../../paper_trading/advisor_stats.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
