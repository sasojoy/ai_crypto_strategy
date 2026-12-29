# 現行 5R（與順勢 5R）被停損後「二次進場」值不值得做。跑之前寫下：
#  定義：一筆單虧損停損出場後 H 小時內（H = 4／24／72），同一幣、同方向、同一條規則的停損停利倍數，只補一次；期間若出現正常訊號，正常訊號優先。
#   RE-A 站回：15m 收盤重新越過原進場價（多單收在原進場價之上）→ 以該收盤價掛限價（同現行 1 小時有效）。
#   RE-B 再突破：再次收盤突破 24h（PC）／4h（PA）高低點，不要求 RSI＋爆量確認。
#  H1 二次進場單每筆 R > 0；H2 加上二次進場後總 R > 不加。共 2×3 種 × 2 種進場（現行、順勢）= 12 個比較，p 要打折看。
#  資料：bfx 2013-17、現貨 2017-19（沒為這件事用過）；BTC/ETH 2020-24、2025-26（對照）。
import os,warnings; warnings.simplefilter('ignore')
HD=os.path.dirname(os.path.abspath(__file__)); s=open(HD+'/m1.py',encoding='utf-8').read(); exec(s.split("pairset('other48.npz'")[0])
def flow2(w,skip=None,mode=None,H=96):
    rows=[]; S=w['S']; T=w['T']
    for j in(0,1):
        O,Hh,L,C=[w['A'][k][:,j] for k in 'OHLC']; F=np.cumsum(w['F'][:,j]); sd=S['sigd'][:,j].astype(float); el=S['elig'][:,j]; cf=S['conf_rsivol'][:,j]
        sg={r:np.where(el,np.sign(S[R.BIG[r]['fam']][:,j]),0) for r in R.ORDER}
        full={r:np.where(sg[r]==cf,sg[r],0) for r in R.ORDER}; anys=(full['PC']!=0)|(full['PA']!=0); nz=np.nonzero(anys)[0]; p=None; re=None; t=0
        while t<T:
            if p is None:
                isre=False
                if re is None or t>re['until']:
                    re=None; i=np.searchsorted(nz,t)
                    if i==len(nz): break
                    t=int(nz[i])
                if anys[t]:
                    r='PC' if full['PC'][t] else 'PA'; d=int(full[r][t])
                    if skip and skip(w,j,t,d): t+=1; continue
                    re=None
                elif re is not None and np.isfinite(C[t]) and ((re['d']*(C[t]-re['lv'])>0) if mode=='A' else (sg[re['r']][t]==re['d'])) and sd[t]<1:
                    r,d=re['r'],re['d']; isre=True; re=None
                else: t+=1; continue
                b=R.BIG[r]; ds=b['slm']*sd[t]*C[t]; p=dict(r=r,d=d,t=t,e=C[t],ds=ds,sl=C[t]-d*ds,tp=C[t]+d*b['tp']*ds,f=None,b=b,re=isre); t+=1; continue
            if not np.isfinite(Hh[t]): t+=1; continue
            d,e,ds,b=p['d'],p['e'],p['ds'],p['b']; just=False
            if p['f'] is None:
                if (L[t]<e if d>0 else Hh[t]>e): p['f']=t; p['best']=e; just=True
                else:
                    if t>=p['t']+4: p=None
                    t+=1; continue
            px=None; fee=R.TAKER; stop=False
            if (L[t]<=p['sl'] if d>0 else Hh[t]>=p['sl']): px=(p['sl'] if just else (min(p['sl'],O[t]) if d>0 else max(p['sl'],O[t])))*(1-d*SL); stop=True
            elif not just and (Hh[t]>=p['tp'] if d>0 else L[t]<=p['tp']): px=p['tp']; fee=R.MAKER
            else:
                p['best']=max(p['best'],C[t]) if d>0 else min(p['best'],C[t]); tr=p['best']-d*b['trail']*ds; p['sl']=max(p['sl'],tr) if d>0 else min(p['sl'],tr)
                if t-p['f']+1>=b['hold']: px=C[t]*(1-d*SL)
            if px is not None:
                ts=w['ix'][p['t']]; Rr=(d*(px-e)-(R.MAKER*e+fee*px))/ds-d*(F[t]-F[p['f']-1])*e/ds
                if (w['lo'] is None or ts>w['lo']) and (w['hi'] is None or ts<w['hi']):
                    back=np.nan
                    if stop and Rr<0 and not p['re']:
                        seg=C[t+1:t+97]; back=bool(np.nanmax(d*(seg-e))>0) if len(seg) and np.isfinite(seg).any() else False
                    rows.append((ts,w['names'][j],p['r'],d,Rr,p['re'],stop and Rr<0,back))
                if mode and stop and Rr<0 and not p['re']: re=dict(d=d,lv=e,r=p['r'],until=t+H)
                p=None
            t+=1
    return pd.DataFrame(rows,columns='t coin r d R re lossstop back'.split())
g=np.random.default_rng(11)
def boot(z):
    m=len(z)//10; z=z[:m*10].reshape(m,10).sum(1); s=z[g.integers(0,m,(4000,m))].sum(1); return (s<=0).mean()
def dd(x): q=x.sort_values('t').R.cumsum(); return (q.cummax()-q).max()
def tt(x): s=x.groupby(x.t.dt.floor('D')).R.sum(); return s.sum()/np.sqrt((s**2).sum()) if len(x)>4 else np.nan
ALL={}
for lab,ws in SETS.items():
    for ent,sk in(('現行5R',None),('順勢5R',a30)):
        run=lambda **kw:pd.concat([flow2(w,skip=sk,**kw) for w in ws]); ALL[lab,ent,'base']=run()
        for m in 'AB':
            for H in(16,96,288): ALL[lab,ent,m,H]=run(mode=m,H=H)
    print(lab,flush=True)
pickle.dump(ALL,open(HD+'/p1_res.pkl','wb'))
for lab in SETS:
    per=[('2020-24',2020,2024),('2025-26',2025,2026)] if '2020' in lab else [('',2000,2030)]
    for nm,y0,y1 in per:
        for ent in('現行5R','順勢5R'):
            cut=lambda x:x[(x.t.dt.year>=y0)&(x.t.dt.year<=y1)]; b=cut(ALL[lab,ent,'base']); days=pd.date_range(b.t.min().floor('D'),b.t.max().ceil('D')); dl=lambda x:x.groupby(x.t.dt.floor('D')).R.sum().reindex(days).fillna(0).values
            ls=b[b.lossstop]; print(f"\n=== {lab.split('（')[0]} {nm} {ent}：{len(b)} 筆 總 {b.R.sum():+.0f}R 回撤 {dd(b):.0f}R；虧損停損 {len(ls)} 筆，其中 24h 內收盤站回原進場價 {ls.back.mean():.0%}")
            for m in 'AB':
                for H in(16,96,288):
                    x=cut(ALL[lab,ent,m,H]); r=x[x.re]; z=dl(x)-dl(b)
                    print(f"   RE-{m} {H//4:2d}h：二次進場 {len(r):3d} 筆 每筆 {r.R.mean():+.2f}R 勝率 {(r.R>0).mean():.2f} t {tt(r):+.1f} | 合計總 {x.R.sum():+5.0f}R 回撤 {dd(x):3.0f}R 差 {z.sum():+5.1f}R p {boot(z):.2f}")
