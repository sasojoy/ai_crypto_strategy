exec(open(__import__('os').path.join(__import__('os').path.dirname(__file__),'opt.py'),encoding='utf-8').read())
for w in W:
    v=pd.DataFrame(w['X']['u_vol7']); w['vp']=v.rolling(96*365,min_periods=96*120).rank(pct=True).values
v0=np.concatenate([w['X']['u_vol7'][p['t'],('BTC','ETH').index(p['coin'])][None] for p,w in trades() if w['ix'][p['t']].year<2025])
Vq={q:np.quantile(v0,q) for q in(.5,.6,.67,.75,.8,.9)}; print({k:round(float(v),4) for k,v in Vq.items()})
def flow(skip=None,ex=None,rev=False,hold=None):
    rows=[]
    for n,w in enumerate(W):
        S=w['S']; T=w['T']; 
        for j in(0,1):
            O,H,L,C=[w['A'][k][:,j] for k in 'OHLC']; F=np.cumsum(w['F'][:,j]); sd=S['sigd'][:,j].astype(float); el=S['elig'][:,j]; cf=S['conf_rsivol'][:,j]
            sg={r:np.where(el,np.sign(S[R.BIG[r]['fam']][:,j]),0) for r in R.ORDER}
            full={r:np.where(sg[r]==cf,sg[r],0) for r in R.ORDER}; anys=(full['PC']!=0)|(full['PA']!=0)
            X=w['X']; p=None; t=0; nz=np.nonzero(anys)[0]
            while t<T:
                if p is None:
                    i=np.searchsorted(nz,t); 
                    if i==len(nz): break
                    t=int(nz[i]); r='PC' if full['PC'][t] else 'PA'; d=int(full[r][t])
                    if skip and skip(w,j,t,d): t+=1; continue
                    b=R.BIG[r]; ds=b['slm']*sd[t]*C[t]; p=dict(r=r,d=d,t=t,e=C[t],ds=ds,sl=C[t]-d*ds,tp=C[t]+d*b['tp']*ds,f=None,b=b,fav=0); t+=1; continue
                if not np.isfinite(H[t]): t+=1; continue
                d,e,ds,b=p['d'],p['e'],p['ds'],p['b']; just=False
                if p['f'] is None:
                    if (L[t]<e if d>0 else H[t]>e): p['f']=t; p['best']=e; just=True
                    else:
                        if t>=p['t']+4: p=None
                        t+=1; continue
                px=None; fee=R.TAKER; again=False
                if (L[t]<=p['sl'] if d>0 else H[t]>=p['sl']): px=(p['sl'] if just else (min(p['sl'],O[t]) if d>0 else max(p['sl'],O[t])))*(1-d*SL)
                elif not just and (H[t]>=p['tp'] if d>0 else L[t]<=p['tp']): px=p['tp']; fee=R.MAKER
                else:
                    p['best']=max(p['best'],C[t]) if d>0 else min(p['best'],C[t]); p['fav']=max(p['fav'],d*((H[t] if d>0 else L[t])-e)/ds)
                    tr=p['best']-d*b['trail']*ds; p['sl']=max(p['sl'],tr) if d>0 else min(p['sl'],tr)
                    k=t-p['f']+1
                    if k>=(min(b['hold'],hold) if hold else b['hold']): px=C[t]*(1-d*SL)
                    elif rev and ((full['PC'][t]==-d) or (rev==2 and full['PA'][t]==-d)): px=C[t]*(1-d*SL); again=True
                    elif ex and ex(w,j,t,d,k,p,d*(C[t]-e)/ds): px=C[t]*(1-d*SL)
                if px is not None:
                    if n==0 or w['ix'][p['t']]>ix[-1]:
                        rows.append((w['ix'][p['t']],j,d,(d*(px-e)-(R.MAKER*e+fee*px))/ds-d*(F[t]-F[p['f']-1])*e/ds))
                    p=None
                    if again: continue
                t+=1
    return pd.DataFrame(rows,columns='t j d R'.split())
days=pd.date_range('2020-01-01','2027-01-01',tz='UTC')
def daily(x): return x.groupby(x.t.dt.floor('D')).R.sum().reindex(days).fillna(0)
base=flow(); bd=daily(base); print(len(base),base.R.mean())
g=np.random.default_rng(1)
def boot(z): 
    z=z.values; m=len(z)//10; z=z[:m*10].reshape(m,10).sum(1); s=z[g.integers(0,m,(4000,m))].sum(1); return np.quantile(s,[.025,.975]).round(0)
def dd(x): q=x.sort_values('t').R.cumsum(); return (q.cummax()-q).max()
def rep(lab,x):
    a,b=x[x.t.dt.year<2025],x[x.t.dt.year>=2025]; z=daily(x)-bd; dv=days.year<2025
    print(f"{lab:28s} n {len(a):4d}/{len(b):3d} mean {a.R.mean():+.3f}/{b.R.mean():+.3f} total {a.R.sum():+6.0f}/{b.R.sum():+5.0f} dd {dd(a):3.0f}/{dd(b):3.0f} diff {z[dv].sum():+5.0f}/{z[~dv].sum():+5.0f} CI {boot(z)}")
rep('base',base)
X=lambda k:(lambda w,j,t:w['X'][k][t,j])
print('--exit'); 
for h in(12,24,48,72,120): rep(f'hold {h}h',flow(hold=h*4))
rep('opp 24h breakout exit',flow(ex=lambda w,j,t,d,k,p,o:np.sign(w['S']['brk1d'][t,j])==-d))
rep('opp full signal PC reverse',flow(rev=1)); rep('opp full PC/PA reverse',flow(rev=2))
rep('rsi1h beyond 40/60 exit',flow(ex=lambda w,j,t,d,k,p,o:w['X']['rsi1h'][t,j]*d<-10))
rep('rsi1h cross 50 exit',flow(ex=lambda w,j,t,d,k,p,o:w['X']['rsi1h'][t,j]*d<0))
rep('12h never 0.5R exit',flow(ex=lambda w,j,t,d,k,p,o:k==48 and p['fav']<.5))
rep('12h never 1R exit',flow(ex=lambda w,j,t,d,k,p,o:k==48 and p['fav']<1))
rep('12h losing exit',flow(ex=lambda w,j,t,d,k,p,o:k==48 and o<0))
rep('4h losing exit',flow(ex=lambda w,j,t,d,k,p,o:k==16 and o<0))
print('--skip')
for q in Vq: rep(f'skip vol7>dev q{q}',flow(skip=lambda w,j,t,d:w['X']['u_vol7'][t,j]>Vq[q]))
for q in(.5,.6,.67,.75,.8,.9): rep(f'skip vol7 1y-pct>{q}',flow(skip=lambda w,j,t,d:w['vp'][t,j]>q))
for z in(-6,-4,-2,-1,0): rep(f'skip ret30d signed<{z}sd',flow(skip=lambda w,j,t,d:w['X']['ret30d'][t,j]*d<z))
print('--by year, vol high(>dev q.67) vs rest'); 
q=np.array([W[0 if t<=ix[-1] else 1]['X']['u_vol7'][W[0 if t<=ix[-1] else 1]['ix'].get_loc(t),j] for t,j in zip(base.t,base.j)])>Vq[.67]
r3=np.array([W[0 if t<=ix[-1] else 1]['X']['ret30d'][W[0 if t<=ix[-1] else 1]['ix'].get_loc(t),j]*d for t,j,d in zip(base.t,base.j,base.d)])<-2
for lab,m in(('highvol',q),('against30d',r3)):
    print(lab); print(base.groupby([base.t.dt.year,m]).R.agg(['count','mean']).round(2).unstack().to_string()); print(base.groupby([base.j,m]).R.agg(['count','mean']).round(2).unstack().to_string()); print(base.groupby([base.d,m]).R.agg(['count','mean']).round(2).unstack().to_string())
