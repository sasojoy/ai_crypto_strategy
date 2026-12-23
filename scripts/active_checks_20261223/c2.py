import pickle,numpy as np,pandas as pd,warnings; warnings.simplefilter('ignore')
g=np.random.default_rng(3); days=pd.date_range('2020-01-02','2026-12-18',tz='UTC')
def daily(x): return x.groupby(x.t.dt.floor('D')).R.sum().reindex(days).fillna(0)
for nm in('base','both'):
    x=pickle.load(open(f'c_{nm}.pkl','rb')); d=daily(x); print('\n=====',{'base':'現行(5R)','both':'雙順'}[nm])
    for lab,m in(('2020-24',days.year<2025),('2025+',days.year>=2025),('2026',days.year==2026)):
        z=d[m]; mo=z.groupby(z.index.to_period('M')).sum(); print(lab,'月平均R',round(mo.mean(),2),'月SD',round(mo.std(),2),'負月比例',round((mo<0).mean(),2),'年化 mean/sd',round(mo.mean()/mo.std()*12**.5,2))
        for h in(30,90,180,365):
            r=z.rolling(h).sum().dropna()
            if len(r): print(f'   任意{h:3d}天視窗 負的比例 {(r<0).mean():.2f} 最差 {r.min():+6.1f} 5%分位 {r.quantile(.05):+6.1f} 中位 {r.median():+6.1f}')
    z=d[days.year>=2025].values; B=7; nb=len(z)//B; blk=z[:nb*B].reshape(nb,B).sum(1); mu=blk.mean()
    print('以 2025+ 為母體的週區塊自助抽樣（假設未來像 2025+）／無優勢虛無（同分布去掉平均）')
    for mth in(1,3,6,12,24,36):
        k=int(round(mth*30.4/B)); s=blk[g.integers(0,nb,(20000,k))].sum(1); s0=s-mu*k
        print(f'  {mth:2d}個月 期望 {mu*k:+6.1f}R 虧損機率 {(s<0).mean():.2f} 5%分位(停損線) {np.quantile(s,.05):+6.1f} | 無優勢時95%分位(確認線) {np.quantile(s0,.95):+6.1f} 有優勢時超過確認線的機率 {(s>np.quantile(s0,.95)).mean():.2f}')
    # half edge scenario
    for f,lab in((.5,'優勢只剩一半'),(0,'優勢歸零')):
        print('  情境:',lab,end=' ')
        for mth in(3,6,12):
            k=int(round(mth*30.4/B)); s=blk[g.integers(0,nb,(20000,k))].sum(1)-mu*k*(1-f); print(f'{mth}個月虧損機率 {(s<0).mean():.2f}',end=' ; ')
        print()
    yr=x.groupby(x.t.dt.year).R.agg(['size','sum','mean']).round(2); print(yr.T.to_string())
    q=x[x.t.dt.year>=2025]; hq=q.groupby(q.t.dt.to_period('Q')).R.sum().round(1); print('2025+ 各季',hq.to_dict())
