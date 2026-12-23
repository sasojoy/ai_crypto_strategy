import numpy as np,pandas as pd
r=pd.read_pickle('surv_hist.pkl'); g=np.random.default_rng(1)
print(r.groupby('id',sort=False).agg(obj=('obj','first'),surv=('surv','mean'),tw_surv=('tw_surv','mean'),eq=('eq','mean'),tw_eq=('tw_eq','mean'),dead=('st',lambda s:(s<0).mean())).round(3).to_string())
EXP={'surv4x':('surv',.03),'surv4x_L':('surv',.026),'ev2x':('eq',140),'ev2x_N':('eq',246),'ev2x_P':('eq',379)}
for obj,(k,edge) in EXP.items():
    x=r[r.obj==obj]; a=x.groupby('d')[k].mean(); b=x.groupby('d')['tw_'+k].mean()
    z=(a-b if k=='surv' else a-5000); zt=(a-b)   # test stat per start day
    q=x.assign(m=x.day.dt.to_period('Q')).groupby('m').agg(v=(k,'mean'),tw=('tw_'+k,'mean')).round(3)
    print('\n==',obj,'2026-04~12 重播: 平均',round(a.mean(),3),'分身',round(b.mean(),3),'| 各季',q.to_dict('index'))
    ac=[round(z.autocorr(l),2) for l in(1,5,10,20)]; print('  開始日序列自相關 lag1/5/10/20',ac)
    v=z.values-z.values.mean(); nb=len(v)//10; blk=v[:nb*10].reshape(nb,10).mean(1); se90=blk.std(ddof=1)/np.sqrt(9); print('  90 個開始日平均的標準誤',round(se90,4 if k=='surv' else 0),'（回測預期優勢',edge,'）→ 優勢/標準誤',round(edge/se90,2))
    for nd in(90,180,365,730):
        m=nd//10; s=blk[g.integers(0,nb,(20000,m))].mean(1); crit=np.quantile(s,.95); print(f'  {nd:3d}天: 確認線(無優勢95%) {crit:+.3f}' if k=='surv' else f'  {nd:3d}天: 確認線 {5000+crit:.0f}', '有優勢時通過機率',round((s+edge>crit).mean(),2),'| 有優勢時5%分位(警戒線)',round(np.quantile(s+edge,.05),3) if k=='surv' else round(5000+np.quantile(s+edge,.05)))
