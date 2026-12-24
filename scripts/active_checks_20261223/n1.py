# 「雙順10R」的判定線：做法同 c2.py（2025-01～2026-12 每日 R、以週為區塊重抽 2 萬次），交易用 signal_compare 的正式流程算。
# 注意：這組是 2026-12-24 看過重測結果後才拼的，2025-26 也在看過的資料裡，所以「維持 2025 年以來水準」這個基準偏樂觀（停損線偏嚴）。
import os,sys,warnings; warnings.simplefilter('ignore')
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','paper_trading'))
import numpy as np,pandas as pd,signal_backtest as B,signal_rules as R,signal_compare as SC
D,ix=B.cache(); D2,ix2=B.store(); S,S2=R.big_signals(D),R.big_signals(D2); g=np.random.default_rng(3)
for v in('5R','雙順','10R','雙順10R'):
    with SC.variant(v):
        q=[(ix[p['t']],p['R']) for p in R.run_big(D,S=SC.pick(v,S,D)) if p['status']=='CLOSED']+[(ix2[p['t']],p['R']) for p in R.run_big(D2,S=SC.pick(v,S2,D2)) if p['status']=='CLOSED' and ix2[p['t']]>ix[-1]]
    x=pd.DataFrame(q,columns=['t','R']); days=pd.date_range('2025-01-01','2026-12-18',tz='UTC'); z=x.groupby(x.t.dt.floor('D')).R.sum().reindex(days).fillna(0).values
    nb=len(z)//7; blk=z[:nb*7].reshape(nb,7).sum(1); mu=blk.mean(); y=x[x.t.dt.year>=2025]; out=[]
    for d,k in((30,4),(91,13),(182,26),(365,52)):
        s=blk[g.integers(0,nb,(20000,k))].sum(1); hi=np.quantile(s-mu*k,.95); out.append(f"{d}: ({np.quantile(s,.05):.1f}, {hi:.1f}) 過確認線機率 {(s>hi).mean():.2f} 虧損機率 {(s<0).mean():.2f}")
    print(v,'2025+ n',len(y),'總R',round(y.R.sum(),1),'每週平均',round(mu,2),'|',' ; '.join(out))
