import sys,os,json,pickle,time,numpy as np,pandas as pd
PT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','paper_trading'); sys.path.insert(0,PT)
import survival_monitor as M
bars=M.Bars(os.path.join(PT,'state','survival_bars.npz')); T=bars.T; A=M.arrays(bars,T,'fapi')
tr=json.load(open(os.path.join(PT,'survival_traders.json'),encoding='utf-8'))['traders']
d0=(pd.Timestamp('2026-04-01',tz='UTC')-pd.Timestamp('2025-01-01',tz='UTC')).days; dN=(T-961)//96
days=np.arange(d0,dN+1); idx=pd.Timestamp('2025-01-01',tz='UTC')+pd.to_timedelta(days,'D'); print('starts',len(days),idx[0].date(),idx[-1].date())
rows=[]; t0=time.time()
for x in tr:
    g=np.array(x['g'],np.int64); fg=g.copy(); fg[11]=1
    for d in days:
        s=int(d*96-1); o=M.replay(A,g,s,x['target'],960,universe=x.get('universe'))
        tw=[M.replay(A,fg,s,x['target'],960,seed=s*17+k*104729,universe=x.get('universe')) for k in range(5)]
        eq=lambda o:0.0 if int(o[0])<0 else float(o[1])
        rows.append((x['id'],x['objective'],d,int(o[0])==1,eq(o),int(o[0]),np.mean([int(q[0])==1 for q in tw]),np.mean([eq(q) for q in tw])))
    print(x['id'],round(time.time()-t0),'s',flush=True)
r=pd.DataFrame(rows,columns=['id','obj','d','surv','eq','st','tw_surv','tw_eq']); r['day']=idx[r.d-d0]; r.to_pickle('surv_hist.pkl')
