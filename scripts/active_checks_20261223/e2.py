# 一次性檢定（2026-12-23，資料下載完成前寫下，跑一次）：凍結的 12 位 50 幣交易員，放到養蠱從沒看過的 48 個幣上。
# 資料：幣安 USDT 永續，2022 前上市、目前仍交易、不在 50 幣名單、依現在成交額取前 48（有倖存者偏差，原名單也有）。BTC、ETH 只供訊號用，不可交易。
# 投放點：2021-01-01～2026-11-20 每天 00:00 UTC。分身：同進場、方向擲硬幣 5 次。滑價 0.10%。
# H1（4 倍型，surv4x+surv4x_L 六位合併）：存活率 > 分身。H2（2 倍型，ev2x+ev2x_N 六位合併）：平均結束資金 > 5,000。
# 檢定：以開始日為單位、10 天一塊 block bootstrap，單尾 p<0.05，兩項 Holm。另報：對分身的差、逐年、各組。
# 解讀事先講好：通過 = 交易員的本事不靠那 50 個幣；不通過 = 可能是過度配適，也可能只是小幣不適用，不能單獨判死。
import sys,os,json,time,numpy as np,pandas as pd
PT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','paper_trading'); sys.path.insert(0,PT)
import survival_monitor as M
from survival_signals import FAMS, compute as compute_signals
z=np.load('other48.npz'); SY=list(z['syms']); D={k:z[k] for k in 'OHLCVF'}; T=D['C'].shape[0]
M.SYMS=SY; M.SLIP=np.array([0.0003 if s in('BTCUSDT','ETHUSDT') else 0.001 for s in SY])
S=compute_signals(D); A={k:D[k].astype(np.float64) for k in 'OHLCF'}
A['V1h']=S['v1h'].astype(np.float64); A['elig']=S['elig']; A['sigd']=S['sigd'].astype(np.float64); A['trend']=S['trend']
A['SIG']={f:S[f].astype(np.float32) for f in FAMS if f!='random'}; A['CONF']={f:S['conf_'+f] for f in M.CONFMAP}
uni=SY[2:]; print('可交易格子比例(48幣)',A['elig'][:,2:].mean().round(3),'每格可交易幣數中位',np.median(A['elig'][35040:,2:].sum(1)))
tr=[x for x in json.load(open(os.path.join(PT,'survival_traders.json'),encoding='utf-8'))['traders'] if not x.get('universe')]
d0=366; dN=(pd.Timestamp('2026-11-20')-pd.Timestamp('2020-01-01')).days; days=np.arange(d0,dN+1); idx=pd.Timestamp('2020-01-01',tz='UTC')+pd.to_timedelta(days,'D')
rows=[]; t0=time.time(); eq=lambda o:0.0 if int(o[0])<0 else float(o[1])
for x in tr:
    g=np.array(x['g'],np.int64); fg=g.copy(); fg[11]=1
    for d in days:
        s=int(d*96-1); o=M.replay(A,g,s,x['target'],960,universe=uni); tw=[M.replay(A,fg,s,x['target'],960,seed=s*17+k*104729,universe=uni) for k in range(5)]
        rows.append((x['id'],x['objective'],d,int(o[0])==1,eq(o),int(o[2]) if len(o)>2 else -1,np.mean([int(q[0])==1 for q in tw]),np.mean([eq(q) for q in tw])))
    print(x['id'],round(time.time()-t0),'s',flush=True)
r=pd.DataFrame(rows,columns=['id','obj','d','surv','eq','ntr','tw_surv','tw_eq']); r['day']=idx[r.d-d0]; r['y']=r.day.dt.year; r.to_pickle('surv_other48.pkl')
g_=np.random.default_rng(2)
def test(x,k,null):
    a=x.groupby('d')[k].mean(); b=x.groupby('d')['tw_'+k].mean(); z=(a-b).values if null=='twin' else a.values-5000
    nb=len(z)//10; blk=z[:nb*10].reshape(nb,10).mean(1); bs=blk[g_.integers(0,nb,(20000,nb))].mean(1)
    return round(a.mean(),4),round(b.mean(),4),round(z.mean(),4),np.quantile(bs,[.05,.95]).round(4),round((bs<=0).mean(),4)
print(r.groupby('id',sort=False).agg(surv=('surv','mean'),tw_surv=('tw_surv','mean'),eq=('eq','mean'),tw_eq=('tw_eq','mean')).round(3).to_string())
x4=r[r.obj.isin(['surv4x','surv4x_L'])]; x2=r[r.obj.isin(['ev2x','ev2x_N'])]
print('H1 4倍型 存活率/分身/差/90%CI/p',test(x4,'surv','twin')); print('H2 2倍型 平均資金/分身/減5000/90%CI/p',test(x2,'eq','5000')); print('   2倍型 對分身',test(x2,'eq','twin'))
for o in('surv4x','surv4x_L'): print(o,test(r[r.obj==o],'surv','twin'))
for o in('ev2x','ev2x_N'): print(o,test(r[r.obj==o],'eq','5000'),'對分身',test(r[r.obj==o],'eq','twin')[2])
print(x4.groupby('y').agg(surv=('surv','mean'),tw=('tw_surv','mean')).round(3).T.to_string()); print(x2.groupby('y').agg(eq=('eq','mean'),tw=('tw_eq','mean')).round(0).T.to_string())
