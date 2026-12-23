"""
下單延遲的影響：把 signal_backtest 的每個訊號用幣安 1 分 K 重算，假設收盤後 k 分鐘才掛限價（lim）或直接市價（mkt）。
停損停利、移動停損用通知上的數字，前 60 分鐘走 1 分 K，之後走 15 分 K。結果寫進 signal_delay.json，通知引用「2 分鐘」那列。
1 分 K 快取在 data/backtest_cache/signal_1m.pkl；signal_backtest 的訊號有變時刪掉它重抓。
"""
import sys,os,time,pickle,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,pandas as pd,requests
from concurrent.futures import ThreadPoolExecutor
import signal_backtest as B, signal_rules as R
HERE=os.path.dirname(os.path.abspath(__file__))
def get(x):
    q,d,i=x; st=int((i[q['t']]+pd.Timedelta(minutes=15)).timestamp()*1000)
    for k in range(6):
        try:
            r=requests.get('https://fapi.binance.com/fapi/v1/klines',params=dict(symbol=q['coin']+'USDT',interval='1m',startTime=st,limit=60),timeout=15)
            if r.status_code in(418,429): time.sleep(20*(k+1)); continue
            r.raise_for_status(); a=np.array([[float(v) for v in w[:5]] for w in r.json()]); 
            return a[:,1:] if len(a)==60 and a[0,0]==st else None
        except Exception: time.sleep(2)
SL=0.0003
def sim(x,m,k,mode):
    q,D,i=x; j=('BTC','ETH').index(q['coin']); d,t,lim,dist,b=q['d'],q['t'],q['lim'],q['dist'],R.BIG[q['rule']]
    sl,tp,best=q['sl0'],q['tp'],lim; e=None; fee=R.MAKER; fb=None
    O,H,L,C=[D[z][:,j].astype(float) for z in 'OHLC']
    def out(px,f2,end):
        r=(d*(px-e)-(fee*e+f2*px))/dist
        return r-d*D['F'][fb:end+1,j].astype(float).sum()*e/dist
    for n in range(k,60):
        o,h,l,c=m[n]; bar=t+1+n//15; just=False
        if e is None:
            if mode=='mkt':
                e=o*(1+d*SL); fee=R.TAKER; just=True; fb=bar; best=max(lim,e) if d>0 else min(lim,e)
                if d*(e-sl)<=0: return None
            elif d*(o-lim)<=0: e=o; fee=R.TAKER; just=True; fb=bar     # price already through: fills at once
            elif (l<lim if d>0 else h>lim): e=lim; just=True; fb=bar
        if e is not None:
            if (l<=sl if d>0 else h>=sl): return out((sl if just else (min(sl,o) if d>0 else max(sl,o)))*(1-d*SL),R.TAKER,bar)
            if not just and (h>=tp if d>0 else l<=tp): return out(tp,R.MAKER,bar)
            if n%15==14:
                best=max(best,c) if d>0 else min(best,c); tr=best-d*b['trail']*dist
                if d*(c-tr)>0: sl=max(sl,tr) if d>0 else min(sl,tr)
    if e is None: return None
    for u in range(t+5,len(C)):
        if not np.isfinite(H[u]): continue
        if (L[u]<=sl if d>0 else H[u]>=sl): return out((min(sl,O[u]) if d>0 else max(sl,O[u]))*(1-d*SL),R.TAKER,u)
        if (H[u]>=tp if d>0 else L[u]<=tp): return out(tp,R.MAKER,u)
        best=max(best,C[u]) if d>0 else min(best,C[u]); tr=best-d*b['trail']*dist
        if d*(C[u]-tr)>0: sl=max(sl,tr) if d>0 else min(sl,tr)
        if u-fb+1>=b['hold']: return out(C[u]*(1-d*SL),R.TAKER,u)
def main():
    D,ix=B.cache(); D2,ix2=B.store()
    Q=[(q,D,ix) for q in R.run_big(D)]+[(q,D2,ix2) for q in R.run_big(D2) if ix2[q['t']]>ix[-1]]
    Q=[x for x in Q if x[0]['status']!='PENDING' and x[0]['status']!='OPEN']
    f=os.path.join(B.ROOT,'data','backtest_cache','signal_1m.pkl')
    if os.path.exists(f): M=pickle.load(open(f,'rb'))
    else:
        with ThreadPoolExecutor(4) as e: M=list(e.map(get,Q))
        pickle.dump(M,open(f,'wb'))
    assert len(M)==len(Q),'訊號數變了，刪掉 signal_1m.pkl 重跑'
    print('signals',len(Q),'missing 1m',sum(m is None for m in M))
    RES={}
    def rep(lab,r):
        s=pd.DataFrame(dict(t=[x[2][x[0]['t']] for x in Q],r=r)); n0=len(s); s=s.dropna(); 
        RES[lab.strip()]=dict(all=B.desc(s),recent=B.desc(s[s.t.dt.year>=2025]))
        print(f'{lab:12s} no-fill {n0-len(s):4d}',B.desc(s),'| 25-26',B.desc(s[s.t.dt.year>=2025]))
    rep('base15m',[x[0].get('R') for x in Q])
    for mode in('lim','mkt'):
        for k in(0,1,2,3,5,10,15): rep(f'{mode} +{k}m',[None if m is None else sim(x,m,k,mode) for x,m in zip(Q,M)])
    json.dump(RES,open(os.path.join(HERE,'signal_delay.json'),'w',encoding='utf-8'),ensure_ascii=False,indent=1)

if __name__=='__main__': main()
