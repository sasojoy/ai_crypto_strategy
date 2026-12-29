# 抓「養蠱沒看過的 48 個幣」2020-01～2026-11 的 15m 行情與資金費（data.binance.vision 月檔），BTC、ETH 放第 0、1 欄（訊號需要）。
import sys,os,time,json,requests,numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor
PT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','paper_trading'); sys.path.insert(0,PT)
import survival_monitor as M
info=requests.get(M.FAPI+'/exchangeInfo',timeout=30).json(); tk={x['symbol']:float(x['quoteVolume']) for x in requests.get(M.FAPI+'/ticker/24hr',timeout=30).json()}
cut=pd.Timestamp('2022-01-01',tz='UTC').value//10**6
c=[s['symbol'] for s in info['symbols'] if s['contractType']=='PERPETUAL' and s['quoteAsset']=='USDT' and s['status']=='TRADING' and s['onboardDate']<cut and s['symbol'] not in M.SYMS]
c=sorted(c,key=lambda s:-tk.get(s,0))[:48]; SY=['BTCUSDT','ETHUSDT']+c; print(len(c),c)
W0=int(pd.Timestamp('2020-01-01',tz='UTC').value//10**6); END=int(pd.Timestamp('2026-12-01',tz='UTC').value//10**6); T=(END-W0)//M.STEP
A={k:np.full((T,50),np.nan,np.float32) for k in 'OHLCV'}; A['F']=np.zeros((T,50),np.float32)
months=M.months_between(W0,END)
def job(a):
    j,m=a; s=SY[j]
    try: return j,M.vision_klines(s,m),M.vision_funding(s,m)
    except Exception as e: return j,'ERR '+str(e)[:80],None
t0=time.time(); bad=[]; n=0
with ThreadPoolExecutor(16) as ex:
    for j,k,f in ex.map(job,[(j,m) for j in range(50) for m in months]):
        n+=1
        if isinstance(k,str): bad.append((SY[j],k)); continue
        if k:
            r=np.array(k); i=((r[:,0].astype(np.int64)-W0)//M.STEP); ok=(i>=0)&(i<T)
            for q,key in enumerate('OHLC'): A[key][i[ok],j]=r[ok,1+q]
            A['V'][i[ok],j]=r[ok,5]
        if f:
            for t,rate in f:
                i=(int(t)-W0)//M.STEP
                if 0<=i<T: A['F'][i,j]+=rate
        if n%500==0: print(n,round(time.time()-t0),'s',flush=True)
np.savez('other48.npz',syms=np.array(SY),**A); print('done',round(time.time()-t0),'bad',len(bad),bad[:5]); print('coverage',np.isfinite(A['C']).mean(0).round(2))
