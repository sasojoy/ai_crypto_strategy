# 抓 Bitfinex 公開 15m K 線：BTCUSD 2013-04～2017-08、ETHUSD 2016-03～2017-08（幣安開張之前，任何優化都沒用過）。
import requests,time,pickle,pandas as pd
out={}; END=int(pd.Timestamp('2017-08-17 04:00',tz='UTC').timestamp()*1000)
for s,st in(('BTCUSD','2013-04-01'),('ETHUSD','2016-03-09')):
    t=int(pd.Timestamp(st,tz='UTC').timestamp()*1000); rows=[]
    while t<END:
        for k in range(6):
            r=requests.get(f'https://api-pub.bitfinex.com/v2/candles/trade:15m:t{s}/hist',params=dict(start=t,end=END,limit=10000,sort=1),timeout=60)
            if r.status_code==200: break
            time.sleep(20)
        r.raise_for_status(); b=r.json()
        if not b: break
        rows+=b; t=b[-1][0]+900000; time.sleep(2.5)
    x=pd.DataFrame(rows,columns=['ts','o','c','h','l','v']).drop_duplicates('ts'); x.index=pd.to_datetime(x.ts,unit='ms',utc=True); x['qv']=x.v*x.c
    out[s]=x; print(s,len(x),x.index[0],x.index[-1],flush=True)
pickle.dump(out,open('bfx1317.pkl','wb'))
