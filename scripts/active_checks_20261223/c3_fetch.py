import requests,time,pickle,pandas as pd
out={}
for s in('BTCUSDT','ETHUSDT'):
    t=int(pd.Timestamp('2017-08-17',tz='UTC').timestamp()*1000); end=int(pd.Timestamp('2020-01-02',tz='UTC').timestamp()*1000); rows=[]
    while t<end:
        r=requests.get('https://api.binance.com/api/v3/klines',params=dict(symbol=s,interval='15m',startTime=t,limit=1000),timeout=30); r.raise_for_status(); b=r.json()
        if not b: break
        rows+=b; t=b[-1][0]+900000; time.sleep(.15)
    x=pd.DataFrame(rows).iloc[:,[0,1,2,3,4,7]].astype(float); x.columns=['ts','o','h','l','c','qv']; x.index=pd.to_datetime(x.ts,unit='ms',utc=True); out[s]=x[x.index<pd.Timestamp('2020-01-02',tz='UTC')]
    print(s,len(out[s]),out[s].index[0],out[s].index[-1])
pickle.dump(out,open('spot1719.pkl','wb'))
