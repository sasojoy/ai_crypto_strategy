# 第三批沒看過的幣：幣安 USDT 永續，2022-01-01～2024-06-30 上市、目前仍交易、不在養蠱 50 幣也不在 other48，依現在成交額取前 60。
# 抓 2022-01～2026-11：日 K（月檔）、資金費（月檔）、每日持倉比 metrics（日檔，取當天最後一筆）。輸出 third60.pkl。
import os,io,sys,zipfile,time,requests,numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor
HD=os.path.dirname(os.path.abspath(__file__)); V='https://data.binance.vision/data/futures/um'; S=requests.Session(); S.mount('https://',requests.adapters.HTTPAdapter(pool_connections=32,pool_maxsize=32,max_retries=3))
F='https://fapi.binance.com/fapi/v1'; info=S.get(F+'/exchangeInfo',timeout=30).json(); tk={x['symbol']:float(x['quoteVolume']) for x in S.get(F+'/ticker/24hr',timeout=30).json()}
used=set(str(s) for s in np.load(HD+'/other48.npz')['syms'])|set(str(s) for s in np.load(HD+'/pool50.npz')['syms'])
a,b=[pd.Timestamp(x,tz='UTC').value//10**6 for x in('2022-01-01','2024-07-01')]
c=[s['symbol'] for s in info['symbols'] if s['contractType']=='PERPETUAL' and s['quoteAsset']=='USDT' and s['status']=='TRADING' and a<=s['onboardDate']<b and s['symbol'] not in used]
c=sorted(c,key=lambda s:-tk.get(s,0))[:60]; print(len(c),c,flush=True)
def zcsv(url):
    r=S.get(url,timeout=30)
    if r.status_code!=200: return None
    with zipfile.ZipFile(io.BytesIO(r.content)) as z: return z.read(z.namelist()[0]).decode()
months=[m.strftime('%Y-%m') for m in pd.date_range('2022-01-01','2026-11-01',freq='MS')]; days=pd.date_range('2022-01-01','2026-11-30',freq='D')
def kl(a):
    s,m=a; t=zcsv(f'{V}/monthly/klines/{s}/1d/{s}-1d-{m}.zip'); f=zcsv(f'{V}/monthly/fundingRate/{s}/{s}-fundingRate-{m}.zip'); k=[];fr=[]
    for l in (t or '').splitlines():
        p=l.split(',')
        if p[0].isdigit(): k.append((int(p[0]),float(p[1]),float(p[2]),float(p[3]),float(p[4]),float(p[7])))
    for l in (f or '').splitlines():
        p=l.split(',')
        if p[0].isdigit(): fr.append((int(p[0]),float(p[2])))
    return s,k,fr
def me(a):
    s,d=a
    try:
        t=zcsv(f'{V}/daily/metrics/{s}/{s}-metrics-{d:%Y-%m-%d}.zip')
        if not t: return None
        x=pd.read_csv(io.StringIO(t)).iloc[-1]; return (s,d,x['sum_open_interest_value'],x['count_toptrader_long_short_ratio'],x['sum_toptrader_long_short_ratio'],x['count_long_short_ratio'],x['sum_taker_long_short_vol_ratio'])
    except Exception: return None
t0=time.time(); K=[];FR=[]
with ThreadPoolExecutor(16) as ex:
    for s,k,fr in ex.map(kl,[(s,m) for s in c for m in months]): K+=[(s,)+r for r in k]; FR+=[(s,)+r for r in fr]
print('klines',len(K),round(time.time()-t0),flush=True); M=[]
for i,s in enumerate(c):
    with ThreadPoolExecutor(24) as ex: M+=[x for x in ex.map(me,[(s,d) for d in days]) if x is not None]
    if i%10==9: print(i+1,len(M),round(time.time()-t0),flush=True)
k=pd.DataFrame(K,columns=['sym','ts','o','h','l','c','qv']); k['day']=pd.to_datetime(k.ts//1000 if k.ts.max()<1e14 else k.ts//1000000,unit='s' if k.ts.max()<1e14 else 'ms')
k['day']=pd.to_datetime(np.where(k.ts>1e14,k.ts//1000,k.ts),unit='ms').normalize()
f=pd.DataFrame(FR,columns=['sym','ts','rate']); f['day']=pd.to_datetime(np.where(f.ts>1e14,f.ts//1000,f.ts),unit='ms').normalize()
m=pd.DataFrame(M,columns=['sym','day','oi','top_acct','top_pos','crowd','taker'])
pd.to_pickle(dict(syms=c,k=k,f=f,m=m),HD+'/third60.pkl'); print('done',len(k),len(f),len(m),round(time.time()-t0))
