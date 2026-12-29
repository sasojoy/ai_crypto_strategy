# 抓 48 個沒看過的幣的每日持倉比（data.binance.vision 每日 metrics 檔，取當天最後一筆 5 分鐘紀錄），2021-12-01～2026-11-30。可中斷續抓：每幣一個 g_metrics/<SYM>.csv。
import os,io,sys,zipfile,time,requests,numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor
HD=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HD,'g_metrics'); os.makedirs(OUT,exist_ok=True)
URL='https://data.binance.vision/data/futures/um/daily/metrics/{s}/{s}-metrics-{d}.zip'; S=requests.Session()
ad=requests.adapters.HTTPAdapter(pool_connections=32,pool_maxsize=32,max_retries=3); S.mount('https://',ad)
syms=[str(s) for s in np.load(os.path.join(HD,'other48.npz'))['syms']][2:]; days=pd.date_range('2021-12-01','2026-11-30',freq='D')
def one(a):
    s,d=a
    try:
        r=S.get(URL.format(s=s,d=d.strftime('%Y-%m-%d')),timeout=30)
        if r.status_code!=200: return None
        with zipfile.ZipFile(io.BytesIO(r.content)) as z: x=pd.read_csv(z.open(z.namelist()[0]))
        return x.iloc[[-1]].assign(day=d)
    except Exception: return None
t0=time.time()
for i,s in enumerate(syms):
    p=os.path.join(OUT,s+'.csv')
    if os.path.exists(p): continue
    with ThreadPoolExecutor(24) as ex: got=[x for x in ex.map(one,[(s,d) for d in days]) if x is not None]
    if got: pd.concat(got,ignore_index=True).to_csv(p,index=False)
    print(i+1,s,len(got),'days',round(time.time()-t0),'s',flush=True)
print('done')
