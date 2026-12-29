"""Taker-buy quote volume on the same 15m grid as data15.npz (column 10 of Binance kline files), from the same raw zips."""
import zipfile,glob,numpy as np,pandas as pd
D=np.load('/home/user/sc/data15.npz'); syms=list(D['syms']); T0=int(D['T0']); T=D['C'].shape[0]; step=900000
TB=np.full((T,len(syms)),np.nan,np.float32)
for j,s in enumerate(syms):
    for kind in ('s','f','d'):
        for f in sorted(glob.glob(f'/home/user/sc/raw/{kind}_{s}-*.zip')):
            z=zipfile.ZipFile(f);b=z.read(z.namelist()[0]).decode()
            lines=[l for l in b.splitlines() if l and l[0].isdigit()]
            if not lines: continue
            a=np.array([l.split(',')[:11] for l in lines])
            t=a[:,0].astype(np.int64); t=np.where(t>1e14,t//1000,t); idx=(t-T0)//step; ok=(idx>=0)&(idx<T)
            TB[idx[ok],j]=a[ok,10].astype(float)
    print(s,np.isfinite(TB[:,j]).sum(),flush=True)
np.save('/home/user/sc/k/tbq.npy',TB)
