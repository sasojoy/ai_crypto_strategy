import zipfile,glob,io,numpy as np,pandas as pd,os,sys
syms=open('syms.txt').read().split()
T0=pd.Timestamp('2018-01-01',tz='UTC').value//10**6; T1=pd.Timestamp('2026-12-18',tz='UTC').value//10**6
step=15*60*1000; T=(T1-T0)//step; N=len(syms)
O=np.full((T,N),np.nan,np.float32);H=O.copy();L=O.copy();C=O.copy();V=O.copy();F=np.zeros((T,N),np.float32);FUT=np.zeros((T,N),bool)
def rd(f):
    z=zipfile.ZipFile(f);b=z.read(z.namelist()[0]).decode()
    lines=[l for l in b.splitlines() if l and l[0].isdigit()]
    if not lines: return None
    a=np.array([l.split(',')[:8] for l in lines])
    return a
for j,s in enumerate(syms):
    fut={}
    for kind in ('s','f','d'):
        for f in sorted(glob.glob(f'raw/{kind}_{s}-*.zip')):
            a=rd(f)
            if a is None: continue
            t=a[:,0].astype(np.int64); t=np.where(t>1e14,t//1000,t)
            idx=(t-T0)//step; ok=(idx>=0)&(idx<T)
            idx=idx[ok]; a=a[ok]
            if kind=='s' and FUT[:,j].any():
                pass
            O[idx,j]=a[:,1].astype(float);H[idx,j]=a[:,2].astype(float);L[idx,j]=a[:,3].astype(float);C[idx,j]=a[:,4].astype(float);V[idx,j]=a[:,7].astype(float)
            if kind!='s': FUT[idx,j]=True
    # funding
    for f in sorted(glob.glob(f'raw/r_{s}-*.zip')):
        z=zipfile.ZipFile(f);b=z.read(z.namelist()[0]).decode()
        for l in b.splitlines():
            if not l or not l[0].isdigit(): continue
            p=l.split(','); t=int(p[0]); t=t//1000 if t>1e14 else t
            i=(t-T0)//step
            if 0<=i<T: F[i,j]+=float(p[2])
    # spot era synthetic funding 0.01% every 8h; also Dec-2026 (no funding archive) 0.01%
    hrs=(np.arange(T)*15)%(8*60)==0
    synth=hrs & ~FUT[:,j] & ~np.isnan(C[:,j])
    F[synth,j]=0.0001
    dec=np.arange(T)>=((pd.Timestamp('2026-12-01',tz='UTC').value//10**6-T0)//step)
    F[dec&hrs&~np.isnan(C[:,j]),j]=0.0001
    print(s,np.isfinite(C[:,j]).sum(),FUT[:,j].sum(),flush=True)
np.savez('/home/user/sc/data15.npz',O=O,H=H,L=L,C=C,V=V,F=F,FUT=FUT,T0=T0,syms=np.array(syms))
