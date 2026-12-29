import numpy as np, pandas as pd
exec(open('screen_tb.py').read().split("np.save('feat_names.npy'")[0])
ret1=(np.log(Cd).diff(4)/(pd.DataFrame(sigd)*np.sqrt(4/96))).values
y=(np.roll(C,-16,0)/np.roll(O,-1,0)-1)/(sigd*np.sqrt(16/96))
lo,hi=bar('2018-07-01'),bar('2024-01-01'); X=feats['imb_1h']
ic_r=[];ic_x=[];ic_res=[]
for t in range(lo,hi,16):
    m=elig[t]&np.isfinite(X[t])&np.isfinite(y[t])&np.isfinite(ret1[t])
    if m.sum()<10: continue
    a=X[t,m];r=ret1[t,m];b=y[t,m]
    rk=lambda v:v.argsort().argsort().astype(float)
    ra,rr,rb=rk(a),rk(r),rk(b)
    beta=np.polyfit(rr,ra,1); res=ra-np.polyval(beta,rr)
    ic_r.append(np.corrcoef(rr,rb)[0,1]); ic_x.append(np.corrcoef(ra,rb)[0,1]); ic_res.append(np.corrcoef(res,rb)[0,1])
print('IC 1h return',np.mean(ic_r),'IC imb_1h',np.mean(ic_x),'IC imb residual after return',np.mean(ic_res))
# economic size: top-minus-bottom quintile 4h return in % (not vol units)
raw=(np.roll(C,-16,0)/np.roll(O,-1,0)-1)
d=[]
for t in range(lo,hi,16):
    m=elig[t]&np.isfinite(X[t])&np.isfinite(raw[t])
    if m.sum()<10: continue
    a=X[t,m];b=raw[t,m];q=np.quantile(a,[0.2,0.8]); d.append(b[a<=q[0]].mean()-b[a>=q[1]].mean())
print('bottom-minus-top quintile 4h return %',100*np.mean(d),'vs round-trip cost ~0.3% alts')
