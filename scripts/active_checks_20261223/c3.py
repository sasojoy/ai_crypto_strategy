# 一次性檢定（跑之前寫下）：2017-08～2019-12 幣安現貨 BTC/ETH，挑 30天+3天趨勢過濾時沒用過。
# H1 雙順單每筆 R > 其餘單（非雙順）；H2 雙順流程總 R >= 現行流程總 R 且回撤較小；H3 雙逆單每筆 R < 0。資金費 0.01%/8h。
import os,sys,pickle,warnings; warnings.simplefilter('ignore')
HD=os.path.dirname(os.path.abspath(__file__))
src=open(HD+'/a4.py',encoding='utf-8').read().split("v0=np.concatenate")[0]; exec(src)
fl="def flow"+open(HD+'/a4.py',encoding='utf-8').read().split("def flow")[1].split("days=pd.date_range")[0]
fl=fl.replace("rows.append((w['ix'][p['t']],j,d,","rows.append((w['ix'][p['t']],w['ix'][t],p['r'],j,d,").replace("columns='t j d R'.split()","columns='t end r j d R'.split()")
sp=pickle.load(open(HD+'/spot1719.pkl','rb')); ix0=pd.date_range('2017-08-17 04:00','2020-01-01 23:45',freq='15min',tz='UTC')
col=lambda k:np.column_stack([sp[s][k].reindex(ix0).values for s in('BTCUSDT','ETHUSDT')]).astype(np.float32)
D0={K:col(k) for K,k in zip('OHLCV',('o','h','l','c','qv'))}; f=np.zeros(D0['C'].shape,np.float32); f[(np.arange(len(ix0))%32)==0]=1e-4; D0['F']=f
print('缺K比例',np.isnan(D0['C']).mean().round(4))
ix=ix0; W=[ctx(D0,ix0)]; exec(fl)
w=W[0]; C=w['A']['C']; nb=288; xx=np.arange(nb)-(nb-1)/2
w['s3']=np.column_stack([np.r_[np.full(nb,np.nan),np.convolve(np.nan_to_num(C[:,j]),xx[::-1],'valid')[:-1]] for j in(0,1)])
a3=lambda w,j,t,d:d*w['s3'][t,j]<0; a30=lambda w,j,t,d:not d*w['X']['ret30d'][t,j]>0
both=lambda w,j,t,d:a3(w,j,t,d) or a30(w,j,t,d)
def dd(x): q=x.sort_values('t').R.cumsum(); return (q.cummax()-q).max()
def tst(x): s=x.groupby(x.t.dt.floor('D')).R.sum(); return s.sum()/np.sqrt((s**2).sum())
def stk(x): z=(x.sort_values('t').R<=0).astype(int); return int(z.groupby((z!=z.shift()).cumsum()).sum().max())
b=flow(); cl=[]
for _,r in b.iterrows():
    t=ix0.get_loc(r.t); x3=a3(w,r.j,t,r.d); x30=a30(w,r.j,t,r.d); cl.append('雙順' if not(x3 or x30) else '雙逆' if (x3 and x30) else '混合')
b['cl']=cl; print('現行流程',b.t.min().date(),'~',b.t.max().date(),'n',len(b),'mean',round(b.R.mean(),3),'t',round(tst(b),2),'total',round(b.R.sum(),1),'dd',round(dd(b),1),'streak',stk(b),'win',round((b.R>0).mean(),3))
print(b.groupby('cl').R.agg(['size','mean','sum']).round(3).to_string()); print(b.groupby([b.t.dt.year,'cl']).R.agg(['size','mean','sum']).round(2).to_string())
m=(b.cl=='雙順').values; x=b.R.values; day=b.t.dt.floor('D').values
z=np.where(m,(x-x[m].mean())/m.sum(),-(x-x[~m].mean())/(~m).sum()); s=pd.Series(z).groupby(day).sum(); print('H1 雙順-其餘 差',round(x[m].mean()-x[~m].mean(),3),'t',round((x[m].mean()-x[~m].mean())/np.sqrt((s**2).sum()),2))
f2=flow(skip=both); print('雙順流程 n',len(f2),'mean',round(f2.R.mean(),3),'t',round(tst(f2),2),'total',round(f2.R.sum(),1),'dd',round(dd(f2),1),'streak',stk(f2),'win',round((f2.R>0).mean(),3)); print(f2.groupby(f2.t.dt.year).R.agg(['size','mean','sum']).round(2).T.to_string())
for nm,sk in(('只過濾30天',lambda w,j,t,d:a30(w,j,t,d)),('只過濾3天',lambda w,j,t,d:a3(w,j,t,d))):
    y=flow(skip=sk); print(nm,'n',len(y),'mean',round(y.R.mean(),3),'total',round(y.R.sum(),1),'dd',round(dd(y),1))
g=np.random.default_rng(5); days=pd.date_range('2017-08-17','2020-01-02',tz='UTC'); dl=lambda x:x.groupby(x.t.dt.floor('D')).R.sum().reindex(days).fillna(0)
z=(dl(f2)-dl(b)).values; mm=len(z)//10; zz=z[:mm*10].reshape(mm,10).sum(1); print('H2 總R差',round(z.sum(),1),'CI',np.quantile(zz[g.integers(0,mm,(4000,mm))].sum(1),[.025,.975]).round(0))
rs=[]; keep=len(f2)/len(b)
for i in range(300): rs.append(b.R[g.random(len(b))<keep].sum())
print('隨機留同比例單的總R 平均',round(np.mean(rs),1),'95%',round(np.quantile(rs,.95),1),'雙順(事後分類)總R',round(b.R[m].sum(),1),'p',np.mean(np.array(rs)>=b.R[m].sum()))
