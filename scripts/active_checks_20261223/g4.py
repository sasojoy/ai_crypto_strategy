# 更正 g3 的安慰劑：g3 每個幣各自平移，打散了「很多幣同一天一起出訊號」的群聚，虛無分布太窄。這裡所有幣平移同一個天數（保留群聚），2,000 次。
# 並拆解：E2S 的超額來自「挑對幣」（同期比其他幣跌更多）還是「挑對時間」（訊號多的日子整個山寨之後都跌）。
import os,numpy as np,pandas as pd,warnings; warnings.simplefilter('ignore')
HD=os.path.dirname(os.path.abspath(__file__)); src=open(HD+'/g3.py',encoding='utf-8').read().split("x=run(); yr=")[0]; exec(src)
def runk(k):
    out=[]
    for s in sy[2:]:
        sg=SIG[s]; r=R[s]
        if k: sg=np.r_[sg[:lo],np.roll(sg[lo:],k)]
        t=lo
        while t<nd-5:
            if sg[t] and np.isfinite(r[t]): out.append((t,r[t])); t+=5
            else: t+=1
    return pd.DataFrame(out,columns=['t','r'])
x=runk(0); yr=day.year.values; bm=np.nanmean(np.column_stack([R[s] for s in sy[2:]]),1)
print('實際 每筆bp',round(x.r.mean()*1e4,1),'= 挑幣(同期超額)',round((x.r-bm[x.t]).mean()*1e4,1),'+ 挑時間(訊號日的幣池平均)',round(bm[x.t].mean()*1e4,1),'；幣池任意日平均',round(np.nanmean(bm[lo:])*1e4,1))
n=pd.Series(1,index=x.t).groupby(level=0).sum().reindex(range(lo,nd-5)).fillna(0); print('每天訊號數與之後 5 天幣池做空報酬的相關',round(np.corrcoef(n.values,np.nan_to_num(bm[lo:nd-5]))[0,1],3),'訊號數>=5 的天數比例',round((n>=5).mean(),2))
ks=g.integers(30,nd-lo-30,2000); pl=[]; py=[]
for k in ks: q=runk(int(k)); pl.append(q.r.mean()); py.append(q.groupby(yr[q.t]).r.mean())
pl=np.array(pl); py=pd.DataFrame(py); real=x.groupby(yr[x.t]).r.mean()
print('共同平移安慰劑 每筆bp 平均',round(pl.mean()*1e4,1),'SD',round(pl.std()*1e4,1),'95%',round(np.quantile(pl,.95)*1e4,1),'→ 實際',round(x.r.mean()*1e4,1),'p',round((pl>=x.r.mean()).mean(),4))
print('逐年 實際-安慰劑平均 bp',((real-py.mean())*1e4).round(0).to_dict(),'逐年 p',{y:round(float((py[y]>=real[y]).mean()),3) for y in py.columns})
