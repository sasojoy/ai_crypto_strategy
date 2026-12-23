import os,sys,pickle
HD=os.path.dirname(os.path.abspath(__file__))
src=open(HD+'/a4.py',encoding='utf-8').read().split("rep('base',base)")[0]
src=src.replace("rows.append((w['ix'][p['t']],j,d,","rows.append((w['ix'][p['t']],w['ix'][t],p['r'],j,d,").replace("columns='t j d R'.split()","columns='t end r j d R'.split()")
import warnings; warnings.simplefilter("ignore"); exec(src); RNG=g
for w in W:
    C=w['A']['C']; nb=288; xx=np.arange(nb)-(nb-1)/2
    w['s3']=np.column_stack([np.r_[np.full(nb,np.nan),np.convolve(C[:,j],xx[::-1],'valid')[:-1]] for j in(0,1)])
a3=lambda w,j,t,d:d*w['s3'][t,j]<0; a30=lambda w,j,t,d:d*w['X']['ret30d'][t,j]<0
both=lambda w,j,t,d:a3(w,j,t,d) or a30(w,j,t,d)
def stk(x): z=(x.sort_values('t').R<=0).astype(int); return int(z.groupby((z!=z.shift()).cumsum()).sum().max())
def mark(x):
    x=x.sort_values('t').reset_index(drop=True); ov=np.zeros(len(x),bool); same=np.zeros(len(x),bool); first=np.zeros(len(x),bool)
    for i,r in x.iterrows():
        o=x[(x.j!=r.j)&(x.t<=r.t)&(x.end>r.t)]
        if len(o): ov[i]=True; same[i]=(o.d.iloc[-1]==r.d)
        o2=x[(x.j!=r.j)&(x.t>r.t)&(x.t<r.end)&(x.d==r.d)]; first[i]=len(o2)>0 and not ov[i]
    x['ov']=ov; x['same']=same&ov; x['lead']=first; return x
def line(lab,x,wt=None):
    x=x.copy(); 
    if wt is not None: x['R']=x.R*wt
    out=[]
    for m in(x.t.dt.year<2025,x.t.dt.year>=2025):
        g=x[m]; mo=g.groupby(g.t.dt.to_period('M')).R.sum(); out.append(f"n {int((g.R!=0).sum()):4d} tot {g.R.sum():+6.1f} dd {dd(g):5.1f} tot/dd {g.R.sum()/dd(g):4.1f} worstM {mo.min():+5.1f} negM {(mo<0).mean():.2f}")
    print(f"{lab:30s} | "+" | ".join(out)+f" | streak {stk(x[x.R!=0])}")
for nm,sk in(('現行進場',None),('雙順進場',both)):
    x=mark(flow(skip=sk)); print('\n=====',nm,len(x))
    for lab,m in(('2020-24',x.t.dt.year<2025),('2025+',x.t.dt.year>=2025)):
        g=x[m]; print(lab,'單獨',len(g[~g.ov]),round(g[~g.ov].R.mean(),3),'| 另一幣已持倉同向(後到)',g.same.sum(),round(g[g.same].R.mean(),3),'| 另一幣已持倉反向',(g.ov&~g.same).sum(),round(g[g.ov&~g.same].R.mean(),3),'| 先到且之後另一幣跟上',g.lead.sum(),round(g[g.lead].R.mean(),3))
    # pair correlation: same-direction overlap pairs
    pr=[]
    for i,r in x[x.same].iterrows():
        o=x[(x.j!=r.j)&(x.t<=r.t)&(x.end>r.t)].iloc[-1]; pr.append((o.R,r.R,r.t))
    pr=pd.DataFrame(pr,columns=['a','b','t']); print('同向重疊配對數',len(pr),'兩筆R相關',round(pr.a.corr(pr.b),2),'兩筆都虧',round(((pr.a<=0)&(pr.b<=0)).mean(),2),'兩筆都賺',round(((pr.a>0)&(pr.b>0)).mean(),2),'一賺一虧',round(((pr.a>0)!=(pr.b>0)).mean(),2))
    same15=pr[[abs((x[(x.j!=0)].t-0).size)>=0 for _ in range(len(pr))]] if False else None
    line('兩個都做(現況)',x)
    line('後到的同向單不做',x,np.where(x.same,0,1.))
    line('後到的同向單減半',x,np.where(x.same,.5,1.))
    line('重疊的兩筆都減半',x,np.where(x.same|x.lead,.5,1.))
    line('任何重疊(含反向)後到不做',x,np.where(x.ov,0,1.))
    line('只做BTC',x,np.where(x.j==0,1.,0)); line('只做ETH',x,np.where(x.j==1,1.,0))
    # equal-risk comparison: scale so that avg risk same -> report tot/dd
    g=RNG; z=daily(x)-daily(x.assign(R=x.R*np.where(x.same,0,1.))); print('後到同向單的總貢獻 2020-24 / 2025+',round(z[days.year<2025].sum(),1),round(z[days.year>=2025].sum(),1),'CI',boot(z))
    pickle.dump(x,open(HD+f"/c_{'both' if sk else 'base'}.pkl",'wb'))
