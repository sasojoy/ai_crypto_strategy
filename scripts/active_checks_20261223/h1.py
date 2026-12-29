# K1 在 98 幣上的細部（描述用，不是檢定）：回撤何時發生、各季、價差與資金費拆解、每邊幣數、集中度。
import os,warnings; warnings.simplefilter('ignore')
HD=os.path.dirname(os.path.abspath(__file__)); src=open(HD+'/f1.py',encoding='utf-8').read().split("PV={}; sy5")[0]; exec(src)
sy5,px5,fd5,h5=P50; sy4,px4,fd4,h4=O48; o48=sy4[2:]; al=sy5+o48; px=pd.concat([px5,px4[o48]],axis=1); fd=pd.concat([fd5,fd4[o48]],axis=1)
def k1d(cols,frac=.2):
    out=[]; wold=pd.Series(0.,index=cols); cnt={}
    for s in sundays(px):
        if s<px.index[7]: continue
        e=s+pd.Timedelta(days=7); f7=fd.loc[s-pd.Timedelta(days=6):s,cols]; sc=f7.mean()[f7.notna().sum()>=5]
        ok=[c for c in sc.index if np.isfinite(px.at[s,c]) and np.isfinite(px.at[e,c])]; sc=sc[ok].sort_values(); n=int(round(len(sc)*frac))
        if n<2: continue
        w=pd.Series(0.,index=cols); w[sc.index[:n]]=.5/n; w[sc.index[-n:]]=-.5/n
        ret=(px.loc[e,cols]/px.loc[s,cols]-1).fillna(0); fs=fd.loc[s+pd.Timedelta(days=1):e,cols].sum()
        for c in sc.index[-n:]: cnt[c]=cnt.get(c,0)+1
        out.append((s,(w*ret).sum(),-(w*fs).sum(),-0.0007*(w-wold).abs().sum(),n,(w-wold).abs().sum(),(w[w>0]*ret[w>0]).sum(),(w[w<0]*ret[w<0]).sum())); wold=w
    return pd.DataFrame(out,columns=['s','price','fund','cost','n','turn','long','short']).set_index('s'),cnt
d,cnt=k1d(al); d['net']=d.price+d.fund+d.cost; eq=(1+d.net).cumprod(); dd=1-eq/eq.cummax(); t=dd.idxmax(); pk=eq[:t].idxmax()
print('98幣 每邊幣數 中位',d.n.median(),'2026',d.n[d.index.year==2026].median(),'每週換手',round(d.turn.mean(),2))
print('最大回撤',round(dd.max()*100,1),'% 高點',pk.date(),'低點',t.date(),'| 2024 起最大回撤',round((1-eq[eq.index.year>=2024]/eq[eq.index.year>=2024].cummax()).max()*100,1),'%')
print('逐年% 價差/資金費/成本/淨'); print((d.groupby(d.index.year)[['price','fund','cost','net','long','short']].sum()*100).round(1).to_string())
q=d[d.index.year>=2025]; print('2025+ 各季淨%',(q.groupby(q.index.to_period('Q')).net.sum()*100).round(1).to_dict())
print('最差 5 週%',(d.net.nsmallest(5)*100).round(1).to_dict()); print('負週比例',round((d.net<0).mean(),2),'週 SD%',round(d.net.std()*100,2))
print('空方最常出現',sorted(cnt.items(),key=lambda kv:-kv[1])[:8],'總週數',len(d))
for fr in(.1,.3): x,_=k1d(al,fr); n=x.price+x.fund+x.cost; print('每邊',fr,'年化%',round(n.mean()*5200,1),'Sharpe',round(n.mean()/n.std()*52**.5,2),'2026%',round(n[n.index.year==2026].sum()*100,1))
