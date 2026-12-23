# K1 在 158 幣（養蠱 50 + other48 + third60）合併的描述（不是檢定；看「幣池放大」後的樣子）。
import os,warnings; warnings.simplefilter('ignore')
HD=os.path.dirname(os.path.abspath(__file__)); src=open(HD+'/h1.py',encoding='utf-8').read().split("d,cnt=k1d(al)")[0]; exec(src)
T=pd.read_pickle(HD+'/third60.pkl'); k,f=T['k'],T['f']; dd=px.index
p3=k.pivot_table(index='day',columns='sym',values='c').reindex(dd); f3=f.groupby(['day','sym']).rate.sum().unstack().reindex(dd).where(p3.notna())
px=pd.concat([px,p3],axis=1); fd=pd.concat([fd,f3],axis=1); al=list(px.columns)
for lab,cols in(('158幣',al),('98幣',al[:98])):
    d,_=k1d(cols); d['net']=d.price+d.fund+d.cost; eq=(1+d.net).cumprod(); e24=eq[eq.index.year>=2024]
    print(lab,'年化%',round(d.net.mean()*5200,1),'Sharpe',round(d.net.mean()/d.net.std()*52**.5,2),'回撤%',round((1-eq/eq.cummax()).max()*100,1),'2024起回撤%',round((1-e24/e24.cummax()).max()*100,1),'每邊幣數(2026)',d.n[d.index.year==2026].median())
    print((d.groupby(d.index.year)[['price','fund','cost','net']].sum()*100).round(1).T.to_string())
    q=d[d.index.year>=2024]; print('  2024+ Sharpe',round(q.net.mean()/q.net.std()*52**.5,2),'負週',round((q.net<0).mean(),2),'最差週%',round(q.net.min()*100,1),'各季%',(q.groupby(q.index.to_period('Q')).net.sum()*100).round(1).to_dict())
