# 彙整 m1.py 的結果：每個資料集、每項優化相對現行的差（每日差以 10 天為區塊重抽）。
import os,pickle,numpy as np,pandas as pd,warnings; warnings.simplefilter('ignore')
HD=os.path.dirname(os.path.abspath(__file__)); res=pickle.load(open(HD+'/m1_res.pkl','rb')); g=np.random.default_rng(7)
labs=list(dict.fromkeys(k[0] for k in res)); OPT=[v for v in dict.fromkeys(k[1] for k in res) if v.startswith('O')]
def parts(lab):
    b=res[lab,'現行']
    if '2020' in lab: return [(lab.split(' ')[0]+' 2020-24',pd.Timestamp('2020-01-01',tz='UTC'),pd.Timestamp('2025-01-01',tz='UTC')),(lab.split(' ')[0]+' 2025-26',pd.Timestamp('2025-01-01',tz='UTC'),pd.Timestamp('2027-01-01',tz='UTC'))]
    return [(lab.split('（')[0],b.t.min().floor('D'),b.t.max().ceil('D'))]
def dd(x): q=x.sort_values('t').R.cumsum(); return (q.cummax()-q).max() if len(x) else np.nan
def boot(z):
    m=len(z)//10; z=z[:m*10].reshape(m,10).sum(1); s=z[g.integers(0,m,(4000,m))].sum(1); return np.quantile(s,[.025,.975]),(s<=0).mean()
def tdiff(x,m):
    v=x.R.values; z=np.where(m,(v-v[m].mean())/m.sum(),-(v-v[~m].mean())/(~m).sum()); s=pd.Series(z).groupby(x.t.dt.floor('D').values).sum(); return v[m].mean()-v[~m].mean(),(v[m].mean()-v[~m].mean())/np.sqrt((s**2).sum())
T=[]
for lab in labs:
    for nm,a,b in parts(lab):
        days=pd.date_range(a,b,tz='UTC'); cut=lambda x:x[(x.t>=a)&(x.t<b)]; dl=lambda x:x.groupby(x.t.dt.floor('D')).R.sum().reindex(days).fillna(0).values
        x0=cut(res[lab,'現行']); nc=x0.coin.nunique(); s=x0.groupby(x0.t.dt.floor('D')).R.sum()
        print(f"\n=== {nm}  現行 n {len(x0)} 每筆 {x0.R.mean():+.3f}R (t {s.sum()/np.sqrt((s**2).sum()):.1f}) 總 {x0.R.sum():+.0f}R 回撤 {dd(x0):.0f}R")
        c=x0.groupby('cl').R.agg(['size','mean']); d1,t1=tdiff(x0,(x0.cl=='雙順').values); d2,t2=tdiff(x0,(x0.cl=='雙逆').values)
        print('   依趨勢分類：'+'  '.join(f"{k} {int(r['size'])}筆 {r['mean']:+.2f}R" for k,r in c.iterrows())+f" | 雙順−其餘 {d1:+.2f} (t {t1:.1f}) 雙逆−其餘 {d2:+.2f} (t {t2:.1f})")
        for v in OPT:
            x=cut(res[lab,v]); z=dl(x)-dl(x0); ci,p=boot(z); pc=''
            if nc>2:
                q=(x.groupby('coin').R.sum().reindex(x0.coin.unique()).fillna(0)-x0.groupby('coin').R.sum()); pc=f" 變好的幣 {int((q>0).sum())}/{nc}"
            print(f"   {v:14s} n {len(x):5d} 每筆 {x.R.mean():+.3f} 總 {x.R.sum():+6.0f} 回撤 {dd(x):4.0f} | 差 {z.sum():+6.1f}R CI [{ci[0]:+.0f},{ci[1]:+.0f}] p {p:.3f}{pc}")
            T.append((nm,v,z.sum()/max(abs(x0.R.sum()),1e-9),z.sum(),p,x.R.mean()-x0.R.mean(),dd(x)-dd(x0)))
        # 互相印證
        f=lambda k:cut(res[lab,k]); out=[]
        for k in('10R','RSI退場'):
            ia=dl(f('雙順+'+k))-dl(f('O3 雙順')); ib=dl(f('非雙順+'+k))-dl(f('非雙順')); ca,pa=boot(ia); cb,pb=boot(ib)
            out.append(f"{k}：雙順單裡 {ia.sum():+.1f}R (p {pa:.2f}, {len(f('O3 雙順'))}筆)  非雙順單裡 {ib.sum():+.1f}R (p {pb:.2f}, {len(f('非雙順'))}筆)")
        print('   印證 '+' ｜ '.join(out))
T=pd.DataFrame(T,columns='set opt rel diff p dmean ddd'.split())
print('\n總表：差（R）'); print(T.pivot(index='opt',columns='set',values='diff').round(0).reindex(columns=T.set.unique()).to_string())
print('\n總表：p（差<=0 的比例，越小越支持）'); print(T.pivot(index='opt',columns='set',values='p').round(2).reindex(columns=T.set.unique()).to_string())
print('\n總表：每筆 R 的變化'); print(T.pivot(index='opt',columns='set',values='dmean').round(3).reindex(columns=T.set.unique()).to_string())
print('\n總表：回撤變化（R，負＝變小）'); print(T.pivot(index='opt',columns='set',values='ddd').round(0).reindex(columns=T.set.unique()).to_string())
