import numpy as np,pandas as pd,warnings; warnings.simplefilter('ignore')
r=pd.read_pickle('surv_other48.pkl'); z=np.load('other48.npz'); F=pd.Series(z['F'][:,0].astype(float)); C=pd.Series(z['C'][:,0].astype(float))
ann=(F.rolling(2880).sum()*365/30).values; lr=np.log(C).diff(); v7=lr.rolling(672).std(); vr=(v7/v7.rolling(96*365,min_periods=96*180).median()).values
r['gate']=ann[r.d*96-1]>0.10; r['ann']=ann[r.d*96-1]; r['vr']=vr[r.d*96-1]
g_=np.random.default_rng(3)
def t(x,k):
    a=x.groupby('d')[k].mean(); b=x.groupby('d')['tw_'+k].mean(); zz=(a-b).values; nb=max(len(zz)//10,1); blk=zz[:nb*10].reshape(nb,10).mean(1); bs=blk[g_.integers(0,nb,(5000,nb))].mean(1)
    return f"天數 {len(a):4d} 本尊 {a.mean():8.3f} 分身 {b.mean():8.3f} 差 {zz.mean():+8.3f} 90%CI [{np.quantile(bs,.05):+.3f},{np.quantile(bs,.95):+.3f}]"
x4=r[r.obj.isin(['surv4x','surv4x_L'])]; x2=r[r.obj.isin(['ev2x','ev2x_N'])]
print('費率閘門開的天數比例 逐年',r.drop_duplicates('d').groupby('y').gate.mean().round(2).to_dict())
for lab,m in(('費率>10% (狂熱)',lambda x:x.gate),('費率<=10%',lambda x:~x.gate),('費率<=10% 且2025+',lambda x:~x.gate&(x.y>=2025)),('費率>10% 且2025+',lambda x:x.gate&(x.y>=2025)),('費率<=10% 且2021-24',lambda x:~x.gate&(x.y<2025)),('費率>10% 且2021-24',lambda x:x.gate&(x.y<2025)),('波動高於一年中位',lambda x:x.vr>1),('波動低於一年中位',lambda x:x.vr<=1)):
    print(lab); print('  4倍 存活率',t(x4[m(x4)],'surv')); print('  2倍 資金  ',t(x2[m(x2)],'eq'))
