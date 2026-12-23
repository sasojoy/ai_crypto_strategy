# E2S 的對照（描述用，看完 g2 才做）：空側賺的是「多空比擁擠」還是「這幾年山寨本來就在跌」？
# (1) 同一批幣、任意日做空 5 天的平均（扣同樣成本與資金費）。(2) 安慰劑：每個幣的訊號日整串平移隨機天數（保留次數與群聚），500 次。
import os,numpy as np,pandas as pd,warnings; warnings.simplefilter('ignore')
HD=os.path.dirname(os.path.abspath(__file__)); g=np.random.default_rng(7)
z=np.load(os.path.join(HD,'other48.npz')); sy=[str(s) for s in z['syms']]; C=z['C'].astype(float); T=C.shape[0]//96*96; nd=T//96; day=pd.date_range('2020-01-01',periods=nd,freq='D')
px=pd.DataFrame(C[:T].reshape(nd,96,-1)[:,95,:],index=day,columns=sy); fd=pd.DataFrame(z['F'][:T].astype(float).reshape(nd,96,-1).sum(1),index=day,columns=sy)
lo=day.get_loc(pd.Timestamp('2022-01-30')); R={}; SIG={}
for s in sy[2:]:
    lp=np.log(px[s].values); f=np.nan_to_num(fd[s].values); cf=np.cumsum(f); r=np.full(nd,np.nan); r[:-5]=-(lp[5:]-lp[:-5])+(cf[5:]-cf[:-5])-0.0014; R[s]=r   # 做空 5 天淨報酬
    m=pd.read_csv(os.path.join(HD,'g_metrics',s+'.csv'),parse_dates=['day']).set_index('day')['count_long_short_ratio'].astype(float); m=np.log(m[m>0]).reindex(day)
    SIG[s]=((m-m.rolling(90,min_periods=60).mean())/m.rolling(90,min_periods=60).std()>1).values
def run(shift=None):
    out=[]
    for s in sy[2:]:
        sg=SIG[s]; r=R[s]
        if shift is not None: k=int(g.integers(30,nd-lo-30)); a=sg[lo:]; sg=np.r_[sg[:lo],np.roll(a,k)]
        t=lo; 
        while t<nd-5:
            if sg[t] and np.isfinite(r[t]): out.append((t,r[t])); t+=5
            else: t+=1
    return pd.DataFrame(out,columns=['t','r'])
x=run(); yr=day.year.values; x['y']=yr[x.t]; allr=pd.DataFrame({s:R[s][lo:] for s in sy[2:]},index=day[lo:])
print('E2S 重現 筆數',len(x),'每筆bp',round(x.r.mean()*1e4,1)); base=allr.stack(); print('任意日做空 5 天 每筆bp',round(base.mean()*1e4,1),'逐年',(allr.groupby(allr.index.year).apply(lambda d:d.stack().mean())*1e4).round(0).to_dict())
print('E2S 逐年bp',(x.groupby('y').r.mean()*1e4).round(0).to_dict()); 
pl=[]; py=[]
for i in range(500): q=run(1); pl.append(q.r.mean()); py.append(q.groupby(yr[q.t]).r.mean())
pl=np.array(pl); py=pd.DataFrame(py)
print('安慰劑 每筆bp 平均',round(pl.mean()*1e4,1),'95%',round(np.quantile(pl,.95)*1e4,1),'最大',round(pl.max()*1e4,1),'→ 實際超出安慰劑',round((x.r.mean()-pl.mean())*1e4,1),'bp, p',(pl>=x.r.mean()).mean())
print('安慰劑逐年bp 平均',(py.mean()*1e4).round(0).to_dict()); print('逐年 實際-安慰劑 bp',((x.groupby('y').r.mean()-py.mean())*1e4).round(0).to_dict(),'逐年 p',{y:round(float((py[y]>=x[x.y==y].r.mean()).mean()),3) for y in py.columns})
