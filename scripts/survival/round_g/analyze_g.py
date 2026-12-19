"""Round G verdict (same rules as round F; H_G1 vs coin-flip-direction twin, H_G2 vs round F on the same drops; also EV).
Round F verdict (pre-registered). Traders dropped 2021-01-01 .. 2026-12-07.
H_F1: round-F survival - its coin-flip-direction twin > 0 (direction learned from notes).
H_F2: round-F survival - round-E survival on the same drop > 0. 10-day block bootstrap, one-sided, Holm over 2,
PASS = p_holm < 0.05 and >= 4 of 6 years positive."""
import numpy as np, json, pandas as pd
F=json.load(open('lineage_g.json')); E=json.load(open('/home/user/sc/f/lineage_f.json')); T0=F['T0']
tf=F['traders']; te=E['traders']; assert [x['start'] for x in tf]==[x['start'] for x in te]
s=np.array([x['st']==1 for x in tf],float); fl=np.array([x['flip'] for x in tf]); se=np.array([x['st']==1 for x in te],float)
st=np.array([x['start'] for x in tf]); yr=np.array([pd.Timestamp(T0*10**6+b*900*10**9).year for b in st]); m=yr>=2021; blk=st//960
rng=np.random.default_rng(1); res={}
for name,d in (('H_G1_vs_flip',s-fl),('H_G2_vs_roundF',s-se)):
    dd=d[m]; bb=blk[m]; ub=np.unique(bb); idx={b:np.where(bb==b)[0] for b in ub}; obs=dd.mean(); bm=[]
    for _ in range(10000): bm.append(dd[np.concatenate([idx[b] for b in rng.choice(ub,len(ub))])].mean())
    bm=np.array(bm); res[name]=dict(mean=float(obs),p=float(((bm-obs)>=obs).mean()),ci=np.percentile(bm,[2.5,97.5]).tolist(),by_year={int(y):float(d[yr==y].mean()) for y in range(2021,2027)})
k=sorted(res,key=lambda n:res[n]['p']); res[k[0]]['p_holm']=min(1,2*res[k[0]]['p']); res[k[1]]['p_holm']=max(res[k[0]]['p_holm'],res[k[1]]['p'])
for n,v in res.items(): v['years_pos']=sum(x>0 for x in v['by_year'].values()); v['verdict']='PASS' if v['p_holm']<0.05 and v['years_pos']>=4 else 'NOT HELD'
stt=np.array([x['st'] for x in tf]); eq=np.array([x['eq'] for x in tf])
desc={int(y):dict(surv=float(s[yr==y].mean()),flip=float(fl[yr==y].mean()),roundF=float(se[yr==y].mean()),liq=float((stt[yr==y]==-2).mean()),mean_eq=float(np.where(stt[yr==y]<0,0,eq[yr==y]).mean())) for y in range(2018,2027)}
Ws=[(x['start'],x['W']) for x in tf if x['W'] is not None]
lessons={str(pd.Timestamp(T0*10**6+b*900*10**9).year):dict(up=dict(zip(F['fam'],[round(v,2) for v in w[:11]])),down=dict(zip(F['fam'],[round(v,2) for v in w[11:]]))) for b,w in Ws[::max(1,len(Ws)//8)]}
json.dump(dict(tests=res,by_year=desc,lessons=lessons),open('round_g_result.json','w'),indent=1)
for n,v in res.items(): print(n,json.dumps(v))
for y,v in desc.items(): print(y,{a:round(b,3) for a,b in v.items()})
for y,v in lessons.items(): print(y,v)
