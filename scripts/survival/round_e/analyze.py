"""Round E verdict (pre-registered). Traders dropped 2021-01-01 .. 2026-12-07.
H_E1: learning-lineage survival - non-learning-lineage survival > 0. H_E2: learning survival - coin-flip-direction twin > 0.
10-day block bootstrap (10,000), one-sided, Holm over 2. PASS = p_holm < 0.05 and >= 4 of 6 years positive."""
import numpy as np, json, pandas as pd, sys
sys.path.insert(0,'/home/user/sc/e')
from engine_e import theta_of
L=json.load(open('lineage.json')); T0=L['T0']; tr=L['traders']
def year(b): return pd.Timestamp(T0*10**6+b*900*10**9).year
s=np.array([x['st']==1 for x in tr],float); s0=np.array([x['st0']==1 for x in tr],float); fl=np.array([x['flip'] for x in tr])
st=np.array([x['start'] for x in tr]); yr=np.array([year(b) for b in st]); m=yr>=2021
blk=st//960; rng=np.random.default_rng(1); res={}
for name,d in (('H_E1_learn_vs_nolearn',s-s0),('H_E2_learn_vs_flip',s-fl)):
    dd=d[m]; bb=blk[m]; ub=np.unique(bb); idx={b:np.where(bb==b)[0] for b in ub}; obs=dd.mean(); bm=[]
    for _ in range(10000): bm.append(dd[np.concatenate([idx[b] for b in rng.choice(ub,len(ub))])].mean())
    bm=np.array(bm); res[name]=dict(mean=float(obs),p=float(((bm-obs)>=obs).mean()),ci=np.percentile(bm,[2.5,97.5]).tolist(),
        by_year={int(y):float(d[yr==y].mean()) for y in range(2021,2027)})
k=sorted(res,key=lambda n:res[n]['p']); res[k[0]]['p_holm']=min(1,2*res[k[0]]['p']); res[k[1]]['p_holm']=max(res[k[0]]['p_holm'],res[k[1]]['p'])
for n,v in res.items(): v['years_pos']=sum(x>0 for x in v['by_year'].values()); v['verdict']='PASS' if v['p_holm']<0.05 and v['years_pos']>=4 else 'NOT HELD'
# descriptive
eq=np.array([x['eq'] for x in tr]); eq0=np.array([x['eq0'] for x in tr]); stt=np.array([x['st'] for x in tr])
desc={int(y):dict(n=int((yr==y).sum()),surv=float(s[yr==y].mean()),surv_nolearn=float(s0[yr==y].mean()),surv_flip=float(fl[yr==y].mean()),
      liq=float((stt[yr==y]==-2).mean()),timeout=float((stt[yr==y]==0).mean()),mean_eq=float(np.where(stt[yr==y]<0,0,eq[yr==y]).mean())) for y in range(2018,2027)}
mus=[(x['start'],theta_of(np.array(x['mu']))) for x in tr if x['mu'] is not None]
names=['thr','slm','tpR','goal','base_risk','bold','lockin','rho','K','hold_log','lim_off','use_lim','breakeven']
evo={str(year(b)):dict(zip(names,[round(float(v),3) for v in th[22:]]),w_up=dict(zip(L['fam'],[round(float(v),2) for v in th[:11]])),w_dn=dict(zip(L['fam'],[round(float(v),2) for v in th[11:22]]))) for b,th in mus[::max(1,len(mus)//9)]}
json.dump(dict(tests=res,by_year=desc,learned=evo),open('round_e_result.json','w'),indent=1)
for n,v in res.items(): print(n,json.dumps(v))
for y,v in desc.items(): print(y,{a:round(b,3) for a,b in v.items()})
for y,v in evo.items(): print(y,v)
