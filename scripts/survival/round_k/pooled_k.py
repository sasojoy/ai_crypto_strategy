"""Round K pooled verdict over 2021-2026 (pre-registered). H_H1 as round D (surv4x: proc - coin-flip twin; ev2x: proc - 5000).
H_H2: round K procedure - round D procedure on the same test drops (same draw_starts seed). Holm within each hypothesis pair."""
import numpy as np, json, sys
sys.path.insert(0,'/home/user/sc/d')
from run_d import load_all, bar_of
A=load_all(); rng=np.random.default_rng(1); out={}
def bp(d,blk):
    ub=np.unique(blk); idx={b:np.where(blk==b)[0] for b in ub}; obs=d.mean(); bm=[]
    for _ in range(10000): bm.append(d[np.concatenate([idx[b] for b in rng.choice(ub,len(ub))])].mean())
    bm=np.array(bm); return float(obs),float(((bm-obs)>=obs).mean()),np.percentile(bm,[2.5,97.5]).tolist()
for OBJ in ('surv4x','ev2x'):
    d1=[];d2=[];blk=[];yr=[]
    for Y in range(2021,2027):
        H=json.load(open(f'/home/user/sc/l/wf_{OBJ}_{Y}.json')); D=json.load(open(f'/home/user/sc/d/wf_{OBJ}_{Y}.json'))
        assert H['test_starts']==D['test_starts']
        P=np.array(H['proc']); TW=np.array(H['twin']); PD=np.array(D['proc']); st=np.array(H['test_starts'])
        d1+=list(P-TW if OBJ=='surv4x' else P-5000.0); d2+=list(P-PD)
        blk+=list(Y*100+(st-bar_of(A,f'{Y}-01-01'))//960); yr+=[Y]*len(P)
    d1=np.array(d1); d2=np.array(d2); blk=np.array(blk); yr=np.array(yr)
    for nm,d in (('H1',d1),('H2',d2)):
        m,p,ci=bp(d,blk); out[f'{OBJ}_{nm}']=dict(mean=m,p=p,ci=ci,by_year={int(Y):float(d[yr==Y].mean()) for Y in range(2021,2027)})
for nm in ('H1','H2'):
    ks=sorted([k for k in out if k.endswith(nm)],key=lambda k:out[k]['p'])
    out[ks[0]]['p_holm']=min(1,2*out[ks[0]]['p']); out[ks[1]]['p_holm']=max(out[ks[0]]['p_holm'],out[ks[1]]['p'])
for k,v in out.items():
    v['years_positive']=sum(x>0 for x in v['by_year'].values()); v['verdict']='PASS' if v['p_holm']<0.05 and v['years_positive']>=4 else 'NOT HELD'
    print(k,json.dumps(v))
json.dump(out,open('/home/user/sc/l/pooled_k_result.json','w'),indent=1)
