"""Round C pooled verdict over 2021-2026 (pre-registered)."""
import numpy as np, json, sys
sys.path.insert(0,'/home/user/sc/c')
from run_c import load_all, bar_of
A=load_all(); rng=np.random.default_rng(1); out={}
for OBJ in ('surv4x','ev2x'):
    d=[];blk=[];yr=[]
    for Y in range(2021,2027):
        R=json.load(open(f'wf_{OBJ}_{Y}.json')); P=np.array(R['proc']); TW=np.array(R['twin']); st=np.array(R['test_starts'])
        x=P-TW if OBJ=='surv4x' else P-5000.0
        d+=list(x); blk+=list(Y*100+(st-bar_of(A,f'{Y}-01-01'))//960); yr+=[Y]*len(x)
    d=np.array(d); blk=np.array(blk); yr=np.array(yr)
    def bp(m):
        dd=d[m]; bb=blk[m]; ub=np.unique(bb); idx={b:np.where(bb==b)[0] for b in ub}; obs=dd.mean(); bm=[]
        for _ in range(10000): bm.append(dd[np.concatenate([idx[b] for b in rng.choice(ub,len(ub))])].mean())
        bm=np.array(bm); return obs,float(((bm-obs)>=obs).mean()),np.percentile(bm,[2.5,97.5]).tolist()
    obs,p,ci=bp(np.ones(len(d),bool)); obs5,p5,ci5=bp(yr<2026)
    out[OBJ]=dict(mean=obs,p=p,ci=ci,by_year={int(Y):float(d[yr==Y].mean()) for Y in range(2021,2027)},excl2026=dict(mean=obs5,p=p5,ci=ci5))
ps=sorted(out,key=lambda k:out[k]['p'])
out[ps[0]]['p_holm']=min(1,2*out[ps[0]]['p']); out[ps[1]]['p_holm']=max(out[ps[0]]['p_holm'],out[ps[1]]['p'])
for k,v in out.items():
    v['years_positive']=sum(x>0 for x in v['by_year'].values()); v['verdict']='PASS' if v['p_holm']<0.05 and v['years_positive']>=4 else 'NOT HELD'
    print(k,json.dumps(v))
json.dump(out,open('pooled_result.json','w'),indent=1)
