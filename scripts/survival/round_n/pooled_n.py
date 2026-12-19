"""Round N verdict (pre-registered): ev2x procedure mean ending equity - 5000, 2021-2026 pooled, 10-day block bootstrap, one-sided.
PASS if p < 0.05 and >= 4 of 6 years positive. Also reported: difference vs round M on the same drops (descriptive)."""
import numpy as np, json, sys
sys.path.insert(0,'/home/user/sc/d'); from run_d import load_all, bar_of
A=load_all(); rng=np.random.default_rng(1)
d=[];dm=[];blk=[];yr=[]
for Y in range(2021,2027):
    N=json.load(open(f'/home/user/sc/p/wf_ev2x_{Y}.json')); M=json.load(open(f'/home/user/sc/o/wf_ev2x_{Y}.json')); assert N['test_starts']==M['test_starts']
    P=np.array(N['proc']); st=np.array(N['test_starts']); d+=list(P-5000.0); dm+=list(P-np.array(M['proc']))
    blk+=list(Y*100+(st-bar_of(A,f'{Y}-01-01'))//960); yr+=[Y]*len(P)
d=np.array(d);dm=np.array(dm);blk=np.array(blk);yr=np.array(yr);ub=np.unique(blk);idx={b:np.where(blk==b)[0] for b in ub}
bm=np.array([d[np.concatenate([idx[b] for b in rng.choice(ub,len(ub))])].mean() for _ in range(10000)])
out=dict(mean_minus_5000=float(d.mean()),p=float(((bm-d.mean())>=d.mean()).mean()),ci=np.percentile(bm,[2.5,97.5]).tolist(),
         by_year={int(Y):float(d[yr==Y].mean()) for Y in range(2021,2027)},vs_round_M=float(dm.mean()))
out['years_positive']=sum(v>0 for v in out['by_year'].values()); out['verdict']='PASS' if out['p']<0.05 and out['years_positive']>=4 else 'NOT HELD'
print(json.dumps(out)); json.dump(out,open('/home/user/sc/p/pooled_n_result.json','w'),indent=1)
