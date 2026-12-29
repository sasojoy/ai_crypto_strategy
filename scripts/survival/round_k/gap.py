"""Where does the gap to the 25% no-skill ceiling go? (Optional stopping: with zero edge and zero cost, P(reach 4x before ruin)<=1/4.)
Round D finalists, each year's test drops: real costs vs zero fees/slippage/funding, own direction vs coin-flip direction."""
import numpy as np, json, sys
sys.path.insert(0,'/home/user/sc/k'); import run_nc as R
A=R.load_all(); A0=dict(A); A0['slip']=np.zeros_like(A['slip']); A0['F']=np.zeros_like(A['F'])
sys.path.insert(0,'/home/user/sc/d')
import importlib; import run_d as RD
out={}
for Y in range(2021,2027):
    W=json.load(open(f'/home/user/sc/d/wf_surv4x_{Y}.json')); st=np.array(W['test_starts'])
    res={'real':[],'real_flip':[],'nocost':[],'nocost_flip':[],'timeup_nocost_flip':[]}
    for f in W['finalists']:
        g=np.array(f['g']); fg=g.copy(); fg[11]=1
        res['real'].append((RD.run(A,g,st,20000.0)[0]==1).mean())
        res['real_flip'].append(np.mean([(RD.run(A,fg,st,20000.0,seeds=np.arange(len(st))*17+k*104729)[0]==1).mean() for k in range(5)]))
        res['nocost'].append((R.run(A0,g,st,20000.0)[0]==1).mean())
        r=[R.run(A0,fg,st,20000.0,seeds=np.arange(len(st))*17+k*104729)[0] for k in range(5)]
        res['nocost_flip'].append(np.mean([(x==1).mean() for x in r])); res['timeup_nocost_flip'].append(np.mean([(x==0).mean() for x in r]))
    out[Y]={k:round(float(np.mean(v)),4) for k,v in res.items()}; print(Y,out[Y],flush=True)
print('mean',{k:round(np.mean([out[y][k] for y in out]),4) for k in out[2021]})
json.dump(out,open('gap.json','w'),indent=1)
