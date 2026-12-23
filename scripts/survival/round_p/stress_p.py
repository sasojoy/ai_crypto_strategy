"""Cost stress for round N's 2x EV result (descriptive, after the verdict): same finalists, same test drops, slippage x2 and x3."""
import numpy as np, json, sys
sys.path.insert(0,'/home/user/sc/o'); from run_m import *
A=load_all(); A['elig']=A['elig'].copy(); A['elig'][:,2:]=False; base=A['slip'].copy(); out={}
for mult in (1,2,3):
    A['slip']=base*mult; ys=[]
    for Y in range(2021,2027):
        R=json.load(open(f'/home/user/sc/r/wf_ev2x_{Y}.json')); st=np.array(R['test_starts'])
        ys.append(float(np.mean([ev(run(A,np.array(f['g']),st,10000.0)).mean() for f in R['finalists']])))
    out[mult]=dict(by_year=[round(y) for y in ys],mean=round(float(np.mean(ys))))
    print('slippage x',mult,out[mult],flush=True)
json.dump(out,open('/home/user/sc/r/stress_p.json','w'))
