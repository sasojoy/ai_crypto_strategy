"""Freeze forward-test traders with round D's procedure unchanged: breed on 2018-01-01..2026-01-01, select on 2026-01-01..2026-12-18.
Same code path as wf.py with Y=2027, minus the test step (the test is the live forward period). Usage: python3 freeze.py {surv4x|ev2x}"""
import numpy as np, json, sys
sys.path.insert(0,'/home/user/sc/d')
from run_d import *
OBJ=sys.argv[1]; Y=2027; TGT=20000.0 if OBJ=='surv4x' else 10000.0
A=load_all(); rng=np.random.default_rng(Y*10+(0 if OBJ=='surv4x' else 1))
TR=('2018-01-01','2026-01-01'); SE=('2026-01-01','2026-12-18')
src=open('/home/user/sc/d/wf.py').read()
body=src[src.index('def score'):src.index('# test (year Y read only here)')]
exec(body)
json.dump(dict(obj=OBJ,train=TR,select=SE,finalists=fin,cands=rows),open(f'frozen_{OBJ}.json','w'),default=float)
print(OBJ,[(f['fam'],f['g'],round(f['se'],4)) for f in fin],flush=True)
