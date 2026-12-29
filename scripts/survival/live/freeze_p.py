"""Freeze for forward test: round P procedure, breed 2018-2025, select 2026-01-01..2026-12-18 (no test step).
Round P = round N recipe restricted to BTC and ETH (the two coins with 0.03% slippage instead of 0.10%), three new
breeding seeds (4,5,6). Question: does a cost-robust low-cost-universe version of the 2x EV trader keep a positive EV?
Round N docstring: replication of round M (engine_m.py, endgame coin gene) for the 2x EV objective with three NEW breeding seeds
pooled. Round L docstring: round K with the breeding run three times from different random seeds and the halls of fame pooled
(selection then picks from all three), to cut the luck of a single breeding run. Round D: walk-forward test of the whole breeding procedure. Usage: python3 wf.py {surv4x|ev2x} YEAR
Breed on 2018-01-01..(Y-1)-01-01, select on year Y-1, test on year Y. Nothing from year Y is read before step 4."""
import numpy as np, json, sys
sys.path.insert(0,'/home/user/sc/o')
from run_m import *
OBJ=sys.argv[1]; Y=2027; TGT=20000.0 if OBJ=='surv4x' else 10000.0
A=load_all(); A['elig']=A['elig'].copy(); A['elig'][:,2:]=False; rng=np.random.default_rng(Y*10+(0 if OBJ=='surv4x' else 1))
TR=('2018-01-01','2026-01-01'); SE=('2026-01-01','2026-12-18')
def score(r): return (r[0]==1).astype(float) if OBJ=='surv4x' else ev(r)
def flip_score(g,st,n):
    fg=g.copy(); fg[11]=1; s=np.zeros(len(st))
    for k in range(n): s+=score(run(A,fg,st,TGT,seeds=np.arange(len(st))*17+k*104729))
    return s/n
POP=100; GENS=12; ND=400; EL=15
hof={}
for BS in (4,5,6):   # three NEW breeding seeds (round M used seed 0)
    rng=np.random.default_rng(Y*10+(0 if OBJ=='surv4x' else 1)+1000*BS)
    for fam in range(len(FAMS)):
        def rg():
            g=np.array([rng.integers(0,s) for s in GENE_SIZES]); g[0]=fam; g[11]=0; return g
        pop=[rg() for _ in range(POP)]
        for gen in range(GENS):
            st=draw_starts(A,*TR,ND,Y*1000+fam*50+gen+7919*BS); fit=[]
            for g in pop:
                s=score(run(A,g,st,TGT)).mean(); fit.append(s)
                key=','.join(map(str,g)); h=hof.setdefault(key,[0.0,0]); h[0]+=s*ND; h[1]+=ND
            o=np.argsort(-np.array(fit)); el=[pop[i] for i in o[:EL]]; new=[e.copy() for e in el]
            while len(new)<POP:
                a=el[rng.integers(EL)]; b=el[rng.integers(EL)]; c=np.where(rng.random(len(a))<0.5,a,b)
                for k in range(1,len(c)):
                    if k!=11 and rng.random()<0.12: c[k]=rng.integers(0,GENE_SIZES[k])
                new.append(c)
            pop=new
# selection
STR=draw_starts(A,*TR,1500,Y+7); SSE=draw_starts(A,*SE,800,Y+8)
rows=[]
for fam in range(len(FAMS)):
    if FAMS[fam]=='random': continue
    c=sorted([(v[0]/v[1],k) for k,v in hof.items() if v[1]>=3*ND and int(k.split(',')[0])==fam],reverse=True)[:5]
    for sc,k in c:
        g=np.array(list(map(int,k.split(','))))
        x=dict(g=g.tolist(),fam=FAMS[fam],tr=score(run(A,g,STR,TGT)).mean(),tr_flip=flip_score(g,STR,5).mean(),
               se=score(run(A,g,SSE,TGT)).mean(),se_flip=flip_score(g,SSE,5).mean())
        x['ok']=bool(x['tr']>x['tr_flip'] and x['se']>x['se_flip'] and (OBJ=='surv4x' or (x['tr']>5000 and x['se']>5000)))
        rows.append(x)
best={}
for x in rows:
    if x['ok'] and (x['fam'] not in best or x['se']>best[x['fam']]['se']): best[x['fam']]=x
fin=sorted(best.values(),key=lambda x:-x['se'])[:3]
json.dump(dict(obj=OBJ,train=TR,select=SE,finalists=fin,cands=rows),open(f'/home/user/sc/r/frozen_{OBJ}.json','w'),default=float)
print(OBJ,[(f['fam'],f['g'],round(f['se'],2)) for f in fin],flush=True)
