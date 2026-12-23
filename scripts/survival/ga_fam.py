import numpy as np, json, sys
from run import *
from engine import GENE_SIZES
A=load_all(); fam=int(sys.argv[1]); rng=np.random.default_rng(300+fam)
POP=150; GENS=20; NDROP=600; ELITE=20
def rand_g():
    g=np.array([rng.integers(0,s) for s in GENE_SIZES]); g[0]=fam; return g
pop=[rand_g() for _ in range(POP)]; hof={}
for gen in range(GENS):
    st=draw_starts(A,'2018-01-01','2024-01-01',NDROP,5000+gen)
    fit=[]
    for g in pop:
        r=run(A,g,st); fit.append((r[0]==1).mean())
        key=','.join(map(str,g)); h=hof.setdefault(key,[0,0]); h[0]+=int((r[0]==1).sum()); h[1]+=len(st)
    fit=np.array(fit); order=np.argsort(-fit); elite=[pop[i] for i in order[:ELITE]]
    new=[e.copy() for e in elite]
    while len(new)<POP:
        a=elite[rng.integers(ELITE)]; b=elite[rng.integers(ELITE)]; c=np.where(rng.random(len(a))<0.5,a,b)
        for k in range(1,len(c)):
            if rng.random()<0.12: c[k]=rng.integers(0,GENE_SIZES[k])
        new.append(c)
    pop=new
print(fam,FAMS[fam],'last best',fit[order[0]],pop[0].tolist(),flush=True)
json.dump(hof,open(f'hof_f{fam}.json','w'))
