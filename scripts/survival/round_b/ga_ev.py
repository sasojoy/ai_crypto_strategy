import numpy as np, json, sys
sys.path.insert(0,'/home/user/sc/b')
from run import *
from engine import GENE_SIZES
def ev(r): return np.where(r[0]<0,0.0,r[1]).mean()   # liquidation/ruin -> 0; survive/timeout -> ending equity
A=load_all(); fam=int(sys.argv[1]); rng=np.random.default_rng(700+fam)
POP=150; GENS=20; NDROP=600; ELITE=20
def rand_g():
    g=np.array([rng.integers(0,s) for s in GENE_SIZES]); g[0]=fam; return g
pop=[rand_g() for _ in range(POP)]; hof={}
for gen in range(GENS):
    st=draw_starts(A,'2018-01-01','2024-01-01',NDROP,9000+gen)
    fit=[]
    for g in pop:
        r=run(A,g,st); e=float(ev(r)); fit.append(e)
        key=','.join(map(str,g)); h=hof.setdefault(key,[0.0,0]); h[0]+=e*len(st); h[1]+=len(st)
    fit=np.array(fit); order=np.argsort(-fit); elite=[pop[i] for i in order[:ELITE]]
    new=[e.copy() for e in elite]
    while len(new)<POP:
        a=elite[rng.integers(ELITE)]; b=elite[rng.integers(ELITE)]; c=np.where(rng.random(len(a))<0.5,a,b)
        for k in range(1,len(c)):
            if rng.random()<0.12: c[k]=rng.integers(0,GENE_SIZES[k])
        new.append(c)
    pop=new
print(fam,FAMS[fam],'last best EV',round(fit[order[0]]),pop[0].tolist(),flush=True)
json.dump(hof,open(f'hof_f{fam}.json','w'))
