import numpy as np, json, time, sys
from run import *
from engine import GENE_SIZES
A=load_all(); rng=np.random.default_rng(2026)
POP=600; GENS=40; NDROP=1000; ELITE=60
def rand_g(): return np.array([rng.integers(0,s) for s in GENE_SIZES])
pop=[rand_g() for _ in range(POP)]
hof={}
log=open('ga_log.txt','w')
for gen in range(GENS):
    st=draw_starts(A,'2018-01-01','2024-01-01',NDROP,1000+gen)
    fit=[]
    for g in pop:
        r=run(A,g,st); s=(r[0]==1).mean(); fit.append(s)
        key=','.join(map(str,g)); h=hof.setdefault(key,[0,0]); h[0]+=(r[0]==1).sum(); h[1]+=len(st)
    fit=np.array(fit); order=np.argsort(-fit)
    print(gen,'best',fit[order[0]].round(3),'top10 mean',fit[order[:10]].mean().round(3),'median',np.median(fit).round(3),'best g',pop[order[0]].tolist(),flush=True,file=log)
    elite=[pop[i] for i in order[:ELITE]]
    new=[e.copy() for e in elite]
    while len(new)<POP:
        a=elite[rng.integers(ELITE)]; b=elite[rng.integers(ELITE)]
        m=rng.random(len(a))<0.5; c=np.where(m,a,b)
        for k in range(len(c)):
            if rng.random()<0.12: c[k]=rng.integers(0,GENE_SIZES[k])
        if rng.random()<0.1: c=rand_g()
        new.append(c)
    pop=new
json.dump(hof,open('hof.json','w'))
print('done',file=log,flush=True)
