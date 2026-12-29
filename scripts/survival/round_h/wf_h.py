"""Round H = round D breeding unchanged (same seeds, same hall of fame) + ROBUST selection: top 10 per family, scored per
training year (300 drops/yr, 3 coin-flip seeds) and on the selection year; keep a candidate only if it beats its coin-flip twin
in all but at most one year; rank by the 25th percentile across years of (score - twin) [surv4x] or (EV - 5000) [ev2x].
Round D docstring: Usage: python3 wf.py {surv4x|ev2x} YEAR
Breed on 2018-01-01..(Y-1)-01-01, select on year Y-1, test on year Y. Nothing from year Y is read before step 4."""
import numpy as np, json, sys
sys.path.insert(0,'/home/user/sc/d')
from run_d import *
OBJ=sys.argv[1]; Y=int(sys.argv[2]); TGT=20000.0 if OBJ=='surv4x' else 10000.0
A=load_all(); rng=np.random.default_rng(Y*10+(0 if OBJ=='surv4x' else 1))
TR=(f'2018-01-01',f'{Y-1}-01-01'); SE=(f'{Y-1}-01-01',f'{Y}-01-01'); TE=(f'{Y}-01-01',f'{Y+1}-01-01' if Y<2026 else '2026-12-18')
def score(r): return (r[0]==1).astype(float) if OBJ=='surv4x' else ev(r)
def flip_score(g,st,n):
    fg=g.copy(); fg[11]=1; s=np.zeros(len(st))
    for k in range(n): s+=score(run(A,fg,st,TGT,seeds=np.arange(len(st))*17+k*104729))
    return s/n
POP=100; GENS=12; ND=400; EL=15
hof={}
for fam in range(len(FAMS)):
    def rg():
        g=np.array([rng.integers(0,s) for s in GENE_SIZES]); g[0]=fam; g[11]=0; return g
    pop=[rg() for _ in range(POP)]
    for gen in range(GENS):
        st=draw_starts(A,*TR,ND,Y*1000+fam*50+gen); fit=[]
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
# selection (round H: robust across years)
SSE=draw_starts(A,*SE,800,Y+8)
rows=[]
for fam in range(len(FAMS)):
    if FAMS[fam]=='random': continue
    c=sorted([(v[0]/v[1],k) for k,v in hof.items() if v[1]>=3*ND and int(k.split(',')[0])==fam],reverse=True)[:10]
    for sc,k in c:
        g=np.array(list(map(int,k.split(','))))
        yrs=[];dy=[];ey=[]
        for yy in range(2018,Y-1):
            st=draw_starts(A,f'{yy}-01-01',f'{yy+1}-01-01',300,Y*100+yy)
            a=score(run(A,g,st,TGT)).mean(); f=flip_score(g,st,3).mean(); yrs.append(yy); dy.append(a-f); ey.append(a)
        se=score(run(A,g,SSE,TGT)).mean(); sef=flip_score(g,SSE,5).mean(); dy.append(se-sef); ey.append(se)
        dy=np.array(dy); ey=np.array(ey)
        rob=np.percentile(dy,25) if OBJ=='surv4x' else np.percentile(ey-5000.0,25)
        ok=bool((dy>0).sum()>=len(dy)-1 and se>sef and (OBJ=='surv4x' or (ey[:-1].mean()>5000 and se>5000)))
        rows.append(dict(g=g.tolist(),fam=FAMS[fam],years=yrs,d_years=dy.tolist(),score_years=ey.tolist(),se=se,se_flip=sef,robust=float(rob),ok=ok))
best={}
for x in rows:
    if x['ok'] and (x['fam'] not in best or x['robust']>best[x['fam']]['robust']): best[x['fam']]=x
fin=sorted(best.values(),key=lambda x:-x['robust'])[:3]
# test (year Y read only here)
STE=draw_starts(A,*TE,800,Y)
if fin:
    P=np.mean([score(run(A,np.array(f['g']),STE,TGT)) for f in fin],axis=0)
    TW=np.mean([flip_score(np.array(f['g']),STE,10) for f in fin],axis=0)
    EXTRA=[dict(surv=float((r[0]==1).mean()),liq=float((r[0]==-2).mean()),eq=float(ev(r).mean())) for r in [run(A,np.array(f['g']),STE,TGT) for f in fin]]
else:
    P=np.zeros(len(STE)) if OBJ=='surv4x' else np.full(len(STE),5000.0); TW=P.copy(); EXTRA=[]
json.dump(dict(obj=OBJ,year=Y,finalists=fin,cands=rows,test_starts=STE.tolist(),proc=P.tolist(),twin=TW.tolist(),extra=EXTRA),open(f'/home/user/sc/h/wf_{OBJ}_{Y}.json','w'))
print(OBJ,Y,[f['fam'] for f in fin],'test proc %.4f twin %.4f'%(P.mean(),TW.mean()),flush=True)
