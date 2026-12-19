"""Round F engine = round E engine + a trade notebook: every closed trade writes (decision bar, coin, direction, R).
Round E: adaptive traders. Same market rules as rounds A-D (15m bars, decide at close, SL+TP set at entry and changed
only at closes, SL before TP inside a bar, limit entries fill only when traded through, cross-margin liquidation, 20x cap,
target 20,000 = survive, anything else = death).
Each trader has a personality theta (35 numbers) and decides from its own state at every close:
 - market view: score_j = sum_f trust_f * w[regime,f] * recent_sign_f[t,j]  (11 signal families, regime = BTC 20/50d trend)
 - its own situation: progress toward target (log scale) vs time used; behind schedule -> bolder (death = total loss);
   past the lock-in point -> smaller and TP exactly at the target
 - in-run learning: a stopped-out loss lowers trust in the family that drove the trade, a TP win raises it."""
import numpy as np, numba as nb
START_EQ=5000.0; TARGET=20000.0; LEV=20.0; BARS=960; RUIN=50.0; TAKER=0.0005; MAKER=0.0002
NF=11; NP=35
LO=np.array([-1.0]*22+[0.2,0.25,1.0,0.0,0.03,0.0,0.5,0.0,1.0,np.log(16),0.0,0.0,0.0])
HI=np.array([ 1.0]*22+[3.0,2.0 ,8.0,1.0,1.0 ,3.0,0.98,0.9,3.999,np.log(960),0.5,1.0,1.0])
def theta_of(z): return LO+(HI-LO)/(1+np.exp(-z))
@nb.njit(cache=True)
def sim(start,th,flip,O,H,L,C,V1h,F,CONF,elig,sigd,trend,slip,seed,notes):
    np.random.seed(seed)
    thr=th[22]; slm=th[23]; tpr=th[24]; goal=th[25]>0.5; base=th[26]; bold=th[27]; lockL=th[28]; rho=th[29]
    K=int(th[30]); hold=int(np.exp(th[31])); off=th[32]; uselim=th[33]>0.5; be=th[34]>0.5
    N=C.shape[1]; cash=START_EQ; trust=np.ones(NF)
    pc=np.full(3,-1); pq=np.zeros(3); pe=np.zeros(3); psl=np.zeros(3); ptp=np.zeros(3); pt=np.zeros(3,np.int64); pR=np.zeros(3)
    pclose=np.zeros(3,np.bool_); pf=np.zeros(3,np.int64); pdec=np.zeros(3,np.int64); nn=0; pend_dec=0
    pend_c=-1; pend_d=0; pend_r=0.0; pend_lim=0.0; pend_exp=0; pend_f=0; pend_risk=0.0; pend_goal=False
    ntr=0; eqx=START_EQ; lnT=np.log(TARGET/START_EQ)
    for k in range(BARS):
        t=start+k+1
        for i in range(3):
            if pc[i]>=0 and pclose[i]:
                j=pc[i]; px=O[t,j]
                if px!=px: px=C[t-1,j]
                if px!=px: px=pe[i]
                d=1.0 if pq[i]>0 else -1.0
                fill=px*(1-d*slip[j]); pnl=pq[i]*(fill-pe[i])-abs(pq[i])*fill*TAKER; cash+=pnl; pc[i]=-1; pclose[i]=False
                if nn<notes.shape[0]:
                    notes[nn,0]=pdec[i]; notes[nn,1]=j; notes[nn,2]=d; notes[nn,3]=d*(fill-pe[i])/pR[i]; nn+=1
                if pnl<0: trust[pf[i]]*=(1-rho)
        if pend_c>=0:
            j=pend_c; px=O[t,j]; lim=pend_lim>0.0; filled=False
            if lim and px==px:
                if (pend_d>0 and L[t,j]<pend_lim) or (pend_d<0 and H[t,j]>pend_lim): filled=True
            if (not lim and px==px) or filled:
                eq=cash; nop=0.0
                for i in range(3):
                    if pc[i]>=0:
                        cc=C[t-1,pc[i]]
                        if cc!=cc: cc=pe[i]
                        eq+=pq[i]*(cc-pe[i]); nop+=abs(pq[i])*cc
                fill=pend_lim if lim else px*(1+pend_d*slip[j])
                dist=pend_r*fill
                notional=pend_risk*eq/(pend_r+TAKER*2+slip[j])
                cap=LEV*eq-nop
                if notional>cap: notional=cap
                lq=0.01*V1h[t-1,j]
                if notional>lq: notional=lq
                if notional>10.0:
                    for i in range(3):
                        if pc[i]<0:
                            q=pend_d*notional/fill
                            pc[i]=j; pq[i]=q; pe[i]=fill; pR[i]=dist; pt[i]=t; pf[i]=pend_f; pdec[i]=pend_dec
                            psl[i]=fill-pend_d*dist
                            if pend_goal:
                                need=(TARGET*1.003-eq)/abs(q); ptp[i]=fill+pend_d*max(need,0.2*dist)
                            else: ptp[i]=fill+pend_d*tpr*dist
                            cash-=notional*(MAKER if lim else TAKER); ntr+=1
                            break
                pend_c=-1; pend_lim=0.0
            elif lim and t>=pend_exp:
                pend_c=-1; pend_lim=0.0
            elif not lim:
                pend_c=-1
        for i in range(3):
            if pc[i]<0: continue
            j=pc[i]
            if H[t,j]!=H[t,j]: continue
            d=1.0 if pq[i]>0 else -1.0
            hitsl=(L[t,j]<=psl[i]) if d>0 else (H[t,j]>=psl[i])
            hittp=(H[t,j]>=ptp[i]) if d>0 else (L[t,j]<=ptp[i])
            if hitsl:
                ref=min(psl[i],O[t,j]) if d>0 else max(psl[i],O[t,j])
                fill=ref*(1-d*slip[j]); pnl=pq[i]*(fill-pe[i])-abs(pq[i])*fill*TAKER; cash+=pnl; pc[i]=-1
                if nn<notes.shape[0]:
                    notes[nn,0]=pdec[i]; notes[nn,1]=j; notes[nn,2]=d; notes[nn,3]=d*(fill-pe[i])/pR[i]; nn+=1
                if pnl<0: trust[pf[i]]*=(1-rho)
            elif hittp:
                fill=ptp[i]; cash+=pq[i]*(fill-pe[i])-abs(pq[i])*fill*MAKER; pc[i]=-1
                if nn<notes.shape[0]:
                    notes[nn,0]=pdec[i]; notes[nn,1]=j; notes[nn,2]=d; notes[nn,3]=d*(fill-pe[i])/pR[i]; nn+=1
                trust[pf[i]]=min(1.5,trust[pf[i]]*(1+rho*0.5))
        eqw=cash; mm=0.0
        for i in range(3):
            if pc[i]<0: continue
            j=pc[i]; hi=H[t,j]; lo=L[t,j]
            if hi!=hi: hi=C[t-1,j]; lo=C[t-1,j]
            if hi!=hi: hi=pe[i]; lo=pe[i]
            adv=lo if pq[i]>0 else hi
            eqw+=pq[i]*(adv-pe[i]); mm+=abs(pq[i])*adv*(0.004 if j<2 else 0.01)
        if mm>0 and eqw<=mm:
            for i in range(3):
                if pc[i]>=0 and nn<notes.shape[0]:
                    j=pc[i]; d=1.0 if pq[i]>0 else -1.0; adv=L[t,j] if d>0 else H[t,j]
                    if adv==adv: notes[nn,0]=pdec[i]; notes[nn,1]=j; notes[nn,2]=d; notes[nn,3]=d*(adv-pe[i])/pR[i]; nn+=1
            return -2,0.0,k,ntr,nn
        for i in range(3):
            if pc[i]>=0:
                j=pc[i]; f=F[t,j]
                if f!=0.0 and C[t,j]==C[t,j]: cash-=pq[i]*C[t,j]*f
        eq=cash; eqx=cash; npos=0
        for i in range(3):
            if pc[i]<0: continue
            j=pc[i]; cc=C[t,j]
            if cc!=cc: cc=C[t-1,j]
            if cc!=cc: cc=pe[i]
            eq+=pq[i]*(cc-pe[i]); eqx+=pq[i]*(cc-pe[i])-abs(pq[i])*cc*(TAKER+slip[j]); npos+=1
        if eqx>=TARGET: return 1,eqx,k,ntr,nn
        if eq<RUIN: return -1,eq,k,ntr,nn
        for i in range(3):
            if pc[i]<0: continue
            j=pc[i]; d=1.0 if pq[i]>0 else -1.0; cc=C[t,j]
            if cc!=cc: continue
            if t-pt[i]+1>=hold: pclose[i]=True
            if be and d*(cc-pe[i])>=pR[i]:
                nsl=pe[i]*(1+d*(2*TAKER))
                if d*(nsl-psl[i])>0: psl[i]=nsl
        if npos<K and k<BARS-1 and pend_c<0:
            reg=0 if trend[t,0]>0 else 11
            best=-1; bs=0.0; bf=0
            for j in range(N):
                if not elig[t,j]: continue
                held=False
                for i in range(3):
                    if pc[i]==j: held=True
                if held: continue
                s=0.0; mx=0.0; mf=0
                for f in range(NF):
                    c=CONF[f,t,j]
                    if c!=0:
                        v=trust[f]*th[reg+f]*c; s+=v
                        if abs(v)>mx: mx=abs(v); mf=f
                if abs(s)>bs: bs=abs(s); best=j; bf=mf
            if best>=0 and bs>thr:
                s=0.0
                for f in range(NF): s+=trust[f]*th[reg+f]*CONF[f,t,best]
                bd=1 if s>0 else -1
                if flip==1: bd=1 if np.random.random()<0.5 else -1
                prog=max(0.0,np.log(max(eq,1.0)/START_EQ))/lnT; used=(k+1)/BARS
                behind=used-prog
                if behind<0: behind=0.0
                r=base*(1+bold*3*behind)
                g=goal
                if prog>lockL: r*=0.3; g=True
                if r>1.0: r=1.0
                pend_c=best; pend_d=bd; pend_r=slm*sigd[t,best]; pend_f=bf; pend_dec=t; pend_risk=r; pend_goal=g; pend_lim=0.0
                if uselim: pend_lim=C[t,best]*(1-bd*off*pend_r); pend_exp=t+4
    return 0,eqx,BARS,ntr,nn
