"""Matching engine for the 10-day survival challenge. 15m bars.
Decisions only at bar close t; orders fill from bar t+1. Every entry carries SL and TP from the start;
they may only be changed at a later bar close. Inside a bar: SL (stop-market, worse of stop and bar open, plus slippage)
is checked before TP (resting limit, fills exactly at TP). Liquidation (cross margin) checked at adverse extremes after SL/TP."""
import numpy as np, numba as nb
START_EQ=5000.0; TARGET=20000.0; LEV=20.0; BARS=960; RUIN=50.0
TAKER=0.0005; MAKER=0.0002; CLEAR=0.01
SLM=np.array([0.25,0.5,0.75,1.0,1.5,2.0]); TPR=np.array([1.,2.,3.,5.,8.,0.])
RISK=np.array([0.05,0.1,0.2,0.3,0.5,1.0]); KS=np.array([1,2,3]); HOLD=np.array([16,96,288,960]); PR=np.array([0.001,0.002,0.005,0.01,0.02,0.05,0.1])
GENE_SIZES=np.array([10,3,3,6,6,6,3,4,2,2,7,1])  # last gene: 1 = same entries, coin-flip direction (baseline only)
@nb.njit(cache=True)
def sim(start,g,O,H,L,C,V1h,F,SIG,elig,sigd,trend,slip,seed):
    np.random.seed(seed)
    fam=g[0]; filt=g[1]; side=g[2]; slm=SLM[g[3]]; tpr=TPR[g[4]]; risk=RISK[g[5]]; K=KS[g[6]]; hold=HOLD[g[7]]
    be=g[8]; endg=g[9]; prand=PR[g[10]]
    N=C.shape[1]
    cash=START_EQ
    pc=np.full(3,-1); pq=np.zeros(3); pe=np.zeros(3); psl=np.zeros(3); ptp=np.zeros(3); pt=np.zeros(3,np.int64); pR=np.zeros(3); pclose=np.zeros(3,np.bool_)
    pend_c=-1; pend_d=0; pend_r=0.0
    ntr=0
    for k in range(BARS):
        t=start+k+1          # bar being traded; decision was at close of t-1
        # 1) market exits requested at last close
        for i in range(3):
            if pc[i]>=0 and pclose[i]:
                j=pc[i]; px=O[t,j]
                if px!=px: px=C[t-1,j]
                if px!=px: px=pe[i]
                d=1.0 if pq[i]>0 else -1.0
                fill=px*(1-d*slip[j]); cash+=pq[i]*(fill-pe[i])-abs(pq[i])*fill*TAKER; pc[i]=-1; pclose[i]=False
        # 2) pending entry at open
        if pend_c>=0:
            j=pend_c; px=O[t,j]
            if px==px:
                # equity for sizing
                eq=cash
                for i in range(3):
                    if pc[i]>=0:
                        cc=C[t-1,pc[i]]
                        if cc==cc: eq+=pq[i]*(cc-pe[i])
                notional_open=0.0
                for i in range(3):
                    if pc[i]>=0: notional_open+=abs(pq[i])*pe[i]
                fill=px*(1+pend_d*slip[j])
                dist=pend_r*fill
                notional=risk*eq/ (pend_r+TAKER*2+slip[j])
                if endg==1 and k>=BARS-192 and eq<TARGET: notional*=2.0
                cap=LEV*eq-notional_open
                if notional>cap: notional=cap
                lq=0.01*V1h[t-1,j]
                if notional>lq: notional=lq
                if notional>10.0:
                    for i in range(3):
                        if pc[i]<0:
                            q=pend_d*notional/fill
                            pc[i]=j; pq[i]=q; pe[i]=fill; pR[i]=dist; pt[i]=t
                            psl[i]=fill-pend_d*dist
                            if tpr>0: ptp[i]=fill+pend_d*tpr*dist
                            else:
                                need=(TARGET*1.003-eq)/abs(q)    # price move that lifts equity to target
                                ptp[i]=fill+pend_d*max(need,0.2*dist)
                            cash-=notional*TAKER; ntr+=1
                            break
            pend_c=-1
        # 3) SL / TP inside bar t
        for i in range(3):
            if pc[i]<0: continue
            j=pc[i]
            if H[t,j]!=H[t,j]: continue
            d=1.0 if pq[i]>0 else -1.0
            hitsl = (L[t,j]<=psl[i]) if d>0 else (H[t,j]>=psl[i])
            hittp = (H[t,j]>=ptp[i]) if d>0 else (L[t,j]<=ptp[i])
            if hitsl:
                ref=min(psl[i],O[t,j]) if d>0 else max(psl[i],O[t,j])
                fill=ref*(1-d*slip[j]); cash+=pq[i]*(fill-pe[i])-abs(pq[i])*fill*TAKER; pc[i]=-1
            elif hittp:
                fill=ptp[i]; cash+=pq[i]*(fill-pe[i])-abs(pq[i])*fill*MAKER; pc[i]=-1
        # 4) liquidation at adverse extremes
        eqw=cash; mm=0.0
        for i in range(3):
            if pc[i]<0: continue
            j=pc[i]; hi=H[t,j]; lo=L[t,j]
            if hi!=hi: hi=C[t-1,j]; lo=C[t-1,j]
            if hi!=hi: hi=pe[i]; lo=pe[i]
            adv=lo if pq[i]>0 else hi
            eqw+=pq[i]*(adv-pe[i]); mm+=abs(pq[i])*adv*(0.004 if j<2 else 0.01)
        if mm>0 and eqw<=mm:
            return -2,0.0,k,ntr
        # 5) funding
        for i in range(3):
            if pc[i]>=0:
                j=pc[i]; f=F[t,j]
                if f!=0.0 and C[t,j]==C[t,j]: cash-=pq[i]*C[t,j]*f
        # 6) mark to market at close, net of closing costs
        eq=cash; eqx=cash; npos=0
        for i in range(3):
            if pc[i]<0: continue
            j=pc[i]; cc=C[t,j]
            if cc!=cc: cc=C[t-1,j]
            if cc!=cc: cc=pe[i]
            eq+=pq[i]*(cc-pe[i]); eqx+=pq[i]*(cc-pe[i])-abs(pq[i])*cc*(TAKER+slip[j]); npos+=1
        if eqx>=TARGET: return 1,eqx,k,ntr
        if eq<RUIN: return -1,eq,k,ntr
        # 7) decisions at close of t
        for i in range(3):
            if pc[i]<0: continue
            j=pc[i]; d=1.0 if pq[i]>0 else -1.0
            if t-pt[i]+1>=hold: pclose[i]=True
            if be==1 and d*(C[t,j]-pe[i])>=pR[i]: 
                nsl=pe[i]*(1+d*(2*TAKER))
                if d*(nsl-psl[i])>0: psl[i]=nsl
        if npos<K and k<BARS-1:
            best=-1; bs=0.0; bd=0
            if fam==9:
                if np.random.random()<prand:
                    cnt=0
                    for j in range(N):
                        if elig[t,j]: cnt+=1
                    if cnt>0:
                        r=np.random.randint(cnt); c2=0
                        for j in range(N):
                            if elig[t,j]:
                                if c2==r: best=j; break
                                c2+=1
                        bd=1 if np.random.random()<0.5 else -1
                        if side==1: bd=1
                        if side==2: bd=-1
            else:
                for j in range(N):
                    s=SIG[t,j]
                    if s==0.0 or not elig[t,j]: continue
                    dd=1 if s>0 else -1
                    if side==1 and dd<0: continue
                    if side==2 and dd>0: continue
                    if filt==1 and trend[t,j]!=dd: continue
                    if filt==2 and trend[t,j]!=-dd: continue
                    held=False
                    for i in range(3):
                        if pc[i]==j: held=True
                    if held: continue
                    if abs(s)>bs: bs=abs(s); best=j; bd=dd
            if best>=0 and g.shape[0]>11 and g[11]==1 and fam!=9:
                bd=1 if np.random.random()<0.5 else -1
            if best>=0:
                held=False
                for i in range(3):
                    if pc[i]==best: held=True
                if not held:
                    pend_c=best; pend_d=bd; pend_r=slm*sigd[t,best]
    # time up
    return 0,eqx,BARS,ntr
