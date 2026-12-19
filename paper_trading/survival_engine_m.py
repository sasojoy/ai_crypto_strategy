"""Survival-challenge engine, round M/N variant (scripts/survival/round_m/engine_m.py: round K + gene 18 endgame coin)
with the same single change as survival_engine.py: a `kmax` argument that stops the replay at the last closed bar
(status 2 = still running) and returns the open positions. With kmax>=960 it is the round M engine bar for bar.
Original docstring follows.
Round M engine = round K + gene 18 endgame coin: 0 most volatile eligible coin (round K); 1 BTC (cheapest:
0.03% slippage vs 0.10%); 2 no forced entry (all-in only on signal entries). Round K engine = round D + gene 17 endgame (0 none; 1..5 from bar 0/240/480/672/816 = day 0/2.5/5/7/8.5). In the endgame:
no time exits, no breakeven/trailing moves, every new entry risks all equity with TP at the target, and if no signal
entry is available the trader enters the most volatile eligible coin in its 20/50-day trend direction (long if none).
Reason: with zero edge P(reach 4x) <= 1/4 and the bound is only reached if every run ends at 0 or the target;
rounds A-J lost ~26% of no-skill runs to time-ups with money left. Round D engine = round C + gene 16 entry mode: 0 market at next open; 1/2/3 resting limit at the decision close
minus 0/0.25/0.5 x (SL distance), valid 4 bars, filled at the limit only if price trades THROUGH it (maker fee, no slippage),
then SL/TP checked in the same bar. Round C engine: Same market rules as round A/B (15m bars, decisions at close, fills next bar, SL/TP set at entry,
changed only at bar closes, SL before TP inside a bar, cross-margin liquidation at adverse extremes, 20x cap).
New genes: 2-signal confirmation, trailing stop, pyramiding, hour-of-day filter. Target passed in."""
import numpy as np
try:
    import numba as nb
    njit=nb.njit
except ImportError:  # plain-Python fallback
    def njit(*a,**k):
        if a and callable(a[0]): return a[0]
        return lambda f:f
START_EQ=5000.0; LEV=20.0; BARS=960; RUIN=50.0; TAKER=0.0005; MAKER=0.0002
SLM=np.array([0.25,0.5,0.75,1.0,1.5,2.0]); TPR=np.array([1.,2.,3.,5.,8.,0.])
RISK=np.array([0.05,0.1,0.2,0.3,0.5,1.0]); KS=np.array([1,2,3]); HOLD=np.array([16,96,288,960])
PR=np.array([0.001,0.002,0.005,0.01,0.02,0.05,0.1])
#            fam filt side slm tp risk K hold be endg prand flip conf trail pyr hour entry
GENE_SIZES=np.array([12,3,3,6,6,6,3,4,2,2,7,1,12,3,2,3,4,6,3])
EGB=np.array([100000,0,240,480,672,816])
OFF=np.array([0.0,0.0,0.25,0.5])
@njit(cache=True)
def sim(start,g,TARGET,O,H,L,C,V1h,F,SIG,CONF,elig,sigd,trend,slip,seed,kmax):
    np.random.seed(seed)
    fam=g[0]; filt=g[1]; side=g[2]; slm=SLM[g[3]]; tpr=TPR[g[4]]; risk=RISK[g[5]]; K=KS[g[6]]; hold=HOLD[g[7]]
    be=g[8]; endg=g[9]; prand=PR[g[10]]; flip=g[11]; conf=g[12]; trail=g[13]; pyr=g[14]; hr=g[15]; emode=g[16]; egb=EGB[g[17]]; egc=g[18]
    N=C.shape[1]; cash=START_EQ
    pc=np.full(3,-1); pq=np.zeros(3); pe=np.zeros(3); psl=np.zeros(3); ptp=np.zeros(3); pt=np.zeros(3,np.int64); pR=np.zeros(3)
    pclose=np.zeros(3,np.bool_); pbest=np.zeros(3); padd=np.zeros(3,np.int64)
    pend_c=-1; pend_d=0; pend_r=0.0; pend_add=False; pend_lim=0.0; pend_exp=0; pend_eg=False
    ntr=0; eqx=START_EQ
    kend=BARS if kmax>BARS else kmax
    for k in range(kend):
        t=start+k+1
        for i in range(3):
            if pc[i]>=0 and pclose[i]:
                j=pc[i]; px=O[t,j]
                if px!=px: px=C[t-1,j]
                if px!=px: px=pe[i]
                d=1.0 if pq[i]>0 else -1.0
                fill=px*(1-d*slip[j]); cash+=pq[i]*(fill-pe[i])-abs(pq[i])*fill*TAKER; pc[i]=-1; pclose[i]=False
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
                if lim: fill=pend_lim
                else: fill=px*(1+pend_d*slip[j])
                dist=pend_r*fill
                notional=(1.0 if pend_eg else risk)*eq/(pend_r+TAKER*2+slip[j])
                if endg==1 and k>=BARS-192 and eq<TARGET: notional*=2.0
                cap=LEV*eq-nop
                if notional>cap: notional=cap
                lq=0.01*V1h[t-1,j]
                if notional>lq: notional=lq
                if notional>10.0:
                    for i in range(3):
                        if pc[i]<0:
                            q=pend_d*notional/fill
                            pc[i]=j; pq[i]=q; pe[i]=fill; pR[i]=dist; pt[i]=t; pbest[i]=fill; padd[i]=0
                            psl[i]=fill-pend_d*dist
                            if tpr>0 and not pend_eg: ptp[i]=fill+pend_d*tpr*dist
                            else:
                                need=(TARGET*1.003-eq)/abs(q); ptp[i]=fill+pend_d*max(need,0.2*dist)
                            cash-=notional*(MAKER if lim else TAKER); ntr+=1
                            if pend_add:
                                for i2 in range(3):
                                    if i2!=i and pc[i2]==j: padd[i2]=1
                            break
                pend_c=-1; pend_add=False; pend_lim=0.0; pend_eg=False
            elif lim and t>=pend_exp:
                pend_c=-1; pend_lim=0.0
            elif not lim:
                pend_c=-1; pend_add=False
        for i in range(3):
            if pc[i]<0: continue
            j=pc[i]
            if H[t,j]!=H[t,j]: continue
            d=1.0 if pq[i]>0 else -1.0
            hitsl=(L[t,j]<=psl[i]) if d>0 else (H[t,j]>=psl[i])
            hittp=(H[t,j]>=ptp[i]) if d>0 else (L[t,j]<=ptp[i])
            if hitsl:
                ref=min(psl[i],O[t,j]) if d>0 else max(psl[i],O[t,j])
                fill=ref*(1-d*slip[j]); cash+=pq[i]*(fill-pe[i])-abs(pq[i])*fill*TAKER; pc[i]=-1
            elif hittp:
                fill=ptp[i]; cash+=pq[i]*(fill-pe[i])-abs(pq[i])*fill*MAKER; pc[i]=-1
        eqw=cash; mm=0.0
        for i in range(3):
            if pc[i]<0: continue
            j=pc[i]; hi=H[t,j]; lo=L[t,j]
            if hi!=hi: hi=C[t-1,j]; lo=C[t-1,j]
            if hi!=hi: hi=pe[i]; lo=pe[i]
            adv=lo if pq[i]>0 else hi
            eqw+=pq[i]*(adv-pe[i]); mm+=abs(pq[i])*adv*(0.004 if j<2 else 0.01)
        if mm>0 and eqw<=mm: return -2,0.0,k,ntr,pc,pq,pe,psl,ptp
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
        if eqx>=TARGET: return 1,eqx,k,ntr,pc,pq,pe,psl,ptp
        if eq<RUIN: return -1,eq,k,ntr,pc,pq,pe,psl,ptp
        # decisions at close of t
        addc=-1; addd=0; addr=0.0
        for i in range(3):
            if pc[i]<0: continue
            j=pc[i]; d=1.0 if pq[i]>0 else -1.0; cc=C[t,j]
            if cc!=cc: continue
            eg=k>=egb
            if t-pt[i]+1>=hold and not eg: pclose[i]=True
            if d*(cc-pbest[i])>0: pbest[i]=cc
            if be==1 and not eg and d*(cc-pe[i])>=pR[i]:
                nsl=pe[i]*(1+d*(2*TAKER))
                if d*(nsl-psl[i])>0: psl[i]=nsl
            if trail>0 and not eg:
                nsl=pbest[i]-d*trail*pR[i]
                if d*(nsl-psl[i])>0 and d*(cc-nsl)>0: psl[i]=nsl
            if pyr==1 and not eg and padd[i]==0 and d*(cc-pe[i])>=pR[i] and not pclose[i]:
                addc=j; addd=int(d); addr=pR[i]/pe[i]
        hour=((t*15)//60)%24
        hok=True
        if hr==1 and hour>=8: hok=False
        if hr==2 and (hour<12 or hour>=20): hok=False
        if npos<K and k<BARS-1 and pend_c<0:
            if addc>=0:
                pend_c=addc; pend_d=addd; pend_r=addr; pend_add=True; pend_lim=0.0; pend_eg=False
                for i in range(3):
                    if pc[i]==addc:
                        nsl=pe[i]*(1+addd*(2*TAKER))
                        if addd*(nsl-psl[i])>0: psl[i]=nsl
                continue
            if not hok and k<egb: continue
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
                    if conf>0 and CONF[t,j]!=dd: continue
                    held=False
                    for i in range(3):
                        if pc[i]==j: held=True
                    if held: continue
                    if abs(s)>bs: bs=abs(s); best=j; bd=dd
            if best<0 and k>=egb and npos==0 and egc!=2:
                bv=0.0
                if egc==1:
                    if elig[t,0]: best=0
                else:
                    for j in range(N):
                        if elig[t,j] and sigd[t,j]>bv: bv=sigd[t,j]; best=j
                if best>=0:
                    bd=int(trend[t,best])
                    if bd==0: bd=1
            if best>=0 and flip==1 and fam!=9:
                bd=1 if np.random.random()<0.5 else -1
            if best>=0:
                pend_c=best; pend_d=bd; pend_r=slm*sigd[t,best]; pend_lim=0.0; pend_eg=k>=egb
                if emode>0:
                    pend_lim=C[t,best]*(1-bd*OFF[emode]*pend_r); pend_exp=t+4
    if kend<BARS: return 2,eqx,kend,ntr,pc,pq,pe,psl,ptp
    return 0,eqx,BARS,ntr,pc,pq,pe,psl,ptp
