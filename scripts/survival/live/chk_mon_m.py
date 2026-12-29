import numpy as np, sys, json, pandas as pd
sys.path.insert(0,'/home/user/sc/o'); from run_m import *
A=load_all(); st=json.load(open('tst5/survival_state.json')); tr={t['id']:t for t in json.load(open('/home/user/ai_crypto_strategy/paper_trading/survival_traders.json'))['traders']}
W0=pd.Timestamp('2025-01-01',tz='UTC').value//10**6; off=(W0-A['T0'])//(15*60*1000)
bad=0;n=0
for c in st['challenges']:
    t=tr[c['trader']]; s=c['start_bar']+off
    if c['status']=='RUNNING' or len(t['g'])<19: continue
    r=run(A,np.array(t['g']),np.array([s]),t['target'])
    stt={1:'SURVIVED',0:'TIME_UP',-1:'BUST',-2:'LIQUIDATED'}[int(r[0][0])]
    n+=1
    if stt!=c['status'] or int(r[3][0])!=c['trades'] or abs(float(r[1][0])-c['equity'])>0.01:
        bad+=1; print(c['trader'],c['day'],c['status'],c['equity'],c['trades'],'| backtest',stt,r[1][0],r[3][0])
    if c.get('logged'):
        fg=np.array(t['g']); fg[11]=1
        tw=[run(A,fg,np.array([s]),t['target'],seeds=np.array([c['start_bar']*17+k*104729])) for k in range(10)]
        ts=np.mean([x[0][0]==1 for x in tw])
        if abs(ts-c['twin_survival'])>1e-9: print('twin differs',c['trader'],c['day'],ts,c['twin_survival'])
print('checked',n,'mismatches',bad)
