import numpy as np, sys, json, pandas as pd
sys.path.insert(0,'/home/user/sc/o'); from run_m import *
A=load_all(); A['elig']=A['elig'].copy(); A['elig'][:,2:]=False
st=json.load(open('tst6/survival_state.json')); tr={t['id']:t for t in json.load(open('/home/user/ai_crypto_strategy/paper_trading/survival_traders.json'))['traders']}
W0=pd.Timestamp('2025-01-01',tz='UTC').value//10**6; off=(W0-A['T0'])//(15*60*1000); bad=n=0
for c in st['challenges']:
    t=tr[c['trader']]
    if c['status']=='RUNNING' or not t.get('universe'): continue
    s=c['start_bar']+off; r=run(A,np.array(t['g']),np.array([s]),t['target']); n+=1
    stt={1:'SURVIVED',0:'TIME_UP',-1:'BUST',-2:'LIQUIDATED'}[int(r[0][0])]
    if stt!=c['status'] or int(r[3][0])!=c['trades'] or abs(float(r[1][0])-c['equity'])>0.01: bad+=1; print(c,stt,r)
    if c.get('logged'):
        fg=np.array(t['g']); fg[11]=1
        ts=np.mean([run(A,fg,np.array([s]),t['target'],seeds=np.array([c['start_bar']*17+k*104729]))[0][0]==1 for k in range(10)])
        if abs(ts-c['twin_survival'])>1e-9: print('twin differs',c['day'])
print('checked',n,'mismatches',bad)
