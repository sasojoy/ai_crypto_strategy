import numpy as np, sys, json, time
sys.path.insert(0,'/home/user/sc/d'); from run_d import *
sys.path.insert(1,'/home/user/ai_crypto_strategy/paper_trading'); import survival_engine as se
A=load_all(); W=json.load(open('/home/user/sc/d/wf_surv4x_2026.json'))
st=np.array(W['test_starts'][:200]); bad=0
for f in W['finalists']:
    g=np.array(f['g'],np.int64); r=run(A,g,st,20000.0)
    fam=FAMS[g[0]]; S=A['SIG'][fam]; Cf=A['CONF'][CONFMAP[g[12]-1]] if g[12]>0 else A['CONF']['brk4h']
    for i,s in enumerate(st):
        o=se.sim(int(s),g,20000.0,A['O'],A['H'],A['L'],A['C'],A['V1h'],A['F'],S,Cf,A['elig'],A['sigd'],A['trend'],A['slip'],i+12345,10**6)
        if o[0]!=r[0][i] or abs(o[1]-r[1][i])>1e-6 or o[3]!=r[3][i]: bad+=1
    # prefix consistency: stop at k, status 2 and same eq as a full run not yet finished
print('mismatch full runs',bad,'of',200*len(W['finalists']))
# prefix replay: for a run that lasted >500 bars, replay to 300 bars and check status 2
g=np.array(W['finalists'][0]['g'],np.int64); fam=FAMS[g[0]]
o=se.sim(int(st[0]),g,20000.0,A['O'],A['H'],A['L'],A['C'],A['V1h'],A['F'],A['SIG'][fam],A['CONF'][CONFMAP[g[12]-1]] if g[12]>0 else A['CONF']['brk4h'],A['elig'],A['sigd'],A['trend'],A['slip'],1,300)
print('prefix',o[:4],o[4])
