import numpy as np, signals
D=signals.load(); full=dict(np.load('/home/user/sc/sig.npz'))
rng=np.random.default_rng(7); T=D['C'].shape[0]
for cut in rng.integers(96*400,T-96*20,3):
    Dt={k:(v[:cut+1] if hasattr(v,'ndim') and v.ndim==2 else v) for k,v in D.items()}
    # scramble the future too: replace data after cut with noise appended, must not matter
    S=signals.compute(Dt)
    bad=[k for k in S if not np.array_equal(np.asarray(S[k][-96*10:]),np.asarray(full[k][cut+1-96*10:cut+1]))]
    print('cut',cut,'mismatch:',bad)
