"""
PRE-REGISTERED TEST, round 25 SS (RESEARCH_FINDINGS.md "第二十五輪"). DEV WINDOW ONLY (2020-01..2025-12, 50 coins).
The frozen 1H technical library split by WHEN the entry happens. Usage: prereg_ta_session.py 1h [dry]

Why: liquidity differs a lot by session (median |return| 50-56 bp at 13-16 UTC against 35-40 bp at 02-04 UTC,
Saturday the lowest; direction A, 2026-10-17). Direction A found no session effect in the MEAN return, but
whether a breakout follows through or a stretch reverts may depend on liquidity. No round conditioned the
rules on the entry time. Pure price and clock; holds <= 48 h.

Frozen round-15 signals and kernel (81 rules x long/short x exits A/B/C at 1H, entry at the bar close, cost
0.14 %, funding paid, 1R per trade). Every trade goes to one bucket by the close time of its signal bar (UTC):
  session A = 21:00-07:59 (Asia), E = 08:00-12:59 (Europe), U = 13:00-20:59 (US)
  x  WD = Monday..Friday, WE = Saturday / Sunday            -> 6 buckets.
Series: 36 pools (family M/R/P/G/K/C x side x exit) x 6 buckets = 216.
H_SS: round-8 reality check on the 50-coin daily raw R sum of each series (trades booked on the entry day,
circular 5-day blocks, 5,000 draws, >= 300 trades), alpha 0.05. Pass = adjusted p < 0.05 AND raw R per trade
> 0 in 2020-23 and in 2024-25.
Secondary (no verdict): raw R per trade of all long / all short trades per bucket; per-year raw R of the top
series; the same pool's other buckets.
Dry run (FC_DRY_COINS=50 FC_DRY_SEED=s): every rule's signals replaced by random bars at the same rate - the
baseline of entering at random inside each bucket.
A pass here is on the 50 coins only (selected for later success): it would still need the 54 new coins and 2026.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prereg_ta_fewcoins as F  # noqa: E402  (frozen round 15; parses the command line: mode [dry], env FC_DRY_COINS / FC_DRY_SEED)

T, X = F.T, F.X
MODE, DRY = F.MODE, F.DRY
ALPHA, SEED, MIN_TR, N_RC = 0.05, 20261212, 300, 5000
BUCKETS = [f'{s}-{d}' for s in 'AEU' for d in ('WD', 'WE')]
SERIES = [(p, b) for p in F.PS for b in BUCKETS]
ND = (T.END - T.START).days


def bucket(close_t):
    """Bucket index (0..5) of every bar from its close time (UTC)."""
    hr, wd = close_t.hour.values, close_t.dayofweek.values
    ses = np.where((hr >= 8) & (hr < 13), 1, np.where((hr >= 13) & (hr < 21), 2, 0))
    return ses * 2 + (wd >= 5).astype(int)


def build():
    exits = X.EXITS[MODE]
    coins = T.universe()[:F.DRY_COINS] if DRY else T.universe()
    P, B = len(F.PS), len(BUCKETS)
    S, N = np.zeros((ND, P * B)), np.zeros((ND, P * B))
    for ci, b in enumerate(coins):
        arr, sig, close_t = F.coin_signals(b, MODE, ci)
        day = ((close_t - T.START) / pd.Timedelta(days=1)).astype(int).values
        bk = bucket(close_t)
        for side, s in (('L', 1), ('S', -1)):
            for ename, slm, tpm, hold in exits:
                for r in F.RULES:
                    idx, out = T.run_system(sig[(r, side)], s, *arr, slm, tpm, hold, T.COST, T.WARM)
                    if len(idx):
                        col = F.PID[(F.FAMILY[r], side, ename)] * B + bk[idx]
                        flat = day[idx] * (P * B) + col
                        S += np.bincount(flat, out, minlength=ND * P * B)[:ND * P * B].reshape(ND, P * B)
                        N += np.bincount(flat, minlength=ND * P * B)[:ND * P * B].reshape(ND, P * B)
        print(f'  {b}', flush=True)
    return S, N


def rc(D, ok, rng):
    n = len(D)
    W = T.block_weights(n, N_RC, rng)
    mu, se = D.mean(0), D.std(0, ddof=1) / np.sqrt(n)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(ok & (se > 0), mu / se, np.nan)
        tb = np.where((ok & (se > 0))[None, :], ((W @ D) / W.sum(1)[:, None] - mu[None, :]) / se[None, :], -np.inf)
    mx = tb.max(1)
    return t, np.array([(mx >= x).mean() if np.isfinite(x) else np.nan for x in t]), np.quantile(mx, 1 - ALPHA)


def report(S, N):
    days = pd.DatetimeIndex(T.START + pd.to_timedelta(np.arange(ND), 'D'))
    keep = np.arange(ND) >= T.FIRST_DAY
    early, late = keep & (days < T.SPLIT), keep & (days >= T.SPLIT)
    ok = N[keep].sum(0) >= MIN_TR
    t, p_adj, crit = rc(S[keep], ok, np.random.default_rng(SEED))
    per = lambda m: S[m].sum(0) / np.maximum(N[m].sum(0), 1)  # noqa: E731
    ce, cl, ca = per(early), per(late), per(keep)
    passed = (p_adj < ALPHA) & (ce > 0) & (cl > 0) & ok
    tag = ('DRY ' if DRY else '') + MODE
    print(f'\n=== H_SS [{tag}]: {int(keep.sum())} days, {len(SERIES)} series ({int(ok.sum())} with >= {MIN_TR} trades) ===')
    print(f'  critical t: {crit:.2f}   max t: {np.nanmax(t):.2f}   adjusted p < {ALPHA}: {int((p_adj < ALPHA).sum())}   '
          f'both periods > 0: {int(((ce > 0) & (cl > 0) & ok).sum())}   PASS: {int(passed.sum())}')
    B = len(BUCKETS)
    for i in np.argsort(-np.nan_to_num(t, nan=-99))[:12]:
        p, b = SERIES[i]
        yr = ' '.join(f'{y}:{S[keep & (days.year == y), i].sum()/max(N[keep & (days.year == y), i].sum(), 1):+.3f}' for y in range(2020, 2026))
        oth = ' '.join(f'{BUCKETS[j]}:{ca[i - i % B + j]:+.3f}' for j in range(B))
        print(f'   {"|".join(p)} {b}  t={t[i]:+.2f} p_adj={p_adj[i]:.3f} n={int(N[keep, i].sum()):7d} R/trade={ca[i]:+.3f} ({ce[i]:+.3f} / {cl[i]:+.3f})  {yr}'
              + ('  PASS' if passed[i] else '') + f'\n        same pool, all buckets: {oth}')
    print('  all trades per bucket, raw R per trade 2020-23 / 2024-25:')
    for side in 'LS':
        cols = np.array([p[1] == side for p, _ in SERIES])
        for j, b in enumerate(BUCKETS):
            m = cols & (np.arange(len(SERIES)) % B == j)
            print(f'   {side} {b}: n={int(N[keep][:, m].sum()):8d}  {S[early][:, m].sum()/N[early][:, m].sum():+.4f} / {S[late][:, m].sum()/N[late][:, m].sum():+.4f}')
    print(f"  -> H_SS [{tag}]: {'PASS' if passed.any() else 'FAIL'}")
    if not DRY:
        pd.DataFrame({'series': ['|'.join(p) + '|' + b for p, b in SERIES], 't': t, 'p_adj': p_adj, 'n': N[keep].sum(0),
                      'R': ca, 'early': ce, 'late': cl, 'pass': passed}).to_csv(
            os.path.join(T.ROOT, 'scripts', f'ta_session_SS_{MODE}_tests.csv'), index=False)


def selftest():
    ts = pd.DatetimeIndex(['2024-03-01 21:00', '2024-03-02 07:00', '2024-03-04 08:00', '2024-03-04 12:00', '2024-03-04 13:00',
                           '2024-03-03 20:00', '2024-03-04 00:00', '2024-03-09 00:00'])
    assert list(bucket(ts)) == [0, 1, 2, 2, 4, 5, 0, 1], list(bucket(ts))      # Fri 21h A-WD, Sat 07h A-WE, Mon 08h/12h E-WD, Mon 13h U-WD, Sun 20h U-WE, Mon 00h A-WD, Sat 00h A-WE
    P, B = 3, len(BUCKETS)
    day, col, out = np.array([0, 0, 1, 1, 1]), np.array([0, 7, 7, 17, 7]), np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    A = np.bincount(day * (P * B) + col, out, minlength=2 * P * B).reshape(2, P * B)
    assert A[0, 0] == 1 and A[0, 7] == 2 and A[1, 7] == 8 and A[1, 17] == 4 and A.sum() == 15
    print('SELFTEST OK: bucket() on 8 hand-labelled times, and the day x series booking')


if __name__ == '__main__':
    assert MODE == '1h', 'usage: prereg_ta_session.py 1h [dry]'
    selftest()
    report(*build())
