"""
PRE-REGISTERED TEST, round 27 MT (RESEARCH_FINDINGS.md "第二十七輪"). DEV DATES ONLY (2020-01..2025-12).
Multi-day breakout taken at the first 4H close, long only, held 24 / 48 h. Usage: prereg_ta_earlybreak.py selftest | dry <seed> | run

Why: round 24 (daily bars) left one family mildly positive in both coin pools: breakout longs held two days
(don24 +0.050R, don168 +0.093R; best t 2.66 against 4.14). The pullback study of 2026-09-30 showed that the
profit of a breakout sits in the trades that leave at once, so entry speed matters. Here the same multi-day
breakout is entered at the first 4H close above the level instead of the daily close, with or without a
volume condition, and only 8 series are tested.
THE 8 SERIES WERE CHOSEN AFTER SEEING ROUND 24 ON THE SAME DATES: a pass here is contaminated by that
selection and only qualifies the series for a separately registered 2026 test.

4H bars (frozen builders), both pools (50 DEV coins, 54 new coins, rows before 2026). Long only.
Signal: the 4H close crosses above the highest high of the previous N x 6 bars (N = 24 or 168 days);
  variant LOUD also needs the bar's volume > 2 x the mean of the previous 24 bars.
Exit: stop 3 ATR(14, 4H), no target, exit at the close after 6 or 12 bars (24 / 48 h). Entry at the signal
bar's close, cost 0.14 %, funding paid, one trade per series per coin at a time, 1R = 3 ATR (frozen kernel).
Series: N {24, 168} x {ANY, LOUD} x hold {6, 12} = 8. Reference: ALLBAR long with the same exits.
H_MT: round-8 reality check on the 104-coin daily raw R sum (>= 300 trades in each pool), alpha 0.05.
Pass = adjusted p < 0.05 AND raw R per trade > 0 in 2020-23 and 2024-25 in the 50 pool AND in the 54 pool.
Secondary (no verdict): excess over ALLBAR (same exit, same pool and period), per-year raw R.
Calibration (dry <seed>): each signal replaced by random bars at the same rate per coin.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
DRY_SEED = int(sys.argv[2]) if len(sys.argv) > 2 else None
sys.argv = sys.argv[:1]

import prereg_short_both as SH  # noqa: E402  (frozen round 22: frame_new, NEW, rc)

T, X = SH.T, SH.X
EXITS = [('H6', 3.0, 0.0, 6), ('H12', 3.0, 0.0, 12)]
SIGS = [(n, v) for n in (24, 168) for v in ('ANY', 'LOUD')]
SERIES = [(f'brk{n}d', v, e[0]) for n, v in SIGS for e in EXITS] + [('ALLBAR', '-', e[0]) for e in EXITS]
NT = 8                                                   # the tested series; the last two are the reference
ALPHA, SEED, MIN_TR, WARM = 0.05, 20261214, 300, 168 * 6 + 20
ND = SH.ND


def signals(df, rng=None):
    h, c, v = df['high'], df['close'], df['volume']
    loud = (v > 2 * v.rolling(24).mean().shift(1)).values
    out = {}
    for n in (24, 168):
        hh = h.rolling(n * 6).max().shift(1)
        brk = ((c > hh) & (c.shift(1) <= hh.shift(1))).values
        out[(n, 'ANY')], out[(n, 'LOUD')] = brk, brk & loud
    if rng is not None:
        out = {k: rng.random(len(df)) < x[WARM:].mean() for k, x in out.items()}
    return {k: np.ascontiguousarray(x) for k, x in out.items()}


def build(dry_seed=None):
    S = {p: np.zeros((ND, len(SERIES))) for p in ('50', '54')}
    N = {p: np.zeros((ND, len(SERIES))) for p in ('50', '54')}
    todo = [(b, '50') for b in SH.universe()] + [(b, '54') for b in SH.NEW]
    for ci, (b, pool) in enumerate(todo):
        df, a, atr, fcum, close_t = X.coin_frame(b, '4h') if pool == '50' else SH.frame_new(b)
        o, h, l, c = a['open'], a['high'], a['low'], a['close']
        sig = signals(df, np.random.default_rng(1000 * (1 + dry_seed) + ci) if dry_seed is not None else None)
        day = ((close_t - T.START) / pd.Timedelta(days=1)).astype(int).values
        k = 0
        for key in SIGS + ['ALL']:
            for _, slm, tpm, hold in EXITS:
                s = np.ones(len(c), bool) if key == 'ALL' else sig[key]
                idx, out = T.run_system(s, 1, o, h, l, c, atr, fcum, slm, tpm, hold, T.COST, WARM)
                if len(idx):
                    S[pool][:, k] += np.bincount(day[idx], out, minlength=ND + 1)[:ND]
                    N[pool][:, k] += np.bincount(day[idx], minlength=ND + 1)[:ND]
                k += 1
    return S, N


def report(S, N, tag):
    days = pd.DatetimeIndex(T.START + pd.to_timedelta(np.arange(ND), 'D'))
    keep = np.arange(ND) >= WARM // 6
    early, late = keep & (days < T.SPLIT), keep & (days >= T.SPLIT)
    per = lambda p, m: S[p][m].sum(0) / np.maximum(N[p][m].sum(0), 1)  # noqa: E731
    cells = np.vstack([per('50', early), per('50', late), per('54', early), per('54', late)])
    D = (S['50'] + S['54'])[keep][:, :NT]
    n = (N['50'] + N['54'])[keep].sum(0)
    ok = ((N['50'][keep].sum(0) >= MIN_TR) & (N['54'][keep].sum(0) >= MIN_TR))[:NT]
    SH.ALPHA = ALPHA
    t, p_adj, crit = SH.rc(D, ok, np.random.default_rng(SEED))
    cpos = (cells[:, :NT] > 0).all(0) & ok
    passed = (p_adj < ALPHA) & cpos
    print(f'\n=== H_MT [{tag}]: {len(D)} days, {NT} series ({int(ok.sum())} with enough trades) ===')
    print(f'  critical t: {crit:.2f}   max t: {np.nanmax(t):.2f}   adjusted p < {ALPHA}: {int((p_adj < ALPHA).sum())}   four cells > 0: {int(cpos.sum())}   PASS: {int(passed.sum())}')
    for k in range(len(SERIES)):
        ref = NT + k % 2
        tot = (S['50'] + S['54'])[:, k]
        ntot = (N['50'] + N['54'])[:, k]
        yr = ' '.join(f'{y}:{tot[keep & (days.year == y)].sum()/max(ntot[keep & (days.year == y)].sum(), 1):+.3f}' for y in range(2020, 2026))
        head = f't={t[k]:+.2f} p_adj={p_adj[k]:.3f}' if k < NT else 'reference           '
        print(f'   {"|".join(SERIES[k]):18s} {head} n={int(n[k]):7d} R/trade={tot[keep].sum()/max(n[k], 1):+.3f}  cells '
              + ' / '.join(f'{x:+.3f}' for x in cells[:, k]) + '  excess ' + ' / '.join(f'{x:+.3f}' for x in cells[:, k] - cells[:, ref])
              + f'  {yr}' + ('  PASS' if k < NT and passed[k] else ''))
    print(f"  -> H_MT [{tag}]: {'PASS' if passed.any() else 'FAIL'}")


def selftest():
    df, a, atr, fcum, close_t = X.coin_frame('ETH', '4h')
    sig = signals(df)
    h, c, v = a['high'], a['close'], df['volume'].values
    for n in (24, 168):
        for i in np.where(sig[(n, 'ANY')])[0][[5, 40, -3]]:
            assert c[i] > h[i - n * 6:i].max() and c[i - 1] <= h[i - 1 - n * 6:i - 1].max()
        for i in np.where(sig[(n, 'LOUD')])[0][[2, -2]]:
            assert sig[(n, 'ANY')][i] and v[i] > 2 * v[i - 24:i].mean()
    t = len(df) - 300
    part = signals(df.iloc[:t + 1])
    assert all(part[k][t] == sig[k][t] for k in sig)
    print(f'SELFTEST OK: breakout and volume conditions by hand, no look-ahead; ETH signals {[int(x.sum()) for x in sig.values()]}')


if __name__ == '__main__':
    if MODE == 'selftest':
        selftest()
    else:
        seed = DRY_SEED if MODE == 'dry' else None
        report(*build(seed), f'dry{seed}' if MODE == 'dry' else 'REAL')
