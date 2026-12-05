"""
PRE-REGISTERED TEST, round 35 LM (RESEARCH_FINDINGS.md "第三十五輪"). DEV DATES ONLY (2020-01..2025-12).
Round 34's long picks entered with a resting limit order below the close instead of at the market.
Usage: prereg_ta_limit.py selftest | dry <seed> | run

Why: rounds 33 and 34 measured the same thing twice: stories picked purely by the data beat an every-bar long
by about +0.04R, which is the taker cost (0.14 % round trip). The picks are dips ("first down bar after a
high-volume advance"), so a buyer can wait lower with a maker order: cheaper fee, no entry slippage, better
price - against the known danger that the orders that fill are the ones that keep falling.
Contamination: the picks are round 34's, whose 2022-25 market-entry results I have seen. A pass only qualifies
for a separately registered 2026 test.

Picks: the frozen round-34 module (models re-fitted every year on the 50 DEV coins' past; long picks only - the
short side had no information). 4H bars, both pools, rows before 2026.
Order: at the close of pick bar t a limit buy rests at close - K x ATR(14, t) for the next 3 bars (12 h).
  Filled in the first of those bars whose low is strictly below the limit, at min(limit, that bar's open).
  Not filled -> cancelled, no trade. While an order rests or a position is open the coin takes no new pick.
Position: stop 3 ATR(t) below the fill (also checked in the fill bar itself: low <= stop -> stopped at the
  stop), otherwise exit at the close 6 bars after the fill bar (24 h; at most 36 h from the pick).
  Cost 0.09 % (maker entry 0.02 %, taker exit 0.05 % + 0.02 % slippage), funding paid from the bar before the
  fill bar, 1R = 3 ATR.
Series: K = 0.25, K = 0.5 (2). Reference: the same order placed at every bar.
H_LM: round-8 reality check on the 104-coin daily raw R sum of 2022-25 (trades booked on the fill day, >= 300
trades in each pool), alpha 0.05.
Pass = adjusted p < 0.05 AND raw R per trade > 0 in 2022-23 and 2024-25 in the 50 pool AND in the 54 pool.
Secondary (no verdict): fill rate; market-entry R of the picks that filled against those that did not; the
same trades at the taker cost of 0.14 %; per-year R.
Calibration (dry <seed>): the picks replaced by the same number of random bars of the same coin and year, sent
through the same orders - it also shows whether the order mechanics alone produce a profit.
"""
import os
import sys

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
DRY_SEED = int(sys.argv[2]) if len(sys.argv) > 2 else None
sys.argv = sys.argv[:1]

import prereg_ta_storymodel as SM  # noqa: E402  (frozen round 34: load, fit_predict, picks)

SH, T, X = SM.SH, SM.T, SM.X
KS, WAIT, SLM, HOLD = (0.25, 0.5), 3, 3.0, 6
COST_MAKER = 0.0002 + T.COST / 2
ALPHA, SEED, MIN_TR, WARM = 0.05, 20261222, 300, SM.WARM
YEARS, D0, ND = SM.YEARS, SM.D0, SM.ND
SERIES = [f'PICK-K{k}' for k in KS] + [f'ALLBAR-K{k}' for k in KS]
NT = len(KS)


@njit(cache=True)
def run_limit(sig, o, h, l, c, atr, fcum, k, wait, slm, hold, cost, first):
    """Returns (fill bar, R, pick bar) of every filled order and the number of orders placed."""
    n = len(c)
    idx, out, src = np.empty(n, np.int64), np.empty(n, np.float64), np.empty(n, np.int64)
    m, busy, placed = 0, -1, 0
    for i in range(first, n - hold - wait):
        if (not sig[i]) or i <= busy:
            continue
        a = atr[i]
        if not (a > 0.0):
            continue
        placed += 1
        lim = c[i] - k * a
        f = -1
        for j in range(i + 1, i + wait + 1):
            if l[j] < lim:
                f = j
                break
        if f < 0:
            busy = i + wait
            continue
        entry = min(lim, o[f])
        risk = slm * a
        sl = entry - risk
        if l[f] <= sl:
            px, j_exit, paid = sl, f, 0.0
        else:
            j_exit = f + hold
            px, paid = c[j_exit], fcum[j_exit] - fcum[f - 1]
            for j in range(f + 1, f + hold + 1):
                if l[j] <= sl:
                    px, j_exit, paid = min(sl, o[j]), j, fcum[j - 1] - fcum[f - 1]
                    break
        idx[m], out[m], src[m] = f, ((px - entry) / entry - cost - paid) / (risk / entry), i
        m, busy = m + 1, j_exit
    return idx[:m], out[:m], src[:m], placed


def trade(D, coins, lo):
    S = {p: np.zeros((ND, len(SERIES))) for p in ('50', '54')}
    N = {p: np.zeros((ND, len(SERIES))) for p in ('50', '54')}
    info = {k: np.zeros(8) for k in KS}        # placed, filled, taker-cost R sum, market R of filled (sum, n), of unfilled (sum, n), spare
    test = D.day.values >= D0[YEARS[0]]
    by, tt, rl = D.groupby('ci').indices, D.t.values, D.rl.values
    for ci, (b, pool, a, atr, fcum, day) in enumerate(coins):
        g = by[ci]
        mkt = np.full(len(day), np.nan)
        mkt[tt[g]] = rl[g]
        for col, (flag, k) in enumerate([(lo, k) for k in KS] + [(test, k) for k in KS]):
            sig = np.zeros(len(day), bool)
            sig[tt[g][flag[g]]] = True
            idx, out, src, placed = run_limit(sig, a['open'], a['high'], a['low'], a['close'], atr, fcum, k, WAIT, SLM, HOLD, COST_MAKER, WARM)
            if len(idx):
                S[pool][:, col] += np.bincount(day[idx], out, minlength=ND + 1)[:ND]
                N[pool][:, col] += np.bincount(day[idx], minlength=ND + 1)[:ND]
            if col < NT:
                tk = run_limit(sig, a['open'], a['high'], a['low'], a['close'], atr, fcum, k, WAIT, SLM, HOLD, T.COST, WARM)[1]
                filled = np.zeros(len(day), bool)
                filled[src] = True
                un = sig & ~filled & np.isfinite(mkt)
                fm = mkt[src][np.isfinite(mkt[src])]
                info[k] += [placed, len(idx), tk.sum(), fm.sum(), len(fm), mkt[un].sum(), un.sum(), 0]
    return S, N, info


def report(S, N, info, tag):
    days = pd.DatetimeIndex(T.START + pd.to_timedelta(np.arange(ND), 'D'))
    keep = np.arange(ND) >= D0[YEARS[0]]
    early, late = keep & (days < T.SPLIT), keep & (days >= T.SPLIT)
    per = lambda p, m: S[p][m].sum(0) / np.maximum(N[p][m].sum(0), 1)  # noqa: E731
    cells = np.vstack([per('50', early), per('50', late), per('54', early), per('54', late)])
    D = (S['50'] + S['54'])[keep][:, :NT]
    ok = ((N['50'][keep].sum(0) >= MIN_TR) & (N['54'][keep].sum(0) >= MIN_TR))[:NT]
    SH.ALPHA = ALPHA
    t, p_adj, crit = SH.rc(D, ok, np.random.default_rng(SEED))
    cpos = (cells[:, :NT] > 0).all(0) & ok
    passed = (p_adj < ALPHA) & cpos
    print(f'\n=== H_LM [{tag}]: {int(keep.sum())} test days (2022-25), {NT} series ===')
    print(f'  critical t: {crit:.2f}   max t: {np.nanmax(t) if ok.any() else np.nan:.2f}   adjusted p < {ALPHA}: {int((p_adj < ALPHA).sum())}   four cells > 0: {int(cpos.sum())}   PASS: {int(passed.sum())}')
    for k, nm in enumerate(SERIES):
        tot, ntot = (S['50'] + S['54'])[:, k], (N['50'] + N['54'])[:, k]
        yr = ' '.join(f'{y}:{tot[days.year == y].sum()/max(ntot[days.year == y].sum(), 1):+.3f}' for y in YEARS)
        head = f't={t[k]:+.2f} p_adj={p_adj[k]:.3f}' if k < NT else 'reference           '
        print(f'   {nm:12s} {head} n={int(ntot[keep].sum()):7d} (50:{int(N["50"][keep][:, k].sum())} 54:{int(N["54"][keep][:, k].sum())}) R/trade={tot[keep].sum()/max(ntot[keep].sum(), 1):+.3f}  cells '
              + ' / '.join(f'{x:+.3f}' for x in cells[:, k]) + '  excess ' + ' / '.join(f'{x:+.3f}' for x in cells[:, k] - cells[:, NT + k % NT])
              + f'  {yr}' + ('  PASS' if k < NT and passed[k] else ''))
    for k in KS:
        x = info[k]
        print(f'   K={k}: orders {int(x[0])}, filled {int(x[1])} ({x[1]/max(x[0], 1):.0%}); same trades at taker cost {x[2]/max(x[1], 1):+.3f}R; '
              f'market-entry R of picks that filled {x[3]/max(x[4], 1):+.3f}, that did not {x[5]/max(x[6], 1):+.3f}')
    print(f"  -> H_LM [{tag}]: {'PASS' if passed.any() else 'FAIL'}")


def selftest():
    n = 40
    o = np.full(n, 100.0)
    h, l, c = o + 0.5, o - 0.5, o.copy()
    atr, fc = np.full(n, 2.0), np.zeros(n)
    sig = np.zeros(n, bool)
    sig[5] = True
    args = lambda: (sig, o, h, l, c, atr, fc, 0.5, 3, 3.0, 6, 0.0009, 0)  # noqa: E731
    assert len(run_limit(*args())[0]) == 0 and run_limit(*args())[3] == 1            # limit 99.0, lows 99.5: never filled
    l[7] = 99.0
    assert len(run_limit(*args())[0]) == 0                                           # a touch is not a fill
    l[7] = 98.9
    c[13] = 101.0
    idx, out, src, _ = run_limit(*args())
    assert idx[0] == 7 and src[0] == 5 and abs(out[0] - ((101.0 - 99.0) / 99.0 - 0.0009) / (6.0 / 99.0)) < 1e-12   # filled at the limit, exit 6 bars after the fill
    o[7] = 98.0
    l[7] = 97.5
    idx, out, _, _ = run_limit(*args())
    assert abs(out[0] - ((101.0 - 98.0) / 98.0 - 0.0009) / (6.0 / 98.0)) < 1e-12     # gap below the limit: filled at the open
    o[7], l[7] = 100.0, 92.9
    idx, out, _, _ = run_limit(*args())
    assert abs(out[0] - ((93.0 - 99.0) / 99.0 - 0.0009) / (6.0 / 99.0)) < 1e-12      # stopped inside the fill bar
    l[7], l[9], o[9] = 98.9, 92.0, 99.5
    idx, out, _, _ = run_limit(*args())
    assert abs(out[0] - ((93.0 - 99.0) / 99.0 - 0.0009) / (6.0 / 99.0)) < 1e-12      # stopped two bars later
    l[9] = 99.5
    fc2 = np.cumsum(np.full(n, 0.0001))
    idx, out, _, _ = run_limit(sig, o, h, l, c, atr, fc2, 0.5, 3, 3.0, 6, 0.0009, 0)
    assert abs(out[0] - ((101.0 - 99.0) / 99.0 - 0.0009 - 0.0007) / (6.0 / 99.0)) < 1e-12   # funding of 7 bars (fill bar included)
    sig[6] = sig[8] = sig[14] = True
    assert list(run_limit(*args())[2]) == [5]                                        # picks while busy are skipped; bar 14 (after the exit at 13) rests unfilled
    assert abs(COST_MAKER - 0.0009) < 1e-12
    print('SELFTEST OK: no fill on a touch, fill at limit / at a gap open, stop in the fill bar and later, funding, busy rule, cost 0.09 %')


if __name__ == '__main__':
    if MODE == 'selftest':
        selftest()
    else:
        D, coins = SM.load()
        pl, ps = SM.fit_predict(D)
        lo, _ = SM.picks(D, pl, ps, DRY_SEED if MODE == 'dry' else None)
        report(*trade(D, coins, lo), f'dry{DRY_SEED}' if MODE == 'dry' else 'REAL')
