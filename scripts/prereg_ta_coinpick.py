"""
PRE-REGISTERED TEST, round 39 CP (RESEARCH_FINDINGS.md "第三十九輪"). DEV DATES ONLY (2020-01..2025-12).
Round 34's long picks, traded only on the coins where those picks earned the most in the past.
Usage: prereg_ta_coinpick.py selftest | counts | calib <n> | run

Why: the user accepts a strategy that works on a few coins only. Rounds 33-38 found the model's long picks
worth +0.01R net over all 104 coins. If the edge lives in particular coins and stays there, picking the coins
by their own past results should raise it. Round 15 did this with fixed rules and it did not carry over; this
is the same question for the data-driven picks.
Contamination: the picks are round 34's, whose pooled 2022-25 results I have seen (never per coin). A pass
only qualifies for a separately registered 2026 test.

Picks and trades: the frozen round-34 module, long side (market entry at the close, stop 3 ATR, exit after 6
bars, cost 0.14 %, one trade per coin at a time), every coin of both pools, test years 2022-25.
Coin selection, for each year y = 2023, 2024, 2025 and separately in each pool: among the coins with >= 30 of
these trades entered from 2022 until 2 days before year y, the 5 with the highest t of the trade R
(mean / standard error). In year y only those 5 coins are traded. (2022 has no past trades and is not tested.)
Series: TOP5 (one series, 10 coins a year). Reference: the picks on all coins in 2023-25.
H_CP: round-8 reality check on the daily raw R sum of 2023-25 (>= 300 trades in each pool), alpha 0.05.
Pass = adjusted p < 0.05 AND raw R per trade > 0 in 2023 and in 2024-25 in the 50 pool AND in the 54 pool.
Secondary (no verdict): the coins selected each year with their past and next-year R; rank correlation of a
coin's past t with its next-year R.
Calibration (calib <n>): the 5 coins of each pool and year drawn at random among the eligible coins.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
NCAL = int(sys.argv[2]) if len(sys.argv) > 2 else 0
sys.argv = sys.argv[:1]

import prereg_ta_storymodel as SM  # noqa: E402  (frozen round 34: load, fit_predict)

SH, T = SM.SH, SM.T
D0, ND = SM.D0, SM.ND
TEST = (2023, 2024, 2025)
TOPK, MIN_PAST, GAP_DAYS = 5, 30, 2
ALPHA, SEED, MIN_TR = 0.05, 20261226, 300


def coin_trades(D, coins, lo):
    """[(coin, pool, entry day, R)] of the long picks, every coin."""
    by, tt = D.groupby('ci').indices, D.t.values
    out = []
    for ci, (b, pool, a, atr, fcum, day) in enumerate(coins):
        g = by[ci]
        sig = np.zeros(len(day), bool)
        sig[tt[g][lo[g]]] = True
        idx, r = T.run_system(sig, 1, a['open'], a['high'], a['low'], a['close'], atr, fcum, 3.0, 0.0, 6, T.COST, SM.WARM)
        out.append((b, pool, day[idx], r))
    return out


def past_t(day, r, y):
    m = (day >= D0[2022]) & (day < D0[y] - GAP_DAYS)
    if m.sum() < MIN_PAST or r[m].std(ddof=1) == 0:
        return np.nan
    return r[m].mean() / (r[m].std(ddof=1) / np.sqrt(m.sum()))


def select(tr, rng=None):
    """{(year, pool): [index into tr]}"""
    sel = {}
    for y in TEST:
        for pool in ('50', '54'):
            cand = [(past_t(d, r, y), i) for i, (b, p, d, r) in enumerate(tr) if p == pool]
            cand = [(t, i) for t, i in cand if np.isfinite(t)]
            if rng is None:
                sel[(y, pool)] = [i for _, i in sorted(cand, key=lambda x: (-x[0], x[1]))[:TOPK]]
            else:
                sel[(y, pool)] = list(rng.choice([i for _, i in cand], min(TOPK, len(cand)), replace=False))
    return sel


def book(tr, sel):
    S = {p: np.zeros((ND, 2)) for p in ('50', '54')}
    N = {p: np.zeros((ND, 2)) for p in ('50', '54')}
    for i, (b, pool, day, r) in enumerate(tr):
        for y in TEST:
            m = (day >= D0[y]) & (day < D0[y + 1])
            for col, use in ((0, i in sel[(y, pool)]), (1, True)):
                if use and m.any():
                    S[pool][:, col] += np.bincount(day[m], r[m], minlength=ND + 1)[:ND]
                    N[pool][:, col] += np.bincount(day[m], minlength=ND + 1)[:ND]
    return S, N


def report(S, N, tag, quiet=False):
    days = pd.DatetimeIndex(T.START + pd.to_timedelta(np.arange(ND), 'D'))
    keep = np.arange(ND) >= D0[TEST[0]]
    early, late = keep & (days < T.SPLIT), keep & (days >= T.SPLIT)
    per = lambda p, m: S[p][m].sum(0) / np.maximum(N[p][m].sum(0), 1)  # noqa: E731
    cells = np.vstack([per('50', early), per('50', late), per('54', early), per('54', late)])
    D = (S['50'] + S['54'])[keep][:, :1]
    ok = ((N['50'][keep].sum(0) >= MIN_TR) & (N['54'][keep].sum(0) >= MIN_TR))[:1]
    SH.ALPHA = ALPHA
    t, p_adj, crit = SH.rc(D, ok, np.random.default_rng(SEED))
    cpos = (cells[:, :1] > 0).all(0) & ok
    passed = bool(((p_adj < ALPHA) & cpos).any())
    if quiet:
        return passed, float(t[0]), crit, bool(cpos[0])
    print(f'\n=== H_CP [{tag}]: {int(keep.sum())} test days (2023-25) ===')
    print(f'  critical t: {crit:.2f}   t: {t[0]:+.2f}   adjusted p: {p_adj[0]:.3f}   four cells > 0: {bool(cpos[0])}')
    for k, nm in enumerate(['TOP5', 'ALL COINS']):
        tot, ntot = (S['50'] + S['54'])[:, k], (N['50'] + N['54'])[:, k]
        yr = ' '.join(f'{y}:{tot[days.year == y].sum()/max(ntot[days.year == y].sum(), 1):+.3f}({int(ntot[days.year == y].sum())})' for y in TEST)
        print(f'   {nm:9s} n={int(ntot[keep].sum()):6d} (50:{int(N["50"][keep][:, k].sum())} 54:{int(N["54"][keep][:, k].sum())}) R/trade={tot[keep].sum()/max(ntot[keep].sum(), 1):+.3f}  cells (2023 / 2024-25 per pool) '
              + ' / '.join(f'{x:+.3f}' for x in cells[:, k]) + f'  {yr}')
    print(f"  -> H_CP [{tag}]: {'PASS' if passed else 'FAIL'}")


def describe(tr, sel):
    from scipy.stats import spearmanr
    print('\n  selected coins: past t, past R -> R in the test year (trades)')
    for y in TEST:
        m = lambda d, lo, hi: (d >= lo) & (d < hi)  # noqa: E731
        for pool in ('50', '54'):
            parts = []
            for i in sel[(y, pool)]:
                b, _, d, r = tr[i]
                pa, nx = m(d, D0[2022], D0[y] - GAP_DAYS), m(d, D0[y], D0[y + 1])
                parts.append(f'{b} t{past_t(d, r, y):+.1f} {r[pa].mean():+.2f}->{r[nx].mean() if nx.any() else np.nan:+.2f}({int(nx.sum())})')
            print(f'   {y} {pool}: ' + '   '.join(parts))
        xs = [(past_t(d, r, y), r[m(d, D0[y], D0[y + 1])].mean()) for b, p, d, r in tr if np.isfinite(past_t(d, r, y)) and m(d, D0[y], D0[y + 1]).sum() >= 10]
        rho = spearmanr([x[0] for x in xs], [x[1] for x in xs])
        print(f'   {y}: rank correlation of past t with next-year R over {len(xs)} coins: {rho[0]:+.2f} (p {rho[1]:.2f})')


def selftest():
    day = np.r_[np.full(40, D0[2022] + 5), np.full(40, D0[2023] - 1), D0[2023] + 3]
    r = np.r_[np.tile([0.5, 0.1], 20), np.full(40, -9.0), 7.0]
    assert abs(past_t(day, r, 2023) - 0.3 / (r[:40].std(ddof=1) / np.sqrt(40))) < 1e-12        # trades inside the 2-day gap and later are not seen
    assert np.isnan(past_t(day[:20], r[:20], 2023))                                             # fewer than 30 past trades
    mk = lambda mu: (np.r_[np.full(40, D0[2022] + 5), D0[2023] + 3, D0[2024] + 3], np.r_[np.tile([mu + 0.2, mu - 0.2], 20), 1.0, 2.0])  # noqa: E731
    tr = [(f'c{i}', '50', *mk(mu)) for i, mu in enumerate([0.1, 0.5, -0.2, 0.3, 0.0, 0.4, 0.2])] + [('n0', '54', *mk(0.1))]
    sel = select(tr)
    assert sorted(sel[(2023, '50')]) == [0, 1, 3, 5, 6] and sel[(2023, '54')] == [7]
    S, N = book(tr, sel)
    assert N['50'][:, 0].sum() == 5 * 3 - 5 and N['50'][:, 1].sum() == 7 * 2 and S['50'][D0[2023] + 3, 0] == 5.0   # only 2023-25 trades are booked (2025 has none here)
    print('SELFTEST OK: past t ignores the gap and later trades, minimum past trades, top 5 per pool, booking of the test years only')


if __name__ == '__main__':
    if MODE == 'selftest':
        selftest()
    else:
        D, coins = SM.load()
        pl, ps = SM.fit_predict(D)
        tr = coin_trades(D, coins, pl > 0)
        if MODE == 'counts':                                   # counts only
            for y in TEST:
                print(f'  {y}: eligible coins 50 pool {sum(np.isfinite(past_t(d, r, y)) for b, p, d, r in tr if p == "50")}, 54 pool {sum(np.isfinite(past_t(d, r, y)) for b, p, d, r in tr if p == "54")}')
        elif MODE == 'calib':
            rng = np.random.default_rng(39000)
            res = [report(*book(tr, select(tr, rng)), '', quiet=True) for _ in range(NCAL)]
            print(f'CALIB: {sum(x[0] for x in res)} of {NCAL} pass; t range {min(x[1] for x in res):+.2f}..{max(x[1] for x in res):+.2f} (median {np.median([x[1] for x in res]):+.2f}); crit {min(x[2] for x in res):.2f}..{max(x[2] for x in res):.2f}; four cells > 0 in {sum(x[3] for x in res)}')
        else:
            sel = select(tr)
            report(*book(tr, sel), 'REAL')
            describe(tr, sel)
