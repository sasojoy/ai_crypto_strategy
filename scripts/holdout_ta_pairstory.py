"""
2026 ONE-SHOT for round 42's series "short coin / long BTC, 5 days" (RESEARCH_FINDINGS.md "第四十二輪",
section "2026 一次性檢定", registered before running). Usage: holdout_ta_pairstory.py check | run

Round 42 did NOT pass on 2022-25 (t 2.21 vs 2.67). This is the single look at unseen dates for its best
series, chosen by its t (S H5: +0.181R, four cells positive). Not a confirmation of a passer.
System (unchanged): daily bars, story of the coin / BTC ratio (13 numbers), boosted model fitted on the
50-pool coins' days closing at least 8 days before 2026-01-01, traded when prediction > 0 and above the 95th
percentile of the training predictions; short coin / long BTC, equal notional, at the daily close; 1R = 3 x
mean |daily change of the ratio| (14 d); exit at the close 5 days later or at the first close 1R against;
0.28 % + funding of both legs; one trade per coin at a time; 103 coins.
2026 trades: entry-day close from 2026-01-01 with a complete 5-day window (data to 2026-11-25).
Reading (fixed, same as the book-H7 one-shot):
  CONFIRMED  block-bootstrap p < 0.05 on the daily raw R sum of 2026 AND raw R per trade > 0 in both pools
  CONSISTENT (not a confirmation) both pools > 0 and annualised daily Sharpe >= 0.6
  NOT HELD   otherwise
Descriptive only: the other five series, the every-day reference of S H5, months.
`check` prints the dev pipeline check (S H5 2022-25 must reproduce 4,649 trades, +0.181R) and the error rates
of the readings on pseudo-years built from 20-day blocks of the dev series; no 2026 number. Run once.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
sys.argv = sys.argv[:1]

import holdout_ta_swingbook as H  # noqa: E402  (extended daily frames, fit_predict over 2022-26, readings)
import prereg_ta_pairstory as PS  # noqa: E402  (frozen round 42 kernels)

SW, T, DB = H.SW, H.T, H.DB
FEATS, HOLDS, SERIES, NT, WARM = SW.FEATS, SW.HOLDS, SW.SERIES, SW.NT, SW.WARM
D0, ND2 = H.D0, H.ND2
PRIMARY = SERIES.index(('S', 5))
DEV_N, DEV_R = 4649, 0.181
H.SEED = 20261230


def load():
    dfb, ab, _, fb_all, ctb = H.frame('BTC', False)
    bt = pd.DataFrame(SW.moves(ab['close'], dfb['volume'].values)[:, [0, 1, 2, 3, 7]], index=ctb, columns=FEATS[8:])
    bclose, bfund = pd.Series(ab['close'], index=ctb), pd.Series(fb_all, index=ctb)
    coins, frames = [], []
    names = [(b, '50') for b in DB.universe() if b != 'BTC'] + [(b, '54') for b in DB.NEW if b != 'BTC']
    for ci, (name, pool) in enumerate(names):
        df, a, atr, fcum, close_t = H.frame(name, pool == '54')
        assert close_t.isin(ctb).all(), name
        b = np.ascontiguousarray(bclose.reindex(close_t).values)
        fb = np.ascontiguousarray(bfund.reindex(close_t).values)
        c = a['close']
        lq = np.ascontiguousarray(np.log(c / b))
        u = np.ascontiguousarray(PS.unit(lq))
        fc = np.ascontiguousarray(fcum)
        F = np.column_stack([SW.moves(c / b, df['volume'].values), bt.reindex(close_t).values])
        day = ((close_t - T.START) / pd.Timedelta(days=1)).astype(int).values
        coins.append((name, pool, c, b, lq, u, fc, fb, day))
        d = pd.DataFrame(F, columns=FEATS)
        d['ci'], d['pool'], d['t'], d['day'] = ci, pool, np.arange(len(d)), day
        for s, side in (('L', 1), ('S', -1)):
            for h in HOLDS:
                d[f'r{s}{h}'] = PS.every(side, c, b, lq, u, fc, fb, h, PS.COST, WARM)
        frames.append(d[np.isfinite(F).all(1)])
    return pd.concat(frames, ignore_index=True), coins


def trade(D, coins, picks):
    """(ND2 + 1, NT + 1) per pool: the six series, then the every-day reference of the primary series."""
    S = {p: np.zeros((ND2 + 1, NT + 1)) for p in ('50', '54')}
    N = {p: np.zeros((ND2 + 1, NT + 1)) for p in ('50', '54')}
    by, tt, dd = D.groupby('ci').indices, D.t.values, D.day.values
    for ci, (name, pool, c, b, lq, u, fc, fb, day) in enumerate(coins):
        g = by.get(ci)
        if g is None:
            continue
        for k in range(NT + 1):
            s, h = SERIES[k] if k < NT else SERIES[PRIMARY]
            flag = picks[g, k] if k < NT else dd[g] >= D0[2022]
            m = flag & ~((dd[g] > D0[2026] - h) & (dd[g] < D0[2026]))        # dev could not trade the last h days of 2025
            sig = np.zeros(len(day), np.bool_)
            sig[tt[g][m]] = True
            idx, out = PS.run_pairs(sig, 1 if s == 'L' else -1, c, b, lq, u, fc, fb, h, PS.COST, WARM)
            if len(idx):
                S[pool][:, k] += np.bincount(day[idx], out, minlength=ND2 + 1)
                N[pool][:, k] += np.bincount(day[idx], minlength=ND2 + 1)
    return S, N


def dev_check(S, N):
    m = slice(D0[2022], D0[2026])
    n = int(N['50'][m, PRIMARY].sum() + N['54'][m, PRIMARY].sum())
    r = (S['50'][m, PRIMARY].sum() + S['54'][m, PRIMARY].sum()) / n
    print(f'DEV PIPELINE CHECK (S H5, 2022-25, extended frames): {n} trades, {r:+.3f}R  (round 42: {DEV_N}, {DEV_R:+.3f}R)')
    assert n == DEV_N and abs(r - DEV_R) < 0.0006, 'dev run not reproduced'
    return (S['50'] + S['54'])[m, PRIMARY]


def report(S, N):
    days = pd.DatetimeIndex(T.START + pd.to_timedelta(np.arange(ND2 + 1), 'D'))
    hp = SERIES[PRIMARY][1]
    m = (np.arange(ND2 + 1) >= D0[2026]) & (np.arange(ND2 + 1) <= ND2 - hp)
    print(f'\n=== 2026 ONE-SHOT: entry days {days[m][0].date()} .. {days[m][-1].date()} ({int(m.sum())} days) ===')
    mon = days[m].month
    for k in [PRIMARY] + [k for k in range(NT + 1) if k != PRIMARY]:
        s, h = SERIES[k] if k < NT else SERIES[PRIMARY]
        tot, n = (S['50'] + S['54'])[m, k], (N['50'] + N['54'])[m, k]
        t, p = H.pvalue(tot, np.random.default_rng(H.SEED))
        r5, r4 = S['50'][m, k].sum() / max(N['50'][m, k].sum(), 1), S['54'][m, k].sum() / max(N['54'][m, k].sum(), 1)
        tag = 'PRIMARY' if k == PRIMARY else 'every-day reference of the primary' if k == NT else 'descriptive'
        print(f'  {s} H{h} [{tag}] n={int(n.sum())} R/trade={tot.sum() / max(n.sum(), 1):+.3f}  t={t:+.2f} p={p:.3f}  50 pool {r5:+.3f}  54 pool {r4:+.3f}  Sharpe {H.sharpe(tot):+.2f}')
        if k == PRIMARY:
            print('     R sum by month: ' + ' '.join(f'{q}:{tot[mon == q].sum():+.0f}({int(n[mon == q].sum())})' for q in sorted(set(mon))))
            verdict = 'CONFIRMED' if (p < H.ALPHA and r5 > 0 and r4 > 0) else 'CONSISTENT' if (r5 > 0 and r4 > 0 and H.sharpe(tot) >= H.SHARPE) else 'NOT HELD'
    print(f'  -> S H5 on 2026: {verdict}')


if __name__ == '__main__':
    D, coins = load()
    P = H.fit_predict(D)
    S, N = trade(D, coins, np.nan_to_num(P, nan=-1.0) > 0)
    x = dev_check(S, N)
    if MODE == 'check':
        H.error_rates(x, ND2 - SERIES[PRIMARY][1] - D0[2026] + 1)
    else:
        report(S, N)
