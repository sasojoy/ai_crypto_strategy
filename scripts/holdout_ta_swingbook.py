"""
2026 ONE-SHOT for the round-41 book H7 (RESEARCH_FINDINGS.md "第四十一輪", section "2026 一次性檢定",
registered before running). Usage: holdout_ta_swingbook.py selftest | check | run

Rounds 40 and 41 did NOT pass on 2022-25 (t 2.28 vs 2.59; t 2.04 vs 2.15). This is not a confirmation of a
passer: it is the single look at unseen dates for the one book that was positive in all four cells and all
four years of round 41 (book H7, t 1.88). Chosen by that registered criterion, not by its t.

System (nothing changed from rounds 40/41): daily bars, 13 story numbers (coin and BTC, steps of 20/5/2/1
days), for long-7d and short-7d a boosted model fitted on the 50 DEV coins' days closing at least 8 days
before 2026-01-01; a day is traded when the prediction is > 0 and above the 95th percentile of the model's
training predictions; entry at the daily close, stop 3 ATR(14 d), exit at the close 7 days later, 0.14 % +
funding, one trade per series per coin, both pools (50 + 54). Book = long trades + short trades.
2026 trades: entry-day close from 2026-01-01 with a complete 7-day window (data to 2026-11-25).
Reading (fixed here):
  CONFIRMED  block-bootstrap p < 0.05 on the 104-coin daily raw R sum of 2026 (round-8 check, one series)
             AND raw R per trade > 0 in the 50 pool AND in the 54 pool
  CONSISTENT (not a confirmation) both pools > 0 and annualised daily Sharpe of the book >= 0.6 (round-8 reading)
  NOT HELD   otherwise
Descriptive only: books H3 and H5, long / short parts, months.
`check` prints, before any 2026 number: (1) the dev pipeline check - on the extended frames the 2022-25 book
H7 must reproduce round 41 (6,571 trades, +0.081R); (2) the error rates of the readings on pseudo-years
of the 2026 length built from 20-day blocks of the dev book series (as is = power if 2026 is like dev; mean removed = false
positives). `run` repeats (1), then prints 2026. Run once.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
sys.argv = sys.argv[:1]

import prereg_ta_swing as SW  # noqa: E402  (frozen round 40)
import prereg_short_both as SH  # noqa: E402  (rc)
import holdout_short_tlbrk as HT  # noqa: E402  (extended 1H source and funding, END2 = 2026-11-26)

T, DB = SW.T, SW.DB
DAY = pd.Timedelta(days=1)
FEATS, HOLDS, SLM, GAP, QSEL, WARM = SW.FEATS, SW.HOLDS, SW.SLM, SW.GAP_DAYS, SW.QSEL, SW.WARM
YEARS = (2022, 2023, 2024, 2025, 2026)
ND2 = (HT.END2 - T.START).days
D0 = {y: (pd.Timestamp(y, 1, 1) - T.START).days for y in YEARS}
D0[2027] = ND2
PRIMARY, ALPHA, SEED, SHARPE = 7, 0.05, 20261229, 0.6
DEV_N, DEV_R = 6571, 0.081


def frame(b, new):
    """DB.frame on the extended 1H series."""
    src = HT.src_1h(b, new).set_index('timestamp').sort_index()
    grid = pd.date_range(src.index[0], src.index[-1], freq=pd.Timedelta(hours=1))
    if len(grid) != len(src):
        src = src.reindex(grid)
        gap = src['close'].isna()
        src['close'] = src['close'].ffill()
        for k in ('open', 'high', 'low'):
            src[k] = src[k].where(~gap, src['close'])
        src['volume'] = src['volume'].fillna(0.0)
    df = src.resample(DAY).agg(DB.Z.OHLC)
    df = df[src['close'].resample(DAY).count() == 24].rename_axis('timestamp').reset_index()
    assert (np.diff(df.timestamp.values) == np.timedelta64(DAY)).all(), f'{b}: days not contiguous'
    a = {k: np.ascontiguousarray(df[k].values, dtype=np.float64) for k in ('open', 'high', 'low', 'close')}
    atr = np.ascontiguousarray(T.compute_atr(df).values, dtype=np.float64)
    close_t = pd.DatetimeIndex(df.timestamp.values.astype('datetime64[ns]')) + DAY
    f = HT.funding(b, new)
    cs = np.concatenate([[0.0], np.cumsum(f.values)])
    return df, a, atr, cs[np.searchsorted(f.index.values.astype('datetime64[ns]'), close_t.values, side='right')], close_t


def load():
    dfb, ab, _, _, ctb = frame('BTC', False)
    bt = pd.DataFrame(SW.moves(ab['close'], dfb['volume'].values)[:, [0, 1, 2, 3, 7]], index=ctb, columns=FEATS[8:])
    coins, frames = [], []
    for ci, (b, pool) in enumerate([(b, '50') for b in DB.universe()] + [(b, '54') for b in DB.NEW]):
        df, a, atr, fcum, close_t = frame(b, pool == '54')
        F = np.column_stack([SW.moves(a['close'], df['volume'].values), bt.reindex(close_t).values])
        day = ((close_t - T.START) / DAY).astype(int).values
        coins.append((b, pool, a, atr, fcum, day))
        d = pd.DataFrame(F, columns=FEATS)
        d['ci'], d['pool'], d['t'], d['day'] = ci, pool, np.arange(len(d)), day
        for s, side in (('L', 1), ('S', -1)):
            for h in HOLDS:
                d[f'r{s}{h}'] = SW.every_bar(a, atr, fcum, side, h)
        frames.append(d[np.isfinite(F).all(1)])
    return pd.concat(frames, ignore_index=True), coins


def fit_predict(D):
    from sklearn.ensemble import HistGradientBoostingRegressor
    P = np.full((len(D), SW.NT), np.nan)
    X, day, dev = D[FEATS].values, D.day.values, (D.pool == '50').values
    for y in YEARS:
        te = (day >= D0[y]) & (day < D0[y + 1])
        for k, (s, h) in enumerate(SW.SERIES):
            col = D[f'r{s}{h}'].values
            tr = dev & (day < D0[y] - GAP) & np.isfinite(col)
            mdl = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=200, l2_regularization=1.0, random_state=0)
            mdl.fit(X[tr], col[tr])
            P[te, k] = mdl.predict(X[te]) - max(0.0, np.quantile(mdl.predict(X[tr]), QSEL))
    return P


def trade(D, coins, picks):
    """Per pool (ND2, NT) R sums and counts on the entry day. Dev picks of the last H days of 2025 are dropped
    (rounds 40/41 could not trade them: their window ran past the dev data)."""
    S = {p: np.zeros((ND2 + 1, SW.NT)) for p in ('50', '54')}
    N = {p: np.zeros((ND2 + 1, SW.NT)) for p in ('50', '54')}
    by, tt, dd = D.groupby('ci').indices, D.t.values, D.day.values
    for ci, (b, pool, a, atr, fcum, day) in enumerate(coins):
        g = by.get(ci)
        if g is None:
            continue
        for k, (s, h) in enumerate(SW.SERIES):
            m = picks[g, k] & ~((dd[g] > D0[2026] - h) & (dd[g] < D0[2026]))
            sig = np.zeros(len(day), bool)
            sig[tt[g][m]] = True
            idx, out = T.run_system(sig, 1 if s == 'L' else -1, a['open'], a['high'], a['low'], a['close'], atr, fcum, SLM, 0.0, h, T.COST, WARM)
            if len(idx):
                S[pool][:, k] += np.bincount(day[idx], out, minlength=ND2 + 1)
                N[pool][:, k] += np.bincount(day[idx], minlength=ND2 + 1)
    return S, N


def book(S, N, h):
    kl, ks = SW.SERIES.index(('L', h)), SW.SERIES.index(('S', h))
    return {p: S[p][:, kl] + S[p][:, ks] for p in S}, {p: N[p][:, kl] + N[p][:, ks] for p in N}, {p: S[p][:, kl] for p in S}


def pvalue(x, rng):
    SH.ALPHA = ALPHA
    t, p, crit = SH.rc(x[:, None], np.array([True]), rng)
    return float(t[0]), float(p[0])


def dev_check(S, N):
    B, C, _ = book(S, N, PRIMARY)
    m = slice(D0[2022], D0[2026])
    n = int(C['50'][m].sum() + C['54'][m].sum())
    r = (B['50'][m].sum() + B['54'][m].sum()) / n
    print(f'DEV PIPELINE CHECK (book H{PRIMARY}, 2022-25, extended frames): {n} trades, {r:+.3f}R  (round 41: {DEV_N}, {DEV_R:+.3f}R)')
    assert n == DEV_N and abs(r - DEV_R) < 0.0006, 'dev run not reproduced'
    return (B['50'] + B['54'])[m]


def sharpe(x):
    return x.mean() / x.std(ddof=1) * np.sqrt(365)


def error_rates(x, n, sims=1000, blk=20):
    """Pseudo-years of n days built from random 20-day blocks of the dev book series (pool condition not simulated)."""
    rng = np.random.default_rng(SEED + 1)
    hit = np.zeros((2, 2))
    for _ in range(sims):
        st = rng.integers(len(x), size=n // blk + 1)
        w = np.take(x, (st[:, None] + np.arange(blk)[None, :]).ravel()[:n] % len(x))
        for j, y in enumerate((w, w - x.mean())):
            hit[j, 0] += pvalue(y, rng)[1] < ALPHA
            hit[j, 1] += sharpe(y) >= SHARPE
    print(f'ERROR RATES on {sims} pseudo-years of {n} days from the dev book series (dev Sharpe {sharpe(x):.2f}):')
    print(f'  p < {ALPHA}: as is {hit[0, 0] / sims:.0%} (power if 2026 is like dev), mean removed {hit[1, 0] / sims:.0%} (false positives)')
    print(f'  Sharpe >= {SHARPE}: as is {hit[0, 1] / sims:.0%}, mean removed {hit[1, 1] / sims:.0%}')


def report(S, N):
    days = pd.DatetimeIndex(T.START + pd.to_timedelta(np.arange(ND2 + 1), 'D'))
    m = np.arange(ND2 + 1) >= D0[2026]
    last = max(np.nonzero((N['50'] + N['54']).sum(1) > 0)[0])
    m &= np.arange(ND2 + 1) <= ND2 - PRIMARY
    print(f'\n=== 2026 ONE-SHOT: entry days {days[m][0].date()} .. {days[m][-1].date()} ({int(m.sum())} days; last entry seen {days[last].date()}) ===')
    for h in HOLDS:
        B, C, L = book(S, N, h)
        tot, n = (B['50'] + B['54'])[m], (C['50'] + C['54'])[m]
        t, p = pvalue(tot, np.random.default_rng(SEED))
        r5, r4 = B['50'][m].sum() / max(C['50'][m].sum(), 1), B['54'][m].sum() / max(C['54'][m].sum(), 1)
        ls = (L['50'] + L['54'])[m]
        tag = 'PRIMARY' if h == PRIMARY else 'descriptive'
        print(f'  BOOK H{h} [{tag}] n={int(n.sum())} (50:{int(C["50"][m].sum())} 54:{int(C["54"][m].sum())}) R/trade={tot.sum() / max(n.sum(), 1):+.3f}  t={t:+.2f} p={p:.3f}  50 pool {r5:+.3f}  54 pool {r4:+.3f}'
              f'  R sum long {ls.sum():+.1f} / short {tot.sum() - ls.sum():+.1f}')
        mon = days[m].month
        print('     R sum by month: ' + ' '.join(f'{k}:{tot[mon == k].sum():+.0f}({int(n[mon == k].sum())})' for k in sorted(set(mon))))
        if h == PRIMARY:
            print(f'     annualised daily Sharpe {sharpe(tot):+.2f}')
            verdict = 'CONFIRMED' if (p < ALPHA and r5 > 0 and r4 > 0) else 'CONSISTENT' if (r5 > 0 and r4 > 0 and sharpe(tot) >= SHARPE) else 'NOT HELD'
    print(f'  -> book H{PRIMARY} on 2026: {verdict}')


def selftest():
    df0, a0, atr0, f0, ct0 = DB.frame('ETH', False)
    df1, a1, atr1, f1, ct1 = frame('ETH', False)
    n = len(ct0)
    assert (ct1[:n] == ct0).all() and np.allclose(a1['close'][:n], a0['close']) and np.allclose(atr1[:n], atr0, equal_nan=True) and np.allclose(f1[:n - 1], f0[:-1])
    # (the funding stamped exactly 2026-01-01 00:00 is cut off in the dev files, so the last dev day differs by that one payment)
    assert ct1[-1] == HT.END2 and len(ct1) - n == (HT.END2 - T.END).days
    b = DB.NEW[0]
    g0, g1 = DB.frame(b, True), frame(b, True)
    assert np.allclose(g1[1]['close'][:len(g0[4])], g0[1]['close']) and np.allclose(g1[3][:len(g0[4]) - 1], g0[3][:-1]) and g1[4][-1] == HT.END2
    assert D0[2026] == SW.ND and GAP >= max(HOLDS) + 1
    print(f'SELFTEST OK: extended daily frames equal the dev frames before 2026 (ETH, {b}: close, ATR, funding) and end on 2026-11-25; gap')


if __name__ == '__main__':
    if MODE == 'selftest':
        selftest()
    else:
        D, coins = load()
        P = fit_predict(D)
        S, N = trade(D, coins, np.nan_to_num(P, nan=-1.0) > 0)
        x = dev_check(S, N)
        if MODE == 'check':
            error_rates(x, ND2 - PRIMARY - D0[2026] + 1)
        else:
            report(S, N)
