"""
PRE-REGISTERED TEST, round 43 XM (RESEARCH_FINDINGS.md "第四十三輪"). DEV DATES ONLY (2020-01..2025-12).
A learned cross-sectional ranking on daily stories, dollar-neutral inside each pool, 5-day hold. ONE series.
Usage: prereg_ta_xsstory.py selftest | counts | calib <n> | run

Why: rounds 40-42 each left one common factor in the book (the market; then alts against BTC) and their picks
sat on few days, so four years gave t of about 2 against a six-series bar of 2.6. Here (1) the book is long
and short the same amount of alts every day, so neither the market nor the alt-vs-BTC drift is in it, and it
trades every day; (2) exactly one series is registered, fixed before any outcome: 5-day hold (the middle of
the allowed 3-7 days), top / bottom fifth.
Contamination: I know a fixed 7-day cross-sectional momentum rule earned in 2024-25 and crashed in 2026 (XS7),
and that short-hold (<= 48 h) cross-sectional features carried nothing (rounds 18, 19, 21). A learned ranking
on daily stories with a 5-day hold has not been run. A pass only qualifies for a registered one-shot 2026 test.

Daily bars (frozen round-24 builder), both pools, rows before 2026.
Features of coin i on day t (days up to t only), 21 numbers: round 40's own story (m0..m3 moves, v0..v3 volume
over steps of 20 / 5 / 2 / 1 days), the percentile rank of each of those 8 among the pool's coins that day,
and BTC's 5 numbers (b0..b3, bv3).
Target: 5-day close-to-close return from day t minus the pool's mean that day (clipped at +-0.5 for fitting).
Walk-forward, test years 2022-25: one boosted model per year (round 40's settings) fitted on the 50-pool
rows closing at least 8 days before the year.
Book, each pool separately, every day with >= 20 ranked coins: long the fifth with the highest prediction,
short the fifth with the lowest, equal weights, 0.5 of the sleeve's capital per side, entered at the close,
closed at the close 5 days later. Sleeve return = 0.5 x mean(long returns - funding) - 0.5 x mean(short
returns - funding) - 0.14 % (0.07 % per side on the full gross). No stops.
H_XM: round-8 reality check (one series) on the daily series = mean of the two pools' sleeve returns, booked
on the entry day, 2022-25, alpha 0.05.
Pass = p < 0.05 AND mean sleeve return > 0 in 2022-23 and 2024-25 in the 50 pool AND in the 54 pool.
Secondary (no verdict): per year, long side and short side against the pool mean, mean features of each side.
Calibration (calib <n>): the predictions shuffled among the coins of each pool-day. At most 5 % may pass.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
NCAL = int(sys.argv[2]) if len(sys.argv) > 2 else 0
sys.argv = sys.argv[:1]

import prereg_ta_swing as SW  # noqa: E402  (frozen round 40: moves)
import prereg_short_both as SH  # noqa: E402  (rc)

T, DB = SW.T, SW.DB
OWN, BTCF = SW.FEATS[:8], SW.FEATS[8:]
FEATS = OWN + [f + '_rk' for f in OWN] + BTCF
HOLD, FRAC, MINN, CLIP, COST = 5, 0.2, 20, 0.5, T.COST
YEARS, D0, ND, GAP = SW.YEARS, SW.D0, SW.ND, SW.GAP_DAYS
ALPHA, SEED = 0.05, 20261231


def load():
    dfb, ab, _, _, ctb = DB.frame('BTC', False)
    bt = pd.DataFrame(SW.moves(ab['close'], dfb['volume'].values)[:, [0, 1, 2, 3, 7]], index=ctb, columns=BTCF)
    frames = []
    for ci, (b, pool) in enumerate([(b, '50') for b in DB.universe()] + [(b, '54') for b in DB.NEW]):
        df, a, atr, fcum, close_t = DB.frame(b, pool == '54')
        c, n = a['close'], len(a['close'])
        d = pd.DataFrame(np.column_stack([SW.moves(c, df['volume'].values), bt.reindex(close_t).values]), columns=OWN + BTCF)
        d['ci'], d['pool'] = ci, pool
        d['day'] = ((close_t - T.START) / pd.Timedelta(days=1)).astype(int).values
        d['ret'], d['fund'] = np.nan, np.nan
        d.loc[:n - HOLD - 1, 'ret'] = c[HOLD:] / c[:-HOLD] - 1.0
        d.loc[:n - HOLD - 1, 'fund'] = fcum[HOLD:] - fcum[:-HOLD]
        frames.append(d[np.isfinite(d[OWN + BTCF].values).all(1) & (d.day < ND)])
    D = pd.concat(frames, ignore_index=True)
    g = D.groupby(['pool', 'day'])
    for f in OWN:
        D[f + '_rk'] = g[f].rank(pct=True)
    D['y'] = (D.ret - g.ret.transform('mean')).clip(-CLIP, CLIP)
    return D


def fit_predict(D):
    from sklearn.ensemble import HistGradientBoostingRegressor
    P = np.full(len(D), np.nan)
    X, day, dev, y = D[FEATS].values, D.day.values, (D.pool == '50').values, D.y.values
    for yr in YEARS:
        te = (day >= D0[yr]) & (day < D0[yr + 1])
        tr = dev & (day < D0[yr] - GAP) & np.isfinite(y)
        mdl = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=200, l2_regularization=1.0, random_state=0)
        mdl.fit(X[tr], y[tr])
        P[te] = mdl.predict(X[te])
    return P


def sides(pred):
    """+1 for the top fifth, -1 for the bottom fifth of one pool-day (ties broken by position)."""
    n = len(pred)
    k = max(1, int(round(FRAC * n)))
    o = np.argsort(pred, kind='stable')
    s = np.zeros(n, int)
    s[o[-k:]], s[o[:k]] = 1, -1
    return s


def book(D, P, rng=None):
    """Per pool a Series day -> sleeve return, and the side (+1 / -1 / 0) of every row."""
    ok = np.isfinite(P) & np.isfinite(D.ret.values)
    side = np.zeros(len(D), int)
    out = {'50': {}, '54': {}}
    net = (D.ret - D.fund).values
    for (pool, day), ix in D[ok].groupby(['pool', 'day']).indices.items():
        rows = np.flatnonzero(ok)[ix]
        if len(rows) < MINN:
            continue
        p = P[rows] if rng is None else rng.permutation(P[rows])
        s = sides(p)
        side[rows] = s
        out[pool][day] = 0.5 * net[rows][s == 1].mean() - 0.5 * net[rows][s == -1].mean() - COST
    return {p: pd.Series(v).sort_index() for p, v in out.items()}, side


def report(R, quiet=False):
    idx = np.arange(D0[YEARS[0]], ND)
    A = pd.DataFrame({p: R[p].reindex(idx) for p in R})
    x = A.mean(axis=1).fillna(0.0).values
    days = pd.DatetimeIndex(T.START + pd.to_timedelta(idx, 'D'))
    early = days < T.SPLIT
    cells = [A['50'][early].mean(), A['50'][~early].mean(), A['54'][early].mean(), A['54'][~early].mean()]
    SH.ALPHA = ALPHA
    t, p, crit = SH.rc(x[:, None], np.array([True]), np.random.default_rng(SEED))
    passed = bool(p[0] < ALPHA and min(cells) > 0)
    if quiet:
        return passed, float(t[0]), float(p[0]), min(cells) > 0
    print(f'\n=== H_XM: {len(x)} days (2022-25), sleeves 50: {int(A["50"].notna().sum())}  54: {int(A["54"].notna().sum())} ===')
    print(f'  mean sleeve return {x.mean() * 100:+.3f} % per 5-day sleeve   t={t[0]:+.2f} (critical {crit:.2f})  p={p[0]:.3f}   annualised {x.mean() / HOLD * 365 * 100:+.1f} % on capital, daily-series Sharpe {x.mean() / x.std(ddof=1) * np.sqrt(365 / HOLD):+.2f} (rough)')
    print('  cells (50 early / 50 late / 54 early / 54 late), % per sleeve: ' + ' / '.join(f'{c * 100:+.3f}' for c in cells))
    print('  per year, % per sleeve (50 | 54): ' + '  '.join(f'{y}: {A["50"][days.year == y].mean() * 100:+.3f} | {A["54"][days.year == y].mean() * 100:+.3f}' for y in YEARS))
    print(f"  -> H_XM: {'PASS' if passed else 'FAIL'}")


def describe(D, side):
    te = (D.day.values >= D0[YEARS[0]]) & np.isfinite(D.ret.values)
    rel = (D.ret - D.fund - (D.ret - D.fund)[te].groupby([D.pool[te], D.day[te]]).transform('mean')).values
    yr = (T.START + pd.to_timedelta(D.day.values, 'D')).year
    for s, name in ((1, 'long side'), (-1, 'short side')):
        m = te & (side == s)
        print(f'  {name}: 5-day return minus the pool mean, %: ' + '  '.join(f'{y}: {np.nanmean(rel[m & (yr == y) & (D.pool.values == p)]) * 100:+.2f}' for p in ('50', '54') for y in YEARS) + '   (50 pool 2022..25, then 54 pool)')
        print('     mean features: ' + '  '.join(f'{f} {D[f].values[m].mean():+.2f}' for f in FEATS))
    print('     all test rows: ' + '  '.join(f'{f} {D[f].values[te].mean():+.2f}' for f in FEATS))


def selftest():
    assert list(sides(np.array([0.3, 0.1, 0.5, 0.2, 0.4, 0.0, 0.9, 0.8, 0.7, 0.6]))) == [0, -1, 0, 0, 0, -1, 1, 1, 0, 0]
    n = 20
    D = pd.DataFrame({'pool': '50', 'day': D0[2022], 'ret': np.arange(n) / 100.0, 'fund': 0.001})
    D = pd.concat([D, D.assign(day=D0[2022] + 1).iloc[:10]], ignore_index=True)          # second day has too few coins
    R, side = book(D, np.r_[np.arange(n, dtype=float), np.arange(10.0)])
    want = 0.5 * (np.mean([0.16, 0.17, 0.18, 0.19]) - 0.001) - 0.5 * (np.mean([0.0, 0.01, 0.02, 0.03]) - 0.001) - COST
    assert len(R['50']) == 1 and abs(R['50'].iloc[0] - want) < 1e-12 and side[:n].sum() == 0 and (side[n:] == 0).all()
    df, a, atr, fcum, close_t = DB.frame('ETH', False)
    c = a['close']
    assert abs((c[705] / c[700] - 1) - (c[HOLD:] / c[:-HOLD] - 1.0)[700]) < 1e-15 and GAP >= HOLD + 1 and len(FEATS) == 21
    print('SELFTEST OK: top / bottom fifth, sleeve return by hand (funding, cost, minimum coins), forward return index, gap')


if __name__ == '__main__':
    if MODE == 'selftest':
        selftest()
    else:
        D = load()
        P = fit_predict(D)
        if MODE == 'counts':
            ok = np.isfinite(P) & np.isfinite(D.ret.values)
            c = D[ok].groupby(['pool', 'day']).size()
            print(f'rows {len(D)}; training rows for 2022: {int(((D.pool == "50") & (D.day < D0[2022] - GAP) & np.isfinite(D.y)).sum())}')
            for p in ('50', '54'):
                print(f'  pool {p}: pool-days {len(c[p])}, with >= {MINN} coins {int((c[p] >= MINN).sum())}, coins per day {int(c[p].min())}..{int(c[p].max())} (median {int(c[p].median())})')
        elif MODE == 'calib':
            rng = np.random.default_rng(43000)
            res = [report(book(D, P, rng)[0], quiet=True) for _ in range(NCAL)]
            print(f'CALIB: {sum(r[0] for r in res)} of {NCAL} pass; p < 0.05: {sum(r[2] < ALPHA for r in res)}; four cells > 0: {sum(r[3] for r in res)}; t range {min(r[1] for r in res):+.2f}..{max(r[1] for r in res):+.2f}')
        else:
            R, side = book(D, P)
            report(R)
            describe(D, side)
