"""
PRE-REGISTERED TEST, round 21 XC (RESEARCH_FINDINGS.md "第二十一輪"). DEV DATES ONLY (2020-01..2025-12).
Short-hold cross-sectional characteristics (volume shock, lottery / MAX, idiosyncratic volatility, skewness),
market-neutral, holds 24 / 48 h. Two universes on the same dates: the 50 DEV coins and the 54 new coins
(universe2, rows before 2026-01-01 only). Lesson from round 19: a pass must hold on both universes.

Scores at the close of bar t (only data up to t), hourly log returns r:
  VSHOCK  log( volume over the last 24 h / (volume over the 720 h before that / 30) )
  MAX24   max r over the last 24 h          MAX72  max r over the last 72 h
  IVOL72  sd over the last 72 h of (r - beta x market r); beta = 720-bar rolling OLS (min 360), market =
          equal-weight mean r of the universe being ranked
  SKEW72  sample skewness of r over the last 72 h
HIGH = long the top 20 %, short the bottom 20 %; LOW = the reverse. H in {24, 48}; 5 x 2 x 2 = 20 strategies.
Book, cost (0.07 % per side), funding, staggered holds and eligibility (>= 720 bars, >= 10 coins): the frozen
round-18 engine (prereg_xs_short.py).
Test H_XC: round-8 reality check over the 20 on the 50-coin daily net (from 2020-02-01), alpha 0.05. Pass =
adjusted p < 0.05 AND net > 0 in 2020-23 and 2024-25 on the 50-coin book AND on the 54-coin book.
Secondary (no verdict): gross and t on both universes, turnover, per-year net, 15 / 35 split.
Calibration (dry <seed>): both score panels circularly shifted in time by the same random 25-75 %.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
DRY_SEED = int(sys.argv[2]) if len(sys.argv) > 2 else None
sys.argv = sys.argv[:1]

import prereg_xs_short as X  # noqa: E402
import prereg_ta_library as T  # noqa: E402
from fetch_holdout_2026 import coins as universe  # noqa: E402

SCORES = ['VSHOCK', 'MAX24', 'MAX72', 'IVOL72', 'SKEW72']
DIRS, HOLDS = ['HIGH', 'LOW'], [24, 48]
STRATS = [(s, d, h) for s in SCORES for d in DIRS for h in HOLDS]
ALPHA, SEED = 0.05, 20261207
IDX = pd.date_range(T.START, T.END - pd.Timedelta(hours=1), freq='h')
NEW = sorted(f.split('_USDT_')[0] for f in os.listdir(os.path.join(T.CACHE, 'universe2')) if f.endswith('_1h.csv'))


def _read(path):
    d = pd.read_csv(path)
    d['timestamp'] = pd.to_datetime(d['timestamp'], format='mixed').dt.floor('s')
    return d[d.timestamp < T.END]


def load(which):
    names = universe() if which == '50' else NEW
    n, N = len(IDX), len(names)
    C, F, V = (np.full((n, N), np.nan) for _ in range(3))
    for j, b in enumerate(names):
        if which == '50':
            df, ts, a, atr, fcum = T.frame(b)
            pos = IDX.get_indexer(pd.DatetimeIndex(ts))
            C[pos, j], V[pos, j], F[pos, j] = a['close'], df['volume'].values, fcum
        else:
            d = _read(os.path.join(T.CACHE, 'universe2', f'{b}_USDT_1h.csv')).drop_duplicates('timestamp')
            d = d.set_index('timestamp').sort_index().reindex(IDX)
            C[:, j], V[:, j] = d.close.values, d.volume.values
            f = _read(os.path.join(T.CACHE, 'universe2', f'{b}_USDT_funding.csv')).drop_duplicates('timestamp')
            f = f.set_index('timestamp').sort_index()['funding_rate']
            cs = np.concatenate([[0.0], np.cumsum(f.values)])
            F[:, j] = cs[np.searchsorted(f.index.values.astype('datetime64[ns]'), IDX.values + np.timedelta64(1, 'h'),
                                         side='right')]
    return names, C, F, V


def scores(C, V):
    lr = np.full_like(C, np.nan)
    lr[1:] = np.log(C[1:] / C[:-1])
    cnt = np.isfinite(lr).sum(1)
    mr = np.where(cnt >= 2, np.nansum(lr, 1) / np.maximum(cnt, 1), np.nan)
    v = np.isfinite(lr) & np.isfinite(mr)[:, None]
    x, y = np.where(v, mr[:, None], 0.0), np.where(v, lr, 0.0)
    n = X.rolling_sum(v.astype(float), X.BETA_WIN)
    sx, sy = X.rolling_sum(x, X.BETA_WIN), X.rolling_sum(y, X.BETA_WIN)
    sxy, sxx = X.rolling_sum(x * y, X.BETA_WIN), X.rolling_sum(x * x, X.BETA_WIN)
    with np.errstate(divide='ignore', invalid='ignore'):
        beta = np.where(n >= X.BETA_MIN, (sxy - sx * sy / n) / (sxx - sx * sx / n), np.nan)
    age = np.cumsum(np.isfinite(C), 0)
    base = (age > X.AGE) & np.isfinite(beta) & np.isfinite(C)
    S = {}
    vol = np.where(np.isfinite(V) & (V > 0), V, np.nan)
    v24 = X.ksum(vol, 24)
    v720 = np.full_like(v24, np.nan)
    v720[24:] = X.ksum(vol, 720)[:-24]
    with np.errstate(divide='ignore', invalid='ignore'):
        S['VSHOCK'] = np.log(v24 / (v720 / 30))
    lrd = pd.DataFrame(lr)
    S['MAX24'] = lrd.rolling(24, min_periods=24).max().values
    S['MAX72'] = lrd.rolling(72, min_periods=72).max().values
    res = lr - beta * mr[:, None]
    k = 72
    s1, s2 = X.ksum(res, k), X.ksum(res * res, k)
    with np.errstate(invalid='ignore'):
        S['IVOL72'] = np.sqrt(np.maximum(s2 / k - (s1 / k) ** 2, 0) * k / (k - 1))
    m1, m2, m3 = X.ksum(lr, k) / k, X.ksum(lr ** 2, k) / k, X.ksum(lr ** 3, k) / k
    var = m2 - m1 ** 2
    with np.errstate(divide='ignore', invalid='ignore'):
        S['SKEW72'] = np.where(var > 0, (m3 - 3 * m1 * m2 + 2 * m1 ** 3) / var ** 1.5, np.nan)
    return {kk: np.where(base & np.isfinite(s), s, np.nan) for kk, s in S.items()}


def books(C, F, S):
    R1 = np.full_like(C, np.nan)
    R1[:-1] = C[1:] / C[:-1] - 1
    dF = np.full_like(F, np.nan)
    dF[:-1] = F[1:] - F[:-1]
    vn = np.isfinite(R1)
    day = ((IDX + pd.Timedelta(hours=2) - T.START) / pd.Timedelta(days=1)).astype(int).values
    nd = day.max() + 1
    days = pd.DatetimeIndex(T.START + pd.to_timedelta(np.arange(nd), 'D'))
    keep = (np.arange(nd) >= T.FIRST_DAY) & (days < T.END)
    out = {}
    for s in SCORES:
        tg = X.targets(S[s], vn, X.MIN_COINS)
        for H in HOLDS:
            w = X.hold_book(tg, H, vn)
            g, f, c, dw = X.pnl(w, np.nan_to_num(R1), np.nan_to_num(dF), X.COST_SIDE)
            d = lambda v: np.bincount(day, v, minlength=nd)[keep]  # noqa: E731
            gd, fd, cd = d(g), d(f), d(c)
            for name, sg in (('HIGH', 1.0), ('LOW', -1.0)):
                out[(s, name, H)] = dict(gross=sg * gd, net=sg * gd - sg * fd - cd, turn=d(dw))
    return out, days[keep]


def run(shift_seed=None):
    res, dates = {}, None
    sh = None
    for u in ('50', '54'):
        names, C, F, V = load(u)
        S = scores(C, V)
        if shift_seed is not None:
            if sh is None:
                sh = int(np.random.default_rng(shift_seed).uniform(0.25, 0.75) * len(C))
                print(f'DRY seed {shift_seed}: score panels shifted by {sh} hours')
            alive = np.isfinite(C)
            S = {k: np.where(alive, np.roll(v, sh, axis=0), np.nan) for k, v in S.items()}
        out, dates = books(C, F, S)
        for k, v in out.items():
            res[(u, *k)] = v
    return res, dates


def report(res, dates, tag):
    split = dates >= T.SPLIT
    D = np.column_stack([res[('50', *k)]['net'] for k in STRATS])
    t, p_adj, crit = X.rc(D, np.random.default_rng(SEED), tag)
    rows = []
    for i, k in enumerate(STRATS):
        r = dict(score=k[0], dir=k[1], hold=k[2], t=t[i], p_adj=p_adj[i])
        for u in ('50', '54'):
            x = res[(u, *k)]
            r[f'n{u}_e'], r[f'n{u}_l'] = x['net'][~split].mean() * 36500, x['net'][split].mean() * 36500
            g = x['gross']
            r[f'g{u}'], r[f'tg{u}'] = g.mean() * 36500, g.mean() / (g.std(ddof=1) / np.sqrt(len(g)))
        r['turn'] = res[('50', *k)]['turn'].mean()
        r['cells'] = bool(min(r['n50_e'], r['n50_l'], r['n54_e'], r['n54_l']) > 0)
        r['pass'] = bool(p_adj[i] < ALPHA and r['cells'])
        rows.append(r)
    df = pd.DataFrame(rows)
    print(f'\n=== H_XC [{tag}]: {len(D)} days, {len(STRATS)} strategies ===')
    print(f'  critical t: {crit:.2f}   max t: {np.nanmax(t):.2f}   adjusted p < {ALPHA}: {(p_adj < ALPHA).sum()}   '
          f'four cells > 0: {df.cells.sum()}   PASS: {df["pass"].sum()}')
    for _, r in df.sort_values('t', ascending=False).iterrows():
        print(f'   {r.score:6s} {r.dir:4s} H{r.hold:<2d} t={r.t:+.2f} p_adj={r.p_adj:.3f} net50 {r.n50_e:+6.1f}/{r.n50_l:+6.1f} '
              f'net54 {r.n54_e:+6.1f}/{r.n54_l:+6.1f} %/yr  gross50 {r.g50:+6.1f} (t {r.tg50:+.1f}) gross54 {r.g54:+6.1f} '
              f'(t {r.tg54:+.1f}) turn {r.turn:.2f}/d' + ('  PASS' if r['pass'] else ''))
    print(f"  -> H_XC [{tag}]: {'PASS' if df['pass'].any() else 'FAIL'}")
    return df


def secondary(res, dates):
    yrs = dates.year
    print('\n=== Secondary (no verdict): per-year net %/yr, HIGH sign, H48 (LOW = minus gross, same cost) ===')
    for u in ('50', '54'):
        for s in SCORES:
            x = res[(u, s, 'HIGH', 48)]['gross']
            print(f'  {u} {s:6s} gross ' + ' '.join(f'{y}:{x[yrs == y].mean()*36500:+6.1f}' for y in sorted(set(yrs))))


def selftest():
    print('SELFTEST')
    names, C, F, V = load('50')
    S = scores(C, V)
    t0 = len(C) // 2
    C2, V2 = C.copy(), V.copy()
    rng = np.random.default_rng(5)
    C2[t0 + 1:] *= np.exp(rng.normal(0, 0.05, C2[t0 + 1:].shape)).cumprod(0)
    V2[t0 + 1:] *= 3
    S2 = scores(C2, V2)
    for k in SCORES:
        a, b = S[k][:t0 + 1], S2[k][:t0 + 1]
        assert np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a[np.isfinite(a)], b[np.isfinite(b)]), k
    print('  no look-ahead in the five scores: OK')
    j, t = 0, 30000
    lr = np.log(C[1:, j] / C[:-1, j])
    w = lr[t - 72:t]
    m = w.mean()
    sk = ((w - m) ** 3).mean() / ((w - m) ** 2).mean() ** 1.5
    assert np.isclose(S['SKEW72'][t, j], sk), (S['SKEW72'][t, j], sk)
    assert np.isclose(S['MAX24'][t, j], lr[t - 24:t].max())
    vs = np.log(V[t - 23:t + 1, j].sum() / (V[t - 743:t - 23, j].sum() / 30))
    assert np.isclose(S['VSHOCK'][t, j], vs)
    print('  SKEW72, MAX24, VSHOCK match hand calculations: OK')
    names2, C5, F5, V5 = load('54')
    assert np.nanmax(np.where(np.isfinite(C5), np.arange(len(C5))[:, None], -1)) < len(IDX)
    print(f'  new-coin panel: {len(names2)} coins, rows end before 2026-01-01: OK')
    print('SELFTEST OK')


def main():
    if MODE == 'selftest':
        selftest()
        return
    if MODE == 'dry':
        res, dates = run(shift_seed=DRY_SEED)
        report(res, dates, f'dry{DRY_SEED}')
        return
    res, dates = run()
    df = report(res, dates, 'REAL')
    secondary(res, dates)
    df.to_csv(os.path.join(X.OUT, 'xs_chars_XC_tests.csv'), index=False)
    print(f"\nH_XC VERDICT: {'PASS' if df['pass'].any() else 'FAIL'}")


if __name__ == '__main__':
    main()
