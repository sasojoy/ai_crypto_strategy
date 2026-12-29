"""
ONE-SHOT CLEAN-DATA TEST of round 19 XG (RESEARCH_FINDINGS.md "第十九輪之後：一次性乾淨資料檢定"). Run once.

Primary (fixed before reading any 2026 or new-coin return): GP DIST80 MOM H24, the top round-19 strategy and the
pure-price gate. Rule, book, cost and gate are imported unchanged from the frozen round-18/19 scripts.

Samples
  A  2026 dates (2026-01-01 .. 2026-11-25, last full UTC day), the 50 DEV coins (the registered book).
  B  same 2026 dates, the 54 new coins ranked among themselves (GP gate = the 50-coin index, as registered).
  C  DEV dates (2020-02-01 .. 2025-12-31), the 54 new coins: shares the dates with DEV, so judged on the
     intercept of its daily net regressed on the 50-coin DEV daily net (round-13 practice), not on the mean.
Three-tier verdict (sample A is the test; B, C must agree in sign):
  CONFIRMED   A mean daily net > 0 with one-sided 5-day block-bootstrap p < 0.05, and B net > 0.
  CONSISTENT  not confirmed, but A and B net > 0 and A Sharpe >= 0.6.
  NOT HELD    otherwise.
Data: 50 coins = DEV files before 2026-01-01, holdout_2026 then holdout_2026q4 from 2026-01-01; 54 coins = universe2.
Warm-up from 2025-06-01 (DEV history). Pipeline check: 2025-10-01..2025-12-31 daily net of the 50-coin book must
equal the frozen round-19 run (abort otherwise).
Descriptive only: the other 11 round-19 passing strategies on A and B, GF gate on A, quarters, gate-on share.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
sys.argv = sys.argv[:1]

import prereg_xs_short as X  # noqa: E402
import prereg_xs_gated as G  # noqa: E402
import prereg_ta_library as T  # noqa: E402
from dev_volume_confirm import compute_atr  # noqa: E402
from fetch_holdout_2026 import coins as universe  # noqa: E402

P0, P1 = pd.Timestamp('2025-06-01'), pd.Timestamp('2026-11-26')
TEST0, TEST1 = pd.Timestamp('2026-01-01'), pd.Timestamp('2026-11-26')   # days [TEST0, TEST1)
PRIMARY = ('GP', 'DIST80', 24)
PASSED = [('GP', 'DIST80', 24), ('GP', 'DIST80', 48), ('GP', 'ZRES72', 48), ('GP', 'RES72', 48), ('GF', 'DIST80', 24),
          ('GP', 'RET72', 48), ('GF', 'ZRES72', 48), ('GP', 'RES72', 24), ('GF', 'DIST80', 48)]
NEW = sorted(f.split('_USDT_')[0] for f in os.listdir(os.path.join(T.CACHE, 'universe2')) if f.endswith('_1h.csv'))
IDX = pd.date_range(P0, P1 - pd.Timedelta(hours=1), freq='h')


def read(path):
    d = pd.read_csv(path)
    d['timestamp'] = pd.to_datetime(d['timestamp'], format='mixed').dt.floor('s')
    return d


def bars(b, new, idx):
    if new:
        d = read(os.path.join(T.CACHE, 'universe2', f'{b}_USDT_1h.csv'))
    else:
        dev = T.frame(b)[0][['timestamp', 'open', 'high', 'low', 'close']]
        h1 = read(os.path.join(T.CACHE, 'holdout_2026', f'{b}_USDT_1h.csv'))
        h2 = read(os.path.join(T.CACHE, 'holdout_2026q4', f'{b}_USDT_1h.csv'))
        h = pd.concat([h1, h2]).drop_duplicates('timestamp', keep='last')
        d = pd.concat([dev, h[h.timestamp >= T.END]])
    d = d.drop_duplicates('timestamp', keep='last').set_index('timestamp').sort_index()
    return d[['open', 'high', 'low', 'close']].reindex(idx)


def funding(b, new, idx):
    if new:
        f = read(os.path.join(T.CACHE, 'universe2', f'{b}_USDT_funding.csv'))
    else:
        from dev_coin_personality import ORIGINAL, MAJORS
        fdir = 'funding_basket' if b in ORIGINAL + MAJORS else 'funding_universe'
        dev = read(os.path.join(T.CACHE, fdir, f'{b}_USDT_funding.csv'))
        h = pd.concat([read(os.path.join(T.CACHE, s, f'{b}_USDT_funding.csv')) for s in ('holdout_2026', 'holdout_2026q4')])
        f = pd.concat([dev[dev.timestamp < T.END], h[h.timestamp >= T.END]])
    f = f.drop_duplicates('timestamp', keep='last').set_index('timestamp').sort_index()['funding_rate']
    t = f.index.values.astype('datetime64[ns]')
    cs = np.concatenate([[0.0], np.cumsum(f.values)])
    return cs[np.searchsorted(t, idx.values + np.timedelta64(1, 'h'), side='right')]


def panel(names, new, idx=IDX):
    n, N = len(idx), len(names)
    C, F, A = (np.full((n, N), np.nan) for _ in range(3))
    gaps = 0
    for j, b in enumerate(names):
        d = bars(b, new, idx)
        ok = d.close.notna()
        first = ok.values.argmax() if ok.any() else n
        gaps += int((~ok.values[first:]).sum())
        C[:, j] = d.close.values
        A[:, j] = compute_atr(d).values
        F[:, j] = funding(b, new, idx)
    return C, F, A, gaps


def books(C, F, A, gates, strategies, idx=IDX):
    S, _ = X.scores(C, A)
    R1 = np.full_like(C, np.nan)
    R1[:-1] = C[1:] / C[:-1] - 1
    dF = np.full_like(F, np.nan)
    dF[:-1] = F[1:] - F[:-1]
    v = np.isfinite(R1)
    p0 = idx[0].floor('D')
    day = ((idx + pd.Timedelta(hours=2) - p0) / pd.Timedelta(days=1)).astype(int).values
    nd = day.max() + 1
    days = pd.DatetimeIndex(p0 + pd.to_timedelta(np.arange(nd), 'D'))
    out = {}
    for g, s, h in strategies:
        tg = X.targets(S[s], v, X.MIN_COINS) * gates[g][:, None]
        w = X.hold_book(tg, h, v)
        gr, f, c, _ = X.pnl(w, np.nan_to_num(R1), np.nan_to_num(dF), X.COST_SIDE)
        out[(g, s, h)] = pd.Series(np.bincount(day, gr - f - c, minlength=nd), index=days)
    return out


def boot_p(x, seed=20261205):
    rng = np.random.default_rng(seed)
    W = T.block_weights(len(x), 10000, rng)
    return float((((W @ x) / W.sum(1)) <= 0).mean())


def describe(lbl, x):
    sh = x.mean() / x.std(ddof=1) * np.sqrt(365) if x.std(ddof=1) > 0 else np.nan
    q = ' '.join(f'Q{(m - 1) // 3 + 1}:{x[(x.index.month - 1) // 3 == (m - 1) // 3].mean()*36500:+6.1f}%' for m in (1, 4, 7, 10))
    print(f'  {lbl:34s} days={len(x)} net={x.mean()*36500:+7.1f}%/yr Sharpe={sh:+.2f} cum={x.sum()*100:+6.1f}%  {q}')
    return sh


def main():
    old = universe()
    C, F, A, gaps = panel(old, False)
    print(f'50 coins: missing hours after listing = {gaps}')
    gp = G.price_gate(X.scores(C, A)[1])
    gates = {'GP': gp, 'GF': None}
    # funding gate on the holdout grid (BTC dev + holdout funding)
    f = pd.concat([read(os.path.join(T.CACHE, 'funding_basket', 'BTC_USDT_funding.csv'))] +
                  [read(os.path.join(T.CACHE, s, 'BTC_USDT_funding.csv')) for s in ('holdout_2026', 'holdout_2026q4')])
    f = f.drop_duplicates('timestamp', keep='last').set_index('timestamp').sort_index()['funding_rate']
    ann = f.resample('1D').sum().rolling(30).mean() * 365
    v = ann.shift(1).reindex((IDX + pd.Timedelta(hours=1)).floor('D')).values
    gates['GF'] = np.where(np.isfinite(v), v > T.GATE, False)

    # pipeline check against the frozen DEV run (50 coins, 2025-10-01..2025-12-31)
    resA = books(C, F, A, gates, PASSED)
    dev_res, _, dev_dates, _, _ = G.run()
    chk = pd.Timestamp('2025-10-01'), pd.Timestamp('2026-01-01')
    worst = 0.0
    for g, s, h in PASSED:
        a = resA[(g, s, h)][(resA[(g, s, h)].index >= chk[0]) & (resA[(g, s, h)].index < chk[1])]
        b = pd.Series(dev_res[(g, s, h, '50')]['net'], index=dev_dates)
        b = b[(b.index >= chk[0]) & (b.index < chk[1])]
        worst = max(worst, float(np.abs(a.values - b.values).max()))
    print(f'pipeline check 2025-10..12, {len(PASSED)} strategies: max |daily net diff| = {worst:.2e}')
    assert worst < 1e-9, 'pipeline check failed - abort'
    if MODE == 'check':
        return

    Cn, Fn, An, gn = panel(NEW, True)
    print(f'54 new coins: missing hours after listing = {gn}')
    resB = books(Cn, Fn, An, gates, PASSED)
    test = lambda x: x[(x.index >= TEST0) & (x.index < TEST1)]  # noqa: E731
    on = pd.Series(gp.astype(float), index=IDX)
    on = on[(on.index >= TEST0) & (on.index < TEST1)]
    print(f'\nGP gate on-share in the test window: {on.mean():.2f}   GF: '
          f'{pd.Series(gates["GF"].astype(float), index=IDX)[(IDX >= TEST0) & (IDX < TEST1)].mean():.2f}')

    print('\n=== PRIMARY: GP DIST80 MOM H24 ===')
    a, b = test(resA[PRIMARY]), test(resB[PRIMARY])
    sa = describe('A  2026, 50 coins', a)
    describe('B  2026, 54 new coins', b)
    p = boot_p(a.values)
    print(f'  A one-sided block-bootstrap p = {p:.4f}')
    if a.mean() > 0 and p < 0.05 and b.mean() > 0:
        verdict = 'CONFIRMED'
    elif a.mean() > 0 and b.mean() > 0 and sa >= 0.6:
        verdict = 'CONSISTENT'
    else:
        verdict = 'NOT HELD'

    print('\n=== C: 54 new coins on DEV dates (2020-02..2025-12), regression on the 50-coin DEV daily net ===')
    idx_dev = pd.date_range(T.START, T.END - pd.Timedelta(hours=1), freq='h')
    Cd, Fd, Ad, _ = panel(NEW, True, idx_dev)
    _, _, C50, _, A50 = X.load_panel()
    gp_dev = G.price_gate(X.scores(C50, A50)[1])
    resC = books(Cd, Fd, Ad, {'GP': gp_dev, 'GF': G.funding_gate(idx_dev)}, [PRIMARY], idx_dev)
    c = resC[PRIMARY]
    c = c[(c.index >= T.START + pd.Timedelta(days=T.FIRST_DAY)) & (c.index < T.END)]
    d50 = pd.Series(dev_res[(*PRIMARY, '50')]['net'], index=dev_dates).reindex(c.index)
    for lbl, m in (('2020-23', c.index < T.SPLIT), ('2024-25', c.index >= T.SPLIT), ('all', np.ones(len(c), bool))):
        y, x = c[m].values, d50[m].values
        X1 = np.column_stack([np.ones(len(x)), x])
        coef, *_ = np.linalg.lstsq(X1, y, rcond=None)
        resid = y - X1 @ coef
        se = np.sqrt(resid.var(ddof=2) * np.linalg.inv(X1.T @ X1)[0, 0])
        print(f'  {lbl:8s} new-coin net {y.mean()*36500:+6.1f}%/yr  corr {np.corrcoef(x, y)[0, 1]:+.2f}  '
              f'slope {coef[1]:+.2f}  intercept {coef[0]*36500:+6.1f}%/yr (t {coef[0]/se:+.2f})')

    print('\n=== Descriptive: the other round-19 passing strategies (2026) ===')
    for k in PASSED:
        describe(f'A {k[0]} {k[1]} H{k[2]}', test(resA[k]))
        describe(f'B {k[0]} {k[1]} H{k[2]}', test(resB[k]))
    print(f'\nXG CLEAN-DATA VERDICT (primary GP DIST80 H24): {verdict}')


if __name__ == '__main__':
    main()
