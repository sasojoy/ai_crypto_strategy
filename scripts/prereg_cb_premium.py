"""
PRE-REGISTERED TEST, round 20 CP (RESEARCH_FINDINGS.md "第二十輪"). DEV WINDOW ONLY (2020-01..2025-12).
Coinbase premium as a market-direction signal, holds 24 / 48 h.

Premium p(t) = Bitstamp BTC/USD close (Coinbase API blocked on this network) / Binance spot BTC/USDT close - 1 at the same 1H close (the usual
"Coinbase premium index"; no USDT/USD adjustment). Missing hours stay missing.
Signals at the close of bar t (only data up to t):
  LVL   z of the 24-hour mean premium against its own trailing 720-hour mean / sd (min 360)
  CHG   z of the 24-hour change of the 24-hour mean premium, same normalisation
Rule: position +1 when z > thr, -1 when z < -thr, 0 otherwise (FOLLOW); FADE = minus that.
thr in {1, 2}; targets: BTC perp, ETH perp, EW50 = equal-weight basket of the 50 DEV coins (perps);
hold H in {24, 48} as H staggered sub-books (weight = mean of the last H signals), unit notional.
2 signals x 2 thr x 3 targets x 2 holds x 2 signs = 48 strategies.
P&L per hour = w(t) x next-bar return - w(t) x funding(t, t+1] - 0.07 % x |w(t) - w(t-1)|.
Test H_CP: round-8 reality check (5-day circular blocks, 5,000 draws, max t over the 48) on the daily net series
from 2020-02-01, alpha 0.05; pass = adjusted p < 0.05 AND net > 0 in 2020-23 and in 2024-25.
Secondary (no verdict): gross, cost, share of hours in a position, per-year net, the same rules on ETH's
premium (Bitstamp ETH/USD / Binance ETH/USDT) traded on ETH.
Calibration (dry <seed>): the premium series is circularly shifted in time by 25-75 % of its length.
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

CB = os.path.join(T.CACHE, 'cbprem')
SIGNALS, THRS, TARGETS, HOLDS, SIGNS = ['LVL', 'CHG'], [1.0, 2.0], ['BTC', 'ETH', 'EW50'], [24, 48], ['FOLLOW', 'FADE']
STRATS = [(s, t, g, h, d) for s in SIGNALS for t in THRS for g in TARGETS for h in HOLDS for d in SIGNS]
ZWIN, ZMIN, COST_SIDE, ALPHA, SEED = 720, 360, 0.0007, 0.05, 20261206


def premium(idx, coin):
    a = pd.read_csv(os.path.join(CB, f'us_{coin}_dev.csv'), parse_dates=['timestamp']).set_index('timestamp')['close']
    b = pd.read_csv(os.path.join(CB, f'bn_{coin}_dev.csv'), parse_dates=['timestamp']).set_index('timestamp')['close']
    a, b = a[~a.index.duplicated()].reindex(idx), b[~b.index.duplicated()].reindex(idx)
    return (a / b - 1).values


def roll_mean_sd(x, w, mn):
    v = np.isfinite(x)
    s1 = X.rolling_sum(np.where(v, x, 0.0)[:, None], w)[:, 0]
    s2 = X.rolling_sum(np.where(v, x * x, 0.0)[:, None], w)[:, 0]
    n = X.rolling_sum(v.astype(float)[:, None], w)[:, 0]
    with np.errstate(divide='ignore', invalid='ignore'):
        m = s1 / n
        sd = np.sqrt(np.maximum(s2 / n - m * m, 0) * n / (n - 1))
    ok = n >= mn
    return np.where(ok, m, np.nan), np.where(ok, sd, np.nan)


def signals(p):
    m24, _ = roll_mean_sd(p, 24, 20)                         # 24-hour mean, at least 20 of 24 hours present
    chg = np.full_like(m24, np.nan)
    chg[24:] = m24[24:] - m24[:-24]
    out = {}
    for name, x in (('LVL', m24), ('CHG', chg)):
        # normalise by the trailing window that ENDS at the previous hour (current value not in its own baseline)
        prev = np.concatenate([[np.nan], x[:-1]])
        mu, sd = roll_mean_sd(prev, ZWIN, ZMIN)
        with np.errstate(divide='ignore', invalid='ignore'):
            out[name] = np.where(sd > 0, (x - mu) / sd, np.nan)
    return out


def targets_returns(C, F, coins):
    R1 = np.full_like(C, np.nan)
    R1[:-1] = C[1:] / C[:-1] - 1
    dF = np.full_like(F, np.nan)
    dF[:-1] = F[1:] - F[:-1]
    out = {}
    for g in ('BTC', 'ETH'):
        j = coins.index(g)
        out[g] = (R1[:, j], dF[:, j])
    v = np.isfinite(R1)
    cnt = v.sum(1)
    out['EW50'] = (np.where(cnt > 0, np.nansum(R1, 1) / np.maximum(cnt, 1), np.nan),
                   np.where(cnt > 0, np.nansum(np.where(v, dF, 0), 1) / np.maximum(cnt, 1), np.nan))
    return out


def book(z, thr, H, ret):
    sig = np.where(z > thr, 1.0, np.where(z < -thr, -1.0, 0.0))
    sig = np.where(np.isfinite(z), sig, 0.0)
    tradable = np.isfinite(ret)
    w = X.hold_book(sig[:, None], H, tradable[:, None])[:, 0]
    return w


def run(shift_seed=None, coin='btc'):
    idx, coins, C, F, A = X.load_panel()
    p = premium(idx, coin)
    if shift_seed is not None:
        sh = int(np.random.default_rng(shift_seed).uniform(0.25, 0.75) * len(p))
        p = np.roll(p, sh)
        print(f'DRY seed {shift_seed}: premium shifted by {sh} hours')
    Z = signals(p)
    TR = targets_returns(C, F, coins)
    day = ((idx + pd.Timedelta(hours=2) - T.START) / pd.Timedelta(days=1)).astype(int).values
    nd = day.max() + 1
    days = pd.DatetimeIndex(T.START + pd.to_timedelta(np.arange(nd), 'D'))
    keep = (np.arange(nd) >= T.FIRST_DAY) & (days < T.END)
    res = {}
    for s in SIGNALS:
        for thr in THRS:
            for g in TARGETS:
                r, f = TR[g]
                for H in HOLDS:
                    w = book(Z[s], thr, H, r)
                    gross = w * np.nan_to_num(r)
                    fund = w * np.nan_to_num(f)
                    dw = np.abs(np.diff(np.concatenate([[0.0], w])))
                    cost = COST_SIDE * dw
                    d = lambda v: np.bincount(day, v, minlength=nd)[keep]  # noqa: E731
                    for sg_name, sg in (('FOLLOW', 1.0), ('FADE', -1.0)):
                        gd, fd, cd = d(sg * gross), d(sg * fund), d(cost)
                        res[(s, thr, g, H, sg_name)] = dict(gross=gd, net=gd - fd - cd, cost=cd,
                                                            expo=d(np.abs(w)) / 24)
    return res, days[keep], p, Z


def report(res, dates, tag):
    split = dates >= T.SPLIT
    D = np.column_stack([res[k]['net'] for k in STRATS])
    t, p_adj, crit = X.rc(D, np.random.default_rng(SEED), tag)
    rows = []
    for i, k in enumerate(STRATS):
        x = res[k]
        e, l_ = x['net'][~split].mean() * 36500, x['net'][split].mean() * 36500
        rows.append(dict(signal=k[0], thr=k[1], target=k[2], hold=k[3], sign=k[4], t=t[i], p_adj=p_adj[i],
                         net=x['net'].mean() * 36500, early=e, late=l_, gross=x['gross'].mean() * 36500,
                         cost=x['cost'].mean() * 36500, expo=x['expo'].mean(),
                         passed=bool(p_adj[i] < ALPHA and e > 0 and l_ > 0)))
    df = pd.DataFrame(rows)
    print(f'\n=== H_CP [{tag}]: {len(D)} days, {len(STRATS)} strategies ===')
    print(f'  critical t: {crit:.2f}   max t: {np.nanmax(t):.2f}   adjusted p < {ALPHA}: {(p_adj < ALPHA).sum()}   '
          f'both periods > 0: {((df.early > 0) & (df.late > 0)).sum()}   PASS: {df.passed.sum()}')
    for _, r in df.sort_values('t', ascending=False).head(12).iterrows():
        print(f'   {r.signal} thr{r.thr:.0f} {r.target:4s} H{r.hold:<2d} {r.sign:6s} t={r.t:+.2f} p_adj={r.p_adj:.3f} '
              f'net={r.net:+6.1f}%/yr (2020-23 {r.early:+6.1f} / 2024-25 {r.late:+6.1f}) gross={r.gross:+6.1f} '
              f'cost={r.cost:5.1f} in-position={r.expo:.2f}' + ('  PASS' if r.passed else ''))
    print(f"  -> H_CP [{tag}]: {'PASS' if df.passed.any() else 'FAIL'}")
    return df


def secondary(res, dates, p, Z):
    yrs = dates.year
    print('\n=== Secondary (no verdict) ===')
    fin = np.isfinite(p)
    print(f'  premium hours present: {fin.mean():.3f}; premium median {np.nanmedian(p)*1e4:+.1f} bp, '
          f'p5 {np.nanpercentile(p, 5)*1e4:+.1f}, p95 {np.nanpercentile(p, 95)*1e4:+.1f}')
    for s in SIGNALS:
        for thr in THRS:
            print(f'  {s} thr{thr:.0f}: share of hours |z| > thr = {(np.abs(Z[s]) > thr).mean():.3f}')
    print('  per-year net %/yr (FOLLOW; FADE = minus gross, same cost):')
    for s in SIGNALS:
        for g in TARGETS:
            x = res[(s, 1.0, g, 24, 'FOLLOW')]
            print(f'    {s} thr1 {g:4s} H24 gross ' + ' '.join(f'{y}:{x["gross"][yrs == y].mean()*36500:+6.1f}'
                                                         for y in sorted(set(yrs))))


def selftest():
    print('SELFTEST')
    idx, coins, C, F, A = X.load_panel()
    p = premium(idx, 'btc')
    Z = signals(p)
    t0 = len(p) // 2
    p2 = p.copy()
    p2[t0 + 1:] = np.random.default_rng(3).normal(0, 0.01, len(p) - t0 - 1)
    Z2 = signals(p2)
    for k in SIGNALS:
        a, b = Z[k][:t0 + 1], Z2[k][:t0 + 1]
        assert np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a[np.isfinite(a)], b[np.isfinite(b)])
    print('  no look-ahead in the signals: OK')
    # hand check of one z value
    t = 30000
    m24 = pd.Series(p).rolling(24, min_periods=20).mean()
    prev = m24.shift(1)
    mu, sd = prev.rolling(ZWIN, min_periods=ZMIN).mean(), prev.rolling(ZWIN, min_periods=ZMIN).std()
    assert np.isclose((m24[t] - mu[t]) / sd[t], Z['LVL'][t]), (m24[t], mu[t], sd[t], Z['LVL'][t])
    print('  LVL z matches pandas rolling on a sample hour: OK')
    r = targets_returns(C, F, coins)['BTC'][0]
    w = book(Z['LVL'], 1.0, 24, r)
    sig = np.where(np.isfinite(Z['LVL']), np.where(Z['LVL'] > 1, 1.0, np.where(Z['LVL'] < -1, -1.0, 0.0)), 0.0)
    for t in (5000, 30000, 50000):
        assert np.isclose(w[t], sig[t - 23:t + 1].mean())
    print('  staggered book = mean of the last 24 signals: OK')
    print('SELFTEST OK')


def main():
    if MODE == 'selftest':
        selftest()
        return
    if MODE == 'dry':
        res, dates, _, _ = run(shift_seed=DRY_SEED)
        report(res, dates, f'dry{DRY_SEED}')
        return
    res, dates, p, Z = run()
    df = report(res, dates, 'REAL')
    secondary(res, dates, p, Z)
    res_e, _, pe, Ze = run(coin='eth')
    print('\n  ETH premium on ETH (secondary): ' + '  '.join(
        f"{s} thr{thr:.0f} H{h} FOLLOW net {res_e[(s, thr, 'ETH', h, 'FOLLOW')]['net'].mean()*36500:+.1f}%/yr"
        for s in SIGNALS for thr in THRS for h in HOLDS))
    df.to_csv(os.path.join(X.OUT, 'cb_premium_CP_tests.csv'), index=False)
    print(f"\nH_CP VERDICT: {'PASS' if df.passed.any() else 'FAIL'}")


if __name__ == '__main__':
    main()
