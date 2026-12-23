"""
PRE-REGISTERED TEST (RESEARCH_FINDINGS.md "第十一輪 V", 2026-11-26).
The round-10 passer (4H RSI bullish divergence, long, SL 2 ATR, TP 4 ATR,
at most 12 bars) kept a positive timing value in 2026 but lost on
direction. Here the same coin leg is paired with a short hedge.

COIN LEG: unchanged (prereg_ta_library.signals 'diverg' on 4H bars, entry
at the signal-bar close, stop first inside a bar, 0.14 % + funding, one
position per coin). The script asserts that its kernel reproduces
prereg_ta_library.run_system trade by trade.

HEDGE LEG, equal notional, opened at the same close:
  V1  short BTC perpetual (signals on BTC itself are dropped)
  V2  short the equal-weight basket of the 50 universe coins except the
      signal coin (coins with a price at entry). Costed like ONE
      instrument, so it is a measurement of a market-neutral hedge, not a
      tradeable book as it stands.
The hedge is closed at the coin leg's time exit, or at the close of the
1H bar in which the coin leg's stop / target filled (a price that exists
after the fill; the pair is unhedged for less than an hour). Hedge cost
0.14 % round trip, funding received / paid on the short included.
R of the pair = (coin net return + hedge net return) / (2 ATR / entry).
Every pair risks 1 R; nothing is scaled by anything known later.

SAMPLES (by entry time T0 = signal-bar close):
  dev      the 50 coins, T0 < 2026-01-01   (selected ON this sample: not a test)
  seen     the 50 coins, 2026-01-01 <= T0 < 2026-10-01  (the unhedged
           result and its excess were read in round 10: reported, not a test)
  UNSEEN   54 new coins (fetch_round11.py rule), every T0 from 2020 on,
           plus the 50 coins with T0 >= 2026-10-01. Data end 2026-11-26 00:00 UTC.

READING per hedge, Bonferroni alpha = 0.05 / 2 = 0.025, on UNSEEN only:
  CONFIRMED   daily mean > 0, 5-day block-bootstrap one-sided p < 0.025,
              new-coin R per pair > 0 in each of 2020-23, 2024-25, 2026,
              and dev R per pair > 0
  CONSISTENT  the three new-coin periods > 0 and annualised daily Sharpe >= 0.6
  NOT HELD    otherwise
The order of printing is fixed: pipeline checks, dev, trade COUNTS of the
unseen sample, the error rates of this reading computed from dev, and only
then the unseen results. Run once.
"""
import os
import sys

import numpy as np
import pandas as pd
from numba import njit

CHECK = len(sys.argv) > 1 and sys.argv[1] == 'check'      # code check on 6 old coins without the new data; prints no result
sys.argv = sys.argv[:1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prereg_ta_library as T  # noqa: E402
import prereg_ta_granularity as Z  # noqa: E402

H1, H4 = pd.Timedelta(hours=1), pd.Timedelta(hours=4)
SLM, TPM, HOLD = 2.0, 4.0, 12
DEV_END, SEEN_END, DATA_END = T.END, pd.Timestamp('2026-10-01'), pd.Timestamp('2026-11-26')
OLD_LAST_CLOSE = pd.Timestamp('2026-09-30 12:00')          # last 4H close available to the round-10 holdout
ALPHA, N_SIM, SEED = 0.05 / 2, 5000, 20261129
PERIODS = [('2020-23', T.START, T.SPLIT), ('2024-25', T.SPLIT, DEV_END), ('2026', DEV_END, DATA_END)]
GRID = pd.date_range(T.START, DATA_END - H1, freq='1h')    # 1H bar open times
HEDGES = ('BTC', 'basket')


# ---------------------------------------------------------------- data
def hourly(b, new):
    """Contiguous 1H frame START .. DATA_END for one coin (gaps flat-filled) and the number of filled bars."""
    if new:
        src = pd.read_csv(os.path.join(T.CACHE, 'universe2', f'{b}_USDT_1h.csv'), parse_dates=['timestamp'])
    else:
        hold = pd.read_csv(os.path.join(T.CACHE, 'holdout_2026', f'{b}_USDT_1h.csv'), parse_dates=['timestamp'])
        hold = hold.sort_values('timestamp').iloc[:-1]      # its last bar was still forming when it was fetched
        src = pd.concat([T.load(b), hold[hold.timestamp >= T.END]])
        if not CHECK:
            q4 = pd.read_csv(os.path.join(T.CACHE, 'holdout_2026q4', f'{b}_USDT_1h.csv'), parse_dates=['timestamp'])
            src = pd.concat([src, q4[q4.timestamp > hold.timestamp.max()]])
    src = src[(src.timestamp >= T.START) & (src.timestamp < DATA_END)].drop_duplicates('timestamp').set_index('timestamp').sort_index()
    grid = pd.date_range(src.index[0], src.index[-1], freq='1h')
    filled = len(grid) - len(src)
    if filled:
        src = src.reindex(grid)
        gap = src['close'].isna()
        src['close'] = src['close'].ffill()
        for k in ('open', 'high', 'low'):
            src[k] = src[k].where(~gap, src['close'])
        src['volume'] = src['volume'].fillna(0.0)
    return src, filled


def funding_series(b, new):
    if new:
        files = [os.path.join(T.CACHE, 'universe2', f'{b}_USDT_funding.csv')]
    else:
        fdir = 'funding_basket' if b in T.ORIGINAL + T.MAJORS else 'funding_universe'
        files = [os.path.join(T.CACHE, fdir, f'{b}_USDT_funding.csv'), os.path.join(T.CACHE, 'holdout_2026', f'{b}_USDT_funding.csv')]
        if not CHECK:
            files.append(os.path.join(T.CACHE, 'holdout_2026q4', f'{b}_USDT_funding.csv'))
    f = pd.concat([pd.read_csv(p) for p in files])
    f['timestamp'] = pd.to_datetime(f['timestamp'], format='mixed').dt.floor('s')
    f = f.drop_duplicates('timestamp').set_index('timestamp')['funding_rate'].sort_index()
    return f[f.index < DATA_END]


def fund_cum_at(f, t):
    """Cumulative funding settled at or before each time in t."""
    cs = np.concatenate([[0.0], np.cumsum(f.values)])
    return cs[np.searchsorted(f.index.values.astype('datetime64[ns]'), np.asarray(t, dtype='datetime64[ns]'), side='right')]


# ---------------------------------------------------------------- kernels
@njit(cache=True)
def leg(sig, o, h, l, c, atr, fcum, slm, tpm, hold, cost, first):
    """Long coin leg, same logic as prereg_ta_library.run_system; also returns exit bar, exit kind (0 time, 1 stop, 2 target) and levels."""
    n = len(c)
    idx, out = np.empty(n, np.int64), np.empty(n, np.float64)
    jx, kind, lvl = np.empty(n, np.int64), np.empty(n, np.int64), np.empty(n, np.float64)
    m, busy = 0, -1
    for i in range(first, n - hold):
        if (not sig[i]) or i <= busy:
            continue
        a = atr[i]
        if not (a > 0.0):
            continue
        entry, risk = c[i], slm * a
        sl, tp = entry - risk, entry + tpm * a
        j_exit, px, paid, k, level = i + hold, c[i + hold], fcum[i + hold] - fcum[i], 0, 0.0
        for j in range(i + 1, i + hold + 1):
            if l[j] <= sl:
                px, j_exit, paid, k, level = min(sl, o[j]), j, fcum[j - 1] - fcum[i], 1, sl
                break
            if h[j] >= tp:
                px, j_exit, paid, k, level = tp, j, fcum[j - 1] - fcum[i], 2, tp
                break
        idx[m], out[m] = i, ((px - entry) / entry - cost - paid) / (risk / entry)
        jx[m], kind[m], lvl[m] = j_exit, k, level
        m, busy = m + 1, j_exit
    return idx[:m], out[:m], jx[:m], kind[:m], lvl[:m]


# ---------------------------------------------------------------- trades
def collect():
    old, basket15 = T.universe(), set(T.ORIGINAL + T.MAJORS)
    if CHECK:
        old, new = old[:6], []
    else:
        new = sorted(f.split('_USDT_')[0] for f in os.listdir(os.path.join(T.CACHE, 'universe2')) if f.endswith('_1h.csv'))
    assert not set(old) & set(new)
    data, filled = {}, 0
    for b in old + new:
        src, f = hourly(b, b in new)
        filled += f
        data[b] = (src, funding_series(b, b in new))
    # hedge panels on the global 1H grid: close and cumulative funding at each bar's close time
    P = np.full((len(GRID), len(old)), np.nan)
    F = np.zeros((len(GRID), len(old)))
    for k, b in enumerate(old):
        src, f = data[b]
        P[:, k] = src['close'].reindex(GRID).values
        F[:, k] = fund_cum_at(f, (GRID + H1).values)
    col = {b: k for k, b in enumerate(old)}
    g0 = GRID[0]
    rows = []
    for b in old + new:
        src, f = data[b]
        df = src.resample(H4).agg(Z.OHLC)
        df = df[src['close'].resample(H4).count() == 4].rename_axis('timestamp').reset_index()
        assert (np.diff(df.timestamp.values) == np.timedelta64(H4)).all(), f'{b}: 4H bars not contiguous'
        a = {k: np.ascontiguousarray(df[k].values, dtype=np.float64) for k in ('open', 'high', 'low', 'close')}
        o, h, l, c = a['open'], a['high'], a['low'], a['close']
        atr = np.ascontiguousarray(T.compute_atr(df).values, dtype=np.float64)
        open_t = pd.DatetimeIndex(df.timestamp.values.astype('datetime64[ns]'))
        close_t = open_t + H4
        fcum = fund_cum_at(f, close_t.values)
        sig = T.signals(df)['diverg'][0]
        idx, r, jx, kind, lvl = leg(sig, o, h, l, c, atr, fcum, SLM, TPM, HOLD, T.COST, T.WARM)
        idx0, r0 = T.run_system(sig, 1, o, h, l, c, atr, fcum, SLM, TPM, HOLD, T.COST, T.WARM)
        assert np.array_equal(idx, idx0) and np.allclose(r, r0, atol=1e-12), f'{b}: kernel differs from the registered one'
        lo1, hi1 = src['low'], src['high']
        for i, rc, j, k, level in zip(idx, r, jx, kind, lvl):
            t0 = close_t[i]
            if k == 0:
                te = close_t[j]
            else:                                           # first 1H bar inside 4H bar j that touched the level
                hrs = pd.date_range(open_t[j], periods=4, freq='1h')
                hit = (lo1.reindex(hrs).values <= level) if k == 1 else (hi1.reindex(hrs).values >= level)
                assert hit.any(), f'{b}: exit level not found on the 1H bars'
                te = hrs[int(np.argmax(hit))] + H1
            a0, a1 = int((t0 - g0) / H1) - 1, int((te - g0) / H1) - 1      # 1H bars closing at t0 and te
            risk = SLM * atr[i] / c[i]
            ret = -(P[a1] / P[a0] - 1.0) + (F[a1] - F[a0])                 # short: minus price change, plus funding received
            ok = np.isfinite(ret)
            if b in col:
                ok[col[b]] = False
            hb = (ret[col['BTC']] - T.COST) / risk if b != 'BTC' else np.nan
            hk = (ret[ok].mean() - T.COST) / risk
            grp = 'new' if b in new else ('15' if b in basket15 else '35')
            rows.append((b, grp, t0, te, int(k), rc, hb, hk))
    d = pd.DataFrame(rows, columns=['coin', 'grp', 'time', 'exit_time', 'kind', 'coin_r', 'hedge_BTC', 'hedge_basket'])
    for hname in HEDGES:
        d['pair_' + hname] = d['coin_r'] + d['hedge_' + hname]
    return d, filled, len(old), len(new)


# ---------------------------------------------------------------- inference
def daily(d, col, start, end):
    days = pd.date_range(start, end - pd.Timedelta(days=1), freq='D')
    g = d.groupby(d.time.dt.floor('D'))[col].agg(['sum', 'count']).reindex(days).fillna(0.0)
    return g['sum'].values, g['count'].values


def period_means(d, col):
    return [d[(d.time >= a) & (d.time < b)][col].mean() for _, a, b in PERIODS]


def verdict(mean_day, p, per, sh, dev_mean):
    pos = all(x > 0 for x in per)
    if mean_day > 0 and p < ALPHA and pos and dev_mean > 0:
        return 'CONFIRMED'
    if pos and sh >= 0.6:
        return 'CONSISTENT (not confirmed)'
    return 'NOT HELD'


def describe(tag, d, col):
    x, _ = daily(d, col, d.time.min().floor('D'), d.time.max().floor('D') + pd.Timedelta(days=1))
    top = d.groupby(d.time.dt.floor('D'))[col].sum().sort_values(ascending=False)
    print(f'    {tag:34s} n={len(d):5d}  mean={d[col].mean():+.4f} R  win={(d[col] > 0).mean() * 100:.1f}%  total={d[col].sum():+.1f} R  '
          f'daily Sharpe={T.sharpe(x):+.2f}  best 5 days {top.head(5).sum():+.1f} R  worst 5 {top.tail(5).sum():+.1f} R')


def error_rates(dev, col, unseen_counts, n_days, rng):
    """Frequency of each reading in samples shaped like UNSEEN, resampled from the dev days of this pair."""
    days = pd.date_range(T.START, DEV_END - pd.Timedelta(days=1), freq='D')
    g = dev.groupby(dev.time.dt.floor('D'))[col].agg(['sum', 'count']).reindex(days).fillna(0.0)
    s, c = g['sum'].values, g['count'].values
    n = len(s)
    scale = sum(unseen_counts) / max(c.sum() * n_days / n, 1)          # unseen trades per day relative to dev
    share = np.cumsum(np.array(unseen_counts) / sum(unseen_counts))
    nb = int(np.ceil(n_days / T.BLOCK))
    for label, shift in (('no edge (dev mean shifted to 0 R per pair)', -dev[col].mean()), ('dev effect true', 0.0)):
        res = {'CONFIRMED': 0, 'CONSISTENT (not confirmed)': 0, 'NOT HELD': 0}
        ss = (s + shift * c) * scale
        for _ in range(N_SIM):
            idx = ((rng.integers(0, n, nb)[:, None] + np.arange(T.BLOCK)[None, :]) % n).ravel()[:n_days]
            x = ss[idx]
            t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
            cut = (share * n_days).astype(int)
            per = [x[a:b].sum() for a, b in zip([0, cut[0], cut[1]], cut)]   # three consecutive spans with the unseen trade shares
            res[verdict(x.mean(), 0.0 if t > 1.96 else 1.0, per, T.sharpe(x), 1.0)] += 1
        print(f'    {label}: ' + '  '.join(f'{k} {v / N_SIM * 100:.1f}%' for k, v in res.items()))


def main():
    rng = np.random.default_rng(SEED)
    d, filled, n_old, n_new = collect()
    if CHECK:
        ok = np.isfinite(d[['coin_r', 'hedge_basket']].values).all() and (d.exit_time > d.time).all() and (d.exit_time <= d.time + HOLD * H4).all()
        print(f'check: {len(d)} pairs on {n_old} coins, kernel identical to the registered one, values finite and exit times inside the window: {bool(ok)}')
        return
    old = d[d.grp != 'new']
    dev, seen = old[old.time < DEV_END], old[(old.time >= DEV_END) & (old.time < SEEN_END)]
    unseen = d[(d.grp == 'new') | (d.time >= SEEN_END)]
    chk = seen[seen.time <= OLD_LAST_CLOSE - HOLD * H4]

    print(f'coins: {n_old} universe + {n_new} new   flat-filled 1H bars={filled}   data end {DATA_END}')
    print(f'pipeline check, unhedged coin leg: dev n={len(dev)} mean={dev.coin_r.mean():+.4f} R (must be 3,140, +0.0855)   '
          f'2026 to {OLD_LAST_CLOSE - HOLD * H4}: n={len(chk)} mean={chk.coin_r.mean():+.4f} R (must be 492, -0.049)')

    print('\n=== dev (50 coins, 2020-2025; the system was selected on this sample - not a test) ===')
    describe('unhedged coin leg', dev, 'coin_r')
    for hname in HEDGES:
        dd = dev.dropna(subset=['pair_' + hname])
        describe(f'pair, hedge {hname}', dd, 'pair_' + hname)
        print(f'      hedge leg alone {dd["hedge_" + hname].mean():+.4f} R   by year: '
              + '  '.join(f'{y}: {g["pair_" + hname].mean():+.3f} (n={len(g)})' for y, g in dd.groupby(dd.time.dt.year))
              + f'   15 coins {dd[dd.grp == "15"]["pair_" + hname].mean():+.4f}  35 coins {dd[dd.grp == "35"]["pair_" + hname].mean():+.4f}')

    print('\n=== seen (50 coins, 2026-01 .. 2026-09; unhedged result already read in round 10 - not a test) ===')
    describe('unhedged coin leg', seen, 'coin_r')
    for hname in HEDGES:
        describe(f'pair, hedge {hname}', seen.dropna(subset=['pair_' + hname]), 'pair_' + hname)

    newc = unseen[unseen.grp == 'new']
    counts = [int(((newc.time >= a) & (newc.time < b)).sum()) for _, a, b in PERIODS]
    first = unseen.time.min().floor('D')
    n_days = (DATA_END - first).days
    print(f'\n=== UNSEEN sample: counts only ===\n  pairs={len(unseen)}  new coins {len(newc)} ('
          + ', '.join(f'{p[0]}: {c}' for p, c in zip(PERIODS, counts)) + f')  50 coins from 2026-10: {len(unseen) - len(newc)}  days={n_days}')
    print(f'  pre-computed error rates of the reading ({N_SIM} block-resampled samples from the dev days; "confirmed" p approximated by t > 1.96):')
    for hname in HEDGES:
        print(f'   hedge {hname}')
        error_rates(dev.dropna(subset=['pair_' + hname]), 'pair_' + hname, counts, n_days, rng)

    print('\n=== UNSEEN results ===')
    describe('unhedged coin leg (descriptive)', unseen, 'coin_r')
    out = {}
    for hname in HEDGES:
        col = 'pair_' + hname
        u = unseen.dropna(subset=[col])
        x, _ = daily(u, col, first, DATA_END)
        W = T.block_weights(len(x), T.N_BOOT, rng)
        p = float((((W @ x) / W.sum(1)) <= 0).mean())
        per = period_means(u[u.grp == 'new'], col)
        late = u[u.grp != 'new']
        describe(f'pair, hedge {hname}', u, col)
        print(f'      daily mean={x.mean():+.4f} R  block-bootstrap p={p:.4f}  new coins by period: '
              + '  '.join(f'{pp[0]}: {m:+.4f} (n={c})' for pp, m, c in zip(PERIODS, per, counts))
              + f'   50 coins from 2026-10: {late[col].mean():+.4f} (n={len(late)})   hedge leg alone {u["hedge_" + hname].mean():+.4f} R')
        print('      by year: ' + '  '.join(f'{y}: {g[col].mean():+.3f} (n={len(g)})' for y, g in u.groupby(u.time.dt.year)))
        out[hname] = verdict(x.mean(), p, per, T.sharpe(x), dev.dropna(subset=[col])[col].mean())
        print(f'      -> V{HEDGES.index(hname) + 1} ({hname} hedge): {out[hname]}')
    d.to_csv(os.path.join(T.ROOT, 'scripts', 'ta_hedged_V_trades.csv'), index=False)
    print('\nSUMMARY: ' + '   '.join(f'V{i + 1} {h}: {out[h]}' for i, h in enumerate(HEDGES)))


if __name__ == '__main__':
    main()
