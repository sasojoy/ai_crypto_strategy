"""
2026 ONE-SHOT for the round-10 passer (RESEARCH_FINDINGS.md "第十輪 Z",
section "diverg|L|A（4H）的 2026 一次性檢定", registered before running).

System: 4H bars, RSI bullish divergence (prereg_ta_library.signals
'diverg', long side), entry at the signal-bar close, SL 2 ATR, TP 4 ATR,
at most 12 bars (48 h), 0.14 % + funding, one position per coin, 1 R per
trade. Nothing is changed from the dev run.

2026 trades: signal-bar close on or after 2026-01-01 with a complete
12-bar window (data to 2026-09-30 12:00). Reading fixed in round 8:
  CONFIRMED   daily mean > 0, block-bootstrap p < 0.05, 15-coin and
              35-coin mean R per trade both > 0
  CONSISTENT  both groups > 0 and annualised daily Sharpe >= 0.6
  NOT HELD    otherwise
The script prints the dev pipeline check and the pre-computed error
rates of that reading BEFORE any 2026 number. Run once.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.argv = sys.argv[:1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prereg_ta_library as T  # noqa: E402
import prereg_ta_granularity as Z  # noqa: E402

HEND = pd.Timestamp('2026-10-01')
STEP = pd.Timedelta(hours=4)
EXITS = Z.SPEC['4h'][1]                      # A is the test, B and C are descriptive
NULL_MEAN, N_SIM, SEED = -0.025, 5000, 20261128


def bars_full(b):
    dev = T.load(b)
    hold = pd.read_csv(os.path.join(T.CACHE, 'holdout_2026', f'{b}_USDT_1h.csv'), parse_dates=['timestamp'])
    src = pd.concat([dev, hold[hold.timestamp >= T.END]])
    src = src[(src.timestamp >= T.START) & (src.timestamp < HEND)].drop_duplicates('timestamp').set_index('timestamp').sort_index()
    grid = pd.date_range(src.index[0], src.index[-1], freq='1h')
    filled = len(grid) - len(src)
    if filled:
        src = src.reindex(grid)
        gap = src['close'].isna()
        src['close'] = src['close'].ffill()
        for k in ('open', 'high', 'low'):
            src[k] = src[k].where(~gap, src['close'])
        src['volume'] = src['volume'].fillna(0.0)
    out = src.resample(STEP).agg(Z.OHLC)
    out = out[src['close'].resample(STEP).count() == 4].rename_axis('timestamp').reset_index()
    assert (np.diff(out.timestamp.values) == np.timedelta64(STEP)).all(), f'{b}: bars not contiguous'
    return out, filled


def funding_cum(b, close_t):
    fdir = 'funding_basket' if b in T.ORIGINAL + T.MAJORS else 'funding_universe'
    f = pd.concat([pd.read_csv(os.path.join(T.CACHE, fdir, f'{b}_USDT_funding.csv')),
                   pd.read_csv(os.path.join(T.CACHE, 'holdout_2026', f'{b}_USDT_funding.csv'))])
    f['timestamp'] = pd.to_datetime(f['timestamp'], format='mixed').dt.floor('s')
    f = f.drop_duplicates('timestamp').set_index('timestamp')['funding_rate'].sort_index()
    f = f[f.index < HEND]
    cs = np.concatenate([[0.0], np.cumsum(f.values)])
    return cs[np.searchsorted(f.index.values.astype('datetime64[ns]'), close_t, side='right')]


def trades():
    basket = set(T.ORIGINAL + T.MAJORS)
    rows, filled = [], 0
    for b in T.universe():
        df, f = bars_full(b)
        filled += f
        a = {k: np.ascontiguousarray(df[k].values, dtype=np.float64) for k in ('open', 'high', 'low', 'close')}
        o, h, l, c = a['open'], a['high'], a['low'], a['close']
        atr = np.ascontiguousarray(T.compute_atr(df).values, dtype=np.float64)
        close_t = pd.DatetimeIndex(df.timestamp.values.astype('datetime64[ns]')) + STEP
        fcum = funding_cum(b, close_t.values)
        sig = T.signals(df)['diverg'][0]
        month = ((close_t.year - T.START.year) * 12 + close_t.month - 1).values
        for ename, slm, tpm, hold in EXITS:
            bench = T.bench_all(1, o, h, l, c, atr, fcum, slm, tpm, hold, T.COST, T.WARM)
            ok = np.isfinite(bench)
            bm = np.bincount(month[ok], bench[ok], minlength=96) / np.maximum(np.bincount(month[ok], minlength=96), 1)
            idx, out = T.run_system(sig, 1, o, h, l, c, atr, fcum, slm, tpm, hold, T.COST, T.WARM)
            rows += [(b, close_t[i], r, r - bm[month[i]], '15' if b in basket else '35', ename) for i, r in zip(idx, out)]
    d = pd.DataFrame(rows, columns=['coin', 'time', 'r', 'ex', 'grp', 'exit'])
    return d, filled


def daily(d, start, end):
    """Per calendar day in [start, end): sum of R and trade counts, total and per group."""
    days = pd.date_range(start, end - pd.Timedelta(days=1), freq='D')
    key = d.time.dt.floor('D')
    f = lambda x, col: x.groupby(key[x.index])[col].agg(['sum', 'count']).reindex(days).fillna(0.0)  # noqa: E731
    tot, g15, g35 = f(d, 'r'), f(d[d.grp == '15'], 'r'), f(d[d.grp == '35'], 'r')
    return tot['sum'].values, np.c_[g15['sum'].values, g15['count'].values, g35['sum'].values, g35['count'].values]


def sharpe(x):
    return x.mean() / x.std(ddof=1) * np.sqrt(365) if x.std(ddof=1) > 0 else np.nan


def verdict(mean_day, p, m15, m35, sh):
    if mean_day > 0 and p < 0.05 and m15 > 0 and m35 > 0:
        return 'CONFIRMED'
    if m15 > 0 and m35 > 0 and sh >= 0.6:
        return 'CONSISTENT (not confirmed)'
    return 'NOT HELD'


def error_rates(dev, n_days, rng):
    """Frequency of each reading in samples of n_days built from the dev days, under no edge and under the dev edge."""
    first = dev.time.min().floor('D')
    _, g = daily(dev, first, T.END)
    n = len(g)
    nb = int(np.ceil(n_days / T.BLOCK))
    print(f'  pre-computed error rates ({N_SIM} block-resampled samples of {n_days} days from {n} dev days; "confirmed" p approximated by t > 1.645):')
    for label, shift in (('no edge (mean shifted to %+.3f R per trade)' % NULL_MEAN, NULL_MEAN - dev.r.mean()), ('dev edge true', 0.0)):
        s15, n15, s35, n35 = g[:, 0] + shift * g[:, 1], g[:, 1], g[:, 2] + shift * g[:, 3], g[:, 3]
        res = {'CONFIRMED': 0, 'CONSISTENT (not confirmed)': 0, 'NOT HELD': 0}
        for _ in range(N_SIM):
            idx = ((rng.integers(0, n, nb)[:, None] + np.arange(T.BLOCK)[None, :]) % n).ravel()[:n_days]
            x = s15[idx] + s35[idx]
            t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
            m15 = s15[idx].sum() / max(n15[idx].sum(), 1)
            m35 = s35[idx].sum() / max(n35[idx].sum(), 1)
            res[verdict(x.mean(), 0.0 if t > 1.645 else 1.0, m15, m35, sharpe(x))] += 1
        print(f'    {label}: ' + '  '.join(f'{k} {v / N_SIM * 100:.1f}%' for k, v in res.items()))


def main():
    rng = np.random.default_rng(SEED)
    d, filled = trades()
    a = d[d['exit'] == 'A']
    dev, new = a[a.time < T.END], a[a.time >= T.END]

    print(f'pipeline check, dev segment (must be n=3,140, +0.085 R): n={len(dev)}  mean={dev.r.mean():+.4f} R  flat-filled 1H bars={filled}')
    print('  dev by year: ' + '  '.join(f'{y}: {g.r.mean():+.3f} (n={len(g)})' for y, g in dev.groupby(dev.time.dt.year)))
    day_sum = dev.groupby(dev.time.dt.floor('D')).r.sum().sort_values(ascending=False)
    x_dev, _ = daily(dev, dev.time.min().floor('D'), T.END)
    print(f'  dev total {dev.r.sum():+.1f} R over {len(day_sum)} entry days; best 5 days give {day_sum.head(5).sum():+.1f} R, worst 5 {day_sum.tail(5).sum():+.1f} R; '
          f'win rate {(dev.r > 0).mean() * 100:.1f}%; daily Sharpe {sharpe(x_dev):+.2f}; trades per year {len(dev) / ((T.END - dev.time.min()).days / 365):.0f}')
    last_entry = HEND - pd.Timedelta(days=2)
    n_days = (last_entry - T.END).days
    error_rates(dev, n_days, rng)

    print(f'\n=== 2026 one-shot: 4H RSI bullish divergence, long, exit A  ({T.END.date()} .. {last_entry.date()}, {n_days} days) ===')
    x, g = daily(new, T.END, last_entry)
    W = T.block_weights(len(x), T.N_BOOT, rng)
    p = float((((W @ x) / W.sum(1)) <= 0).mean())
    m15, m35 = g[:, 0].sum() / max(g[:, 1].sum(), 1), g[:, 2].sum() / max(g[:, 3].sum(), 1)
    t = new.r.mean() / (new.r.std(ddof=1) / np.sqrt(len(new)))
    print(f'  n={len(new)}  mean={new.r.mean():+.4f} R per trade  win={(new.r > 0).mean() * 100:.1f}%  trade-level t={t:+.2f}  total={new.r.sum():+.1f} R  excess={new.ex.mean():+.4f} R')
    print(f'  daily mean={x.mean():+.4f} R  Sharpe={sharpe(x):+.2f}  block-bootstrap p={p:.4f}  15 coins {m15:+.4f} R (n={int(g[:, 1].sum())})  35 coins {m35:+.4f} R (n={int(g[:, 3].sum())})')
    print('  by quarter: ' + '  '.join(f'Q{q}: {gq.r.mean():+.3f} (n={len(gq)})' for q, gq in new.groupby(new.time.dt.quarter)))
    print(f'  -> 2026: {verdict(x.mean(), p, m15, m35, sharpe(x))}')
    for e in ('B', 'C'):
        y = d[(d['exit'] == e) & (d.time >= T.END)]
        yd = d[(d['exit'] == e) & (d.time < T.END)]
        print(f'  descriptive, same entry with exit {e}: 2026 n={len(y)} mean={y.r.mean():+.4f} R   (dev n={len(yd)} mean={yd.r.mean():+.4f} R)')
    new.to_csv(os.path.join(T.ROOT, 'scripts', 'holdout_ta_library_trades.csv'), index=False)


if __name__ == '__main__':
    main()
