"""
PRE-REGISTERED TEST (RESEARCH_FINDINGS.md "第十輪 Z", 2026-11-25).
The round-8 rule library on two other bar sizes, to finish the "pure
technical analysis, holds <= 48 hours" question. prereg_ta_library.py is
frozen and reused (signals, kernels, reality_check, adaptive).

  python scripts/prereg_ta_granularity.py 4h
  python scripts/prereg_ta_granularity.py 15m

Same as round 8: 50 coins, DEV 2020-01 .. 2025-12, 2026 not read, entry
at the signal-bar close, stop first inside a bar, 0.14 % + funding, one
position per system per coin, R = net return / stop distance, ATR = 14
bars, excess R against entering at every bar of the same coin / side /
exit / month. Indicator settings stay the same NUMBER OF BARS.
Different from round 8:
  * bars: 4H built from the 1H series (complete bars only); 15-minute
    built from the 5-minute series (the few gaps are filled with flat
    bars, the count is printed).
  * exits  4H : A SL2/TP4 12 bars (48 h)  B SL2/TP2 6 bars  C SL3 3 bars
           15m: A SL2/TP4 48 bars (12 h)  B SL2/TP2 24 bars C SL3 12 bars
  * sizing: every trade risks 1 R, no daily cap (the round-8 lesson).
  * the two rules defined on hourly clock bars (orb, pdh) produce no
    signal here and drop out: 34 rules, 204 systems.

Hypotheses, Bonferroni alpha = 0.05 / 4 = 0.0125, criteria as round 8:
  H_Z1 (4H)  / H_Z3 (15m)  reality check on the daily EXCESS series of
        every (system, all days / OFF days) pair with >= 300 trades;
        pass = adjusted p < 0.0125 and raw R per trade > 0 in all four cells.
  H_Z2 (4H)  / H_Z4 (15m)  adaptive selection, 12-month lookback, monthly,
        top decile with t > 0, OOS 2021-03 .. 2025-12; pass = mean daily
        R > 0, block-bootstrap p < 0.0125, both sub-periods > 0, above the
        95th percentile of random same-size selections.
Printed, never gating: family table, top pairs, best raw R per trade.
Nothing is re-tuned; run once per bar size.
"""
import os
import sys

import numpy as np
import pandas as pd

MODE = sys.argv[1] if len(sys.argv) > 1 else ''
sys.argv = sys.argv[:1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prereg_ta_library as T  # noqa: E402

T.ALPHA, T.LOOKBACKS = 0.05 / 4, (12,)
SEED = 20261127
SPEC = {'4h': (pd.Timedelta(hours=4), [('A', 2.0, 4.0, 12), ('B', 2.0, 2.0, 6), ('C', 3.0, 0.0, 3)]),
        '15m': (pd.Timedelta(minutes=15), [('A', 2.0, 4.0, 48), ('B', 2.0, 2.0, 24), ('C', 3.0, 0.0, 12)])}
OHLC = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
NAMES = ['X', 'E', 'N', 'S', 'SE', 'X15', 'X35', 'N15', 'N35', 'S15', 'S35']


def bars(b, mode):
    """(frame, number of flat-filled source bars) for one coin at the requested bar size."""
    if mode == '4h':
        src, step, per = T.load(b), pd.Timedelta(hours=1), 4
    else:
        src = pd.read_csv(os.path.join(T.CACHE, 'universe_5m', f'{b}_USDT_5m.csv'), parse_dates=['timestamp'])
        step, per = pd.Timedelta(minutes=5), 3
    src = src[(src.timestamp >= T.START) & (src.timestamp < T.END)].drop_duplicates('timestamp').set_index('timestamp').sort_index()
    grid = pd.date_range(src.index[0], src.index[-1], freq=step)
    filled = len(grid) - len(src)
    if filled:
        src = src.reindex(grid)
        gap = src['close'].isna()
        src['close'] = src['close'].ffill()
        for k in ('open', 'high', 'low'):
            src[k] = src[k].where(~gap, src['close'])
        src['volume'] = src['volume'].fillna(0.0)
    out = src.resample(SPEC[mode][0]).agg(OHLC)
    out = out[src['close'].resample(SPEC[mode][0]).count() == per]
    out = out.rename_axis('timestamp').reset_index()
    assert (np.diff(out.timestamp.values) == np.timedelta64(SPEC[mode][0])).all(), f'{b}: bars not contiguous'
    return out, filled


def funding_cum(b, close_t):
    fdir = 'funding_basket' if b in T.ORIGINAL + T.MAJORS else 'funding_universe'
    f = pd.read_csv(os.path.join(T.CACHE, fdir, f'{b}_USDT_funding.csv'))
    f['timestamp'] = pd.to_datetime(f['timestamp'], format='mixed').dt.floor('s')
    f = f.drop_duplicates('timestamp').set_index('timestamp')['funding_rate'].sort_index()
    f = f[f.index < T.END]
    cs = np.concatenate([[0.0], np.cumsum(f.values)])
    return cs[np.searchsorted(f.index.values.astype('datetime64[ns]'), close_t, side='right')]


def build(mode):
    step, exits = SPEC[mode]
    basket = set(T.ORIGINAL + T.MAJORS)
    n_days, K = (T.END - T.START).days, len(T.SYSTEMS)
    M = {k: np.zeros((n_days, K)) for k in NAMES}
    sid = {s: k for k, s in enumerate(T.SYSTEMS)}
    filled_total = 0
    for b in T.universe():
        df, filled = bars(b, mode)
        filled_total += filled
        a = {k: np.ascontiguousarray(df[k].values, dtype=np.float64) for k in ('open', 'high', 'low', 'close')}
        o, h, l, c = a['open'], a['high'], a['low'], a['close']
        atr = np.ascontiguousarray(T.compute_atr(df).values, dtype=np.float64)
        close_t = pd.DatetimeIndex(df.timestamp.values.astype('datetime64[ns]')) + step
        fcum = funding_cum(b, close_t.values)
        sg = T.signals(df)
        day = ((close_t - T.START) / pd.Timedelta(days=1)).astype(int).values
        month = ((close_t.year - T.START.year) * 12 + close_t.month - 1).values
        g = '15' if b in basket else '35'
        for ename, slm, tpm, hold in exits:
            for side, s in (('L', 1), ('S', -1)):
                bench = T.bench_all(s, o, h, l, c, atr, fcum, slm, tpm, hold, T.COST, T.WARM)
                ok = np.isfinite(bench)
                bm = np.bincount(month[ok], bench[ok], minlength=73) / np.maximum(np.bincount(month[ok], minlength=73), 1)
                for r in T.RULES:
                    idx, out = T.run_system(sg[r][0 if s > 0 else 1], s, o, h, l, c, atr, fcum, slm, tpm, hold, T.COST, T.WARM)
                    if not len(idx):
                        continue
                    k, d = sid[(r, side, ename)], day[idx]
                    rs, es = np.bincount(d, out, minlength=n_days), np.bincount(d, out - bm[month[idx]], minlength=n_days)
                    ns = np.bincount(d, minlength=n_days)
                    M['S'][:, k] += rs
                    M['SE'][:, k] += es
                    M['N'][:, k] += ns
                    M['S' + g][:, k] += rs
                    M['N' + g][:, k] += ns
        print(f'  {b}', flush=True)
    M['X'], M['E'], M['X15'], M['X35'] = M['S'], M['SE'], M['S15'], M['S35']
    return M, filled_total


def main():
    assert MODE in SPEC, 'usage: prereg_ta_granularity.py 4h|15m'
    rng = np.random.default_rng(SEED + (0 if MODE == '4h' else 1))
    M, filled = build(MODE)
    n_days = (T.END - T.START).days
    dates = T.START + pd.to_timedelta(np.arange(n_days), unit='D')
    ann = T.btc_ann30().shift(1).reindex(dates)
    first = int(np.argmax(M['N'].sum(1) > 0))
    valid = (np.arange(n_days) >= first) & ann.notna().values
    off = (ann <= T.GATE).values
    split_day = (T.SPLIT - T.START).days
    tot = M['N'].sum()
    active = int((M['N'].sum(0) > 0).sum())
    print(f'\n[{MODE}] systems with trades={active}  trades={int(tot):,}  days={int(valid.sum())}  off days={int((valid & off).sum())}  '
          f'pooled raw R per trade={M["S"].sum() / tot:+.4f}  flat-filled source bars={filled}')
    T.family_table(M, valid, off)
    res = T.reality_check(M, valid, off, split_day, rng)
    a = res[res.slice == 'all']
    best = a.sort_values('raw_R', ascending=False).head(8)
    print('  best raw R per trade (all days): ' + '   '.join(
        f'{r.system} n={r.n} raw={r.raw_R:+.3f} ex={r.excess_R:+.3f} cells=' + '/'.join(f'{x:+.2f}' for x in r.cells) for r in best.itertuples()))
    print(f'  systems with raw R > 0 (all days): {int((a.raw_R > 0).sum())} of {int((a.n > 0).sum())}; four cells > 0: {int(a.cells_positive.sum())}; '
          f'median raw {a[a.n > 0].raw_R.median():+.4f}  median excess {a[a.n > 0].excess_R.median():+.4f}')
    res.drop(columns='cells').assign(**{f'cell{i}': res.cells.apply(lambda x, i=i: x[i]) for i in range(4)}).to_csv(
        os.path.join(T.ROOT, 'scripts', f'ta_granularity_Z_{MODE}_systems.csv'), index=False)
    w2 = T.adaptive(M, valid, split_day, rng)
    print(f'\nSUMMARY [{MODE}]: reality check {"PASS" if res["pass"].any() else "FAIL"}  adaptive L=12 {"PASS" if w2[12] else "FAIL"}')


if __name__ == '__main__':
    main()
