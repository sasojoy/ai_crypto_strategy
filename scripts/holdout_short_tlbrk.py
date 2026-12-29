"""
ONE-SHOT CLEAN-DATA TEST after round 22 (RESEARCH_FINDINGS.md "第二十二輪之後"). Run once.

Primary (fixed before reading any 2026 return): tl_brk4 | exit A | gate B30, SHORT side, 4H bars (break of a
rising trendline through two confirmed swing lows, zigzag scale 4 ATR; stop 2 ATR, target 4 ATR, 12 bars max;
short only when BTC's 30-day return is negative). Rule, kernel, gate and cost are the frozen round-22 code.
Sample: entries whose signal bar closes in [2026-01-01, 2026-11-24), both pools (50 DEV coins + 54 new coins).
2026 is known to have been a falling market, so raw R alone is not enough: the test also needs EXCESS over the
gated every-bar short (ALLBAR | A | B30, same coin and month).
  CONFIRMED   pooled raw R per trade > 0 with p < 0.05 AND pooled excess R per trade > 0 with p < 0.05
              (one-sided, 5-day block bootstrap over entry days), and raw R > 0 in each pool.
  CONSISTENT  not confirmed, but raw and excess > 0 pooled and raw > 0 in each pool.
  NOT HELD    otherwise.
Pipeline check: on the extended frames, the 50-pool trades entered before 2025-12-01 must equal the frozen
round-22 build (count and R sum per day) - abort otherwise.
Descriptive only: tl_brk4 B B30, tri_s4 A NONE, tl_brk4 A NONE, rect2 A NONE, tl_brk4 A C30B30, quarters.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
sys.argv = sys.argv[:1]

import prereg_short_both as SH  # noqa: E402
import prereg_ta_library as T  # noqa: E402
import prereg_ta_granularity as Z  # noqa: E402
import prereg_ta_trendgate as TG  # noqa: E402
from fetch_holdout_2026 import coins as universe  # noqa: E402

END2 = pd.Timestamp('2026-11-26')
T0, T1 = pd.Timestamp('2026-01-01'), pd.Timestamp('2026-11-24')
PRIMARY = ('tl_brk4', 'A', 'B30')
DESC = [('tl_brk4', 'B', 'B30'), ('tri_s4', 'A', 'NONE'), ('tl_brk4', 'A', 'NONE'), ('rect2', 'A', 'NONE'),
        ('tl_brk4', 'A', 'C30B30')]
EX = {e[0]: e for e in SH.EXITS}


def read(path):
    d = pd.read_csv(path)
    d['timestamp'] = pd.to_datetime(d['timestamp'], format='mixed').dt.floor('s')
    return d


def src_1h(b, new):
    if new:
        s = read(os.path.join(T.CACHE, 'universe2', f'{b}_USDT_1h.csv'))
    else:
        dev = T.load(b)
        dev = dev[dev.timestamp < T.END]
        h = pd.concat([read(os.path.join(T.CACHE, d, f'{b}_USDT_1h.csv')) for d in ('holdout_2026', 'holdout_2026q4')])
        s = pd.concat([dev, h[h.timestamp >= T.END]])
    return s[(s.timestamp >= T.START) & (s.timestamp < END2)].drop_duplicates('timestamp', keep='last')


def funding(b, new):
    if new:
        f = read(os.path.join(T.CACHE, 'universe2', f'{b}_USDT_funding.csv'))
    else:
        fdir = 'funding_basket' if b in T.ORIGINAL + T.MAJORS else 'funding_universe'
        dev = read(os.path.join(T.CACHE, fdir, f'{b}_USDT_funding.csv'))
        h = pd.concat([read(os.path.join(T.CACHE, d, f'{b}_USDT_funding.csv')) for d in ('holdout_2026', 'holdout_2026q4')])
        f = pd.concat([dev[dev.timestamp < T.END], h[h.timestamp >= T.END]])
    f = f.drop_duplicates('timestamp', keep='last').set_index('timestamp')['funding_rate'].sort_index()
    return f[f.index < END2]


def frame(b, new):
    """Same 4H construction as Z.bars, on the extended 1H series."""
    src = src_1h(b, new).set_index('timestamp').sort_index()
    grid = pd.date_range(src.index[0], src.index[-1], freq=pd.Timedelta(hours=1))
    if len(grid) != len(src):
        src = src.reindex(grid)
        gap = src['close'].isna()
        src['close'] = src['close'].ffill()
        for k in ('open', 'high', 'low'):
            src[k] = src[k].where(~gap, src['close'])
        src['volume'] = src['volume'].fillna(0.0)
    df = src.resample(Z.SPEC['4h'][0]).agg(Z.OHLC)
    df = df[src['close'].resample(Z.SPEC['4h'][0]).count() == 4].rename_axis('timestamp').reset_index()
    a = {k: np.ascontiguousarray(df[k].values, dtype=np.float64) for k in ('open', 'high', 'low', 'close')}
    atr = np.ascontiguousarray(T.compute_atr(df).values, dtype=np.float64)
    close_t = pd.DatetimeIndex(df.timestamp.values.astype('datetime64[ns]')) + Z.SPEC['4h'][0]
    f = funding(b, new)
    cs = np.concatenate([[0.0], np.cumsum(f.values)])
    fcum = cs[np.searchsorted(f.index.values.astype('datetime64[ns]'), close_t.values, side='right')]
    return df, a, atr, fcum, close_t


def trades(pool, series):
    names = universe() if pool == '50' else SH.NEW
    df, a, _, _, bt = frame('BTC', False)
    btc_s30 = TG.momentum_sign(bt, a['close'], 30)
    rows = []
    for b in names:
        df, a, atr, fcum, close_t = frame(b, pool == '54')
        o, h, l, c = a['open'], a['high'], a['low'], a['close']
        sig = SH.signals(df, a, atr, c)
        gates = TG.gate_arrays(close_t, c, bt, btc_s30)
        month = (close_t.year * 12 + close_t.month).values
        for (r, e, g) in series:
            _, slm, tpm, hold = EX[e]
            idx, out = T.run_system(sig[r] & gates[g][1], -1, o, h, l, c, atr, fcum, slm, tpm, hold, T.COST, T.WARM)
            bidx, bout = T.run_system(gates[g][1].copy(), -1, o, h, l, c, atr, fcum, slm, tpm, hold, T.COST, T.WARM)
            bm = pd.Series(bout).groupby(month[bidx]).mean()
            bench = bm.reindex(month[idx]).values
            for i, x, bb in zip(idx, out, bench):
                rows.append((pool, b, '|'.join((r, e, g)), close_t[i], x, x - bb))
    return pd.DataFrame(rows, columns=['pool', 'coin', 'series', 'entry', 'R', 'excess'])


def boot_p(d, col, seed=20261209):
    """One-sided p for sum(col)/n > 0, 5-day circular blocks over entry days."""
    days = pd.date_range(T0, T1 - pd.Timedelta(days=1), freq='D')
    g = d.groupby(d.entry.dt.floor('D'))
    s = g[col].sum().reindex(days, fill_value=0.0).values
    n = g[col].count().reindex(days, fill_value=0).values.astype(float)
    W = T.block_weights(len(days), 10000, np.random.default_rng(seed))
    return float((((W @ s) / np.maximum(W @ n, 1)) <= 0).mean())


def pipeline_check():
    R = SH.build('50')
    S, N = R[0], R[1]
    k = SH.KIDX[PRIMARY]
    t = trades('50', [PRIMARY])
    t = t[t.entry < pd.Timestamp('2025-12-01')]
    day = ((t.entry - T.START) / pd.Timedelta(days=1)).astype(int).values
    lim = (pd.Timestamp('2025-12-01') - T.START).days
    s2 = np.bincount(day, t.R.values, minlength=SH.ND)[:lim]
    n2 = np.bincount(day, minlength=SH.ND)[:lim]
    d = max(np.abs(s2 - S[:lim, k]).max(), np.abs(n2 - N[:lim, k]).max())
    print(f'pipeline check (50 pool, {PRIMARY}, entries before 2025-12-01): {int(n2.sum())} trades, max daily diff {d:.2e}')
    assert d < 1e-9, 'pipeline check failed - abort'


def main():
    pipeline_check()
    if MODE == 'check':
        return
    allt = pd.concat([trades(p, [PRIMARY] + DESC) for p in ('50', '54')])
    test = allt[(allt.entry >= T0) & (allt.entry < T1)]
    print(f'\ntest window entries {T0.date()} .. {T1.date()} (exclusive)')
    p = test[test.series == '|'.join(PRIMARY)]
    raw_p, ex_p = boot_p(p, 'R'), boot_p(p, 'excess')
    print('\n=== PRIMARY tl_brk4 | A | B30 (short) ===')
    print(f'  pooled: n={len(p)}  raw R/trade {p.R.mean():+.3f} (p {raw_p:.4f})  excess {p.excess.mean():+.3f} (p {ex_p:.4f})')
    for pool in ('50', '54'):
        q = p[p.pool == pool]
        print(f'  pool {pool}: n={len(q)}  raw {q.R.mean():+.3f}  excess {q.excess.mean():+.3f}')
    qs = p.groupby(p.entry.dt.quarter).agg(n=('R', 'size'), raw=('R', 'mean'), ex=('excess', 'mean'))
    print('  by quarter: ' + '  '.join(f'Q{i}: n={r.n} raw {r.raw:+.3f} ex {r.ex:+.3f}' for i, r in qs.iterrows()))
    pools_pos = all(p[p.pool == x].R.mean() > 0 for x in ('50', '54'))
    if p.R.mean() > 0 and raw_p < 0.05 and p.excess.mean() > 0 and ex_p < 0.05 and pools_pos:
        verdict = 'CONFIRMED'
    elif p.R.mean() > 0 and p.excess.mean() > 0 and pools_pos:
        verdict = 'CONSISTENT'
    else:
        verdict = 'NOT HELD'
    print('\n=== Descriptive ===')
    for s in DESC:
        q = test[test.series == '|'.join(s)]
        print(f'  {"|".join(s):20s} n={len(q):5d} raw {q.R.mean():+.3f} excess {q.excess.mean():+.3f}  '
              f'50: {q[q.pool == "50"].R.mean():+.3f}  54: {q[q.pool == "54"].R.mean():+.3f}')
    test.to_csv(os.path.join(T.ROOT, 'scripts', 'holdout_short_tlbrk_trades.csv'), index=False)
    print(f'\nCLEAN-DATA VERDICT (tl_brk4 | A | B30 short): {verdict}')


if __name__ == '__main__':
    main()
