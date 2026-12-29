"""
PRE-REGISTERED TEST (RESEARCH_FINDINGS.md "第七輪 U1／U3", 2026-11-25).
Short-term ideas that do not need a funding frenzy; every position is
closed after 48 hours. 2026 untouched. Cost 0.14 % round trip plus actual
funding over the hold.

FILL ASSUMPTION: entry at the close of the bar on which the signal is
complete (daily close for U1, 1H close for U3), exit at the close 48
hours later. No stops.

  H_U1 crowded shorts (the untested mirror of H_H1): per coin, f3 = mean
       of the daily mean funding over the last 3 days, z-scored on its
       own trailing 90 days (>= 60), exactly as prereg_crowd_short. Event
       at the daily close when z < -1 AND f3 < 0 (shorts are paying). No
       new entry in that coin while in the trade. 50 coins, 2020-01 ..
       2025-12, periods 2020-23 / 2024-25. The direction is NOT assumed:
         H_U1L  go LONG  for 2 days (squeeze; the long also receives funding)
         H_U1S  go SHORT for 2 days (funding as a trend indicator, as H_H1
                found on the positive side; the short pays funding)
       The two net returns sum to minus twice the cost, so at most one can pass.
  H_U3 implied-volatility panic: BTC and ETH, Deribit DVOL hourly close.
       d24 = log(DVOL / DVOL 24h earlier), z = d24 / std of d24 over the
       previous 720 hours (>= 360, current bar excluded). When z > 2.5 AND
       the perp's own 24-hour return is negative, go LONG at that 1H
       close for 48 hours. No new entry in that asset while in the trade.
       2021-04 .. 2025-12, periods 2021-23 / 2024-25.

Inference (three hypotheses, Bonferroni alpha 0.05 / 3 = 0.0167 each):
mean net return per trade, one-sided p from a bootstrap that resamples
ENTRY DAYS (10,000 draws). Pass = mean > 0, p < 0.0167, mean > 0 in both
periods, and mean > 0 in the 15-coin basket AND the 35 unseen coins (U1)
or in BTC AND ETH (U3). Fewer than 60 trades = untestable, not a verdict.

Printed always, never gating: trade-level t, win rate, price / funding
split, U1 by year. Nothing is re-tuned; run once.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dev_volume_confirm import ROUND_TRIP_FRICTION  # noqa: E402
from dev_coin_personality import ORIGINAL, MAJORS, load  # noqa: E402
from dev_regime_switch import full_daily_panel  # noqa: E402
from prereg_short_horizon import Funding, cluster_p  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DVOL = os.path.join(ROOT, 'data', 'backtest_cache', 'deribit')
END, SPLIT = pd.Timestamp('2026-01-01'), pd.Timestamp('2024-01-01')
U1_START, ZWIN, ZMIN, ZCUT, HOLD_D = pd.Timestamp('2020-01-01'), 90, 60, 1.0, 2
U3_Z, U3_WIN, U3_MIN, HOLD_H = 2.5, 720, 360, 48
N_MIN, ALPHA, SEED = 60, 0.05 / 3, 20261125
COST = ROUND_TRIP_FRICTION


def u1_events(b, px, f8, fund):
    c = px[b].dropna()
    c = c[(c.index >= U1_START) & (c.index < END)]
    f3 = f8.resample('1D').mean().rolling(3).mean().reindex(c.index)
    sd = f3.rolling(ZWIN, min_periods=ZMIN).std().replace(0, np.nan)
    z = (f3 - f3.rolling(ZWIN, min_periods=ZMIN).mean()) / sd
    idx, rows, last_exit = c.index, [], pd.Timestamp('2000-01-01')
    for i in range(len(idx) - HOLD_D):
        t = idx[i]
        if t < last_exit or not np.isfinite(z.iloc[i]) or not (z.iloc[i] < -ZCUT and f3.iloc[i] < 0):
            continue
        t0, t1 = t + pd.Timedelta(days=1), idx[i + HOLD_D] + pd.Timedelta(days=1)     # daily close = next midnight
        rows.append((b, t0, np.log(c.iloc[i + HOLD_D] / c.iloc[i]), fund.paid(t0, t1)))
        last_exit = idx[i + HOLD_D]
    return rows


def u3_events(b, fund):
    df = load(b)
    df = df[df.timestamp < END].sort_values('timestamp').reset_index(drop=True)
    v = pd.read_csv(os.path.join(DVOL, f'{b}_dvol_1h.csv'), parse_dates=['timestamp'])
    v = v[v.timestamp < END].set_index('timestamp')['close']
    v = v.reindex(pd.date_range(v.index.min(), v.index.max(), freq='1h'))
    d24 = np.log(v / v.shift(24))
    z = (d24 / d24.rolling(U3_WIN, min_periods=U3_MIN).std().shift(1)).reindex(df.timestamp).values
    ts, c = df.timestamp.values, df.close.values
    rows, busy_until = [], -1
    for i in range(24, len(df) - HOLD_H):
        if i <= busy_until or not np.isfinite(z[i]) or z[i] <= U3_Z or not (c[i] < c[i - 24]):
            continue
        if ts[i + HOLD_H] - ts[i] != np.timedelta64(HOLD_H, 'h') or ts[i] - ts[i - 24] != np.timedelta64(24, 'h'):
            continue
        t0, t1 = pd.Timestamp(ts[i]) + pd.Timedelta(hours=1), pd.Timestamp(ts[i + HOLD_H]) + pd.Timedelta(hours=1)
        rows.append((b, t0, np.log(c[i + HOLD_H] / c[i]), fund.paid(t0, t1)))
        busy_until = i + HOLD_H
    return rows


def judge(name, d, rng, groups, first_period):
    print(f'\n=== {name} ===')
    if len(d) < N_MIN:
        print(f'  only {len(d)} trades: untestable')
        return False
    p = cluster_p(d, rng)
    t = d.r.mean() / (d.r.std(ddof=1) / np.sqrt(len(d)))
    parts = {first_period: d[d.time < SPLIT], '2024-25': d[d.time >= SPLIT]}
    parts.update({k: d[m(d)] for k, m in groups.items()})
    print(f'  all      n={len(d):6d}  mean={d.r.mean()*1e4:+8.1f} bp  win={(d.r > 0).mean()*100:4.1f}%  trade-level t={t:+.2f}  '
          f'day-clustered p={p:.4f}  entry days={d.time.dt.floor("D").nunique()}  price={d.price.mean()*1e4:+.1f} bp  funding={d.fund.mean()*1e4:+.1f} bp')
    for k, x in parts.items():
        print(f'  {k:8s} n={len(x):6d}  mean={(x.r.mean() if len(x) else np.nan)*1e4:+8.1f} bp')
    ok = bool(d.r.mean() > 0 and p < ALPHA and all(len(x) and x.r.mean() > 0 for x in parts.values()))
    print(f'  -> {name.split()[0]} {"PASS" if ok else "FAIL"}')
    return ok


def main():
    rng = np.random.default_rng(SEED)
    basket = set(ORIGINAL + MAJORS)
    px, funding = full_daily_panel()
    px = px[px.index < END]
    fund = {b: Funding(funding[b]) for b in px.columns}

    rows = [r for b in px.columns for r in u1_events(b, px, funding[b][funding[b].index < END], fund[b])]
    e = pd.DataFrame(rows, columns=['coin', 'time', 'logret', 'paid'])
    e['sample'] = np.where(e.coin.isin(basket), '15', '35')
    samples = {'15': lambda d: d['sample'] == '15', '35': lambda d: d['sample'] == '35'}
    long_ = e.assign(price=e.logret, fund=-e.paid, r=e.logret - e.paid - COST)
    short = e.assign(price=-e.logret, fund=e.paid, r=-e.logret + e.paid - COST)
    print(f'U1 events: {len(e)}  coins {e.coin.nunique()}  entry days {e.time.dt.floor("D").nunique()}')
    ok_l = judge('H_U1L crowded shorts -> LONG 2 days (net)', long_, rng, samples, '2020-23')
    ok_s = judge('H_U1S crowded shorts -> SHORT 2 days (net)', short, rng, samples, '2020-23')
    print('  descriptive, LONG side by year (bp): ' + '  '.join(f'{y}: {g.r.mean()*1e4:+.0f} (n={len(g)})' for y, g in long_.groupby(long_.time.dt.year)))
    e.to_csv(os.path.join(ROOT, 'scripts', 'short_horizon_U1_events.csv'), index=False)

    rows = [r for b in ('BTC', 'ETH') for r in u3_events(b, fund[b])]
    v = pd.DataFrame(rows, columns=['coin', 'time', 'logret', 'paid'])
    v = v.assign(price=v.logret, fund=-v.paid, r=v.logret - v.paid - COST)
    ok_3 = judge('H_U3 DVOL panic with price down -> LONG 48h (net)', v, rng,
                 {'BTC': lambda d: d.coin == 'BTC', 'ETH': lambda d: d.coin == 'ETH'}, '2021-23')
    v.to_csv(os.path.join(ROOT, 'scripts', 'short_horizon_U3_trades.csv'), index=False)
    print(f'\nSUMMARY: U1L {"PASS" if ok_l else "FAIL"}  U1S {"PASS" if ok_s else "FAIL"}  U3 {"PASS" if ok_3 else "FAIL"}')


if __name__ == '__main__':
    main()
