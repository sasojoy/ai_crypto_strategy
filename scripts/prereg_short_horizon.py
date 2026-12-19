"""
PRE-REGISTERED TEST (RESEARCH_FINDINGS.md "第六輪 T1／T2／T3", 2026-11-25).
The user asked for short-term ideas: every position is closed within 48
hours. DEV WINDOW 2021-12-01 .. 2025-12-31 (positioning metrics start
2021-12), 2026 untouched. 50 coins. Cost 0.14 % round trip plus actual
funding over the hold.

FILL ASSUMPTION: every entry is at the close of the bar on which the
signal is complete (1H close for T1/T3, daily close for T2); signals use
the last 5-minute metrics snapshot inside that bar. Time exits are at a
bar close; SL/TP exits at the stop/target price, stop checked first.

  H_T1 retail rush, fast: per coin, x = log(all-account long/short ratio)
       at each 1H close, d24 = x - x(24h earlier), z = d24 / std of d24
       over the previous 720 hours (>= 360, current bar excluded). When
       |z| > 2.5 enter AGAINST the rush (z > 0: short, z < 0: long) at
       that close, exit at the close 48 hours later, no stop, no new
       entry in that coin while in the trade.
  H_T2 retail level, short hold: the H_E2 rule unchanged (daily close,
       log ratio z-scored on 90 days, |z| > 1, fade, no re-entry while in
       the trade) except the hold is 2 days instead of 5.
  H_T3 forced-move continuation: the P6 volume-burst event unchanged (1H
       volume ratio above the coin's frozen cutoff, direction = bar
       direction, 8-bar cooldown) restricted to bars where open interest
       fell hard: dOI = log(OI at the close / OI one hour earlier) below
       the 20th percentile of that coin's dOI over the previous 720 hours
       (>= 360, current bar excluded) and below zero. Enter WITH the bar,
       SL 2 x ATR(14), TP 4 x ATR, time stop 48 hours. Unit: R (= 2 ATR).

Inference (each hypothesis, Bonferroni alpha 0.05 / 3 = 0.0167): mean
net return per trade; one-sided p from a bootstrap that resamples ENTRY
DAYS (all trades entered on the same UTC day stay together, 10,000
draws). Pass = mean > 0, p < 0.0167, mean > 0 in BOTH 2021-23 and
2024-25, mean > 0 in the 15-coin basket AND the 35 unseen coins.

Printed always but never gating: trade-level t, win rate, T3 split by
funding regime (BTC 30-day annualised > 10 % or not) and the events with
OI NOT falling; the E2 5-day number as a pipeline check; T2's 1/3/5-day
holds. Side / year breakdowns only after a pass. Nothing is re-tuned; run once.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dev_volume_confirm import compute_atr, ROUND_TRIP_FRICTION  # noqa: E402
from dev_coin_personality import ORIGINAL, MAJORS, load  # noqa: E402
from dev_regime_switch import full_daily_panel  # noqa: E402
from fetch_holdout_2026 import coins as universe  # noqa: E402
from prereg_d1_regime import btc_ann30  # noqa: E402
import prereg_vol_burst_scanner as P6  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MET = os.path.join(ROOT, 'data', 'backtest_cache', 'metrics')
HOURLY_CACHE = os.path.join(ROOT, 'data', 'backtest_cache', 'metrics_hourly_last.csv')
START, END, SPLIT = pd.Timestamp('2021-12-01'), pd.Timestamp('2026-01-01'), pd.Timestamp('2024-01-01')
HOLD_H, T1_Z, T1_WIN, T1_MIN = 48, 2.5, 720, 360
T2_ZWIN, T2_ZMIN, T2_ZCUT, T2_HOLD = 90, 60, 1.0, 2
T3_Q, GATE = 0.20, 0.10
N_BOOT, ALPHA, SEED = 10000, 0.05 / 3, 20261125
COST = ROUND_TRIP_FRICTION


def hourly_metrics(coins):
    """Last 5-minute snapshot inside each UTC hour (label = hour start), all dates; callers cut the window."""
    if os.path.exists(HOURLY_CACHE):
        d = pd.read_csv(HOURLY_CACHE, parse_dates=['hour'])
    else:
        parts = []
        for b in coins:
            m = pd.read_csv(os.path.join(MET, f'{b}USDT.csv'), usecols=['create_time', 'sum_open_interest', 'count_long_short_ratio'])
            m['create_time'] = pd.to_datetime(m['create_time'], format='mixed')
            x = m.set_index('create_time').sort_index().resample('1h').last()
            x.columns = ['oi', 'all_acct']
            parts.append(x.assign(coin=b).rename_axis('hour').reset_index())
            print(f'  metrics {b}', flush=True)
        d = pd.concat(parts, ignore_index=True)
        d.to_csv(HOURLY_CACHE, index=False)
    return {b: g.set_index('hour')[['oi', 'all_acct']] for b, g in d.groupby('coin') if b in coins}


class Funding:
    """Sum of settlements in (t0, t1] for one coin."""
    def __init__(self, s):
        s = s.sort_index()
        self.t = s.index.values.astype('datetime64[ns]')
        self.c = np.concatenate([[0.0], np.cumsum(s.values)])

    def paid(self, t0, t1):
        a = np.searchsorted(self.t, pd.Timestamp(t0).to_datetime64(), side='right')
        b = np.searchsorted(self.t, pd.Timestamp(t1).to_datetime64(), side='right')
        return self.c[b] - self.c[a]


def frame(b, hm):
    """Dev-window 1H bars joined with the hourly metrics snapshot of the same bar."""
    df = load(b)
    df = df[(df.timestamp >= START - pd.Timedelta(days=10)) & (df.timestamp < END)].sort_values('timestamp').reset_index(drop=True)
    df['atr'] = compute_atr(df)
    m = hm.get(b)
    if m is None:
        return None
    m = m[m.index < END]
    full = pd.date_range(m.index.min(), m.index.max(), freq='1h')
    m = m.reindex(full)
    x = np.log(m['all_acct'].where(m['all_acct'] > 0))
    d24 = x - x.shift(24)
    z = d24 / d24.rolling(T1_WIN, min_periods=T1_MIN).std().shift(1)
    lo = np.log(m['oi'].where(m['oi'] > 0))
    doi = lo - lo.shift(1)
    q = doi.rolling(T1_WIN, min_periods=T1_MIN).quantile(T3_Q).shift(1)
    df['z24'] = z.reindex(df.timestamp).values
    df['doi'] = doi.reindex(df.timestamp).values
    df['doi_q'] = q.reindex(df.timestamp).values
    return df


def t1_trades(b, df, fund):
    ts, c, z = df.timestamp.values, df.close.values, df.z24.values
    rows, busy_until = [], -1
    for i in range(len(df) - HOLD_H):
        if i <= busy_until or not np.isfinite(z[i]) or abs(z[i]) <= T1_Z or ts[i] < np.datetime64(START):
            continue
        if ts[i + HOLD_H] - ts[i] != np.timedelta64(HOLD_H, 'h'):
            continue
        d = -np.sign(z[i])
        t0, t1 = pd.Timestamp(ts[i]) + pd.Timedelta(hours=1), pd.Timestamp(ts[i + HOLD_H]) + pd.Timedelta(hours=1)
        r = d * np.log(c[i + HOLD_H] / c[i]) - d * fund.paid(t0, t1) - COST
        rows.append((b, t0, d, r))
        busy_until = i + HOLD_H
    return rows


def t2_trades(b, daily_ratio, px, fund, hold):
    cl = px[b].dropna()
    cl = cl[(cl.index >= START) & (cl.index < END)]
    x = np.log(daily_ratio.where(daily_ratio > 0))
    z = ((x - x.rolling(T2_ZWIN, min_periods=T2_ZMIN).mean()) / x.rolling(T2_ZWIN, min_periods=T2_ZMIN).std()).reindex(cl.index)
    idx, rows, last_exit = cl.index, [], pd.Timestamp('2000-01-01')
    for i in range(len(idx) - hold):
        t = idx[i]
        if t < last_exit or not np.isfinite(z.iloc[i]) or abs(z.iloc[i]) <= T2_ZCUT:
            continue
        d = -np.sign(z.iloc[i])
        t0, t1 = t + pd.Timedelta(days=1), idx[i + hold] + pd.Timedelta(days=1)   # daily close = next midnight
        r = d * np.log(cl.iloc[i + hold] / cl.iloc[i]) - d * fund.paid(t0, t1) - COST
        rows.append((b, t0, d, r))
        last_exit = idx[i + hold]
    return rows


def sim48(c, h, l, i, sgn, a):
    """SL 2 ATR / TP 4 ATR / 48-bar time stop from the close of bar i. Returns (net R before funding, exit bar)."""
    entry, risk = c[i], 2 * a / c[i]
    sl, tp = entry - sgn * 2 * a, entry + sgn * 4 * a
    end = min(i + 1 + HOLD_H, len(c))
    px, j_exit = c[end - 1], end - 1
    for j in range(i + 1, end):
        if (l[j] <= sl) if sgn > 0 else (h[j] >= sl):
            px, j_exit = sl, j
            break
        if (h[j] >= tp) if sgn > 0 else (l[j] <= tp):
            px, j_exit = tp, j
            break
    return (sgn * (px - entry) / entry - COST) / risk, j_exit, risk


def t3_trades(b, df, cut, fund, ann):
    d2, ev = P6.events(df, cut)
    assert len(d2) == len(df)
    ts, c, h, l, atr = df.timestamp.values, df.close.values, df.high.values, df.low.values, df.atr.values
    doi, q = df.doi.values, df.doi_q.values
    rows = []
    for i, sgn in ev:
        if ts[i] < np.datetime64(START) or not np.isfinite(atr[i]) or atr[i] <= 0 or not np.isfinite(doi[i]) or not np.isfinite(q[i]):
            continue
        r, j, risk = sim48(c, h, l, i, sgn, atr[i])
        t0, t1 = pd.Timestamp(ts[i]) + pd.Timedelta(hours=1), pd.Timestamp(ts[j]) + pd.Timedelta(hours=1)
        r -= sgn * fund.paid(t0, t1) / risk
        a = ann.get(t0.floor('D') - pd.Timedelta(days=1), np.nan)
        rows.append((b, t0, sgn, r, bool(doi[i] < q[i] and doi[i] < 0), a, (j - i)))
    return rows


def cluster_p(d, rng):
    g = d.groupby(d.time.dt.floor('D')).r.agg(['sum', 'count'])
    s, n = g['sum'].values, g['count'].values
    below = 0
    for _ in range(N_BOOT // 500):                       # chunks keep memory small
        k = rng.integers(0, len(g), (500, len(g)))
        below += ((s[k].sum(1) / n[k].sum(1)) <= 0).sum()
    return below / N_BOOT


def judge(name, d, rng, unit, scale):
    print(f'\n=== {name} ===')
    if len(d) < 100:
        print(f'  only {len(d)} trades: untestable')
        return False
    p = cluster_p(d, rng)
    t = d.r.mean() / (d.r.std(ddof=1) / np.sqrt(len(d)))
    parts = {'2021-23': d[d.time < SPLIT], '2024-25': d[d.time >= SPLIT], '15': d[d['sample'] == '15'], '35': d[d['sample'] == '35']}
    print(f'  all      n={len(d):6d}  mean={d.r.mean()*scale:+8.2f} {unit}  win={(d.r > 0).mean()*100:4.1f}%  trade-level t={t:+.2f}  '
          f'day-clustered p={p:.4f}  entry days={d.time.dt.floor("D").nunique()}')
    for k, x in parts.items():
        print(f'  {k:8s} n={len(x):6d}  mean={x.r.mean()*scale:+8.2f} {unit}')
    ok = bool(d.r.mean() > 0 and p < ALPHA and all(len(x) and x.r.mean() > 0 for x in parts.values()))
    print(f'  -> {name.split()[0]} {"PASS" if ok else "FAIL"}')
    if ok:
        for lab, m in [('long', d.dir > 0), ('short', d.dir < 0)]:
            print(f'    {lab:5s} n={int(m.sum())}  mean={d[m].r.mean()*scale:+.2f} {unit}')
        print('    by year: ' + '  '.join(f'{y}: {g.r.mean()*scale:+.1f} (n={len(g)})' for y, g in d.groupby(d.time.dt.year)))
    return ok


def to_frame(rows, basket, cols=('coin', 'time', 'dir', 'r')):
    d = pd.DataFrame(rows, columns=list(cols))
    d['sample'] = np.where(d.coin.isin(basket), '15', '35')
    return d


def main():
    rng = np.random.default_rng(SEED)
    basket = set(ORIGINAL + MAJORS)
    coins = [b for b in universe() if os.path.exists(os.path.join(MET, f'{b}USDT.csv'))]
    px, funding = full_daily_panel()
    px = px[px.index < END]
    fund = {b: Funding(funding[b]) for b in coins}
    hm = hourly_metrics(coins)
    with open(os.path.join(ROOT, 'scripts', 'forward_frozen_cutoffs.json')) as fh:
        cut = json.load(fh)
    ann = btc_ann30()

    r1, r3, daily = [], [], {}
    for b in coins:
        df = frame(b, hm)
        if df is None:
            continue
        r1 += t1_trades(b, df, fund[b])
        if b in cut:
            r3 += t3_trades(b, df, cut[b], fund[b], ann)
        m = hm[b]
        daily[b] = m[m.index < END]['all_acct'].resample('1D').last()
        print(f'  {b}', flush=True)
    print(f'coins={len(coins)}')

    t1 = to_frame(r1, basket)
    ok1 = judge('H_T1 retail rush faded, 48h hold (net, bp per trade)', t1, rng, 'bp', 1e4)
    t1.to_csv(os.path.join(ROOT, 'scripts', 'short_horizon_T1_trades.csv'), index=False)

    by_hold = {hd: to_frame([r for b in coins if b in daily for r in t2_trades(b, daily[b], px, fund[b], hd)], basket) for hd in (1, 2, 3, 5)}
    ok2 = judge('H_T2 retail level faded, 2-day hold (net, bp per trade)', by_hold[T2_HOLD], rng, 'bp', 1e4)
    by_hold[T2_HOLD].to_csv(os.path.join(ROOT, 'scripts', 'short_horizon_T2_trades.csv'), index=False)
    print('  descriptive, other holds (same rule): ' + '  '.join(
        f'{hd}d: {x.r.mean()*1e4:+.1f} bp (n={len(x)})' for hd, x in by_hold.items()))
    print('  pipeline check: the 5-day line should match H_E2 (+51.1 bp, n=8,183)')

    t3 = to_frame(r3, basket, cols=('coin', 'time', 'dir', 'r', 'oi_fell', 'ann30', 'bars'))
    ok3 = judge('H_T3 volume burst with OI falling hard, follow, SL2/TP4 ATR, 48h cap (net R)', t3[t3.oi_fell], rng, 'R', 1.0)
    t3.to_csv(os.path.join(ROOT, 'scripts', 'short_horizon_T3_trades.csv'), index=False)
    x, y = t3[t3.oi_fell], t3[~t3.oi_fell]
    print(f'  descriptive: OI not falling n={len(y)} mean={y.r.mean():+.4f} R;  all bursts n={len(t3)} mean={t3.r.mean():+.4f} R;  '
          f'median hold of H_T3 trades {x.bars.median():.0f} h')
    for lab, m in [('regime ON  (BTC funding > 10%)', x.ann30 > GATE), ('regime OFF', x.ann30 <= GATE)]:
        print(f'  descriptive: H_T3 {lab}: n={int(m.sum())} mean={x[m].r.mean():+.4f} R')
    print(f'\nSUMMARY: T1 {"PASS" if ok1 else "FAIL"}  T2 {"PASS" if ok2 else "FAIL"}  T3 {"PASS" if ok3 else "FAIL"}')


if __name__ == '__main__':
    main()
