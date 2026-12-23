"""
PRE-REGISTERED TEST (RESEARCH_FINDINGS.md "第五輪 Q1／Q2／Q3", 2026-11-25).
DEV WINDOW 2021-12-01 .. 2025-12-31 (Binance positioning metrics start
2021-12), 2026 untouched. Cross-sectional crowding, same weekly
long/short machinery as H_K1 / H_E3 (prereg_xs_momentum.backtest: Sunday
daily close = Monday 00:00 UTC rebalance, 20 % of the eligible coins per
side, 0.5 per side, 0.07 % per side on weight change, actual funding).

FILL ASSUMPTION: every position is entered and exited at the Sunday daily
close, a price that exists after the score is known (scores use data up
to 23:55 UTC Sunday; the funding score up to Sunday 00:00 UTC as in K1).

Scores, all known at the Sunday close:
  all_acct z  log(count_long_short_ratio) (all accounts' long/short
              ACCOUNT ratio, last 5-minute row of the day) z-scored
              against its own trailing 90 daily values (>= 60), exactly
              as prereg_positioning.daily_metrics.
  OI growth   log(sum_open_interest at Sunday / 7 days earlier), contracts.
  funding     trailing 7-day mean funding (the H_K1 score, unchanged).

  H_Q1 fade the retail crowd: long the 20 % LOWEST all_acct z, short the
       20 % HIGHEST.
  H_Q2 leverage build-up:     long the 20 % LOWEST OI growth, short the
       20 % HIGHEST.
  H_Q3 composite crowding:    score = mean of the cross-sectional
       percentile ranks of funding and all_acct z; long the 20 % LOWEST,
       short the 20 % HIGHEST.

Pass (each; the H_K1 / H_E3 gate): annualised net return > 0 in BOTH
2021-23 and 2024-25, for the 50-coin set AND the 35 unseen coins, and
full-period 50-coin Sharpe above the 95th percentile of 1,000 random
weekly rankings.

Pre-registered reading for H_Q3 only: it REPLACES K1 as the candidate
only if, on the same weeks and coins, Sharpe(Q3) >= Sharpe(K1) + 0.2 over
the full window AND Sharpe(Q3) > Sharpe(K1) in both periods. Otherwise K1
stays whatever Q3's own verdict is.

Descriptive only (never gating): price / funding decomposition, maxDD,
by-year, correlation with K1 and the intercept of each stream regressed
on K1. Nothing is re-tuned; run once.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dev_coin_personality import ORIGINAL, MAJORS  # noqa: E402
from dev_regime_switch import full_daily_panel  # noqa: E402
from prereg_xs_momentum import weekly_inputs, backtest  # noqa: E402
from prereg_xs_funding import decompose, sharpe  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MET = os.path.join(ROOT, 'data', 'backtest_cache', 'metrics')
DAILY_CACHE = os.path.join(ROOT, 'data', 'backtest_cache', 'metrics_daily_last.csv')
START, END, SPLIT = pd.Timestamp('2021-12-01'), pd.Timestamp('2026-01-01'), pd.Timestamp('2024-01-01')
ZWIN, ZMIN = 90, 60
N_RAND, SEED = 1000, 20261125
PERIODS = ('2021-23', '2024-25')
LOW_FIRST = lambda sc: list(sc.sort_values(ascending=False).index)   # backtest longs the END of the list: the lowest scores


def metrics_daily(coins):
    """Last 5-minute row of each UTC day per coin (all dates; callers cut the window)."""
    if os.path.exists(DAILY_CACHE):
        d = pd.read_csv(DAILY_CACHE, parse_dates=['date'])
    else:
        parts = []
        for b in coins:
            m = pd.read_csv(os.path.join(MET, f'{b}USDT.csv'), usecols=['create_time', 'sum_open_interest', 'count_long_short_ratio'])
            m['create_time'] = pd.to_datetime(m['create_time'], format='mixed')
            x = m.set_index('create_time').sort_index().resample('1D').last()
            x.columns = ['oi', 'all_acct']
            parts.append(x.assign(coin=b).rename_axis('date').reset_index())
        d = pd.concat(parts, ignore_index=True)
        d.to_csv(DAILY_CACHE, index=False)
    return d[d.coin.isin(coins)]


def score_panels(coins, index):
    d = metrics_daily(coins)
    d = d[d.date < END]
    ratio = d.pivot(index='date', columns='coin', values='all_acct')
    oi = d.pivot(index='date', columns='coin', values='oi')
    x = np.log(ratio.where(ratio > 0))
    z = (x - x.rolling(ZWIN, min_periods=ZMIN).mean()) / x.rolling(ZWIN, min_periods=ZMIN).std()
    lo = np.log(oi.where(oi > 0))
    growth = lo - lo.shift(7, freq='D').reindex(lo.index)
    return z.reindex(index), growth.reindex(index)


def with_score(base_weeks, panel):
    out = []
    for s, _, fwd, fsum in base_weeks:
        sc = panel.loc[s].dropna()
        keep = [c for c in sc.index if c in fwd.index]
        out.append((s, sc[keep], fwd[keep], fsum[keep]))
    return out


def funding_score(base_weeks, fund):
    out = []
    for s, _, fwd, fsum in base_weeks:
        lo = s - pd.Timedelta(days=7)
        fm = pd.Series({c: fund[c][(fund[c].index > lo) & (fund[c].index <= s)].mean() for c in fwd.index}).dropna()
        out.append((s, fm, fwd[fm.index], fsum[fm.index]))
    return out


def composite(z_weeks, f_weeks):
    """Mean percentile rank of funding and all_acct z over the coins that have both; also K1 on the same coins."""
    comp, k1 = [], []
    for (s, zs, fwd, fsum), (s2, fs, _, _) in zip(z_weeks, f_weeks):
        assert s == s2
        keep = [c for c in zs.index if c in fs.index]
        sc = (zs[keep].rank(pct=True) + fs[keep].rank(pct=True)) / 2
        comp.append((s, sc, fwd[keep], fsum[keep]))
        k1.append((s, fs[keep], fwd[keep], fsum[keep]))
    return comp, k1


def period_mask(r, per):
    return (r.index < SPLIT) if per == '2021-23' else (r.index >= SPLIT)


def evaluate(name, weeks, coins, unseen, rng):
    print(f'\n=== {name} ===')
    res, r50 = {}, None
    for label, cs in [('50', coins), ('35', unseen)]:
        r = backtest(weeks, cs, LOW_FIRST)
        dec = decompose(weeks, cs, LOW_FIRST)
        for per, m in [(p, period_mask(r, p)) for p in PERIODS] + [('full', np.ones(len(r), bool))]:
            res[(label, per)] = r[m].mean() * 52 * 100
            dm = dec.loc[r.index[m]]
            eq = (1 + r[m]).cumprod()
            print(f'  {label} coins {per:8s} weeks={int(m.sum()):3d}  ann net={res[(label, per)]:+7.1f}%  Sharpe={sharpe(r[m]):+.2f}  '
                  f'price={dm.price.mean()*52*100:+7.1f}%  funding={dm.funding.mean()*52*100:+6.1f}%  maxDD={(1-eq/eq.cummax()).max()*100:.0f}%')
        if label == '50':
            r50 = r
            rand = [sharpe(backtest(weeks, cs, lambda sc: list(sc.sample(frac=1, random_state=int(rng.integers(1e9))).index)))
                    for _ in range(N_RAND)]
            res['sh'], res['p95'] = sharpe(r), np.percentile(rand, 95)
            print(f'  50 coins full Sharpe {res["sh"]:+.2f} vs random p95 {res["p95"]:+.2f} (beats {(res["sh"] > np.array(rand)).mean()*100:.1f}%)')
            print('  by year (50 coins, ann net %): ' + '  '.join(f'{y}: {g.mean()*52*100:+.0f}' for y, g in r.groupby(r.index.year)))
    ok = all(res[(l, p)] > 0 for l in ('50', '35') for p in PERIODS) and res['sh'] > res['p95']
    print(f'  -> {name.split()[0]} {"PASS" if ok else "FAIL"}')
    r50.to_csv(os.path.join(ROOT, 'scripts', f'crowding_xs_{name.split()[0]}_weekly.csv'))
    return r50, ok


def versus_k1(name, r, k1):
    j = pd.concat([r.rename('x'), k1.rename('k')], axis=1).dropna()
    beta = np.cov(j.x, j.k)[0, 1] / j.k.var()
    resid = j.x - beta * j.k
    t = resid.mean() / (resid.std(ddof=1) / np.sqrt(len(resid)))
    print(f'  {name} vs K1 (same weeks): corr {j.x.corr(j.k):+.2f}  beta {beta:+.2f}  intercept {resid.mean()*52*100:+.1f}%/yr (t={t:+.2f})  '
          f'50/50 mix Sharpe {sharpe((j.x + j.k) / 2):+.2f} vs K1 {sharpe(j.k):+.2f}')


def main():
    rng = np.random.default_rng(SEED)
    px, fund = full_daily_panel()
    px = px[(px.index >= START) & (px.index < END)]
    basket = set(ORIGINAL + MAJORS)
    coins = [b for b in px.columns if os.path.exists(os.path.join(MET, f'{b}USDT.csv'))]
    unseen = [b for b in coins if b not in basket]
    px = px[coins]
    z, growth = score_panels(coins, px.index)
    base = weekly_inputs(px, {b: fund[b] for b in coins}, 7)
    z_weeks = [w for w in with_score(base, z) if len(w[1]) >= 5]
    first = z_weeks[0][0]
    base = [w for w in base if w[0] >= first]                    # all three hypotheses share the same weeks
    z_weeks = with_score(base, z)
    g_weeks = with_score(base, growth)
    f_weeks = funding_score(base, fund)
    q3_weeks, k1_weeks = composite(z_weeks, f_weeks)
    print(f'coins={len(coins)} (unseen {len(unseen)})  weeks={len(base)}  {base[0][0].date()}..{base[-1][0].date()}')

    out = {}
    for name, weeks in [('H_Q1 fade the retail crowd (long low all-account z, short high)', z_weeks),
                        ('H_Q2 leverage build-up (long low OI growth, short high)', g_weeks),
                        ('H_Q3 composite crowding (funding rank + all-account z rank)', q3_weeks)]:
        out[name.split()[0]] = evaluate(name, weeks, coins, unseen, rng)

    print('\n=== reference: K1 on the same weeks and the same coins as H_Q3 (not a new test) ===')
    k1 = backtest(k1_weeks, coins, LOW_FIRST)
    for per, m in [(p, period_mask(k1, p)) for p in PERIODS] + [('full', np.ones(len(k1), bool))]:
        print(f'  K1 {per:8s} ann net={k1[m].mean()*52*100:+7.1f}%  Sharpe={sharpe(k1[m]):+.2f}')
    q3 = out['H_Q3'][0]
    full_gap = sharpe(q3) - sharpe(k1.reindex(q3.index))
    both = all(sharpe(q3[period_mask(q3, p)]) > sharpe(k1.reindex(q3.index)[period_mask(q3, p)]) for p in PERIODS)
    print(f'  Q3 minus K1 full-window Sharpe {full_gap:+.2f}; higher in both periods: {both}  -> '
          f'{"Q3 REPLACES K1 as the candidate" if (out["H_Q3"][1] and full_gap >= 0.2 and both) else "K1 stays"}')
    print('\n=== descriptive: relation to K1 ===')
    for h in ('H_Q1', 'H_Q2', 'H_Q3'):
        versus_k1(h, out[h][0], k1)


if __name__ == '__main__':
    main()
