"""
H_Q1 / H_Q3 after the dev pass (RESEARCH_FINDINGS.md "Q1／Q3 通過開發區之後",
registered 2026-11-25). Rules exactly as prereg_crowding_xs.py.

  python scripts/holdout_crowding_xs.py diag      dev window only
  python scripts/holdout_crowding_xs.py holdout   2026 one-shot

diag (not a test, not tuning): the same rule with the timing made worse.
  base   should reproduce the registered dev numbers
  stale  scores one week old (z at s-7d, funding from (s-14d, s-7d])
  lag1d  positions taken one day late (Monday close, Monday->Monday)
Stop line fixed in advance: if lag1d's 50-coin full-window annualised net
is negative or below one third of base, treat it as an alignment problem
and do not run the holdout for that hypothesis.

holdout: weeks whose forward window lies inside 2026-01-01 .. 2026-09-30
(the K1 holdout weeks). Three-level reading fixed in advance, 50 coins:
  CONFIRMED   weekly mean > 0, one-sided bootstrap p < 0.05, 35 unseen ann net > 0
  CONSISTENT  otherwise, if 50- and 35-coin ann net both > 0 and 50-coin Sharpe >= 0.6
  NOT HELD    otherwise
Run once.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODE = sys.argv[1] if len(sys.argv) > 1 else ''
sys.argv = sys.argv[:1]
import prereg_crowding_xs as C  # noqa: E402
from dev_coin_personality import ORIGINAL, MAJORS  # noqa: E402
from dev_regime_switch import full_daily_panel  # noqa: E402
from prereg_xs_momentum import weekly_inputs, backtest  # noqa: E402
from prereg_xs_funding import decompose, sharpe  # noqa: E402

HSTART, HEND = pd.Timestamp('2026-01-01'), pd.Timestamp('2026-10-01')
FN = C.LOW_FIRST


def variant_weeks(px, fund, z, kind):
    """(Q1 weeks, Q3 weeks) with the timing of `kind`; eligibility as weekly_inputs (price at s-7d, entry and exit)."""
    q1, q3 = [], []
    lag = pd.Timedelta(days=1) if kind == 'lag1d' else pd.Timedelta(0)
    back = pd.Timedelta(days=7) if kind == 'stale' else pd.Timedelta(0)
    for s in px.index[px.index.dayofweek == 6]:
        e0, e1, prev, ss = s + lag, s + lag + pd.Timedelta(days=7), s - pd.Timedelta(days=7), s - back
        if prev not in px.index or e0 not in px.index or e1 not in px.index or ss not in z.index:
            continue
        fwd = px.loc[e1] / px.loc[e0] - 1
        ok = [c for c in px.columns if np.isfinite(px.at[prev, c]) and np.isfinite(px.at[s, c]) and np.isfinite(fwd[c])]
        flo, fhi = e0 + pd.Timedelta(days=1), e1 + pd.Timedelta(days=1)
        fsum = pd.Series({c: fund[c][(fund[c].index > flo) & (fund[c].index <= fhi)].sum() for c in ok})
        zs = z.loc[ss, ok].dropna()
        lo = ss - pd.Timedelta(days=7)
        fs = pd.Series({c: fund[c][(fund[c].index > lo) & (fund[c].index <= ss)].mean() for c in ok}).dropna()
        q1.append((s, zs, fwd[zs.index], fsum[zs.index]))
        both = [c for c in zs.index if c in fs.index]
        q3.append((s, (zs[both].rank(pct=True) + fs[both].rank(pct=True)) / 2, fwd[both], fsum[both]))
    return q1, q3


def diag():
    px, fund = full_daily_panel()
    px = px[(px.index >= C.START) & (px.index < C.END)]
    coins = [b for b in px.columns if os.path.exists(os.path.join(C.MET, f'{b}USDT.csv'))]
    px = px[coins]
    z, _ = C.score_panels(coins, px.index)
    first = pd.Timestamp('2022-02-20')          # first week of the registered run
    base = {}
    for kind in ('base', 'stale', 'lag1d'):
        for name, weeks in zip(('H_Q1', 'H_Q3'), variant_weeks(px, fund, z, kind)):
            weeks = [w for w in weeks if w[0] >= first]
            r = backtest(weeks, coins, FN)
            dec = decompose(weeks, coins, FN)
            ann = r.mean() * 52 * 100
            base.setdefault(name, ann)
            line = '  '.join(f'{per} {r[m].mean()*52*100:+6.1f}%/{sharpe(r[m]):+.2f}' for per, m in
                             [('2021-23', r.index < C.SPLIT), ('2024-25', r.index >= C.SPLIT)])
            flag = ''
            if kind == 'lag1d':
                flag = '  -> ' + ('ALIGNMENT PROBLEM, no holdout' if (ann < 0 or ann < base[name] / 3) else 'ok to run the holdout')
            print(f'  {name} {kind:6s} weeks={len(r)}  full ann net={ann:+6.1f}%  Sharpe={sharpe(r):+.2f}  '
                  f'price={dec.price.mean()*52*100:+6.1f}%  funding={dec.funding.mean()*52*100:+5.1f}%  | {line}{flag}')


def holdout():
    rng = np.random.default_rng(C.SEED + 1)
    C.END = HEND                                   # score_panels cuts the metrics at C.END
    px, fund = full_daily_panel()
    px = px[(px.index >= pd.Timestamp('2025-10-01')) & (px.index < HEND)]
    coins = [b for b in px.columns if os.path.exists(os.path.join(C.MET, f'{b}USDT.csv'))]
    unseen = [c for c in coins if c not in set(ORIGINAL + MAJORS)]
    px = px[coins]
    z, _ = C.score_panels(coins, px.index)
    base = [w for w in weekly_inputs(px, {b: fund[b] for b in coins}, 7)
            if w[0] >= HSTART - pd.Timedelta(days=1) and w[0] + pd.Timedelta(days=7) < HEND]
    z_weeks = C.with_score(base, z)
    q3_weeks, k1_weeks = C.composite(z_weeks, C.funding_score(base, fund))
    print(f'holdout weeks={len(base)}  {base[0][0].date()}..{base[-1][0].date()}  coins={len(coins)}  '
          f'coins with a score per week: {min(len(w[1]) for w in z_weeks)}..{max(len(w[1]) for w in z_weeks)}')
    series = {}
    for name, weeks in [('H_Q1 fade the retail crowd', z_weeks), ('H_Q3 composite crowding', q3_weeks)]:
        print(f'\n=== {name}, 2026 ===')
        res = {}
        for label, cs in [('50', coins), ('35', unseen)]:
            r = backtest(weeks, cs, FN)
            dec = decompose(weeks, cs, FN)
            x = r.values
            t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
            p = (rng.choice(x, (10000, len(x))).mean(1) <= 0).mean()
            eq = (1 + r).cumprod()
            res[label] = (r.mean() * 52 * 100, p, sharpe(r))
            print(f'  {label} coins weeks={len(r)}  ann net={res[label][0]:+.1f}%  Sharpe={res[label][2]:+.2f}  t={t:+.2f}  p={p:.4f}  '
                  f'price={dec.price.mean()*52*100:+.1f}%  funding={dec.funding.mean()*52*100:+.1f}%  '
                  f'maxDD={(1-eq/eq.cummax()).max()*100:.0f}%  weeks>0={(r > 0).mean()*100:.0f}%')
            if label == '50':
                series[name.split()[0]] = r
                print('    ' + '  '.join(f'2026Q{q}: {g.mean()*52*100:+.1f}% ({len(g)}w)' for q, g in r.groupby(r.index.quarter)))
                r.to_csv(os.path.join(C.ROOT, 'scripts', f'holdout_crowding_xs_{name.split()[0]}_weekly.csv'))
        a50, p50, s50 = res['50']
        a35 = res['35'][0]
        verdict = ('CONFIRMED' if (a50 > 0 and p50 < 0.05 and a35 > 0) else
                   'CONSISTENT (not confirmed)' if (a50 > 0 and a35 > 0 and s50 >= 0.6) else 'NOT HELD')
        print(f'  -> {name.split()[0]} 2026: {verdict}')
    k1 = backtest(k1_weeks, coins, FN)
    print(f'\nreference, K1 on the same weeks and coins: ann net={k1.mean()*52*100:+.1f}%  Sharpe={sharpe(k1):+.2f}')
    q1 = series['H_Q1']
    j = pd.concat([q1.rename('q'), k1.rename('k')], axis=1).dropna()
    print(f'descriptive: corr(Q1, K1)={j.q.corr(j.k):+.2f}  50/50 mix ann net={((j.q + j.k) / 2).mean()*52*100:+.1f}%  Sharpe={sharpe((j.q + j.k) / 2):+.2f}')


if __name__ == '__main__':
    {'diag': diag, 'holdout': holdout}[MODE]()
