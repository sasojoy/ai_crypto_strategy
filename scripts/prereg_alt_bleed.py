"""
PRE-REGISTERED TEST (RESEARCH_FINDINGS.md "第五輪 R1", 2026-11-25).
DEV WINDOW 2020-07-05 .. 2025-12-28, 2026 untouched.

H_R1 alt bleed: outside frenzies, altcoins lose to BTC after adjusting
for their beta. Who pays: holders of tokens with continuing emissions /
unlocks and lottery-seeking demand. The 50 coins are 2026 survivors, which
biases a SHORT-alt book against the hypothesis (dead coins are missing).

Rule (weekly, same clock and cost model as H_K1):
  * Every Sunday daily close (= Monday 00:00 UTC). Alts = every coin of
    the 50 except BTC with 90 daily returns of history at that close.
  * beta = slope of the equal-weight alt basket's daily return on BTC's
    over the trailing 90 days, clipped to [0.5, 2.0].
  * Position for the week: SHORT the alts, 0.5 of capital in total, equal
    weight; LONG BTC 0.5 * beta. Rebalanced weekly at the close.
  * Gate (prereg_funding_gate.gate_from, unchanged): BTC funding 30-day
    mean annualised, known at the Sunday close. The position is held only
    when the gate is OFF (<= 10 %); flat otherwise.
  * Net of 0.07 % per side on every weight change (including entering and
    leaving at gate switches) and actual funding (the BTC long pays, the
    alt shorts receive).

FILL ASSUMPTION: all trades at the Sunday daily close, a price that
exists after the beta and the gate are known.

Pass (alpha 0.025): over the gate-off weeks the mean weekly net return is
> 0 with one-sided bootstrap p < 0.025 (10,000 resamples), it is > 0 in
BOTH 2020-23 and 2024-25, and it is > 0 when the short basket is only the
14 basket alts and when it is only the 35 unseen alts.

Descriptive only: gate-on weeks, the ungated book, the dollar-neutral
version (beta fixed at 1), by-year, maxDD, price / funding split. Nothing
is re-tuned; run once.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dev_coin_personality import ORIGINAL, MAJORS  # noqa: E402
from dev_regime_switch import full_daily_panel  # noqa: E402
from prereg_funding_gate import gate_from  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
START, END, SPLIT = pd.Timestamp('2020-07-05'), pd.Timestamp('2026-01-01'), pd.Timestamp('2024-01-01')
BETA_DAYS, BETA_CLIP, SHORT_GROSS, THRESH, COST_PER_SIDE = 90, (0.5, 2.0), 0.5, 0.10, 0.0007
N_BOOT, ALPHA, SEED = 10000, 0.025, 20261125


def book(px, fund, alts, gated=True, beta_fixed=None):
    """Weekly rows: net return, price part, funding part, cost, beta, gate state."""
    ret = px.pct_change()
    sundays = [s for s in px.index[px.index.dayofweek == 6] if s >= START and s + pd.Timedelta(days=7) in px.index]
    ann30 = gate_from(fund, 'BTC', pd.DatetimeIndex(sundays))
    rows, prev_w = [], pd.Series(dtype=float)
    for s in sundays:
        nxt = s + pd.Timedelta(days=7)
        hist = ret.loc[:s].iloc[-BETA_DAYS:]
        elig = [c for c in alts if hist[c].notna().all() and len(hist) == BETA_DAYS]
        g = ann30.loc[s]
        if len(elig) < 5 or not np.isfinite(g) or hist['BTC'].isna().any():
            continue
        if beta_fixed is None:
            basket = hist[elig].mean(axis=1)
            beta = float(np.clip(np.cov(basket, hist['BTC'])[0, 1] / hist['BTC'].var(), *BETA_CLIP))
        else:
            beta = beta_fixed
        on = g > THRESH
        w = pd.Series(-SHORT_GROSS / len(elig), index=elig)
        w['BTC'] = SHORT_GROSS * beta
        if gated and on:
            w = w * 0.0
        fwd = px.loc[nxt, w.index] / px.loc[s, w.index] - 1
        lo, hi = s + pd.Timedelta(days=1), nxt + pd.Timedelta(days=1)
        fsum = pd.Series({c: fund[c][(fund[c].index > lo) & (fund[c].index <= hi)].sum() for c in w.index})
        price, funding = (w * fwd).sum(), -(w * fsum).sum()
        cost = w.subtract(prev_w, fill_value=0).abs().sum() * COST_PER_SIDE
        if gated and on and rows and cost > 0:      # leaving at a gate switch: charge the week that held the position
            rows[-1]['net'] -= cost
            rows[-1]['cost'] += cost
            cost = 0.0
        rows.append(dict(week=s, net=price + funding - cost, price=price, funding=funding, cost=cost, beta=beta,
                         ann30=g, gate_on=bool(on), n_alts=len(elig)))
        prev_w = w
    return pd.DataFrame(rows).set_index('week')


def sh(x):
    return x.mean() / x.std() * np.sqrt(52) if len(x) > 2 and x.std() > 0 else np.nan


def boot_p(x, rng):
    x = np.asarray(x, float)
    return (rng.choice(x, (N_BOOT, len(x))).mean(1) <= 0).mean()


def line(label, x):
    eq = (1 + x).cumprod()
    return (f'  {label:34s} weeks={len(x):3d}  mean={x.mean()*100:+.3f}%/wk  ann={x.mean()*52*100:+6.1f}%  '
            f'Sharpe={sh(x):+.2f}  maxDD={(1-eq/eq.cummax()).max()*100:.0f}%')


def main():
    rng = np.random.default_rng(SEED)
    px, fund = full_daily_panel()
    px = px[(px.index >= '2020-01-01') & (px.index < END)]
    basket = [c for c in ORIGINAL + MAJORS if c != 'BTC']
    alts = [c for c in px.columns if c != 'BTC']
    unseen = [c for c in alts if c not in basket]

    d = book(px, fund, alts)
    off = d[~d.gate_on]
    print(f'weeks={len(d)}  {d.index[0].date()}..{d.index[-1].date()}  gate-off weeks={len(off)}  '
          f'beta mean {off.beta.mean():.2f} (min {off.beta.min():.2f}, max {off.beta.max():.2f})  alts per week {int(off.n_alts.min())}..{int(off.n_alts.max())}')
    print('\n=== H_R1: beta-neutral long BTC / short alts, held only in gate-off weeks ===')
    res = {'all': off.net.mean(), 'p': boot_p(off.net, rng)}
    print(line('gate-off weeks, 49 alts', off.net) + f'  bootstrap p={res["p"]:.4f}')
    for per, m in [('2020-23', off.index < SPLIT), ('2024-25', off.index >= SPLIT)]:
        res[per] = off.net[m].mean()
        print(line(f'  {per}', off.net[m]) + f'  price={off.price[m].mean()*52*100:+.1f}%/yr  funding={off.funding[m].mean()*52*100:+.1f}%/yr')
    for label, cs in [('short basket = 14 basket alts', basket), ('short basket = 35 unseen alts', unseen)]:
        x = book(px, fund, cs)
        x = x[~x.gate_on].net
        res[label] = x.mean()
        print(line(label, x))
    ok = (res['all'] > 0 and res['p'] < ALPHA and res['2020-23'] > 0 and res['2024-25'] > 0
          and res['short basket = 14 basket alts'] > 0 and res['short basket = 35 unseen alts'] > 0)
    print(f'  -> H_R1 {"PASS" if ok else "FAIL"}')

    print('\n=== descriptive (not gating) ===')
    print(line('gated book incl. flat weeks', d.net))
    print('  by year (gated book, sum of weekly net %): ' + '  '.join(f'{y}: {g.sum()*100:+.0f}' for y, g in d.net.groupby(d.index.year)))
    print('  gate-off weeks by year: ' + '  '.join(f'{y}: {len(g)}w {g.mean()*100:+.2f}%/wk' for y, g in off.net.groupby(off.index.year)))
    u = book(px, fund, alts, gated=False)
    print(line('ungated, all weeks', u.net))
    print(line('ungated, gate-ON weeks only', u.net[u.gate_on]))
    dn = book(px, fund, alts, beta_fixed=1.0)
    print(line('dollar-neutral (beta=1), gate-off', dn[~dn.gate_on].net))
    d.to_csv(os.path.join(ROOT, 'scripts', 'alt_bleed_R1_weekly.csv'))


if __name__ == '__main__':
    main()
