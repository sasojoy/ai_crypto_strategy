"""
REVERSE-TIME ONE-SHOT for round 41's book H7 on 2020-21 (RESEARCH_FINDINGS.md "第四十三輪之後", registered
before running). Usage: reverse_ta_swingbook.py check | run

Round 43 showed the daily story model carries market timing only, so its evidence is limited by the number
of years. Rounds 40-41 tested 2022-25 and the one-shot used 2026. The days of 2020-21 have never been traded
by this model (they were training data only). Here the direction of time is reversed: the long-7d and
short-7d models are fitted ONLY on the 50-pool days of 2022-25 (entered at least 8 days after 2022-01-01)
and book H7 is traded on every earlier day whose 7-day window ends before 2022-01-01 minus 8 days.
This is not a tradeable history (the model knows the future of those days' market in general), but the
2020-21 outcomes are not in its training data: it tests whether the story -> outcome relation of 2022-25
also holds in a different period. Everything else is round 41's book H7 unchanged (features, model settings,
95th-percentile rule, stop 3 daily ATR, 0.14 % + funding, both pools, long trades + short trades).
Reading (fixed, same as the 2026 one-shot):
  CONFIRMED  block-bootstrap p < 0.05 on the daily raw R sum AND raw R per trade > 0 in both pools
  CONSISTENT (not a confirmation) both pools > 0 and annualised daily Sharpe >= 0.6
  NOT HELD   otherwise
Descriptive: long part / short part, the every-day reference, 2020 and 2021 separately.
`check` prints the number of test days and coins and the error rates of the readings (pseudo-periods of the
same length from round 41's 2022-25 book series); no 2020-21 outcome. Run once.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
sys.argv = sys.argv[:1]

import holdout_ta_swingbook as H  # noqa: E402  (pvalue, sharpe, error_rates)
import prereg_ta_swing as SW  # noqa: E402  (frozen round 40)

T = SW.T
D0, GAP, HOLD, NT = SW.D0, SW.GAP_DAYS, 7, SW.NT
KL, KS = SW.SERIES.index(('L', HOLD)), SW.SERIES.index(('S', HOLD))
CUT = D0[2022] - GAP - HOLD                 # entries on days < CUT are closed before 2022-01-01 minus 8 days
H.SEED = 20270101


def reverse_picks(D):
    from sklearn.ensemble import HistGradientBoostingRegressor
    picks = np.zeros((len(D), NT), bool)
    X, day, dev = D[SW.FEATS].values, D.day.values, (D.pool == '50').values
    te = day < CUT
    for k in (KL, KS):
        s, h = SW.SERIES[k]
        col = D[f'r{s}{h}'].values
        tr = dev & (day >= D0[2022] + GAP) & np.isfinite(col)
        mdl = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=200, l2_regularization=1.0, random_state=0)
        mdl.fit(X[tr], col[tr])
        picks[te, k] = mdl.predict(X[te]) > max(0.0, np.quantile(mdl.predict(X[tr]), SW.QSEL))
    return picks, te


def trade(D, coins, picks, te):
    """Per pool (ND, 4): long picks, short picks, every-day long, every-day short (test days only)."""
    S = {p: np.zeros((SW.ND, 4)) for p in ('50', '54')}
    N = {p: np.zeros((SW.ND, 4)) for p in ('50', '54')}
    by, tt = D.groupby('ci').indices, D.t.values
    for ci, (b, pool, a, atr, fcum, day) in enumerate(coins):
        g = by.get(ci)
        if g is None:
            continue
        for col, (flag, side) in enumerate(((picks[:, KL], 1), (picks[:, KS], -1), (te, 1), (te, -1))):
            sig = np.zeros(len(day), bool)
            sig[tt[g][flag[g]]] = True
            idx, out = T.run_system(sig, side, a['open'], a['high'], a['low'], a['close'], atr, fcum, SW.SLM, 0.0, HOLD, T.COST, SW.WARM)
            if len(idx):
                S[pool][:, col] += np.bincount(day[idx], out, minlength=SW.ND + 1)[:SW.ND]
                N[pool][:, col] += np.bincount(day[idx], minlength=SW.ND + 1)[:SW.ND]
    return S, N


def report(S, N, first):
    days = pd.DatetimeIndex(T.START + pd.to_timedelta(np.arange(SW.ND), 'D'))
    m = (np.arange(SW.ND) >= first) & (np.arange(SW.ND) < CUT)
    print(f'\n=== REVERSE-TIME ONE-SHOT: entry days {days[m][0].date()} .. {days[m][-1].date()} ({int(m.sum())} days) ===')
    for name, cols in (('BOOK H7 [PRIMARY]', [0, 1]), ('long picks', [0]), ('short picks', [1]), ('every day long + short [reference]', [2, 3])):
        tot = sum((S['50'] + S['54'])[m][:, c] for c in cols)
        n = sum((N['50'] + N['54'])[m][:, c] for c in cols)
        t, p = H.pvalue(tot, np.random.default_rng(H.SEED))
        r5 = sum(S['50'][m][:, c].sum() for c in cols) / max(sum(N['50'][m][:, c].sum() for c in cols), 1)
        r4 = sum(S['54'][m][:, c].sum() for c in cols) / max(sum(N['54'][m][:, c].sum() for c in cols), 1)
        yr = '  '.join(f'{y}: {tot[days[m].year == y].sum() / max(n[days[m].year == y].sum(), 1):+.3f}({int(n[days[m].year == y].sum())})' for y in (2020, 2021))
        print(f'  {name}: n={int(n.sum())} R/trade={tot.sum() / max(n.sum(), 1):+.3f}  t={t:+.2f} p={p:.3f}  50 pool {r5:+.3f}  54 pool {r4:+.3f}  Sharpe {H.sharpe(tot):+.2f}  {yr}')
        if cols == [0, 1]:
            verdict = 'CONFIRMED' if (p < H.ALPHA and r5 > 0 and r4 > 0) else 'CONSISTENT' if (r5 > 0 and r4 > 0 and H.sharpe(tot) >= H.SHARPE) else 'NOT HELD'
    print(f'  -> book H7 on 2020-21 (reverse time): {verdict}')


if __name__ == '__main__':
    D, coins = SW.load()
    picks, te = reverse_picks(D)
    first = int(D.day.values[te].min())
    if MODE == 'check':
        c = D[te].groupby('pool').ci.nunique()
        print(f'test days {first}..{CUT - 1} ({CUT - first} days, from {(T.START + pd.Timedelta(days=first)).date()}); coins with test rows: 50 pool {c["50"]}, 54 pool {c["54"]}; test rows {int(te.sum())}; picks long {int(picks[:, KL].sum())} short {int(picks[:, KS].sum())}')
        P = SW.fit_predict(D)
        S, N = SW.trade(D, coins, np.nan_to_num(P, nan=-1.0) > 0)
        x = ((S['50'] + S['54'])[:, KL] + (S['50'] + S['54'])[:, KS])[D0[2022]:]
        n = (N['50'] + N['54'])[:, [KL, KS]][D0[2022]:].sum()
        print(f'round 41 book H7 reproduced: {int(n)} trades, {x.sum() / n:+.3f}R')
        assert int(n) == 6571
        H.error_rates(x, CUT - first)
    else:
        report(*trade(D, coins, picks, te), first)
