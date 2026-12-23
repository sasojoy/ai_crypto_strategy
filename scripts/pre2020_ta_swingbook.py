"""
ONE-SHOT on NEVER-USED DATA: round 41's book H7 on Binance SPOT, 2017-2019 (RESEARCH_FINDINGS.md
"第四十五輪之後", registered before running). Usage: pre2020_ta_swingbook.py check | run

Book H7 earned about +0.06..+0.08R per trade in three disjoint periods (2020-21 reverse time, 2022-25
walk-forward, 2026 one-shot), never significantly in any one of them, and 2026 is spent. The project's data
start on 2020-01-01. Binance spot traded USDT pairs from 2017-08-17; those years (the 2017 top, the 2018 bear
market, 2019) have never been loaded in this project. They are a fourth disjoint period.
Data: daily spot klines of every USDT pair with bars before 2020 from data.binance.vision
(scripts/fetch_spot_pre2020.py), delisted pairs included, stablecoins (BUSD PAX TUSD USDC USDSB USDS) excluded;
a missing day is flat-filled (round 24's rule). BTC's story numbers come from spot BTCUSDT.
Model: round 40's long-7d and short-7d models fitted once on ALL the 50-pool dev days (2020-25); a day is
traded when the prediction is > 0 and above the 95th percentile of the training predictions. Their training
rows start in 2020 (the features look back at most 88 days into 2020), so nothing of 2017-19 is in them.
Trade: round 41's book H7 unchanged (stop 3 daily ATR, exit at the close 7 days later, one trade per side per
coin, cost 0.14 %), no funding (spot). The warm-up of 100 days per coin applies as before.
Not a tradeable history: the model is fitted on later years, and alts could not be shorted on Binance spot
then. It asks whether the story -> outcome relation holds in a period the project has never touched.
Groups replacing the two pools: coins of the 50 pool / all other coins.
Reading (fixed, as in the earlier one-shots):
  CONFIRMED  block-bootstrap p < 0.05 on the daily raw R sum AND raw R per trade > 0 in both groups
  CONSISTENT (not a confirmation) both groups > 0 and annualised daily Sharpe >= 0.6
  NOT HELD   otherwise
Descriptive: long part / short part, every-day reference, by year.
`check` prints counts and the error rates of the readings (pseudo-periods from the dev book series; they are
optimistic here because far fewer coins trade); no 2017-19 outcome. Run once.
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

T, DB = SW.T, SW.DB
HOLD = 7
KL, KS = SW.SERIES.index(('L', HOLD)), SW.SERIES.index(('S', HOLD))
DIR = os.path.join(T.CACHE, 'spot_pre2020')
STABLE = {'BUSD', 'PAX', 'TUSD', 'USDC', 'USDSB', 'USDS'}
T0 = pd.Timestamp('2017-08-17')
NDO = (T.START - T0).days
H.SEED = 20270103


def frame(b):
    """Daily spot frame before 2020; missing days flat-filled. -> df, a, atr, fcum (zeros), day index of each close."""
    df = pd.read_csv(os.path.join(DIR, f'{b}_USDT_1d.csv'), parse_dates=['timestamp']).set_index('timestamp')
    df = df[df.index < T.START]
    assert (df.index == df.index.normalize()).all(), f'{b}: bars not on UTC days'
    grid = pd.date_range(df.index[0], df.index[-1], freq='D')
    nfill = len(grid) - len(df)
    if nfill:
        df = df.reindex(grid)
        gap = df['close'].isna()
        df['close'] = df['close'].ffill()
        for k in ('open', 'high', 'low'):
            df[k] = df[k].where(~gap, df['close'])
        df['volume'] = df['volume'].fillna(0.0)
    df = df.rename_axis('timestamp').reset_index()
    a = {k: np.ascontiguousarray(df[k].values, dtype=np.float64) for k in ('open', 'high', 'low', 'close')}
    atr = np.ascontiguousarray(T.compute_atr(df).values, dtype=np.float64)
    day = ((df.timestamp - T0) / pd.Timedelta(days=1)).astype(int).values
    return df, a, atr, np.zeros(len(df)), day, nfill


def load_old():
    dfb, ab, _, _, dayb, _ = frame('BTC')
    bt = pd.DataFrame(SW.moves(ab['close'], dfb['volume'].values)[:, [0, 1, 2, 3, 7]], index=dayb, columns=SW.FEATS[8:])
    dev = set(DB.universe())
    names = sorted(f[:-12] for f in os.listdir(DIR) if f.endswith('_USDT_1d.csv') and f[:-12] not in STABLE)
    coins, frames, filled = [], [], 0
    for ci, b in enumerate(names):
        df, a, atr, fcum, day, nfill = frame(b)
        filled += nfill
        F = np.column_stack([SW.moves(a['close'], df['volume'].values), bt.reindex(day).values])
        grp = '50' if b in dev else 'other'
        coins.append((b, grp, a, atr, fcum, day))
        d = pd.DataFrame(F, columns=SW.FEATS)
        d['ci'], d['grp'], d['t'], d['day'] = ci, grp, np.arange(len(d)), day
        frames.append(d[np.isfinite(F).all(1) & (np.arange(len(d)) < len(d) - HOLD)])
    return pd.concat(frames, ignore_index=True), coins, filled


def picks_old(D, O):
    from sklearn.ensemble import HistGradientBoostingRegressor
    picks = np.zeros((len(O), 2), bool)
    X, dev = D[SW.FEATS].values, (D.pool == '50').values
    for j, k in enumerate((KL, KS)):
        s, h = SW.SERIES[k]
        col = D[f'r{s}{h}'].values
        tr = dev & np.isfinite(col)
        mdl = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=200, l2_regularization=1.0, random_state=0)
        mdl.fit(X[tr], col[tr])
        picks[:, j] = mdl.predict(O[SW.FEATS].values) > max(0.0, np.quantile(mdl.predict(X[tr]), SW.QSEL))
    return picks


def trade(O, coins, picks):
    """Per group (NDO, 4): long picks, short picks, every-day long, every-day short."""
    S = {p: np.zeros((NDO, 4)) for p in ('50', 'other')}
    N = {p: np.zeros((NDO, 4)) for p in ('50', 'other')}
    by, tt, every = O.groupby('ci').indices, O.t.values, np.ones(len(O), bool)
    for ci, (b, grp, a, atr, fcum, day) in enumerate(coins):
        g = by.get(ci)
        if g is None:
            continue
        for col, (flag, side) in enumerate(((picks[:, 0], 1), (picks[:, 1], -1), (every, 1), (every, -1))):
            sig = np.zeros(len(day), bool)
            sig[tt[g][flag[g]]] = True
            idx, out = T.run_system(sig, side, a['open'], a['high'], a['low'], a['close'], atr, fcum, SW.SLM, 0.0, HOLD, T.COST, SW.WARM)
            if len(idx):
                S[grp][:, col] += np.bincount(day[idx], out, minlength=NDO)
                N[grp][:, col] += np.bincount(day[idx], minlength=NDO)
    return S, N


def report(S, N, first, last):
    days = pd.DatetimeIndex(T0 + pd.to_timedelta(np.arange(NDO), 'D'))
    m = (np.arange(NDO) >= first) & (np.arange(NDO) <= last)
    print(f'\n=== PRE-2020 SPOT ONE-SHOT: entry days {days[m][0].date()} .. {days[m][-1].date()} ({int(m.sum())} days) ===')
    for name, cols in (('BOOK H7 [PRIMARY]', [0, 1]), ('long picks', [0]), ('short picks', [1]), ('every day long + short [reference]', [2, 3]), ('every day long [reference]', [2])):
        tot = sum((S['50'] + S['other'])[m][:, c] for c in cols)
        n = sum((N['50'] + N['other'])[m][:, c] for c in cols)
        t, p = H.pvalue(tot, np.random.default_rng(H.SEED))
        r5 = sum(S['50'][m][:, c].sum() for c in cols) / max(sum(N['50'][m][:, c].sum() for c in cols), 1)
        r4 = sum(S['other'][m][:, c].sum() for c in cols) / max(sum(N['other'][m][:, c].sum() for c in cols), 1)
        yr = '  '.join(f'{y}: {tot[days[m].year == y].sum() / max(n[days[m].year == y].sum(), 1):+.3f}({int(n[days[m].year == y].sum())})' for y in (2017, 2018, 2019))
        print(f'  {name}: n={int(n.sum())} R/trade={tot.sum() / max(n.sum(), 1):+.3f}  t={t:+.2f} p={p:.3f}  50-pool coins {r5:+.3f}  other coins {r4:+.3f}  Sharpe {H.sharpe(tot):+.2f}  {yr}')
        if cols == [0, 1]:
            verdict = 'CONFIRMED' if (p < H.ALPHA and r5 > 0 and r4 > 0) else 'CONSISTENT' if (r5 > 0 and r4 > 0 and H.sharpe(tot) >= H.SHARPE) else 'NOT HELD'
    print(f'  -> book H7 on 2017-19 spot: {verdict}')


if __name__ == '__main__':
    D, dev_coins = SW.load()
    O, coins, filled = load_old()
    picks = picks_old(D, O)
    first, last = int(O.day.min()), int(O.day.max())
    if MODE == 'check':
        days = T0 + pd.to_timedelta(O.day.values, 'D')
        c = O.groupby('grp').ci.nunique()
        print(f'coins loaded {len(coins)} (flat-filled days {filled}); coins with tradeable rows: 50-pool {c.get("50", 0)}, other {c.get("other", 0)}; rows {len(O)}; entry days {days.min().date()}..{days.max().date()} ({last - first + 1} days)')
        print('  rows by year: ' + '  '.join(f'{y}: {int((days.year == y).sum())} rows, picks L {int(picks[days.year == y, 0].sum())} S {int(picks[days.year == y, 1].sum())}' for y in (2017, 2018, 2019)))
        print(f'  coins trading per day: median {int(O.groupby("day").ci.nunique().median())}, max {int(O.groupby("day").ci.nunique().max())}')
        P = SW.fit_predict(D)
        S, N = SW.trade(D, dev_coins, np.nan_to_num(P, nan=-1.0) > 0)
        x = ((S['50'] + S['54'])[:, KL] + (S['50'] + S['54'])[:, KS])[SW.D0[2022]:]
        n = (N['50'] + N['54'])[:, [KL, KS]][SW.D0[2022]:].sum()
        assert int(n) == 6571
        H.error_rates(x, last - first + 1)
    else:
        report(*trade(O, coins, picks), first, last)
