"""
PRE-REGISTERED TEST, round 34 SM (RESEARCH_FINDINGS.md "第三十四輪"). DEV DATES ONLY (2020-01..2025-12).
Round 33's stories described in more detail (a 3-day first step, BTC's own four steps, no classes); a model
re-learned every year on the past picks the bars to trade in the following year.
Usage: prereg_ta_storymodel.py selftest | counts | dry <seed> | run

Why: round 33 enumerated 1,000 three-step stories; the ones the data selected beat an every-bar long by
+0.02..+0.05R in all four cells, which only pays the cost. The description was coarse (10 classes a step, the
coin alone). Here the same kind of story is described by 13 numbers and nothing is binned by me: the model
decides where to cut. Still purely price and volume, still chosen by the data on the past only.
Contamination: the layout of the steps follows round 33, whose 2022-25 results I have seen; the models
themselves never see their test year. A pass only qualifies for a separately registered 2026 test.

4H bars (frozen builders), both pools (50 DEV coins, 54 new coins, rows before 2026).
The story of bar t (bars up to t only). sd = standard deviation of the 180 one-bar log returns ending 28 bars
before t, vb = mean volume of the 60 bars ending 28 bars before t. Steps:
  step 0 = the 18 bars t-27..t-10 (3 days), step 1 = the 6 bars t-9..t-4, step 2 = the 3 bars t-3..t-1,
  step 3 = bar t.
  m0..m3 = log return of the step / (sd x sqrt(bars));  v0..v3 = mean volume of the step / vb       (the coin)
  b0..b3 = the same moves for BTC (its own sd);  bv3 = BTC's volume of bar t / its vb                (BTC)
Outcome: R of a long / of a short entered at the close of t, stop 3 ATR(14), exit at the close 6 bars later,
cost 0.14 %, funding paid, 1R = 3 ATR (frozen kernel), computed at every bar.
Walk-forward, test years 2022, 2023, 2024, 2025: two gradient-boosted models (depth 3, 200 trees, rate 0.05,
leaves >= 500 rows, l2 1, fixed seed) are fitted on the 50 DEV coins' bars that close at least 2 days before
the test year - one predicts the long R, one the short R. In the test year a bar is traded long when the long
prediction is > 0 and above the 95th percentile of that model's predictions on its own training rows; short
likewise; on both pools (one trade per side per coin at a time). (First draft: prediction > +0.03R, which
picked 15-35 % of all bars - seen as counts only, before any test-year outcome.)
Series: LONG picks, SHORT picks. Reference: every bar long / short.
H_SM: round-8 reality check on the 104-coin daily raw R sum of 2022-25 (>= 300 trades in each pool), alpha 0.05.
Pass = adjusted p < 0.05 AND raw R per trade > 0 in 2022-23 and 2024-25 in the 50 pool AND in the 54 pool
(the 54 coins are never used for fitting).
Secondary (no verdict): realised R by fifths of the prediction in the test years, mean features of the picks,
per-year R.
Calibration (dry <seed>): the picks replaced by the same number of random bars of the same coin, side and year.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
DRY_SEED = int(sys.argv[2]) if len(sys.argv) > 2 else None
sys.argv = sys.argv[:1]

import prereg_ta_digest as DG  # noqa: E402  (frozen round 31: every_bar; imports the frozen builders)

SH, T, X = DG.SH, DG.T, DG.X
STEPS = [(10, 18), (4, 6), (1, 3), (0, 1)]                # (bars between the step's end and t, length)
LAG, SDN, VBN = 28, 180, 60
FEATS = ['m0', 'm1', 'm2', 'm3', 'v0', 'v1', 'v2', 'v3', 'b0', 'b1', 'b2', 'b3', 'bv3']
YEARS = (2022, 2023, 2024, 2025)
GAP_DAYS, QSEL = 2, 0.95
ALPHA, SEED, MIN_TR, WARM = 0.05, 20261221, 300, 260
ND = SH.ND
SERIES = ['LONG', 'SHORT', 'ALLBAR-L', 'ALLBAR-S']
NT = 2
D0 = {y: (pd.Timestamp(y, 1, 1) - T.START).days for y in YEARS + (2026,)}


def moves(close, vol):
    """(n, 8): m0..m3, v0..v3 of every bar; NaN where undefined."""
    c, v = pd.Series(np.asarray(close, float)), pd.Series(np.asarray(vol, float))
    lc = np.log(c)
    sd = lc.diff().rolling(SDN).std().shift(LAG)
    vb = v.rolling(VBN).mean().shift(LAG)
    m = [(lc.shift(e) - lc.shift(e + k)) / (sd * np.sqrt(k)) for e, k in STEPS]
    w = [v.rolling(k).mean().shift(e) / vb for e, k in STEPS]
    out = np.column_stack([x.values for x in m + w])
    out[~np.isfinite(out)] = np.nan
    out[:WARM] = np.nan
    return out


def btc_frame():
    df, a, _, _, close_t = X.coin_frame('BTC', '4h')
    M = moves(a['close'], df['volume'].values)
    return pd.DataFrame(M[:, [0, 1, 2, 3, 7]], index=close_t, columns=FEATS[8:])


def load():
    bt = btc_frame()
    coins, frames = [], []
    for ci, (b, pool) in enumerate([(b, '50') for b in SH.universe()] + [(b, '54') for b in SH.NEW]):
        df, a, atr, fcum, close_t = X.coin_frame(b, '4h') if pool == '50' else SH.frame_new(b)
        F = np.column_stack([moves(a['close'], df['volume'].values), bt.reindex(close_t).values])
        day = ((close_t - T.START) / pd.Timedelta(days=1)).astype(int).values
        coins.append((b, pool, a, atr, fcum, day))
        d = pd.DataFrame(F, columns=FEATS)
        d['ci'], d['pool'], d['t'], d['day'] = ci, pool, np.arange(len(d)), day
        d['rl'], d['rs'] = DG.every_bar(a, atr, fcum, 1), DG.every_bar(a, atr, fcum, -1)
        frames.append(d[np.isfinite(F).all(1) & (day < ND)])
    return pd.concat(frames, ignore_index=True), coins


def fit_predict(D):
    """Out-of-sample predictions of the long and the short R for the test years, minus the selection bar
    (max of 0 and the QSEL quantile of the model's training predictions); NaN outside the test years."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    pl, ps = np.full(len(D), np.nan), np.full(len(D), np.nan)
    Xall, day, dev = D[FEATS].values, D.day.values, (D.pool == '50').values
    for y in YEARS:
        te = (day >= D0[y]) & (day < D0[y + 1])
        for col, out in (('rl', pl), ('rs', ps)):
            tr = dev & (day < D0[y] - GAP_DAYS) & D[col].notna().values
            mdl = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=500, l2_regularization=1.0, random_state=0)
            mdl.fit(Xall[tr], D[col].values[tr])
            out[te] = mdl.predict(Xall[te]) - max(0.0, np.quantile(mdl.predict(Xall[tr]), QSEL))
    return pl, ps


def picks(D, pl, ps, dry_seed=None):
    lo, sh = pl > 0, ps > 0
    if dry_seed is not None:
        rng = np.random.default_rng(34000 + dry_seed)
        yr = np.searchsorted([D0[y] for y in YEARS], D.day.values, side='right')
        out = []
        for x in (lo, sh):
            z = np.zeros(len(D), bool)
            for (_, k), g in pd.DataFrame({'x': x, 'ci': D.ci.values, 'yr': yr}).groupby(['ci', 'yr']):
                n = int(g.x.sum())
                if n and k > 0:
                    z[rng.choice(g.index.values, n, replace=False)] = True
            out.append(z)
        lo, sh = out
    return lo, sh


def trade(D, coins, lo, sh):
    S = {p: np.zeros((ND, len(SERIES))) for p in ('50', '54')}
    N = {p: np.zeros((ND, len(SERIES))) for p in ('50', '54')}
    test = (D.day.values >= D0[YEARS[0]])
    by, tt = D.groupby('ci').indices, D.t.values
    for ci, (b, pool, a, atr, fcum, day) in enumerate(coins):
        g = by[ci]
        for col, (flag, side) in enumerate([(lo, 1), (sh, -1), (test, 1), (test, -1)]):
            sig = np.zeros(len(day), bool)
            sig[tt[g][flag[g]]] = True
            idx, out = T.run_system(sig, side, a['open'], a['high'], a['low'], a['close'], atr, fcum, 3.0, 0.0, 6, T.COST, WARM)
            if len(idx):
                S[pool][:, col] += np.bincount(day[idx], out, minlength=ND + 1)[:ND]
                N[pool][:, col] += np.bincount(day[idx], minlength=ND + 1)[:ND]
    return S, N


def report(S, N, tag):
    days = pd.DatetimeIndex(T.START + pd.to_timedelta(np.arange(ND), 'D'))
    keep = np.arange(ND) >= D0[YEARS[0]]
    early, late = keep & (days < T.SPLIT), keep & (days >= T.SPLIT)
    per = lambda p, m: S[p][m].sum(0) / np.maximum(N[p][m].sum(0), 1)  # noqa: E731
    cells = np.vstack([per('50', early), per('50', late), per('54', early), per('54', late)])
    D = (S['50'] + S['54'])[keep][:, :NT]
    ok = ((N['50'][keep].sum(0) >= MIN_TR) & (N['54'][keep].sum(0) >= MIN_TR))[:NT]
    SH.ALPHA = ALPHA
    t, p_adj, crit = SH.rc(D, ok, np.random.default_rng(SEED))
    cpos = (cells[:, :NT] > 0).all(0) & ok
    passed = (p_adj < ALPHA) & cpos
    print(f'\n=== H_SM [{tag}]: {int(keep.sum())} test days (2022-25), {NT} series ===')
    print(f'  critical t: {crit:.2f}   max t: {np.nanmax(t) if ok.any() else np.nan:.2f}   adjusted p < {ALPHA}: {int((p_adj < ALPHA).sum())}   four cells > 0: {int(cpos.sum())}   PASS: {int(passed.sum())}')
    for k, nm in enumerate(SERIES):
        tot, ntot = (S['50'] + S['54'])[:, k], (N['50'] + N['54'])[:, k]
        yr = ' '.join(f'{y}:{tot[days.year == y].sum()/max(ntot[days.year == y].sum(), 1):+.3f}' for y in YEARS)
        head = f't={t[k]:+.2f} p_adj={p_adj[k]:.3f}' if k < NT else 'reference           '
        print(f'   {nm:9s} {head} n={int(ntot[keep].sum()):7d} (50:{int(N["50"][keep][:, k].sum())} 54:{int(N["54"][keep][:, k].sum())}) R/trade={tot[keep].sum()/max(ntot[keep].sum(), 1):+.3f}  cells '
              + ' / '.join(f'{x:+.3f}' for x in cells[:, k]) + '  excess ' + ' / '.join(f'{x:+.3f}' for x in cells[:, k] - cells[:, NT + k % 2])
              + f'  {yr}' + ('  PASS' if k < NT and passed[k] else ''))
    print(f"  -> H_SM [{tag}]: {'PASS' if passed.any() else 'FAIL'}")


def describe(D, pl, ps, lo, sh):
    te = np.isfinite(pl)
    late = D.day.values >= (T.SPLIT - T.START).days
    print('\n  realised R of every bar by fifths of the out-of-sample prediction (50 early / 50 late / 54 early / 54 late):')
    for nm, p, r in (('LONG', pl, D.rl.values), ('SHORT', ps, D.rs.values)):
        q = np.searchsorted(np.nanquantile(p[te], [0.2, 0.4, 0.6, 0.8]), p)
        for pool in ('50', '54'):
            for lt in (False, True):
                m = te & (D.pool.values == pool) & (late == lt) & np.isfinite(r)
                print(f'   {nm:5s} {pool} {"2024-25" if lt else "2022-23"}: ' + ' '.join(f'{r[m & (q == j)].mean():+.3f}' for j in range(5)))
    print('  mean feature of the picks (all test bars in brackets):')
    for nm, x in (('LONG', lo), ('SHORT', sh)):
        if x.any():
            print(f'   {nm:5s} n={int(x.sum())}: ' + '  '.join(f'{f} {D[f].values[x].mean():+.2f} ({D[f].values[te].mean():+.2f})' for f in FEATS))


def selftest():
    n = 400
    c = np.full(n, 100.0) * np.exp(np.cumsum(np.tile([0.001, -0.001], n // 2)))
    v = np.ones(n)
    t = 350
    lr = np.diff(np.log(c), prepend=np.nan)
    sd = lr[t - LAG - SDN + 1:t - LAG + 1].std(ddof=1)
    c2, v2 = c.copy(), v.copy()
    c2[t - 27:] *= np.exp(3.0 * sd * np.sqrt(18))           # step 0 up 3 sd
    c2[t - 9:] *= np.exp(-2.0 * sd * np.sqrt(6))            # step 1 down 2 sd
    c2[t:] *= np.exp(1.5 * sd)                              # bar t up 1.5 sd
    v2[t - 3:t] = 2.0
    v2[t] = 5.0
    M = moves(c2, v2)[t]
    want = [np.log(c2[t - 10] / c2[t - 28]) / (sd * np.sqrt(18)), np.log(c2[t - 4] / c2[t - 10]) / (sd * np.sqrt(6)),
            np.log(c2[t - 1] / c2[t - 4]) / (sd * np.sqrt(3)), np.log(c2[t] / c2[t - 1]) / sd, 1.0, 1.0, 2.0, 5.0]
    assert np.allclose(M, want, rtol=1e-9), (M, want)
    assert abs(want[0] - 3.0) < 0.1 and abs(want[1] + 2.0) < 0.2 and abs(want[3] - 1.5) < 1.1
    df, a, atr, fcum, close_t = X.coin_frame('ETH', '4h')
    full, cut = moves(a['close'], df['volume'].values), len(df) - 300
    assert np.allclose(moves(a['close'][:cut + 1], df['volume'].values[:cut + 1]), full[:cut + 1], equal_nan=True)   # no look-ahead
    bt = btc_frame()
    dfb, ab, _, _, ctb = X.coin_frame('BTC', '4h')
    assert np.allclose(bt.values[:, :4], moves(ab['close'], dfb['volume'].values)[:, :4], equal_nan=True) and bt.index.equals(ctb)
    assert D0[2022] == 731 and D0[2026] == ND and GAP_DAYS * 6 >= 6 + 1                                              # training outcomes end before the test year
    print('SELFTEST OK: the 8 own numbers of a hand-built bar, no look-ahead on ETH, BTC columns, train/test gap')


if __name__ == '__main__':
    if MODE == 'selftest':
        selftest()
    else:
        D, coins = load()
        pl, ps = fit_predict(D)
        lo, sh = picks(D, pl, ps, DRY_SEED if MODE == 'dry' else None)
        if MODE == 'counts':                                   # counts only, no outcomes of the test years
            te = np.isfinite(pl)
            print(f'rows {len(D)}, test rows {int(te.sum())}')
            for mg in (0.0,):
                print(f'  picks: ' + '  '.join(f'{y}: L {int(((pl > mg) & (D.day.values >= D0[y]) & (D.day.values < D0[y + 1])).sum())} S {int(((ps > mg) & (D.day.values >= D0[y]) & (D.day.values < D0[y + 1])).sum())}' for y in YEARS))
        else:
            report(*trade(D, coins, lo, sh), f'dry{DRY_SEED}' if MODE == 'dry' else 'REAL')
            if MODE == 'run':
                describe(D, pl, ps, lo, sh)
